"""Offline Monte Carlo scenario-bank builder."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

from ot_ppo import config
from ot_ppo.inputs.loader import MultiBaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.scenario.monte_carlo import elective_actual_block_hr, draw_closed_ors


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank_week_ids() -> tuple[int, ...]:
    text = str(config.BANK_WEEKS)
    if "-" in text:
        start, end = (int(v) for v in text.split("-", 1))
        return tuple(range(start, end + 1))
    return tuple(int(v) for v in text.split(","))


@lru_cache(maxsize=1)
def _v9_inputs():
    from ot_ppo.scenario.input_model import input_modeling

    root = config.NE_PARAMS_FILE.parent / "input_model"
    return input_modeling.load_simulation_params(root / "simulation_params.json")


def sample_week_ne(ne_params, split, instance_id, week_id, k, scenario_id, *, chain_idx=None):
    """Generate bank-format NE arrivals from the approved v9 input model."""
    from ot_ppo.scenario.input_model.input_modeling import generate_ne_week

    instance_idx = sorted(config.TRAIN_INSTANCES).index(instance_id) if chain_idx is None else int(instance_id[1:])
    seed = np.random.SeedSequence([config.BANK_SEED, config.SPLIT_IDS[split], instance_idx,
                                   *([] if chain_idx is None else [chain_idx]), week_id, k])
    rngs = [np.random.default_rng(child) for child in seed.spawn(3)]
    frame = generate_ne_week(_v9_inputs()["NE"], rngs[0]).sort_values("ArrivalTime", kind="stable")
    rows, sunday = [], []
    day_counts = Counter()
    for item in frame.to_dict("records"):
        hour = float(item["ArrivalTime"])
        dow = int(hour // 24)
        day_index = 7 * (week_id - 1) + dow
        day_counts[dow] += 1
        setup, cleanup = float(item["SetUp (hours)"]), float(item["CleanUp (hours)"])
        expected = float(item["Duration (Expected)"])
        block = setup + expected + cleanup
        if dow == 6:
            sunday.append(block)
        rows.append({
            "scenario_id": scenario_id, "case_id": f"{scenario_id}_D{dow}_{day_counts[dow]:03d}",
            "source": "MC_NE", "day_index": day_index, "dow": dow,
            "arrival_abs_hr": hour + (week_id - 1) * 168,
            "arrival_hr_of_day": hour % 24, "specialty": int(item["SpecialtyNum"]),
            "setup_hr": setup, "dur_expected_hr": expected, "cleanup_hr": cleanup,
            "expected_block_hr": block, "actual_block_hr": setup + float(item["Duration (Actual)"]) + cleanup,
        })
    return rows, rngs, sunday


def _sample_week_ne_v8(
    ne_params,
    split: str,
    instance_id: str,
    week_id: int,
    k: int,
    scenario_id: str,
) -> tuple[list[dict], list[np.random.Generator], float]:
    """Sample NE arrivals and actual durations for all seven week days."""
    split_id = config.SPLIT_IDS[split]
    instance_idx = sorted(config.TRAIN_INSTANCES).index(instance_id)
    ss = np.random.SeedSequence([config.BANK_SEED, split_id, instance_idx, week_id, k])
    ne_rng, breakdown_rng, elective_rng = (
        np.random.default_rng(child) for child in ss.spawn(3)
    )
    probabilities = np.asarray(ne_params.specialty_prob, dtype=float)
    positive = np.flatnonzero(probabilities > 0).astype(int)
    positive_probs = probabilities[positive]
    positive_probs = positive_probs / positive_probs.sum()
    surgery = ne_params.surgery_duration["by_specialty"]

    rows = []
    sunday_expected_blocks = []
    for j in range(7):
        day_index = 7 * (week_id - 1) + j
        n_day = int(ne_rng.poisson(ne_params.lambda_global_per_day))
        arrivals = ne_rng.uniform(0.0, 24.0, size=n_day)
        arrivals.sort()
        for n in range(n_day):
            spec_pos = int(ne_rng.choice(len(positive), p=positive_probs))
            specialty = positive[spec_pos] + 1
            setup = float(ne_rng.integers(0, 26) / 100.0)
            cleanup = float(ne_rng.integers(0, 26) / 100.0)
            params = surgery[str(specialty)]
            dur_expected = float(params["expected_hr"])
            dur_actual = float(ne_rng.lognormal(params["mu"], params["sigma"]))
            expected_block = setup + dur_expected + cleanup
            actual_block = setup + dur_actual + cleanup
            arrival_hr_of_day = float(arrivals[n])
            arrival_abs = 24.0 * day_index + arrival_hr_of_day
            if j == 6:
                sunday_expected_blocks.append(expected_block)
            rows.append({
                "scenario_id": scenario_id,
                "case_id": f"MC_{split}_I0_W{week_id}_K{k:04d}_D{j}_{n + 1:03d}",
                "source": "MC_NE",
                "day_index": day_index,
                "dow": j,
                "arrival_abs_hr": arrival_abs,
                "arrival_hr_of_day": arrival_hr_of_day,
                "specialty": specialty,
                "setup_hr": setup,
                "dur_expected_hr": dur_expected,
                "cleanup_hr": cleanup,
                "expected_block_hr": expected_block,
                "actual_block_hr": actual_block,
            })
    return rows, [ne_rng, breakdown_rng, elective_rng], sunday_expected_blocks


def sample_week_breakdowns(ne_params, week_id: int, k: int, split: str, scenario_id: str, *,
                           chain_idx=None, p: float | None = None) -> list[dict]:
    """Sample whole-day OR breakdowns for all seven days."""
    instance_id = scenario_id.split("_")[2]
    instance_idx = sorted(config.TRAIN_INSTANCES).index(instance_id) if chain_idx is None else int(instance_id[1:])
    ss = np.random.SeedSequence([
        config.BANK_SEED, config.SPLIT_IDS[split], instance_idx,
        *([] if chain_idx is None else [chain_idx]), week_id, k,
    ])
    _, breakdown_rng, _ = (np.random.default_rng(child) for child in ss.spawn(3))
    rows = []
    if p is None:
        params_path = config.NE_PARAMS_FILE.parent / "input_model" / "breakdown_params.json"
        with params_path.open(encoding="utf-8") as handle:
            p = float(json.load(handle)["p"])
    for j in range(7):
        day_index = 7 * (week_id - 1) + j
        for or_id in draw_closed_ors(breakdown_rng, p):
            rows.append({
                "scenario_id": scenario_id,
                "day_index": day_index,
                "dow": j,
                "or_id": or_id,
                "start_abs_hr": 24.0 * day_index,
                "end_abs_hr": 24.0 * (day_index + 1),
            })
    return rows


def _sample_week_breakdowns_v8(ne_params, week_id, scenario_id, rng):
    """Draw the legacy Monday–Saturday breakdowns for v8 bank reproduction."""
    rows = []
    for dow in range(6):
        day_index = 7 * (week_id - 1) + dow
        count = min(int(rng.poisson(ne_params.breakdown_rate_per_day)), 19)
        if count:
            chosen = rng.choice(np.asarray(ne_params.breakable_or_ids, dtype=int),
                                size=count, replace=False)
            for or_id in sorted(int(value) for value in chosen):
                rows.append({
                    "scenario_id": scenario_id,
                    "day_index": day_index,
                    "dow": dow,
                    "or_id": or_id,
                    "start_abs_hr": 24.0 * day_index,
                    "end_abs_hr": 24.0 * (day_index + 1),
                })
    return rows


def read_v9_schedule_manifest(manifest_path=None):
    """Check the 38 published schedules and the ER inputs before any bank writes."""
    manifest_path = Path(manifest_path or config.ROLLING_V9_MANIFEST)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest["passed"] or manifest["failed"]:
        raise ValueError("S3 rolling manifest did not pass")
    result, sources = {}, {}
    roles = {"train": (range(4), 5), "val": (range(4), 2), "test": (range(4, 6), 5)}
    for split, (instances, n) in roles.items():
        folder = config.DATA_PROCESSED_DIR / "er_chains" / split
        meta = json.loads((folder / "er_chains_meta.json").read_text(encoding="utf-8"))
        expected = {(f"I{i}", f"I{i}_R{r:02d}") for i in instances for r in range(n)}
        er = {(e["instance_id"], e["chain_id"]): e for e in meta["chains"]}
        rows = [row for row in manifest["schedules"] if row["input"]["split"] == split]
        if set(er) != expected or len(rows) != len(expected) or {(r["instance_id"],r["chain_id"]) for r in rows} != expected:
            raise ValueError(f"{split}: missing or duplicate rolling schedules")
        result[split] = []
        for row in sorted(rows, key=lambda r: (r["instance_id"], r["chain_id"])):
            instance, chain = row["instance_id"], row["chain_id"]
            entry = er[instance, chain]
            path = config.PROJECT_ROOT / row["path"]
            if (row["input"]["seed"] != entry["seed"]
                    or row["input"]["er_sha256"] != entry["sha256"]
                    or _sha256(folder / entry["file"]) != entry["sha256"]
                    or _sha256(path) != row["sha256"]):
                raise ValueError(f"{split}/{chain}: schedule or ER provenance mismatch")
            frame = pd.read_csv(path)
            loads = frame.groupby("week_id").duration_hr.sum().reindex(config.V9_BANK_WEEKS, fill_value=0.)
            deviation = float((loads / loads.mean() - 1).abs().max())
            if (not row["load_passed"] or not np.isfinite(deviation) or deviation > .1
                    or len(frame) != row["rows"] or frame.case_id.duplicated().any()
                    or set(frame.chain_id) != {chain} or set(frame.instance_id) != {instance}):
                raise ValueError(f"{split}/{chain}: invalid schedule or weekly load")
            result[split].append((instance, chain, entry["r"], path))
            sources[row["path"]] = row["sha256"]
        print(f"{split}: verified {len(rows)} schedules", flush=True)
    if len(manifest["schedules"]) != len(sources):
        raise ValueError("Unexpected schedules in the manifest")
    return result, sources


def generate_bank(
    splits: Iterable[str] = ("train", "val", "test"),
    out_dir: Path | str | None = None,
    *,
    v9: bool = False,
) -> Path:
    splits = tuple(splits)
    out_dir = Path(out_dir) if out_dir is not None else (config.SCENARIO_BANK_V9_DIR if v9 else config.SCENARIO_BANK_DIR)
    if v9:
        groups, sources = read_v9_schedule_manifest()
        simulation_file = config.NE_PARAMS_FILE.parent / "input_model" / "simulation_params.json"
        breakdown_file = simulation_file.with_name("breakdown_params.json")
        p = float(json.loads(breakdown_file.read_text(encoding="utf-8"))["p"])
        baseline_paths = {(split, instance, chain): path for split in splits for instance, chain, _, path in groups[split]}
    else:
        groups = {split: [(instance, None, None, path) for instance, path in sorted(config.TRAIN_INSTANCES.items())]
                  for split in splits}
        baseline_paths, p = config.TRAIN_INSTANCES, None
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Choose an empty bank output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    multi = MultiBaselineLoader(baseline_paths, verbose=False)
    all_scenarios: dict[str, list[dict]] = {}
    all_ne: dict[str, list[dict]] = {}
    all_breakdowns: dict[str, list[dict]] = {}
    all_elective: dict[str, list[dict]] = {}
    all_preview: dict[str, list[dict]] = {}
    episode_counts = {
        "train": config.EPISODES_TRAIN,
        "val": config.EPISODES_VAL,
        "test": config.EPISODES_TEST,
    }
    instance_count = len(config.TRAIN_INSTANCES)

    for split in splits:
        weeks = config.V9_BANK_WEEKS if v9 else bank_week_ids()
        k_split = config.V9_BANK_K[split] if v9 else math.ceil(episode_counts[split] / instance_count / len(weeks))
        all_scenarios[split] = []
        all_ne[split] = []
        all_breakdowns[split] = []
        all_elective[split] = []
        all_preview[split] = []

        for instance_id, chain_id, chain_idx, _ in groups[split]:
            loader = multi.for_instance(instance_id, split, chain_id)
            cases_by_week = {
                week_id: loader.get_week_cases(week_id)
                for week_id in weeks
            }
            instance_idx = int(instance_id[1:]) if v9 else sorted(config.TRAIN_INSTANCES).index(instance_id)
            for week_id in weeks:
                window_cases = loader.get_window_cases(168 * (week_id - 1), 168 * week_id + config.LOOKAHEAD_HR)
                for k in range(k_split):
                    chain_part = f"_R{chain_idx:02d}" if v9 else ""
                    scenario_id = f"MC_{split}_{instance_id}{chain_part}_W{week_id}_K{k:04d}"
                    seed_ss = np.random.SeedSequence([
                        config.BANK_SEED, config.SPLIT_IDS[split], instance_idx,
                        *([chain_idx] if v9 else []), week_id, k,
                    ])
                    seed_entropy = seed_ss.generate_state(4).tobytes().hex()
                    if v9:
                        ne_rows, _, _ = sample_week_ne(
                            ne_params, split, instance_id, week_id, k, scenario_id,
                            chain_idx=chain_idx,
                        )
                        breakdown_rows = sample_week_breakdowns(
                            ne_params, week_id, k, split, scenario_id,
                            chain_idx=chain_idx, p=p,
                        )
                    else:
                        ne_rows, rngs, _ = _sample_week_ne_v8(
                            ne_params, split, instance_id, week_id, k, scenario_id,
                        )
                        breakdown_rows = _sample_week_breakdowns_v8(
                            ne_params, week_id, scenario_id, rngs[1],
                        )

                    sunday_ne = [row for row in ne_rows if row["dow"] == 6]
                    sunday_rho = sum(row["expected_block_hr"] for row in sunday_ne) / 24.0
                    all_ne[split].extend(ne_rows)
                    all_breakdowns[split].extend(breakdown_rows)

                    for case in window_cases:
                        actual = elective_actual_block_hr(
                            (split, instance_id, week_id, k), case, chain_idx=chain_idx,
                        )
                        all_elective[split].append({
                            "scenario_id": scenario_id,
                            "case_id": case.case_id,
                            "actual_block_hr": actual,
                        })

                    for breakdown in breakdown_rows:
                        day_index = breakdown["day_index"]
                        or_id = breakdown["or_id"]
                        for case in cases_by_week.get(week_id, []):
                            if case.day_index != day_index or case.or_id != or_id:
                                continue
                            all_preview[split].append({
                                "scenario_id": scenario_id,
                                "day_index": day_index,
                                "or_id": or_id,
                                "case_id": case.case_id,
                                "specialty": case.specialty,
                                "surgeon_id": case.surgeon_id,
                                "start_hr": case.start_time_hr,
                                "duration_hr": case.duration_hr,
                            })

                    all_scenarios[split].append({
                        "scenario_id": scenario_id,
                        "split": split,
                        "instance_id": instance_id,
                        **({"chain_id": chain_id} if v9 else {}),
                        "week_id": week_id,
                        "k": k,
                        "seed_entropy": seed_entropy,
                        "n_ne": len([row for row in ne_rows]),
                        "n_ne_mon": sum(row["dow"] == 0 for row in ne_rows),
                        "n_ne_tue": sum(row["dow"] == 1 for row in ne_rows),
                        "n_ne_wed": sum(row["dow"] == 2 for row in ne_rows),
                        "n_ne_thu": sum(row["dow"] == 3 for row in ne_rows),
                        "n_ne_fri": sum(row["dow"] == 4 for row in ne_rows),
                        "n_ne_sat": sum(row["dow"] == 5 for row in ne_rows),
                        "n_ne_sun": len(sunday_ne),
                        "n_breakdowns": len(breakdown_rows),
                        "total_ne_expected_hr": sum(row["expected_block_hr"] for row in ne_rows),
                        "sunday_rho": sunday_rho,
                    })

    file_columns = {
        "scenarios": [
            "scenario_id", "split", "instance_id", "week_id", "k", "seed_entropy",
            "n_ne", "n_ne_mon", "n_ne_tue", "n_ne_wed", "n_ne_thu", "n_ne_fri",
            "n_ne_sat", "n_ne_sun", "n_breakdowns",
            "total_ne_expected_hr", "sunday_rho",
        ],
        "ne_cases": [
            "scenario_id", "case_id", "source", "day_index", "dow",
            "arrival_abs_hr", "arrival_hr_of_day", "specialty", "setup_hr",
            "dur_expected_hr", "cleanup_hr", "expected_block_hr", "actual_block_hr",
        ],
        "breakdowns": [
            "scenario_id", "day_index", "dow", "or_id", "start_abs_hr", "end_abs_hr",
        ],
        "elective_actual": [
            "scenario_id", "case_id", "actual_block_hr",
        ],
        "breakdown_ne_preview": [
            "scenario_id", "day_index", "or_id", "case_id", "specialty",
            "surgeon_id", "start_hr", "duration_hr",
        ],
    }
    if v9:
        file_columns["scenarios"].insert(3, "chain_id")
    paths = {}
    hash_files = {}
    row_counts = {}
    for split in splits:
        for name, suffix, rows in (
            ("scenarios", "scenarios", all_scenarios[split]),
            ("ne_cases", "ne_cases", all_ne[split]),
            ("breakdowns", "breakdowns", all_breakdowns[split]),
            ("elective_actual", "elective_actual", all_elective[split]),
            ("breakdown_ne_preview", "breakdown_ne_preview", all_preview[split]),
        ):
            path = out_dir / f"{suffix}_{split}.csv"
            pd.DataFrame(rows, columns=file_columns[name]).to_csv(
                path, index=False, lineterminator="\n", float_format="%.10f"
            )
            paths[(split, name)] = path
            hash_files[f"{suffix}_{split}.csv"] = _sha256(path)
            row_counts[f"{suffix}_{split}.csv"] = len(rows)

    bank_meta = {
        "ne_params_hash": _sha256(config.NE_PARAMS_FILE),
        "baseline_hash": _sha256(config.TRAIN_INSTANCES[sorted(config.TRAIN_INSTANCES)[0]]),
        "BANK_SEED": config.BANK_SEED,
        "SPLIT_IDS": config.SPLIT_IDS,
        "BANK_WEEKS": config.BANK_WEEKS,
        "K": {
            "train": math.ceil(config.EPISODES_TRAIN / instance_count / len(bank_week_ids())),
            "val": math.ceil(config.EPISODES_VAL / instance_count / len(bank_week_ids())),
            "test": math.ceil(config.EPISODES_TEST / instance_count / len(bank_week_ids())),
        },
        "LOOKAHEAD_HR": config.LOOKAHEAD_HR,
        "file_hashes": hash_files,
        "row_counts": row_counts,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if v9:
        bank_meta.update(
            bank_version=9, BANK_WEEKS="1-10", R=5, K=config.V9_BANK_K,
            schedule_hashes=sources, manifest_sha256=_sha256(config.ROLLING_V9_MANIFEST),
            simulation_params_sha256=_sha256(simulation_file), breakdown_params_sha256=_sha256(breakdown_file),
        )
    meta_path = out_dir / "bank_meta.json"
    meta_path.write_text(json.dumps(bank_meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def write_bank_report(out_dir: Path) -> None:
    report_dir = config.RESULTS_DIR / "step2_scenario_bank"
    report_dir.mkdir(parents=True, exist_ok=True)
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    lines = ["# I0 Scenario Bank Report", ""]
    train_counts = None
    for split in ("train", "val", "test"):
        scenarios = pd.read_csv(out_dir / f"scenarios_{split}.csv")
        ne = pd.read_csv(out_dir / f"ne_cases_{split}.csv")
        breakdowns = pd.read_csv(out_dir / f"breakdowns_{split}.csv")
        elective = pd.read_csv(out_dir / f"elective_actual_{split}.csv")
        preview = pd.read_csv(out_dir / f"breakdown_ne_preview_{split}.csv")

        if split == "train":
            train_counts = Counter(
                sum(1 for _ in group)
                for _, group in ne.groupby(["scenario_id", "day_index"])
            )

        lines += [
            f"## Split: {split}",
            f"- scenarios: {len(scenarios)}",
            f"- NE cases: {len(ne)}",
            f"- OR breakdown rows: {len(breakdowns)}",
            f"- elective actual rows: {len(elective)}",
            f"- preview BREAKDOWN_NE rows: {len(preview)}",
            "",
        ]

        n_by_day = ne.groupby(["scenario_id", "day_index"]).size()
        mean_n = n_by_day.mean()
        var_n = n_by_day.var(ddof=1)
        var_mean = var_n / mean_n
        lines.extend([
            "### NE per day",
            f"- mean={mean_n:.4f}, variance={var_n:.4f}, variance/mean={var_mean:.4f}",
        ])
        dow_mean = ne.groupby(["scenario_id", "dow"]).size()
        lines.append("- mean NE cases / day by weekday:")
        for j in range(7):
            count = float(dow_mean.xs(j, level="dow").mean()) if j in dow_mean.index.get_level_values("dow") else 0.0
            lines.append(f"  - j={j}: {count:.4f}")

        arrivals = ne["arrival_hr_of_day"].to_numpy()
        if len(arrivals):
            try:
                from scipy.stats import kstest
                ks_p = float(kstest(arrivals, "uniform", args=(0.0, 24.0)).pvalue)
                ks_method = "SciPy K-S"
            except Exception:
                values = np.sort(arrivals / 24.0)
                n = len(values)
                cdf = np.arange(1, n + 1) / n
                d = max(
                    np.max(cdf - values),
                    np.max(values - np.arange(0, n) / n),
                )
                lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
                ks_p = 2 * sum(
                    (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
                    for k in range(1, 101)
                )
                ks_p = min(1.0, max(0.0, float(ks_p)))
                ks_method = "numpy fallback"
            lines.extend([
                f"### Arrival K-S ({ks_method})",
                f"- p-value={ks_p:.6g}",
            ])

        lines.extend([
            "### Specialty frequency",
            "| Specialty | frequency | expected probability | absolute difference |",
            "|---:|---:|---:|---:|",
        ])
        max_diff = 0.0
        for spec in range(1, 28):
            if ne_params.specialty_prob[spec - 1] <= 0:
                continue
            freq = (ne["specialty"] == spec).mean()
            prob = ne_params.specialty_prob[spec - 1]
            diff = abs(freq - prob)
            max_diff = max(max_diff, diff)
            lines.append(f"| {spec} | {freq:.4f} | {prob:.4f} | {diff:.4f} |")
        lines.append(f"- maximum absolute difference: {max_diff:.4f}")

        mean_setup = ne["setup_hr"].mean()
        mean_cleanup = ne["cleanup_hr"].mean()
        mean_expected = ne["expected_block_hr"].mean()
        mean_actual = ne["actual_block_hr"].mean()
        sunday = scenarios["sunday_rho"]
        lines.extend([
            "### NE durations",
            f"- mean setup={mean_setup:.4f}, mean cleanup={mean_cleanup:.4f}",
            f"- mean expected block={mean_expected:.4f}, mean actual block={mean_actual:.4f}",
            f"- Sunday rho mean={sunday.mean:.4f}" if False else f"- Sunday rho mean={sunday.mean():.4f}",
            f"- P(rho > 1)={float((sunday > 1).mean()):.4f}",
        ])

        if (sunday.mean() > 1):
            lines.append("- OR 21 quá tải chủ nhật; ca NE sẽ chuyển sang thứ Hai (quy tắc cứng 5), giới hạn năng lực không phải lỗi.")

        day_instances = len(scenarios) * 6
        breakdown_occurrences = breakdowns.shape[0]
        rate = breakdown_occurrences / day_instances
        occurrence_days = breakdowns[["scenario_id", "day_index"]].drop_duplicates().shape[0]
        lines.extend([
            "### OR breakdowns",
            f"- breakdown rate={rate:.5f}",
            f"- số ngày có ≥ 1 OR hỏng / số ngày: {occurrence_days}/{day_instances}",
            f"- breakdown K_d distribution={breakdowns.groupby(['scenario_id','day_index']).size().value_counts().sort_index().to_dict()}",
        ])

        consecutive = 0
        for (scenario_id, or_id), group in breakdowns.groupby(["scenario_id", "or_id"]):
            days = sorted(group["day_index"].unique())
            consecutive += sum(b == a + 1 for a, b in zip(days, days[1:]))
        lines.append(f"- adjacent-day same-OR breakdown counts: {consecutive}")

        preview_by_scenario = preview.groupby("scenario_id").size().reindex(scenarios["scenario_id"], fill_value=0)
        lines.append(f"- average elective cases affected per scenario: {preview_by_scenario.mean():.4f}")
        if len(breakdowns):
            lines.append(f"- average affected cases per OR breakdown: {len(preview) / len(breakdowns):.4f}")

        mean_ne_expected_per_day = ne["expected_block_hr"].sum() / (len(scenarios) * 7)
        lines.append(f"- mean NE expected block hours per day: {mean_ne_expected_per_day:.4f}")

        baseline = pd.read_csv(config.TRAIN_INSTANCES[sorted(config.TRAIN_INSTANCES)[0]])
        baseline_duration = baseline.set_index("case_id")["duration_hr"]
        elective_map = elective.copy()
        elective_map["duration_hr"] = elective_map["case_id"].map(baseline_duration)
        expected_mean = elective_map["duration_hr"].mean()
        actual_mean = elective_map["actual_block_hr"].mean()
        lines.extend([
            "### Elective actual durations",
            f"- mean actual / mean expected duration: {actual_mean:.4f} / {expected_mean:.4f}",
            f"- relative difference: {(actual_mean - expected_mean) / expected_mean:.4%}",
        ])
        elective_map["specialty"] = elective_map["case_id"].map(
            baseline.set_index("case_id")["specialty"]
        )
        for spec, group in elective_map.groupby("specialty"):
            if len(group) >= 100:
                spec_actual = group["actual_block_hr"].mean()
                spec_expected = group["duration_hr"].mean()
                lines.append(
                    f"- Specialty {int(spec)}: actual {spec_actual:.4f}, expected {spec_expected:.4f}, "
                    f"difference {(spec_actual - spec_expected) / spec_expected:.4%}"
                )

        if split == "train":
            hist_path = report_dir / "I0_bank_ne_per_day_hist.png"
            plt.figure(figsize=(8, 5))
            values = n_by_day.to_numpy()
            plt.hist(values, bins=range(int(values.max()) + 2), density=True, alpha=0.75)
            x = np.arange(0, int(values.max()) + 1)
            from math import exp, factorial
            poisson = [(ne_params.lambda_global_per_day ** n) * exp(-ne_params.lambda_global_per_day) / factorial(n) for n in x]
            plt.plot(x, poisson, "r-", label=f"Poisson({ne_params.lambda_global_per_day:.4f})")
            plt.xlabel("NE cases per day")
            plt.ylabel("Density")
            plt.legend()
            plt.tight_layout()
            plt.savefig(hist_path, dpi=160)
            plt.close()

    report_path = report_dir / "I0_scenario_bank_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--publish-runtime-params", action="store_true")
    args = parser.parse_args()
    if args.publish_runtime_params:
        source = config.DATA_PROCESSED_DIR / "input_model" / "simulation_params.json"
        artifact = {"simulation_params_sha256": _sha256(source), "specialties": _v9_inputs()["NE"]["spec"]}
        path = config.NE_V9_RUNTIME_FILE
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != artifact:
                raise FileExistsError(f"Existing runtime parameters differ: {path}")
        else:
            with path.open("x", encoding="utf-8") as handle:
                json.dump(artifact, handle, indent=2)
        if not args.build:
            return 0
    if not args.build:
        parser.print_help()
        return 0
    if not args.publish_runtime_params:
        parser.error("Use --build --publish-runtime-params to publish the matching runtime parameters")
    out_dir = generate_bank(v9=True)
    print(f"Wrote Monte Carlo bank to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
