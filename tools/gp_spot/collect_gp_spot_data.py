"""Collect spot-level free-window (6 features -> true tau) rows for the spot GP (Prompt 08B B2 + 08B2).

Changes in 08B2:
  - Uses physical free-time ``tau_real = max(seg_start, end_real) - t`` (no opening-hours push).
  - Drops windows whose OR has a true breakdown on the window's day (``n_drop_true_breakdown``).
  - Records ``n_windows_at_t`` (all active specialties, ``n_ahead > 0``) and ``n_unique_feat_at_t``
    in the pool CSV to measure real decision-point load.
  - Default targets: 1,500 train (300/bin), 2,000 val (400/bin).

Usage:
    python tools/gp_spot/collect_gp_spot_data.py --split train --n-rows 1500 --max-weeks 160
    python tools/gp_spot/collect_gp_spot_data.py --split val   --n-rows 2000 --max-weeks 160
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader, MultiBaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.ne_runtime import load_ne_runtime
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.policies.random_policy import RandomPolicy
from ot_ppo.predict.pwait.gp_spot_model import GP_SPOT_FEATURES
from ot_ppo.predict.pwait.spot_windows import compute_running_info, enumerate_windows
from ot_ppo.predict.resource_index import ResourceIndex, get_static_tables
from ot_ppo.predict.tau_actual import compute_window_tau_actual, scenario_breakdowns_by_day  # offline only
from ot_ppo.scenario.providers import FileScenarioProvider

BINS = [(-1e-9, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 12.0 + 1e-9)]
BIN_LABELS = ["[0, 1]", "(1, 2]", "(2, 4]", "(4, 8]", "(8, 12]"]


def stratified_sample(df: pd.DataFrame, n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Stratified sample across the 5 tau_plan bins; shortfalls redistributed evenly without duplicates."""
    if len(df) <= n_rows:
        return df.reset_index(drop=True)
    bin_dfs = [df[(df["tau_plan"] > lo) & (df["tau_plan"] <= hi)] for lo, hi in BINS]
    takes = [0] * len(BINS)
    remaining = n_rows
    active = list(range(len(BINS)))
    while remaining > 0 and active:
        quota = max(1, remaining // len(active))
        next_active = []
        for idx in active:
            avail = len(bin_dfs[idx]) - takes[idx]
            add = min(avail, quota, remaining)
            takes[idx] += add
            remaining -= add
            if len(bin_dfs[idx]) - takes[idx] > 0:
                next_active.append(idx)
            if remaining == 0:
                break
        if next_active == active and quota == 0:
            break
        active = next_active

    parts = [
        bin_dfs[idx].sample(n=takes[idx], random_state=int(rng.integers(1 << 31)))
        for idx in range(len(BINS)) if takes[idx] > 0
    ]
    got = pd.concat(parts)
    return got.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)


def _active_spots_and_mult(
    static: StaticParams, ne_params, *, active_specialties=None
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], dict[tuple[int, int], int]]:
    """Union of (r, h) spots across specialties with lambda_s > 0, reserve subset, and specialty multiplicity."""
    tbl = get_static_tables(static)
    spot_mult: dict[tuple[int, int], int] = {}
    for s in range(1, config.N_SPECIALTY + 1):
        if active_specialties is not None:
            if s not in active_specialties:
                continue
        elif (s - 1 >= len(ne_params.lambda_s_per_hr)
              or float(ne_params.lambda_s_per_hr[s - 1]) <= 0.0
              or str(s) not in ne_params.surgery_duration["by_specialty"]):
            continue
        for r in tbl.spec_ors[s]:
            for h in tbl.spec_surgeons[s]:
                key = (int(r), int(h))
                spot_mult[key] = spot_mult.get(key, 0) + 1
    all_spots = sorted(spot_mult)
    res_spots = [sp for sp in all_spots if sp[0] in config.RESERVED_ORS]
    return all_spots, res_spots, spot_mult


def _record_spot_moment(
    records: list[dict],
    drop_counter: list[int],
    schedule,
    t: float,
    public_breakdowns: set[int],
    truth_days: dict[int, set[int]],
    static: StaticParams,
    tbl,
    all_spots: list[tuple[int, int]],
    res_spots: list[tuple[int, int]],
    spot_mult: dict[tuple[int, int], int],
    moment: str,
    max_spots: int,
    h_horizon: float,
    rng: np.random.Generator,
) -> None:
    if not all_spots:
        return
    n_pick = min(max_spots, len(all_spots))
    chosen_idx = rng.choice(len(all_spots), size=n_pick, replace=False)
    chosen_spots = [all_spots[int(i)] for i in chosen_idx]
    if res_spots and not any(r in config.RESERVED_ORS for r, _ in chosen_spots):
        res_pick = res_spots[int(rng.integers(len(res_spots)))]
        chosen_spots[-1] = res_pick
    chosen_set = set(chosen_spots)

    index = ResourceIndex.from_schedule(schedule, t)
    by_day = {int(t // 24): set(public_breakdowns)}
    running_ids, ov_or, ov_sg = compute_running_info(schedule, t)

    day = int(math.floor(t / 24.0))
    hour = float(t - 24.0 * day)
    sunday = 1.0 if (day % 7 == 6) else 0.0

    n_windows_at_t = 0
    unique_feats: set[tuple[float, float, float, float, float, float]] = set()
    chosen_windows = []
    for r, h in all_spots:
        ws = enumerate_windows(
            index,
            r,
            h,
            t,
            h_horizon,
            static,
            by_day,
            _tbl=tbl,
            _running_ids=running_ids,
            _overdue_or=ov_or,
            _overdue_sg=ov_sg,
        )
        ahead_ws = [w for w in ws if w.n_ahead > 0 and w.a_plan <= t + h_horizon + 1e-9]
        if ahead_ws:
            n_windows_at_t += spot_mult[(r, h)] * len(ahead_ws)
            for w in ahead_ws:
                unique_feats.add((
                    round(float(w.a_plan - t), 6),
                    round(float(w.n_ahead), 6),
                    round(float(w.sigma_ahead), 6),
                    round(float(w.overdue), 6),
                    round(hour, 6),
                    sunday,
                ))
            if (r, h) in chosen_set:
                chosen_windows.extend(ahead_ws)

    n_unique_at_t = len(unique_feats)
    if not chosen_windows:
        return
    reals = compute_window_tau_actual(schedule, t, truth_days, static, chosen_windows)
    for w, tau_real in zip(chosen_windows, reals):
        if tau_real is None:
            drop_counter[0] += 1
            continue
        records.append({
            "tau_plan": float(w.a_plan - t),
            "n_ahead": float(w.n_ahead),
            "sigma_ahead": float(w.sigma_ahead),
            "overdue": float(w.overdue),
            "hour": hour,
            "sunday": sunday,
            "tau_real": float(tau_real),
            "k": int(w.k),
            "moment": moment,
            "n_windows_at_t": int(n_windows_at_t),
            "n_unique_feat_at_t": int(n_unique_at_t),
        })


def collect(
    split: str,
    n_rows: int,
    pool_rows: int,
    max_weeks: int,
    seed: int,
    max_spots: int = 6,
    h_horizon: float = 12.0,
    verbose: bool = True,
    meta_out: dict | None = None,
    v9: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    bank = config.SCENARIO_BANK_V9_DIR if v9 else config.SCENARIO_BANK_DIR
    provider = FileScenarioProvider(bank).load_bank(bank, split)
    tbl = get_static_tables(static)
    if v9:
        from tools.data_prep.build_bank_v9 import read_v9_schedule_manifest

        groups, schedules = read_v9_schedule_manifest()
        bank_meta = json.loads((bank / "bank_meta.json").read_text(encoding="utf-8"))
        if bank_meta["schedule_hashes"] != schedules:
            raise ValueError("Published schedule hashes differ from the GP input bank")
        multi = MultiBaselineLoader({(split, instance, chain): path for instance,chain,_,path in groups[split]})
        active = {int(s) for s, spec in load_ne_runtime()["specialties"].items() if spec["lam"] > 0}
    else:
        loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
        active = None
    all_spots, res_spots, spot_mult = _active_spots_and_mult(static, ne_params, active_specialties=active)

    all_scenarios = list(provider.iter_split(split))
    perm = rng.permutation(len(all_scenarios))
    scenarios = [all_scenarios[int(i)] for i in perm]
    instances = sorted({s.instance_id for s in scenarios})
    if v9:
        if instances != ["I0", "I1", "I2", "I3"] or any(n % 4 for n in (n_rows, pool_rows, max_weeks)):
            raise ValueError("V9 collection requires four instances and budgets divisible by four")
        scenarios = [s for instance in instances for s in
                     [candidate for candidate in scenarios if candidate.instance_id == instance][:max_weeks//4]]
    by_instance = {instance: [] for instance in instances}

    records: list[dict] = []
    drop_counter = [0]
    t_start = time.time()

    for w, scenario in enumerate(scenarios):
        if v9:
            records = by_instance[scenario.instance_id]
            row_limit = pool_rows // 4
            if len(records) >= row_limit:
                continue
            loader = multi.for_scenario(scenario)
        else:
            row_limit = pool_rows
            if w >= max_weeks or len(records) >= row_limit:
                break
        env = WeekOREnv(loader, static, provider, seed=seed + w, predictor=None)
        obs, _ = env.reset(options={"scenario": scenario})
        open_sched = OpenSchedulingPolicy(env.omega_max)
        rand = RandomPolicy(seed=seed + w)
        truth_days = scenario_breakdowns_by_day(scenario)
        seen_days: set[int] = set()

        while not env.terminated and len(records) < row_limit:
            day = int(env.t_now // 24)
            if day not in seen_days:
                seen_days.add(day)
                _record_spot_moment(
                    records, drop_counter, env.schedule, 24.0 * day, env.public_breakdowns,
                    truth_days, static, tbl, all_spots, res_spots, spot_mult,
                    "0800", max_spots, h_horizon, rng,
                )

            _record_spot_moment(
                records, drop_counter, env.schedule, env.t_now, env.public_breakdowns,
                truth_days, static, tbl, all_spots, res_spots, spot_mult,
                "before", max_spots, h_horizon, rng,
            )

            action = open_sched.select(obs) if rng.random() < 0.5 else rand.select_action(obs["action_mask"])
            if not np.asarray(obs["action_mask"])[action]:
                action = int(np.flatnonzero(obs["action_mask"])[0])
            obs, _r, _term, _trunc, _info = env.step(action)

        if v9 and len(records) > row_limit:
            del records[row_limit:]
        if verbose and ((w + 1) % 10 == 0 or w == 0 or len(records) >= row_limit):
            print(
                f"[{split}] week {w + 1} ({scenario.scenario_id}): {len(records)} pool rows ({time.time() - t_start:.1f}s)",
                flush=True,
            )

    cols = GP_SPOT_FEATURES + ["tau_real", "k", "moment", "n_windows_at_t", "n_unique_feat_at_t"]
    if v9:
        pools = [pd.DataFrame.from_records(rows, columns=cols).assign(instance_id=i)
                 for i,rows in by_instance.items()]
        if any(len(pool) < pool_rows // 4 for pool in pools):
            raise RuntimeError(f"Could not fill GP pool quotas: {dict(zip(instances, map(len,pools)))}")
        pool_df = pd.concat(pools, ignore_index=True)
        sampled_meta = pd.concat([stratified_sample(pool,n_rows//4,rng) for pool in pools], ignore_index=True)
        if sampled_meta.groupby("instance_id").size().to_dict() != {i:n_rows//4 for i in instances}:
            raise RuntimeError("Could not fill the final GP sample quotas")
    else:
        pool_df = pd.DataFrame.from_records(records, columns=cols)
        sampled_meta = stratified_sample(pool_df, n_rows, rng)
    final_df = sampled_meta[GP_SPOT_FEATURES + ["tau_real", "k"] + (["instance_id"] if v9 and split=="val" else [])].copy()

    if meta_out is not None:
        nw = pool_df["n_windows_at_t"].values
        nu = pool_df["n_unique_feat_at_t"].values
        meta_out.update({
            "split": split,
            "n_pool": len(pool_df),
            "n_sampled": len(final_df),
            **({"pool_by_instance":pool_df.groupby("instance_id").size().to_dict(),
                "sample_by_instance":sampled_meta.groupby("instance_id").size().to_dict(),
                "bank_manifest_sha256":bank_meta["manifest_sha256"]} if v9 else {}),
            "n_drop_true_breakdown": int(drop_counter[0]),
            "n_windows_at_t": {
                "p50": float(np.percentile(nw, 50)) if len(nw) else 0.0,
                "p90": float(np.percentile(nw, 90)) if len(nw) else 0.0,
                "max": int(nw.max()) if len(nw) else 0,
            },
            "n_unique_feat_at_t": {
                "p50": float(np.percentile(nu, 50)) if len(nu) else 0.0,
                "p90": float(np.percentile(nu, 90)) if len(nu) else 0.0,
                "max": int(nu.max()) if len(nu) else 0,
            },
        })
    return final_df, pool_df, sampled_meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--n-rows", type=int, default=None)
    ap.add_argument("--pool-rows", type=int, default=15000)
    ap.add_argument("--max-weeks", type=int, default=160)
    ap.add_argument("--max-spots", type=int, default=6)
    ap.add_argument("--horizon", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--v9", action="store_true")
    args = ap.parse_args()

    n_rows = args.n_rows if args.n_rows is not None else (1500 if args.split == "train" else 2000)
    out = args.out or (config.DATA_PROCESSED_DIR / "gp_spot" / f"gp_spot_{args.split}.csv")
    pool_out = out.parent / f"_pool_spot_{args.split}.csv"
    meta_path = out.parent / f"collect_meta_{args.split}.json"
    if args.v9 and (not args.out or any(path.exists() for path in (out,pool_out,meta_path))):
        ap.error("--v9 requires an explicit output path with no existing split artifacts")
    eff_seed = args.seed + (0 if args.split == "train" else 1000)

    meta: dict = {}
    final_df, pool_df, sampled_meta = collect(
        args.split,
        n_rows,
        args.pool_rows,
        args.max_weeks,
        eff_seed,
        max_spots=args.max_spots,
        h_horizon=args.horizon,
        meta_out=meta,
        v9=args.v9,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pool_df.to_csv(pool_out, index=False, lineterminator="\n", float_format="%.10f")
    final_df.to_csv(out, index=False, lineterminator="\n", float_format="%.10f")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    diff = pool_df["tau_real"].values - pool_df["tau_plan"].values
    print(f"Wrote pool {len(pool_df)} rows to {pool_out}")
    print(f"Wrote {len(final_df)} rows to {out}")
    print(f"n_drop_true_breakdown = {meta['n_drop_true_breakdown']}")
    print(f"Load n_windows_at_t: {meta['n_windows_at_t']} | n_unique_feat_at_t: {meta['n_unique_feat_at_t']}")
    print(f"tau_real max={pool_df['tau_real'].max():.4f}h, tau_real-tau_plan min={diff.min():.4f}h p95={np.percentile(diff,95):.4f}h p99={np.percentile(diff,99):.4f}h max={diff.max():.4f}h")
    print("Pool moment counts:", pool_df["moment"].value_counts().to_dict())
    print("Sampled moment counts:", sampled_meta["moment"].value_counts().to_dict())
    print("Sampled k counts:", final_df["k"].value_counts().sort_index().to_dict())
    for (lo, hi), label in zip(BINS, BIN_LABELS):
        c_pool = int(((pool_df["tau_plan"] > lo) & (pool_df["tau_plan"] <= hi)).sum())
        c_samp = int(((final_df["tau_plan"] > lo) & (final_df["tau_plan"] <= hi)).sum())
        print(f"  bin {label}: pool={c_pool}, sampled={c_samp}")

    n_14h = int(((diff >= 13.5) & (diff <= 14.5)).sum())
    n_ge_60 = int((diff >= 60.0).sum())
    print(f"Step-jump check (08B2 1c): count in [13.5, 14.5]h = {n_14h} / {len(diff)} ({100.0 * n_14h / max(1, len(diff)):.2f}%), count >= 60h = {n_ge_60}")
    if n_ge_60 > 0 or (len(diff) >= 500 and n_14h / len(diff) > 0.02):
        print("STOP: step-jump cluster detected in tau_real - tau_plan!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
