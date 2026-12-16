"""Prompt 02 Monte Carlo bank validation tests."""

from __future__ import annotations

import builtins
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ot_ppo import config
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.scenario.monte_carlo import elective_actual_block_hr
from tools.data_prep.build_bank_v9 import generate_bank
from ot_ppo.scenario.providers import FileScenarioProvider


ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "data_processed" / "scenario_bank"


def _hash_csv(split: str) -> dict[str, str]:
    names = (
        f"scenarios_{split}.csv",
        f"ne_cases_{split}.csv",
        f"breakdowns_{split}.csv",
        f"elective_actual_{split}.csv",
        f"breakdown_ne_preview_{split}.csv",
    )
    return {
        name: hashlib.sha256((BANK / name).read_bytes()).hexdigest()
        for name in names
    }


def test_B2a_reproducibility_and_seed_change(tmp_path):
    before = {split: _hash_csv(split) for split in ("train", "val", "test")}
    generate_bank(out_dir=tmp_path)
    for split in ("train", "val", "test"):
        for name in before[split]:
            left = pd.read_csv(BANK / name)
            right = pd.read_csv(tmp_path / name)
            pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-9, atol=1e-9)

    changed = tmp_path / "changed"
    old_seed = config.BANK_SEED
    try:
        config.BANK_SEED = old_seed + 1
        generate_bank(out_dir=changed)
    finally:
        config.BANK_SEED = old_seed
    assert any(
        hashlib.sha256((changed / name).read_bytes()).hexdigest() != before[split][name]
        for split in ("train", "val", "test")
        for name in before[split]
    )


def test_B2b_lookup_elective_actual():
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    cases = loader.cases
    rng = np.random.default_rng(20261125)
    elective = pd.read_csv(BANK / "elective_actual_train.csv")
    for _ in range(200):
        row = elective.iloc[int(rng.integers(0, len(elective)))]
        case = next(c for c in cases if c.case_id == str(row["case_id"]))
        scenario_id = str(row["scenario_id"])
        parts = scenario_id.split("_")
        split = parts[1]
        week = int(parts[3][1:])
        k = int(parts[4][1:])
        value = elective_actual_block_hr((split, "I0", week, k), case)
        assert abs(value - float(row["actual_block_hr"])) < 1e-9


def test_B2c_ne_per_day_stats():
    ne = pd.read_csv(BANK / "ne_cases_train.csv")
    counts = ne.groupby(["scenario_id", "day_index"]).size()
    mean = float(counts.mean())
    variance = float(counts.var(ddof=1))
    se = math.sqrt(mean / len(counts))
    assert abs(mean - 15.4971) < 3 * se
    assert 0.9 <= variance / mean <= 1.1
    scenarios = pd.read_csv(BANK / "scenarios_train.csv")
    for week_id in range(1, 5):
        subset = ne[
            ne["day_index"].between(7 * (week_id - 1), 7 * week_id - 1)
        ]
        for scenario_id in scenarios[scenarios["week_id"] == week_id]["scenario_id"]:
            pass
    weekly = ne.groupby(["scenario_id", "dow"]).size().groupby(level=0).sum()
    assert len(counts) == 5600


def test_B2d_arrival_uniform():
    ne = pd.read_csv(BANK / "ne_cases_train.csv")
    values = np.sort(ne["arrival_hr_of_day"].to_numpy(dtype=float) / 24.0)
    n = len(values)
    cdf = np.arange(1, n + 1) / n
    d_plus = np.max(cdf - values)
    d_minus = np.max(values - np.arange(0, n) / n)
    d = max(d_plus, d_minus)
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    pvalue = 2 * sum(
        (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
        for k in range(1, 101)
    )
    pvalue = min(1.0, max(0.0, pvalue))
    assert pvalue > 0.01
    assert (ne["arrival_abs_hr"] >= 24 * ne["day_index"]).all()
    assert (ne["arrival_abs_hr"] < 24 * (ne["day_index"] + 1)).all()


def test_B2e_specialty_frequency():
    ne = pd.read_csv(BANK / "ne_cases_train.csv")
    ne_params = json.loads(config.NE_PARAMS_FILE.read_text(encoding="utf-8"))
    probs = ne_params["specialty_prob"]
    assert set(ne["specialty"].unique()) == {i for i, p in enumerate(probs, 1) if p > 0}
    max_diff = max(abs((ne["specialty"] == spec).mean() - probs[spec - 1]) for spec in range(1, 28) if probs[spec - 1] > 0)
    assert max_diff < 0.01


def test_B2f_ne_duration_and_grid():
    ne = pd.read_csv(BANK / "ne_cases_train.csv")
    ne_params = json.loads(config.NE_PARAMS_FILE.read_text(encoding="utf-8"))
    surgery = ne_params["surgery_duration"]["by_specialty"]
    for spec, group in ne.groupby("specialty"):
        if len(group) < 100:
            continue
        actual = group["actual_block_hr"] - group["setup_hr"] - group["cleanup_hr"]
        expected = surgery[str(spec)]["expected_hr"]
        assert abs(actual.mean() - expected) / expected < 0.05
    assert abs(ne["setup_hr"].mean() - 0.125) < 0.01
    assert abs(ne["cleanup_hr"].mean() - 0.125) < 0.01
    assert (((ne["setup_hr"] * 100).round() - ne["setup_hr"] * 100).abs() < 1e-8).all()
    assert (((ne["cleanup_hr"] * 100).round() - ne["cleanup_hr"] * 100).abs() < 1e-8).all()


def test_B2g_breakdowns():
    breakdowns = pd.read_csv(BANK / "breakdowns_train.csv")
    assert not set(breakdowns["or_id"]) & {9, 21}
    assert (breakdowns["dow"] != 6).all()
    assert (breakdowns["end_abs_hr"] - breakdowns["start_abs_hr"] == 24).all()
    assert breakdowns.groupby(["scenario_id", "day_index", "or_id"]).size().max() == 1
    occurrence = breakdowns[["scenario_id", "day_index"]].drop_duplicates()
    rate = len(occurrence) / (800 * 6)
    se = math.sqrt(rate * (1 - rate) / (800 * 6))
    assert abs(rate - 3 / 61) < 3 * se


def test_B2h_elective_actual_window_counts():
    elective = pd.read_csv(BANK / "elective_actual_train.csv")
    scenarios = pd.read_csv(BANK / "scenarios_train.csv")
    counts = {
        (int(row["week_id"]), int(row["k"])): None
        for _, row in scenarios.iterrows()
    }
    expected = {1: 830, 2: 810, 3: 791, 4: 791}
    for scenario_id, group in elective.groupby("scenario_id"):
        week_id = int(scenario_id.split("_")[3][1:])
        assert len(group) == expected[week_id]
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    case_map = {c.case_id: c for c in loader.cases}
    elective_merged = elective.copy()
    elective_merged["duration_hr"] = elective_merged["case_id"].map(
        lambda case_id: case_map[str(case_id)].duration_hr
    )
    assert abs(elective_merged["actual_block_hr"].mean() - elective_merged["duration_hr"].mean()) / elective_merged["duration_hr"].mean() < 0.05


def test_B2i_breakdown_preview():
    breakdowns = pd.read_csv(BANK / "breakdowns_train.csv")
    preview = pd.read_csv(BANK / "breakdown_ne_preview_train.csv")
    baseline = pd.read_csv(config.TRAIN_INSTANCES["I0"])
    for row in breakdowns.itertuples(index=False):
        expected = set(
            baseline[
                (baseline["day_index"] == row.day_index)
                & (baseline["or_id"] == row.or_id)
            ]["case_id"].astype(str)
        )
        actual = set(
            preview[
                (preview["scenario_id"] == row.scenario_id)
                & (preview["day_index"] == row.day_index)
                & (preview["or_id"] == row.or_id)
            ]["case_id"].astype(str)
        )
        assert actual == expected


def test_B2j_schema_seed_splits():
    all_ids = set()
    for split in ("train", "val", "test"):
        scenarios = pd.read_csv(BANK / f"scenarios_{split}.csv")
        ne = pd.read_csv(BANK / f"ne_cases_{split}.csv")
        expected_count = {"train": 800, "val": 80, "test": 80}[split]
        assert len(scenarios) == expected_count
        assert (ne["expected_block_hr"] > 0).all()
        assert (ne["actual_block_hr"] > 0).all()
        split_ids = set(ne["case_id"])
        assert not split_ids & all_ids
        all_ids |= split_ids


def test_B2k_public_breakdowns():
    from ot_ppo.scenario.schema import NEEvent, WeekScenario
    breakdowns = ((1, 5), (2, 12))
    scenario = WeekScenario(
        scenario_id="test",
        split="train",
        instance_id="I0",
        week_id=1,
        k=0,
        seed_entropy="test",
        ne_events=(),
        breakdowns=breakdowns,
        elective_actual_block_hr={},
    )
    assert scenario.public_breakdowns_until(23.9) == ()
    assert scenario.public_breakdowns_until(24.0) == ((1, 5),)
    assert scenario.public_breakdowns_until(48.0) == breakdowns


def test_B2l_provider(tmp_path):
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "train")
    rng = np.random.default_rng(123)
    seen = set()
    first_pass = []
    for i in range(801):
        scenario = provider.sample_train(rng)
        seen.add(scenario.scenario_id)
        if i < 800:
            first_pass.append(scenario.scenario_id)
    assert len(set(first_pass)) == 800
    assert provider.bank_pass == 2
    assert len(seen) == 800
    scenario = provider.get("train", "I0", 1, 0)
    assert scenario.scenario_id == "MC_train_I0_W1_K0000"

    copy = tmp_path / "bank"
    shutil.copytree(BANK, copy)
    (copy / "ne_cases_train.csv").write_text("corrupt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        FileScenarioProvider(copy).load_bank(copy, "train")


def test_B2m_runtime_source_guard(monkeypatch):
    real_csv = pd.read_csv
    real_excel = pd.read_excel
    real_open = builtins.open
    real_json_load = json.load
    allowed = {
        "scenarios_train.csv", "ne_cases_train.csv", "breakdowns_train.csv",
        "elective_actual_train.csv", "bank_meta.json", "ne_params.json",
        "I0_baseline_electives.csv", "StaticParameters.xlsx",
    }

    def guard_csv(path, *args, **kwargs):
        assert Path(path).name in allowed
        return real_csv(path, *args, **kwargs)

    def guard_excel(path, *args, **kwargs):
        assert Path(path).name in allowed
        return real_excel(path, *args, **kwargs)

    def guard_open(path, *args, **kwargs):
        assert Path(path).name in allowed
        return real_open(path, *args, **kwargs)

    def guard_json(handle, *args, **kwargs):
        assert Path(handle.name).name in allowed
        return real_json_load(handle, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guard_csv)
    monkeypatch.setattr(pd, "read_excel", guard_excel)
    monkeypatch.setattr(builtins, "open", guard_open)
    monkeypatch.setattr(json, "load", guard_json)
    provider = FileScenarioProvider(BANK).load_bank(BANK, "train")
    provider.get("train", "I0", 1, 0)
