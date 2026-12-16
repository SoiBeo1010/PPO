"""Tests for v8 Prompt 01 input artifacts."""

from __future__ import annotations

import json
import math
import subprocess
import builtins
import sys
import hashlib
from types import MappingProxyType
from pathlib import Path

import pandas as pd

from ot_ppo.inputs.loader import BaselineLoader, MultiBaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo import config


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "data_processed" / "I0_baseline_electives.csv"
NE_PARAMS = ROOT / "data_processed" / "ne_params.json"


def test_B1a_baseline():
    df = pd.read_csv(BASELINE)
    assert len(df) == df["case_id"].nunique() == 8537        # rolling schedule, 20 locked weeks + week 21 (A62)
    assert df.groupby("week_id").size().to_dict() == {
        1: 514, 2: 486, 3: 482, 4: 469, 5: 493, 6: 534, 7: 517, 8: 524, 9: 513, 10: 473, 11: 397,
        12: 331, 13: 351, 14: 309, 15: 343, 16: 296, 17: 311, 18: 290, 19: 288, 20: 297, 21: 319,
    }
    assert (df["case_id"].str.startswith("WAIT_") == (df["param_source"] == "WaitList")).all()
    assert (df["week_id"] - df["known_week"]).isin([0, 1]).all()
    assert df.loc[df["known_week"] == 1, "case_id"].str.startswith("WAIT_").all()   # no request is known in week 1
    errors = df["expected_surgery_hr"] + df["setup_hr"] + df["cleanup_hr"] - df["duration_hr"]
    assert (errors.abs() < 0.01).all()
    assert (df["notice_required_hr"].between(2, 24)).all()
    forbidden = ["Actual", "Disrupted", "Cancel"]
    assert not any(any(word.lower() in column.lower() for word in forbidden) for column in df.columns)
    for (day, or_id), group in df.groupby(["day_index", "or_id"]):
        g = group.sort_values("start_hr")
        assert (g["end_hr"].iloc[:-1].to_numpy() <= g["start_hr"].iloc[1:].to_numpy() + 1e-6).all()


def test_B1b_ne_params():
    data = json.loads(NE_PARAMS.read_text(encoding="utf-8"))
    assert abs(data["lambda_global_per_day"] - 15.4971) < 1e-3
    assert data["dropped_specialties"] == [1, 4, 19]
    assert sum(value > 0 for value in data["specialty_prob"]) == 18
    assert abs(sum(data["specialty_prob"]) - 1.0) < 1e-12
    assert abs(data["breakdown_rate_per_day"] - 3 / 61) < 1e-4
    assert data["breakable_or_ids"] == [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    assert len(data["lambda_s_per_hr"]) == 27
    assert len(data["specialty_prob"]) == 27
    assert not any(key in data for key in ("ArrivalTime", "case", "Duration (Actual)"))


def test_B1c_source_race_and_loader():
    multi = MultiBaselineLoader({ "I0": BASELINE }, verbose=False)
    assert len(multi.get_week_cases("I0", 1)) == 514
    params = load_ne_params(NE_PARAMS)
    assert abs(params.lambda_global_per_day - 15.4971) < 1e-3
    StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()


def test_B1c_source_guard():
    forbidden = [
        "Instance0.xlsx", "10_weeks_WeekID", "Data_surgical_request",
        "NE_MonteCarlo_Weeks", "Arrivals", "WaitList", "ORBreakdowns",
        "Scenario_Truth", "Arrival_Events", "OR_Calendar",
        "Non_Elective_Handoff", "Duration (Actual)", "Duration_Actual_hr",
        "Will Cancel", "Will_Cancel", "Disrupted",
    ]
    package_root = ROOT / "ot_ppo"
    # v9 P1: the unchanged generator is offline tooling, not an agent data source.
    generator = package_root / "scenario/input_model/input_modeling.py"
    copies = json.loads((ROOT / "results/step2_scenario_bank/v9_P1_copied_files.json").read_text(encoding="utf-8"))
    recorded = [r["sha256"] for r in copies if r["destination"] == generator.relative_to(ROOT).as_posix()]
    assert recorded == [hashlib.sha256(generator.read_bytes()).hexdigest()]
    for path in package_root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        if path == generator:
            continue
        text = path.read_text(encoding="utf-8")
        if path != generator.parent / "__init__.py":
            assert "input_model" not in text, f"Offline generator reference in runtime module {path}"
        assert not any(token in text for token in forbidden), f"Raw source reference in {path}"


def test_B1d_runtime_source_guard(monkeypatch):
    allowed = {"I0_baseline_electives.csv", "ne_params.json", "StaticParameters.xlsx"}

    real_read_excel = pd.read_excel
    real_read_csv = pd.read_csv
    real_json_load = json.load
    real_open = builtins.open

    def guard_excel(path, *args, **kwargs):
        assert Path(path).name in allowed
        return real_read_excel(path, *args, **kwargs)

    def guard_csv(path, *args, **kwargs):
        assert Path(path).name in allowed
        return real_read_csv(path, *args, **kwargs)

    def guard_open(path, *args, **kwargs):
        assert Path(path).name in allowed
        return real_open(path, *args, **kwargs)

    def guard_json(handle, *args, **kwargs):
        assert Path(handle.name).name in allowed
        return real_json_load(handle, *args, **kwargs)

    monkeypatch.setattr(pd, "read_excel", guard_excel)
    monkeypatch.setattr(pd, "read_csv", guard_csv)
    monkeypatch.setattr(builtins, "open", guard_open)
    monkeypatch.setattr(json, "load", guard_json)

    MultiBaselineLoader({"I0": BASELINE}, verbose=False)
    load_ne_params(NE_PARAMS)
    StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()


def test_B1e_reproducible_outputs():
    baseline_before = pd.read_csv(BASELINE)
    ne_before = json.loads(NE_PARAMS.read_text(encoding="utf-8"))
    ne_before["meta"].pop("created_at", None)
    with __import__("tempfile").TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run(
            [sys.executable, str(ROOT / "tools/data_prep/build_baseline_input.py"), "--out-dir", str(tmp)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "tools/data_prep/extract_ne_params.py"), "--out-dir", str(tmp)],
            check=True,
        )
        baseline_after = pd.read_csv(tmp / "I0_baseline_electives.csv")
        pd.testing.assert_frame_equal(
            baseline_before, baseline_after,
            check_exact=False, rtol=1e-9, atol=1e-9,
        )
        ne_after = json.loads((tmp / "ne_params.json").read_text(encoding="utf-8"))
        ne_after["meta"].pop("created_at", None)
        _assert_json_close(ne_after, ne_before)


def _assert_json_close(a, b, path="root", tol=1e-9):
    """Recursive JSON compare: exact for strings/ints/keys, tolerance for floats."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), f"{path}: keys differ"
        for k in a:
            _assert_json_close(a[k], b[k], f"{path}/{k}", tol)
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_json_close(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) <= tol * max(1.0, abs(b)), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"
