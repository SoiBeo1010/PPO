"""
data/loader.py – Load and validate the baseline elective schedule.

ID conventions (all 1-based):
  ``Surgeon_k``  ↔ integer k  (parse_surgeon_id / format_surgeon_id)
  ``Specialty_k`` ↔ integer k (parse_specialty_id / format_specialty_id)
  ``OR_k``       ↔ integer k  (parse_or_id / format_or_id)
"""

from __future__ import annotations

import re
import math
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List

from ot_ppo import config


# ---------------------------------------------------------------------------
# ID conversion helpers (centralised, tested in T1)
# ---------------------------------------------------------------------------

_PATTERN = re.compile(r"_(\d+)$")


def _parse_id(label: str) -> int:
    m = _PATTERN.search(str(label))
    if m is None:
        raise ValueError(f"Cannot parse integer ID from '{label}'")
    return int(m.group(1))


def parse_surgeon_id(label: str) -> int:
    """``Surgeon_k`` → k (1-based)."""
    return _parse_id(label)


def parse_specialty_id(label: str) -> int:
    """``Specialty_k`` → k (1-based)."""
    return _parse_id(label)


def parse_or_id(label: str) -> int:
    """``OR_k`` → k (1-based)."""
    return _parse_id(label)


def format_surgeon_id(k: int) -> str:
    return f"Surgeon_{k}"


def format_specialty_id(k: int) -> str:
    return f"Specialty_{k}"


def format_or_id(k: int) -> str:
    return f"OR_{k}"


# ---------------------------------------------------------------------------
# Elective case record
# ---------------------------------------------------------------------------

@dataclass
class ElectiveCase:
    """One elective surgical case from the baseline."""
    case_id: str
    week_id: int
    day_index: int        # global 0-based (0 = Monday week 1)
    specialty: int        # 1-based
    or_id: int            # 1-based
    surgeon_id: int       # 1-based
    start_time_hr: float  # hours from 08:00
    end_time_hr: float
    duration_hr: float    # setup + expected_surgery + cleanup (block time)
    duration_expected_hr: float  # expected surgical time only
    setup_hr: float
    cleanup_hr: float
    mu: float
    sigma: float
    notice_required_hr: float = 0.0
    instance_id: str = "I0"
    urgency_category: int = 3        # 1 = most urgent (urgency_category of the processed baseline)
    days_left_start: float = 360.0   # days left before the case must start (processed baseline)
    known_week: int = 0              # first week in which this slot is known (rolling schedule, A62)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class BaselineLoader:
    """
    Loads and validates the elective baseline schedule from Excel.

    Parameters
    ----------
    path : optional path to override config.BASELINE_FILE
    verbose : print shapes and row counts on load
    """

    def __init__(self, path: Path | str | None = None, verbose: bool = True):
        self._path = Path(path) if path is not None else config.TRAIN_INSTANCES["I0"]
        self._verbose = verbose
        self._df: pd.DataFrame | None = None
        self._cases: List[ElectiveCase] | None = None
        self._cases_by_day: Dict[int, List[ElectiveCase]] | None = None
        self._baseline_specialties: frozenset | None = None

    def load(self) -> "BaselineLoader":
        """Read and validate; returns self for chaining."""
        if self._path.suffix.lower() == ".csv":
            raw = pd.read_csv(self._path)
        else:
            raise ValueError("Prompt 03 accepts only I0_baseline_electives.csv")

        if self._verbose:
            print(f"[Loader] Read {len(raw)} rows from {self._path.name}")
            by_week = raw.groupby("Week_ID").size().to_dict()
            print(f"[Loader] Cases per week: {by_week}")

        if self._path.suffix.lower() == ".csv":
            required = [
                "instance_id", "week_id", "day_index", "dow", "case_id", "specialty",
                "or_id", "surgeon_id", "start_hr", "end_hr", "duration_hr",
                "mu", "sigma", "setup_hr", "cleanup_hr", "expected_surgery_hr",
                "notice_required_hr",
            ]
        else:
            required = [
                "Week_ID", "Day_Index", "Case_ID", "Specialty",
                "Scheduled_OR", "Scheduled_Surgeon",
                "Start_Time_hr", "End_Time_hr", "Duration_hr",
                "Duration_Expected_hr", "SetUp_hr", "CleanUp_hr", "Mu", "Sigma",
            ]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            raise ValueError(f"Missing columns in Baseline_Cases: {missing}")

        cases: List[ElectiveCase] = []
        if self._path.suffix.lower() == ".csv":
            has_urg = "urgency_category" in raw.columns
            has_dls = "days_left_start" in raw.columns
            has_kw = "known_week" in raw.columns
            for row in raw.itertuples(index=False):
                cases.append(ElectiveCase(
                    instance_id=str(row.instance_id),
                    case_id=str(row.case_id),
                    week_id=int(row.week_id),
                    day_index=int(row.day_index),
                    specialty=int(row.specialty),
                    or_id=int(row.or_id),
                    surgeon_id=int(row.surgeon_id),
                    start_time_hr=float(row.start_hr),
                    end_time_hr=float(row.end_hr),
                    duration_hr=float(row.duration_hr),
                    duration_expected_hr=float(row.expected_surgery_hr),
                    setup_hr=float(row.setup_hr),
                    cleanup_hr=float(row.cleanup_hr),
                    mu=float(row.mu),
                    sigma=float(row.sigma),
                    notice_required_hr=float(row.notice_required_hr),
                    urgency_category=int(row.urgency_category) if has_urg else 3,
                    days_left_start=float(row.days_left_start) if has_dls else 360.0,
                    known_week=int(row.known_week) if has_kw else 0,
                ))
        else:
            for _, row in raw.iterrows():
                cases.append(ElectiveCase(
                    case_id=str(row["Case_ID"]),
                    week_id=int(row["Week_ID"]),
                    day_index=int(row["Day_Index"]),
                    specialty=parse_specialty_id(str(row["Specialty"])) if not isinstance(row["Specialty"], (int, float)) else int(row["Specialty"]),
                    or_id=parse_or_id(str(row["Scheduled_OR"])) if not isinstance(row["Scheduled_OR"], (int, float)) else int(row["Scheduled_OR"]),
                    surgeon_id=parse_surgeon_id(str(row["Scheduled_Surgeon"])) if not isinstance(row["Scheduled_Surgeon"], (int, float)) else int(row["Scheduled_Surgeon"]),
                    start_time_hr=float(row["Start_Time_hr"]),
                    end_time_hr=float(row["End_Time_hr"]),
                    duration_hr=float(row["Duration_hr"]),
                    duration_expected_hr=float(row["Duration_Expected_hr"]),
                    setup_hr=float(row["SetUp_hr"]),
                    cleanup_hr=float(row["CleanUp_hr"]),
                    mu=float(row["Mu"]),
                    sigma=float(row["Sigma"]),
                    notice_required_hr=float(row["NoticeRequired_hr"]) if "NoticeRequired_hr" in row and pd.notna(row["NoticeRequired_hr"]) else 0.0,
                ))

        self._df = raw
        self._cases = cases
        self._cases_by_day = {}
        for c in cases:
            self._cases_by_day.setdefault(c.day_index, []).append(c)
        for day_cases in self._cases_by_day.values():
            day_cases.sort(key=lambda c: (c.or_id, c.start_time_hr))

        self._baseline_specialties = frozenset(c.specialty for c in cases)

        if self._verbose:
            print(f"[Loader] {len(cases)} ElectiveCase records parsed.")
            print(f"[Loader] Days with cases: {sorted(self._cases_by_day.keys())}")
            print(f"[Loader] Specialties in baseline: {sorted(self._baseline_specialties)}")

        return self

    # ------------------------------------------------------------------
    def validate(self, static_params=None, expected_counts: dict[int, int] | None = None, expected_total: int | None = None) -> None:
        """Run all T1 validation checks. Raises AssertionError on failure."""
        cases = self.cases
        df = self._df

        # 1. Optional week case counts
        if expected_counts is not None:
            week_col = "week_id" if "week_id" in df.columns else "Week_ID"
            actual = df.groupby(week_col).size().to_dict()
            for wk, exp in expected_counts.items():
                assert actual.get(wk, 0) == exp, f"Week {wk}: expected {exp} cases, got {actual.get(wk, 0)}"
        if expected_total is not None:
            assert len(cases) == expected_total, f"Total cases: expected {expected_total}, got {len(cases)}"

        if self._path.suffix.lower() == ".csv":
            formula_errors = [
                c.case_id for c in cases
                if abs(math.exp(c.mu + c.sigma * c.sigma / 2.0) + c.setup_hr + c.cleanup_hr - c.duration_hr) >= 0.01
            ]
            if formula_errors:
                raise AssertionError(f"Duration formula violations: {formula_errors[:10]}")

        # 2. No OR overlap within same day
        or_violations = []
        for day, dc in self._cases_by_day.items():
            by_or: Dict[int, List[ElectiveCase]] = {}
            for c in dc:
                by_or.setdefault(c.or_id, []).append(c)
            for or_id, or_cases in by_or.items():
                oc = sorted(or_cases, key=lambda x: x.start_time_hr)
                for i in range(len(oc) - 1):
                    if oc[i].end_time_hr > oc[i+1].start_time_hr + 1e-6:
                        or_violations.append(
                            f"Day {day} OR_{or_id}: {oc[i].case_id} ends "
                            f"{oc[i].end_time_hr:.3f} but {oc[i+1].case_id} starts "
                            f"{oc[i+1].start_time_hr:.3f}"
                        )
        if or_violations:
            for v in or_violations[:10]:
                print(f"  OR OVERLAP: {v}")
            raise AssertionError(f"{len(or_violations)} OR overlap violations")

        # 3. No surgeon overlap within same day
        surg_violations = []
        for day, dc in self._cases_by_day.items():
            by_surg: Dict[int, List[ElectiveCase]] = {}
            for c in dc:
                by_surg.setdefault(c.surgeon_id, []).append(c)
            for sid, sc in by_surg.items():
                sc_sorted = sorted(sc, key=lambda x: x.start_time_hr)
                for i in range(len(sc_sorted) - 1):
                    if sc_sorted[i].end_time_hr > sc_sorted[i+1].start_time_hr + 1e-6:
                        surg_violations.append(
                            f"Day {day} Surgeon_{sid}: {sc_sorted[i].case_id} ends "
                            f"{sc_sorted[i].end_time_hr:.3f} but "
                            f"{sc_sorted[i+1].case_id} starts "
                            f"{sc_sorted[i+1].start_time_hr:.3f}"
                        )
        if surg_violations:
            for v in surg_violations[:10]:
                print(f"  SURGEON OVERLAP: {v}")
            raise AssertionError(f"{len(surg_violations)} surgeon overlap violations")

        # 4. All cases within [0, t_close]
        time_violations = [
            c.case_id for c in cases
            if c.start_time_hr < -1e-6 or c.end_time_hr > config.T_CLOSE + 1e-6
        ]
        if time_violations:
            print(f"  Out-of-window: {time_violations[:10]}")
            raise AssertionError(f"{len(time_violations)} cases outside [0, 10]")

        # 5. Equipped and MemberOf consistency
        if static_params is not None:
            equip_v, member_v = [], []
            for c in cases:
                spec_0 = c.specialty - 1
                or_0 = c.or_id - 1
                surg_0 = c.surgeon_id - 1
                if not static_params.equipped[spec_0, or_0]:
                    equip_v.append(
                        f"{c.case_id}: Specialty_{c.specialty} not equipped for OR_{c.or_id}"
                    )
                if not static_params.member_of[surg_0, spec_0]:
                    member_v.append(
                        f"{c.case_id}: Surgeon_{c.surgeon_id} not in Specialty_{c.specialty}"
                    )
            for v in equip_v[:10]:
                print(f"  EQUIPPED: {v}")
            for v in member_v[:10]:
                print(f"  MEMBER: {v}")
            if equip_v or member_v:
                raise AssertionError(
                    f"{len(equip_v)} Equipped violations, {len(member_v)} MemberOf violations"
                )

        print("[Loader.validate] All checks passed.")

    # ------------------------------------------------------------------
    @property
    def cases(self) -> List[ElectiveCase]:
        if self._cases is None:
            raise RuntimeError("Call .load() first")
        return self._cases

    @property
    def cases_by_day(self) -> Dict[int, List[ElectiveCase]]:
        if self._cases_by_day is None:
            raise RuntimeError("Call .load() first")
        return self._cases_by_day

    @property
    def baseline_specialties(self) -> frozenset:
        if self._baseline_specialties is None:
            raise RuntimeError("Call .load() first")
        return self._baseline_specialties

    def get_day_cases(self, day_index: int) -> List[ElectiveCase]:
        return self._cases_by_day.get(day_index, [])

    def get_week_cases(self, week_id: int) -> List[ElectiveCase]:
        if self._cases is None:
            raise RuntimeError("Call .load() first")
        return [c for c in self._cases if c.week_id == week_id]

    def get_window_cases(self, t0_abs_hr: float, t1_abs_hr: float) -> List[ElectiveCase]:
        """Electives of the window whose slot is already known in the week that starts at ``t0_abs_hr``."""
        if self._cases is None:
            raise RuntimeError("Call .load() first")
        week = int(t0_abs_hr // 168) + 1
        return [
            c for c in self._cases
            if c.day_index * 24.0 + c.start_time_hr >= t0_abs_hr
            and c.day_index * 24.0 + c.start_time_hr < t1_abs_hr
            and c.known_week <= week
        ]



class MultiBaselineLoader:
    def __init__(self, train_instances: dict[str, Path | str] | None = None, verbose: bool = False):
        self.train_instances = train_instances or getattr(config, "TRAIN_INSTANCES", {})
        self.verbose = verbose
        self._loaders = {
            instance_id: BaselineLoader(path, verbose=verbose).load()
            for instance_id, path in self.train_instances.items()
        }

    def for_instance(self, instance_id: str, split: str | None = None,
                     chain_id: str | None = None) -> BaselineLoader:
        key = instance_id if chain_id is None else (split, instance_id, chain_id)
        if key not in self._loaders:
            raise KeyError(f"Unknown baseline: {key}")
        return self._loaders[key]

    def for_scenario(self, scenario) -> BaselineLoader:
        return self.for_instance(scenario.instance_id, scenario.split, scenario.chain_id)

    def get_week_cases(self, instance_id: str, week_id: int, *, split=None,
                       chain_id=None) -> List[ElectiveCase]:
        return self.for_instance(instance_id, split, chain_id).get_week_cases(week_id)
