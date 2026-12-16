"""Absolute-time schedule state for the v8 weekly environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


class CaseStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class CaseType(str, Enum):
    ELECTIVE = "ELECTIVE"
    NON_ELECTIVE = "NON_ELECTIVE"
    BREAKDOWN_NE = "BREAKDOWN_NE"


@dataclass
class WeekCase:
    case_id: str
    case_type: CaseType
    specialty: int
    or_id: int
    surgeon_id: int
    arrival_abs_hr: float
    start_planned_hr: float
    end_planned_hr: float
    baseline_start_hr: float
    expected_block_hr: float
    actual_block_hr: float
    mu: float = 0.0
    sigma: float = 1.0
    setup_hr: float = 0.0
    cleanup_hr: float = 0.0
    status: CaseStatus = CaseStatus.PENDING
    start_actual_hr: float | None = None
    end_actual_hr: float | None = None
    displaced_by_breakdown: bool = False
    notice_required_hr: float = 0.0
    cancelled_by: str | None = None          # None | 'BREAKDOWN' | 'M2' | 'M3'
    rescheduled_from: str | None = None
    placed_start_hr: float | None = None     # start chosen by a decision (NE placement, m2 shift, re-plan)
    urgency_category: int = 3                # 1 = most urgent
    days_left_start: float = 360.0
    cancel_time_hr: float | None = None      # when this case was cancelled (used by fixed replan)
    cancel_detail: dict | None = None        # why / when it was cancelled (used by the audit)
    # D1 (Prompt 04c): original NE arrival, never overwritten even if displaced by breakdown.
    # W KPI = start_planned_hr - orig_arrival_abs_hr (not arrival_abs_hr which may be overwritten).
    orig_arrival_abs_hr: float | None = None
    reserved_only: bool = False              # P08A: rerouted late NE must go to OR 9 / OR 21


class ScheduleState:
    def __init__(self):
        self.cases: dict[str, WeekCase] = {}
        self.or_days: dict = {}
        self.legacy_reserves = False

    def add(self, case: WeekCase) -> None:
        if case.case_id in self.cases:
            raise ValueError(f"Duplicate case_id {case.case_id}")
        self.cases[case.case_id] = case

    def all_cases(self) -> list[WeekCase]:
        return list(self.cases.values())

    def pending_cases(self) -> list[WeekCase]:
        return [c for c in self.cases.values() if c.status == CaseStatus.PENDING]

    def cases_on_or(self, or_id: int) -> list[WeekCase]:
        return [c for c in self.cases.values() if c.or_id == or_id and c.status != CaseStatus.CANCELLED]

    def validate_no_overlaps(self) -> list[str]:
        violations = []
        by_or: dict[int, list[WeekCase]] = {}
        by_surgeon: dict[int, list[WeekCase]] = {}
        for c in self.cases.values():
            if c.status == CaseStatus.CANCELLED:
                continue
            end = c.end_actual_hr if c.status == CaseStatus.COMPLETED and c.end_actual_hr is not None else c.end_planned_hr
            start = c.start_actual_hr if c.status in (CaseStatus.RUNNING, CaseStatus.COMPLETED) and c.start_actual_hr is not None else c.start_planned_hr
            copy = WeekCase(
                c.case_id, c.case_type, c.specialty, c.or_id, c.surgeon_id,
                c.arrival_abs_hr, start, end, c.baseline_start_hr, c.expected_block_hr,
                c.actual_block_hr, c.mu, c.sigma, c.setup_hr, c.cleanup_hr, c.status,
                c.start_actual_hr, c.end_actual_hr, c.displaced_by_breakdown,
            )
            by_or.setdefault(c.or_id, []).append(copy)
            by_surgeon.setdefault(c.surgeon_id, []).append(copy)
        for resource, groups in ((("OR"), by_or), (("surgeon"), by_surgeon)):
            for resource_id, cases in groups.items():
                ordered = sorted(cases, key=lambda c: c.start_planned_hr)
                for a, b in zip(ordered, ordered[1:]):
                    if b.start_planned_hr < a.end_planned_hr - 1e-9:
                        violations.append(f"{resource}_{resource_id}: {a.case_id} overlaps {b.case_id}")
        return violations

    def overtime_ot(self, t0: float, t1: float) -> float:
        """OT in hours: per OR and day, last elective end minus 18:00 (single pass over the cases)."""
        last_end: dict[tuple[int, int], float] = {}
        d0, d1 = int(t0 // 24), int(t1 // 24)
        for c in self.cases.values():
            if c.case_type != CaseType.ELECTIVE or c.status == CaseStatus.CANCELLED:
                continue
            day = int(c.baseline_start_hr // 24)
            if day < d0 or day > d1 or not 1 <= c.or_id <= 21:
                continue
            key = (day, c.or_id)
            if c.end_planned_hr > last_end.get(key, -1e18):
                last_end[key] = c.end_planned_hr
        return sum(max(0.0, end - (24 * day + 10)) for (day, _), end in last_end.items())

    def overtime_ot_actual(self, t0: float, t1: float) -> float:
        """Actual OT in hours after DES: uses end_actual_hr when available, else end_planned_hr."""
        last_end: dict[tuple[int, int], float] = {}
        d0, d1 = int(t0 // 24), int(t1 // 24)
        for c in self.cases.values():
            if c.case_type != CaseType.ELECTIVE or c.status == CaseStatus.CANCELLED:
                continue
            day = int(c.baseline_start_hr // 24)
            if day < d0 or day > d1 or not 1 <= c.or_id <= 21:
                continue
            end = c.end_actual_hr if c.end_actual_hr is not None else c.end_planned_hr
            key = (day, c.or_id)
            if end > last_end.get(key, -1e18):
                last_end[key] = end
        return sum(max(0.0, end - (24 * day + 10)) for (day, _), end in last_end.items())

    def overtime_ot_known(self, t0: float, t1: float, t_now: float) -> float:
        """OT (hours) per File 1 v2: per (day, OR), elective non-cancelled cases only.
        Known finish time: COMPLETED -> end_actual_hr; RUNNING -> max(t_now, start_actual_hr + expected_block_hr);
        PENDING -> end_planned_hr (includes chain delay from DES.propagate_delay)."""
        last_end: dict[tuple[int, int], float] = {}
        d0, d1 = int(t0 // 24), int(t1 // 24)
        for c in self.cases.values():
            if c.case_type != CaseType.ELECTIVE or c.status == CaseStatus.CANCELLED:
                continue
            day = int(c.baseline_start_hr // 24)
            if day < d0 or day > d1 or not 1 <= c.or_id <= 21:
                continue
            if c.status == CaseStatus.COMPLETED and c.end_actual_hr is not None:
                end = c.end_actual_hr
            elif c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
                end = max(t_now, c.start_actual_hr + c.expected_block_hr)
            else:
                end = c.end_planned_hr
            key = (day, c.or_id)
            if end > last_end.get(key, -1e18):
                last_end[key] = end
        return sum(max(0.0, end - (24 * day + 10)) for (day, _), end in last_end.items())

    def wait_w_known(self, t_now: float, waiting=()) -> float:
        """W (hours) per reward v3: sum over E(S) + sum over Q(S).
        E(S): NE and BREAKDOWN_NE in the schedule, not cancelled, placed (or_id >= 0): max(0, s_e - a_e),
        s_e = start_actual_hr if started else start_planned_hr.
        Q(S) = ``waiting``: emergency cases already arrived but not in the schedule: max(0, t_now - a_e).
        a_e = orig_arrival_abs_hr (else arrival_abs_hr). A case is counted in one part only."""
        total = 0.0
        for c in waiting:
            if c.case_id in self.cases and self.cases[c.case_id].or_id >= 0:
                continue   # already placed: counted in E(S)
            arrival = c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr
            total += max(0.0, t_now - arrival)
        for c in self.cases.values():
            if c.case_type not in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE):
                continue
            if c.status == CaseStatus.CANCELLED or c.or_id < 0:
                continue
            arrival = c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr
            start = c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr
            total += max(0.0, start - arrival)
        return total

    def wait_w(self) -> float:
        """W in hours: waiting time for NE cases. Uses orig_arrival_abs_hr (D1, Prompt 04c) when available."""
        total = 0.0
        for c in self.cases.values():
            if c.case_type not in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE):
                continue
            if c.status == CaseStatus.CANCELLED:
                continue
            arrival = c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr
            total += max(0.0, c.start_planned_hr - arrival)
        return total

    def cancellation_cl(self) -> float:
        return sum(
            c.expected_block_hr for c in self.cases.values()
            if c.status == CaseStatus.CANCELLED and c.cancelled_by in ("M2", "M3")   # List(C): m2/m3 only
        )
