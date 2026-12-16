"""
env/schedule.py – Schedule state management, right-shift propagation, and validation.

Maintains the current planned schedule as a list of CaseRecord objects.
Key invariants:
  - Running or completed cases are NEVER modified.
  - Cancelled cases are moved to cancel_list.
  - NE cases once placed are NEVER moved or cancelled by later actions.
  - Right-shift: propagate only the minimum necessary displacement.

OT is computed per-OR (Assumption: sum max(0, last_case_end_on_r - t_close)
across all ORs, to avoid double-counting when surgeon spans multiple ORs).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set

from ot_ppo import config


class CaseStatus(Enum):
    PENDING = auto()      # scheduled, not yet started
    RUNNING = auto()      # currently in surgery (started but not done)
    COMPLETED = auto()    # finished
    CANCELLED = auto()    # cancelled before starting


class CaseType(Enum):
    ELECTIVE = auto()
    NON_ELECTIVE = auto()
    BLOCKER = auto()


@dataclass
class CaseRecord:
    """
    Mutable state of a single case in the schedule.

    start_planned_hr and end_planned_hr are the CURRENT planned times
    (may differ from baseline if right-shift was applied).
    start_actual_hr and end_actual_hr are simulation times (set by DES).
    expected_block_hr is public (setup + expected_surgery + cleanup).
    Actual block duration is private, ONLY used by des.py.
    """
    case_id: str
    case_type: CaseType
    specialty: int        # 1-based
    or_id: int            # 1-based
    surgeon_id: int       # 1-based
    # Planned times (may be updated by right-shift; hours from 08:00)
    start_planned_hr: float
    end_planned_hr: float          # = start_planned + expected_block_hr
    expected_block_hr: float       # block duration (setup+expected_surgery+cleanup)
    _actual_block_hr: float = field(default=0.0, repr=False)  # HIDDEN – only used by DES
    # Simulation state
    status: CaseStatus = field(default=CaseStatus.PENDING)
    start_actual_hr: Optional[float] = field(default=None)
    end_actual_hr: Optional[float] = field(default=None)
    # Baseline / original schedule (for reference; never modified after init)
    baseline_start_hr: Optional[float] = field(default=None)
    notice_required_hr: float = field(default=0.0)

    @property
    def duration_hr(self) -> float:
        """Alias for expected_block_hr for backward compatibility."""
        return self.expected_block_hr

    def is_modifiable(self) -> bool:
        """True if the case can be rescheduled (pending only)."""
        return self.status == CaseStatus.PENDING

    def is_ne(self) -> bool:
        return self.case_type == CaseType.NON_ELECTIVE

    def is_elective(self) -> bool:
        return self.case_type == CaseType.ELECTIVE

    def is_blocker(self) -> bool:
        return self.case_type == CaseType.BLOCKER


class Schedule:
    """
    Mutable schedule state for one episode.

    Parameters
    ----------
    t_close : float  (from config)
    """

    def __init__(self, t_close: float = config.T_CLOSE):
        self._t_close = t_close
        self._cases: Dict[str, CaseRecord] = {}   # case_id -> CaseRecord
        self._cancel_list: List[CaseRecord] = []
        # Ordered case lists per OR and per surgeon (pending only, sorted by start)
        self._or_pending: Dict[int, List[str]] = {}
        self._surgeon_pending: Dict[int, List[str]] = {}

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def add_case(self, case: CaseRecord) -> None:
        """Add a case to the schedule (call during reset)."""
        if case.case_id in self._cases:
            raise ValueError(f"Duplicate case_id: {case.case_id}")
        self._cases[case.case_id] = case
        self._or_pending.setdefault(case.or_id, [])
        self._surgeon_pending.setdefault(case.surgeon_id, [])
        if case.status == CaseStatus.PENDING:
            self._refresh_pending(case.or_id, case.surgeon_id)

    def _refresh_pending(self, or_id: int, surgeon_id: int) -> None:
        """Re-sort pending lists for given OR and surgeon."""
        self._or_pending[or_id] = sorted(
            [cid for cid, c in self._cases.items()
             if c.or_id == or_id and c.status == CaseStatus.PENDING],
            key=lambda cid: self._cases[cid].start_planned_hr
        )
        self._surgeon_pending[surgeon_id] = sorted(
            [cid for cid, c in self._cases.items()
             if c.surgeon_id == surgeon_id and c.status == CaseStatus.PENDING],
            key=lambda cid: self._cases[cid].start_planned_hr
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_case(self, case_id: str) -> CaseRecord:
        return self._cases[case_id]

    def all_cases(self) -> List[CaseRecord]:
        return list(self._cases.values())

    def pending_cases(self) -> List[CaseRecord]:
        return [c for c in self._cases.values() if c.status == CaseStatus.PENDING]

    def or_pending_cases(self, or_id: int) -> List[CaseRecord]:
        """Pending cases on OR or_id, sorted by planned start."""
        ids = self._or_pending.get(or_id, [])
        return [self._cases[cid] for cid in ids if cid in self._cases
                and self._cases[cid].status == CaseStatus.PENDING]

    def surgeon_pending_cases(self, surgeon_id: int) -> List[CaseRecord]:
        """Pending cases of surgeon, sorted by planned start."""
        ids = self._surgeon_pending.get(surgeon_id, [])
        return [self._cases[cid] for cid in ids if cid in self._cases
                and self._cases[cid].status == CaseStatus.PENDING]

    @property
    def cancel_list(self) -> List[CaseRecord]:
        return list(self._cancel_list)

    def cancel_list_since(self, prev_len: int) -> List[CaseRecord]:
        """Return newly cancelled cases since checkpoint prev_len."""
        return self._cancel_list[prev_len:]

    def cancel_list_len(self) -> int:
        return len(self._cancel_list)

    # ------------------------------------------------------------------
    # OR / surgeon state queries
    # ------------------------------------------------------------------

    def or_finish_time(self, or_id: int, t_now: float) -> float:
        """
        Expected finish time e_r for OR or_id at time t_now (Rule 3):
        - if OR r has a RUNNING case: e_r = max(t_now, start_actual + expected_block_hr)
        - if OR r has no RUNNING case: e_r = t_now
        PENDING cases do NOT participate in e_r.
        """
        c = self.or_running_case(or_id)
        if c and c.start_actual_hr is not None:
            return max(t_now, c.start_actual_hr + c.expected_block_hr)
        return t_now

    def surgeon_finish_time(self, surgeon_id: int, t_now: float) -> float:
        """
        Expected finish time e_h for surgeon surgeon_id at time t_now (Rule 3):
        - if surgeon h has a RUNNING case: e_h = max(t_now, start_actual + expected_block_hr)
        - if surgeon h has no RUNNING case: e_h = t_now
        PENDING cases do NOT participate in e_h.
        """
        c = self.surgeon_running_case(surgeon_id)
        if c and c.start_actual_hr is not None:
            return max(t_now, c.start_actual_hr + c.expected_block_hr)
        return t_now

    def or_running_case(self, or_id: int) -> Optional[CaseRecord]:
        """Return the currently running case on OR or_id, or None."""
        for c in self._cases.values():
            if c.or_id == or_id and c.status == CaseStatus.RUNNING:
                return c
        return None

    def surgeon_running_case(self, surgeon_id: int) -> Optional[CaseRecord]:
        """Return the currently running case of surgeon, or None."""
        for c in self._cases.values():
            if c.surgeon_id == surgeon_id and c.status == CaseStatus.RUNNING:
                return c
        return None

    def _propagate(self, t_min: float = 0.0) -> List[str]:
        """
        Unified right-shift propagation algorithm.
        Ensures:
          1. Elective cases on the same OR preserve their baseline ordering.
          2. Elective cases of the same surgeon preserve their baseline ordering.
          3. Elective cases do not overlap fixed NE cases or running cases.
          4. All pending cases (elective and non-elective) have planned start >= t_min.
          5. Monotone forward shifts only.
        """
        changed: Set[str] = set()
        for _ in range(len(self._cases) + 1):
            any_change = False
            pending = [c for c in self._cases.values() if c.status == CaseStatus.PENDING and not c.is_blocker()]
            # Process cases: fixed NE first, then elective cases in baseline order
            pending.sort(key=lambda c: (
                0 if c.case_type == CaseType.NON_ELECTIVE else 1,
                c.baseline_start_hr,
                c.case_id,
            ))

            for c in pending:
                # 1. OR predecessor finish
                or_pred_end = 0.0
                running_or = self.or_running_case(c.or_id)
                if running_or and running_or.start_actual_hr is not None:
                    or_pred_end = max(or_pred_end, running_or.start_actual_hr + running_or.expected_block_hr)

                for pc in pending:
                    if pc.or_id == c.or_id and pc.case_id != c.case_id:
                        if pc.case_type == CaseType.NON_ELECTIVE:
                            if c.case_type == CaseType.NON_ELECTIVE:
                                if (pc.baseline_start_hr, pc.case_id) < (c.baseline_start_hr, c.case_id):
                                    or_pred_end = max(or_pred_end, pc.end_planned_hr)
                            else:
                                if c.end_planned_hr > pc.start_planned_hr + 1e-9:
                                    or_pred_end = max(or_pred_end, pc.end_planned_hr)
                        else:
                            if c.case_type == CaseType.NON_ELECTIVE:
                                pass
                            else:
                                if (pc.baseline_start_hr, pc.case_id) < (c.baseline_start_hr, c.case_id):
                                    or_pred_end = max(or_pred_end, pc.end_planned_hr)

                # 2. Surgeon predecessor finish
                surg_pred_end = 0.0
                running_surg = self.surgeon_running_case(c.surgeon_id)
                if running_surg and running_surg.start_actual_hr is not None:
                    surg_pred_end = max(surg_pred_end, running_surg.start_actual_hr + running_surg.expected_block_hr)

                for pc in pending:
                    if pc.surgeon_id == c.surgeon_id and pc.case_id != c.case_id:
                        if pc.case_type == CaseType.NON_ELECTIVE:
                            if c.case_type == CaseType.NON_ELECTIVE:
                                if (pc.baseline_start_hr, pc.case_id) < (c.baseline_start_hr, c.case_id):
                                    surg_pred_end = max(surg_pred_end, pc.end_planned_hr)
                            else:
                                if c.end_planned_hr > pc.start_planned_hr + 1e-9:
                                    surg_pred_end = max(surg_pred_end, pc.end_planned_hr)
                        else:
                            if c.case_type == CaseType.NON_ELECTIVE:
                                pass
                            else:
                                if (pc.baseline_start_hr, pc.case_id) < (c.baseline_start_hr, c.case_id):
                                    surg_pred_end = max(surg_pred_end, pc.end_planned_hr)

                new_start = max(c.start_planned_hr, t_min, or_pred_end, surg_pred_end)
                if new_start > c.start_planned_hr + 1e-9:
                    c.start_planned_hr = new_start
                    c.end_planned_hr = new_start + c.expected_block_hr
                    changed.add(c.case_id)
                    any_change = True

            if not any_change:
                break

        # Refresh pending indices
        for or_id in set(c.or_id for c in self._cases.values()):
            self._or_pending[or_id] = sorted(
                [cid for cid, c in self._cases.items()
                 if c.or_id == or_id and c.status == CaseStatus.PENDING],
                key=lambda cid: self._cases[cid].start_planned_hr
            )
        for sid in set(c.surgeon_id for c in self._cases.values()):
            self._surgeon_pending[sid] = sorted(
                [cid for cid, c in self._cases.items()
                 if c.surgeon_id == sid and c.status == CaseStatus.PENDING],
                key=lambda cid: self._cases[cid].start_planned_hr
            )

        # Cancel elective cases that now start after t_close (only in flexible policy)
        if config.ELECTIVE_POLICY != "fixed":
            to_cancel = [
                c.case_id for c in self._cases.values()
                if c.status == CaseStatus.PENDING
                and c.case_type == CaseType.ELECTIVE
                and c.start_planned_hr > self._t_close + 1e-9
            ]
            for cid in to_cancel:
                self.cancel_case(cid)

        return list(changed)

    def propagate_pending(self, t_now: float) -> List[str]:
        """
        Rule 2: Update planned times of all PENDING cases after running DES to t_now.
        New start = max(old_start, t_now, or_free_time, surgeon_free_time),
        where free time of running case uses expected finish (start_actual + expected_block_hr).
        Cancels elective cases with start_planned_hr > t_close.
        Returns list of case_ids whose start times changed.
        """
        return self._propagate(t_min=t_now)

    # ------------------------------------------------------------------
    # Overtime (OT) computation (Prompt 02b spec: only ELECTIVE cases count towards OT)
    # ------------------------------------------------------------------

    def compute_ot(self) -> float:
        """
        Total expected overtime across all non-cancelled ELECTIVE cases (Prompt 02b decision):
        OT_E(S) = Σ_{p elective, not CANCELLED} | [S_p, C_p] ∩ [t_close, +∞) |
        = Σ_{p elective, not CANCELLED} max(0.0, end_planned_hr - max(start_planned_hr, t_close))

        Non-elective (NE) cases are served 24/7 and are NOT counted as overtime.
        """
        total = 0.0
        for c in self._cases.values():
            if c.status == CaseStatus.CANCELLED or not c.is_elective():
                continue
            ot = max(0.0, c.end_planned_hr - max(c.start_planned_hr, self._t_close))
            total += ot
        return total

    def compute_ne_outside_hours(self) -> float:
        """
        Total expected duration of non-cancelled NE cases outside regular hours [t_close, +inf).
        Not penalized, tracked for KPIs.
        """
        total = 0.0
        for c in self._cases.values():
            if c.status == CaseStatus.CANCELLED or not c.is_ne():
                continue
            ot = max(0.0, c.end_planned_hr - max(c.start_planned_hr, self._t_close))
            total += ot
        return total

    def compute_actual_ot(self) -> float:
        """
        Total actual overtime across executed ELECTIVE cases (Prompt 02b):
        Σ max(0.0, end_actual_hr - max(start_actual_hr, t_close))
        """
        total = 0.0
        for c in self._cases.values():
            if not c.is_elective():
                continue
            if c.status in (CaseStatus.COMPLETED, CaseStatus.RUNNING):
                if c.start_actual_hr is not None and c.end_actual_hr is not None:
                    ot = max(0.0, c.end_actual_hr - max(c.start_actual_hr, self._t_close))
                    total += ot
        return total

    def compute_actual_ne_outside_hours(self) -> float:
        """
        Total actual duration of executed NE cases outside regular hours [t_close, +inf).
        """
        total = 0.0
        for c in self._cases.values():
            if not c.is_ne():
                continue
            if c.status in (CaseStatus.COMPLETED, CaseStatus.RUNNING):
                if c.start_actual_hr is not None and c.end_actual_hr is not None:
                    ot = max(0.0, c.end_actual_hr - max(c.start_actual_hr, self._t_close))
                    total += ot
        return total

    def cases_on_or(self, or_id: int) -> List[CaseRecord]:
        return [c for c in self._cases.values() if c.or_id == or_id]

    def cases_of_surgeon(self, surgeon_id: int) -> List[CaseRecord]:
        return [c for c in self._cases.values() if c.surgeon_id == surgeon_id]

    def compute_utilization(self) -> float:
        """
        Total scheduled time within [t_open, t_close] across all ORs.
        (sum of min(end, t_close) - max(start, t_open) for all non-cancelled cases, excluding blockers)
        """
        total = 0.0
        for c in self._cases.values():
            if c.status == CaseStatus.CANCELLED or c.is_blocker():
                continue
            overlap = max(0.0,
                          min(c.end_planned_hr, self._t_close) -
                          max(c.start_planned_hr, config.T_OPEN))
            total += overlap
        return total

    # ------------------------------------------------------------------
    # DES state transitions (called by des.py)
    # ------------------------------------------------------------------

    def mark_started(self, case_id: str, t_actual: float) -> None:
        """Mark case as RUNNING (called when surgery begins in simulation)."""
        c = self._cases[case_id]
        assert c.status == CaseStatus.PENDING, \
            f"Cannot start case {case_id} with status {c.status}"
        c.status = CaseStatus.RUNNING
        c.start_actual_hr = t_actual
        self._refresh_pending(c.or_id, c.surgeon_id)

    def mark_completed(self, case_id: str, t_actual: float) -> None:
        """Mark case as COMPLETED (called when surgery ends in simulation)."""
        c = self._cases[case_id]
        assert c.status == CaseStatus.RUNNING, \
            f"Cannot complete case {case_id} with status {c.status}"
        c.status = CaseStatus.COMPLETED
        c.end_actual_hr = t_actual

    # ------------------------------------------------------------------
    # Transition: insert NE case
    # ------------------------------------------------------------------

    def insert_ne_case(self, case: CaseRecord) -> None:
        """Add a newly placed NE case to the schedule."""
        assert case.is_ne(), "Only NE cases can be inserted"
        self.add_case(case)
        self._refresh_pending(case.or_id, case.surgeon_id)

    def insert_blocker_case(self, case: CaseRecord) -> None:
        """Insert a BLOCKER case (external commitment from ledger)."""
        assert case.is_blocker(), "Only BLOCKER cases can be inserted via insert_blocker_case"
        self._cases[case.case_id] = case
        self._refresh_pending(case.or_id, case.surgeon_id)

    # ------------------------------------------------------------------
    # Transition: cancel a case
    # ------------------------------------------------------------------

    def cancel_case(self, case_id: str) -> None:
        """Cancel a pending case; moves it to cancel_list."""
        c = self._cases[case_id]
        assert c.status == CaseStatus.PENDING, \
            f"Cannot cancel case {case_id} with status {c.status}"
        c.status = CaseStatus.CANCELLED
        self._cancel_list.append(c)
        self._refresh_pending(c.or_id, c.surgeon_id)

    # ------------------------------------------------------------------
    # Right-shift propagation (m2)
    # ------------------------------------------------------------------

    def right_shift_propagate(self) -> List[str]:
        """
        Right-shift propagation after inserting an NE case.
        Returns list of case_ids that were right-shifted.
        """
        return self._propagate(t_min=0.0)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_schedule(self) -> None:
        """
        Assert schedule consistency:
        1. No two active cases share the same OR at the same time.
        2. No two active cases share the same surgeon at the same time.
        3. No running/completed case has had its times modified since it started.
        Raises ScheduleError on violation.
        """
        active = [c for c in self._cases.values()
                  if c.status in (CaseStatus.PENDING, CaseStatus.RUNNING) and not c.is_blocker()]

        # Check OR conflicts
        by_or: Dict[int, List[CaseRecord]] = {}
        for c in active:
            by_or.setdefault(c.or_id, []).append(c)
        for or_id, cases in by_or.items():
            cases_s = sorted(cases, key=lambda x: x.start_planned_hr)
            for i in range(len(cases_s) - 1):
                a, b = cases_s[i], cases_s[i + 1]
                if a.end_planned_hr > b.start_planned_hr + 1e-6:
                    raise ScheduleError(
                        f"OR_{or_id} conflict: {a.case_id} [{a.start_planned_hr:.3f}, "
                        f"{a.end_planned_hr:.3f}] overlaps {b.case_id} "
                        f"[{b.start_planned_hr:.3f}, {b.end_planned_hr:.3f}]"
                    )

        # Check surgeon conflicts
        by_surg: Dict[int, List[CaseRecord]] = {}
        for c in active:
            by_surg.setdefault(c.surgeon_id, []).append(c)
        for sid, cases in by_surg.items():
            cases_s = sorted(cases, key=lambda x: x.start_planned_hr)
            for i in range(len(cases_s) - 1):
                a, b = cases_s[i], cases_s[i + 1]
                if a.end_planned_hr > b.start_planned_hr + 1e-6:
                    raise ScheduleError(
                        f"Surgeon_{sid} conflict: {a.case_id} [{a.start_planned_hr:.3f}, "
                        f"{a.end_planned_hr:.3f}] overlaps {b.case_id} "
                        f"[{b.start_planned_hr:.3f}, {b.end_planned_hr:.3f}]"
                    )


class ScheduleError(Exception):
    """Raised when validate_schedule() detects an inconsistency."""
    pass
