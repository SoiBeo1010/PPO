"""
ot_ppo/deploy/busy_ledger.py – Global Busy Ledger for multi-day scheduling.

Maintains absolute busy intervals [start_abs_hr, end_abs_hr) for all ORs and surgeons
across the entire deployment timeline [0, total_days * 24.0).
Eliminates carry-in boundary truncation and prevents multi-day schedule collisions.
Supports both planned (expected) and simulation (actual) intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from ot_ppo.env.schedule import CaseType


@dataclass
class BusyInterval:
    case_id: str
    case_type: CaseType
    specialty: int
    or_id: int
    surgeon_id: int
    day_index: int              # original day index (0..total_days-1)
    start_abs_hr: float
    end_abs_hr: float
    actual_start_abs_hr: Optional[float] = None
    actual_end_abs_hr: Optional[float] = None


class GlobalBusyLedger:
    """
    Tracks all committed surgical intervals on a single absolute timeline.
    """

    def __init__(self, total_days: int = 70):
        self.total_days = total_days
        # Maps or_id -> list of BusyInterval
        self.or_intervals: Dict[int, List[BusyInterval]] = {}
        # Maps surgeon_id -> list of BusyInterval
        self.surgeon_intervals: Dict[int, List[BusyInterval]] = {}
        # All intervals
        self.all_intervals: List[BusyInterval] = []
        # Fast lookup by case_id
        self._cases: Dict[str, BusyInterval] = {}

    def add_case(
        self,
        case_id: str,
        case_type: CaseType,
        specialty: int,
        or_id: int,
        surgeon_id: int,
        day_index: int,
        start_abs_hr: float,
        end_abs_hr: float,
        actual_start_abs_hr: Optional[float] = None,
        actual_end_abs_hr: Optional[float] = None,
    ) -> BusyInterval:
        """Add or update a committed case in the ledger."""
        if case_id in self._cases:
            self.remove_case(case_id)

        interval = BusyInterval(
            case_id=case_id,
            case_type=case_type,
            specialty=specialty,
            or_id=or_id,
            surgeon_id=surgeon_id,
            day_index=day_index,
            start_abs_hr=start_abs_hr,
            end_abs_hr=end_abs_hr,
            actual_start_abs_hr=actual_start_abs_hr,
            actual_end_abs_hr=actual_end_abs_hr,
        )
        self.all_intervals.append(interval)
        self._cases[case_id] = interval

        self.or_intervals.setdefault(or_id, []).append(interval)
        self.or_intervals[or_id].sort(key=lambda x: (x.start_abs_hr, x.end_abs_hr))

        self.surgeon_intervals.setdefault(surgeon_id, []).append(interval)
        self.surgeon_intervals[surgeon_id].sort(key=lambda x: (x.start_abs_hr, x.end_abs_hr))

        return interval

    def update_actual(
        self,
        case_id: str,
        actual_start_abs_hr: float,
        actual_end_abs_hr: float,
    ) -> None:
        """Update actual execution times for a case after simulation."""
        if case_id in self._cases:
            it = self._cases[case_id]
            it.actual_start_abs_hr = actual_start_abs_hr
            it.actual_end_abs_hr = actual_end_abs_hr

    def check_conflict(
        self,
        or_id: int,
        surgeon_id: int,
        start_abs_hr: float,
        end_abs_hr: float,
        ignore_case_id: Optional[str] = None,
    ) -> bool:
        """Check if [start_abs_hr, end_abs_hr] overlaps any existing interval on OR or surgeon."""
        for it in self.or_intervals.get(or_id, []):
            if ignore_case_id and it.case_id == ignore_case_id:
                continue
            if start_abs_hr < it.end_abs_hr - 1e-9 and end_abs_hr > it.start_abs_hr + 1e-9:
                return True

        for it in self.surgeon_intervals.get(surgeon_id, []):
            if ignore_case_id and it.case_id == ignore_case_id:
                continue
            if start_abs_hr < it.end_abs_hr - 1e-9 and end_abs_hr > it.start_abs_hr + 1e-9:
                return True

        return False

    def remove_case(self, case_id: str) -> None:
        """Remove a case from the ledger."""
        if case_id not in self._cases:
            return
        it = self._cases.pop(case_id)
        if it in self.all_intervals:
            self.all_intervals.remove(it)
        if it.or_id in self.or_intervals and it in self.or_intervals[it.or_id]:
            self.or_intervals[it.or_id].remove(it)
        if it.surgeon_id in self.surgeon_intervals and it in self.surgeon_intervals[it.surgeon_id]:
            self.surgeon_intervals[it.surgeon_id].remove(it)

    def get_day_blockers(
        self,
        day_index: int,
        lookahead_hr: float = 96.0,
    ) -> List[BusyInterval]:
        """
        Return all committed intervals intersecting [24*d, 24*d + lookahead_hr),
        EXCLUDING elective cases belonging originally to day_index itself.
        """
        t0 = 24.0 * day_index
        t1 = t0 + lookahead_hr
        blockers = []

        for it in self.all_intervals:
            # Check intersection with [t0, t1)
            # Use actual end if available, else planned end
            end_hr = it.actual_end_abs_hr if it.actual_end_abs_hr is not None else it.end_abs_hr
            start_hr = it.actual_start_abs_hr if it.actual_start_abs_hr is not None else it.start_abs_hr

            if end_hr > t0 + 1e-9 and start_hr < t1 - 1e-9:
                # Exclude elective cases originating from day_index itself
                if it.case_type == CaseType.ELECTIVE and it.day_index == day_index:
                    continue
                blockers.append(it)

        return blockers

    def find_all_overlaps(self, mode: str = "expected") -> List[str]:
        """
        Verify entire ledger across all days for any overlaps on OR or surgeon.
        mode can be 'expected' or 'actual'.
        """
        overlaps = []

        # Check OR overlaps
        for or_id, intervals in self.or_intervals.items():
            if mode == "actual":
                items = [
                    (
                        it.actual_start_abs_hr if it.actual_start_abs_hr is not None else it.start_abs_hr,
                        it.actual_end_abs_hr if it.actual_end_abs_hr is not None else it.end_abs_hr,
                        it,
                    )
                    for it in intervals
                ]
            else:
                items = [(it.start_abs_hr, it.end_abs_hr, it) for it in intervals]

            items.sort(key=lambda x: (x[0], x[1]))
            for i in range(len(items) - 1):
                s1, e1, c1 = items[i]
                s2, e2, c2 = items[i + 1]
                if s2 < e1 - 1e-6:
                    overlaps.append(
                        f"OR_{or_id} overlap ({mode}): {c1.case_id} [{s1:.3f}, {e1:.3f}] "
                        f"and {c2.case_id} [{s2:.3f}, {e2:.3f}]"
                    )

        # Check Surgeon overlaps
        for sid, intervals in self.surgeon_intervals.items():
            if mode == "actual":
                items = [
                    (
                        it.actual_start_abs_hr if it.actual_start_abs_hr is not None else it.start_abs_hr,
                        it.actual_end_abs_hr if it.actual_end_abs_hr is not None else it.end_abs_hr,
                        it,
                    )
                    for it in intervals
                ]
            else:
                items = [(it.start_abs_hr, it.end_abs_hr, it) for it in intervals]

            items.sort(key=lambda x: (x[0], x[1]))
            for i in range(len(items) - 1):
                s1, e1, c1 = items[i]
                s2, e2, c2 = items[i + 1]
                if s2 < e1 - 1e-6:
                    overlaps.append(
                        f"Surgeon_{sid} overlap ({mode}): {c1.case_id} [{s1:.3f}, {e1:.3f}] "
                        f"and {c2.case_id} [{s2:.3f}, {e2:.3f}]"
                    )

        return overlaps
