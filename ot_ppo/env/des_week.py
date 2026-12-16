"""Discrete-event simulation for one v8 week."""

from __future__ import annotations

import heapq
import math
from typing import Iterable

from ot_ppo import config
from ot_ppo.env.or_hours import reserve_at
from ot_ppo.env.schedule_state import ScheduleState, CaseStatus, CaseType, WeekCase
from ot_ppo.scenario.schema import NEEvent


class WeekDES:
    def __init__(self, schedule: ScheduleState, ne_events: Iterable[NEEvent] = (), start_abs_hr: float = 0.0):
        self.schedule = schedule
        self.ne_events = sorted(ne_events, key=lambda e: e.arrival_abs_hr)
        self.ne_index = 0
        self.t = start_abs_hr
        self.heap: list[tuple[float, int, str]] = []
        self.tie = 0
        self.late_ne: list[WeekCase] = []
        for case in schedule.all_cases():
            if case.status == CaseStatus.PENDING:
                heapq.heappush(self.heap, (case.start_planned_hr, 1, case.case_id))

    def _push(self, t: float, case_id: str) -> None:
        heapq.heappush(self.heap, (t, 1, case_id))

    def register(self, case: WeekCase) -> None:
        """Schedule a case added to the schedule after the DES was built (e.g. a placed NE)."""
        if case.status == CaseStatus.PENDING:
            self._push(case.start_planned_hr, case.case_id)

    def _complete_until(self, t: float) -> None:
        for case in self.schedule.cases.values():
            if case.status == CaseStatus.RUNNING and case.end_actual_hr is not None and case.end_actual_hr <= t + 1e-9:
                case.status = CaseStatus.COMPLETED

    @staticmethod
    def _is_late_ne(case: WeekCase, start_hr: float, or_days=None, *, legacy_reserves=False) -> bool:
        """True if a PENDING regular-OR NE case starts past 18:00 + NE_LATE_TOL_MIN or on Sunday."""
        if not config.NE_AFTER_HOURS_RESERVED_ONLY:
            return False
        if case.case_type not in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE):
            return False
        if case.status != CaseStatus.PENDING:
            return False
        is_reserve = case.or_id in config.RESERVED_ORS if legacy_reserves else reserve_at(case.or_id, start_hr, or_days)
        if case.or_id < 0 or is_reserve:
            return False
        placed = case.placed_start_hr if case.placed_start_hr is not None else case.start_planned_hr
        day = int(math.floor(placed / 24.0))
        start_day = int(math.floor(start_hr / 24.0))
        if day % 7 == 6 or start_day % 7 == 6:
            return True
        tol_hr = config.NE_LATE_TOL_MIN / 60.0
        return start_hr > 24.0 * day + config.T_CLOSE + tol_hr + 1e-9

    def _mark_late_ne(self, case: WeekCase) -> None:
        if all(c.case_id != case.case_id for c in self.late_ne):
            self.late_ne.append(case)

    def advance_to(self, target: float) -> None:
        target = max(target, self.t)
        while self.heap and self.heap[0][0] <= target + 1e-9:
            t, _, case_id = heapq.heappop(self.heap)
            t = max(t, self.t)
            self.t = t
            self._complete_until(t)
            case = self.schedule.cases.get(case_id)
            if case is None or case.status != CaseStatus.PENDING or case.or_id < 0 or case.surgeon_id < 0:
                continue
            ready = case.start_planned_hr
            if case.case_type == CaseType.ELECTIVE:
                ready = max(ready, case.baseline_start_hr)
            if ready > t + 1e-9:
                self._push(ready, case_id)  # planned start moved later: retry then, never drop
                continue
            blockers = [
                c.end_actual_hr for c in self.schedule.cases.values()
                if c.status == CaseStatus.RUNNING and c.end_actual_hr is not None
                and (c.or_id == case.or_id or c.surgeon_id == case.surgeon_id)
            ]
            if blockers:
                self._push(max(blockers), case_id)  # resource busy: retry when it is released
                continue
            if self._is_late_ne(case, t, self.schedule.or_days, legacy_reserves=self.schedule.legacy_reserves):
                self._mark_late_ne(case)
                continue
            case.status = CaseStatus.RUNNING
            case.start_actual_hr = t
            case.end_actual_hr = t + case.actual_block_hr
        self._complete_until(target)
        self.t = target
        self.propagate_delay(target)

    def propagate_delay(self, t: float) -> None:
        """Chain delay: a pending case cannot start before the expected end of the running cases and of
        the earlier pending cases on its OR / surgeon, so a delay cascades to its successors."""
        free_or: dict[int, float] = {}
        free_surgeon: dict[int, float] = {}
        late_ids = {c.case_id for c in self.late_ne}
        pending = []
        for c in self.schedule.cases.values():
            st = c.status
            if st == CaseStatus.RUNNING and c.start_actual_hr is not None:
                end = max(t, c.start_actual_hr + c.expected_block_hr)
                if end > free_or.get(c.or_id, t):
                    free_or[c.or_id] = end
                if end > free_surgeon.get(c.surgeon_id, t):
                    free_surgeon[c.surgeon_id] = end
            elif st == CaseStatus.PENDING and c.or_id >= 0 and c.case_id not in late_ids:
                pending.append(c)
        if not pending:
            return
        pending.sort(key=lambda c: (c.start_planned_hr, c.case_id))
        or_days = self.schedule.or_days
        legacy = self.schedule.legacy_reserves
        for case in pending:
            e = max(t, free_or.get(case.or_id, t), free_surgeon.get(case.surgeon_id, t))
            sp = max(case.start_planned_hr, case.baseline_start_hr, e)
            case.start_planned_hr = sp
            case.end_planned_hr = sp + case.expected_block_hr
            if self._is_late_ne(case, sp, or_days, legacy_reserves=legacy):
                self._mark_late_ne(case)
                late_ids.add(case.case_id)
                continue
            free_or[case.or_id] = case.end_planned_hr
            free_surgeon[case.surgeon_id] = case.end_planned_hr

    def advance_to_next_ne(self) -> NEEvent | None:
        if self.ne_index >= len(self.ne_events):
            return None
        event = self.ne_events[self.ne_index]
        self.ne_index += 1
        self.advance_to(event.arrival_abs_hr)
        return event
