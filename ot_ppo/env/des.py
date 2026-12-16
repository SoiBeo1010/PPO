"""
env/des.py – Discrete-event simulation clock for the OR environment.

Events:
  CASE_START_CHECK – a pending case checks if it can begin (OR free, surgeon free, time reached)
  CASE_COMPLETE    – a running case finishes (frees OR and surgeon, triggering start checks)

Strict Information Barrier (Rule 4):
  - Agent NEVER sees _actual_block_hr, duration_actual_hr, or elective_actual_hr.
  - ONLY DESClock accesses these fields to determine the CASE_COMPLETE timestamp.
  - CaseRecord._actual_block_hr is set and read exclusively by DESClock.
"""

from __future__ import annotations

import heapq
import math
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

from ot_ppo import config
from ot_ppo.env.schedule import Schedule, CaseRecord, CaseStatus, CaseType
from ot_ppo.scenario.schema import NEEvent, DayScenario


class EventType(Enum):
    CASE_COMPLETE = 0      # higher priority (pops first on tie)
    CASE_START_CHECK = 1   # lower priority


class DESClock:
    """
    Discrete-event simulation clock.

    Parameters
    ----------
    schedule : Schedule
        Mutable schedule state.
    ne_events : list[NEEvent]
        Sorted list of NE arrival events.
    scenario : Optional[DayScenario]
        Contains actual durations (HIDDEN from observation/actions).
    elective_case_meta : Optional[dict[str, tuple[float, float]]]
        Map of case_id -> (setup_hr, cleanup_hr) for elective cases.
    """

    def __init__(
        self,
        schedule: Schedule,
        ne_events: List[NEEvent],
        scenario: Optional[DayScenario] = None,
        elective_case_meta: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        self._schedule = schedule
        self._ne_queue = list(ne_events)
        self._ne_index = 0
        self._scenario = scenario
        self._t = 0.0
        self._event_heap: List[Tuple] = []  # (t, priority, tie, etype, case_id)
        self._tie = 0

        # Initialise _actual_block_hr for all elective cases in schedule
        elec_actual = scenario.elective_actual_hr if scenario is not None else None
        meta = elective_case_meta or {}

        for c in schedule.all_cases():
            if c.status == CaseStatus.RUNNING:
                # Case from previous day already in progress across day boundary
                end_t = c.end_actual_hr if c.end_actual_hr is not None else c.end_planned_hr
                c._actual_block_hr = end_t
                self._push(end_t, EventType.CASE_COMPLETE, c.case_id)
            elif c.status == CaseStatus.PENDING and c.case_id.startswith("CARRYIN_"):
                # Carry-in case starting later today
                self._push(c.start_planned_hr, EventType.CASE_START_CHECK, c.case_id)
            elif c.case_type == CaseType.ELECTIVE:
                if config.ELECTIVE_DURATION_MODE in ("lognormal", "actual"):
                    if elec_actual is None or c.case_id not in elec_actual:
                        raise ValueError(
                            f"ELECTIVE_DURATION_MODE is '{config.ELECTIVE_DURATION_MODE}' but missing actual duration for case '{c.case_id}'"
                        )
                    setup, cleanup = meta.get(c.case_id, (0.0, 0.0))
                    actual_surgery = elec_actual[c.case_id]
                    c._actual_block_hr = setup + actual_surgery + cleanup
                elif config.ELECTIVE_DURATION_MODE == "expected":
                    c._actual_block_hr = c.expected_block_hr
                else:
                    raise ValueError(f"Unknown ELECTIVE_DURATION_MODE: {config.ELECTIVE_DURATION_MODE}")
                # Push initial start check at planned start
                self._push(c.start_planned_hr, EventType.CASE_START_CHECK, c.case_id)

    def _push(self, t: float, etype: EventType, case_id: str) -> None:
        priority = 0 if etype == EventType.CASE_COMPLETE else 1
        heapq.heappush(self._event_heap, (t, priority, self._tie, etype, case_id))
        self._tie += 1

    @property
    def t(self) -> float:
        return self._t

    # ------------------------------------------------------------------
    # Advance DES to target time t (Rule 1 & Rule 2)
    # ------------------------------------------------------------------

    def advance_to(self, t_target: float) -> None:
        """
        Rule 1: Run DES up to time t_target before any decision.
        - Case with scheduled/planned start <= t_target and free resources starts (RUNNING).
        - Case with actual finish <= t_target completes (COMPLETED).
        Rule 2: Update planned times of all remaining PENDING cases with right-shift propagation.
        """
        while True:
            # 1. Process all heap events with timestamp <= t_target
            progressed = False
            while self._event_heap and self._event_heap[0][0] <= t_target + 1e-9:
                t, _, _, etype, case_id = heapq.heappop(self._event_heap)
                self._t = t

                if etype == EventType.CASE_COMPLETE:
                    self._complete_case(case_id, t)
                    progressed = True
                elif etype == EventType.CASE_START_CHECK:
                    started = self._try_start_case(case_id, t)
                    if started:
                        progressed = True

            # 2. Check if any pending case with start <= t_target can now start
            started_any = False
            pending = sorted(
                self._schedule.pending_cases(),
                key=lambda x: (x.start_planned_hr, x.case_id)
            )
            for c in pending:
                if c.start_planned_hr <= t_target + 1e-9:
                    if self._try_start_case(c.case_id, max(self._t, c.start_planned_hr)):
                        started_any = True

            if not progressed and not started_any:
                break

        self._t = t_target

        # Rule 2: propagate right-shift to ensure consistency of pending cases
        self._schedule.propagate_pending(t_target)

    def advance_to_next_ne(self) -> Optional[NEEvent]:
        """
        Advance simulation to the next NE arrival and return that NEEvent.
        Returns None when all NE events have been processed.
        """
        if self._ne_index >= len(self._ne_queue):
            return None
        ne = self._ne_queue[self._ne_index]
        self._ne_index += 1
        self.advance_to(ne.time_hr)
        return ne

    def run_to_end(self) -> None:
        """
        Run simulation to completion after all NE decisions are done.
        """
        while self._event_heap:
            t, _, _, etype, case_id = heapq.heappop(self._event_heap)
            self._t = t
            if etype == EventType.CASE_COMPLETE:
                self._complete_case(case_id, t)
            elif etype == EventType.CASE_START_CHECK:
                self._try_start_case(case_id, t)

            # Check if any pending cases can start now
            for c in self._schedule.pending_cases():
                if c.start_planned_hr <= self._t + 1e-9:
                    self._try_start_case(c.case_id, self._t)

    # ------------------------------------------------------------------
    # Event notification from environment / actions
    # ------------------------------------------------------------------

    def notify_ne_placed(self, ne: NEEvent) -> None:
        """
        Called after agent or fallback places an NE case.
        DESClock attaches the hidden actual duration to CaseRecord._actual_block_hr
        and schedules a start check.
        """
        c = self._schedule.get_case(ne.case_id)
        if config.ELECTIVE_DURATION_MODE == "expected":
            c._actual_block_hr = ne.block_expected_hr
        else:
            c._actual_block_hr = ne.block_actual_hr
        self._push(c.start_planned_hr, EventType.CASE_START_CHECK, c.case_id)

    def notify_schedule_updated(self) -> None:
        """
        Re-push start checks for all remaining pending cases after an action.
        """
        for c in self._schedule.pending_cases():
            self._push(c.start_planned_hr, EventType.CASE_START_CHECK, c.case_id)
        # Advance clock at current time to start any case that can start now
        for c in self._schedule.pending_cases():
            if c.start_planned_hr <= self._t + 1e-9:
                self._try_start_case(c.case_id, self._t)

    # ------------------------------------------------------------------
    # Internal event handlers
    # ------------------------------------------------------------------

    def _try_start_case(self, case_id: str, t: float) -> bool:
        """Attempt to start a pending case at time t. Returns True if started."""
        c = self._schedule.get_case(case_id)
        if c.status != CaseStatus.PENDING:
            return False

        # Elective cases cannot start before planned time
        if c.case_type == CaseType.ELECTIVE and t < c.start_planned_hr - 1e-9:
            self._push(c.start_planned_hr, EventType.CASE_START_CHECK, case_id)
            return False

        # Check OR free
        running_or = self._schedule.or_running_case(c.or_id)
        if running_or is not None and running_or.case_id != case_id:
            return False

        # Check surgeon free
        running_surg = self._schedule.surgeon_running_case(c.surgeon_id)
        if running_surg is not None and running_surg.case_id != case_id:
            return False

        if t < c.start_planned_hr - 1e-9:
            self._push(c.start_planned_hr, EventType.CASE_START_CHECK, case_id)
            return False

        # Check Sunday closed OR
        if c.or_id not in config.SUNDAY_OPEN_ORS:
            day_idx = self._scenario.day_index if self._scenario else 0
            abs_day = int(math.floor((24.0 * day_idx + t) / 24.0))
            if abs_day % 7 == 6:
                mon_t = 24.0 * (abs_day + 1) - 24.0 * day_idx
                self._push(mon_t, EventType.CASE_START_CHECK, case_id)
                return False

        # Start the case
        self._schedule.mark_started(case_id, t)
        complete_t = t + c._actual_block_hr
        self._push(complete_t, EventType.CASE_COMPLETE, case_id)
        return True

    def _complete_case(self, case_id: str, t: float) -> None:
        c = self._schedule.get_case(case_id)
        if c.status != CaseStatus.RUNNING:
            return
        self._schedule.mark_completed(case_id, t)
        # Trigger start checks for waiting pending cases on this OR and of this surgeon
        for pc in self._schedule.pending_cases():
            if pc.or_id == c.or_id or pc.surgeon_id == c.surgeon_id:
                self._push(t, EventType.CASE_START_CHECK, pc.case_id)
