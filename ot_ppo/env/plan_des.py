"""Weekly DES that also pulls placed NE earlier when a case finishes early (design document, sections 8.1 and 8.3).

Same simulation as ``WeekDES`` otherwise. At every completion, each NE whose set-up has not started may start earlier on
the SAME OR and surgeon, when both are free and every case planned before it on that OR or surgeon is done first. The
expected end is used for cases still running.
"""

from __future__ import annotations

import heapq

from ot_ppo.env.des_week import WeekDES
from ot_ppo.env.schedule_state import CaseStatus, CaseType, WeekCase
from ot_ppo.env.tuple_search import _find_G_core

EPS = 1e-9
COMPLETION = 0            # WeekDES uses 1 for starts, so a completion comes first at the same time


class PlanDES(WeekDES):
    def __init__(self, schedule, ne_events=(), start_abs_hr: float = 0.0):
        super().__init__(schedule, ne_events, start_abs_hr)
        self.running: dict[str, WeekCase] = {}
        self._pending_ne: set[str] = {
            c.case_id for c in schedule.cases.values()
            if c.status == CaseStatus.PENDING and c.case_type != CaseType.ELECTIVE and c.or_id >= 0
        }
        self.static = None
        self.public_breakdowns = None
        self.n_pulled = 0
        self.pulled_hr = 0.0

    def register(self, case: WeekCase) -> None:
        super().register(case)
        if case.status == CaseStatus.PENDING and case.case_type != CaseType.ELECTIVE and case.or_id >= 0:
            self._pending_ne.add(case.case_id)

    def bind(self, static, public_breakdowns) -> "PlanDES":
        """``public_breakdowns(day)``: ORs already announced as broken on that day."""
        self.static, self.public_breakdowns = static, public_breakdowns
        return self

    def push_completion(self, case: WeekCase) -> None:
        heapq.heappush(self.heap, (case.end_actual_hr, COMPLETION, case.case_id))

    def next_completion(self) -> float | None:
        """Time of the next simulated completion: only used to wake the queue at that event."""
        return min((c.end_actual_hr for c in self.running.values()), default=None)

    def advance_to(self, target: float) -> None:
        target = max(target, self.t)
        while self.heap and self.heap[0][0] <= target + EPS:
            at, kind, case_id = heapq.heappop(self.heap)
            self.t = t = max(at, self.t)
            if kind == COMPLETION:
                case = self.running.pop(case_id)
                case.status = CaseStatus.COMPLETED
                if not (self.heap and self.heap[0][1] == COMPLETION and self.heap[0][0] <= t + EPS):
                    self.pull_ne(t)                               # once, after the last completion of this instant
                continue
            case = self.schedule.cases.get(case_id)
            if case is None or case.status != CaseStatus.PENDING or case.or_id < 0 or case.surgeon_id < 0:
                continue
            ready = case.start_planned_hr
            if case.case_type == CaseType.ELECTIVE:
                ready = max(ready, case.baseline_start_hr)
            if ready > t + EPS:
                self._push(ready, case_id)
                continue
            blockers = [c.end_actual_hr for c in self.running.values()
                        if c.or_id == case.or_id or c.surgeon_id == case.surgeon_id]
            if blockers:
                self._push(max(blockers), case_id)
                continue
            if self._is_late_ne(case, t, self.schedule.or_days, legacy_reserves=self.schedule.legacy_reserves):
                self._mark_late_ne(case)
                continue
            case.status = CaseStatus.RUNNING
            case.start_actual_hr = t
            case.end_actual_hr = t + case.actual_block_hr
            self._pending_ne.discard(case_id)
            self.running[case_id] = case
            self.push_completion(case)
        self.t = target
        self.propagate_delay(target)

    def pull_ne(self, t: float) -> None:
        if self.static is None or not self._pending_ne:
            return
        cases = self.schedule.cases
        late = {c.case_id for c in self.late_ne} if self.late_ne else ()
        waiting = []
        stale = []
        for cid in self._pending_ne:
            c = cases.get(cid)
            if c is None or c.status != CaseStatus.PENDING or c.or_id < 0:
                stale.append(cid)
                continue
            if cid not in late and c.start_planned_hr > t + EPS:
                waiting.append(c)
        for cid in stale:
            self._pending_ne.discard(cid)
        if not waiting:
            return
        waiting.sort(key=lambda c: (c.start_planned_hr, c.case_id))

        # Index active cases (RUNNING + PENDING) only for ORs / surgeons touched by waiting NEs (1 pass!)
        need_ors = {c.or_id for c in waiting}
        need_sgs = {c.surgeon_id for c in waiting}
        by_or: dict[int, list[WeekCase]] = {}
        by_sg: dict[int, list[WeekCase]] = {}
        for x in cases.values():
            st = x.status
            if st != CaseStatus.RUNNING and st != CaseStatus.PENDING:
                continue
            if x.or_id in need_ors:
                by_or.setdefault(x.or_id, []).append(x)
            if x.surgeon_id in need_sgs:
                by_sg.setdefault(x.surgeon_id, []).append(x)

        bd = self.public_breakdowns(int(t // 24))
        or_days = self.schedule.or_days
        legacy = self.schedule.legacy_reserves
        for c in waiting:
            blockers, first = [], t
            c_key = (c.start_planned_hr, c.case_id)
            seen_ids: set[str] = {c.case_id}
            for bucket in (by_or.get(c.or_id, ()), by_sg.get(c.surgeon_id, ())):
                for x in bucket:
                    xid = x.case_id
                    if xid in seen_ids:
                        continue
                    seen_ids.add(xid)
                    if x.status == CaseStatus.RUNNING:
                        blockers.append((x.start_actual_hr, max(t, x.start_actual_hr + x.expected_block_hr), True))
                    elif x.status == CaseStatus.PENDING:
                        blockers.append((x.start_planned_hr, x.end_planned_hr, False))
                        if (x.start_planned_hr, xid) < c_key:
                            first = max(first, x.end_planned_hr)       # keep the order chosen by PPO
            if first >= c.start_planned_hr - EPS:
                continue
            g = _find_G_core(c.or_id, c.surgeon_id, first, c.expected_block_hr, self.static,
                             bd, blockers, or_days, (),
                             c.reserved_only and not legacy)
            if g is not None and g < c.start_planned_hr - 1e-6:
                self.n_pulled += 1
                self.pulled_hr += c.start_planned_hr - g
                c.start_planned_hr = c.placed_start_hr = g
                c.end_planned_hr = g + c.expected_block_hr
                self.register(c)
