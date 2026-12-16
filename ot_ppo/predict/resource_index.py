"""Per-OR / per-surgeon busy intervals and a fast version of ``find_G``.

``fast_find_G`` follows exactly the same rules as ``ot_ppo.env.tuple_search.find_G``
(Sunday closure, breakdowns of the current day, surgeon morning/afternoon shifts,
on-call outside regular hours, conflicts with pending/running cases). The difference is
that the busy intervals are indexed once per time ``t`` instead of being re-scanned from
``schedule.all_cases()`` for every (OR, surgeon) pair. ``test_G1_predict`` checks the two
implementations against each other.

It can also search with only the OR (``surgeon_id=None``) or only the surgeon
(``or_id=None``); that gives tau_room / tau_surg of spec section 4.1.
"""

from __future__ import annotations

import math
from bisect import bisect_left, insort
from typing import Iterable
from weakref import WeakKeyDictionary

from ot_ppo import config
from ot_ppo.env.or_hours import ne_or_start_rule
from ot_ppo.env.schedule_state import CaseStatus, ScheduleState
from ot_ppo.inputs.static_params import StaticParams

EPS = 1e-9
_ON_CALL = config.ON_CALL_OUTSIDE_REGULAR
_LOOKAHEAD = config.LOOKAHEAD_HR

# (start, end, sigma, case_id)
Entry = tuple[float, float, float, str]


class _StaticTables:
    """Pure-Python cached views of StaticParams to avoid repeated numpy scalar indexing in hot loops."""

    def __init__(self, static: StaticParams):
        n_surg = static.n_surgeon
        # avail_morn[dow][surgeon_id] -> bool (1-based surgeon_id)
        self.morn: tuple[tuple[bool, ...], ...] = tuple(
            tuple(False if h == 0 else bool(static.surgeon_avail_morn(dow, h)) for h in range(n_surg + 1))
            for dow in range(7)
        )
        self.aft: tuple[tuple[bool, ...], ...] = tuple(
            tuple(False if h == 0 else bool(static.surgeon_avail_aft(dow, h)) for h in range(n_surg + 1))
            for dow in range(7)
        )
        self.spec_ors: dict[int, tuple[int, ...]] = {
            s: tuple(
                r for r in range(1, 22)
                if static.or_equipped(s, r) or (config.RESERVE_ALL_SPECIALTIES and r == 21)
            )
            for s in range(1, config.N_SPECIALTY + 1)
        }
        self.spec_surgeons: dict[int, tuple[int, ...]] = {
            s: tuple(sorted(static.qualified_surgeons(s)))
            for s in range(1, config.N_SPECIALTY + 1)
        }


_STATIC_CACHE: WeakKeyDictionary[StaticParams, _StaticTables] = WeakKeyDictionary()


def get_static_tables(static: StaticParams) -> _StaticTables:
    tbl = _STATIC_CACHE.get(static)
    if tbl is None:
        tbl = _StaticTables(static)
        _STATIC_CACHE[static] = tbl
    return tbl


class ResourceIndex:
    """Busy intervals grouped by OR and by surgeon, sorted by start time."""

    def __init__(self):
        self.by_or: dict[int, list[Entry]] = {}
        self.by_surgeon: dict[int, list[Entry]] = {}
        self._starts_or: dict[int, list[float]] = {}
        self._starts_surgeon: dict[int, list[float]] = {}
        self._se_or: dict[int, list[tuple[float, float]]] = {}
        self._se_sg: dict[int, list[tuple[float, float]]] = {}
        self.or_days: dict = {}

    # -- construction -----------------------------------------------------
    def _add(self, or_id: int, surgeon_id: int, entry: Entry) -> None:
        if or_id is not None and or_id >= 0:
            self.by_or.setdefault(or_id, []).append(entry)
        if surgeon_id is not None and surgeon_id >= 0:
            self.by_surgeon.setdefault(surgeon_id, []).append(entry)

    def finalize(self) -> "ResourceIndex":
        for lst in self.by_or.values():
            lst.sort()
        for lst in self.by_surgeon.values():
            lst.sort()
        self._starts_or = {k: [e[0] for e in v] for k, v in self.by_or.items()}
        self._starts_surgeon = {k: [e[0] for e in v] for k, v in self.by_surgeon.items()}
        self._se_or = {k: [(e[0], e[1]) for e in v] for k, v in self.by_or.items()}
        self._se_sg = {k: [(e[0], e[1]) for e in v] for k, v in self.by_surgeon.items()}
        return self

    @classmethod
    def from_schedule(cls, schedule: ScheduleState, t: float) -> "ResourceIndex":
        """Planned view: only information the agent is allowed to see (expected times)."""
        idx = cls()
        idx.or_days = dict(schedule.or_days)
        for c in schedule.cases.values():
            if c.status in (CaseStatus.CANCELLED, CaseStatus.COMPLETED):
                continue
            if c.or_id < 0 and c.surgeon_id < 0:
                continue
            if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
                start = c.start_actual_hr
                end = max(t, start + c.expected_block_hr)
            else:
                start = c.start_planned_hr
                end = c.end_planned_hr
            idx._add(c.or_id, c.surgeon_id, (start, end, float(c.sigma), c.case_id))
        return idx.finalize()

    @classmethod
    def from_intervals(cls, intervals: Iterable[tuple[int, int, float, float, float, str]]) -> "ResourceIndex":
        """Build from (or_id, surgeon_id, start, end, sigma, case_id)."""
        idx = cls()
        for or_id, surgeon_id, start, end, sigma, case_id in intervals:
            idx._add(or_id, surgeon_id, (start, end, sigma, case_id))
        return idx.finalize()

    def with_extra(self, or_id: int, surgeon_id: int, start: float, end: float) -> "ResourceIndex":
        """Copy-on-write overlay used by the dP_het computation."""
        new = ResourceIndex()
        new.or_days = self.or_days
        new.by_or = dict(self.by_or)
        new.by_surgeon = dict(self.by_surgeon)
        new._starts_or = dict(self._starts_or)
        new._starts_surgeon = dict(self._starts_surgeon)
        new._se_or = dict(self._se_or)
        new._se_sg = dict(self._se_sg)
        entry: Entry = (start, end, 0.0, "__virtual__")
        se_entry = (start, end)
        for key, store, starts, se_store in (
            (or_id, new.by_or, new._starts_or, new._se_or),
            (surgeon_id, new.by_surgeon, new._starts_surgeon, new._se_sg),
        ):
            lst = list(store.get(key, ()))
            insort(lst, entry)
            store[key] = lst
            sl = list(starts.get(key, ()))
            insort(sl, start)
            starts[key] = sl
            sel = list(se_store.get(key, ()))
            insort(sel, se_entry)
            se_store[key] = sel
        return new

    # -- queries ------------------------------------------------------------
    def next_start(self, or_id: int, surgeon_id: int, g: float) -> float | None:
        """Earliest start >= g among intervals of the OR or of the surgeon."""
        best = None
        for starts, key in ((self._starts_or, or_id), (self._starts_surgeon, surgeon_id)):
            lst = starts.get(key)
            if not lst:
                continue
            i = bisect_left(lst, g - EPS)
            if i < len(lst):
                best = lst[i] if best is None else min(best, lst[i])
        return best

    def entries(self, or_id: int | None, surgeon_id: int | None) -> list[Entry]:
        out: list[Entry] = []
        if or_id is not None:
            out.extend(self.by_or.get(or_id, ()))
        if surgeon_id is not None:
            out.extend(self.by_surgeon.get(surgeon_id, ()))
        return out


def fast_find_G(
    index: ResourceIndex,
    or_id: int | None,
    surgeon_id: int | None,
    t: float,
    d_bar: float,
    static: StaticParams,
    breakdowns_by_day: dict[int, set[int]],
    g_start: float | None = None,
    _tbl: _StaticTables | None = None,
) -> float | None:
    """Earliest feasible start >= max(t, g_start) for the OR/surgeon (None = no constraint).

    ``g_start`` is only a lower bound that the caller knows to be <= the true answer
    (for instance the single-resource G); it never changes the result, only the speed.
    """
    tbl = _tbl if _tbl is not None else get_static_tables(static)
    morn_tbl = tbl.morn
    aft_tbl = tbl.aft
    limit = t + _LOOKAHEAD
    g = t if g_start is None else (t if t >= g_start else g_start)
    or_se = index._se_or.get(or_id, ()) if or_id is not None else ()
    sg_se = index._se_sg.get(surgeon_id, ()) if surgeon_id is not None else ()

    for _ in range(2000):
        if g > limit + EPS:
            return None
        if or_id is not None:
            next_g = ne_or_start_rule(or_id, g, d_bar, index.or_days)
            if next_g > g:
                g = next_g
                continue
        day = int(math.floor(g / 24.0))
        dow = day % 7
        tau = g - 24.0 * day
        if or_id is not None and or_id in breakdowns_by_day.get(day, ()):
            g = 24.0 * (day + 1)
            continue
        if surgeon_id is not None:
            if tau < 5.0:
                if not morn_tbl[dow][surgeon_id]:
                    if aft_tbl[dow][surgeon_id]:
                        g = 24.0 * day + 5.0
                        continue
                    if _ON_CALL:
                        g = 24.0 * day + 10.0
                        continue
                    g = 24.0 * (day + 1)
                    continue
            elif tau < 10.0:
                if not aft_tbl[dow][surgeon_id]:
                    if _ON_CALL:
                        g = 24.0 * day + 10.0
                        continue
                    g = 24.0 * (day + 1)
                    continue
        c_end = g + d_bar
        conflict_end = None
        limit_start = c_end - EPS
        g_thr = g + EPS
        # Both _se_or and _se_sg are sorted by start time, so break once start >= c_end - EPS.
        for start, end in or_se:
            if start >= limit_start:
                break
            if g_thr <= end and (conflict_end is None or end > conflict_end):
                conflict_end = end
        for start, end in sg_se:
            if start >= limit_start:
                break
            if g_thr <= end and (conflict_end is None or end > conflict_end):
                conflict_end = end
        if conflict_end is not None:
            g = conflict_end
            continue
        return g
    return None
