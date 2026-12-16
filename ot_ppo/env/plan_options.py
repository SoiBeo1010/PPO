"""Complete schedules offered to PPO: action (r, h, m, k).

A plan places the new NE on (r, h) from G and gives a valid slot to every case it displaces, so nothing is left to
repair afterwards. m1 uses an empty slot, m2 shifts the electives later in their day, m3 gives them another
room / surgeon / time / day. k0 keeps the placed NE; k1 moves the placed NE (set-up not started) that block an earlier
start of the new NE.

Times are absolute hours (working day of day d = [24 d, 24 d + 10)). A slot is set-up + surgery + clean-up; the wait of
an NE ends when its surgery starts (slot start + set-up).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from ot_ppo import config
from ot_ppo.env.or_hours import ne_or_start_rule, reserve_at
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.transitions import on_duty_throughout
from ot_ppo.env.tuple_search import _find_G_core, _tuple_sets

EPS = 1e-9
TOL = 1e-6
RUNNING, PLACED_NE, ELECTIVE = 0, 1, 2
# How an elective hit by m3 is moved. Every plan is complete: a case that has no slot of the wanted kind takes the next.
M3_WAYS = {
    "same": ("same", "keep", "swap", "other"),      # same time, other room / surgeon
    "keep": ("keep", "swap", "other"),              # same day, same surgeon
    "swap": ("swap", "keep", "other"),              # same day, other surgeon
    "other": ("other", "keep", "swap"),             # nearest other day
}


def arrival_of(c: WeekCase) -> float:
    return c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr


def day_of(c: WeekCase) -> int:
    """Calendar day of the appointment of an elective."""
    return int(c.baseline_start_hr // 24)


def move_weight(category: int) -> float:
    """lambda_i = 120 / H_i, in minutes of NE wait per day moved."""
    return config.MOVE_WEIGHT_SCALE * config.NE_DEADLINE_HR * 60.0 / config.ELECTIVE_LIMIT_DAYS[int(category)]


def move_penalty(orig: dict[str, WeekCase], cases: dict[str, WeekCase]) -> tuple[float, int]:
    """(sum of lambda_i x days, days) of the final schedule against the original one; never cumulated per move."""
    total, days = 0.0, 0
    for cid, o in orig.items():
        d = abs(day_of(cases[cid]) - day_of(o))
        if d:
            total += move_weight(o.urgency_category) * d
            days += d
    return total, days


@dataclass
class Plan:
    or_id: int
    surgeon_id: int
    G: float                                                    # slot start (set-up) of the new NE
    m: int                                                      # 0, 1, 2 = m1, m2, m3
    k: int                                                      # 0 keep the placed NE, 1 move the blocking ones
    way: str = ""
    moves: dict[str, tuple[int, int, float]] = field(default_factory=dict)      # case_id -> (OR, surgeon, slot start)
    wait: float = 0.0                                           # new NE, hours from arrival to surgery
    on_time: bool = True
    dwait_old: float = 0.0                                      # hours added to the placed NE that are moved
    n_ne_moved: int = 0
    n_elective: int = 0
    n_same_time: int = 0
    n_same_day: int = 0
    n_other_day: int = 0
    n_room: int = 0
    n_surgeon: int = 0
    days: int = 0                                               # change of sum(days from the original day)
    move_min: float = 0.0                                       # change of sum(lambda_i x days)
    d_ot: float = 0.0                                           # change of the expected overtime, hours

    @property
    def signature(self):
        return (self.or_id, self.surgeon_id, round(self.G, 6),
                frozenset((cid, r, h, round(g, 6)) for cid, (r, h, g) in self.moves.items()))

    @property
    def d_cost(self) -> float:
        """Expected change of U in minutes, the wait of the new NE counted from its arrival."""
        return 60.0 * self.d_ot + config.W_REWARD_WEIGHT * (60.0 * (self.wait + self.dwait_old) + self.move_min)


class PlanContext:
    """Read-only view of one decision time: busy intervals by OR and surgeon, with light drafts on top.

    A draft is (removed ids, added slots); ``added`` holds tuples (case_id, OR, surgeon, start, end)."""

    def __init__(self, schedule: ScheduleState, static, t: float, public_breakdowns: set[int],
                 orig: dict[str, WeekCase], last_day: int):
        """``last_day``: last day whose published elective schedule is loaded."""
        self.schedule, self.static, self.t = schedule, static, t
        self.public, self.orig, self.last_day = public_breakdowns, orig, last_day
        self.today = int(t // 24)
        self.by_or: dict[int, list] = {}
        self.by_sg: dict[int, list] = {}
        self.blk_or: dict[int, list] = {}
        self.blk_sg: dict[int, list] = {}
        self.el_or: dict[int, list] = {}
        self.el_sg: dict[int, list] = {}
        self.el_iv_or: dict[int, list] = {}
        self.el_iv_sg: dict[int, list] = {}
        self.placed_or: dict[int, list] = {}
        self.placed_sg: dict[int, list] = {}
        self.run_or: dict[int, list] = {}
        self.run_sg: dict[int, list] = {}
        self.day_or: dict[tuple[int, int], list] = {}
        self.day_sg: dict[tuple[int, int], list] = {}
        self.ot_end: dict[tuple[int, int], dict[str, float]] = {}
        self._member_py = getattr(static, "_member_py", None)
        self._morn_py = getattr(static, "_morn_py", None)
        self._aft_py = getattr(static, "_aft_py", None)
        self._qual_surg_py = getattr(static, "_qual_surg_py", None)
        self._equipped_py = getattr(static, "_equipped_py", None)
        for c in schedule.cases.values():
            st = c.status
            if st == CaseStatus.CANCELLED or c.or_id < 0:
                continue
            if st == CaseStatus.COMPLETED:
                end = c.end_actual_hr
            elif st == CaseStatus.RUNNING:
                end = max(t, c.start_actual_hr + c.expected_block_hr)
            else:
                end = c.end_planned_hr
            if c.case_type == CaseType.ELECTIVE:
                self.ot_end.setdefault((day_of(c), c.or_id), {})[c.case_id] = end
            if st == CaseStatus.COMPLETED:
                continue
            r, h = c.or_id, c.surgeon_id
            if st == CaseStatus.RUNNING:
                iv = (c.start_actual_hr, end, c.case_id, RUNNING)
                rb = (c.start_actual_hr, end, True)
                self.blk_or.setdefault(r, []).append(rb)
                self.blk_sg.setdefault(h, []).append(rb)
                self.run_or.setdefault(r, []).append(rb)
                self.run_sg.setdefault(h, []).append(rb)
            elif c.case_type == CaseType.ELECTIVE:
                iv = (c.start_planned_hr, end, c.case_id, ELECTIVE)
                eb = (c.start_planned_hr, end, False)
                self.el_or.setdefault(r, []).append(eb)
                self.el_sg.setdefault(h, []).append(eb)
                self.el_iv_or.setdefault(r, []).append(iv)
                self.el_iv_sg.setdefault(h, []).append(iv)
            else:
                iv = (c.start_planned_hr, end, c.case_id, PLACED_NE)
                pb = (c.start_planned_hr, end, False)
                self.blk_or.setdefault(r, []).append(pb)
                self.blk_sg.setdefault(h, []).append(pb)
                self.placed_or.setdefault(r, []).append(iv)
                self.placed_sg.setdefault(h, []).append(iv)
            self.by_or.setdefault(r, []).append(iv)
            self.by_sg.setdefault(h, []).append(iv)
            d0 = int(iv[0] // 24)
            d1 = int((end - EPS) // 24)
            if d0 == d1:
                self.day_or.setdefault((r, d0), []).append(iv)
                self.day_sg.setdefault((h, d0), []).append(iv)
            else:
                for d in range(d0, d1 + 1):
                    self.day_or.setdefault((r, d), []).append(iv)
                    self.day_sg.setdefault((h, d), []).append(iv)
        plan = schedule.or_days.get(self.today)
        self.reserve_ors = set(config.RESERVED_ORS) | (set(plan.temporary) if plan else set())
        self._rooms: dict = {}
        self._day_surgs: dict = {}
        self._merged: dict = {}
        self._gaps: dict = {}
        self._ne_slots: dict = {}

    # ---- draft helpers --------------------------------------------------------------------------------------
    def busy(self, r: int, h: int, removed=frozenset(), added=()) -> list:
        """Intervals on OR r or surgeon h (a case using both appears twice)."""
        out = [iv for iv in self.by_or.get(r, ()) if iv[2] not in removed]
        out += [iv for iv in self.by_sg.get(h, ()) if iv[2] not in removed]
        out += [(s, e, cid, PLACED_NE) for cid, r2, h2, s, e in added if r2 == r or h2 == h]
        return out

    @staticmethod
    def hits(r: int, h: int, s: float, e: float, added) -> bool:
        return any((r2 == r or h2 == h) and s < e2 - EPS and s2 < e - EPS for _, r2, h2, s2, e2 in added)

    def _member_ok(self, h: int, specialty: int) -> bool:
        if self._member_py is not None:
            return self._member_py[h][specialty]
        return h in self.static.qualified_surgeons(specialty)

    # ---- NE slots -------------------------------------------------------------------------------------------
    def ne_pairs(self, ne: WeekCase) -> list[tuple[int, int, int]]:
        """(row, OR, surgeon) of the V9 tuple table, with its rule for OR 9 and for rerouted late NE."""
        return [
            (row, r, h) for row, (r, h) in enumerate(_tuple_sets(ne.specialty, self.static))
            if (not ne.reserved_only or r in self.reserve_ors)
            and (self.schedule.legacy_reserves or r != 9 or self.static.or_equipped(ne.specialty, 9))
        ]

    def ne_start(self, ne: WeekCase, r: int, h: int, t: float, busy: list, *, over_electives=False) -> float | None:
        """Earliest slot start >= t under the V9 opening, duty and reserve rules. ``over_electives`` lets the slot
        overlap pending electives (never in a temporary OR)."""
        elective = [(s, e, False) for s, e, _, kind in busy if kind == ELECTIVE]
        block = [(s, e, kind == RUNNING) for s, e, _, kind in busy if kind != ELECTIVE]
        if not over_electives:
            block += elective
        g = _find_G_core(r, h, t, ne.expected_block_hr, self.static, self.public, block, self.schedule.or_days,
                         elective, ne.reserved_only and not self.schedule.legacy_reserves)
        return g if g is None or g <= self.t + config.LOOKAHEAD_HR + EPS else None

    def ne_start_base(self, ne: WeekCase, r: int, h: int, t: float, *, over_electives=False) -> float | None:
        """Fast path of ``ne_start`` on the unmodified base schedule (avoids 6 list builds per call)."""
        bo, bs = self.blk_or.get(r), self.blk_sg.get(h)
        block = (bo + bs) if (bo and bs) else (bo or bs or ())
        eo, es = self.el_or.get(r), self.el_sg.get(h)
        elective = (eo + es) if (eo and es) else (eo or es or ())
        if not over_electives and elective:
            block = list(block) + list(elective) if block else elective
        g = _find_G_core(r, h, t, ne.expected_block_hr, self.static, self.public, block, self.schedule.or_days,
                         elective, ne.reserved_only and not self.schedule.legacy_reserves)
        return g if g is None or g <= self.t + config.LOOKAHEAD_HR + EPS else None

    def empty_ne_slot(self, c: WeekCase, removed: frozenset, added: tuple):
        """Earliest empty slot (OR, surgeon, start) of a placed NE; ties keep its OR, then its surgeon."""
        key = (c.case_id, removed)
        base = self._ne_slots.get(key)
        if base is None:
            base = []
            for _, r, h in self.ne_pairs(c):
                g = self.ne_start(c, r, h, self.t, self.busy(r, h, removed))
                if g is not None:
                    base.append((g, r != c.or_id, h != c.surgeon_id, r, h))
            heapq.heapify(base)
            self._ne_slots[key] = base
        heap = list(base)
        while heap:
            g, a, b, r, h = heapq.heappop(heap)
            if not self.hits(r, h, g, g + c.expected_block_hr, added):
                return r, h, g
            g2 = self.ne_start(c, r, h, self.t, self.busy(r, h, removed, added))
            if g2 is not None:
                heapq.heappush(heap, (g2, a, b, r, h))
        return None

    # ---- elective slots -------------------------------------------------------------------------------------
    def original_day(self, c: WeekCase) -> int:
        return day_of(self.orig[c.case_id])

    def last_allowed_day(self, c: WeekCase) -> int:
        return max(math.floor(c.days_left_start + EPS), self.original_day(c))

    def other_days(self, c: WeekCase) -> list[int]:
        """Elective operating days other than the current day, earliest first."""
        d0 = self.original_day(c)
        days = range(max(d0, self.today), min(self.last_allowed_day(c), self.last_day) + 1)
        return [d for d in days if d != day_of(c) and d % 7 < config.ELECTIVE_DAYS_PER_WEEK]

    def rooms(self, specialty: int, day: int) -> list[int]:
        key = (specialty, day)
        res = self._rooms.get(key)
        if res is None:
            plan = self.schedule.or_days.get(day)
            closed = set(config.RESERVED_ORS) | (self.public if day == self.today else set())
            if plan:
                closed |= plan.broken | plan.temporary
            eq = self._equipped_py[specialty] if self._equipped_py is not None else None
            if eq is not None:
                res = [r for r in range(1, 22) if r not in closed and eq[r]]
            else:
                res = [r for r in range(1, 22) if r not in closed and self.static.or_equipped(specialty, r)]
            self._rooms[key] = res
        return res

    def _day_surgs_for(self, specialty: int, dow: int) -> list[tuple[int, bool, bool]]:
        """Surgeons qualified for ``specialty`` who are on duty (morning or afternoon) on ``dow``."""
        key = (specialty, dow)
        res = self._day_surgs.get(key)
        if res is None:
            surgs = self._qual_surg_py[specialty] if self._qual_surg_py is not None else self.static.qualified_surgeons(specialty)
            if self._morn_py is not None:
                m_row, a_row = self._morn_py[dow], self._aft_py[dow]
                res = [(h, m_row[h], a_row[h]) for h in surgs if m_row[h] or a_row[h]]
            else:
                res = []
                for h in surgs:
                    m, a = self.static.surgeon_avail_morn(dow, h), self.static.surgeon_avail_aft(dow, h)
                    if m or a:
                        res.append((h, m, a))
            self._day_surgs[key] = res
        return res

    def gap(self, r: int, h: int, day: int, earliest: float, dur: float, removed, added,
            *, _duty: tuple[bool, bool] | None = None) -> float | None:
        """Earliest start of an elective in the duty window of the day, finished before 18:00."""
        base = 24.0 * day
        if _duty is not None:
            morning, afternoon = _duty
        elif self._morn_py is not None:
            dow = day % 7
            morning, afternoon = self._morn_py[dow][h], self._aft_py[dow][h]
        else:
            dow = day % 7
            morning, afternoon = self.static.surgeon_avail_morn(dow, h), self.static.surgeon_avail_aft(dow, h)
        if not (morning or afternoon):
            return None
        g = max(earliest, base if morning else base + config.AFTERNOON_SHIFT_START)
        close = base + (config.T_CLOSE if afternoon else config.MORNING_SHIFT_END)
        if g + dur > close + EPS:
            return None
        ivs = self._merged.get((r, h, day))
        if ivs is None:
            ivs = sorted(self.day_or.get((r, day), []) + self.day_sg.get((h, day), []))
            self._merged[r, h, day] = ivs
        more = [(s, e, "", PLACED_NE) for _, r2, h2, s, e in added if (r2 == r or h2 == h) and e > g] if added else None
        for s, e, cid, _ in (sorted(ivs + more) if more else ivs):
            if e <= g + EPS or cid in removed:
                continue
            if g + dur <= s + EPS:
                break
            g = e
        return g if g + dur <= close + EPS else None

    def elective_slot(self, c: WeekCase, way: str, removed: frozenset, added: tuple):
        """(OR, surgeon, start) of the best slot of one kind, or None. Ties keep the surgeon, then the OR."""
        cur, both = day_of(c), (False, True)
        if way == "other":
            for day in self.other_days(c):
                slot = self._best_gap(c, day, self.t + c.notice_required_hr, both, removed, added)
                if slot:
                    return slot
            return None
        if cur < self.today:
            return None
        booked = max(self.t, c.baseline_start_hr)               # never earlier than the booked time
        ways = {"same": both, "keep": (False,), "swap": (True,)}[way]
        slot = self._best_gap(c, cur, booked, ways, removed, added)
        return slot if slot and (way != "same" or slot[2] <= booked + EPS) else None

    def _best_gap(self, c, day, earliest, ways, removed, added):
        """Earliest gap over the rooms and surgeons of c on one day. ``ways``: surgeon changed or not (False, True).

        The table without c is computed once per (c, day); only the ORs and surgeons of the other removed cases are
        searched again, then the slots taken in the draft."""
        earliest, dur = max(earliest, 24.0 * day), c.expected_block_hr
        dow = day % 7
        base = self._gaps.get((c.case_id, day))
        if base is None:
            base = []
            alone = {c.case_id}
            rooms = self.rooms(c.specialty, day)
            day_surgs = self._day_surgs_for(c.specialty, dow)
            for r in rooms:
                r_diff = r != c.or_id
                for h, m, a in day_surgs:
                    g = self.gap(r, h, day, earliest, dur, alone, (), _duty=(m, a))
                    if g is not None:
                        base.append((g, h != c.surgeon_id, r_diff, r, h))
            base.sort()
            self._gaps[c.case_id, day] = base
        others = [x for x in (self.schedule.cases[i] for i in removed if i != c.case_id)
                  if x.start_planned_hr < 24.0 * day + config.T_CLOSE and x.end_planned_hr > 24.0 * day] if (len(removed) > 1 or (removed and c.case_id not in removed)) else ()
        ors = {x.or_id for x in others} if others else ()
        surgeons = {x.surgeon_id for x in others} if others else ()
        found = []                                                # slots searched again
        if others:
            rooms = self.rooms(c.specialty, day)
            day_surgs = self._day_surgs_for(c.specialty, dow)
            for r in rooms:
                r_in = r in ors
                r_diff = r != c.or_id
                for h, m, a in day_surgs:
                    h_diff = h != c.surgeon_id
                    if (r_in or h in surgeons) and h_diff in ways:
                        g = self.gap(r, h, day, earliest, dur, removed, added, _duty=(m, a))
                        if g is not None:
                            found.append((g, h_diff, r_diff, r, h))
            heapq.heapify(found)
        for item in base:
            if found and found[0] < item:
                break                                             # already searched with the whole draft
            g, a, b, r, h = item
            if a not in ways or (others and (r in ors or h in surgeons)):
                continue
            if not self.hits(r, h, g, g + dur, added):
                return r, h, g
            g = self.gap(r, h, day, earliest, dur, removed, added)
            if g is not None:
                heapq.heappush(found, (g, a, b, r, h))
        return (found[0][3], found[0][4], found[0][0]) if found else None

    # ---- treatment of the electives that are hit ------------------------------------------------------------
    def affected(self, r: int, h: int, s: float, e: float) -> list[WeekCase]:
        ids: dict[str, None] = {}
        for iv in self.el_iv_or.get(r, ()):
            if s < iv[1] - EPS and iv[0] < e - EPS:
                ids[iv[2]] = None
        for iv in self.el_iv_sg.get(h, ()):
            if s < iv[1] - EPS and iv[0] < e - EPS:
                ids[iv[2]] = None
        if not ids:
            return []
        cases = self.schedule.cases
        return [cases[i] for i in ids]

    def may_move(self, r: int, g: float, hit: list[WeekCase]) -> bool:
        """V9 rule: a temporary reserve OR only takes NE in empty slots and its electives stay."""
        plan = self.schedule.or_days.get(int(g // 24))
        return not (plan and (r in plan.temporary or any(c.or_id in plan.temporary for c in hit)))

    def shift(self, hit: list[WeekCase], removed: frozenset, added: tuple):
        """m2: push the electives later in their day, keeping OR and surgeon. None unless the whole chain is valid."""
        cases, pos = self.schedule.cases, {}

        def order(c):
            return c.start_planned_hr, c.case_id

        heap, done = [order(c) for c in hit], set()
        heapq.heapify(heap)
        while heap:
            key = heapq.heappop(heap)
            c = cases[key[1]]
            if c.case_id in done:
                continue
            done.add(c.case_id)
            near = []
            for s, e, cid, kind in self.busy(c.or_id, c.surgeon_id, removed, added):
                if cid == c.case_id:
                    continue
                if cid in pos:
                    s, e = pos[cid], pos[cid] + cases[cid].expected_block_hr
                later = kind == ELECTIVE and order(cases[cid]) > key     # a later elective makes room itself
                near.append((s, e, cid, later))
            g, dur, go = c.start_planned_hr, c.expected_block_hr, True
            while go:
                go = False
                for s, e, _, later in near:
                    if not later and g < e - EPS and s < g + dur - EPS:
                        g, go = e, True
            if g <= c.start_planned_hr + EPS:
                continue
            day = day_of(c)
            if (not on_duty_throughout(self.static, day % 7, c.surgeon_id, g - 24.0 * day, dur)
                    or (day == self.today and c.or_id in self.public)):
                return None
            pos[c.case_id] = g
            for s, e, cid, later in near:
                if later and g < e - EPS and s < g + dur - EPS:
                    heapq.heappush(heap, order(cases[cid]))
        return {cid: (cases[cid].or_id, cases[cid].surgeon_id, g) for cid, g in pos.items()}

    def reassign(self, hit: list[WeekCase], way: str, removed: frozenset, added: tuple):
        """m3: place the electives one by one on the same draft, the least flexible first.

        None: impossible in any way (the first case has no slot at all). {}: this way fails, another may work."""
        removed = removed | {c.case_id for c in hit}
        moves = {}
        for c in sorted(hit, key=lambda c: (len(self.other_days(c)), c.start_planned_hr, c.case_id)):
            slot = None
            for w in M3_WAYS[way]:
                slot = self.elective_slot(c, w, removed, added)
                if slot:
                    break
            if slot is None:
                return {} if moves else None
            moves[c.case_id] = slot
            added += ((c.case_id, *slot, slot[2] + c.expected_block_hr),)
        return moves

    # ---- consequences shown to PPO --------------------------------------------------------------------------
    def describe(self, ne: WeekCase, p: Plan) -> Plan:
        p.wait = max(0.0, p.G + ne.setup_hr - arrival_of(ne))
        p.on_time = p.G + ne.setup_hr <= arrival_of(ne) + config.NE_DEADLINE_HR + TOL
        ends: dict[tuple[int, int], dict[str, float]] = {}
        for cid, (r, h, g) in p.moves.items():
            c = self.schedule.cases[cid]
            if c.case_type != CaseType.ELECTIVE:
                ready = arrival_of(c) - c.setup_hr
                p.dwait_old += max(0.0, g - ready) - max(0.0, c.start_planned_hr - ready)
                p.n_ne_moved += 1
                continue
            old, new, d0 = day_of(c), int(g // 24), self.original_day(c)
            dd = abs(new - d0) - abs(old - d0)
            same_time = new == old and g <= max(self.t, c.baseline_start_hr) + TOL
            p.days += dd
            p.move_min += dd * move_weight(c.urgency_category)
            p.n_elective += 1
            p.n_other_day += new != old
            p.n_same_time += same_time
            p.n_same_day += new == old and not same_time
            p.n_room += r != c.or_id
            p.n_surgeon += h != c.surgeon_id
            for key in ((old, c.or_id), (new, r)):
                if key not in ends:
                    ends[key] = dict(self.ot_end.get(key, {}))
            ends[old, c.or_id].pop(cid, None)
            ends[new, r][cid] = g + c.expected_block_hr

        def over(day, e):
            return max(0.0, max(e.values(), default=-math.inf) - (24.0 * day + config.T_CLOSE))

        p.d_ot = sum(over(d, e) - over(d, self.ot_end.get((d, r), {})) for (d, r), e in ends.items())
        return p


def _slot_plans(ctx: PlanContext, ne: WeekCase, r: int, h: int, g: float, k: int, ne_moves: dict) -> list[Plan]:
    """All treatments of the electives for one slot of the new NE."""
    cases, end = ctx.schedule.cases, g + ne.expected_block_hr
    removed = frozenset(ne_moves)
    added = ((ne.case_id, r, h, g, end),) + tuple(
        (cid, r2, h2, g2, g2 + cases[cid].expected_block_hr) for cid, (r2, h2, g2) in ne_moves.items())
    hit = ctx.affected(r, h, g, end)
    if not hit:
        return [Plan(r, h, g, 0, k, "gap", dict(ne_moves))]
    if not ctx.may_move(r, g, hit):
        return []
    out = []
    moves = ctx.shift(hit, removed, added)
    if moves is not None:
        out.append(Plan(r, h, g, 1, k, "shift", {**ne_moves, **moves}))
    for way in M3_WAYS:
        moves = ctx.reassign(hit, way, removed, added)
        if moves is None:
            break
        if moves:
            out.append(Plan(r, h, g, 2, k, way, {**ne_moves, **moves}))
    return out


def _move_blocking_ne(ctx: PlanContext, ne: WeekCase, r: int, h: int, g: float, blocking: list[WeekCase]):
    """k1: hold the slot for the new NE, then give each blocking NE its earliest empty slot."""
    removed = frozenset(c.case_id for c in blocking)
    for seq in (sorted(blocking, key=lambda c: (arrival_of(c), c.case_id)),
                sorted(blocking, key=lambda c: (c.expected_block_hr, c.case_id))):
        added = ((ne.case_id, r, h, g, g + ne.expected_block_hr),)
        moves = {}
        for c in seq:
            slot = ctx.empty_ne_slot(c, removed, added)
            # still on time stays on time; already late never starts later than before
            limit = max(arrival_of(c) + config.NE_DEADLINE_HR - c.setup_hr, c.start_planned_hr)
            if slot is None or slot[2] > limit + TOL:
                break
            moves[c.case_id] = slot
            added += ((c.case_id, *slot, slot[2] + c.expected_block_hr),)
        else:
            return moves
        if len(blocking) == 1:
            break
    return None


def generate_plans(ctx: PlanContext, ne: WeekCase, rejected=frozenset(), *, k0_starts=None) -> list[Plan]:
    """Valid, distinct plans after the deadline filter of the new NE (empty list: the NE keeps waiting)."""
    t, dur, cases = ctx.t, ne.expected_block_hr, ctx.schedule.cases
    limit = arrival_of(ne) + config.NE_DEADLINE_HR - ne.setup_hr      # latest slot start that is on time
    plans: list[Plan] = []
    seen = set(rejected)

    def collect(new: list[Plan]) -> bool:
        ok = False
        for p in new:
            sig = p.signature
            if sig not in seen:
                seen.add(sig)
                plans.append(p)
                ok = True
        return ok

    # k0: the placed NE are fixed. Earliest start (may hit electives) and earliest empty slot of every (r, h).
    starts = []
    pairs = ctx.ne_pairs(ne)
    el_iv_or = ctx.el_iv_or
    el_iv_sg = ctx.el_iv_sg
    for row, r, h in pairs:
        if k0_starts is not None:
            g = k0_starts.get((r, h))
        else:
            g = ctx.ne_start_base(ne, r, h, t, over_electives=True)
        if g is None:
            continue
        starts.append((g, row, r, h))
        g_end_eps = g + dur - EPS
        hit_el = False
        for iv in el_iv_or.get(r, ()):
            if g < iv[1] - EPS and iv[0] < g_end_eps:
                hit_el = True
                break
        if not hit_el:
            for iv in el_iv_sg.get(h, ()):
                if g < iv[1] - EPS and iv[0] < g_end_eps:
                    hit_el = True
                    break
        if hit_el:
            free = ctx.ne_start_base(ne, r, h, t, over_electives=False)
            if free is not None:
                starts.append((free, row, r, h))
    starts.sort()
    best = None
    for g, _, r, h in starts:
        if best is not None and g > max(limit, best) + TOL:
            break                                                 # would be removed by the deadline filter
        if collect(_slot_plans(ctx, ne, r, h, g, 0, {})) and best is None:
            best = g

    # k1: only starts strictly earlier than the earliest k0 plan, blocked by placed NE whose set-up has not started
    starts = []
    placed_or = ctx.placed_or
    placed_sg = ctx.placed_sg
    if placed_or or placed_sg:
        run_or = ctx.run_or
        run_sg = ctx.run_sg
        el_or = ctx.el_or
        el_sg = ctx.el_sg
        or_days = ctx.schedule.or_days
        res_only = ne.reserved_only and not ctx.schedule.legacy_reserves
        look_lim = ctx.t + config.LOOKAHEAD_HR + EPS
        for row, r, h in pairs:
            po = placed_or.get(r)
            ps = placed_sg.get(h)
            if not po and not ps:
                continue
            placed = {}
            if po:
                for iv in po:
                    placed[iv[2]] = iv
            if ps:
                for iv in ps:
                    placed[iv[2]] = iv
            ro, rs = run_or.get(r), run_sg.get(h)
            run_blk = (ro + rs) if (ro and rs) else (ro or rs or ())
            eo, es = el_or.get(r), el_sg.get(h)
            el_blk = (eo + es) if (eo and es) else (eo or es or ())
            t1_set = {t}
            for iv in placed.values():
                if best is None or iv[1] < best:
                    t1_set.add(iv[1])
            for t1 in t1_set:
                g = _find_G_core(r, h, t if t >= t1 else t1, dur, ctx.static, ctx.public, run_blk, or_days, el_blk, res_only)
                if g is not None and g > look_lim:
                    g = None
                if g is None or (best is not None and g >= best - TOL):
                    continue
                blocking = tuple(sorted(i for i, iv in placed.items() if g < iv[1] - EPS and iv[0] < g + dur - EPS))
                if blocking:
                    starts.append((g, row, r, h, blocking))
    first = None
    for g, _, r, h, blocking in sorted(set(starts)):
        if first is not None and g > max(limit, first) + TOL:
            break
        ne_moves = _move_blocking_ne(ctx, ne, r, h, g, [cases[i] for i in blocking])
        if ne_moves is not None and collect(_slot_plans(ctx, ne, r, h, g, 1, ne_moves)) and first is None:
            first = g

    if not plans:
        return []
    earliest = min(p.G for p in plans)
    last = limit if earliest <= limit + TOL else earliest
    return [ctx.describe(ne, p) for p in plans if p.G <= last + TOL]


def check_plan(ctx: PlanContext, ne: WeekCase, p: Plan) -> list[str]:
    """Independent check of the final schedule, straight from the cases (used before a plan is applied)."""
    bad, cases, t = [], ctx.schedule.cases, ctx.t
    slots = {ne.case_id: (p.or_id, p.surgeon_id, p.G), **p.moves}
    slot_items = [(cid, r, h, g, g + (ne if cid == ne.case_id else cases[cid]).expected_block_hr)
                  for cid, (r, h, g) in slots.items()]
    n_slots = len(slot_items)
    by_or = ctx.by_or
    by_sg = ctx.by_sg
    for i, (cid, r, h, s, e) in enumerate(slot_items):
        # 1. Overlap against other moved/new cases in slots
        for x, r2, h2, s2, e2 in slot_items[i + 1:]:
            if (r == r2 or h == h2) and s < e2 - TOL and s2 < e - TOL:
                bad.append(f"{cid} overlaps {x}")
        # 2. Overlap against untouched active cases on the same OR or surgeon
        seen_x: set[str] = set()
        for bucket in (by_or.get(r, ()), by_sg.get(h, ())):
            for s2, e2, x, _ in bucket:
                if x in slots or x in seen_x:
                    continue
                seen_x.add(x)
                if s < e2 - TOL and s2 < e - TOL:
                    bad.append(f"{cid} overlaps {x}")
        c = ne if cid == ne.case_id else cases[cid]
        day, dow = int(s // 24), int(s // 24) % 7
        plan = ctx.schedule.or_days.get(day)
        if s < t - TOL:
            bad.append(f"{cid} starts in the past")
        if c.status != CaseStatus.PENDING:
            bad.append(f"{cid} has started")
        if (ctx._member_ok(h, c.specialty) if hasattr(ctx, "_member_ok") else (h in ctx.static.qualified_surgeons(c.specialty))) is False:
            bad.append(f"{cid}: surgeon not qualified")
        if (day == ctx.today and r in ctx.public) or (plan and r in plan.broken):
            bad.append(f"{cid}: broken OR")
        if c.case_type != CaseType.ELECTIVE:
            if ne_or_start_rule(r, s, e - s, ctx.schedule.or_days) > s + TOL:
                bad.append(f"{cid}: OR closed for NE")
            if c.reserved_only and not ctx.schedule.legacy_reserves and not reserve_at(r, s, ctx.schedule.or_days):
                bad.append(f"{cid}: must use a reserve OR")
            limit = max(arrival_of(c) + config.NE_DEADLINE_HR - c.setup_hr, c.start_planned_hr)
            if cid != ne.case_id and s > limit + TOL:
                bad.append(f"{cid}: placed NE pushed past its limit")
            continue
        moved_room = r != c.or_id or day != day_of(c)
        if moved_room and (not ctx.static.or_equipped(c.specialty, r) or r in config.RESERVED_ORS
                           or (plan and r in plan.temporary)):
            bad.append(f"{cid}: OR not allowed")
        if not on_duty_throughout(ctx.static, dow, h, s - 24.0 * day, e - s):
            bad.append(f"{cid}: duty or closing time")
        if day != day_of(c):
            if dow >= config.ELECTIVE_DAYS_PER_WEEK or day > ctx.last_day:
                bad.append(f"{cid}: non-operating day or schedule not loaded")
            if not ctx.original_day(c) <= day <= ctx.last_allowed_day(c):
                bad.append(f"{cid}: outside [original day, deadline]")
            if s < t + c.notice_required_hr - TOL:
                bad.append(f"{cid}: notice")
        elif s < c.baseline_start_hr - TOL:
            bad.append(f"{cid}: earlier than booked")
    return bad


def _set_slot(c: WeekCase, r: int, h: int, g: float) -> None:
    c.or_id, c.surgeon_id = r, h
    c.start_planned_hr = c.placed_start_hr = g
    c.end_planned_hr = g + c.expected_block_hr


def apply_plan(schedule: ScheduleState, ne: WeekCase, p: Plan) -> list[WeekCase]:
    """Apply every change at once. Patients keep their case_id; returns the cases whose slot changed."""
    changed = []
    for cid, (r, h, g) in p.moves.items():
        c = schedule.cases[cid]
        if c.case_type == CaseType.ELECTIVE and int(g // 24) != day_of(c):
            c.baseline_start_hr = g                                # new appointment; the original is kept by the env
        _set_slot(c, r, h, g)
        changed.append(c)
    _set_slot(ne, p.or_id, p.surgeon_id, p.G)
    ne.status = CaseStatus.PENDING
    schedule.add(ne)
    return changed + [ne]
