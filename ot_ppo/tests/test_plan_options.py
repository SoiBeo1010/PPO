"""Action (r, h, m, k): the complete schedules offered to PPO (design document, sections 2-8)."""
import copy

import pytest

from ot_ppo.env.des_week import WeekDES
from ot_ppo.env.or_hours import ORDay
from ot_ppo.env.plan_des import PlanDES
from ot_ppo.env.plan_options import PlanContext, apply_plan, check_plan, generate_plans, move_penalty
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase


class Static:
    """rooms[s] / surgeons[s]: equipped rooms and qualified surgeons; ``duty``: surgeon -> (morning, afternoon)."""

    def __init__(self, rooms, surgeons, duty=None):
        self.rooms, self.surgeons, self.duty = rooms, surgeons, duty or {}

    def or_equipped(self, s, r):
        return r in self.rooms.get(s, ())

    def qualified_surgeons(self, s):
        return list(self.surgeons.get(s, ()))

    def surgeon_avail_morn(self, dow, h):
        return dow < 6 and self.duty.get(h, (True, True))[0]

    def surgeon_avail_aft(self, dow, h):
        return dow < 6 and self.duty.get(h, (True, True))[1]


def case(cid, kind, r, h, start, block, *, arr=None, setup=0., spec=1, cat=1, due=30, notice=2., running=False):
    c = WeekCase(cid, kind, spec, r, h, start if arr is None else arr, start, start + block, start, block, block,
                 setup_hr=setup, notice_required_hr=notice, urgency_category=cat, days_left_start=due)
    if kind != CaseType.ELECTIVE:
        c.orig_arrival_abs_hr = c.baseline_start_hr = c.arrival_abs_hr       # as in WeekOREnv
    if running:
        c.status, c.start_actual_hr, c.end_actual_hr = CaseStatus.RUNNING, start, start + block
    return c


E, NE = CaseType.ELECTIVE, CaseType.NON_ELECTIVE


def setup(cases, static, *, last_day=4):
    s = ScheduleState()
    closed = frozenset({9, 21} - {r for rs in static.rooms.values() for r in rs})    # V9 opens OR 21 to everyone
    s.or_days = {d: ORDay(closed, frozenset(), 24 * d + 1) for d in range(14)}
    for c in cases:
        s.add(c)
    orig = {c.case_id: copy.copy(c) for c in cases if c.case_type == E}
    return s, orig, last_day


def plans(cases, ne, t, static, *, last_day=4, broken=(), **kw):
    s, orig, last_day = setup(cases, static, last_day=last_day)
    ctx = PlanContext(s, static, t, set(broken), orig, last_day)
    out = generate_plans(ctx, ne, **kw)
    for p in out:
        assert check_plan(ctx, ne, p) == []
    return out, ctx


def moved(p, cid):
    return p.moves.get(cid)


# ---------------------------------------------------------------- section 4 and 5: the elective that is hit
def test_same_time_swap_is_offered_and_applied_at_once():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    e = case("E", E, 1, 1, 1., 3., due=10)
    # room 2 / surgeon 2 are busy at the NE arrival except after 09:00
    out, ctx = plans([e, case("X", E, 2, 2, 0., 1.)], case("N", NE, -1, -1, 1., 2.), 1., st)
    swap = [p for p in out if (p.or_id, p.surgeon_id) == (1, 1) and p.G == 1. and moved(p, "E") == (2, 2, 1.)]
    assert len(swap) == 1 and swap[0].m == 2 and swap[0].move_min == 0
    ne = case("N", NE, -1, -1, 1., 2.)
    apply_plan(ctx.schedule, ne, swap[0])
    c = ctx.schedule.cases
    assert (c["E"].or_id, c["E"].surgeon_id, c["E"].start_planned_hr) == (2, 2, 1.)
    assert (c["N"].or_id, c["N"].surgeon_id, c["N"].start_planned_hr) == (1, 1, 1.)
    assert ctx.schedule.validate_no_overlaps() == []


def test_section_4_offers_m1_m2_and_both_m3():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    cases = [case("E", E, 1, 1, 1., 1., due=10)]
    out, _ = plans(cases, case("N", NE, -1, -1, 1., 1.), 1., st)
    mine = [p for p in out if (p.or_id, p.surgeon_id) == (1, 1)]
    assert {(p.m, p.G) for p in mine} >= {(0, 2.), (1, 1.), (2, 1.)}
    days = {p.days for p in mine if p.m == 2}
    assert 0 in days and max(days) == 1                         # in the day, and the nearest other day


def test_running_elective_is_never_moved():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    out, _ = plans([case("E", E, 1, 1, 0., 3., running=True)], case("N", NE, -1, -1, 1., 1.), 1., st)
    assert out and all("E" not in p.moves for p in out)


def test_two_displaced_electives_never_share_a_slot():
    st = Static({1: (1, 2)}, {1: (1, 2, 3)})
    cases = [case("E1", E, 1, 1, 1., 2.), case("E2", E, 2, 1, 3., 2.)]
    out, ctx = plans(cases, case("N", NE, -1, -1, 1., 4.), 1., st)
    both = [p for p in out if {"E1", "E2"} <= set(p.moves)]
    assert both
    for p in out:                                                # independent check on the real schedule
        s = copy.deepcopy(ctx.schedule)
        apply_plan(s, case("N", NE, -1, -1, 1., 4.), p)
        assert s.validate_no_overlaps() == []


def test_elective_without_slot_removes_the_plan():
    """Deadline today, the whole day is full: the NE must not take the slot of E."""
    st = Static({1: (1,)}, {1: (1,)})
    out, _ = plans([case("E", E, 1, 1, 1., 9., due=0)], case("N", NE, -1, -1, 1., 1.), 1., st)
    assert all("E" not in p.moves for p in out)


@pytest.mark.parametrize("day,due,last_day,days", [
    (4, 5, 5, 1),        # Friday -> Saturday, even if the deadline is Saturday
    (4, 30, 4, None),    # Saturday is outside the loaded schedule
    (5, 30, 11, 2),      # Saturday -> Monday of a loaded next week
    (5, 6, 11, None),    # Sunday deadline: no later operating day within the deadline
    (4, 2, 11, None),    # already overdue in the original schedule: the day may not change
])
def test_last_elective_days_next_week_and_deadline(day, due, last_day, days):
    st = Static({1: (1,)}, {1: (1,)})
    t = 24. * day + 1
    elective = case("E", E, 1, 1, t, 8.5, due=due)
    ne = case("N", NE, -1, -1, t, 1.)
    out, ctx = plans([elective], ne, t, st, last_day=last_day)
    got = {p.days for p in out if "E" in p.moves}
    assert got == ({days} if days else set())
    assert 6 not in ctx.other_days(elective)


def test_other_day_needs_notice_but_same_day_does_not():
    st = Static({1: (1,)}, {1: (1,)})
    e = case("E", E, 1, 1, 1., 1., notice=30.)
    out, _ = plans([e], case("N", NE, -1, -1, 1., 1.), 1., st)
    starts = {p.moves["E"][2] for p in out if "E" in p.moves}
    assert 2. in starts                                          # in the day, no notice
    assert all(s < 10 or s >= 31. for s in starts) and any(s >= 31 for s in starts)


def test_rooms_broken_reserved_or_not_equipped_are_not_used_for_electives():
    st = Static({1: (1, 2, 3, 9, 21)}, {1: (1, 2)})
    out, _ = plans([case("E", E, 1, 1, 1., 2.)], case("N", NE, -1, -1, 1., 2.), 1., st, broken=(3,))
    assert out and all(p.moves["E"][0] in (1, 2) or p.moves["E"][2] >= 24 and p.moves["E"][0] == 3
                       for p in out if "E" in p.moves)


def test_m2_only_when_the_whole_chain_fits():
    st = Static({1: (1,)}, {1: (1,)})
    ok = [case("E1", E, 1, 1, 1., 2., due=0), case("E2", E, 1, 1, 3., 2., due=0)]
    out, _ = plans(ok, case("N", NE, -1, -1, 1., 1.), 1., st)
    m2 = [p for p in out if p.m == 1]
    assert len(m2) == 1 and m2[0].moves == {"E1": (1, 1, 2.), "E2": (1, 1, 4.)}
    full = [case("E1", E, 1, 1, 1., 2., due=0), case("E2", E, 1, 1, 3., 7., due=0)]
    out, _ = plans(full, case("N", NE, -1, -1, 1., 1.), 1., st)
    assert [p for p in out if p.m == 1] == []


# ---------------------------------------------------------------- section 3: deadline of the NE
def test_only_plans_within_two_hours_are_kept_when_one_exists():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    cases = [case("R1", E, 1, 1, 0., 2., running=True), case("R2", E, 2, 2, 0., 6., running=True)]
    out, _ = plans(cases, case("N", NE, -1, -1, 1., 1., setup=.2), 1., st)
    assert {p.G for p in out} == {2.} and all(p.on_time for p in out)


def test_deadline_is_measured_at_the_start_of_surgery():
    st = Static({1: (1,)}, {1: (1,)})
    cases = [case("R1", E, 1, 1, 0., 2.9, running=True)]
    assert plans(cases, case("N", NE, -1, -1, 1., 1., setup=.1), 1., st)[0][0].on_time
    assert not plans(cases, case("N", NE, -1, -1, 1., 1., setup=.2), 1., st)[0][0].on_time


def test_all_late_keeps_only_the_earliest_start():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    cases = [case("R1", E, 1, 1, 0., 5., running=True), case("R2", E, 2, 2, 0., 6., running=True)]
    out, _ = plans(cases, case("N", NE, -1, -1, 1., 1.), 1., st)
    assert {p.G for p in out} == {5.}


def test_no_room_gives_no_plan():
    assert plans([], case("N", NE, -1, -1, 1., 1.), 1., Static({1: ()}, {1: ()}))[0] == []


# ---------------------------------------------------------------- section 8: k0 / k1
def night():
    """Section 8.5, hours from 08:00: OR 21 is busy to 21:00, NE1 holds 21:00-24:00."""
    st = Static({1: (21,)}, {1: (1, 2), 2: (3,)})
    run = case("RUN", NE, 21, 3, 10., 3., spec=2, running=True)
    ne1 = case("NE1", NE, 21, 1, 13., 3., arr=11 + 40 / 60, setup=10 / 60)
    ne2 = case("NE2", NE, -1, -1, 12 + 5 / 60, .5, setup=5 / 60)
    return st, run, ne1, ne2


def test_example_8_5():
    st, run, ne1, ne2 = night()
    out, ctx = plans([run, ne1], ne2, 12 + 5 / 60, st)
    assert {p.k for p in out} == {1}                              # k0 starts at 00:00, after the deadline of NE2
    p = next(p for p in out if moved(p, "NE1")[:2] == (21, 1))
    assert p.G == 13. and p.moves["NE1"][2] == pytest.approx(13.5)
    wait = lambda c, g: 60 * (g + c.setup_hr - c.orig_arrival_abs_hr)
    assert wait(ne1, 13.5) + wait(ne2, p.G) == pytest.approx(180)
    assert wait(ne1, 13.) + wait(ne2, 16.) == pytest.approx(330)
    assert p.dwait_old == pytest.approx(.5) and p.n_ne_moved == 1


def test_k1_is_dropped_when_the_old_ne_would_miss_its_deadline():
    st, run, ne1, ne2 = night()
    ne1.orig_arrival_abs_hr = ne1.arrival_abs_hr = 11.5           # 13:30 + 10 min is now 2 h 10 min
    out, _ = plans([run, ne1], ne2, 12 + 5 / 60, st)
    assert {(p.k, p.G) for p in out} == {(0, 16.)}


def test_late_old_ne_may_not_start_later():
    st, run, ne1, ne2 = night()
    ne1.orig_arrival_abs_hr = ne1.arrival_abs_hr = 2.             # already late: any later start is refused
    out, _ = plans([run, ne1], ne2, 12 + 5 / 60, st)
    assert all(p.k == 0 for p in out)


def test_ne_in_setup_is_locked():
    st, run, ne1, ne2 = night()
    run.status = CaseStatus.COMPLETED
    ne1.status, ne1.start_actual_hr, ne1.end_actual_hr = CaseStatus.RUNNING, 12., 15.
    ne1.start_planned_hr = 12.
    out, _ = plans([run, ne1], ne2, 12 + 5 / 60, st)
    assert out and all("NE1" not in p.moves for p in out)


def test_k1_is_not_tried_when_k0_is_as_early():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    old = case("OLD", NE, 1, 1, 1., 2., arr=.5)
    out, _ = plans([old], case("N", NE, -1, -1, 1., 1.), 1., st)  # room 2 / surgeon 2 are free now
    assert out and all(p.k == 0 for p in out)


def test_only_blocking_ne_move_and_never_push_another():
    st = Static({1: (21,)}, {1: (1, 2, 4), 2: (3,)})
    _, run, ne1, ne2 = night()
    other = case("OTHER", NE, 21, 4, 16., 1., arr=15.9, setup=.1)
    out, ctx = plans([run, ne1, other], ne2, 12 + 5 / 60, st)
    assert out and all("NE1" not in p.moves for p in out)         # its only slot in time would push OTHER


# ---------------------------------------------------------------- section 6: cost of the move
def test_move_penalty_uses_the_final_day_only():
    orig = {"E": case("E", E, 1, 1, 1., 1., cat=1)}
    for day, pen in ((2, 8.), (4, 16.), (1, 4.), (0, 0.)):
        c = case("E", E, 1, 1, 24. * day + 1, 1., cat=1)
        assert move_penalty(orig, {"E": c}) == pytest.approx((pen, day))
    for cat, lam in ((1, 4.), (2, 4 / 3), (3, 1 / 3)):
        orig = {"E": case("E", E, 1, 1, 1., 1., cat=cat)}
        assert move_penalty(orig, {"E": case("E", E, 1, 1, 25., 1., cat=cat)})[0] == pytest.approx(lam)


def test_overtime_change_is_measured_per_room_and_day():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    late = case("L", E, 1, 2, 8., 2., running=True)
    late.expected_block_hr = 4.                                    # expected to end at 20:00: 2 h overtime
    out, ctx = plans([late, case("E", E, 1, 1, 1., 2.)], case("N", NE, -1, -1, 1., 1.), 1., st)
    assert all(p.d_ot == pytest.approx(0) for p in out)


# ---------------------------------------------------------------- section 8.1: the environment only pulls earlier
def _des(cases, static, cls=PlanDES):
    s = ScheduleState()
    for c in cases:
        s.add(c)
    d = cls(s, (), 0.)
    if cls is PlanDES:
        d.bind(static, lambda day: set())
        d.running = {c.case_id: c for c in cases if c.status == CaseStatus.RUNNING}
        for c in d.running.values():
            d.push_completion(c)
    return d


def test_early_finish_pulls_the_ne_and_keeps_room_surgeon_and_order():
    st = Static({1: (21,)}, {1: (1, 2, 3)})
    run = case("RUN", NE, 21, 3, 10., 4., running=True)
    run.end_actual_hr = 12.                                        # expected 22:00, really finished at 20:00
    a = case("A", NE, 21, 1, 14., 2., arr=10.5)
    b = case("B", NE, 21, 2, 16., .5, arr=10.6)
    d = _des([run, a, b], st)
    d.advance_to(12.5)
    assert a.status == CaseStatus.RUNNING and a.start_actual_hr == 12. and (a.or_id, a.surgeon_id) == (21, 1)
    assert b.start_planned_hr == pytest.approx(14.) and (b.or_id, b.surgeon_id) == (21, 2)


def test_no_pull_while_the_surgeon_is_busy():
    st = Static({1: (21, 9)}, {1: (1, 2, 3)})
    run = case("RUN", NE, 21, 3, 10., 4., running=True)
    run.end_actual_hr = 12.
    other = case("O", NE, 9, 1, 11., 2.5, running=True)            # surgeon 1 is busy to 21:30
    a = case("A", NE, 21, 1, 14., 2., arr=10.5)
    d = _des([run, other, a], st)
    d.advance_to(12.5)
    assert a.status == CaseStatus.PENDING and a.start_planned_hr == pytest.approx(13.5)


def test_same_simulation_as_v9_without_anything_to_pull():
    st = Static({1: (1, 2)}, {1: (1, 2)})
    def day():
        cs = [case("A", E, 1, 1, 0., 2.), case("B", E, 1, 2, 2., 2.), case("C", E, 2, 1, 4., 1.), case("D", E, 2, 2, 5., 2.)]
        for c, real in zip(cs, (2.7, 1.5, 1.2, 3.)):
            c.actual_block_hr = real
        return cs
    one, two = _des(day(), st), _des(day(), st, WeekDES)
    for t in (1., 2.1, 3., 6., 23.):
        one.advance_to(t), two.advance_to(t)
        for a, b in zip(one.schedule.all_cases(), two.schedule.all_cases()):
            assert a == b


def test_second_elective_sees_the_new_slot_of_the_first():
    """Both lose their slot to the NE and only OR 3 is left: they may not both take it at the same time."""
    st = Static({1: (1, 2, 3)}, {1: (1, 2, 3, 4)})
    cases = [case("E1", E, 1, 2, 24., 2.), case("E2", E, 2, 1, 24., 2.)]
    out, _ = plans(cases, case("N", NE, -1, -1, 23., 2.), 23., st)      # plans() checks every plan for overlaps
    assert any({"E1", "E2"} <= set(p.moves) for p in out)
