from types import MappingProxyType

import numpy as np
import pytest

from ot_ppo.env.breakdowns import plan_or_day
from ot_ppo.env.or_hours import ne_or_start_rule
from ot_ppo.env.schedule_state import CaseType, ScheduleState, WeekCase
from ot_ppo.env.tuple_search import enumerate_tuple_info, find_G
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.predict.resource_index import ResourceIndex, fast_find_G
from ot_ppo.scenario.monte_carlo import draw_closed_ors
from ot_ppo.scenario.schema import NEEvent, WeekScenario


@pytest.fixture(scope="module")
def static():
    return StaticParams(verbose=False).load()


@pytest.mark.parametrize("day,broken", [(0, 9), (0, 21), (6, 9), (6, 21)])
def test_cover_all_specialties_after_activation(static, day, broken):
    plan = plan_or_day(static, day, {broken}, {})
    assert bool(plan.temporary) == ((day, broken) != (6, 9))
    assert not plan.temporary & plan.broken
    assert all(any(static.or_equipped(s, r) and
                   ne_or_start_rule(r, plan.activation, 1, {day: plan}) == plan.activation
                   for r in ({9, 21} | plan.temporary))
               for s in range(1, 28))
    assert ne_or_start_rule(broken, 24*day, 1, {day: plan}) >= 24*(day+1)
    if day == 6 and broken == 21:
        assert ne_or_start_rule(9, 24*day, 1, {day: plan}) == plan.activation
    if day == 6 and broken == 9:
        assert ne_or_start_rule(9, 24*day-1, 1, {}) == 24*day-1


def test_temporary_only_m1_and_prediction_agrees(static):
    schedule = ScheduleState()
    schedule.or_days[0] = plan_or_day(static, 0, {21}, {})
    schedule.add(WeekCase("planned", CaseType.ELECTIVE, 4, 20, 1,
                          0., 11., 13., 11., 2., 2.))
    rows, _ = enumerate_tuple_info(4, 11., 1., 11., schedule, static, {21}, True)
    row = next(i for i in rows if i.or_id == 20)
    assert row.G >= 13 and row.m1_valid and not row.m2_valid and not row.m3_valid
    assert all(i.or_id != 9 for i in rows)
    assert find_G(20, row.surgeon_id, 11., 1., schedule, static, {21}) == row.G
    assert fast_find_G(ResourceIndex.from_schedule(schedule, 11.), 20, row.surgeon_id,
                       11., 1., static, {0: {21}}) == row.G


def test_breakdown_draw_never_keeps_either_excluded_pair():
    rng = np.random.default_rng(762)
    for _ in range(250):
        rooms = set(draw_closed_ors(rng, 1.0))
        assert not {9, 21} <= rooms and not {20, 21} <= rooms
        assert set(range(1, 22)) - {9, 20, 21} <= rooms


class EmptyLoader:
    def get_window_cases(self, start, end):
        return []


@pytest.mark.parametrize("day,broken,specialty", [(0, 9, 17), (0, 21, 4), (6, 9, 17), (6, 21, 4)])
def test_episode_places_ne_without_runtime_error(static, day, broken, specialty):
    hour = 24.*day+12
    event = NEEvent("test",12.,specialty,0.,0.,1.,0.,0.,1.,hour,day)
    scenario = WeekScenario("TEST", "val", "I0", 1, 0, "", (event,),
                            ((day, broken),), MappingProxyType({}))
    env = WeekOREnv(EmptyLoader(), static)
    obs, _ = env.reset(options={"scenario": scenario})
    while not env.terminated:
        obs, *_ = env.step(int(np.flatnonzero(obs["action_mask"])[0]))
    case = env.schedule.cases["test"]
    assert case.or_id not in {broken, -1}
    assert static.or_equipped(specialty, case.or_id)


@pytest.mark.parametrize("closed,expected_waiting", [((21,), 0), ((20, 21), 1)])
def test_sunday_activation_and_missing_equipment_are_queued(static, closed, expected_waiting):
    start = 6 * 24.
    event = NEEvent("early", 0.25, 4, 0., 0., 1., 0., 0., 1., start+0.25, 6)
    scenario = WeekScenario("TEST", "val", "I0", 1, 0, "", (event,),
                            tuple((6, or_id) for or_id in closed), MappingProxyType({}))
    env = WeekOREnv(EmptyLoader(), static)
    obs, _ = env.reset(options={"scenario": scenario})
    while not env.terminated:
        obs, *_ = env.step(int(np.flatnonzero(obs["action_mask"])[0]))
    assert env.episode_kpis()["n_ne_waiting_at_end"] == expected_waiting
    if expected_waiting:
        assert env.capacity_shortfalls == [{"case_id": "early", "specialty": 4, "day": 6}]
        assert env._u_components()[2] >= 23.75*60
    else:
        case = env.schedule.cases["early"]
        assert case.orig_arrival_abs_hr == start+0.25
        assert case.or_id == 20 and case.start_planned_hr >= start+1
