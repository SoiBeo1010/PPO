"""PlanOREnv on real V9 validation weeks: valid schedules, reward = -change of U, simple policies (no training)."""
import copy
import json

import numpy as np
import pytest

from ot_ppo import config
from ot_ppo.env.plan_env import F_PLAN, PlanOREnv
from ot_ppo.env.plan_options import day_of
from ot_ppo.env.schedule_state import CaseStatus, CaseType
from ot_ppo.env.transitions import on_duty_throughout
from ot_ppo.inputs.deadlines import fill_missing_deadlines
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
from ot_ppo.scenario.providers import FileScenarioProvider


@pytest.fixture(scope="module")
def world():
    bank = config.SCENARIO_BANK_V9_DIR
    scenarios = list(FileScenarioProvider(bank).load_bank(bank, "val").iter_split("val"))
    records = json.loads(config.ROLLING_V9_MANIFEST.read_text(encoding="utf8"))["schedules"]
    paths = {(r["instance_id"], r["chain_id"]): config.PROJECT_ROOT / r["path"]
             for r in records if r["input"]["split"] == "val"}
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()

    def make(instance, week, predictor=None):
        s = next(s for s in scenarios if s.instance_id == instance and s.week_id == week)
        loader = BaselineLoader(paths[instance, s.chain_id], verbose=False).load()
        return PlanOREnv(loader, static, predictor=predictor), s
    return make


def play(env, scenario, pick):
    obs, _ = env.reset(options={"scenario": scenario})
    total = 0.0
    while not env.terminated:
        obs, r, _, _, info = env.step(pick(obs))
        assert r == pytest.approx(info["R_OT"] + info["R_move_penalty"] + info["R_W"], abs=1e-9)
        assert "R_CL" not in info
        total += r
    return total


def random_pick(seed):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.choice(np.flatnonzero(obs["action_mask"])))


def check_week(env):
    """Straight from the final cases, without the code that builds the plans."""
    cases = list(env.schedule.cases.values())
    done = [c for c in cases if c.start_actual_hr is not None]
    for name in ("or_id", "surgeon_id"):
        order = sorted(done, key=lambda c: (getattr(c, name), c.start_actual_hr))
        for a, b in zip(order, order[1:]):
            assert getattr(a, name) != getattr(b, name) or b.start_actual_hr >= a.end_actual_hr - 1e-6, (a, b)
    for cid, o in env.orig.items():
        c = env.schedule.cases[cid]                                    # same patient code to the end
        assert c.status != CaseStatus.CANCELLED or c.cancelled_by == "BREAKDOWN"
        d, d0 = day_of(c), day_of(o)
        assert d0 <= d <= max(int(np.floor(c.days_left_start + 1e-9)), d0)
        if d != d0:
            assert d % 7 < 6 and c.or_id not in (9, 21) and env.static.or_equipped(c.specialty, c.or_id)
            assert on_duty_throughout(env.static, d % 7, c.surgeon_id, c.baseline_start_hr - 24 * d, c.expected_block_hr)
        assert c.surgeon_id in env.static.qualified_surgeons(c.specialty)
    arrived = {e.case_id: e.arrival_abs_hr for e in env.scenario.ne_events}
    for c in cases + env.capacity_waiting:
        if c.case_type == CaseType.NON_ELECTIVE:
            assert c.orig_arrival_abs_hr == arrived[c.case_id]         # the wait is never restarted
    ids = {c.case_id for c in cases if c.case_type == CaseType.NON_ELECTIVE} | {c.case_id for c in env.capacity_waiting}
    assert ids == set(arrived)
    assert env.n_check_failed == 0


@pytest.mark.parametrize("instance,week", [("I0", 2), ("I2", 5), ("I3", 9)])
def test_random_weeks_are_valid_and_reward_is_the_change_of_u(world, instance, week):
    env, s = world(instance, week)
    total = play(env, s, random_pick(week))
    k = env.episode_kpis()
    assert total * 60 == pytest.approx(k["U_initial_min"] - k["U_final_min"], abs=1e-3)
    assert k["U_final_min"] == pytest.approx(
        k["OT_known_final_min"] + 2 * (k["W_known_final_min"] + k["move_penalty_min"]))
    assert k["n_ne_waiting_at_end"] == len(env.capacity_waiting)
    assert {"CL_min", "CL_final_min", "n_cancel_m2", "n_cancel_m3", "n_replanned", "n_unplaced"}.isdisjoint(k)
    check_week(env)


def test_open_is_repeatable_and_valid(world):
    env, s = world("I1", 3)
    u = []
    for _ in range(2):
        play(env, s, OpenPlanPolicy().select)
        check_week(env)
        u.append(env.episode_kpis()["U_final_min"])
    assert u[0] == u[1]


def test_wait_runs_to_the_start_of_surgery(world):
    env, s = world("I0", 2)
    play(env, s, OpenPlanPolicy().select)
    expected = sum(max(0., (c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr) + c.setup_hr
                       - c.orig_arrival_abs_hr) for c in env.schedule.cases.values() if c.case_type != CaseType.ELECTIVE)
    expected += sum(env.t_now - c.orig_arrival_abs_hr for c in env.capacity_waiting)
    assert env.episode_kpis()["W_known_final_min"] == pytest.approx(60 * expected)


def test_guide_marks_only_the_tuple_of_open(world):
    env, s = world("I0", 2)
    obs, _ = env.reset(options={"scenario": s})
    seen = 0
    while not env.terminated:
        marked = np.flatnonzero(obs["guide"])
        seen += len(marked) > 0
        assert not (obs["guide"] & ~obs["action_mask"] & 1).any()
        assert len({(p.or_id, p.surgeon_id, p.m) for p in (env.current_plans[i] for i in marked)}) <= 1
        assert len(env.current_plans) >= 2 and len({p.signature for p in env.current_plans}) == len(env.current_plans)
        on_time = [p.on_time for p in env.current_plans]
        assert all(on_time) or (not any(on_time) and max(p.G for p in env.current_plans)
                                - min(p.G for p in env.current_plans) < 1e-5)
        obs, *_ = env.step(OpenPlanPolicy().select(obs))
    assert seen


def test_failed_final_check_keeps_the_schedule_and_offers_again(world, monkeypatch):
    env, s = world("I0", 2)
    env.reset(options={"scenario": s})
    p, before = env.current_plans[0], copy.deepcopy(env.schedule.cases)
    monkeypatch.setattr("ot_ppo.env.plan_env.check_plan", lambda *a: ["changed"])
    n = len(env.current_plans)
    if n < 3:
        pytest.skip("needs three plans")
    _, reward, *_ = env.step(0)
    assert reward == 0 and env.schedule.cases == before
    assert len(env.current_plans) == n - 1 and p.signature not in {q.signature for q in env.current_plans}


def test_missing_deadlines_are_computed(world):
    env, s = world("I2", 5)
    n = sum(c.days_left_start != c.days_left_start for c in env.loader.cases)
    assert n > 2000 and fill_missing_deadlines(env.loader, "I2") == n
    assert fill_missing_deadlines(env.loader, "I2") == 0


def test_observation_shape_with_the_v9_predictor(world):
    from ot_ppo.ppo.config_ppo import PPOConfig
    from ot_ppo.ppo.v9_run import load_inputs
    from ot_ppo.predict import Predictor
    _, ne, gp, _ = load_inputs()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    env, s = world("I0", 2, Predictor(static, ne, mode=PPOConfig().predict_mode, gp_path=gp, risk_profile=False, log=False))
    obs, _ = env.reset(options={"scenario": s})
    assert (env.f_row, env.d_dim) == (F_PLAN + 3, 202)
    for _ in range(5):
        assert env.observation_space.contains(obs) and np.isfinite(obs["rows"]).all()
        assert obs["rows"][obs["action_mask"] == 1, F_PLAN:].any()
        obs, *_ = env.step(OpenPlanPolicy().select(obs))
