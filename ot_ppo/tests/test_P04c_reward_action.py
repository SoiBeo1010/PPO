"""Prompt 04c tests: Reward per File 1 (RW1-RW5), wait-window action mask (AW1-AW2),
fixed v8 rule 6b re-planning (C-1..C-5, E-C1), and breakdown original-arrival KPI (D-1).

Hand-built schedules use day 0 = Monday (working hours [0, 10) = 08:00-18:00), specialty 17,
ordinary equipped ORs r / r2, and surgeons h1..h4 on Monday morning+afternoon shifts unless noted.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from ot_ppo import config
from ot_ppo.env.des_week import WeekDES
from ot_ppo.env.reward_u import compute_U
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.transitions import on_duty_throughout, replan_cancelled
from ot_ppo.env.tuple_search import enumerate_tuple_info
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.greedy_policy import GreedyM3Policy
from ot_ppo.policies.random_policy import RandomPolicy
from ot_ppo.scenario.providers import FileScenarioProvider
from ot_ppo.scenario.schema import NEEvent, WeekScenario

SPEC = 17


@pytest.fixture(autouse=True)
def _immediate_mode(monkeypatch):
    """P06R: this file checks the P04c behaviour, which is mode "immediate"."""
    monkeypatch.setattr(config, "REWARD_MODE", "immediate")


@pytest.fixture(scope="module")
def static():
    return StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()


@pytest.fixture(scope="module")
def loader():
    return BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()


@pytest.fixture(scope="module")
def provider():
    return FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")


def _resources(static):
    ors = [r for r in range(1, 22) if r not in (9, 21) and static.or_equipped(SPEC, r)]
    surgeons = [
        h for h in static.qualified_surgeons(SPEC)
        if static.surgeon_avail_morn(0, h) and static.surgeon_avail_aft(0, h)
    ]
    return ors, surgeons


def _elective(cid, r, h, start, end, notice=0.0):
    return WeekCase(
        cid, CaseType.ELECTIVE, SPEC, r, h, float(int(start // 24) * 24),
        start, end, start, end - start, end - start, notice_required_hr=notice,
    )


def _ne(cid, arrival, d, case_type=CaseType.NON_ELECTIVE, or_id=-1, surgeon_id=-1):
    return WeekCase(
        cid, case_type, SPEC, or_id, surgeon_id,
        arrival, arrival, arrival + d, arrival, d, d,
        orig_arrival_abs_hr=arrival,
    )


def _decision_env(loader, static, t_now, cases, ne):
    """Build a WeekOREnv paused at a decision point for ``ne`` at ``t_now`` (no reserve auto-place)."""
    env = WeekOREnv(loader, static, None, seed=7)
    env.scenario = WeekScenario("test", "val", "I0", 1, 0, "test", (), (), {})
    env.schedule = ScheduleState()
    env.t0, env.t_now = 0.0, t_now
    env.public_breakdowns = set()
    for c in cases:
        env.schedule.add(c)
    env.des = WeekDES(env.schedule, (), max(0.0, t_now - 1e-6))
    env.des.advance_to(t_now)
    env.current_ne = ne
    env.list_ne.add(ne.case_id)
    env._handle_auto_or_forced(ne)
    env._observation()
    return env


def _action_for(env, r, h, strategy):
    info = next(i for i in env.current_infos if i.or_id == r and i.surgeon_id == h)
    return info.row_idx * 3 + strategy


# ---------------------------------------------------------------------------
# RW1-RW5: Reward per File 1
# ---------------------------------------------------------------------------
def test_RW1_m1_gives_zero_reward_even_when_ne_waits(loader, static):
    """Hand calculation: OR 9 and OR 21 blocked [0, 5), OR r blocked [0, 2.5) by a running NE.
    p* arrives at t=1.0 (duration 1h) -> earliest start on r is G=2.5 (inside WAIT_TOL_HR=2.0 from G_min=1.0, W=1.5h=90 min).
    m1 inserts without shifting or cancelling electives -> dOT = 0, dCL = 0 -> R = 0.0; W_kpi_min = 90.0."""
    ors, surgeons = _resources(static)
    r, r2 = ors[0], ors[1]
    h1, h2, h3, h4 = surgeons[:4]
    blk_r = _ne("blk_r", 0.0, 2.5, or_id=r, surgeon_id=h4)
    blk_r.status = CaseStatus.RUNNING
    blk_r.start_actual_hr = 0.0
    blk_r.end_actual_hr = 2.5
    cases = [
        _ne("blk9", 0.0, 5.0, or_id=9, surgeon_id=h2),
        _ne("blk21", 0.0, 5.0, or_id=21, surgeon_id=h3),
        blk_r,
    ]
    ne = _ne("ne_wait", 1.0, 1.0)
    env = _decision_env(loader, static, 1.0, cases, ne)
    assert env.current_ne is not None and not env.terminated
    act = _action_for(env, r, h1, 0)
    _, reward, term, _, info = env.step(act)
    assert term
    assert reward == pytest.approx(0.0)
    assert info["R_OT"] == pytest.approx(0.0)
    assert info["R_CL"] == pytest.approx(0.0)
    assert info["W_kpi_min"] == pytest.approx(90.0)


def test_RW2_m2_reward_equals_minus_ot_plus_cancelled_over_60(loader, static):
    """Hand calculation: OR 9/21 blocked [0, 5). On OR r: E1 [3, 9.5) (h2), E2 [9.5, 10.0) (h3, dur=0.5h).
    p* = 2.0h arrives at t=2.0 -> G=2.0, C=4.0, O_r = 1.0 -> delta = 1.0.
    E1 shifts to [4.0, 10.5) -> OT = 0.5h = 30 min.
    E2 shifts to 10.5 >= 10.0 (18:00) -> cancelled, d_E2 = 0.5h = 30 min.
    R = -(30 + 30) / 60 = -1.0 (R_OT = -0.5, R_CL = -0.5)."""
    ors, surgeons = _resources(static)
    r = ors[0]
    h1, h2, h3, h4, h5 = surgeons[:5]
    cases = [
        _ne("blk9", 0.0, 5.0, or_id=9, surgeon_id=h4),
        _ne("blk21", 0.0, 5.0, or_id=21, surgeon_id=h5),
        _elective("E1", r, h2, 3.0, 9.5),
        _elective("E2", r, h3, 9.5, 10.0),
    ]
    ne = _ne("ne_m2", 2.0, 2.0)
    env = _decision_env(loader, static, 2.0, cases, ne)
    act = _action_for(env, r, h1, 1)
    _, reward, term, _, info = env.step(act)
    assert term
    assert env.schedule.cases["E2"].status == CaseStatus.CANCELLED
    assert info["R_OT"] == pytest.approx(-0.5)
    assert info["R_CL"] == pytest.approx(-0.5)
    assert reward == pytest.approx(-1.0)


def test_RW3_m3_reward_equals_minus_dpc_plus_ot_over_60(loader, static):
    """Hand calculation:
    Case A: E1 [3, 5) (2h, dOT=0) cancelled by m3 -> R = -120/60 = -2.0.
    Case B: E1 [3, 11) (8h, already has OT=60 min) cancelled by m3 -> d_pc=480 min, dOT=-60 min -> R = -(480-60)/60 = -7.0."""
    ors, surgeons = _resources(static)
    r = ors[0]
    h1, h2, h4, h5 = surgeons[:4]
    # Case A
    env_a = _decision_env(loader, static, 0.0, [
        _ne("blk9", 0.0, 5.0, or_id=9, surgeon_id=h4),
        _ne("blk21", 0.0, 5.0, or_id=21, surgeon_id=h5),
        _elective("E1", r, h2, 3.0, 5.0),
    ], _ne("ne_a", 0.0, 4.0))
    _, rew_a, _, _, info_a = env_a.step(_action_for(env_a, r, h1, 2))
    assert info_a["R_CL"] == pytest.approx(-2.0) and info_a["R_OT"] == pytest.approx(0.0)
    assert rew_a == pytest.approx(-2.0)

    # Case B: E1 had OT = 1h (60 min) before cancellation, so cancelling E1 removes 60 min of OT
    env_b = _decision_env(loader, static, 0.0, [
        _ne("blk9", 0.0, 5.0, or_id=9, surgeon_id=h4),
        _ne("blk21", 0.0, 5.0, or_id=21, surgeon_id=h5),
        _elective("E1", r, h2, 3.0, 11.0),
    ], _ne("ne_b", 0.0, 4.0))
    _, rew_b, _, _, info_b = env_b.step(_action_for(env_b, r, h1, 2))
    assert info_b["R_CL"] == pytest.approx(-8.0) and info_b["R_OT"] == pytest.approx(1.0)
    assert rew_b == pytest.approx(-7.0)


def test_RW4_no_w_and_no_replan_constants_in_config(loader, static, provider):
    cfg_text = (Path(__file__).resolve().parents[1] / "config.py").read_text(encoding="utf-8")
    assert "REPLAN_" not in cfg_text
    assert "URGENCY_WEIGHT" not in cfg_text

    # U(S) = OT + CL, invariant to W
    ors, surgeons = _resources(static)
    s = ScheduleState()
    s.add(_ne("ne1", 0.0, 1.0, or_id=ors[0], surgeon_id=surgeons[0]))
    s.cases["ne1"].start_planned_hr = 5.0   # 5 hours wait
    assert compute_U(s, 0.0, 264.0) == pytest.approx(0.0)
    assert s.wait_w() == pytest.approx(5.0)

    # P06R: W_REWARD_WEIGHT is valid (File 1 v2); the old re-plan reward constants are still gone
    assert hasattr(config, "W_REWARD_WEIGHT")
    scenario = provider.get("val", "I0", 1, 0)
    env = WeekOREnv(loader, static, provider, seed=1)
    _, info0 = env.reset(options={"scenario": scenario})
    assert "W_kpi_min" in info0 and "R_RP" not in info0


def test_RW5_des_overtime_after_last_decision_does_not_change_reward(loader, static, provider):
    """Prolong actual_block_hr of an elective running after the last NE decision:
    reward sequence must be identical; only OT_actual_min KPI increases."""
    base = provider.get("val", "I0", 1, 0)
    # Build scenario with just 1 NE at t=0 on Day 0, and prolong a Day-5 elective ending near 18:00
    one_ne = tuple(e for e in base.ne_events if e.arrival_abs_hr < 1.0)[:1]
    if not one_ne:
        one_ne = (NEEvent("test_ne0", 0.5, SPEC, 0.0, 0.1, 1.0, 0.1, 0.1, 1.0, 0.5, 0),)
    probe = WeekOREnv(loader, static, provider, seed=1)
    probe.reset(options={"scenario": base})
    actual_a = {
        c.case_id: c.expected_block_hr
        for c in probe.schedule.cases.values() if c.case_type == CaseType.ELECTIVE
    }
    day5 = [
        c for c in probe.schedule.cases.values()
        if c.case_type == CaseType.ELECTIVE and int(c.baseline_start_hr // 24) == 5
    ]
    target = max(day5, key=lambda c: c.end_planned_hr)
    actual_b = dict(actual_a)
    actual_b[target.case_id] = actual_a[target.case_id] + 4.0  # guaranteed > 18:00 actual

    scen_a = WeekScenario("rw5_a", "val", "I0", 1, 0, "a", one_ne, (), MappingProxyType(actual_a))
    scen_b = WeekScenario("rw5_b", "val", "I0", 1, 0, "b", one_ne, (), MappingProxyType(actual_b))

    def run(scen):
        env = WeekOREnv(loader, static, provider, seed=5)
        obs, _ = env.reset(options={"scenario": scen})
        rewards = []
        while not env.terminated:
            act = int(np.flatnonzero(obs["action_mask"])[0])
            obs, r, *_ = env.step(act)
            rewards.append(r)
        return rewards, env.episode_kpis()

    rew_a, kpi_a = run(scen_a)
    rew_b, kpi_b = run(scen_b)
    assert rew_a == pytest.approx(rew_b)
    assert kpi_a["OT_plan_min"] == pytest.approx(kpi_b["OT_plan_min"])
    assert kpi_b["OT_actual_min"] > kpi_a["OT_actual_min"] + 60.0
    assert kpi_a["OT_action_min"] + kpi_a["OT_des_min"] == pytest.approx(kpi_a["OT_plan_min"])


# ---------------------------------------------------------------------------
# AW1-AW2: Wait-window action mask
# ---------------------------------------------------------------------------
def test_AW1_wait_window_bounds_valid_actions_and_none_disables(loader, static, provider):
    scenario = provider.get("val", "I0", 1, 0)
    env = WeekOREnv(loader, static, provider, seed=11)
    obs, _ = env.reset(options={"scenario": scenario})
    tol = config.WAIT_TOL_HR
    assert tol is not None
    checked = 0
    for _ in range(15):
        if env.terminated:
            break
        infos = env.current_infos
        g_min = min(i.G for i in infos)
        assert any(abs(i.G - g_min) < 1e-9 for i in infos)
        valid_rows = set(np.flatnonzero(obs["row_valid"]).tolist())
        assert valid_rows == {i.row_idx for i in infos}
        for i in infos:
            assert i.G <= g_min + tol + 1e-9
            row_mask = obs["action_mask"][i.row_idx * 3: i.row_idx * 3 + 3]
            if abs(i.G - g_min) < 1e-9:
                assert row_mask.any()
        checked += 1
        act = int(np.flatnonzero(obs["action_mask"])[0])
        obs, *_ = env.step(act)
    assert checked >= 5

    # WAIT_TOL_HR = None reproduces the unfiltered enumeration mask
    saved = config.WAIT_TOL_HR
    try:
        config.WAIT_TOL_HR = None
        env_no_tol = WeekOREnv(loader, static, provider, seed=11)
        obs_no_tol, _ = env_no_tol.reset(options={"scenario": scenario})
        all_infos, _ = enumerate_tuple_info(
            env_no_tol.current_ne.specialty, env_no_tol.t_now,
            env_no_tol.current_ne.expected_block_hr, env_no_tol.current_ne.arrival_abs_hr,
            env_no_tol.schedule, static, env_no_tol.public_breakdowns, config.ENABLE_M2_M3,
        )
        assert {i.row_idx for i in env_no_tol.current_infos} == {i.row_idx for i in all_infos}
        assert np.flatnonzero(obs_no_tol["row_valid"]).shape[0] == len(all_infos)
    finally:
        config.WAIT_TOL_HR = saved


def test_AW2_reserve_auto_and_forced_ignore_wait_window(loader, static):
    ors, surgeons = _resources(static)
    # 1. Reserve auto-placement fires before wait window even if WAIT_TOL_HR = 0.0
    saved_tol, saved_m2m3 = config.WAIT_TOL_HR, config.ENABLE_M2_M3
    try:
        config.WAIT_TOL_HR = 0.0
        env = WeekOREnv(loader, static, None, seed=1)
        env.scenario = WeekScenario("aw2_a", "val", "I0", 1, 0, "aw2", (), (), {})
        env.schedule = ScheduleState()
        env.t0, env.t_now = 0.0, 0.0
        env.public_breakdowns = set()
        env.des = WeekDES(env.schedule, (), 0.0)
        ne = _ne("ne_res", 0.0, 1.0)
        env.pending_queue = [ne]
        env._breakdown_day_done = {0, 1, 2, 3, 4, 5, 6}
        env._process_next_arrival()
        assert env.terminated and env.n_auto == 1
        assert env.schedule.cases["ne_res"].or_id == 9

        # 2. Forced placement ignores wait window: with ENABLE_M2_M3=False, put an elective [0.5, 3.5)
        #    on OR ors[0] (so G_min=0.0 has overlap O_r=0.5, m1 invalid) and block all other ORs [0, 3.5)
        #    so every tuple in [0.0, 0.5] overlaps. Forced placement ignores WAIT_TOL_HR=0.5 and finds G >= 3.5.
        config.ENABLE_M2_M3 = False
        config.WAIT_TOL_HR = 0.5
        env_f = WeekOREnv(loader, static, None, seed=1)
        env_f.scenario = WeekScenario("aw2_b", "val", "I0", 1, 0, "aw2", (), (), {})
        env_f.schedule = ScheduleState()
        env_f.t0, env_f.t_now = 0.0, 0.0
        env_f.public_breakdowns = set()
        all_spec_surgeons = static.qualified_surgeons(SPEC)
        env_f.schedule.add(_elective(f"E_blk_{ors[0]}", ors[0], all_spec_surgeons[0], 0.5, 3.5))
        for idx_r, r in enumerate([9, 21] + ors[1:]):
            h = all_spec_surgeons[idx_r + 1]
            blk = _ne(f"NE_blk_{r}", 0.0, 3.5, or_id=r, surgeon_id=h)
            blk.status = CaseStatus.RUNNING
            blk.start_actual_hr = 0.0
            blk.end_actual_hr = 3.5
            env_f.schedule.add(blk)
        env_f.des = WeekDES(env_f.schedule, (), 0.0)
        ne_f = _ne("ne_forced", 0.0, 1.0)
        env_f.pending_queue = [ne_f]
        env_f._breakdown_day_done = {0, 1, 2, 3, 4, 5, 6}
        env_f._process_next_arrival()
        assert env_f.terminated and env_f.n_forced == 1
        assert env_f.schedule.cases["ne_forced"].start_planned_hr >= 3.5 - 1e-9
    finally:
        config.WAIT_TOL_HR = saved_tol
        config.ENABLE_M2_M3 = saved_m2m3


# ---------------------------------------------------------------------------
# C-1..C-5, E-C1: Fixed re-plan rule 6b (v8 3.2 step 5)
# ---------------------------------------------------------------------------
def test_C1_fixed_replan_rules_notice_duty_closing_and_or(loader, static):
    """Find a surgeon of spec 17 who is NOT available in Tuesday (dow=1) afternoon [5, 10)
    or not available Tuesday at all, and verify C2 skips invalid shift/closing/notice slots."""
    ors, surgeons = _resources(static)
    r = ors[0]
    h1 = surgeons[0]
    # Pick a surgeon with Monday morn+aft, Tuesday morn-only (avail_morn=True, avail_aft=False),
    # and Wednesday full-day (avail_morn=True, avail_aft=True) so a 2h case spanning 13:00 on Tuesday is invalid!
    h_split = next(
        h for h in static.qualified_surgeons(SPEC)
        if static.surgeon_avail_morn(1, h) and not static.surgeon_avail_aft(1, h)
        and static.surgeon_avail_morn(2, h) and static.surgeon_avail_aft(2, h)
    )
    env = WeekOREnv(loader, static, None, seed=1)
    env.scenario = WeekScenario("c1", "val", "I0", 1, 0, "c1", (), (), {})
    env.schedule = ScheduleState()
    env.t0, env.t_now = 0.0, 0.0
    env.public_breakdowns = set()
    # Tuesday (day=1): block all equipped regular ORs for [24, 28) so earliest Tuesday start is 28.0 (12:00).
    # Since E1 is 2.0h, [28, 30) crosses 13:00 (29.0) into afternoon -> h_split NOT on duty throughout!
    # Therefore E1~R must skip Tuesday and be placed on Wednesday (day=2, G=48.0).
    for idx_o, or_id in enumerate(ors):
        h_other = surgeons[(idx_o + 1) % len(surgeons)]
        env.schedule.add(_elective(f"Tue_blk_{or_id}", or_id, h_other, 24.0, 28.0))
    e1 = _elective("E1", r, h_split, 3.0, 5.0, notice=20.0)   # t_cancel=0 -> earliest 20.0
    env.schedule.add(e1)
    env.schedule.add(_ne("blk9", 0.0, 5.0, or_id=9, surgeon_id=surgeons[1]))
    env.schedule.add(_ne("blk21", 0.0, 5.0, or_id=21, surgeon_id=surgeons[2]))
    env.des = WeekDES(env.schedule, (), 0.0)
    ne = _ne("ne_c1", 0.0, 4.0)
    env.current_ne = ne
    env.list_ne.add(ne.case_id)
    env._handle_auto_or_forced(ne)
    env._observation()
    env.step(_action_for(env, r, h1, 2))

    rp = env.schedule.cases["E1~R"]
    assert rp.surgeon_id == h_split
    assert rp.or_id not in (9, 21) and static.or_equipped(SPEC, rp.or_id)
    assert int(rp.start_planned_hr // 24) == 2   # skipped Tuesday, placed Wednesday
    assert rp.start_planned_hr >= 0.0 + 20.0 - 1e-9
    assert rp.end_planned_hr <= 24.0 * 2 + 10.0 + 1e-9
    assert on_duty_throughout(static, 2 % 7, h_split, rp.start_planned_hr - 48.0, rp.expected_block_hr)


def test_C2_friday_cancel_can_replan_to_saturday(static):
    ors, _ = _resources(static)
    surgeon = next(h for h in static.qualified_surgeons(SPEC) if static.surgeon_avail_morn(5, h))
    elective = _elective("E1", ors[0], surgeon, 97.0, 99.0, notice=2.0)
    elective.cancel_time_hr = 96.0
    replanned, _ = replan_cancelled([elective], ScheduleState(), static, 96.0, 0.0, set())["E1"]
    assert replanned is not None and replanned.start_planned_hr == pytest.approx(120.0)


def test_C2_saturday_cancel_replans_to_next_monday(loader, static):
    """Cancel on Saturday (day 5, t=120): Sunday (day 6) is skipped; Monday next week (day 7, t=168..178)
    is inside [t0, t0+264) so E1~R is placed on day 7."""
    ors, surgeons = _resources(static)
    r = ors[0]
    h1 = surgeons[0]
    h_mon = next(h for h in static.qualified_surgeons(SPEC) if static.surgeon_avail_morn(0, h))
    env = WeekOREnv(loader, static, None, seed=1)
    env.scenario = WeekScenario("c2", "val", "I0", 1, 0, "c2", (), (), {})
    env.schedule = ScheduleState()
    env.t0, env.t_now = 0.0, 120.0   # Saturday 08:00
    env.public_breakdowns = set()
    env.schedule.add(_ne("blk9", 120.0, 5.0, or_id=9, surgeon_id=surgeons[1]))
    env.schedule.add(_ne("blk21", 120.0, 5.0, or_id=21, surgeon_id=surgeons[2]))
    e1 = _elective("E1", r, h_mon, 123.0, 125.0, notice=10.0)
    env.schedule.add(e1)
    env.des = WeekDES(env.schedule, (), 120.0)
    ne = _ne("ne_sat", 120.0, 4.0)
    env.current_ne = ne
    env.list_ne.add(ne.case_id)
    env._handle_auto_or_forced(ne)
    env._observation()
    env.step(_action_for(env, r, h1, 2))

    rp = env.schedule.cases["E1~R"]
    assert int(rp.start_planned_hr // 24) == 7   # Monday of next week, NOT Sunday (day 6)
    assert rp.start_planned_hr == pytest.approx(168.0)


def test_C3_subsequent_ne_sees_replanned_case_as_busy(loader, static):
    """E1 (notice=25h) cancelled at t=0 -> E1~R placed on day 1 [25, 27) on r_rp and registered in DES.
    An NE arriving on day 1 at t=24 (d=2h) sees E1~R as occupying [25, 27) (overlap / I_next)."""
    ors, surgeons = _resources(static)
    r = ors[0]
    h1 = surgeons[0]
    h_tue_2 = next(h for h in static.qualified_surgeons(SPEC) if static.surgeon_avail_morn(1, h))
    env = _decision_env(loader, static, 0.0, [
        _ne("blk9", 0.0, 5.0, or_id=9, surgeon_id=surgeons[2]),
        _ne("blk21", 0.0, 5.0, or_id=21, surgeon_id=surgeons[3]),
        _ne("blk9_d1", 24.0, 5.0, or_id=9, surgeon_id=surgeons[2]),
        _ne("blk21_d1", 24.0, 5.0, or_id=21, surgeon_id=surgeons[3]),
        _elective("E1", r, h_tue_2, 3.0, 5.0, notice=25.0),
    ], _ne("ne_day0", 0.0, 4.0))
    # Add a second NE arriving on day 1 at t=24.0 (d=2.0h) before calling step()
    ne_day1 = _ne("ne_day1", 24.0, 2.0)
    env.pending_queue.append(ne_day1)
    env.list_ne.add(ne_day1.case_id)
    env._breakdown_day_done = {0, 1, 2, 3, 4, 5, 6}
    env.step(_action_for(env, r, h1, 2))

    rp = env.schedule.cases["E1~R"]
    assert int(rp.start_planned_hr // 24) == 1 and rp.start_planned_hr == pytest.approx(25.0)
    assert not env.terminated and env.current_ne.case_id == "ne_day1"
    h_tue_1 = next(h for h in static.qualified_surgeons(SPEC) if static.surgeon_avail_morn(1, h) and h != h_tue_2)
    info_on_rp = next(i for i in env.current_infos if i.or_id == rp.or_id and i.surgeon_id == h_tue_1)
    assert info_on_rp.overlap and "E1~R" in info_on_rp.I_next


def test_C4_cl_counted_once_and_twice_if_replanned_case_cancelled_again(loader, static):
    ors, surgeons = _resources(static)
    r = ors[0]
    h1, h2, h3, h4 = surgeons[:4]
    h_tue = next(h for h in static.qualified_surgeons(SPEC) if static.surgeon_avail_morn(1, h))
    h_tue_act = next(h for h in static.qualified_surgeons(SPEC) if static.surgeon_avail_morn(1, h) and h != h_tue)
    env = _decision_env(loader, static, 0.0, [
        _ne("blk9", 0.0, 5.0, or_id=9, surgeon_id=h3),
        _ne("blk21", 0.0, 5.0, or_id=21, surgeon_id=h4),
        _ne("blk9_d1", 24.0, 5.0, or_id=9, surgeon_id=h3),
        _ne("blk21_d1", 24.0, 5.0, or_id=21, surgeon_id=h4),
        _elective("E1", r, h_tue, 3.0, 5.0, notice=25.0),
    ], _ne("ne0", 0.0, 4.0))
    ne1 = _ne("ne1", 24.0, 3.0)
    env.pending_queue.append(ne1)
    env.list_ne.add(ne1.case_id)
    env._breakdown_day_done = {0, 1, 2, 3, 4, 5, 6}

    _, rew0, *_ = env.step(_action_for(env, r, h1, 2))
    assert rew0 == pytest.approx(-2.0)   # 2h cancelled once
    assert env.schedule.cancellation_cl() == pytest.approx(2.0)

    rp = env.schedule.cases["E1~R"]
    assert not env.terminated and env.current_ne.case_id == "ne1"
    _, rew1, *_ = env.step(_action_for(env, rp.or_id, h_tue_act, 2))
    assert rew1 == pytest.approx(-2.0)   # cancelled again -> CL adds 2h more
    assert env.schedule.cancellation_cl() == pytest.approx(4.0)


def test_C5_no_decision_point_is_elective(loader, static, provider):
    for pol_cls, kw in ((RandomPolicy, {"seed": 3}), (GreedyM3Policy, {})):
        for k in range(5):
            scen = provider.get("val", "I0", (k % 4) + 1, k)
            env = WeekOREnv(loader, static, provider, seed=k)
            obs, _ = env.reset(options={"scenario": scen})
            pol = pol_cls(env.omega_max, **kw) if pol_cls is GreedyM3Policy else pol_cls(**kw)
            while not env.terminated:
                assert env.current_ne is not None
                assert env.current_ne.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE)
                act = pol.select_action(obs["action_mask"]) if pol_cls is RandomPolicy else pol.select(obs)
                obs, *_ = env.step(act)


def test_EC1_replan_cancelled_does_not_change_U(loader, static):
    ors, surgeons = _resources(static)
    h_tue = next(h for h in static.qualified_surgeons(SPEC) if static.surgeon_avail_morn(1, h))
    s = ScheduleState()
    e1 = _elective("E1", ors[0], h_tue, 3.0, 5.0)
    e1.status = CaseStatus.CANCELLED
    e1.cancelled_by = "M3"
    e1.cancel_time_hr = 0.0
    s.add(e1)
    u_before = compute_U(s, 0.0, 264.0)
    res = replan_cancelled([e1], s, static, 0.0, 0.0, set())
    assert res["E1"][0] is not None
    u_after = compute_U(s, 0.0, 264.0)
    assert u_after == pytest.approx(u_before)


# ---------------------------------------------------------------------------
# D-1: Breakdown-displaced NE wait KPI uses original arrival
# ---------------------------------------------------------------------------
def test_D1_displaced_ne_wait_uses_original_arrival(loader, static):
    ors, surgeons = _resources(static)
    x = ors[0]
    y = ors[1]
    h_inj, h_bd = surgeons[0], surgeons[1]
    # ne1 arrived at t=5.0, placed on OR x at [25.0, 26.0) on Day 1; OR x breaks on Day 1
    ne1 = _ne("ne1", 5.0, 1.0)
    scen = WeekScenario("d1", "val", "I0", 1, 0, "d1", (), ((1, x),), {})
    env = WeekOREnv(loader, static, None, seed=1)
    env.schedule = ScheduleState()
    env.scenario = scen
    env.t0, env.t_now = 0.0, 5.0
    env.public_breakdowns = set()
    ne1.or_id, ne1.surgeon_id = x, h_inj
    ne1.start_planned_hr, ne1.end_planned_hr = 25.0, 26.0
    env.schedule.add(ne1)
    # Block reserve ORs and all other regular ORs on Day 1 until 27.0 using distinct surgeons so displaced ne1 gets placed at G = 27.0
    all_spec_surgeons = static.qualified_surgeons(SPEC)
    for idx_r, r_blk in enumerate([9, 21] + [r for r in ors if r != x]):
        h_blk = all_spec_surgeons[(idx_r + 2) % len(all_spec_surgeons)]
        blk = _ne(f"blk_{r_blk}", 24.0, 3.0, or_id=r_blk, surgeon_id=h_blk)
        blk.status = CaseStatus.RUNNING
        blk.start_actual_hr = 24.0
        blk.end_actual_hr = 27.0
        env.schedule.add(blk)
    env.des = WeekDES(env.schedule, (), 5.0)
    env._breakdown_day_done = {0}
    env._process_next_arrival()
    env._observation()
    assert not env.terminated and env.current_ne.case_id == "ne1"
    assert env.current_ne.arrival_abs_hr == pytest.approx(24.0)
    assert env.current_ne.orig_arrival_abs_hr == pytest.approx(5.0)
    env._breakdown_day_done.update({2, 3, 4, 5, 6})
    env.step(_action_for(env, y, h_bd, 0))
    assert env.terminated
    placed = env.schedule.cases["ne1"]
    assert placed.start_planned_hr == pytest.approx(27.0)
    # W for ne1 = 27.0 - 5.0 = 22.0h = 1320 min (plus 0 wait for blk* cases whose arrival == start == 24.0)
    assert env.schedule.wait_w() * 60.0 == pytest.approx((27.0 - 5.0) * 60.0)
    assert env.episode_kpis()["W_total_min"] == pytest.approx((27.0 - 5.0) * 60.0)
