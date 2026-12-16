"""Prompt 04 tests F1-F8 + S1 (updated for Prompt 04c: File 1 reward without W, fixed rule 6b replan).

Hand-built schedule of every test (day 0 = Monday, hours are absolute; the working day is [0, 10) = 08:00-18:00):
OR ``r`` / ``r2`` are ordinary ORs equipped for specialty 17, ``h1``..``h4`` surgeons of specialty 17 who are on the
morning and the afternoon shift on Monday. ``h1`` is always the surgeon of the new case p*, ``h2`` / ``h3`` own the electives.

Note (Prompt 04c): F9-F12 (List(C) decision points) were replaced by C-1..C-5 in test_P04c_reward_action.py;
F3-F6 and S1 updated for File 1 reward (no W) and immediate fixed replan (rule 6b) — logged in audit/test_changes_log.md.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ot_ppo import config
from ot_ppo.env.des_week import WeekDES
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.tuple_search import enumerate_tuple_info
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.scenario.providers import FileScenarioProvider

SPEC = 17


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
    surgeons = [h for h in static.qualified_surgeons(SPEC)
                if static.surgeon_avail_morn(0, h) and static.surgeon_avail_aft(0, h)]
    return ors[0], ors[1], surgeons[:4]


def _env(loader, static, t_now):
    env = WeekOREnv(loader, static, None, seed=1)
    env.schedule = ScheduleState()
    env.t0, env.t_now = 0.0, t_now
    env.public_breakdowns = set()
    env.des = WeekDES(env.schedule, (), 0.0)
    return env


def _elective(cid, r, h, start, end):
    return WeekCase(cid, CaseType.ELECTIVE, SPEC, r, h, 0.0, start, end, start, end - start, end - start)


def _ne(cid, arrival, d, case_type=CaseType.NON_ELECTIVE):
    return WeekCase(
        cid, case_type, SPEC, -1, -1, arrival, arrival, arrival + d, arrival, d, d,
        orig_arrival_abs_hr=arrival,
    )


def _info(env, static, ne, r, h):
    infos, _ = enumerate_tuple_info(
        SPEC, env.t_now, ne.expected_block_hr, ne.arrival_abs_hr, env.schedule, static, set(), True,
    )
    return next(i for i in infos if i.or_id == r and i.surgeon_id == h)


def _flags(info):
    return (info.m1_valid, info.m2_valid, info.m3_valid)


def test_F1_mask_follows_overlap(loader, static):
    """E1 [3, 5) on r. p* of 1 h at t=0 ends at 1 <= 3: only m1. p* of 4 h ends at 4 > 3: O_r = 1, only m2 / m3.
    A second overlapping elective (E2 [3.5, 4.5) of h3) makes cancelling one case not enough: m3 is masked."""
    r, r2, (h1, h2, h3, _) = _resources(static)
    env = _env(loader, static, 0.0)
    env.schedule.add(_elective("E1", r, h2, 3.0, 5.0))
    short, long_ = _ne("short", 0.0, 1.0), _ne("long", 0.0, 4.0)
    assert _flags(_info(env, static, short, r, h1)) == (True, False, False)
    assert _flags(_info(env, static, long_, r, h1)) == (False, True, True)
    env.schedule.add(_elective("E2", r, h3, 3.5, 4.5))
    info = _info(env, static, long_, r, h1)
    assert _flags(info) == (False, True, False)
    assert info.O_r == pytest.approx(1.0) and info.delta == pytest.approx(1.0)
    # the mask of the observation carries the same three flags per row
    from ot_ppo.env.observation import build_rows
    infos, _ = enumerate_tuple_info(SPEC, 0.0, 4.0, 0.0, env.schedule, static, set(), True)
    _, _, mask = build_rows(infos, 588, 0.0, SPEC, 0.0, 4.0)
    row = next(i.row_idx for i in infos if i.or_id == r and i.surgeon_id == h1)
    assert tuple(mask[row * 3: row * 3 + 3]) == (0, 1, 0)


def test_F2_m2_shifts_by_delta_and_updates_every_ledger(loader, static):
    """p* = 2 h at t=2 on (r, h1): G=2, C=4. E1 [3, 5) on r (h2): O_r = 4 - 3 = 1 = delta -> E1 [4, 6).
    E2 [5, 6) follows E1 on r: it now overlaps -> pushed to [6, 7). E3 [5.5, 6.5) of h2 on r2 overlaps the shifted E1
    through the surgeon (ledger of h2, not only of the tuple) -> pushed to [6, 7). Nothing else moves."""
    r, r2, (h1, h2, h3, h4) = _resources(static)
    env = _env(loader, static, 2.0)
    s = env.schedule
    for c in (_elective("E1", r, h2, 3.0, 5.0), _elective("E2", r, h3, 5.0, 6.0),
              _elective("E3", r2, h2, 5.5, 6.5), _elective("E4", r2, h4, 7.0, 8.0)):
        s.add(c)
    ne = _ne("ne", 2.0, 2.0)
    info = _info(env, static, ne, r, h1)
    assert info.delta == pytest.approx(1.0) and info.m2_valid
    env._apply(ne, info, 1)
    assert (ne.start_planned_hr, ne.end_planned_hr) == (2.0, 4.0) and (ne.or_id, ne.surgeon_id) == (r, h1)
    assert (s.cases["E1"].start_planned_hr, s.cases["E1"].end_planned_hr) == pytest.approx((4.0, 6.0))
    assert s.cases["E2"].start_planned_hr == pytest.approx(6.0) and s.cases["E2"].end_planned_hr == pytest.approx(7.0)
    assert s.cases["E3"].start_planned_hr == pytest.approx(6.0) and s.cases["E3"].end_planned_hr == pytest.approx(7.0)
    assert s.cases["E4"].start_planned_hr == pytest.approx(7.0)          # untouched
    assert all(c.status == CaseStatus.PENDING for c in s.cases.values())
    assert s.validate_no_overlaps() == []


def test_F3_m2_cancels_cases_pushed_to_closing_time(loader, static):
    """p* = 8 h at t=2 on (r, h1): G=2, C=10. E1 [9, 9.5) and E2 [9.5, 10) both overlap [2, 10) (I_next);
    O_r = 10 - 9 = 1 = delta -> new starts 10 and 10.5, both >= 18:00 -> both cancelled (CL = 1 h) and
    processed by fixed rule 6b (logged in c_log). E3 [1, 1.5) (other OR of h2, before p*) stays."""
    r, r2, (h1, h2, h3, _) = _resources(static)
    env = _env(loader, static, 2.0)
    s = env.schedule
    s.add(_elective("E1", r, h2, 9.0, 9.5))
    s.add(_elective("E2", r, h3, 9.5, 10.0))
    s.add(_elective("E3", r2, h2, 1.0, 1.5))        # before p*, another OR of h2: must stay untouched
    env.list_c = set()
    ne = _ne("ne", 2.0, 8.0)
    info = _info(env, static, ne, r, h1)
    delta, res = env._apply(ne, info, 1)
    assert {c.case_id for c in res.cancelled} == {"E1", "E2"}
    assert all(s.cases[i].status == CaseStatus.CANCELLED and s.cases[i].cancelled_by == "M2" for i in ("E1", "E2"))
    assert {"E1", "E2"} <= set(env.c_log)
    assert s.cases["E3"].status == CaseStatus.PENDING and s.cases["E3"].start_planned_hr == pytest.approx(1.0)
    assert delta[1] == pytest.approx((0.5 + 0.5) * 60.0)                    # CL in minutes, counted once


def test_F4_m3_cancels_the_only_overlapping_case(loader, static):
    """E1 [3, 5) on r is the only case of I_next: m3 cancels it (CL = 2 h) and p* takes [0, 4)."""
    r, r2, (h1, h2, h3, _) = _resources(static)
    env = _env(loader, static, 0.0)
    s = env.schedule
    s.add(_elective("E1", r, h2, 3.0, 5.0))
    s.add(_elective("E9", r2, h3, 3.0, 5.0))        # not in I_next (other OR, other surgeon)
    ne = _ne("ne", 0.0, 4.0)
    info = _info(env, static, ne, r, h1)
    assert info.m3_valid
    delta, res = env._apply(ne, info, 2)
    assert [c.case_id for c in res.cancelled] == ["E1"]
    assert s.cases["E1"].cancelled_by == "M3" and s.cases["E1"].cancel_detail["baseline"] == pytest.approx(3.0)
    assert s.cases["E9"].status == CaseStatus.PENDING
    assert (ne.start_planned_hr, ne.end_planned_hr) == (0.0, 4.0)
    assert delta == pytest.approx((0.0, 120.0))                             # (OT, CL) in minutes (W removed per File 1)
    assert env.n_cancel_m3 == 1 and "E1" in env.c_log
    with pytest.raises(ValueError):                                          # m2 is not allowed twice on a non-overlap
        _env(loader, static, 0.0).step(0)


def test_F5_lists_after_each_action(loader, static):
    """p* leaves List(NE) / List(BR) (the other list is untouched); the cancelled case enters c_log (replanned or List(C))."""
    r, r2, (h1, h2, h3, _) = _resources(static)
    for ctype, lst_name, other in ((CaseType.NON_ELECTIVE, "list_ne", "list_br"), (CaseType.BREAKDOWN_NE, "list_br", "list_ne")):
        env = _env(loader, static, 0.0)
        env.schedule.add(_elective("E1", r, h2, 3.0, 5.0))
        ne = _ne("p_star", 0.0, 4.0, ctype)
        getattr(env, lst_name).add("p_star")
        getattr(env, other).add("other")
        env.list_c = set()
        env._apply(ne, _info(env, static, ne, r, h1), 2)
        assert "p_star" not in getattr(env, lst_name) and getattr(env, other) == {"other"}
        assert "E1" in env.c_log
        assert not hasattr(env, "list_ot")            # disruption type OT is out of scope


def test_F6_reward_components_hand_calculated(loader, static):
    """Prompt 04c (File 1): R = -(dOT + dCL)/60 (W removed from reward).
    m1: OR r is blocked by a placed NE until 4, A = 1 -> G = 4, W = 3 h (KPI only) -> R = 0.
    m2: E1 [3, 10) on r, p* = 1.5 h at t=2 -> delta = 0.5 -> E1 ends 10.5: OT = 30 min -> R = -0.5.
    m3: E1 [3, 5) cancelled, p* ends before it would matter -> CL = 120 min -> R = -2."""
    r, r2, (h1, h2, h3, _) = _resources(static)
    scale = config.REWARD_SCALE_MIN
    env = _env(loader, static, 1.0)
    blk = _ne("blk", 0.0, 4.0)
    blk.or_id, blk.surgeon_id = r, h3
    env.schedule.add(blk)
    ne = _ne("ne", 1.0, 1.0)
    d, _ = env._apply(ne, _info(env, static, ne, r, h1), 0)
    assert d == pytest.approx((0.0, 0.0)) and -sum(d) / scale == pytest.approx(0.0)
    assert env.schedule.wait_w() * 60.0 == pytest.approx(180.0)

    env = _env(loader, static, 2.0)
    env.schedule.add(_elective("E1", r, h2, 3.0, 10.0))
    ne = _ne("ne", 2.0, 1.5)
    d, _ = env._apply(ne, _info(env, static, ne, r, h1), 1)
    assert env.schedule.cases["E1"].end_planned_hr == pytest.approx(10.5)
    assert d == pytest.approx((30.0, 0.0)) and -sum(d) / scale == pytest.approx(-0.5)

    env = _env(loader, static, 0.0)
    env.schedule.add(_elective("E1", r, h2, 3.0, 5.0))
    ne = _ne("ne", 0.0, 4.0)
    d, _ = env._apply(ne, _info(env, static, ne, r, h1), 2)
    assert d == pytest.approx((0.0, 120.0)) and -sum(d) / scale == pytest.approx(-2.0)


def test_F7_audit_clean_on_sample_episodes():
    """The audit reports no violation on greedy and random (masked) episodes.
    The CLI runs the same check on 50 episodes: ``python tools/audit/audit_schedule.py --episodes 50``."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from tools.audit.audit_schedule import run_episodes
    for name in ("greedy", "random"):
        rows = run_episodes(name, 2, "val")
        assert [v for r in rows for v in r["violations"]] == []
    # m2 / m3 are really exercised by the random policy (not an empty pass)
    assert sum(r["cancel_m2"] + r["cancel_m3"] + r["shifted"] for r in rows) > 0


def test_F8_no_look_ahead_with_m2_m3(loader, static, provider):
    """E10 with every strategy in play: a policy that prefers m2 / m3 whenever the mask offers them
    sees the same observations in a scenario with other hidden durations and an extra future breakdown."""
    assert config.ENABLE_M2_M3
    base = provider.get("val", "I0", 1, 0)
    probe = WeekOREnv(loader, static, provider, seed=7)
    probe.reset(options={"scenario": base})
    actual = {c.case_id: c.actual_block_hr for c in probe.schedule.cases.values() if c.case_type == CaseType.ELECTIVE}
    scen_a = dataclasses.replace(base, elective_actual_block_hr=dict(actual))
    t_cut, mapping_b = 24.0, dict(actual)
    for c in probe.schedule.cases.values():
        if c.case_type != CaseType.ELECTIVE:
            continue
        if c.status == CaseStatus.RUNNING and c.end_actual_hr is not None:
            mapping_b[c.case_id] = c.actual_block_hr + 1.0
            t_cut = min(t_cut, c.end_actual_hr)
        elif c.baseline_start_hr >= 24.0:
            mapping_b[c.case_id] += 3.0
    future_or = next(r for r in range(1, 22) if (1, r) not in set(base.breakdowns))
    scen_b = dataclasses.replace(base, elective_actual_block_hr=mapping_b,
                                 breakdowns=tuple(base.breakdowns) + ((1, future_or),))
    env_a = WeekOREnv(loader, static, provider, seed=7)
    env_b = WeekOREnv(loader, static, provider, seed=7)
    obs_a, _ = env_a.reset(options={"scenario": scen_a})
    obs_b, _ = env_b.reset(options={"scenario": scen_b})
    strategies = set()
    for _ in range(8):
        if env_a.terminated or env_a.t_now >= t_cut:
            break
        for key in obs_a:
            assert np.array_equal(obs_a[key], obs_b[key]), (key, env_a.t_now)
        valid = np.flatnonzero(obs_a["action_mask"])
        non_m1 = valid[valid % 3 != 0]
        action = int(non_m1[0] if len(non_m1) else valid[0])      # prefer m2 / m3 whenever the mask offers them
        strategies.add(action % 3)
        obs_a, *_ = env_a.step(action)
        obs_b, *_ = env_b.step(action)
    assert strategies - {0}, "the walk never used m2 / m3"


# ----------------------------------------------------------------------------------------------------------
# Prompt 04b: speed. The indexed tuple enumeration must give exactly what the reference implementation gives.
# ----------------------------------------------------------------------------------------------------------
def test_S1_fast_enumeration_is_identical_to_reference(loader, static, provider):
    import ot_ppo.env.week_env as week_env_mod
    from ot_ppo.env.tuple_search import enumerate_tuple_info_reference
    from ot_ppo.policies.random_policy import RandomPolicy

    scenario = provider.get("val", "I0", 1, 0)

    def run(enum_fn, n_steps=12):
        saved = week_env_mod.enumerate_tuple_info
        week_env_mod.enumerate_tuple_info = enum_fn
        try:
            env = WeekOREnv(loader, static, provider, seed=11)
            obs, _ = env.reset(options={"scenario": scenario})
            pol = RandomPolicy(seed=11)
            trace = [obs]
            rewards = []
            for _ in range(n_steps):
                if env.terminated:
                    break
                obs, r, *_ = env.step(pol.select_action(obs["action_mask"]))
                trace.append(obs)
                rewards.append(r)
            return trace, rewards, env
        finally:
            week_env_mod.enumerate_tuple_info = saved

    fast_trace, fast_r, env = run(week_env_mod.enumerate_tuple_info)
    ref_trace, ref_r, _ = run(enumerate_tuple_info_reference)
    assert fast_r == ref_r
    for a, b in zip(fast_trace, ref_trace):
        for key in a:
            assert np.array_equal(a[key], b[key]), key
    # every specialty on the final state (normal mode only; replan mode removed in Prompt 04c)
    for spec in range(1, 28):
        if not static.qualified_surgeons(spec):
            continue
        args = (spec, env.t_now, 1.7, env.t_now, env.schedule, static, env.public_breakdowns, True)
        assert week_env_mod.enumerate_tuple_info(*args) == enumerate_tuple_info_reference(*args)
