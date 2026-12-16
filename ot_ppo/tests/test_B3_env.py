"""Prompt 03 weekly environment tests."""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import pytest

from ot_ppo import config
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.env.schedule_state import ScheduleState, WeekCase, CaseStatus, CaseType
from ot_ppo.env.tuple_search import find_G, enumerate_tuple_info
from ot_ppo.env.observation import compute_omega_max
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.env.breakdowns import breakdowns_at
from ot_ppo.scenario.providers import FileScenarioProvider


@pytest.fixture(scope="module")
def static():
    return StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()


@pytest.fixture(scope="module")
def loader():
    return BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()


@pytest.fixture(scope="module")
def provider():
    return FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(
        config.SCENARIO_BANK_DIR, "val"
    )


def test_E1_earliest_start_and_gap(static):
    schedule = ScheduleState()
    surgeon = next(
        sid for sid in static.qualified_surgeons(17)
        if static.surgeon_avail_morn(0, sid)
    )
    g = find_G(1, surgeon, 0.0, 1.0, schedule, static, set(), False)
    assert g == 0.0

    schedule = ScheduleState()
    blocked = WeekCase(
        "fixed-ne", CaseType.NON_ELECTIVE, 17, 1, surgeon,
        0.0, 0.0, 2.0, 0.0, 2.0, 2.0,
    )
    schedule.add(blocked)
    g = find_G(1, surgeon, 0.0, 1.0, schedule, static, set(), False)
    assert g >= 2.0

    g_gap = find_G(1, surgeon, 0.0, 3.0, schedule, static, set(), True)
    assert g_gap is not None


def test_E1_sunday_broken_and_running_overrun(static):
    schedule = ScheduleState()
    surgeon = next(
        sid for sid in static.qualified_surgeons(17)
        if static.surgeon_avail_morn(0, sid)
    )
    g = find_G(5, surgeon, 24.0 * 6 + 22.0, 1.0, schedule, static, {5}, False)
    assert g is not None
    assert g >= 24.0 * 7

    running = WeekCase(
        "running", CaseType.ELECTIVE, 17, 1, 1,
        0.0, 1.0, 5.0, 0.0, 4.0, 8.0,
        status=CaseStatus.RUNNING,
        start_actual_hr=1.0,
    )
    schedule.add(running)
    g = find_G(1, 1, 2.0, 1.0, schedule, static, set(), False)
    assert g >= 5.0


def test_E2_omega_and_reserve_tuple(static):
    assert compute_omega_max(static) == 588
    schedule = ScheduleState()
    schedule.legacy_reserves = True  # v8 bank reserves were eligible for all specialties.
    for specialty in range(1, 28):
        if not static.qualified_surgeons(specialty):
            continue
        info, _ = enumerate_tuple_info(
            specialty, 0.0, 1.0, 0.0, schedule, static, set(), False
        )
        assert any(i.or_id == 9 for i in info)
        assert any(i.or_id == 21 for i in info)


def test_E3_baseline_window_counts(loader, static, provider):
    counts = {}
    for week_id in range(1, 5):
        scenario = provider.get("val", "I0", week_id, 0)
        env = WeekOREnv(loader, static, provider, seed=123)
        obs, info = env.reset(options={"scenario": scenario})
        elective_count = sum(
            c.case_type == CaseType.ELECTIVE
            for c in env.schedule.cases.values()
        )
        counts[week_id] = elective_count
    assert counts == {1: 830, 2: 810, 3: 791, 4: 791}


def test_E5_mask_and_info(loader, static, provider):
    scenario = provider.get("val", "I0", 1, 0)
    env = WeekOREnv(loader, static, provider, seed=123)
    obs, info = env.reset(options={"scenario": scenario})
    assert obs["rows"].shape == (588, 10)
    assert obs["disruption"].shape == (40,)
    assert len(obs["action_mask"]) == 588 * 3


def test_E10_information_barrier(loader, static, provider):
    scenario = provider.get("val", "I0", 1, 0)
    env1 = WeekOREnv(loader, static, provider, seed=123)
    env2 = WeekOREnv(loader, static, provider, seed=123)
    obs1, _ = env1.reset(options={"scenario": scenario})
    altered = copy.copy(scenario)
    mapping = dict(altered.elective_actual_block_hr)
    if not mapping:
        mapping = {c.case_id: c.actual_block_hr for c in env1.schedule.cases.values()
                   if c.case_type == CaseType.ELECTIVE}
    # only an elective that has not started at t may be altered: finished ones are already public history
    future = [c.case_id for c in env1.schedule.cases.values()
              if c.case_type == CaseType.ELECTIVE and c.status == CaseStatus.PENDING
              and c.baseline_start_hr > env1.t_now + 24.0]
    key = future[0]
    if True:
        mapping[key] = mapping[key] + 5.0
        from types import MappingProxyType
        altered = copy.copy(altered)
        object.__setattr__(altered, "elective_actual_block_hr", MappingProxyType(mapping))
    obs2, _ = env2.reset(options={"scenario": altered})
    assert np.array_equal(obs1["rows"], obs2["rows"])
    assert np.array_equal(obs1["action_mask"], obs2["action_mask"])


def test_E13_reproducibility(loader, static, provider):
    scenario = provider.get("val", "I0", 1, 0)
    env1 = WeekOREnv(loader, static, provider, seed=123)
    env2 = WeekOREnv(loader, static, provider, seed=123)
    obs1, _ = env1.reset(options={"scenario": scenario})
    obs2, _ = env2.reset(options={"scenario": scenario})
    action_mask1 = obs1["action_mask"]
    action_mask2 = obs2["action_mask"]
    assert np.array_equal(action_mask1, action_mask2)


# ---------------------------------------------------------------------------
# Breakdown handling (T_BD1-T_BD5): hand-built scenarios, bank untouched.
# ---------------------------------------------------------------------------
from ot_ppo.scenario.schema import NEEvent, WeekScenario  # noqa: E402

_SPEC = 17


def _ne_event(case_id, abs_hr):
    return NEEvent(
        case_id=case_id, time_hr=abs_hr % 24, specialty=_SPEC, mu=0.0, sigma=0.1,
        duration_expected_hr=1.0, setup_hr=0.25, cleanup_hr=0.25, duration_actual_hr=1.0,
        arrival_abs_hr=abs_hr, day_index=int(abs_hr // 24),
    )


def _scenario(nes, breakdowns):
    return WeekScenario(
        scenario_id="bd_test", split="val", instance_id="I0", week_id=1, k=0, seed_entropy="bd",
        ne_events=tuple(nes), breakdowns=tuple(breakdowns), elective_actual_block_hr={},
    )


def _electives_by_or(loader, day):
    out = {}
    for c in loader.get_window_cases(0.0, 264.0):
        if c.day_index == day:
            out.setdefault(c.or_id, []).append(c)
    return out


def _run(loader, static, scenario, inject=None, inject_day=3):
    """Run a week with greedy first-valid m1; return (env, events[(case_id, t_now)]).

    ``inject``: an NE-type WeekCase added to the schedule right before the breakdowns of day
    ``inject_day`` are applied (i.e. an NE placed on that day's OR on an earlier day).
    """
    import ot_ppo.env.week_env as week_env_mod
    env = WeekOREnv(loader, static, None, seed=1)
    real_apply = week_env_mod.apply_morning_breakdowns
    if inject is not None:
        def spy(schedule, scn, day, public):
            if day == inject_day and inject.case_id not in schedule.cases:
                schedule.add(inject)
                env.ne_count += 1
            return real_apply(schedule, scn, day, public)
        week_env_mod.apply_morning_breakdowns = spy
    try:
        return _run_inner(env, scenario)
    finally:
        week_env_mod.apply_morning_breakdowns = real_apply


def _run_inner(env, scenario):
    events = []
    orig = env._handle_auto_or_forced

    def logged(ne):
        events.append((ne.case_id, env.t_now))
        return orig(ne)

    env._handle_auto_or_forced = logged
    obs, _ = env.reset(options={"scenario": scenario})
    guard = 0
    while not env.terminated:
        valid = np.flatnonzero(obs["action_mask"])
        m1 = valid[valid % 3 == 0]
        action = int(m1[0] if len(m1) else valid[0])     # m1 first: these tests are about breakdowns, not m2 / m3
        obs, _, _, _, _ = env.step(action)
        guard += 1
        assert guard < 200
    return env, events


def _check_final(env, events, injected=("inj_ne",)):
    times = [t for _, t in events]
    assert times == sorted(times), "t_now went backwards"
    live = [c for c in env.schedule.cases.values() if c.status != CaseStatus.CANCELLED]
    assert all(c.or_id != -1 for c in live)                                   # T_BD4
    ids = [cid for cid, _ in events]
    for cid in set(ids):
        # every case is decided once, plus once more per displacement (injected ones start unprocessed)
        again = env.schedule.cases[cid].displaced_by_breakdown and cid not in injected
        assert ids.count(cid) == (2 if again else 1), cid                    # no drops, no dupes
    ne_like = [c for c in live if c.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE)]
    ne_like = [c for c in live if c.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE)]
    assert env.schedule.validate_no_overlaps() == []
    assert env.ne_count == len(ne_like)


def test_BD1_breakdown_ne_then_original_ne(loader, static):
    by_or = _electives_by_or(loader, 2)
    x = max(by_or, key=lambda r: len(by_or[r]))
    k = len(by_or[x])
    env, events = _run(loader, static, _scenario([_ne_event("ne_a", 48.0 + 10.0)], [(2, x)]))
    ids = [cid for cid, _ in events]
    assert len(ids) == k + 1
    assert all(i.startswith("BREAKDOWN_NE_") for i in ids[:k])
    assert ids[-1] == "ne_a"
    assert env.n_displaced == 0
    _check_final(env, events)


def _inject_case(static, x):
    return WeekCase(
        "inj_ne", CaseType.NON_ELECTIVE, _SPEC, x, static.qualified_surgeons(_SPEC)[0],
        30.0, 72.0 + 6.0, 72.0 + 7.0, 78.0, 1.0, 1.0,
    )


def test_BD2_only_displaced_no_breakdown_ne(loader, static):
    by_or = _electives_by_or(loader, 3)
    x = next(r for r in range(1, 22) if r not in by_or)
    scenario = _scenario([_ne_event("ne_1", 24.0 + 10.0), _ne_event("ne_2", 96.0 + 10.0)], [(3, x)])
    env, events = _run(loader, static, scenario, inject=_inject_case(static, x))
    ids = [cid for cid, _ in events]
    assert env.n_displaced >= 1          # inj_ne, plus possibly ne_1 if it was parked on the broken OR
    assert not any(i.startswith("BREAKDOWN_NE_") for i in ids)
    assert "ne_1" in ids and "ne_2" in ids and ids.count("inj_ne") == 1
    assert ids.index("ne_1") < ids.index("inj_ne") < ids.index("ne_2")
    _check_final(env, events)


def test_BD3_displaced_ne_is_replaced_off_broken_or(loader, static):
    by_or = _electives_by_or(loader, 3)
    x = max(by_or, key=lambda r: len(by_or[r]))
    scenario = _scenario([_ne_event("ne_1", 24.0 + 10.0), _ne_event("ne_2", 96.0 + 10.0)], [(3, x)])
    env, events = _run(loader, static, scenario, inject=_inject_case(static, x))
    inj = env.schedule.cases["inj_ne"]
    assert env.n_displaced >= 1 and inj.displaced_by_breakdown
    assert inj.or_id not in (-1, x)
    assert ("inj_ne", 72.0) in events
    _check_final(env, events)


def test_BD5_breakdown_on_day_without_ne(loader, static):
    by_or = _electives_by_or(loader, 2)
    x = max(by_or, key=lambda r: len(by_or[r]))
    k = len(by_or[x])
    env, events = _run(loader, static, _scenario([_ne_event("ne_late", 5 * 24.0 + 10.0)], [(2, x)]))
    cancelled = [c for c in env.schedule.cases.values()
                 if c.status == CaseStatus.CANCELLED and c.cancelled_by == "BREAKDOWN"]
    assert len(cancelled) == k
    assert [cid for cid, _ in events][-1] == "ne_late"
    _check_final(env, events)
    env0, events0 = _run(loader, static, _scenario([], [(2, x)]))   # queue empty from the start
    assert len(events0) == k
    assert sum(c.status == CaseStatus.CANCELLED and c.cancelled_by == "BREAKDOWN"
               for c in env0.schedule.cases.values()) == k
    _check_final(env0, events0)


def test_E10b_future_information_barrier(loader, static, provider):
    """M6 extended: hidden actual durations of unfinished cases and future OR breakdowns must not
    change the observation at any decision point before they can legitimately become known."""
    import dataclasses

    base = provider.get("val", "I0", 1, 0)
    probe = WeekOREnv(loader, static, provider, seed=7)
    probe.reset(options={"scenario": base})
    actual = {c.case_id: c.actual_block_hr for c in probe.schedule.cases.values()
              if c.case_type == CaseType.ELECTIVE}
    scen_a = dataclasses.replace(base, elective_actual_block_hr=dict(actual))

    t_future = 24.0                       # electives starting at/after this are "not started yet"
    t_cut = t_future                      # decisions before this time must be identical
    mapping_b = dict(actual)
    for c in probe.schedule.cases.values():
        if c.case_type != CaseType.ELECTIVE:
            continue
        if c.status == CaseStatus.RUNNING and c.end_actual_hr is not None:
            mapping_b[c.case_id] = c.actual_block_hr + 1.0          # unfinished at t: still hidden
            t_cut = min(t_cut, c.end_actual_hr)                       # its real end becomes known then
        elif c.baseline_start_hr >= t_future:
            mapping_b[c.case_id] += 3.0                               # not started yet
    future_or = next(r for r in range(1, 22) if (1, r) not in set(base.breakdowns))
    scen_b = dataclasses.replace(
        base, elective_actual_block_hr=mapping_b,
        breakdowns=tuple(base.breakdowns) + ((1, future_or),),        # whole day 1, public only at 24h
    )
    assert mapping_b != actual and scen_b.breakdowns != scen_a.breakdowns

    env_a = WeekOREnv(loader, static, provider, seed=7)
    env_b = WeekOREnv(loader, static, provider, seed=7)
    obs_a, _ = env_a.reset(options={"scenario": scen_a})
    obs_b, _ = env_b.reset(options={"scenario": scen_b})
    compared = 0
    for _ in range(8):
        if env_a.terminated or env_a.t_now >= t_cut:
            break
        assert env_a.t_now == env_b.t_now
        for key in obs_a:
            assert np.array_equal(obs_a[key], obs_b[key]), (key, env_a.t_now)
        compared += 1
        action = int(np.flatnonzero(obs_a["action_mask"])[0])
        obs_a, *_ = env_a.step(action)
        obs_b, *_ = env_b.step(action)
    assert compared >= 1


def test_E1_require_gap_semantics(static):
    """require_gap=False: pending electives are not blockers (overlap shows up as O_r/O_h);
    require_gap=True: the NE must fit before the next planned case. A placed NE always blocks."""
    surgeon = next(
        sid for sid in static.qualified_surgeons(17)
        if static.surgeon_avail_morn(0, sid)
    )
    schedule = ScheduleState()
    schedule.add(WeekCase("el", CaseType.ELECTIVE, 17, 1, surgeon, 0.0, 3.0, 5.0, 3.0, 2.0, 2.0))
    assert find_G(1, surgeon, 0.0, 4.0, schedule, static, set(), False) == 0.0     # overlaps el -> O_r > 0
    assert find_G(1, surgeon, 0.0, 4.0, schedule, static, set(), True) >= 5.0      # no gap long enough before el
    assert find_G(1, surgeon, 0.0, 1.0, schedule, static, set(), True) == 0.0      # fits before el
    schedule.add(WeekCase("ne", CaseType.NON_ELECTIVE, 17, 1, surgeon, 0.0, 0.0, 2.0, 0.0, 2.0, 2.0))
    assert find_G(1, surgeon, 0.0, 1.0, schedule, static, set(), False) >= 2.0    # placed NE blocks


def test_E14_week_is_settled_at_the_end(loader, static):
    env, events = _run(loader, static, _scenario([_ne_event("ne_end", 3 * 24.0 + 10.0)], []))
    assert env.terminated and env.current_ne is None
    assert env.t_now >= env.t0 + 168.0 - 1e-9
    for c in env.schedule.cases.values():
        if c.baseline_start_hr < env.t0 + 168.0 and c.status == CaseStatus.PENDING:
            assert c.start_planned_hr >= env.t0 + 168.0 - 1e-6, c.case_id    # only spill into next week
    obs = env._observation()
    assert not obs["action_mask"].any() and not obs["row_valid"].any()
