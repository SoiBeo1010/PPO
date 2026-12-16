"""Prompt 08A tests: after-hours NE placement restricted to OR 9 / OR 21 and late-NE rerouting."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

import numpy as np
import pytest

from ot_ppo import config
from ot_ppo.env.des_week import WeekDES
from ot_ppo.env.or_hours import ne_or_start_rule
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.tuple_search import enumerate_tuple_info, find_G
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.predict.resource_index import ResourceIndex, fast_find_G
from ot_ppo.scenario.providers import FileScenarioProvider
from ot_ppo.scenario.schema import NEEvent, WeekScenario


@lru_cache(maxsize=1)
def _inputs():
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    return loader, static, provider


def _full_day_mon_tue_surgeon(static: StaticParams, specialty: int) -> int:
    for h in static.qualified_surgeons(specialty):
        if (
            static.surgeon_avail_morn(0, h)
            and static.surgeon_avail_aft(0, h)
            and static.surgeon_avail_morn(1, h)
            and static.surgeon_avail_aft(1, h)
        ):
            return h
    raise AssertionError(f"No surgeon on duty Mon+Tue full day for specialty {specialty}")


def _regular_or_for(static: StaticParams, specialty: int) -> int:
    for r in range(1, 22):
        if r not in config.RESERVED_ORS and static.or_equipped(specialty, r):
            return r
    raise AssertionError(f"No equipped regular OR for specialty {specialty}")


# ---------------------------------------------------------------------------
# 1. Unit tests for ne_or_start_rule / find_G (regular OR vs OR 9 / OR 21)
# ---------------------------------------------------------------------------
def test_regular_or_after_hours_and_closing():
    _, static, _ = _inputs()
    spec = 17
    or_reg = _regular_or_for(static, spec)
    h = _full_day_mon_tue_surgeon(static, spec)
    sched = ScheduleState()

    # Monday after-hours: 18:00, 23:00, 03:00 (tau=19), 07:59 -> next day 08:00 (24.0)
    for t in (10.0, 15.0, 19.0, 23.0 + 59.0 / 60.0):
        g = find_G(or_reg, h, t, 1.0, sched, static, set(), False)
        assert g == pytest.approx(24.0, abs=1e-9), f"t={t} got G={g}"

    # 17:00 with d_bar=2 -> cannot finish by 18:00 -> next day 08:00 (24.0)
    assert find_G(or_reg, h, 9.0, 2.0, sched, static, set(), False) == pytest.approx(24.0, abs=1e-9)

    # 16:00 with d_bar=2 -> finishes exactly at 18:00 -> G = 16:00 (8.0)
    assert find_G(or_reg, h, 8.0, 2.0, sched, static, set(), False) == pytest.approx(8.0, abs=1e-9)

    # d_bar = 10.5 -> never fits in a 10h regular day -> None
    assert find_G(or_reg, h, 0.0, 10.5, sched, static, set(), False) is None
    assert math.isinf(ne_or_start_rule(or_reg, 0.0, 10.5))


def test_reserved_or9_and_or21_and_sunday():
    _, static, _ = _inputs()
    spec = 17
    h = static.qualified_surgeons(spec)[0]
    sched = ScheduleState()

    # OR 9, Monday 20:00 (tau=12.0), free -> G = 20:00 (12.0)
    assert find_G(9, h, 12.0, 2.0, sched, static, set(), False) == pytest.approx(12.0, abs=1e-9)

    # OR 9, Sunday (day 6) at any hour -> pushed to Monday (day 7, G >= 168.0)
    for tau in (0.0, 5.0, 12.0, 23.0):
        g = find_G(9, h, 24.0 * 6 + tau, 1.0, sched, static, set(), False)
        assert g is not None and g >= 24.0 * 7 - 1e-9

    # OR 21, Sunday 03:00 (day 6, tau=19.0) -> G = Sunday 03:00
    t_sun = 24.0 * 6 + 19.0
    assert find_G(21, h, t_sun, 1.5, sched, static, set(), False) == pytest.approx(t_sun, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. fast_find_G == find_G on >= 500 random states (including after-hours)
# ---------------------------------------------------------------------------
def test_fast_find_G_matches_find_G_500_samples():
    loader, static, provider = _inputs()
    rng = random.Random(202608)
    pol = OpenSchedulingPolicy(588)
    checked = 0
    scenarios = list(provider.iter_split("val"))[:10]

    for scen in scenarios:
        env = WeekOREnv(loader, static, provider, seed=0)
        obs, _ = env.reset(options={"scenario": scen})
        step_idx = 0
        while not env.terminated and checked < 600:
            t = env.t_now
            tau = t - 24.0 * math.floor(t / 24.0)
            # Sample more heavily on after-hours or every 3rd step to guarantee both daytime and after-hours coverage
            if tau >= 10.0 or step_idx % 3 == 0:
                idx = ResourceIndex.from_schedule(env.schedule, t)
                by_day = {int(t // 24): set(env.public_breakdowns)}
                for _ in range(15):
                    s = rng.randint(1, 27)
                    ors = [r for r in range(1, 22) if static.or_equipped(s, r) or r in config.RESERVED_ORS]
                    sg = static.qualified_surgeons(s)
                    if not sg:
                        continue
                    r = rng.choice(ors)
                    h = rng.choice(sg)
                    d = rng.uniform(0.5, 11.0) if rng.random() < 0.1 else rng.uniform(0.5, 4.0)
                    a = find_G(r, h, t, d, env.schedule, static, env.public_breakdowns, True)
                    b = fast_find_G(idx, r, h, t, d, static, by_day)
                    assert (a is None) == (b is None), f"r={r} h={h} t={t} d={d}: {a} vs {b}"
                    if a is not None:
                        assert abs(a - b) < 1e-9, f"r={r} h={h} t={t} d={d}: {a} vs {b}"
                    checked += 1
            obs, *_ = env.step(pol.select(obs))
            step_idx += 1
        if checked >= 600:
            break
    assert checked >= 500


# ---------------------------------------------------------------------------
# 3. 10 val weeks: 0 placement violations & mask invariants when tau >= 10
# ---------------------------------------------------------------------------
def test_10_val_weeks_no_regular_after_hours_and_mask_invariant():
    loader, static, provider = _inputs()
    scenarios = list(provider.iter_split("val"))[:10]
    pol = OpenSchedulingPolicy(588)
    checked_after_hours_dps = 0

    for idx, scen in enumerate(scenarios):
        env = WeekOREnv(loader, static, provider, seed=5000 + idx)
        obs, _ = env.reset(options={"scenario": scen})
        while not env.terminated:
            t = env.t_now
            day_t = int(math.floor(t / 24.0))
            tau_t = t - 24.0 * day_t
            if tau_t >= 10.0 - 1e-9:
                checked_after_hours_dps += 1
                mask = obs["action_mask"]
                for info in env.current_infos:
                    r_base = info.row_idx * 3
                    if mask[r_base] or mask[r_base + 1] or mask[r_base + 2]:
                        assert (info.or_id in config.RESERVED_ORS) or (info.G >= 24.0 * (day_t + 1) - 1e-9)
            obs, *_ = env.step(pol.select(obs))

        for c in env.schedule.cases.values():
            if c.case_type not in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE) or c.status == CaseStatus.CANCELLED:
                continue
            g = c.placed_start_hr if c.placed_start_hr is not None else c.start_planned_hr
            day_g = int(math.floor(g / 24.0))
            dow_g = day_g % 7
            tau_g = g - 24.0 * day_g
            if dow_g == 6:
                assert c.or_id == 21
            if c.or_id not in config.RESERVED_ORS:
                assert dow_g != 6
                assert 0.0 - 1e-9 <= tau_g < 10.0 - 1e-9
                assert g + c.expected_block_hr <= 24.0 * day_g + 10.0 + 1e-9

    assert checked_after_hours_dps > 0


# ---------------------------------------------------------------------------
# 4. Synthetic late-NE rerouting & tolerance tests
# ---------------------------------------------------------------------------
@dataclass
class _FakeBaselineCase:
    case_id: str
    day_index: int
    start_time_hr: float
    duration_hr: float
    specialty: int
    or_id: int
    surgeon_id: int
    mu: float
    sigma: float
    setup_hr: float
    cleanup_hr: float
    notice_required_hr: float = 0.0
    urgency_category: int = 3
    days_left_start: float = 360.0


class _StubLoader:
    def __init__(self, cases):
        self._cases = cases

    def get_window_cases(self, t0: float, window_end: float):
        return [c for c in self._cases if t0 <= 24.0 * c.day_index + c.start_time_hr < window_end]


def _make_ne_event(cid: str, time_hr: float, spec: int, exp_dur: float, act_dur: float) -> NEEvent:
    sigma = 0.2
    mu = math.log(max(exp_dur, 0.05)) - 0.5 * sigma * sigma
    return NEEvent(
        case_id=cid,
        time_hr=time_hr,
        specialty=spec,
        mu=mu,
        sigma=sigma,
        duration_expected_hr=exp_dur,
        setup_hr=0.0,
        cleanup_hr=0.0,
        duration_actual_hr=act_dur,
        arrival_abs_hr=time_hr,
        day_index=0,
    )


def _build_late_ne_env(static: StaticParams, el_actual_hr: float, extra_ne_at_11: bool = False):
    spec = 17
    or_reg = 5
    assert static.or_equipped(spec, or_reg)
    surg_ne = _full_day_mon_tue_surgeon(static, spec)
    # Pick a distinct surgeon for the elective on OR 5 so surg_ne is free for OR 9/21
    surg_el = next(h for h in static.qualified_surgeons(spec) if h != surg_ne)
    # Also pick two distinct surgeons to keep OR 9 and OR 21 busy 15:00-20:00 (tau=7..12)
    other_s = [h for h in static.qualified_surgeons(spec) if h not in (surg_ne, surg_el)]
    surg_r9, surg_r21 = other_s[0], other_s[1]

    # Elective on OR 5: 14:00 (tau=6.0) to 16:00 (tau=8.0) expected; actual = el_actual_hr
    el = _FakeBaselineCase(
        case_id="EL_OR5", day_index=0, start_time_hr=6.0, duration_hr=2.0,
        specialty=spec, or_id=or_reg, surgeon_id=surg_el,
        mu=math.log(2.0), sigma=0.0, setup_hr=0.0, cleanup_hr=0.0,
    )
    # Reserve blockers at 15:00 (tau=7.0) with 5h duration -> busy 15:00-20:00 (7.0-12.0)
    ne_b9 = _make_ne_event("NE_BLK9", 7.0, spec, 5.0, 5.0)
    ne_b21 = _make_ne_event("NE_BLK21", 7.001, spec, 5.0, 5.0)
    # Target NE arrives at 16:00 (tau=8.0), expected 1.5h (16:00-17:30)
    ne_target = _make_ne_event("NE_TARGET", 8.0, spec, 1.5, 1.5)
    events = [ne_b9, ne_b21, ne_target]
    if extra_ne_at_11:
        events.append(_make_ne_event("NE_LATER", 11.0, spec, 1.0, 1.0))

    scen = WeekScenario(
        scenario_id="SYN_LATE",
        split="val",
        instance_id="I0",
        week_id=1,
        k=0,
        seed_entropy="0",
        ne_events=tuple(events),
        breakdowns=(),
        elective_actual_block_hr=MappingProxyType({"EL_OR5": el_actual_hr}),
    )
    env = WeekOREnv(_StubLoader([el]), static, None, seed=0)
    obs, _ = env.reset(options={"scenario": scen})
    # Note: ne_b9 -> auto OR 9, ne_b21 -> auto OR 21, so first DP is NE_TARGET at t=8.0!
    assert env.current_ne is not None and env.current_ne.case_id == "NE_TARGET"
    # Choose (or_id=5, surg_ne, m1)
    row_info = next(i for i in env.current_infos if i.or_id == or_reg and i.surgeon_id == surg_ne)
    assert row_info.G == pytest.approx(8.0, abs=1e-9)
    assert row_info.m1_valid
    action = row_info.row_idx * 3 + 0
    return env, obs, action, (surg_r9, surg_r21)


def test_late_ne_within_tolerance_kept_and_w_increases():
    _, static, _ = _inputs()
    # Baseline: elective finishes on time at 16:00 (2.0h) -> NE starts at 16:00 (W = 0)
    env0, _, act0, _ = _build_late_ne_env(static, el_actual_hr=2.0)
    obs0, *_ = env0.step(act0)
    assert env0.terminated
    kpi0 = env0.episode_kpis()
    assert kpi0["n_ne_late_kept"] == 0
    assert kpi0["n_ne_late_rerouted"] == 0
    assert env0.schedule.cases["NE_TARGET"].or_id == 5

    # Delay elective to 18:10 (4h + 10m = 4 + 1/6 h from 14:00) -> 18:10 <= 18:15 -> kept on OR 5
    env1, _, act1, _ = _build_late_ne_env(static, el_actual_hr=4.0 + 10.0 / 60.0)
    obs1, *_ = env1.step(act1)
    assert env1.terminated
    kpi1 = env1.episode_kpis()
    c1 = env1.schedule.cases["NE_TARGET"]
    assert c1.or_id == 5
    assert c1.start_actual_hr == pytest.approx(10.0 + 10.0 / 60.0, abs=1e-9)
    assert kpi1["n_ne_late_kept"] == 1
    assert kpi1["n_ne_regular_started_after_close"] == 1
    assert kpi1["n_ne_late_rerouted"] == 0
    assert kpi1["late_kept_min_total"] == pytest.approx(10.0, abs=1e-6)
    # 16:00 -> 18:10 adds 130 min known wait (wait_w_known uses start_actual_hr) vs 0 min in baseline
    assert kpi1["W_known_final_min"] - kpi0["W_known_final_min"] == pytest.approx(130.0, abs=1e-6)


def test_late_ne_over_tolerance_rerouted_to_pending_queue():
    _, static, _ = _inputs()
    # Elective finishes at 18:40 (4h + 40m = 4 + 2/3 h from 14:00); NE_LATER arrives at 19:00 (11.0).
    env, _, act, _ = _build_late_ne_env(static, el_actual_hr=4.0 + 40.0 / 60.0, extra_ne_at_11=True)
    # Step 1 places NE_TARGET on OR 5 at 16:00; then _process_next_arrival advances DES to 19:00 (11.0).
    # During advance_to(11.0), NE_TARGET is detected late at 18:40 -> removed from OR 5 and placed in pending_queue
    # with reserved_only=True. At 19:00, NE_LATER pops first (OR 9 & 21 are busy until 20:00, so DP!).
    obs, *_ = env.step(act)
    assert not env.terminated
    assert "NE_TARGET" not in env.schedule.cases
    queued = [c for c in env.pending_queue if c.case_id == "NE_TARGET"]
    assert len(queued) == 1
    assert queued[0].reserved_only is True
    assert queued[0].orig_arrival_abs_hr == pytest.approx(8.0, abs=1e-9)

    # Place NE_LATER on a regular OR (or any valid action at t=11.0 -> OR 9/21 at G=12.0)
    valid_later = np.flatnonzero(obs["action_mask"])
    obs, *_ = env.step(int(valid_later[0]))

    # Now NE_TARGET must be the current decision point with reserved_only=True -> mask allows ONLY OR 9 / OR 21
    assert not env.terminated
    assert env.current_ne is not None and env.current_ne.case_id == "NE_TARGET"
    assert env.current_ne.reserved_only is True
    mask = obs["action_mask"]
    valid_rows = [i for i in env.current_infos if mask[i.row_idx * 3] or mask[i.row_idx * 3 + 1] or mask[i.row_idx * 3 + 2]]
    assert len(valid_rows) > 0
    assert all(i.or_id in config.RESERVED_ORS for i in valid_rows)

    obs, *_ = env.step(int(np.flatnonzero(mask)[0]))
    assert env.terminated
    kpi = env.episode_kpis()
    c_final = env.schedule.cases["NE_TARGET"]
    assert c_final.or_id in config.RESERVED_ORS
    assert kpi["n_ne_late_rerouted"] == 1
    assert kpi["n_ne_regular_started_after_close"] == 0
    # W is measured from original arrival (8.0 = 16:00), >= (12.0 - 8.0)*60 = 240 min
    w_target = max(0.0, c_final.start_planned_hr - 8.0) * 60.0
    assert w_target >= 240.0 - 1e-6


def test_late_ne_during_settle_week_uses_forced_reserved():
    _, static, _ = _inputs()
    # No NE_LATER and all remaining days already marked done -> step() immediately settles week via _settle_week_components()
    env, _, act, _ = _build_late_ne_env(static, el_actual_hr=4.0 + 40.0 / 60.0, extra_ne_at_11=False)
    env._breakdown_day_done.update(range(1, 7))
    obs, *_ = env.step(act)
    assert env.terminated
    kpi = env.episode_kpis()
    c_final = env.schedule.cases["NE_TARGET"]
    assert c_final.or_id in config.RESERVED_ORS
    assert c_final.reserved_only is True
    assert env.n_forced == 1
    assert kpi["n_ne_late_rerouted"] == 1
    assert kpi["n_ne_regular_started_after_close"] == 0
    # W uses orig_arrival_abs_hr = 8.0
    assert c_final.orig_arrival_abs_hr == pytest.approx(8.0, abs=1e-9)
    assert kpi["W_known_final_min"] >= (c_final.start_planned_hr - 8.0) * 60.0 - 1e-6


def test_running_ne_never_removed_and_des_skips_unplaced():
    sched = ScheduleState()
    # RUNNING NE on regular OR 5 past 18:15 must never be flagged
    running_ne = WeekCase(
        case_id="NE_RUN", case_type=CaseType.NON_ELECTIVE, specialty=17,
        or_id=5, surgeon_id=1, arrival_abs_hr=8.0,
        start_planned_hr=9.5, end_planned_hr=11.0, baseline_start_hr=8.0,
        expected_block_hr=1.5, actual_block_hr=2.0,
        status=CaseStatus.RUNNING, start_actual_hr=9.5, end_actual_hr=11.5, placed_start_hr=9.5,
    )
    # Unplaced case (or_id = -1) in schedule must never be started by DES
    unplaced_ne = WeekCase(
        case_id="NE_UNPLACED", case_type=CaseType.NON_ELECTIVE, specialty=17,
        or_id=-1, surgeon_id=-1, arrival_abs_hr=8.0,
        start_planned_hr=8.0, end_planned_hr=9.0, baseline_start_hr=8.0,
        expected_block_hr=1.0, actual_block_hr=1.0,
        status=CaseStatus.PENDING,
    )
    sched.add(running_ne)
    sched.add(unplaced_ne)
    des = WeekDES(sched, (), 0.0)
    des.advance_to(12.0)
    assert des.late_ne == []
    assert running_ne.status == CaseStatus.COMPLETED
    assert unplaced_ne.status == CaseStatus.PENDING
    assert unplaced_ne.start_actual_hr is None


# ---------------------------------------------------------------------------
# 5. 20 val weeks: 0 regular-OR NE actual start > 18:00 + NE_LATE_TOL_MIN
# ---------------------------------------------------------------------------
def test_20_val_weeks_zero_regular_actual_start_past_tol():
    loader, static, provider = _inputs()
    scenarios = list(provider.iter_split("val"))[:20]
    pol = OpenSchedulingPolicy(588)
    tol_hr = config.NE_LATE_TOL_MIN / 60.0

    for idx, scen in enumerate(scenarios):
        env = WeekOREnv(loader, static, provider, seed=5000 + idx)
        obs, _ = env.reset(options={"scenario": scen})
        while not env.terminated:
            obs, *_ = env.step(pol.select(obs))
        kpi = env.episode_kpis()
        assert kpi["n_ne_regular_started_after_close"] == kpi["n_ne_late_kept"]
        for c in env.schedule.cases.values():
            if c.case_type not in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE) or c.status == CaseStatus.CANCELLED:
                continue
            if c.or_id not in config.RESERVED_ORS:
                s = c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr
                placed = c.placed_start_hr if c.placed_start_hr is not None else c.start_planned_hr
                day_g = int(math.floor(placed / 24.0))
                s_day = int(math.floor(s / 24.0))
                assert s_day % 7 != 6
                assert s <= 24.0 * day_g + 10.0 + tol_hr + 1e-9
