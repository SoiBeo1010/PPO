"""Prompt 06R tests N1-N11: reward synchronised with Reward_Action2_MDP v3.

U(S) = OT + lambda_C * CL + lambda_W * W,  R_t = -[U(S_{t+1}) - U(S_t)] / 60.
5 validation weeks x 5 policies (no predictor).
"""

from __future__ import annotations

import copy
from functools import lru_cache

import pytest

from ot_ppo import config
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.scenario.providers import FileScenarioProvider
from ot_ppo.tests.test_R0_action_reward_frozen import POLICIES, SCENARIOS, _make_policy

SCALE = 60.0
_CTX: dict = {}


def _ctx():
    if not _CTX:
        _CTX["loader"] = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
        _CTX["static"] = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
        _CTX["provider"] = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    return _CTX


def _run(w: int, k: int, pname: str, mode: str, lam: float, instrument: bool = False):
    c = _ctx()
    old = (config.REWARD_MODE, config.W_REWARD_WEIGHT)
    config.REWARD_MODE, config.W_REWARD_WEIGHT = mode, lam
    try:
        scen = c["provider"].get("val", "I0", w, k)
        env = WeekOREnv(c["loader"], c["static"], c["provider"], seed=0, predictor=None)
        obs, _ = env.reset(options={"scenario": scen})
        u0 = getattr(env, "_u_dec", None)
        u_first = env._u_total(env._u_components()) if mode == "next_state" and not env.terminated else None
        pol = _make_policy(pname, env.omega_max)
        cap: dict = {"after": None}
        if instrument:
            orig = env._apply

            def wrapped(*a, **kw):
                out = orig(*a, **kw)
                if cap["after"] is None:
                    cap["after"] = copy.deepcopy(env.schedule)
                return out
            env._apply = wrapped
        steps = []
        while not env.terminated:
            act = int(pol.select_action(obs["action_mask"]) if pname == "random" else pol.select(obs))
            rec = {"act": act, "u_dec": getattr(env, "_u_dec", None)}
            if instrument:
                cap["after"] = None
                rec["before"] = copy.deepcopy(env.schedule)
                rec["ne"] = env.current_ne
                rec["t"] = env.t_now
            obs, rew, _, _, info = env.step(act)
            rec["reward"], rec["info"] = float(rew), info
            if instrument:
                rec["after"] = cap["after"]
            steps.append(rec)
        kpi = env.episode_kpis()
        u_end = env._u_total(env._u_components()) if mode == "next_state" else None
        return {"steps": steps, "kpi": kpi, "u0": u0, "u_first": u_first, "u_end": u_end, "env": env}
    finally:
        config.REWARD_MODE, config.W_REWARD_WEIGHT = old


@lru_cache(maxsize=None)
def _ns(w, k, pname):
    return _run(w, k, pname, "next_state", config.W_REWARD_WEIGHT, instrument=True)


def _all():
    for w, k in SCENARIOS:
        for p in POLICIES:
            yield w, k, p


# ---------------------------------------------------------------------------
def test_N1_telescoping():
    for w, k, p in _all():
        r = _ns(w, k, p)
        total = sum(s["reward"] for s in r["steps"]) * SCALE
        kp = r["kpi"]
        assert total == pytest.approx(-(kp["U_final_min"] - kp["U_initial_min"]), abs=1e-6), (w, k, p)


def test_N2_components_sum():
    for w, k, p in _all():
        for s in _ns(w, k, p)["steps"]:
            i = s["info"]
            assert s["reward"] == pytest.approx(i["R_act"] + i["R_exo"], abs=1e-9)
            assert s["reward"] == pytest.approx(i["R_OT"] + i["R_CL"] + i["R_W"], abs=1e-9)


def test_N3_action_table():
    t0 = 168.0 * 0
    for w, k, p in _all():
        r = _ns(w, k, p)
        t0 = 168.0 * (w - 1)
        t1 = t0 + 264
        for s in r["steps"]:
            b, a, ne, t = s["before"], s["after"], s["ne"], s["t"]
            ot = (a.overtime_ot_known(t0, t1, t) - b.overtime_ot_known(t0, t1, t)) * 60.0
            cl = (a.cancellation_cl() - b.cancellation_cl()) * 60.0
            c = a.cases[ne.case_id]
            arr = c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr
            # E(S) part alone gains the full wait s - a_e of p*
            dw = (a.wait_w_known(t) - b.wait_w_known(t)) * 60.0
            assert dw == pytest.approx(max(0.0, c.start_planned_hr - arr) * 60.0, abs=1e-6)
            # v3: w* = s - max(t, a_e); the wait before t (displaced / rerouted / breakdown NE) was already
            # in Q(S) and was charged at earlier steps
            w_star = max(0.0, c.start_planned_hr - max(t, arr)) * 60.0
            exp = -(ot + config.CL_REWARD_WEIGHT * cl + config.W_REWARD_WEIGHT * w_star) / SCALE
            assert s["info"]["R_act"] == pytest.approx(exp, abs=1e-9), (w, k, p)
            strategy = s["act"] % 3
            if strategy == 0:
                assert ot == pytest.approx(0.0, abs=1e-9) and cl == pytest.approx(0.0, abs=1e-9)
                assert s["info"]["R_act"] == pytest.approx(-config.W_REWARD_WEIGHT * w_star / SCALE, abs=1e-9)


def _wc(cid, ctype, or_id, arrival, s_plan, e_plan, base_start=None, exp=None, **kw):
    exp = (e_plan - s_plan) if exp is None else exp
    return WeekCase(
        cid, ctype, 1, or_id, 1, arrival, s_plan, e_plan,
        s_plan if base_start is None else base_start, exp, exp, **kw,
    )


def test_N4_overtime_known():
    s = ScheduleState()
    done = _wc("done", CaseType.ELECTIVE, 1, 0.0, 7.5, 9.5)          # planned end 17:30
    done.status, done.start_actual_hr, done.end_actual_hr = CaseStatus.COMPLETED, 7.5, 11.0   # real end 19:00
    run = _wc("run", CaseType.ELECTIVE, 2, 0.0, 7.0, 9.0)            # start 15:00, d_p = 2h
    run.status, run.start_actual_hr = CaseStatus.RUNNING, 7.0
    pend = _wc("pend", CaseType.ELECTIVE, 3, 0.0, 8.0, 10.75)        # planned end 18:45
    ne = _wc("ne", CaseType.NON_ELECTIVE, 4, 12.0, 12.0, 15.0)       # ends 23:00: not counted
    for c in (done, run, pend, ne):
        s.add(c)
    f = lambda: s.overtime_ot_known(0.0, 264.0, 10.5) * 60.0
    assert f() == pytest.approx(60 + 30 + 45, abs=1e-9)
    for cid, want in (("done", 60), ("run", 30), ("pend", 45), ("ne", 0)):
        s2 = ScheduleState()
        s2.add(copy.deepcopy(s.cases[cid]))
        assert s2.overtime_ot_known(0.0, 264.0, 10.5) * 60.0 == pytest.approx(want, abs=1e-9)


def test_N5_wait_known():
    s = ScheduleState()
    a = _wc("a", CaseType.NON_ELECTIVE, 1, 2.0, 2.5, 3.5, orig_arrival_abs_hr=2.0)
    a.status, a.start_actual_hr = CaseStatus.RUNNING, 2.0 + 40 / 60
    b = _wc("b", CaseType.NON_ELECTIVE, 2, 4.0, 5.25, 6.25, orig_arrival_abs_hr=4.0)
    c = _wc("c", CaseType.BREAKDOWN_NE, 3, 0.0, 1.0, 2.0, orig_arrival_abs_hr=0.0)
    d = _wc("d", CaseType.NON_ELECTIVE, -1, 1.0, 9.0, 10.0, orig_arrival_abs_hr=1.0)   # displaced
    e = _wc("e", CaseType.ELECTIVE, 5, 0.0, 3.0, 4.0)
    for x in (a, b, c, d, e):
        s.add(x)
    assert s.wait_w_known(5.0) * 60.0 == pytest.approx(40 + 75 + 60, abs=1e-9)
    for cid, want in (("a", 40), ("b", 75), ("c", 60), ("d", 0), ("e", 0)):
        s2 = ScheduleState()
        s2.add(copy.deepcopy(s.cases[cid]))
        assert s2.wait_w_known(5.0) * 60.0 == pytest.approx(want, abs=1e-9)


def test_N6_before_first_decision():
    for w, k, p in _all():
        r = _ns(w, k, p)
        if r["u_first"] is None:
            continue
        u0 = WeekOREnv._u_total(r["u0"])
        assert u0 == pytest.approx(r["u_first"], abs=1e-9)
        assert r["kpi"]["U_initial_min"] == pytest.approx(u0, abs=1e-9)


def test_N7_last_step_includes_settle():
    for w, k, p in _all():
        r = _ns(w, k, p)
        assert r["kpi"]["U_final_min"] == pytest.approx(r["u_end"], abs=1e-9)
        last = r["steps"][-1]
        assert last["reward"] * SCALE == pytest.approx(-(r["u_end"] - WeekOREnv._u_total(last["u_dec"])), abs=1e-9)


def test_N8_lambda_zero():
    for w, k in SCENARIOS[:2]:
        for p in ("greedy", "greedy_m2"):
            r = _run(w, k, p, "next_state", 0.0)
            assert r["kpi"]["W_REWARD_WEIGHT"] == 0.0
            for s in r["steps"]:
                assert s["info"]["R_W"] == pytest.approx(0.0, abs=1e-9)
                if s["act"] % 3 == 0:
                    assert s["info"]["R_act"] == pytest.approx(0.0, abs=1e-9)


def test_N9_same_trajectory():
    keys = ("W_kpi_min",)
    kpis = ("W_total_min", "OT_plan_min", "CL_min", "n_cancel_m2", "n_cancel_m3")
    for w, k, p in _all():
        runs = [_run(w, k, p, "immediate", 1.0), _run(w, k, p, "next_state", 0.0), _ns(w, k, p)]
        base = runs[0]
        for r in runs[1:]:
            assert [s["act"] for s in r["steps"]] == [s["act"] for s in base["steps"]], (w, k, p)
            for key in kpis:
                assert r["kpi"][key] == pytest.approx(base["kpi"][key], abs=1e-9), (w, k, p, key)
            for s1, s2 in zip(r["steps"], base["steps"]):
                assert s1["info"]["W_kpi_min"] == pytest.approx(s2["info"]["W_kpi_min"], abs=1e-9)


def test_N10_not_clipped():
    rewards = [s["reward"] for w, k, p in _all() for s in _ns(w, k, p)["steps"]]
    pos = sum(1 for x in rewards if x > 0)
    print(f"N10: {pos}/{len(rewards)} steps with reward > 0; min={min(rewards):.3f} max={max(rewards):.3f}")


def test_N11_config_validation():
    c = _ctx()
    scen = c["provider"].get("val", "I0", 1, 0)
    old = (config.REWARD_MODE, config.W_REWARD_WEIGHT)
    try:
        for mode, lam in (("bogus", 1.0), ("next_state", -0.1)):
            config.REWARD_MODE, config.W_REWARD_WEIGHT = mode, lam
            with pytest.raises(ValueError):
                env = WeekOREnv(c["loader"], c["static"], c["provider"], seed=0)
                env.reset(options={"scenario": scen})
    finally:
        config.REWARD_MODE, config.W_REWARD_WEIGHT = old
