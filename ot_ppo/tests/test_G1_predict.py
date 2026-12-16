"""Prompt 05-06 tests: tau_s, P_het, dP_het, GP block and anti-leak checks (spec Step 4-5).

Plain asserts and no pytest fixtures, so the functions can also be called directly.
"""

from __future__ import annotations

import dataclasses
import math
import random
import tempfile
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ot_ppo import config
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.tuple_search import find_G
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.greedy_policy import GreedyEarliestPolicy
from ot_ppo.predict import Predictor
from ot_ppo.predict import tuple_table as tt
from ot_ppo.predict.gp_model import GP_FEATURES, GPTauModel
from ot_ppo.predict.predictor import BLOCK_SIZE, ROW_EXTRA
from ot_ppo.predict.resource_index import ResourceIndex, fast_find_G
from ot_ppo.predict.tau_actual import compute_tau_actual
from ot_ppo.scenario.providers import FileScenarioProvider

PRED_DIR = Path(__file__).resolve().parents[1] / "predict"


@lru_cache(maxsize=1)
def _inputs():
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    scenario = next(iter(provider.iter_split("val")))
    return loader, static, ne_params, provider, scenario


def _env(predictor=None):
    loader, static, _ne, provider, scenario = _inputs()
    env = WeekOREnv(loader, static, provider, predictor=predictor)
    obs, _ = env.reset(options={"scenario": scenario})
    return env, obs


def _advance(env, obs, n):
    pol = GreedyEarliestPolicy(env.omega_max)
    for _ in range(n):
        if env.terminated:
            break
        obs, *_ = env.step(pol.select(obs))
    return obs


# --------------------------------------------------------------------------
def test_g1_formulas_match_spec_examples():
    # Spec 4.1 example 1 and 4.1b: lambda_17 = 0.214, tau = 1.5 h -> 27.5 %; tau = 2 h -> 34.8 %
    assert abs(tt.p_het(0.214, 1.5) - 0.275) < 0.001
    assert abs(tt.p_het(0.214, 0.25) - 0.052) < 0.001
    assert abs(tt.p_het(0.214, 2.0) - 0.348) < 0.001
    # P_het2 for tau2 = 2 h -> 6.9 % ; and the case where P_het2 > P_het1 (tau1 = 0.25, tau2 = 6)
    assert abs(tt.p_het_two(0.214, 2.0) - 0.069) < 0.001
    assert tt.p_het_two(0.214, 6.0) > tt.p_het(0.214, 0.25)
    # P_fit: gap 2.4 h, mu 0.48, sigma 0.646 -> about 67 %  (spec 4.1b)
    assert abs(tt.p_fit(2.4, 0.48, 0.646, 0.25) - 0.67) < 0.02
    assert tt.p_fit(0.25, 0.48, 0.646, 0.25) == 0.0
    assert tt.p_fit(config.LOOKAHEAD_HR, 0.48, 0.646, 0.25) == 1.0


def test_g1_fast_find_G_equals_find_G():
    env, obs = _env()
    _, static, *_ = _inputs()
    rng = random.Random(7)
    checked = 0
    for _ in range(4):
        t = env.t_now
        idx = ResourceIndex.from_schedule(env.schedule, t)
        by_day = {int(t // 24): set(env.public_breakdowns)}
        for _ in range(25):
            s = rng.randint(1, 27)
            ors = [r for r in range(1, 22) if static.or_equipped(s, r) or r in (9, 21)]
            sg = static.qualified_surgeons(s)
            if not sg:
                continue
            r, h, d = rng.choice(ors), rng.choice(sg), rng.uniform(0.5, 4.0)
            # fast_find_G is the gap-aware search used for tau/P_het (spec 4.1: require_gap = True)
            a = find_G(r, h, t, d, env.schedule, static, env.public_breakdowns, True)
            b = fast_find_G(idx, r, h, t, d, static, by_day)
            assert (a is None) == (b is None)
            if a is not None:
                assert abs(a - b) < 1e-9
            checked += 1
        obs = _advance(env, obs, 2)
    assert checked > 50


def test_g1_tau_consistency():
    """Ttau2 (tau >= max(room, surgeon)); P_safe >= P1; every tuple has room for the virtual case."""
    _, static, ne_params, _p, _s = _inputs()
    pred = Predictor(static, ne_params, mode="plan")
    env, obs = _env(pred)
    for _ in range(3):
        res = env._predict_result
        # 18 specialties have lambda_s > 0 and Mu/Sigma in ne_params.json (K3: specialties 1, 4, 19 dropped)
        assert res is not None and len(res.summaries) >= 15
        for s, sm in res.summaries.items():
            assert sm.tau_plan + 1e-9 >= max(sm.tau_room, sm.tau_surg)
            assert sm.p_safe + 1e-12 >= sm.p1
            assert sm.tau_safe + 1e-9 >= sm.tau_plan
            assert 0.0 <= sm.p1 <= 1.0 and 0.0 <= sm.p2 <= 1.0
            tb = res.tables[s]
            if len(tb.G):
                assert abs(sm.tau_plan - (tb.G.min() - res.t)) < 1e-9
        obs = _advance(env, obs, 3)


def _cascade_pending(schedule, t):
    """Chain pending cases per OR / surgeon (what spec 3.2 asks the DES to do).

    NOTE: the current ``WeekDES.propagate_delay`` pushes delayed cases to the same time but does not
    chain them, so the live schedule can hold overlapping pending cases (see report). This helper
    makes the test schedule overlap-free so that "true tau == plan tau" (Ttau3) is well defined.
    """
    free_or, free_sg = {}, {}
    for c in schedule.all_cases():
        if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
            end = max(t, c.start_actual_hr + c.expected_block_hr)
            free_or[c.or_id] = max(free_or.get(c.or_id, t), end)
            free_sg[c.surgeon_id] = max(free_sg.get(c.surgeon_id, t), end)
    pending = [c for c in schedule.pending_cases() if c.or_id >= 0 or c.surgeon_id >= 0]
    for c in sorted(pending, key=lambda x: (x.start_planned_hr, x.case_id)):
        start = max(t, c.start_planned_hr, c.baseline_start_hr if c.case_type.value == "ELECTIVE" else t,
                    free_or.get(c.or_id, t), free_sg.get(c.surgeon_id, t))
        c.start_planned_hr = start
        c.end_planned_hr = start + c.expected_block_hr
        free_or[c.or_id] = c.end_planned_hr
        free_sg[c.surgeon_id] = c.end_planned_hr


def test_g1_tau_actual_equals_plan_without_noise():
    """Ttau3: actual durations = expected, no breakdowns, overlap-free plan -> true tau == plan tau."""
    _, static, ne_params, _p, _s = _inputs()
    pred = Predictor(static, ne_params, mode="plan")
    env, obs = _env(pred)
    obs = _advance(env, obs, 3)
    _cascade_pending(env.schedule, env.t_now)
    for c in env.schedule.all_cases():
        c.actual_block_hr = c.expected_block_hr
    res = pred.compute(env.schedule, env.t_now, env.public_breakdowns)
    real = compute_tau_actual(env.schedule, env.t_now, {int(env.t_now // 24): set(env.public_breakdowns)},
                              static, ne_params)
    assert real
    for s, tau in real.items():
        assert abs(tau - res.summaries[s].tau_plan) < 1e-6, (s, tau, res.summaries[s].tau_plan)


def test_g1_predictor_ignores_actual_durations():
    """The predict block may only depend on public information."""
    _, static, ne_params, _p, _s = _inputs()
    pred = Predictor(static, ne_params, mode="plan")
    env, obs = _env(pred)
    obs = _advance(env, obs, 3)
    before = pred.block(pred.compute(env.schedule, env.t_now, env.public_breakdowns))
    for c in env.schedule.all_cases():
        if c.status in (CaseStatus.PENDING, CaseStatus.RUNNING):
            c.actual_block_hr = c.actual_block_hr * 1.3 + 0.1
    after = pred.block(pred.compute(env.schedule, env.t_now, env.public_breakdowns))
    assert np.array_equal(before, after)


def test_g1_no_leak_in_source():
    """actual durations / tau_actual may not appear in anything that builds an observation."""
    for name in ("predictor.py", "tuple_table.py", "resource_index.py", "gp_model.py", "__init__.py"):
        text = (PRED_DIR / name).read_text(encoding="utf-8")
        for token in ("actual_block_hr", "elective_actual", "block_actual_hr", "import tau_actual",
                      "compute_tau_actual", "scenario_breakdowns_by_day"):
            code_lines = [ln for ln in text.splitlines() if token in ln and not ln.lstrip().startswith(("#", '"""'))]
            # docstrings may mention tau_actual; only real code lines matter
            code_lines = [ln for ln in code_lines if "``" not in ln and "tau_actual``" not in ln]
            assert not code_lines, f"{name} uses {token}: {code_lines}"
    env_dir = Path(__file__).resolve().parents[1] / "env"
    for name in ("observation.py", "week_env.py"):
        assert "tau_actual" not in (env_dir / name).read_text(encoding="utf-8")


def test_g1_delta_p_matches_bruteforce():
    """dP_het (fast path) == rebuilding every specialty table with the case inserted."""
    _, static, ne_params, _p, _s = _inputs()
    pred = Predictor(static, ne_params, mode="plan")
    env, obs = _env(pred)
    for _ in range(3):
        if env.terminated:
            break
        res = env._predict_result
        infos = env.current_infos
        ne = env.current_ne
        if ne is None or not infos:
            obs = _advance(env, obs, 1)
            continue
        rng = random.Random(len(infos))
        picks = rng.sample(infos, min(6, len(infos))) + sorted(infos, key=lambda i: i.G)[:2]
        cand = [(i.or_id, i.surgeon_id, i.G, i.C) for i in picks]
        fast = tt.delta_p_het(res.tables, res.index, res.t, static, res.breakdowns_by_day, cand)
        for (r, h, g, c) in cand:
            idx2 = res.index.with_extra(r, h, g, c)
            brute = 0.0
            for s, tb in res.tables.items():
                tb2 = tt.build_specialty_table(s, res.t, idx2, static, ne_params, res.breakdowns_by_day)
                if tb2 is None or len(tb.G) == 0:
                    continue
                tau_new = float(tb2.G.min() - res.t) if len(tb2.G) else config.LOOKAHEAD_HR
                brute += tt.p_het(tb.lam, tau_new) - tt.p_het(tb.lam, float(tb.G.min() - res.t))
            assert abs(fast[(r, h)] - brute) < 1e-9, ((r, h), fast[(r, h)], brute)
            assert fast[(r, h)] >= -1e-9
        obs = _advance(env, obs, 2)


def test_g1_env_with_predictor_shapes():
    _, static, ne_params, _p, _s = _inputs()
    env, obs = _env(Predictor(static, ne_params, mode="plan"))
    assert obs["rows"].shape == (588, config.F_ROW + ROW_EXTRA)
    assert obs["disruption"].shape == (config.D_BASE + BLOCK_SIZE,)
    assert env.observation_space["rows"].shape == obs["rows"].shape
    valid = obs["row_valid"].astype(bool)
    assert np.isfinite(obs["rows"]).all() and np.isfinite(obs["disruption"]).all()
    if valid.any():
        pfit = obs["rows"][valid, config.F_ROW + 1]
        assert (pfit >= 0).all() and (pfit <= 1).all()
    # Default environment is unchanged (Prompt 03 contract)
    env0, obs0 = _env(None)
    assert obs0["rows"].shape == (588, config.F_ROW) and obs0["disruption"].shape == (config.D_BASE,)


def test_g1_gp_mode_block_and_intervals():
    """Train a tiny GP on synthetic data, load it through Predictor(mode='gp')."""
    import joblib
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 6, size=(80, len(GP_FEATURES)))
    y = np.log1p(np.abs(X[:, 0] + 0.2 * rng.normal(size=80)))
    scaler = StandardScaler().fit(X)
    gp = GaussianProcessRegressor(
        ConstantKernel() * RBF(np.ones(len(GP_FEATURES))) + WhiteKernel(), normalize_y=True, random_state=0
    ).fit(scaler.transform(X), y)
    _, static, ne_params, _p, _s = _inputs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gp_tau.joblib"
        joblib.dump({"gp": gp, "scaler": scaler, "feats": GP_FEATURES}, path)
        model = GPTauModel.load(path)
        sd, lo, mid, hi = model.predict_tau(X[:27])
        assert (lo <= mid + 1e-12).all() and (mid <= hi + 1e-12).all() and (sd > 0).all()
        pred = Predictor(static, ne_params, mode="gp", gp_path=path)
        env, obs = _env(pred)
        res = env._predict_result
        for s, sm in res.summaries.items():
            if sm.tau_plan <= 0:
                assert res.p_low[s] == res.p_mid[s] == res.p_high[s] == 0.0
            else:
                assert res.p_low[s] <= res.p_mid[s] + 1e-12 <= res.p_high[s] + 2e-12
        assert obs["disruption"].shape == (config.D_BASE + BLOCK_SIZE,)


def test_g1_gp_missing_file_is_a_clear_error():
    _, static, ne_params, _p, _s = _inputs()
    try:
        Predictor(static, ne_params, mode="gp", gp_path=Path("does_not_exist.joblib"))
    except FileNotFoundError as exc:
        assert "collect_gp_data" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")


# --------------------------------------------------------------------------
# Prompt 05R3 Part C: Ttau1, Ttau4, Ttau5, Ttau6 constructed on ScheduleState
# --------------------------------------------------------------------------
def _block_case(cid: str, r: int, h: int, start: float, end: float, ctype=CaseType.NON_ELECTIVE) -> WeekCase:
    return WeekCase(
        cid, ctype, 17, r, h, start, start, end, start, end - start, end - start,
        status=CaseStatus.PENDING,
    )


def test_g1_Ttau1_example1_schedule():
    """Ttau1 (v8 4.4 Example 1): Specialty 17 at Tuesday 10:00 (t = 26.0).
    OR 3 busy -> 10:15 (26.25), OR 4 -> 11:00 (27.0), OR 9 -> 12:00 (28.0), OR 21 -> 12:30 (28.5),
    all other equipped ORs -> 13:30 (29.5).
    Surgeons 1 and 12 (both on Tuesday morning shift, Avail_Morn(1, h) == True) free at 11:30 (27.5)
    and 12:00 (28.0) respectively; all other qualified surgeons of spec 17 busy until 13:30 (29.5).
    """
    _, static, ne_params, _p, _s = _inputs()
    sched = ScheduleState()
    t = 26.0  # Tuesday (day=1) 10:00
    # OR blockers (surgeon_id=-1 so they block only the OR)
    or_ends = {3: 26.25, 4: 27.0, 9: 28.0, 21: 28.5}
    for r in range(1, 22):
        if static.or_equipped(17, r) or r in (9, 21):
            end = or_ends.get(r, 29.5)
            sched.add(_block_case(f"blk_or_{r}", r, -1, 25.0, end))
    # Surgeon blockers (or_id=-1 so they block only the surgeon)
    sg_ends = {1: 27.5, 12: 28.0}
    for h in static.qualified_surgeons(17):
        end = sg_ends.get(h, 29.5)
        sched.add(_block_case(f"blk_sg_{h}", -1, h, 25.0, end))

    pred = Predictor(static, ne_params, mode="plan")
    res = pred.compute(sched, t, set())
    sm = res.summaries[17]
    assert abs(sm.tau_room - 0.25) < 1e-6, sm.tau_room
    assert abs(sm.tau_surg - 1.5) < 1e-6, sm.tau_surg
    assert abs(sm.tau_plan - 1.5) < 1e-6, sm.tau_plan
    assert abs(sm.p1 - 0.275) < 0.001, sm.p1


def test_g1_Ttau4_sunday_night_regular_or():
    """Ttau4: t = Sunday week 1 22:00 (t = 158.0). OR 21 is busy until Monday 14:00 (t = 174.0).
    Regular ORs of specialty 17 are free from Monday 08:00 (t = 168.0) and surgeon 1 qualifies and
    works Monday morning shift (Avail_Morn(0, 1) == True). Thus G = 168.0 on regular OR -> tau_17 = 10.0.
    """
    _, static, ne_params, _p, _s = _inputs()
    sched = ScheduleState()
    t = 158.0  # day 6 (Sunday), 22:00 = 24*6 + 14
    sched.add(_block_case("blk_or21", 21, -1, 157.0, 174.0))
    pred = Predictor(static, ne_params, mode="plan")
    res = pred.compute(sched, t, set())
    sm = res.summaries[17]
    assert abs(sm.tau_plan - 10.0) < 1e-6, sm.tau_plan
    assert sm.tau_plan != 0.0 and sm.tau_plan < 16.0


def test_g1_Ttau5_all_surgeons_busy():
    """Ttau5: Specialty 17 at Tuesday 08:00 (t = 24.0). All qualified surgeons busy until t + 2.5 (26.5),
    while regular ORs are free immediately -> tau_room = 0, tau_surg = 2.5, tau_17 >= 2.5."""
    _, static, ne_params, _p, _s = _inputs()
    sched = ScheduleState()
    t = 24.0
    for h in static.qualified_surgeons(17):
        sched.add(_block_case(f"blk_sg_{h}", -1, h, t, t + 2.5))
    pred = Predictor(static, ne_params, mode="plan")
    res = pred.compute(sched, t, set())
    sm = res.summaries[17]
    assert abs(sm.tau_room - 0.0) < 1e-6, sm.tau_room
    assert abs(sm.tau_surg - 2.5) < 1e-6, sm.tau_surg
    assert sm.tau_plan >= 2.5 - 1e-9, sm.tau_plan


def test_g1_Ttau6_example_4_1b_schedule():
    """Ttau6 (v8 4.1b): Specialty 17 at Tuesday 10:00 (t = 26.0).
    Tuple 1: (OR 3, surgeon 1) -> G = 11:30 (27.5), next case on OR 3 at 13:54 (29.9, gap_after = 2.4 h).
    Tuple 2: (OR 4, surgeon 12) -> G = 12:00 (28.0), free >= 5 h. Both surgeons on Tuesday morning shift.
    All other ORs/surgeons of spec 17 busy until >= 15:00 (31.0).
    """
    _, static, ne_params, _p, _s = _inputs()
    sched = ScheduleState()
    t = 26.0
    for r in range(1, 22):
        if not (static.or_equipped(17, r) or r in (9, 21)):
            continue
        if r == 3:
            sched.add(_block_case("or3_pre", 3, -1, 25.0, 27.5))
            sched.add(_block_case("or3_next", 3, -1, 29.9, 31.0, ctype=CaseType.ELECTIVE))
        elif r == 4:
            sched.add(_block_case("or4_pre", 4, -1, 25.0, 28.0))
        else:
            sched.add(_block_case(f"or_{r}_pre", r, -1, 25.0, 31.0))
    for h in static.qualified_surgeons(17):
        if h == 1:
            sched.add(_block_case("sg1_pre", -1, 1, 25.0, 27.5))
        elif h == 12:
            sched.add(_block_case("sg12_pre", -1, 12, 25.0, 28.0))
        else:
            sched.add(_block_case(f"sg_{h}_pre", -1, h, 25.0, 31.0))

    pred = Predictor(static, ne_params, mode="plan")
    res = pred.compute(sched, t, set())
    sm = res.summaries[17]
    tb = res.tables[17]
    assert abs(sm.p1 - 0.275) < 0.001, sm.p1
    assert abs(sm.p_safe - 0.348) < 0.001, sm.p_safe
    assert abs(sm.p2 - 0.069) < 0.001, sm.p2
    for r_id, h_id, g_val in zip(tb.or_ids, tb.surgeon_ids, tb.G):
        gap = tt._gap_after(res.index, int(r_id), int(h_id), float(g_val), tb.d_bar)
        assert gap >= tb.d_bar - 1e-9, (r_id, h_id, g_val, gap, tb.d_bar)


# --------------------------------------------------------------------------
# Prompt 05R3 Part D3: G2, G3, G4, G5
# --------------------------------------------------------------------------
def test_g2_gp_predict_27_under_10ms():
    """G2: Predictor(mode='gp') predicts 27 specialties on a real val state in < 10 ms mean (200 calls)."""
    import time

    _, static, ne_params, _p, _s = _inputs()
    pred = Predictor(static, ne_params, mode="gp")
    env, _ = _env(pred)
    res = env._predict_result
    assert res is not None and len(res.summaries) >= 15
    rows_feat = [
        [getattr(res.summaries[s], f) for f in GP_FEATURES]
        if s in res.summaries else [0.0] * len(GP_FEATURES)
        for s in range(1, 28)
    ]
    X27 = np.asarray(rows_feat, dtype=float)
    assert X27.shape == (27, len(GP_FEATURES))
    # warm up
    pred.gp.predict_tau(X27)
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        pred.gp.predict_tau(X27)
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    assert mean_ms < 10.0, f"GP predict 27 mean {mean_ms:.3f} ms >= 10.0 ms"


def test_g3_gp_csv_schema_and_counts():
    """G3: gp_train.csv and gp_val.csv each have 1,000 rows and exact 6 columns (5 GP features + tau_real) (no ID/moment columns)."""
    import pandas as pd

    expected_cols = GP_FEATURES + ["tau_real"]
    assert len(expected_cols) == 6
    gp_dir = config.DATA_PROCESSED_DIR / "gp"
    for name in ("gp_train.csv", "gp_val.csv"):
        df = pd.read_csv(gp_dir / name)
        assert list(df.columns) == expected_cols, (name, list(df.columns))
        assert len(df) == 1000, (name, len(df))
        assert df.notna().all().all(), name


def test_g4_predictor_compute_does_not_mutate_schedule():
    """G4: predictor.compute in 08:00, before, and after modes leaves schedule completely unchanged."""
    _, static, ne_params, _p, _s = _inputs()
    pred = Predictor(static, ne_params, mode="gp")
    env, _ = _env(None)
    _advance(env, env._observation(), 2)
    snap_before = {
        cid: (c.start_planned_hr, c.end_planned_hr, c.status)
        for cid, c in env.schedule.cases.items()
    }
    day = int(env.t_now // 24)
    pred.compute(env.schedule, 24.0 * day, env.public_breakdowns, "08:00")
    pred.compute(env.schedule, env.t_now, env.public_breakdowns, "before")
    pred.compute(env.schedule, env.t_now, env.public_breakdowns, "after")
    snap_after = {
        cid: (c.start_planned_hr, c.end_planned_hr, c.status)
        for cid, c in env.schedule.cases.items()
    }
    assert snap_before == snap_after


def test_g5_predict_row_features_respect_wait_tol():
    """G5: changing WAIT_TOL_HR keeps predict extra columns only on rows valid after window filtering."""
    _, static, ne_params, _p, scenario = _inputs()
    loader, *_ = _inputs()
    provider = _inputs()[3]
    pred = Predictor(static, ne_params, mode="gp")
    saved = config.WAIT_TOL_HR
    try:
        config.WAIT_TOL_HR = 0.5
        env_tight = WeekOREnv(loader, static, provider, seed=1, predictor=pred)
        obs_tight, _ = env_tight.reset(options={"scenario": scenario})

        config.WAIT_TOL_HR = None
        env_wide = WeekOREnv(loader, static, provider, seed=1, predictor=pred)
        obs_wide, _ = env_wide.reset(options={"scenario": scenario})

        v_tight = obs_tight["row_valid"].astype(bool)
        v_wide = obs_wide["row_valid"].astype(bool)
        assert v_tight.sum() <= v_wide.sum()
        extra_tight = obs_tight["rows"][:, config.F_ROW:]
        extra_wide = obs_wide["rows"][:, config.F_ROW:]
        # Filtered-out rows have zero predict columns
        assert np.all(extra_tight[~v_tight] == 0.0)
        assert np.all(extra_wide[~v_wide] == 0.0)
        # Rows remaining valid under tight window match the wide window values
        assert np.allclose(extra_tight[v_tight], extra_wide[v_tight], atol=1e-6)
    finally:
        config.WAIT_TOL_HR = saved
