"""Tests for Prompt 08B: spot windows, spot GP + P_wait simulation, and Predictor(mode='pwait')."""

from __future__ import annotations

import math
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ot_ppo import config
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.greedy_policy import GreedyEarliestPolicy
from ot_ppo.predict import Predictor
from ot_ppo.predict.pwait import (
    PWaitRNG,
    SpecialtySimParams,
    Window,
    build_specialty_params,
    compute_running_info,
    enumerate_windows,
    sample_window_starts,
    simulate_specialty_fast,
    simulate_specialty_reference,
)
from ot_ppo.predict.resource_index import ResourceIndex, get_static_tables
from ot_ppo.scenario.providers import FileScenarioProvider


@lru_cache(maxsize=1)
def _inputs():
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    scenarios = list(provider.iter_split("val"))[:5]
    return loader, static, ne_params, provider, scenarios


def _dummy_params(lam_s: float = 0.214, d_bar_s: float = 1.5) -> SpecialtySimParams:
    return SpecialtySimParams(
        lam_s=lam_s,
        d_bar_s=d_bar_s,
        mu_s=math.log(max(0.1, d_bar_s - 0.25)),
        sigma_s=0.1,
        setup_cleanup=0.25,
        lam_other=0.0,
        other_cdf=np.zeros(0, dtype=np.float64),
        other_mu=np.zeros(0, dtype=np.float64),
        other_sigma=np.zeros(0, dtype=np.float64),
    )


def _block_case(cid: str, r: int, h: int, start: float, end: float, ctype=CaseType.NON_ELECTIVE) -> WeekCase:
    return WeekCase(
        cid, ctype, 17, r, h, start, start, end, start, end - start, end - start,
        status=CaseStatus.PENDING,
    )


# --------------------------------------------------------------------------
# E1: Closed-form 3-window check (docx 4.6)
# --------------------------------------------------------------------------
def test_p08b_e1_closed_form_three_windows():
    lam = 0.214
    tau1, tau2, tau3 = 1.5, 6.0, 12.0
    t = 0.0
    H = 12.0
    windows = [
        Window(or_id=1, surgeon_id=1, k=1, seg_start=t, a_plan=tau1, s_max=H, f_max=H, ahead_ids=(), n_ahead=0, sigma_ahead=0.0, overdue=0.0),
        Window(or_id=2, surgeon_id=2, k=1, seg_start=t, a_plan=tau2, s_max=H, f_max=H, ahead_ids=(), n_ahead=0, sigma_ahead=0.0, overdue=0.0),
        Window(or_id=3, surgeon_id=3, k=1, seg_start=t, a_plan=tau3, s_max=H, f_max=H, ahead_ids=(), n_ahead=0, sigma_ahead=0.0, overdue=0.0),
    ]
    rng = PWaitRNG(seed=20261207, n_outer=1, n_inner=120_000, n_specialty=2, max_surgeon=5)
    zeros = np.zeros(len(windows), dtype=np.float64)
    a_mat = sample_window_starts(windows, zeros, zeros, t, rng, deterministic=True)
    params = _dummy_params(lam_s=lam, d_bar_s=1.0)
    kwargs = dict(
        reuse=False,
        first_window_disjoint_only=True,
        max_ne=3,
        use_reserved=False,
        other_specialty=False,
        fit_check=False,
        fixed_duration=True,
    )
    res_ref = simulate_specialty_reference(1, windows, a_mat, zeros, params, t, H, rng, **kwargs)
    res_fast = simulate_specialty_fast(1, windows, a_mat, zeros, params, t, H, rng, **kwargs)

    x = lam * (tau2 - tau1)
    y = lam * (tau3 - tau2)
    expected = 1.0 - math.exp(-lam * tau3) * (1.0 + x + y + x * y + 0.5 * y * y)
    assert abs(expected - 0.592950) < 0.0001
    assert abs(res_ref.p_wait - expected) <= 0.005, (res_ref.p_wait, expected)
    assert abs(res_fast.p_wait - expected) <= 0.005, (res_fast.p_wait, expected)
    assert abs(res_ref.p_wait - res_fast.p_wait) <= 1e-12


# --------------------------------------------------------------------------
# E2: Union-bound check P_wait >= P_het under matching deterministic/d_bar_s assumptions
# --------------------------------------------------------------------------
def test_p08b_e2_p_wait_ge_p_het_union_bound():
    loader, static, ne_params, provider, scenarios = _inputs()
    pred = Predictor(static, ne_params, mode="pwait", n_outer=1, n_inner=2000)
    rng_bank = PWaitRNG(seed=20261207, n_outer=1, n_inner=2000)
    tbl = get_static_tables(static)
    H = config.P_WAIT_H_HR

    checked = 0
    for scen in scenarios[:3]:
        env = WeekOREnv(loader, static, provider, seed=10, predictor=None)
        obs, _ = env.reset(options={"scenario": scen})
        pol = GreedyEarliestPolicy(env.omega_max)
        for step in range(8):
            if env.terminated:
                break
            if step in (0, 3, 7):
                t = env.t_now
                index = ResourceIndex.from_schedule(env.schedule, t)
                by_day = {int(t // 24): set(env.public_breakdowns)}
                running_ids, ov_or, ov_sg = compute_running_info(env.schedule, t)
                # Include summaries from standard compute
                res_plan = pred._compute_on_index(index, by_day, t)
                for s, sm in res_plan.summaries.items():
                    win_s = []
                    for r in tbl.spec_ors[s]:
                        for h in tbl.spec_surgeons[s]:
                            win_s.extend(enumerate_windows(
                                index, r, h, t, H, static, by_day,
                                _tbl=tbl, _running_ids=running_ids, _overdue_or=ov_or, _overdue_sg=ov_sg,
                            ))
                    zeros = np.zeros(len(win_s), dtype=np.float64)
                    a_mat = sample_window_starts(win_s, zeros, zeros, t, rng_bank, deterministic=True)
                    pw = simulate_specialty_fast(
                        s, win_s, a_mat, zeros, pred.spec_params[s], t, H, rng_bank,
                        index=index, breakdowns_by_day=by_day,
                        pending_ne=(), ne_params=ne_params,
                        fixed_duration=True,
                    )
                    tau_bound = min(sm.tau_plan, H)
                    p_het_eff = 1.0 - math.exp(-sm.lam * tau_bound)
                    assert pw.p_wait >= p_het_eff - 0.02, (scen.scenario_id, t, s, pw.p_wait, p_het_eff, sm.tau_plan)
                    checked += 1
            obs, *_ = env.step(pol.select(obs))
    assert checked >= 50


# --------------------------------------------------------------------------
# E3 & E4: Bitwise determinism & Reference == Fast across >= 50 val states
# --------------------------------------------------------------------------
def test_p08b_e3_e4_deterministic_and_ref_equals_fast():
    loader, static, ne_params, provider, scenarios = _inputs()
    pred1 = Predictor(static, ne_params, mode="pwait")
    pred2 = Predictor(static, ne_params, mode="pwait")
    tbl = get_static_tables(static)
    H = config.P_WAIT_H_HR

    # E3: Predictor determinism across two instances
    env = WeekOREnv(loader, static, provider, seed=1, predictor=None)
    obs, _ = env.reset(options={"scenario": scenarios[0]})
    pol = GreedyEarliestPolicy(env.omega_max)
    for _ in range(3):
        obs, *_ = env.step(pol.select(obs))
    pending = ([env.current_ne] if env.current_ne is not None else []) + [
        c for c in env.pending_queue if c.arrival_abs_hr <= env.t_now + 1e-9
    ]
    r1 = pred1.compute(env.schedule, env.t_now, env.public_breakdowns, "before", pending_ne=pending)
    r2 = pred2.compute(env.schedule, env.t_now, env.public_breakdowns, "before", pending_ne=pending)
    assert np.array_equal(pred1.block(r1), pred2.block(r2))

    # E4: Reference vs Fast on >= 50 (val state, specialty) pairs
    compared = 0
    for scen in scenarios[:3]:
        env = WeekOREnv(loader, static, provider, seed=2, predictor=None)
        obs, _ = env.reset(options={"scenario": scen})
        pol = GreedyEarliestPolicy(env.omega_max)
        for step in range(6):
            if env.terminated:
                break
            if step in (1, 4):
                t = env.t_now
                index = ResourceIndex.from_schedule(env.schedule, t)
                by_day = {int(t // 24): set(env.public_breakdowns)}
                running_ids, ov_or, ov_sg = compute_running_info(env.schedule, t)
                pend = ([env.current_ne] if env.current_ne is not None else []) + [
                    c for c in env.pending_queue if c.arrival_abs_hr <= t + 1e-9
                ]
                for s in range(1, config.N_SPECIALTY + 1):
                    if pred1.spec_params[s].lam_s <= 0.0:
                        continue
                    win_s = []
                    for r in tbl.spec_ors[s]:
                        for h in tbl.spec_surgeons[s]:
                            win_s.extend(enumerate_windows(
                                index, r, h, t, H, static, by_day,
                                _tbl=tbl, _running_ids=running_ids, _overdue_or=ov_or, _overdue_sg=ov_sg,
                            ))
                    ahead_idx = [i for i, w in enumerate(win_s) if w.n_ahead > 0]
                    m = np.zeros(len(win_s), dtype=np.float64)
                    sdp = np.zeros(len(win_s), dtype=np.float64)
                    if ahead_idx:
                        from ot_ppo.predict.pwait.gp_spot_model import build_spot_feature_matrix
                        X = build_spot_feature_matrix([win_s[i] for i in ahead_idx], t)
                        m_a, _sd_a, sdp_a = pred1.gp_spot.predict_spot(X, deduplicate=True)
                        m[ahead_idx] = m_a
                        sdp[ahead_idx] = sdp_a
                    a_mat = sample_window_starts(win_s, m, sdp, t, pred1.rng_bank)
                    res_ref = simulate_specialty_reference(
                        s, win_s, a_mat, sdp, pred1.spec_params[s], t, H, pred1.rng_bank,
                        index=index, breakdowns_by_day=by_day, pending_ne=pend, ne_params=ne_params,
                    )
                    res_fast = simulate_specialty_fast(
                        s, win_s, a_mat, sdp, pred1.spec_params[s], t, H, pred1.rng_bank,
                        index=index, breakdowns_by_day=by_day, pending_ne=pend, ne_params=ne_params,
                    )
                    assert abs(res_ref.p_wait - res_fast.p_wait) <= 1e-12
                    assert abs(res_ref.p_wait_p10 - res_fast.p_wait_p10) <= 1e-12
                    assert abs(res_ref.p_wait_p90 - res_fast.p_wait_p90) <= 1e-12
                    assert abs(res_ref.tau1_mid - res_fast.tau1_mid) <= 1e-12
                    assert abs(res_ref.sd1 - res_fast.sd1) <= 1e-12
                    assert res_ref.n_kmax_overflow == res_fast.n_kmax_overflow
                    compared += 1
            obs, *_ = env.step(pol.select(obs))
    assert compared >= 50


# --------------------------------------------------------------------------
# E5: Windows respect 08A rules
# --------------------------------------------------------------------------
def test_p08b_e5_windows_respect_08a_rules():
    _, static, ne_params, _, _ = _inputs()
    tbl = get_static_tables(static)
    sched = ScheduleState()
    # Add some blocking cases across weekday & Sunday
    sched.add(_block_case("b1", 3, 1, 25.0, 27.5, CaseType.ELECTIVE))
    sched.add(_block_case("b2", 9, 1, 34.0, 36.0, CaseType.NON_ELECTIVE))
    index = ResourceIndex.from_schedule(sched, 25.0)
    # Test weekday after-hours (t=33 -> D1 17:00, horizon includes overnight) & breakdown on OR 4
    by_day = {1: {4}, 6: set()}
    for t_probe in (25.0, 33.0, 144.0):  # Mon-Tue 09:00, Tue 17:00, Sunday 08:00 (day 6)
        idx = ResourceIndex.from_schedule(sched, t_probe)
        r_ids, ov_o, ov_s = compute_running_info(sched, t_probe)
        is_sun_probe = (int(math.floor(t_probe / 24.0)) % 7 == 6)
        for r in range(1, 22):
            for h in tbl.spec_surgeons[17][:5]:
                ws = enumerate_windows(idx, r, h, t_probe, 12.0, static, by_day, _tbl=tbl, _running_ids=r_ids, _overdue_or=ov_o, _overdue_sg=ov_s)
                for w in ws:
                    assert w.seg_start <= w.a_plan + 1e-9
                    assert w.a_plan <= w.s_max + 1e-9
                    assert w.s_max <= w.f_max + 1e-9
                    day_a = int(math.floor(w.a_plan / 24.0))
                    assert r not in by_day.get(day_a, set()), (r, day_a, w)
                    if day_a % 7 == 6:
                        assert r == 21, (r, day_a, w)
                    if r not in config.RESERVED_ORS:
                        assert day_a % 7 != 6
                        hr_a = w.a_plan - 24.0 * day_a
                        assert -1e-9 <= hr_a < config.T_CLOSE - 1e-9
                        assert w.s_max <= 24.0 * day_a + config.T_CLOSE + 1e-9
                        assert w.f_max <= 24.0 * day_a + config.T_CLOSE + 1e-9
                if is_sun_probe and t_probe == 144.0 and r != 21:
                    assert len(ws) == 0


# --------------------------------------------------------------------------
# E6: Monotonicity under common z and seg_start clamp
# --------------------------------------------------------------------------
def test_p08b_e6_monotonicity_common_z():
    loader, static, ne_params, provider, scenarios = _inputs()
    pred = Predictor(static, ne_params, mode="pwait")
    tbl = get_static_tables(static)
    env = WeekOREnv(loader, static, provider, seed=3, predictor=None)
    obs, _ = env.reset(options={"scenario": scenarios[0]})
    t = env.t_now
    index = ResourceIndex.from_schedule(env.schedule, t)
    by_day = {int(t // 24): set(env.public_breakdowns)}
    r_ids, ov_o, ov_s = compute_running_info(env.schedule, t)

    all_w = []
    for r in range(1, 22):
        for h in tbl.spec_surgeons[17]:
            ws = enumerate_windows(index, r, h, t, 12.0, static, by_day, _tbl=tbl, _running_ids=r_ids, _overdue_or=ov_o, _overdue_sg=ov_s)
            all_w.extend(ws)
    ahead_idx = [i for i, w in enumerate(all_w) if w.n_ahead > 0]
    m = np.zeros(len(all_w), dtype=np.float64)
    sdp = np.zeros(len(all_w), dtype=np.float64)
    if ahead_idx:
        from ot_ppo.predict.pwait.gp_spot_model import build_spot_feature_matrix
        X = build_spot_feature_matrix([all_w[i] for i in ahead_idx], t)
        m_a, _sd, sdp_a = pred.gp_spot.predict_spot(X, deduplicate=True)
        m[ahead_idx] = m_a
        sdp[ahead_idx] = sdp_a
    a_mat = sample_window_starts(all_w, m, sdp, t, pred.rng_bank)
    by_spot: dict[tuple[int, int], list[int]] = {}
    for idx, w in enumerate(all_w):
        assert np.all(a_mat[idx] >= w.seg_start - 1e-12)
        by_spot.setdefault((w.or_id, w.surgeon_id), []).append(idx)
    multi = 0
    for idxs in by_spot.values():
        idxs.sort(key=lambda i: all_w[i].k)
        if len(idxs) >= 2:
            multi += 1
        for a, b in zip(idxs, idxs[1:]):
            assert np.all(a_mat[b] >= a_mat[a] - 1e-12)
    assert multi >= 1


# --------------------------------------------------------------------------
# E7: Anti-leak (self-contained so standalone export zip works without test_G1_predict)
# --------------------------------------------------------------------------
def test_p08b_e7_no_leak():
    from pathlib import Path

    pkg_root = Path(__file__).resolve().parents[2]
    pred_dir = Path(__file__).resolve().parents[1] / "predict"
    check_files = [
        pred_dir / name
        for name in ("predictor.py", "tuple_table.py", "resource_index.py", "gp_model.py", "__init__.py")
    ]
    check_files.extend(sorted((pred_dir / "pwait").glob("*.py")))
    forbidden = (
        "actual_block_hr",
        "elective_actual",
        "block_actual_hr",
        "import tau_actual",
        "from ot_ppo.predict import tau_actual",
        "compute_tau_actual",
        "compute_window_tau_actual",
        "scenario_breakdowns_by_day",
    )
    for path in check_files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            code_lines = [
                ln for ln in text.splitlines()
                if token in ln and not ln.lstrip().startswith(("#", '"""'))
                and "``" not in ln and "tau_actual``" not in ln
            ]
            assert not code_lines, f"{path.name} uses {token}: {code_lines}"
    env_dir = Path(__file__).resolve().parents[1] / "env"
    for name in ("observation.py", "week_env.py"):
        txt = (env_dir / name).read_text(encoding="utf-8")
        assert "tau_actual" not in txt
        if name == "observation.py":
            for tok in ("actual_block_hr", "elective_actual", "block_actual_hr"):
                assert tok not in txt, f"{name} references {tok}"
    for base in (pkg_root / "ot_ppo", pkg_root / "tools"):
        if not base.exists():
            continue
        for pyf in base.rglob("*.py"):
            rel = pyf.relative_to(pkg_root).as_posix()
            if rel.startswith(("tools/gp/", "tools/gp_spot/", "ot_ppo/tests/")) or rel == "ot_ppo/predict/tau_actual.py":
                continue
            txt = pyf.read_text(encoding="utf-8", errors="ignore")
            bad = [
                ln for ln in txt.splitlines()
                if "tau_actual" in ln and not ln.lstrip().startswith("#") and "``tau_actual" not in ln
            ]
            assert not bad, f"Unauthorized tau_actual reference in {rel}: {bad}"


# --------------------------------------------------------------------------
# E8: Observation shapes
# --------------------------------------------------------------------------
def test_p08b_e8_observation_shapes():
    loader, static, ne_params, provider, scenarios = _inputs()
    env_pw = WeekOREnv(loader, static, provider, seed=4, predictor=Predictor(static, ne_params, mode="pwait"))
    obs_pw, _ = env_pw.reset(options={"scenario": scenarios[0]})
    assert obs_pw["rows"].shape == (588, 11 + (2 if config.ROW_PLAN_FEATURES else 0) + (4 if config.ROW_GP_FEATURES else 0))
    assert obs_pw["disruption"].shape == (202,)
    assert np.isfinite(obs_pw["rows"]).all() and np.isfinite(obs_pw["disruption"]).all()
    valid = obs_pw["row_valid"].astype(bool)
    assert np.all(obs_pw["rows"][~valid, 10] == 0.0)
    blk = obs_pw["disruption"][config.D_BASE:].reshape(27, 6)
    # P_wait in [0, 1] and 0 <= P10 <= P90 <= 1 (skewed binary mean may fall outside [P10, P90])
    assert np.all((blk[:, 3] >= -1e-6) & (blk[:, 3] <= 1.0 + 1e-6))
    assert np.all((blk[:, 4] >= -1e-6) & (blk[:, 4] <= blk[:, 5] + 1e-6) & (blk[:, 5] <= 1.0 + 1e-6))

    from ot_ppo.predict.predictor import DEFAULT_GP_PATH

    legacy_mode = "gp" if DEFAULT_GP_PATH.exists() else "plan"
    env_gp = WeekOREnv(loader, static, provider, seed=4, predictor=Predictor(static, ne_params, mode=legacy_mode))
    obs_gp, _ = env_gp.reset(options={"scenario": scenarios[0]})
    assert obs_gp["rows"].shape == (588, 13)
    assert obs_gp["disruption"].shape == (337,)


# --------------------------------------------------------------------------
# E9: Reserve OR priority & reserved_only rule in simulation
# --------------------------------------------------------------------------
def test_p08b_e9_reserve_or_priority_and_reserved_only():
    t = 26.0  # Tuesday 10:00
    H = 12.0
    rng = PWaitRNG(seed=20261207, n_outer=4, n_inner=8, n_specialty=20, max_surgeon=5)
    params = _dummy_params(lam_s=0.0, d_bar_s=1.0)  # isolate explicit pending_ne cases
    mock_ne_params = SimpleNamespace(surgery_duration={"by_specialty": {"17": {"mu": math.log(1.25), "sigma": 0.0}}})

    def make_ne(reserved_only: bool):
        return SimpleNamespace(specialty=17, reserved_only=reserved_only)

    # (i) OR 9 closes at t+2.0 (f_max=28.0), OR 3 free [t, t+10]. c1 (normal, d=1.5) must pick OR 9 (wait=0),
    # leaving only [27.5, 28.0) on OR 9 -> c2 (reserved_only=True, d=1.5) cannot use OR 3 -> waits (p_wait == 1.0).
    wins_1 = [
        Window(or_id=9, surgeon_id=1, k=1, seg_start=t, a_plan=t, s_max=28.0, f_max=28.0, ahead_ids=(), n_ahead=0, sigma_ahead=0.0, overdue=0.0),
        Window(or_id=3, surgeon_id=1, k=1, seg_start=t, a_plan=t, s_max=34.0, f_max=34.0, ahead_ids=(), n_ahead=0, sigma_ahead=0.0, overdue=0.0),
    ]
    z = np.zeros(len(wins_1), dtype=np.float64)
    a1 = sample_window_starts(wins_1, z, z, t, rng, deterministic=True)
    pend_1 = [make_ne(False), make_ne(True)]  # +0.25 setup_cleanup = 1.5h each
    for fn in (simulate_specialty_reference, simulate_specialty_fast):
        r = fn(17, wins_1, a1, z, params, t, H, rng, pending_ne=pend_1, ne_params=mock_ne_params, fixed_duration=False)
        assert r.p_wait == 1.0, r

    # Single normal case when OR 9 is free -> wait = 0
    for fn in (simulate_specialty_reference, simulate_specialty_fast):
        r = fn(17, wins_1, a1, z, params, t, H, rng, pending_ne=[make_ne(False)], ne_params=mock_ne_params, fixed_duration=False)
        assert r.p_wait == 0.0, r

    # (ii) OR 9 and OR 21 absent (busy), regular OR 3 free [t, t+10] -> normal case enters OR 3 with wait = 0
    wins_2 = [
        Window(or_id=3, surgeon_id=1, k=1, seg_start=t, a_plan=t, s_max=34.0, f_max=34.0, ahead_ids=(), n_ahead=0, sigma_ahead=0.0, overdue=0.0),
    ]
    z2 = np.zeros(1, dtype=np.float64)
    a2 = sample_window_starts(wins_2, z2, z2, t, rng, deterministic=True)
    for fn in (simulate_specialty_reference, simulate_specialty_fast):
        r_norm = fn(17, wins_2, a2, z2, params, t, H, rng, pending_ne=[make_ne(False)], ne_params=mock_ne_params, fixed_duration=False)
        assert r_norm.p_wait == 0.0, r_norm
        # (iii) reserved_only case on the exact same windows cannot enter OR 3 -> p_wait == 1.0
        r_res = fn(17, wins_2, a2, z2, params, t, H, rng, pending_ne=[make_ne(True)], ne_params=mock_ne_params, fixed_duration=False)
        assert r_res.p_wait == 1.0, r_res
