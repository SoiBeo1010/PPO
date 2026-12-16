"""Per-row GP features of the PPO state: P_fit_GP, dP_wait, dEW/60, GP lag/24 (columns 11..14, F = 15)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ot_ppo import config
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.predict import Predictor
from ot_ppo.predict.pwait.p_wait import (
    PWaitRNG,
    simulate_specialty_fast,
    simulate_specialty_reference,
)
from ot_ppo.scenario.providers import FileScenarioProvider

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def setup():
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    nep = load_ne_params(config.NE_PARAMS_FILE)
    prov = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    return loader, static, nep, prov


def _run(setup, row_gp, n_steps=6, week=1):
    loader, static, nep, prov = setup
    pred = Predictor(static, nep, mode="pwait", row_gp=row_gp, row_plan=False)
    env = WeekOREnv(loader, static, prov, predictor=pred)
    pol = OpenSchedulingPolicy(env.omega_max)
    obs, _ = env.reset(options={"scenario": prov.get("val", "I0", week, 0)})
    out = [obs]
    for _ in range(n_steps):
        if env.terminated:
            break
        obs, *_ = env.step(pol.select(obs))
        out.append(obs)
    return env, pred, out


def test_shapes_and_ranges(setup):
    env, _pred, obs_list = _run(setup, row_gp=True)
    assert env.f_row == 15
    for obs in obs_list:
        rows, v = obs["rows"], obs["row_valid"].astype(bool)
        assert rows.shape == (588, 15)
        assert np.isfinite(rows).all()
        assert np.all(rows[~v] == 0.0)
        p_fit = rows[v, 11]
        assert np.all((p_fit >= -1e-6) & (p_fit <= 1.0 + 1e-6))
        # sum over at most 27 specialties of a probability difference
        assert np.all(np.abs(rows[v, 12]) <= config.N_SPECIALTY + 1e-6)


def test_base_columns_unchanged(setup):
    """Columns 0..10 (10 base + gap_after/10) and the disruption vector do not depend on the new columns."""
    _e1, _p1, a = _run(setup, row_gp=True, n_steps=4)
    _e2, _p2, b = _run(setup, row_gp=False, n_steps=4)
    assert b[0]["rows"].shape[1] == 11
    for oa, ob in zip(a, b):
        np.testing.assert_allclose(oa["rows"][:, :11], ob["rows"], atol=1e-6)
        np.testing.assert_allclose(oa["disruption"], ob["disruption"], atol=1e-6)
        np.testing.assert_array_equal(oa["action_mask"], ob["action_mask"])


def test_deterministic(setup):
    """Common random numbers: the same state gives the same row features."""
    _e1, _p1, a = _run(setup, row_gp=True, n_steps=3)
    _e2, _p2, b = _run(setup, row_gp=True, n_steps=3)
    for oa, ob in zip(a, b):
        np.testing.assert_array_equal(oa["rows"], ob["rows"])


def test_delta_zero_when_disabled(setup, monkeypatch):
    monkeypatch.setattr(config, "ROW_DELTA", False)
    _e, _p, obs_list = _run(setup, row_gp=True, n_steps=3)
    for obs in obs_list:
        v = obs["row_valid"].astype(bool)
        assert np.all(obs["rows"][v, 12:14] == 0.0)


def test_ew_reference_matches_fast(setup):
    """EW from the numba simulator equals the pure-Python reference (same fixed draws)."""
    from ot_ppo.predict.pwait.p_wait import sample_window_starts

    env, pred, _obs = _run(setup, row_gp=True, n_steps=2)
    ctx = env._predict_result.pw_ctx
    assert ctx is not None
    bank = PWaitRNG(n_outer=4, n_inner=8)
    eng = pred.row_engine
    checked = 0
    for s in ctx.active_specs[:4]:
        win, a_parts, sd_parts = [], [], []
        for sp in eng.spec_spots[s]:
            ws = ctx.spot_windows.get(sp, [])
            if ws:
                win.extend(ws)
                a_parts.append(sample_window_starts(ws, ctx.spot_m[sp], ctx.spot_sdp[sp], ctx.t, bank))
                sd_parts.append(ctx.spot_sdp[sp])
        if not win:
            continue
        a_s, sd_s = np.vstack(a_parts), np.concatenate(sd_parts)
        kw = dict(index=ctx.index, breakdowns_by_day=ctx.by_day, pending_ne=ctx.pending_ne, ne_params=pred.ne_params)
        f = simulate_specialty_fast(s, win, a_s, sd_s, pred.spec_params[s], ctx.t, pred._h_horizon, bank, **kw)
        r = simulate_specialty_reference(s, win, a_s, sd_s, pred.spec_params[s], ctx.t, pred._h_horizon, bank, **kw)
        assert f.p_wait == pytest.approx(r.p_wait, abs=1e-9)
        assert f.ew == pytest.approx(r.ew, abs=1e-6)
        assert f.ew >= 0.0
        checked += 1
    assert checked > 0


def test_light_draft_matches_apply_action(setup, monkeypatch):
    """The light m2 / m3 ledger gives the same draft intervals as a full schedule copy + apply_action
    (no cascade cut-off)."""
    monkeypatch.setattr(config, "ROW_CASCADE_CUT_HR", float("inf"))
    loader, static, nep, prov = setup
    pred = Predictor(static, nep, mode="pwait", row_gp=True, row_plan=False)
    env = WeekOREnv(loader, static, prov, predictor=pred)
    pol = OpenSchedulingPolicy(env.omega_max)
    obs, _ = env.reset(options={"scenario": prov.get("val", "I0", 2, 0)})
    eng = pred.row_engine
    n_checked = 0
    for _ in range(15):
        if env.terminated:
            break
        ctx, ne = env._predict_result.pw_ctx, env.current_ne
        for info in env.current_infos or []:
            if info.m1_valid or not (info.m2_valid or info.m3_valid):
                continue
            a, ao_a, asg_a = eng._draft(ctx, info, ne)
            b, ao_b, asg_b = eng._draft_reference(ctx, info, ne)
            assert ao_a == ao_b and asg_a == asg_b
            for r in ao_a:
                assert a.by_or[r] == b.by_or[r]
            for h in asg_a:
                assert a.by_surgeon[h] == b.by_surgeon[h]
            n_checked += 1
        obs, *_ = env.step(pol.select(obs))
    assert n_checked > 0
