"""Plan-based per-row columns of the "pwait" state: P_fit and dP_het from the planned tau (ROW_PLAN_FEATURES).

Row columns: gap_after/10 | P_fit, dP_het (row_plan) | P_fit_GP, dP_wait, dEW/60, GP lag/24 (row_gp).
F = 11 (A), 13 (B, default), 15 (C), 17 (both).
"""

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
from ot_ppo.scenario.providers import FileScenarioProvider

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def setup():
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    nep = load_ne_params(config.NE_PARAMS_FILE)
    prov = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    return loader, static, nep, prov


def _run(setup, row_plan, row_gp=False, n_steps=5, week=1, wrap=None):
    loader, static, nep, prov = setup
    pred = Predictor(static, nep, mode="pwait", row_plan=row_plan, row_gp=row_gp)
    if wrap is not None:
        wrap(pred)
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


@pytest.mark.parametrize("row_plan,row_gp,f_expected", [(False, False, 11), (True, False, 13), (False, True, 15), (True, True, 17)])
def test_f_dimension(setup, row_plan, row_gp, f_expected):
    env, pred, obs_list = _run(setup, row_plan, row_gp, n_steps=2)
    assert pred.row_extra == f_expected - config.F_ROW
    assert env.f_row == f_expected
    for o in obs_list:
        assert o["rows"].shape == (env.omega_max, f_expected)
        assert np.isfinite(o["rows"]).all()
        assert o["disruption"].shape == (202,)


def test_default_config_is_B():
    assert config.ROW_PLAN_FEATURES is True and config.ROW_GP_FEATURES is False


def test_plan_columns_do_not_change_other_columns(setup):
    _e1, _p1, a = _run(setup, row_plan=False, n_steps=4)
    _e2, _p2, b = _run(setup, row_plan=True, n_steps=4)
    assert len(a) == len(b)
    for oa, ob in zip(a, b):
        assert np.array_equal(oa["rows"], ob["rows"][:, :11])
        assert np.array_equal(oa["disruption"], ob["disruption"])


def test_plan_columns_match_legacy_functions(setup):
    """Columns 11, 12 equal tuple_table.p_fit / delta_p_het computed on the same predict result."""
    from ot_ppo.predict import tuple_table as tt

    checked = []

    def wrap(pred):
        orig = pred.row_features

        def spy(res, infos, ne):
            out = orig(res, infos, ne)
            sc = float(ne.setup_hr + ne.cleanup_hr)
            cand = []
            for k, info in enumerate(infos):
                gap = tt._gap_after(res.index, info.or_id, info.surgeon_id, info.G, ne.expected_block_hr)
                assert out[k, 0] == pytest.approx(gap / 10.0, abs=1e-6)
                assert out[k, 1] == pytest.approx(tt.p_fit(gap, float(ne.mu), float(ne.sigma), sc), abs=1e-6)
                assert 0.0 <= out[k, 1] <= 1.0
                cand.append((info.or_id, info.surgeon_id, info.G, info.C))
            if cand:
                deltas = tt.delta_p_het(res.tables, res.index, res.t, pred.static, res.breakdowns_by_day, cand)
                for k, (r, h, _g, _c) in enumerate(cand):
                    assert out[k, 2] == pytest.approx(deltas[(r, h)], abs=1e-6)
                checked.append(len(cand))
            return out

        pred.row_features = spy

    _run(setup, row_plan=True, n_steps=4, wrap=wrap)
    assert sum(checked) > 0
