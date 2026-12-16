"""Kickstarting by Open: action set, guide loss, lambda (3 steps), wiring in the production loop, resume."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ot_ppo import config
from ot_ppo.env.plan_env import F_PLAN, PlanOREnv
from ot_ppo.ppo.evaluate import PLAN_KPIS
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.ppo import kickstart as ks
from ot_ppo.ppo import train
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.predict import Predictor
from ot_ppo.scenario.providers import FileScenarioProvider
from ot_ppo.tests.test_V9_ppo_training import small_provider


def _set(gs, masks):
    rows = torch.zeros(1, len(gs), 13)
    rows[0, :, 0] = torch.tensor(gs)
    return ks.open_action_set(rows, torch.tensor(masks).reshape(1, -1)).nonzero()[:, 1].tolist()


# ---------------------------------------------------------------- Open's action set and the guide loss
def test_open_action_set():
    assert _set([0.05, 0.01], [[1, 0, 0], [0, 1, 1]]) == [4]                        # earliest, m2 beats later m1
    assert _set([0., 0., 0.], [[0, 1, 1], [1, 1, 0], [1, 0, 0]]) == [3, 6]          # m1 before m2, all tied rows kept
    assert _set([0., .05], [[0, 0, 1], [0, 1, 0]]) == [4]                           # m3 is not chosen over m2
    assert _set([.05, 0.], [[0, 0, 1], [0, 0, 1]]) == [5]                           # m3 as last resort
    with pytest.raises(RuntimeError):
        _set([0.], [[0, 0, 0]])


def test_guide_loss_value_freedom_and_gradient():
    logits = torch.tensor([[2., 0., 1., -1e8]], requires_grad=True)
    tied = torch.tensor([[True, True, False, False]])
    p = torch.softmax(logits.detach(), -1)[0]
    loss = ks.guide_loss(logits, tied)
    assert loss.item() == pytest.approx(-np.log(p[0] + p[1]))
    loss.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0] < 0 < logits.grad[0, 2] and logits.grad[0, 3] == 0     # pull to Open, push others
    # k0 and k1 of the tuple share the guide; a state without a matching plan has none (and no gradient)
    logits = torch.tensor([[2., 0., 1.], [2., 0., 1.]], requires_grad=True)
    loss = ks.guide_loss(logits, torch.tensor([[True, True, False], [False, False, False]]))
    loss.sum().backward()
    assert loss[0] > 0 and loss[1] == 0 and torch.isfinite(logits.grad).all() and not logits.grad[1].any()
    # PPO may prefer any action inside Open's tied set: no penalty for that
    uneven, even = torch.tensor([[5., -5., -40.]]), torch.tensor([[0., 0., -40.]])
    inside = torch.tensor([[True, True, False]])
    assert ks.guide_loss(uneven, inside).item() == pytest.approx(ks.guide_loss(even, inside).item(), abs=1e-5)


# ---------------------------------------------------------------- lambda
@pytest.mark.parametrize("gap, expected", [(-1_000, 0.), (0, 0.), (1_000, .4),
                                           (1_250, .5), (2_500, 1.), (10_000, 1.)])
def test_loss_clarity_scales_with_relative_cost_gap(gap, expected):
    u_open = np.full(32, 50_000.)
    assert ks.loss_clarity(u_open + gap, u_open) == pytest.approx(expected)


def test_loss_clarity_uses_mean_costs_and_configurable_threshold():
    assert ks.loss_clarity([105, 920], [100, 900]) == pytest.approx(.5)
    assert ks.loss_clarity([105, 920], [100, 900], full_gap=.10) == pytest.approx(.25)
    assert ks.loss_clarity([0, 0], [0, 0]) == 0.
    assert ks.loss_clarity([0, 1], [0, 0]) == 1.


def test_lambda_steps():
    d = np.random.default_rng(0).normal(size=32)
    d = (d - d.mean()) / d.std(ddof=1) * 4000 + 1000
    u_open = np.full(32, 50_000.)
    c = ks.loss_clarity(u_open + d, u_open)
    assert c == pytest.approx(.4)                              # same mean gap as a constant 2% loss
    assert ks.smooth(0.5, c, 0.8) == pytest.approx(.48)
    assert ks.smooth(None, c, 0.8) == c
    with pytest.raises(ValueError):
        ks.loss_clarity(u_open * np.nan, u_open)


def test_ceiling_follows_the_table():
    cap = [ks.ceiling(k, 75, 100) for k in range(1, 151)]
    assert cap[:75] == [1.0] * 75
    assert cap[75] == pytest.approx(0.96) and cap[89] == pytest.approx(0.4) and cap[98] == pytest.approx(0.04)
    assert cap[99:] == [0.0] * 51
    assert (PPOConfig().kickstart_hold, PPOConfig().kickstart_end, PPOConfig().kickstart) == (75, 100, False)


# ---------------------------------------------------------------- real states
def test_open_on_real_weeks():
    """Open's own choice is always in the set, and its weekly U does not depend on the predictor."""
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "train")
    scen = provider.sample_train(np.random.default_rng(1))
    env = WeekOREnv(loader, static, provider, predictor=Predictor(static, load_ne_params(config.NE_PARAMS_FILE),
                                                                  mode="pwait"))
    policy = OpenSchedulingPolicy(env.omega_max)
    obs, _ = env.reset(options={"scenario": scen})
    steps = 0
    while not env.terminated:
        action = policy.select(obs)
        chosen = ks.open_action_set(torch.tensor(obs["rows"])[None], torch.tensor(obs["action_mask"])[None])[0]
        assert chosen[action] and not (chosen & (torch.tensor(obs["action_mask"]) == 0)).any()
        obs, *_ = env.step(action)
        steps += 1
    assert steps > 0
    bare = WeekOREnv(loader, static, provider)
    assert ks.open_week_u(bare, scen) == env.episode_kpis()["U_final_min"]
    assert ks.open_week_u(bare, scen) == env.episode_kpis()["U_final_min"]          # repeatable


# ---------------------------------------------------------------- production loop on a tiny fake env
@pytest.fixture
def run(monkeypatch, tmp_path):
    class Provider(FileScenarioProvider):
        def load_bank(self, bank, split):
            self.__dict__.update(small_provider().__dict__)
            self._loaded_split = split
            if split == "val":
                self._train_order = (self._train_order * 4)[:160]
            return self

    class OneStepEnv(PlanOREnv):
        """Two rows; row 0 is released first, so Open plays action 0. U = 100*week + 10*action."""
        f_row, d_dim, omega_max = F_PLAN + 3, 202, 2

        def __init__(self, *args, **kwargs):
            pass

        def reset(self, options):
            self.terminated = False
            self.value = int(options["scenario"].scenario_id.split("_")[-1]) + 1
            rows = np.full((2, self.f_row), self.value / 10, dtype=np.float32)
            rows[1, 0] += 1
            self.obs = dict(rows=rows, row_valid=np.ones(2, dtype=np.int8), disruption=np.zeros(202, dtype=np.float32),
                            action_mask=np.ones(2, dtype=np.int8), guide=np.array([1, 0], dtype=np.int8))
            return self.obs, {}

        def step(self, action):
            self.terminated, self.action = True, int(action)
            reward = -float(action)
            return self.obs, reward, True, False, dict(R_OT=reward + .5, R_move_penalty=-.5,
                                                      n_auto=0, n_forced=0, strategy=0, wait_min=0.)

        def episode_kpis(self):
            return dict(OT_action_min=0, OT_des_min=0, W_mean_min=0, W_p95_min=0,
                        U_final_min=100. * self.value + 10. * self.action, OT_known_final_min=0,
                        W_known_final_min=0, move_penalty_min=15., n_ne_waiting_at_end=2)

    monkeypatch.setattr(train, "FileScenarioProvider", Provider)
    monkeypatch.setattr(train, "PlanOREnv", OneStepEnv)
    monkeypatch.setattr(train, "Predictor", lambda *a, **kw: object())
    monkeypatch.setattr(train, "StaticParams", lambda *a, **kw: SimpleNamespace(load=lambda: None))
    monkeypatch.setattr(train, "plot_curves", lambda *a, **kw: None)
    gp = tmp_path / "gp"
    gp.write_bytes(b"offline test")
    monkeypatch.setattr(train.v9_run, "load_inputs", lambda: (SimpleNamespace(for_scenario=lambda s: None), None, gp,
                                                              {"code_hash": "test", "files_sha256": {}}))

    def _run(name, run_name="v9_kickstart_smoke", resume=False, **kw):
        kick = dict(kickstart=True, kickstart_hold=2, kickstart_end=4) if "kickstart" in run_name else {}
        cfg = PPOConfig(**{**dict(n_updates=6, episodes_per_update=8, eval_every=0, k_epochs=2, minibatch_size=4),
                           **kick, **kw})
        return train.run_training(7, cfg, tmp_path / name, tmp_path / name, run_name=run_name, resume=resume,
                                  num_threads=1)
    return _run


def _weights(result):
    return torch.load(result["last_ckpt_path"], weights_only=True)["actor_state_dict"]


def test_loop_uses_the_three_steps(run):
    full_gap = train._parse_args(["--kickstart-full-gap", "0.10"]).kickstart_full_gap
    result = run("kick", kickstart_full_gap=full_gap)
    rows = result["train_rows"]
    log_dir = Path(result["log_dir"])
    with (log_dir / "train_log.csv").open(newline="", encoding="utf-8") as f:
        assert [float(r["kick_full_gap"]) for r in csv.DictReader(f)] == [full_gap] * len(rows)
    config_log = json.loads((log_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config_log["config"]["kickstart_full_gap"] == full_gap
    c_tb = None
    for r, cap in zip(rows, [1, 1, .5, 0, 0, 0]):
        assert r["u_ppo_mean"] >= r["u_open_mean"]                   # paired weeks, Open is optimal here
        gap = (r["u_ppo_mean"] - r["u_open_mean"]) / r["u_open_mean"]
        assert r["kick_c"] == pytest.approx(min(1., gap / full_gap))
        c_tb = r["kick_c"] if c_tb is None else .8 * c_tb + .2 * r["kick_c"]
        assert r["kick_c_tb"] == pytest.approx(c_tb)
        assert r["kick_ceiling"] == pytest.approx(cap)
        assert r["kick_lambda"] == pytest.approx(cap * c_tb)
    assert rows[0]["kick_lambda"] > 0


def test_kickstart_holds_learning_rates_until_guide_ends(run):
    rows = run("lr")["train_rows"]
    cfg = PPOConfig()
    factors = [1., 1., 1., 1., .55, .1]  # six updates, kickstart ends at update 4
    assert [r["lr_actor"] for r in rows] == pytest.approx([cfg.lr_actor * f for f in factors])
    assert [r["lr_critic"] for r in rows] == pytest.approx([cfg.lr_critic * f for f in factors])


def test_plan_logs_report_move_penalty_and_waiting_ne(run, monkeypatch):
    episode_kpis = train.PlanOREnv.episode_kpis
    monkeypatch.setattr(train.PlanOREnv, "episode_kpis", lambda env: dict(episode_kpis(env), U_final_min=1000.))
    result = run("plan_logs", "v9k_smoke", n_updates=1, eval_every=1)
    log_dir = Path(result["log_dir"])
    expected = {
        "train_log.csv": dict(r_move_penalty_mean=-.5, n_ne_waiting_at_end_total=16, move_penalty_min_mean=15),
        "val_log.csv": dict(r_move_penalty_mean=-.5, n_ne_waiting_at_end_total=320, move_penalty_min=15),
        "val_episodes.csv": dict(move_penalty_min=15, n_ne_waiting_at_end=2),
        "val_by_instance.csv": dict(move_penalty_min=15, move_penalty_min_ci_half=0),
    }
    for name, fields in expected.items():
        with (log_dir / name).open(newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        assert not any(key.startswith(("n_cancel", "n_replanned", "n_unplaced", "CL", "cl_min", "r_cl")) for key in row)
        assert {key: float(row[key]) for key in fields} == fields


def test_training_can_disable_advantage_normalization(run):
    normalized = run("norm", "v9k_smoke", n_updates=1)
    raw = run("raw", "v9k_smoke", n_updates=1, normalize_advantage=False)
    assert any(not torch.equal(v, _weights(raw)[k]) for k, v in _weights(normalized).items())


def test_guide_pulls_towards_open_and_zero_lambda_is_plain_ppo(run, monkeypatch):
    # Use identical constant learning rates to isolate the effect of the guide loss.
    settings = dict(n_updates=20, k_epochs=4, target_kl=10., lr_end_factor=1.)
    guided = run("guided", kickstart_hold=18, kickstart_end=19, **settings)
    plain = run("plain", "v9_smoke", **settings)
    assert guided["train_rows"][-1]["open_mass"] > guided["train_rows"][0]["open_mass"]
    assert any(not torch.equal(v, _weights(plain)[k]) for k, v in _weights(guided).items())
    # with lambda forced to 0 the kickstarting code must not change a single weight or random draw
    monkeypatch.setattr(train.kickstart, "ceiling", lambda *a: 0.0)
    off = run("off", kickstart_hold=18, kickstart_end=19, **settings)
    assert all(torch.equal(v, _weights(plain)[k]) for k, v in _weights(off).items())
    assert "kick_lambda" not in plain["train_rows"][0]


@pytest.mark.parametrize("stop_at", [2, 3, 5])
def test_resume_matches_uninterrupted(run, monkeypatch, stop_at):
    full = run("full")
    save = train.v9_run.save_state

    def interrupt(agent, path, rng, provider, history):
        save(agent, path, rng, provider, history)
        if history["update"] == stop_at:
            raise InterruptedError
    monkeypatch.setattr(train.v9_run, "save_state", interrupt)
    with pytest.raises(InterruptedError):
        run("cut")
    monkeypatch.setattr(train.v9_run, "save_state", save)
    resumed = run("cut", resume=True)
    for field in train.KICKSTART_LOG_FIELDS + ["policy_loss", "return_mean", "lr_actor", "lr_critic"]:
        assert [r[field] for r in full["train_rows"]] == [r[field] for r in resumed["train_rows"]]
    assert all(torch.equal(v, _weights(resumed)[k]) for k, v in _weights(full).items())


@pytest.mark.parametrize("run_name,expected", [("v9_kickstart_smoke", 5), ("v9_smoke", 1)])
def test_best_val_only_after_the_guide_is_off(run, monkeypatch, run_name, expected):
    """U is lowest at update 1 (guided) and, from update 4 (lambda = 0) on, at update 5."""
    u_by_update = iter([90., 10., 20., 30., 50., 40., 60.])          # updates 0..6

    def fake_evaluate(agent, episode_rows, **kw):
        u = next(u_by_update)
        episode_rows.extend(dict(scenario_id=str(i), instance="I0", U=u, OT=0., move_penalty_min=0., W=0., steps=1,
                                 **dict.fromkeys(PLAN_KPIS, 0.)) for i in range(4))
        return {k: 0.0 for k in train.PLAN_VAL_LOG_FIELDS}
    monkeypatch.setattr(train, "evaluate", fake_evaluate)
    result = run("best_" + run_name, run_name, eval_every=1)
    assert len(result["val_rows"]) == 7                               # every validation is still logged
    assert result["best_val_update"] == expected


def test_wrong_settings_are_refused(run):
    with pytest.raises(ValueError):
        run("a", "v9_smoke", kickstart=True)
    with pytest.raises(ValueError):
        run("b", kickstart=False)
    with pytest.raises(ValueError):
        run("c", kickstart_end=6)                                    # no self-learning phase left
    with pytest.raises(ValueError, match="kickstart_full_gap"):
        run("d", kickstart_full_gap=0.)
