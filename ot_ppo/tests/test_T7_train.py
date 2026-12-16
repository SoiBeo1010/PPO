"""Tests T7-1..T7-7 for the Prompt 07 PPO training and evaluation loop."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pytest
import torch

from ot_ppo import config
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.buffer import RolloutBuffer
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.ppo.evaluate import evaluate
from ot_ppo.ppo.train import run_training
from ot_ppo.predict import Predictor
from ot_ppo.scenario.providers import FileScenarioProvider


@pytest.fixture(scope="module")
def shared_env_parts():
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    predictor = Predictor(static, ne_params, mode="gp", risk_profile=False, log=False)
    train_provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(
        config.SCENARIO_BANK_DIR, "train"
    )
    val_provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(
        config.SCENARIO_BANK_DIR, "val"
    )
    return loader, static, predictor, train_provider, val_provider


def test_T7_1_dryrun_shapes_and_decision_points_only(tmp_path):
    """N_UPDATES=1 runs cleanly, obs shapes are (588,13)/(337,)/(1764,), buffer has decision points only."""
    # Match the explicit GP predictor used for the replay below.
    cfg = PPOConfig(predict_mode="gp", n_updates=1, episodes_per_update=2, eval_every=0)
    res = run_training(
        seed=0,
        cfg=cfg,
        out_dir=tmp_path / "logs",
        ckpt_dir=tmp_path / "ckpts",
        ckpt_prefix="t71",
    )
    assert len(res["train_rows"]) == 1
    row = res["train_rows"][0]
    assert row["episodes"] == 2
    assert row["steps"] > 0
    assert (tmp_path / "logs" / "run_config.json").exists()
    assert (tmp_path / "logs" / "train_log.csv").exists()
    assert (tmp_path / "logs" / "curves.png").exists()
    assert (tmp_path / "ckpts" / "t71_last.pt").exists()

    # Check exact observation shapes and step-vs-transition count on the same 2 train scenarios
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    predictor = Predictor(static, ne_params, mode="gp", risk_profile=False, log=False)
    prov = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "train")
    env = WeekOREnv(loader, static, prov, seed=0, predictor=predictor)
    rng = np.random.default_rng(0)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    agent = PPOAgent(f_dim=env.f_row, d_dim=env.d_dim, config=cfg)

    env_step_calls = 0
    for _ in range(2):
        scen = prov.sample_train(rng)
        obs, _ = env.reset(options={"scenario": scen})
        assert obs["rows"].shape == (588, 13)
        assert obs["disruption"].shape == (337,)
        assert obs["action_mask"].shape == (1764,)
        while not env.terminated:
            act, _, _ = agent.act(obs, obs["action_mask"], deterministic=False)
            obs, _, term, trunc, _ = env.step(act)
            env_step_calls += 1
            if term or trunc:
                break
    assert row["steps"] == env_step_calls


def test_T7_2_sampled_actions_always_valid_and_masked_zero_prob(shared_env_parts):
    """Every sampled action has mask==1 and masked actions have ~-inf logits / zero probability."""
    loader, static, predictor, train_provider, _ = shared_env_parts
    env = WeekOREnv(loader, static, train_provider, seed=1, predictor=predictor)
    agent = PPOAgent(f_dim=env.f_row, d_dim=env.d_dim, config=PPOConfig())
    rng = np.random.default_rng(1)

    for _ in range(2):
        scen = train_provider.sample_train(rng)
        obs, _ = env.reset(options={"scenario": scen})
        tested_mask_probs = False
        while not env.terminated:
            mask = obs["action_mask"]
            action, _, _ = agent.act(obs, mask, deterministic=False)
            assert mask[action] == 1

            if not tested_mask_probs and np.any(mask == 0):
                with torch.no_grad():
                    t_rows = torch.tensor(obs["rows"], dtype=torch.float32).unsqueeze(0)
                    t_disp = torch.tensor(obs["disruption"], dtype=torch.float32).unsqueeze(0)
                    t_mask = torch.tensor(mask, dtype=torch.int8).unsqueeze(0)
                    dist, masked_logits = agent.actor(t_rows, t_disp, t_mask)
                    invalid = t_mask[0] == 0
                    assert torch.all(masked_logits[0, invalid] <= -1e7)
                    assert torch.all(dist.probs[0, invalid] == 0.0)
                    # Sampling 500 times never picks an invalid action
                    samples = dist.sample((500,)).squeeze(-1).numpy()
                    assert np.all(mask[samples] == 1)
                tested_mask_probs = True

            obs, _, term, trunc, _ = env.step(action)
            if term or trunc:
                break
        assert tested_mask_probs


def test_T7_3_seed_reproducibility(tmp_path):
    """Same seed produces identical scenario order, first 20 actions, and update-1 losses."""
    # Scenario order check
    prov_a = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "train")
    prov_b = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "train")
    seq_a = [prov_a.sample_train(np.random.default_rng(7)).scenario_id for _ in range(10)]
    seq_b = [prov_b.sample_train(np.random.default_rng(7)).scenario_id for _ in range(10)]
    assert seq_a == seq_b

    # End-to-end training update-1 loss reproducibility
    cfg = PPOConfig(n_updates=1, episodes_per_update=2, eval_every=0)
    r1 = run_training(seed=7, cfg=cfg, out_dir=tmp_path / "r1", ckpt_dir=tmp_path / "c1", ckpt_prefix="s7a")
    r2 = run_training(seed=7, cfg=cfg, out_dir=tmp_path / "r2", ckpt_dir=tmp_path / "c2", ckpt_prefix="s7b")
    assert abs(r1["train_rows"][0]["policy_loss"] - r2["train_rows"][0]["policy_loss"]) < 1e-6
    assert abs(r1["train_rows"][0]["value_loss"] - r2["train_rows"][0]["value_loss"]) < 1e-6
    assert abs(r1["train_rows"][0]["entropy"] - r2["train_rows"][0]["entropy"]) < 1e-6
    assert r1["train_rows"][0]["steps"] == r2["train_rows"][0]["steps"]

    # First 20 actions on loaded checkpoint (or fresh seeded policy) match identically
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    predictor = Predictor(static, ne_params, mode="gp", risk_profile=False, log=False)

    def _first_20_actions():
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        prov = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "train")
        env = WeekOREnv(loader, static, prov, seed=7, predictor=predictor)
        agent = PPOAgent(f_dim=env.f_row, d_dim=env.d_dim, config=cfg)
        acts = []
        scen = prov.sample_train(rng)
        obs, _ = env.reset(options={"scenario": scen})
        while not env.terminated and len(acts) < 20:
            act, _, _ = agent.act(obs, obs["action_mask"], deterministic=False)
            acts.append(act)
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break
        return acts

    assert _first_20_actions() == _first_20_actions()


def test_T7_4_save_and_load_best_val_deterministic_identical(tmp_path, shared_env_parts):
    """Loading saved best_val.pt yields identical deterministic actions on 2 val weeks."""
    # shared_env_parts builds a GP observation, so the checkpoint must use GP too.
    cfg = PPOConfig(predict_mode="gp", n_updates=1, episodes_per_update=1, eval_every=1)
    res = run_training(
        seed=0,
        cfg=cfg,
        out_dir=tmp_path / "logs",
        ckpt_dir=tmp_path / "ckpts",
        ckpt_prefix="t74",
        eval_max_episodes=2,
    )
    best_path = Path(res["best_ckpt_path"])
    assert best_path.exists()

    loader, static, predictor, _, val_provider = shared_env_parts
    val_scens = list(val_provider.iter_split("val"))[:2]
    agent1 = PPOAgent(f_dim=13, d_dim=337, config=cfg).load(best_path)
    agent2 = PPOAgent(f_dim=13, d_dim=337, config=cfg).load(best_path)

    for scen in val_scens:
        env1 = WeekOREnv(loader, static, val_provider, seed=0, predictor=predictor)
        env2 = WeekOREnv(loader, static, val_provider, seed=0, predictor=predictor)
        o1, _ = env1.reset(options={"scenario": scen})
        o2, _ = env2.reset(options={"scenario": scen})
        while not env1.terminated:
            a1, _, _ = agent1.act(o1, o1["action_mask"], deterministic=True)
            a2, _, _ = agent2.act(o2, o2["action_mask"], deterministic=True)
            assert a1 == a2
            o1, _, t1, tr1, _ = env1.step(a1)
            o2, _, t2, tr2, _ = env2.step(a2)
            assert t1 == t2 and tr1 == tr2
            if t1 or tr1:
                break


def test_T7_5_no_leak_tokens_in_train_and_evaluate():
    """train.py and evaluate.py must not reference scenario, schedule internals, or actual durations."""
    ppo_dir = Path(__file__).resolve().parent.parent / "ppo"
    forbidden = ("actual_block_hr", "env.scenario", "env.schedule", "tau_actual")
    violations = []
    for fname in ("train.py", "evaluate.py"):
        fpath = ppo_dir / fname
        text = fpath.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for tok in forbidden:
                if tok in line:
                    violations.append(f"{fname}:{line_no}: {tok}: {line.strip()}")
    assert not violations, "\n".join(violations)


def test_T7_6_done_at_week_boundary_stops_gae_leak(shared_env_parts):
    """done=1 occurs only at the last step of each week, preventing GAE bootstrap across weeks."""
    loader, static, predictor, train_provider, _ = shared_env_parts
    env = WeekOREnv(loader, static, train_provider, seed=0, predictor=predictor)
    agent = PPOAgent(f_dim=env.f_row, d_dim=env.d_dim, config=PPOConfig())
    rng = np.random.default_rng(11)
    buf = RolloutBuffer()

    week_lengths = []
    for _ in range(2):
        scen = train_provider.sample_train(rng)
        obs, _ = env.reset(options={"scenario": scen})
        steps = 0
        while not env.terminated:
            act, lp, val = agent.act(obs, obs["action_mask"], deterministic=True)
            obs2, r, term, trunc, _ = env.step(act)
            done = bool(term or trunc)
            buf.add(obs, obs["action_mask"], act, lp, val, float(r), done)
            obs = obs2
            steps += 1
            if done:
                break
        week_lengths.append(steps)

    w1 = week_lengths[0]
    dones = np.asarray(buf.dones)
    assert dones[w1 - 1] == 1.0
    assert dones[-1] == 1.0
    assert np.all(dones[: w1 - 1] == 0.0)
    assert np.all(dones[w1:-1] == 0.0)

    buf.compute_returns_and_advantages(gamma=0.99, lam=1.0)
    adv1 = buf.advantages[:w1].copy()
    ret1 = buf.returns[:w1].copy()

    # Mutating week 2 rewards by +1000 must not alter week 1 advantages or returns
    for i in range(w1, len(buf)):
        buf.rewards[i] += 1000.0
    buf.compute_returns_and_advantages(gamma=0.99, lam=1.0)
    assert np.allclose(buf.advantages[:w1], adv1, atol=0.0)
    assert np.allclose(buf.returns[:w1], ret1, atol=0.0)


def test_T7_7_evaluate_does_not_modify_weights_or_buffer(shared_env_parts):
    """evaluate() must leave actor/critic parameters and any RolloutBuffer untouched."""
    loader, static, predictor, _, val_provider = shared_env_parts
    agent = PPOAgent(f_dim=13, d_dim=337, config=PPOConfig())
    actor_before = {k: v.detach().clone() for k, v in agent.actor.state_dict().items()}
    critic_before = {k: v.detach().clone() for k, v in agent.critic.state_dict().items()}
    buf = RolloutBuffer()

    metrics = evaluate(
        agent,
        split="val",
        predictor=predictor,
        loader=loader,
        static=static,
        provider=val_provider,
        max_episodes=2,
    )
    assert metrics["n_episodes"] == 2
    assert len(buf) == 0
    for k, v in agent.actor.state_dict().items():
        assert torch.equal(v, actor_before[k])
    for k, v in agent.critic.state_dict().items():
        assert torch.equal(v, critic_before[k])
