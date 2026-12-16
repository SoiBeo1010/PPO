"""P07b: training defaults, configurable rollout size, and linear learning-rate decay."""

from __future__ import annotations

import numpy as np

from ot_ppo import config
from ot_ppo.ppo import config_ppo
from ot_ppo.ppo import train as train_mod
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.buffer import RolloutBuffer
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.scenario.providers import FileScenarioProvider


def test_P07b_config_values():
    cfg = PPOConfig()
    assert (config_ppo.EPISODES_PER_UPDATE, config_ppo.N_UPDATES, config_ppo.EVAL_EVERY) == (32, 150, 25)
    assert (cfg.episodes_per_update, cfg.n_updates, cfg.eval_every) == (32, 150, 25)
    evaluations = [0] + [u for u in range(1, cfg.n_updates + 1)
                         if u % cfg.eval_every == 0 or u == cfg.n_updates]
    assert evaluations == [0, 25, 50, 75, 100, 125, 150]


def test_P07b_eight_weeks_per_update(tmp_path, monkeypatch):
    buffers: list[RolloutBuffer] = []
    sampled: list[str] = []

    class RecordingBuffer(RolloutBuffer):
        def __init__(self):
            super().__init__()
            buffers.append(self)

    original_sample = FileScenarioProvider.sample_train

    def recording_sample(self, rng):
        scen = original_sample(self, rng)
        sampled.append(scen.scenario_id)
        return scen

    monkeypatch.setattr(train_mod, "RolloutBuffer", RecordingBuffer)
    monkeypatch.setattr(FileScenarioProvider, "sample_train", recording_sample)

    cfg = PPOConfig(n_updates=1, eval_every=0, episodes_per_update=8)
    res = train_mod.run_training(seed=0, cfg=cfg, out_dir=tmp_path / "logs", ckpt_dir=tmp_path / "ckpt",
                                 ckpt_prefix="p07b")
    row = res["train_rows"][0]
    assert row["episodes"] == 8
    assert row["weeks_seen"] == 8
    assert len(sampled) == 8 + row["empty_episodes"]

    # exactly 8 done flags, the last transition closes a week
    buf = buffers[0]
    dones = np.asarray(buf.dones)
    assert len(buf) == row["steps"] > 0
    assert int(dones.sum()) == 8 and dones[-1] == 1.0

    # GAE does not cross week boundaries: changing later weeks leaves each earlier week unchanged
    buf.compute_returns_and_advantages(gamma=cfg.gamma, lam=cfg.lam)
    ends = np.flatnonzero(dones > 0.5)
    adv, ret = buf.advantages.copy(), buf.returns.copy()
    for end in ends[:-1]:
        saved = list(buf.rewards)
        for i in range(end + 1, len(buf)):
            buf.rewards[i] += 1000.0
        buf.compute_returns_and_advantages(gamma=cfg.gamma, lam=cfg.lam)
        assert np.array_equal(buf.advantages[: end + 1], adv[: end + 1])
        assert np.array_equal(buf.returns[: end + 1], ret[: end + 1])
        buf.rewards[:] = saved

    # same seed -> same scenario_id sequence of the first 8 weeks
    prov = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "train")
    rng = np.random.default_rng(0)
    again = [original_sample(prov, rng).scenario_id for _ in range(len(sampled))]
    assert again == sampled
    assert len(set(sampled[:8])) == 8


def test_P07b_linear_lr_decay_over_n_updates():
    # Direct agent scheduler used by the legacy entry point. Named v9 runs
    # set their own update-indexed learning rate in run_training.
    cfg = PPOConfig(n_updates=300)
    agent = PPOAgent(f_dim=13, d_dim=337, config=cfg)
    for u in range(0, cfg.n_updates + 1):
        lr_a = agent.actor_optimizer.param_groups[0]["lr"]
        lr_c = agent.critic_optimizer.param_groups[0]["lr"]
        expected_factor = 1 - u / 300
        assert abs(lr_a - cfg.lr_actor * expected_factor) < 1e-9, u
        assert abs(lr_c - cfg.lr_critic * expected_factor) < 1e-9, u
        if u < cfg.n_updates:
            agent.actor_optimizer.step()
            agent.critic_optimizer.step()
            agent.step_schedulers()
