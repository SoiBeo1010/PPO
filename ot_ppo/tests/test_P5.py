"""
tests/test_P5.py – P5: Reproducibility Verification.

Verifies that running with identical seeds produces identical logs for the first 3 updates.
"""

import numpy as np
import torch
import pytest
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.buffer import RolloutBuffer
from ot_ppo.ppo.config_ppo import PPOConfig


def _run_fixed_updates(seed: int, n_updates: int = 3):
    torch.manual_seed(seed)
    np.random.seed(seed)

    f_dim = 4
    d_dim = 6
    omega_max = 5
    cfg = PPOConfig(k_epochs=2, minibatch_size=4)
    agent = PPOAgent(f_dim=f_dim, d_dim=d_dim, config=cfg)
    buffer = RolloutBuffer()

    logs = []
    for u in range(n_updates):
        buffer.clear()
        for step in range(8):
            rows = np.random.randn(omega_max, f_dim).astype(np.float32)
            row_valid = np.ones(omega_max, dtype=np.int8)
            disruption = np.random.randn(d_dim).astype(np.float32)
            obs = {"rows": rows, "row_valid": row_valid, "disruption": disruption}
            action_mask = np.ones(omega_max * 3, dtype=np.int8)

            act, lp, val = agent.act(obs, action_mask)
            buffer.add(obs, action_mask, act, lp, val, reward=1.0, done=(step % 4 == 3))

        buffer.compute_returns_and_advantages(gamma=0.99, lam=1.0)

        p_losses = []
        for _ in range(cfg.k_epochs):
            for batch in buffer.get_minibatch_generator(cfg.minibatch_size, agent.device):
                new_lp, vals, ent = agent.evaluate_actions(
                    batch["rows"], batch["row_valid"], batch["disruption"], batch["action_mask"], batch["actions"]
                )
                ratio = torch.exp(new_lp - batch["old_log_probs"])
                loss = -(ratio * batch["advantages"]).mean()
                agent.actor_optimizer.zero_grad()
                loss.backward()
                agent.actor_optimizer.step()
                p_losses.append(loss.item())

        logs.append(float(np.mean(p_losses)))
    return logs


def test_p5_reproducibility():
    run1 = _run_fixed_updates(seed=123, n_updates=3)
    run2 = _run_fixed_updates(seed=123, n_updates=3)

    assert len(run1) == 3
    assert np.allclose(run1, run2, atol=1e-6), f"Runs differed: {run1} vs {run2}"
