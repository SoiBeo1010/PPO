"""
tests/test_P4.py – P4: Masked 6-Action Toy Problem Verification.

Toy problem:
- State context s in {0, 1}.
- Action space: 6 actions.
- For s = 0: valid actions are {0, 1, 2}. Optimal action is 1 (reward 1.0, others 0.0).
- For s = 1: valid actions are {3, 4, 5}. Optimal action is 4 (reward 1.0, others 0.0).
- Within <= 200 updates, policy must choose optimal action with prob > 0.90.
"""

import numpy as np
import torch
import pytest
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.buffer import RolloutBuffer
from ot_ppo.ppo.config_ppo import PPOConfig


def test_p4_masked_bandit_convergence():
    f_dim = 2
    d_dim = 2
    omega_max = 2  # 2 rows * 3 strategies = 6 actions

    cfg = PPOConfig(
        lr_actor=1e-2,
        lr_critic=1e-2,
        k_epochs=4,
        minibatch_size=16,
        entropy_coef=0.01,
        clip_eps=0.2,
    )
    agent = PPOAgent(f_dim=f_dim, d_dim=d_dim, config=cfg)
    buffer = RolloutBuffer()

    torch.manual_seed(42)
    np.random.seed(42)

    # 6 actions: row 0 has actions 0, 1, 2; row 1 has actions 3, 4, 5
    for update in range(1, 150):
        buffer.clear()

        # Generate 16 synthetic bandit steps
        for step in range(16):
            s = step % 2
            # Build observation
            rows = np.zeros((omega_max, f_dim), dtype=np.float32)
            rows[s, 0] = 1.0  # signal state s on row s
            row_valid = np.ones(omega_max, dtype=np.int8)
            disruption = np.array([float(s), 1.0 - float(s)], dtype=np.float32)
            obs = {"rows": rows, "row_valid": row_valid, "disruption": disruption}

            # Action mask:
            # s = 0 -> actions 0, 1, 2 valid (row 0)
            # s = 1 -> actions 3, 4, 5 valid (row 1)
            action_mask = np.zeros(6, dtype=np.int8)
            if s == 0:
                action_mask[:3] = 1
            else:
                action_mask[3:] = 1

            action, log_prob, value = agent.act(obs, action_mask, deterministic=False)

            # Reward: optimal is 1 for s=0, and 4 for s=1
            optimal_act = 1 if s == 0 else 4
            reward = 1.0 if action == optimal_act else 0.0

            buffer.add(
                obs=obs,
                action_mask=action_mask,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=reward,
                done=True,
            )

        buffer.compute_returns_and_advantages(gamma=0.99, lam=1.0)

        for _ in range(cfg.k_epochs):
            for batch in buffer.get_minibatch_generator(cfg.minibatch_size, agent.device):
                new_log_probs, values, entropy = agent.evaluate_actions(
                    rows=batch["rows"],
                    row_valid=batch["row_valid"],
                    disruption=batch["disruption"],
                    action_mask=batch["action_mask"],
                    actions=batch["actions"],
                )
                ratio = torch.exp(new_log_probs - batch["old_log_probs"])
                surr1 = ratio * batch["advantages"]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * batch["advantages"]
                policy_loss = -torch.min(surr1, surr2).mean() - cfg.entropy_coef * entropy.mean()
                value_loss = ((values - batch["returns"]) ** 2).mean()

                agent.actor_optimizer.zero_grad()
                policy_loss.backward()
                agent.actor_optimizer.step()

                agent.critic_optimizer.zero_grad()
                value_loss.backward()
                agent.critic_optimizer.step()

    # Test final policy probabilities
    # State s=0
    obs_0 = {
        "rows": np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        "row_valid": np.ones(2, dtype=np.int8),
        "disruption": np.array([0.0, 1.0], dtype=np.float32),
    }
    mask_0 = np.array([1, 1, 1, 0, 0, 0], dtype=np.int8)
    t_rows_0 = torch.tensor(obs_0["rows"]).unsqueeze(0)
    t_d_0 = torch.tensor(obs_0["disruption"]).unsqueeze(0)
    t_mask_0 = torch.tensor(mask_0).unsqueeze(0)
    dist_0, _ = agent.actor(t_rows_0, t_d_0, t_mask_0)
    prob_0_opt = dist_0.probs[0, 1].item()

    # State s=1
    obs_1 = {
        "rows": np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        "row_valid": np.ones(2, dtype=np.int8),
        "disruption": np.array([1.0, 0.0], dtype=np.float32),
    }
    mask_1 = np.array([0, 0, 0, 1, 1, 1], dtype=np.int8)
    t_rows_1 = torch.tensor(obs_1["rows"]).unsqueeze(0)
    t_d_1 = torch.tensor(obs_1["disruption"]).unsqueeze(0)
    t_mask_1 = torch.tensor(mask_1).unsqueeze(0)
    dist_1, _ = agent.actor(t_rows_1, t_d_1, t_mask_1)
    prob_1_opt = dist_1.probs[0, 4].item()

    assert prob_0_opt > 0.90, f"Expected prob for optimal action 1 > 0.90, got {prob_0_opt:.3f}"
    assert prob_1_opt > 0.90, f"Expected prob for optimal action 4 > 0.90, got {prob_1_opt:.3f}"
