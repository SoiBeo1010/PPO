"""
tests/test_P2.py – P2: Policy Ratio & KL at Initial Minibatch (Prompt 02 Section 5).

Verifies that at the first minibatch of the first update epoch:
  - Policy ratio rho_t = exp(log pi_theta - log pi_old) is exactly 1.0 (error < 1e-6).
  - approx_kl is approximately 0.0.
"""

import torch
import numpy as np
from ot_ppo.ppo.networks import Actor
from ot_ppo.ppo.agent import PPOAgent


def test_p2_ratio_and_kl_at_initial_update():
    f_dim = 10
    d_dim = 32
    omega_max = 20
    B = 32

    agent = PPOAgent(f_dim=f_dim, d_dim=d_dim)

    # Synthetic batch of transitions
    rows = torch.randn(B, omega_max, f_dim)
    row_valid = torch.ones(B, omega_max, dtype=torch.int8)
    disruption = torch.randn(B, d_dim)
    action_mask = torch.ones(B, omega_max * 3, dtype=torch.int8)

    with torch.no_grad():
        dist, _ = agent.actor(rows, disruption, action_mask)
        actions = dist.sample()
        old_log_probs = dist.log_prob(actions)

    # First minibatch evaluation before optimizer step
    new_log_probs, _, _ = agent.evaluate_actions(
        rows=rows,
        row_valid=row_valid,
        disruption=disruption,
        action_mask=action_mask,
        actions=actions,
    )

    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()

    # Checks
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6), (
        f"Initial ratio not close to 1.0: max diff = {(ratio - 1.0).abs().max().item()}"
    )
    assert abs(approx_kl) < 1e-6, f"Initial approx_kl too large: {approx_kl}"
