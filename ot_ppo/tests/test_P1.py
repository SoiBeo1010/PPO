"""
tests/test_P1.py – P1: Action Masking Verification (Prompt 02 Section 5).

Tests:
1. Probabilities of masked actions (mask = 0) are exactly 0.0.
2. Log-prob and entropy contain no NaN.
3. Gradient of masked logits with respect to policy loss is 0.0.
"""

import math
import torch
import pytest
from ot_ppo.ppo.networks import Actor


def test_p1_masked_action_probability_and_nan():
    B = 2
    omega_max = 10
    f_dim = 10
    d_dim = 32
    actor = Actor(f_dim=f_dim, d_dim=d_dim)

    rows = torch.randn(B, omega_max, f_dim)
    disruption = torch.randn(B, d_dim)
    
    # Create mask where first 5 actions are valid, rest are 0
    action_mask = torch.zeros(B, omega_max * 3, dtype=torch.int8)
    action_mask[:, :5] = 1

    dist, masked_logits = actor(rows, disruption, action_mask)
    probs = dist.probs  # [B, 30]

    # 1. Masked action probabilities must be 0.0
    assert torch.all(probs[:, 5:] == 0.0), "Masked actions have non-zero probability"
    assert torch.all(probs[:, :5] > 0.0), "Valid actions must have positive probability"

    # 2. No NaN in log_probs of valid actions
    valid_actions = torch.tensor([0, 2], dtype=torch.long)
    log_probs = dist.log_prob(valid_actions)
    assert not torch.isnan(log_probs).any(), "NaN found in log_probs"
    assert not torch.isinf(log_probs).any(), "Inf found in log_probs"

    # 3. Entropy computation must have no NaN
    entropy = Actor.compute_valid_entropy(masked_logits, action_mask)
    assert not torch.isnan(entropy).any(), "NaN found in entropy"
    assert (entropy > 0).all(), "Entropy must be positive for non-degenerate valid actions"


def test_p1_masked_logits_gradient_is_zero():
    """Verify that gradients do not flow into masked logits."""
    B = 1
    omega_max = 4
    f_dim = 4
    d_dim = 8
    actor = Actor(f_dim=f_dim, d_dim=d_dim)

    rows = torch.randn(B, omega_max, f_dim)
    disruption = torch.randn(B, d_dim)
    action_mask = torch.zeros(B, omega_max * 3, dtype=torch.int8)
    action_mask[0, 0] = 1
    action_mask[0, 1] = 1  # only actions 0 and 1 valid

    # Forward
    d_expanded = disruption.unsqueeze(1).expand(-1, omega_max, -1)
    x = torch.cat([rows, d_expanded], dim=-1)
    raw_logits = actor.net(x).reshape(B, -1)
    raw_logits.retain_grad()

    masked_logits = torch.where(
        action_mask > 0.5,
        raw_logits,
        torch.full_like(raw_logits, -1e8),
    )
    dist = torch.distributions.Categorical(logits=masked_logits)
    loss = -dist.log_prob(torch.tensor([0]))
    loss.backward()

    # raw_logits grad at masked positions (2..end) should be 0.0
    grad = raw_logits.grad
    assert torch.all(grad[0, 2:] == 0.0), f"Gradient leaked into masked logits: {grad[0, 2:]}"
