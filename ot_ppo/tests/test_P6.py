"""
tests/test_P6.py – P6: Checkpoint Save and Load Verification.

Verifies that saving and loading an agent preserves identical action probabilities on the same observation.
"""

import numpy as np
import torch
import pytest
from pathlib import Path
from ot_ppo.ppo.agent import PPOAgent


def test_p6_checkpoint_save_and_load(tmp_path):
    f_dim = 10
    d_dim = 32
    omega_max = 12

    agent1 = PPOAgent(f_dim=f_dim, d_dim=d_dim)

    # Sample observation
    rows = np.random.randn(omega_max, f_dim).astype(np.float32)
    row_valid = np.ones(omega_max, dtype=np.int8)
    disruption = np.random.randn(d_dim).astype(np.float32)
    obs = {"rows": rows, "row_valid": row_valid, "disruption": disruption}
    mask = np.random.randint(0, 2, size=(omega_max * 3,)).astype(np.int8)
    mask[0] = 1  # ensure at least 1 valid

    # Evaluate before save
    t_rows = torch.tensor(rows).unsqueeze(0)
    t_d = torch.tensor(disruption).unsqueeze(0)
    t_mask = torch.tensor(mask).unsqueeze(0)
    dist1, logits1 = agent1.actor(t_rows, t_d, t_mask)
    probs1 = dist1.probs.detach().numpy()

    # Save
    ckpt_path = tmp_path / "test_checkpoint.pt"
    agent1.save(ckpt_path)
    assert ckpt_path.exists()

    # Load into brand new agent
    agent2 = PPOAgent(f_dim=f_dim, d_dim=d_dim)
    agent2.load(ckpt_path)

    dist2, logits2 = agent2.actor(t_rows, t_d, t_mask)
    probs2 = dist2.probs.detach().numpy()

    assert np.allclose(probs1, probs2, atol=1e-7), "Loaded agent action probabilities differed!"
    assert np.allclose(logits1.detach().numpy(), logits2.detach().numpy(), atol=1e-7)
