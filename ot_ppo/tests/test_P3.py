"""
tests/test_P3.py – P3: Generalized Advantage Estimation (GAE) Verification.

Tests:
1. Hand-calculated 4-step sequence verification.
2. With lambda = 1.0, A_hat = Q_MC - V_old(s).
3. With done = 1.0, no bootstrap from future states.
"""

import numpy as np
import pytest
from ot_ppo.ppo.buffer import compute_gae


def test_p3_hand_calculated_4_step():
    rewards = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    values = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    dones = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    gamma = 0.99
    lam = 0.95

    advs, returns = compute_gae(rewards, values, dones, gamma=gamma, lam=lam)

    # Step 3 (done = 1):
    # delta_3 = 4.0 - 3.5 = 0.5
    # A_3 = 0.5
    assert abs(advs[3] - 0.5) < 1e-5

    # Step 2:
    # delta_2 = 3.0 + 0.99 * 3.5 - 2.5 = 3.965
    # A_2 = 3.965 + 0.99 * 0.95 * 0.5 = 4.43525
    assert abs(advs[2] - 4.43525) < 1e-4

    # Step 1:
    # delta_1 = 2.0 + 0.99 * 2.5 - 1.5 = 2.975
    # A_1 = 2.975 + 0.9405 * 4.43525 = 7.1463526
    assert abs(advs[1] - 7.14635) < 1e-3

    # Returns Q_t = A_t + V_t
    assert np.allclose(returns, advs + values, atol=1e-6)


def test_p3_lambda_one_equals_mc_return_minus_v():
    """When lambda = 1.0, GAE advantage must be exactly Q_MC - V."""
    rewards = np.array([1.0, -0.5, 2.0, 0.0, 3.0], dtype=np.float32)
    values = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)
    dones = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    gamma = 0.99
    lam = 1.0

    advs, returns = compute_gae(rewards, values, dones, gamma=gamma, lam=lam)

    # Compute Monte Carlo discounted returns manually
    q_mc = np.zeros(5, dtype=np.float32)
    running_q = 0.0
    for t in reversed(range(5)):
        running_q = rewards[t] + gamma * running_q
        q_mc[t] = running_q

    expected_adv = q_mc - values
    assert np.allclose(advs, expected_adv, atol=1e-5), f"Diff: {advs - expected_adv}"
    assert np.allclose(returns, q_mc, atol=1e-5)


def test_p3_done_boundary_no_bootstrap():
    """Done = 1 must strictly reset future bootstrap."""
    rewards = np.array([1.0, 2.0, 10.0, 10.0], dtype=np.float32)
    values = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    # Episode 1 ends at step 1 (done=1.0)
    dones = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    gamma = 0.9
    lam = 1.0

    advs, returns = compute_gae(rewards, values, dones, gamma=gamma, lam=lam)

    # Step 1 is end of episode: Q_1 = r_1 = 2.0, adv_1 = 2.0 - 1.0 = 1.0
    assert abs(advs[1] - 1.0) < 1e-5
    # Step 0: Q_0 = 1.0 + 0.9 * 2.0 = 2.8, adv_0 = 2.8 - 1.0 = 1.8
    assert abs(advs[0] - 1.8) < 1e-5
    # Step 0 must NOT receive any reward from step 2 or 3
