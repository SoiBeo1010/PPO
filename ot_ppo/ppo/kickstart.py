"""Kickstarting: the Open scheduling heuristic guides PPO early in training.

    loss_actor = loss_PPO + lambda(k) * loss_guide
    loss_guide = -log( sum of pi_PPO(a|s) over the actions Open considers best )
    lambda(k)  = ceiling(k) * c_tb(k)

Open only appears in the loss: every rollout action is still sampled from PPO.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.ppo.config_ppo import KICKSTART_FULL_GAP


def open_action_set(rows: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Boolean [B, Omega*3]: actions tied for best under OpenSchedulingPolicy (lowest-row tie-break removed)."""
    b, omega, _ = rows.shape
    valid = (action_mask > 0.5).view(b, omega, 3)
    if not bool(valid.flatten(1).any(1).all()):
        raise RuntimeError("Decision state without a valid action")
    keep = valid.clone()
    keep[..., 2] = False                                    # m3 only when no m1/m2 exists on any row
    candidates = torch.where(keep.flatten(1).any(1).view(b, 1, 1), keep, valid)
    release = rows[..., 0].unsqueeze(-1).expand(-1, -1, 3)
    earliest = release.masked_fill(~candidates, float("inf")).flatten(1).amin(1).view(b, 1, 1)
    tied = candidates & (release == earliest)
    strategy = tied.any(1).float().argmax(1)                # tie on G: m1 before m2
    tied = tied & torch.nn.functional.one_hot(strategy, 3).bool().unsqueeze(1)
    return tied.reshape(b, omega * 3)


def guide_loss(masked_logits: torch.Tensor, open_set: torch.Tensor) -> torch.Tensor:
    """-log of the probability PPO puts on Open's action set, per state (>= 0). 0 (no guide) where the set is empty."""
    guided = open_set.any(-1)
    logp = torch.log_softmax(masked_logits[guided], dim=-1)
    out = masked_logits.new_zeros(len(masked_logits))
    out[guided] = -torch.logsumexp(logp.masked_fill(~open_set[guided], float("-inf")), dim=-1)
    return out


def loss_clarity(u_ppo, u_open, full_gap: float = KICKSTART_FULL_GAP) -> float:
    """Scale the relative excess PPO cost on paired weeks to [0, 1]."""
    if not math.isfinite(full_gap) or full_gap <= 0:
        raise ValueError("The full guidance gap must be finite and positive")
    ppo = np.asarray(u_ppo, dtype=float)
    baseline = np.asarray(u_open, dtype=float)
    if (ppo.ndim != 1 or ppo.shape != baseline.shape or ppo.size < 2
            or not np.isfinite(ppo).all() or not np.isfinite(baseline).all()):
        raise ValueError("The PPO-Open gap needs at least two finite paired weeks")
    open_mean = float(baseline.mean())
    if open_mean < 0:
        raise ValueError("The mean Open cost must be nonnegative")
    excess_cost = float((ppo - baseline).mean())
    if excess_cost <= 0:
        return 0.0
    if open_mean == 0:
        return 1.0
    return min(1.0, (excess_cost / open_mean) / full_gap)


def smooth(previous: float | None, c: float, keep: float) -> float:
    """Step 2: c_tb(k) = keep * c_tb(k-1) + (1-keep) * c(k); c_tb(1) = c(1)."""
    return c if previous is None else keep * previous + (1.0 - keep) * c


def ceiling(update: int, hold: int, end: int) -> float:
    """Step 3: 1 up to update ``hold``, linear to 0 at update ``end``, then 0."""
    return min(1.0, max(0.0, (end - update) / (end - hold)))


def open_week_u(env, scenario, policy=None) -> float:
    """Weekly cost U of Open on one scenario (same KPI as PPO). ``env`` needs no predictor: Open never reads it."""
    policy = policy or OpenSchedulingPolicy(env.omega_max)
    obs, _ = env.reset(options={"scenario": scenario})
    while not env.terminated:
        obs, *_ = env.step(policy.select(obs))
    return float(env.episode_kpis()["U_final_min"])
