"""
ppo/buffer.py – RolloutBuffer and GAE computation.

Stores full transitions:
  obs (rows, row_valid, disruption), action_mask, action, log_prob, value, reward, done.
Computes Generalized Advantage Estimation (GAE):
  delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
  A_hat_t = sum_l (gamma * lambda)^l * delta_{t+l}
  Q_t = A_hat_t + V_old(s_t)
"""

from __future__ import annotations

from typing import Dict, Generator, List, Tuple
import numpy as np
import torch


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lam: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Generalized Advantage Estimation (GAE).

    Parameters
    ----------
    rewards : array [N]
    values : array [N]
    dones : array [N] (1.0 if step terminated episode, 0.0 otherwise)
    gamma : discount factor
    lam : GAE lambda parameter (default 1.0)

    Returns
    -------
    advantages : array [N]
    returns : array [N] where Q_t = A_hat_t + V(s_t)
    """
    N = len(rewards)
    advantages = np.zeros(N, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(N)):
        if dones[t] > 0.5:
            next_val = 0.0
            last_gae = 0.0
        else:
            next_val = values[t + 1] if t + 1 < N else 0.0

        delta = rewards[t] + gamma * next_val * (1.0 - dones[t]) - values[t]
        last_gae = delta + gamma * lam * (1.0 - dones[t]) * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


class RolloutBuffer:
    """
    Rollout buffer storing transitions for complete episodes.
    Excludes forced placement steps.
    """

    def __init__(self):
        self.rows: List[np.ndarray] = []
        self.row_valid: List[np.ndarray] = []
        self.disruption: List[np.ndarray] = []
        self.action_masks: List[np.ndarray] = []
        self.guides: List[np.ndarray] = []      # plans that match OpenHeu (all zero: no guide)
        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[float] = []

        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None
        self._cached_device: torch.device | None = None
        self._cached_tensors: tuple[torch.Tensor, ...] | None = None

    def add(
        self,
        obs: Dict[str, np.ndarray],
        action_mask: np.ndarray,
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        """Store a single transition."""
        self.rows.append(np.array(obs["rows"], dtype=np.float32))
        self.row_valid.append(np.array(obs["row_valid"], dtype=np.int8))
        self.disruption.append(np.array(obs["disruption"], dtype=np.float32))
        self.action_masks.append(np.array(action_mask, dtype=np.int8))
        self.guides.append(np.array(obs.get("guide", np.zeros_like(action_mask)), dtype=np.int8))
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(1.0 if done else 0.0)
        self._cached_tensors = None

    def __len__(self) -> int:
        return len(self.actions)

    def compute_returns_and_advantages(self, gamma: float = 0.99, lam: float = 1.0) -> None:
        """Compute GAE advantages and target returns."""
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        self.advantages, self.returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            gamma=gamma,
            lam=lam,
        )
        self._cached_tensors = None

    def get_minibatch_generator(
        self, minibatch_size: int, device: torch.device, *, normalize_advantage: bool = True
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Yield randomized minibatches for PPO update epochs.
        """
        N = len(self)
        if N == 0:
            return

        indices = np.random.permutation(N)

        # Convert entire buffer to tensors once per update & reuse across all PPO epochs
        if self._cached_tensors is None or self._cached_device != device:
            self._cached_tensors = (
                torch.as_tensor(np.stack(self.rows), dtype=torch.float32, device=device),
                torch.as_tensor(np.stack(self.row_valid), dtype=torch.int8, device=device),
                torch.as_tensor(np.stack(self.disruption), dtype=torch.float32, device=device),
                torch.as_tensor(np.stack(self.action_masks), dtype=torch.int8, device=device),
                torch.as_tensor(np.stack(self.guides), dtype=torch.bool, device=device),
                torch.as_tensor(np.asarray(self.actions, dtype=np.int64), dtype=torch.long, device=device),
                torch.as_tensor(np.asarray(self.log_probs, dtype=np.float32), dtype=torch.float32, device=device),
                torch.as_tensor(self.returns, dtype=torch.float32, device=device),
                torch.as_tensor(self.advantages, dtype=torch.float32, device=device),
            )
            self._cached_device = device
        (
            t_rows,
            t_row_valid,
            t_disruption,
            t_masks,
            t_guides,
            t_actions,
            t_old_log_probs,
            t_returns,
            t_advantages,
        ) = self._cached_tensors

        start = 0
        while start < N:
            batch_idx = indices[start : start + minibatch_size]
            start += minibatch_size

            # Normalize advantage within minibatch
            batch_adv = t_advantages[batch_idx]
            if normalize_advantage and len(batch_adv) > 1:
                batch_adv = (batch_adv - batch_adv.mean()) / (batch_adv.std() + 1e-8)

            yield {
                "rows": t_rows[batch_idx],
                "row_valid": t_row_valid[batch_idx],
                "disruption": t_disruption[batch_idx],
                "action_mask": t_masks[batch_idx],
                "guide": t_guides[batch_idx],
                "actions": t_actions[batch_idx],
                "old_log_probs": t_old_log_probs[batch_idx],
                "returns": t_returns[batch_idx],
                "advantages": batch_adv,
            }

    def clear(self) -> None:
        """Clear the rollout buffer."""
        self.rows.clear()
        self.row_valid.clear()
        self.disruption.clear()
        self.action_masks.clear()
        self.guides.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()
        self.advantages = None
        self.returns = None
        self._cached_tensors = None
        self._cached_device = None
