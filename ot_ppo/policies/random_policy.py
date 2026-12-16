"""
policies/random_policy.py – Random policy for benchmarking.

Selects uniformly at random among all valid (mask=1) actions.
"""

from __future__ import annotations

import numpy as np
from typing import Optional


class RandomPolicy:
    """
    Selects a uniformly random valid action given the action mask.

    Parameters
    ----------
    seed : int, optional
    """

    def __init__(self, seed: Optional[int] = None):
        self._rng = np.random.default_rng(seed)

    def select_action(self, action_mask_flat: np.ndarray) -> int:
        """
        Parameters
        ----------
        action_mask_flat : np.ndarray shape [omega_max * 3], dtype int8
            1 = valid, 0 = masked.

        Returns
        -------
        int : chosen action index
        """
        valid_indices = np.where(action_mask_flat == 1)[0]
        if len(valid_indices) == 0:
            # Fallback: return 0 (environment will handle forced placement)
            return 0
        return int(self._rng.choice(valid_indices))

    def reset(self) -> None:
        """Called at the start of each episode (no-op for random policy)."""
        pass

    def select(self, observation: dict) -> int:
        return self.select_action(np.asarray(observation["action_mask"]))
