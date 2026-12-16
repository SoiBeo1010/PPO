"""Greedy earliest policy used for smoke tests and future GP data collection."""

import numpy as np


class GreedyEarliestPolicy:
    def __init__(self, omega_max: int):
        self.omega_max = omega_max

    def select(self, observation: dict) -> int:
        mask = np.asarray(observation["action_mask"])
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            raise RuntimeError("No valid action")
        rows = np.asarray(observation["rows"])
        m1_actions = valid[valid % 3 == 0]
        candidates = m1_actions if len(m1_actions) else valid
        if len(candidates) == 0:
            raise RuntimeError("No m1 or fallback action")
        def row_key(action: int):
            row = action // 3
            G_relative = float(rows[row, 0])
            return (G_relative, row)
        return min(candidates.tolist(), key=row_key)

class _GreedyStrategyPolicy(GreedyEarliestPolicy):
    """Greedy on G (smallest G - t) among the actions of the preferred strategies; used to exercise m2 / m3."""

    preferred: tuple = (0,)

    def select(self, observation: dict) -> int:
        mask = np.asarray(observation["action_mask"])
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            raise RuntimeError("No valid action")
        rows = np.asarray(observation["rows"])
        for strategy in self.preferred:
            candidates = valid[valid % 3 == strategy]
            if len(candidates):
                return int(min(candidates.tolist(), key=lambda a: (float(rows[a // 3, 0]), a // 3)))
        raise RuntimeError("No action of any preferred strategy")


class GreedyM2Policy(_GreedyStrategyPolicy):
    """When the tuple overlaps the next elective always take m2 (insert and shift); m1 otherwise."""
    preferred = (1, 0, 2)


class GreedyM3Policy(_GreedyStrategyPolicy):
    """When the tuple overlaps the next elective take m3 (insert and cancel) if the mask allows it, else m2; m1 otherwise."""
    preferred = (2, 1, 0)


class LazyM1Policy(GreedyEarliestPolicy):
    """Test-only worst-case policy for File 1 reward (R=0): picks m1 with LATEST G inside window, else earliest m2."""

    def select(self, observation: dict) -> int:
        mask = np.asarray(observation["action_mask"])
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            raise RuntimeError("No valid action")
        rows = np.asarray(observation["rows"])
        m1_actions = valid[valid % 3 == 0]
        if len(m1_actions):
            return int(max(m1_actions.tolist(), key=lambda a: (float(rows[a // 3, 0]), -(a // 3))))
        m2_actions = valid[valid % 3 == 1]
        if len(m2_actions):
            return int(min(m2_actions.tolist(), key=lambda a: (float(rows[a // 3, 0]), a // 3)))
        return int(min(valid.tolist(), key=lambda a: (float(rows[a // 3, 0]), a // 3)))
