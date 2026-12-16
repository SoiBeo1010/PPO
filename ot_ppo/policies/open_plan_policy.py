"""OpenHeu on the plans of ``PlanOREnv``.

It keeps its own choice (r, h, m); the placed NE stay (k0) when that choice exists in both forms. When no plan matches,
its rule is applied to the plans that remain: earliest start, m1 before m2, m3 only as last resort.
"""

import numpy as np

from ot_ppo.env.plan_env import PLAN_FEATURES

G, M2, M3, K1 = (PLAN_FEATURES.index(n) for n in ("slot_start", "m2", "m3", "k1"))


class OpenPlanPolicy:
    def select(self, observation: dict) -> int:
        valid = np.flatnonzero(np.asarray(observation["action_mask"]))
        if len(valid) == 0:
            raise RuntimeError("No valid action")
        rows, guide = np.asarray(observation["rows"]), np.asarray(observation["guide"])
        keep = valid[guide[valid] > 0]
        if len(keep):
            return int(min(keep.tolist(), key=lambda a: (rows[a, K1], rows[a, G], a)))
        return int(min(valid.tolist(), key=lambda a: (rows[a, M3], rows[a, G], rows[a, M2], rows[a, K1], a)))
