"""Open scheduling heuristic used to collect GP data.

Adapted from Algorithm 2 of "A real-time reactive framework for the surgical case sequencing problem":
for the patient to schedule, evaluate every feasible (surgeon, OR) pair and take the one with the
earliest release time, starting the surgery at that time.

Mapping to the weekly MDP:
  - patient p          : the current NE (the env serves them one at a time, by arrival);
  - (surgeon, OR) pairs: rows of the observation with at least one unmasked strategy;
  - release time       : G of the row (pending electives do not block it, they are re-sequenced around p);
  - no overlap at G    : m1. Overlap: m2 (shift electives later, they stay scheduled as in constraint (32));
                         m3 (cancel) only when neither m1 nor m2 exists on any row.
Ties on G: m1 before m2, then the lowest row (the paper gives no tie rule).

Difference with GreedyEarliestPolicy: that one takes the earliest *m1* row even when an m2 row releases earlier.
"""

import numpy as np


class OpenSchedulingPolicy:
    def __init__(self, omega_max: int):
        self.omega_max = omega_max

    def select(self, observation: dict) -> int:
        valid = np.flatnonzero(np.asarray(observation["action_mask"]))
        if len(valid) == 0:
            raise RuntimeError("No valid action")
        rows = np.asarray(observation["rows"])
        keep_all = valid[valid % 3 != 2]          # m1 / m2: no elective is dropped by choice
        candidates = keep_all if len(keep_all) else valid
        return int(min(candidates.tolist(), key=lambda a: (float(rows[a // 3, 0]), a % 3, a // 3)))
