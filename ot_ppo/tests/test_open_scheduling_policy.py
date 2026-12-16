"""OpenSchedulingPolicy: earliest release over all (surgeon, OR) rows."""

import numpy as np

from ot_ppo.policies.greedy_policy import GreedyEarliestPolicy
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy


def _obs(gs, masks):
    rows = np.zeros((len(gs), 10), dtype=np.float32)
    rows[:, 0] = gs
    return {"rows": rows, "action_mask": np.asarray(masks, dtype=np.int8).ravel()}


def test_earliest_release_beats_later_m1():
    obs = _obs([0.05, 0.01], [[1, 0, 0], [0, 1, 1]])
    assert OpenSchedulingPolicy(2).select(obs) == 1 * 3 + 1
    assert GreedyEarliestPolicy(2).select(obs) == 0      # the replaced rule


def test_tie_prefers_m1_then_lowest_row():
    obs = _obs([0.0, 0.0, 0.0], [[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    assert OpenSchedulingPolicy(3).select(obs) == 1 * 3


def test_m3_only_as_last_resort():
    assert OpenSchedulingPolicy(2).select(_obs([0.0, 0.05], [[0, 0, 1], [0, 1, 0]])) == 1 * 3 + 1
    assert OpenSchedulingPolicy(2).select(_obs([0.05, 0.0], [[0, 0, 1], [0, 0, 1]])) == 1 * 3 + 2
