"""
policies/heuristic_policy.py – Heuristic policy (Algorithm 1 from report).

Rule:
  1. Among reserve ORs (OR_9, OR_21): pick pair with smallest G; prefer m1 if
     valid, else m2.
  2. If no reserve pair available: pick pair on regular OR with smallest G;
     prefer m1 if valid, else m2.
  3. Never uses m3.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ot_ppo import config
from ot_ppo.env.actions import PairInfo


class HeuristicPolicy:
    """
    Deterministic heuristic following Algorithm 1 (NE scheduling rule).
    Does NOT use m3.
    """

    def select_action(
        self,
        pairs: List[PairInfo],
        action_mask_flat: np.ndarray,
        omega_max: int,
    ) -> int:
        """
        Parameters
        ----------
        pairs : list of PairInfo (valid rows with row_idx < omega_max)
        action_mask_flat : np.ndarray [omega_max * 3]
        omega_max : int

        Returns
        -------
        int : action index
        """
        def is_valid(row_idx: int, m_idx: int) -> bool:
            flat_idx = row_idx * config.N_STRATEGIES + m_idx
            return bool(action_mask_flat[flat_idx]) if flat_idx < len(action_mask_flat) else False

        # Step 1: reserve ORs
        reserve_candidates = [
            p for p in pairs
            if p.or_id in config.RESERVE_OR_IDS
            and (is_valid(p.row_idx, config.M1_IDX) or is_valid(p.row_idx, config.M2_IDX))
        ]
        if reserve_candidates:
            best = min(reserve_candidates, key=lambda p: p.G)
            if is_valid(best.row_idx, config.M1_IDX):
                return best.row_idx * config.N_STRATEGIES + config.M1_IDX
            else:
                return best.row_idx * config.N_STRATEGIES + config.M2_IDX

        # Step 2: regular ORs
        regular_candidates = [
            p for p in pairs
            if p.or_id not in config.RESERVE_OR_IDS
            and (is_valid(p.row_idx, config.M1_IDX) or is_valid(p.row_idx, config.M2_IDX))
        ]
        if regular_candidates:
            best = min(regular_candidates, key=lambda p: p.G)
            if is_valid(best.row_idx, config.M1_IDX):
                return best.row_idx * config.N_STRATEGIES + config.M1_IDX
            else:
                return best.row_idx * config.N_STRATEGIES + config.M2_IDX

        # Fallback: any valid action (m3 excluded as per rule)
        for p in sorted(pairs, key=lambda x: x.G):
            for m in (config.M1_IDX, config.M2_IDX):
                if is_valid(p.row_idx, m):
                    return p.row_idx * config.N_STRATEGIES + m

        # Last resort: return first valid action from mask
        valid = np.where(action_mask_flat == 1)[0]
        if len(valid) > 0:
            return int(valid[0])
        return 0  # environment will use forced placement

    def reset(self) -> None:
        pass
