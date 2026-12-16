"""
env/reward.py – Five-component reward function.

R_t = w_util·R_util + w_ontime·R_ontime + w_wait·R_wait + w_ot·R_OT + w_cancel·R_cancel

All weights and constants come from config.py.

Assumption (recorded in ASSUMPTIONS.md):
  OT is computed per OR (not summed per case) to avoid double-counting when
  multiple cases on the same OR all end past t_close.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from ot_ppo import config
from ot_ppo.env.schedule import Schedule, CaseStatus


@dataclass
class RewardComponents:
    """Individual reward components, returned in info['reward_components']."""
    R_util: float = 0.0
    R_ontime: float = 0.0
    R_wait: float = 0.0
    R_OT: float = 0.0
    R_cancel: float = 0.0
    R_res: float = 0.0
    total: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "R_util": self.R_util,
            "R_ontime": self.R_ontime,
            "R_wait": self.R_wait,
            "R_OT": self.R_OT,
            "R_cancel": self.R_cancel,
            "R_res": self.R_res,
            "total": self.total,
        }


def compute_reward(
    G: float,
    C: float,
    d_bar: float,
    A: float,
    t_arrival: float,
    or_id: int,
    surgeon_id: int,
    schedule_before: "ScheduleSnapshot",
    schedule_after: Schedule,
    n_cancelled_by_action: int,
) -> RewardComponents:
    """
    Compute the 5-component reward for one action.

    Parameters
    ----------
    G : planned start of the NE case
    C : planned end of the NE case (= G + d_bar)
    d_bar : block duration (expected)
    A : arrival time of NE case (= t_now when NE arrived)
    t_arrival : same as A
    or_id : OR assigned to the NE case
    surgeon_id : surgeon assigned
    schedule_before : snapshot of OT before action (from ScheduleSnapshot)
    schedule_after : Schedule after transition applied
    n_cancelled_by_action : elective cases cancelled due to this action
    """
    # R_util: fraction of [G,C] inside [t_open, t_close]
    intersection = max(0.0, min(C, config.T_CLOSE) - max(G, config.T_OPEN))
    R_util = intersection / d_bar if d_bar > 0 else 0.0

    # R_ontime: 1 if all ELECTIVE cases on OR r and of surgeon h end ≤ t_close in S_{t+1} (Prompt 02b)
    # NE cases are served 24/7 and do not invalidate R_ontime.
    # If no elective cases exist on OR r or for surgeon h, R_ontime = 1.0.
    elective_or_cases = [
        c for c in schedule_after.all_cases()
        if c.is_elective() and c.or_id == or_id and c.status != CaseStatus.CANCELLED
    ]
    elective_surg_cases = [
        c for c in schedule_after.all_cases()
        if c.is_elective() and c.surgeon_id == surgeon_id and c.status != CaseStatus.CANCELLED
    ]
    relevant_elective = elective_or_cases + elective_surg_cases
    if not relevant_elective:
        R_ontime = 1.0
    else:
        R_ontime = 1.0 if all(c.end_planned_hr <= config.T_CLOSE + 1e-9 for c in relevant_elective) else 0.0

    # R_wait: -(G - A) / tau_NE, clipped to [-WAIT_CLIP, 0]
    wait = G - A
    R_wait = max(-config.WAIT_CLIP, -wait / config.TAU_NE)

    # R_OT: -(OT_after - OT_before) / d_bar (now only elective overtime)
    ot_after = schedule_after.compute_ot()
    ot_before = schedule_before.ot
    delta_ot = ot_after - ot_before
    R_OT = -delta_ot / d_bar if d_bar > 0 else 0.0

    # R_cancel: -(number of elective cancellations due to this action)
    R_cancel = -float(n_cancelled_by_action)

    # R_res: 1.0 if placed on reserve OR (OR_9, OR_21) else 0.0 (Prompt 02c)
    R_res = 1.0 if or_id in config.RESERVE_OR_IDS else 0.0

    total = (
        config.W_UTIL * R_util
        + config.W_ONTIME * R_ontime
        + config.W_WAIT * R_wait
        + config.W_OT * R_OT
        + config.W_CANCEL * R_cancel
        + config.W_RES * R_res
    )

    return RewardComponents(
        R_util=R_util,
        R_ontime=R_ontime,
        R_wait=R_wait,
        R_OT=R_OT,
        R_cancel=R_cancel,
        R_res=R_res,
        total=total,
    )


@dataclass
class ScheduleSnapshot:
    """Minimal snapshot of schedule state before an action, for reward computation."""
    ot: float

    @staticmethod
    def capture(schedule: Schedule) -> "ScheduleSnapshot":
        return ScheduleSnapshot(ot=schedule.compute_ot())
