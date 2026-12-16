"""v8 reward U per reward v3: U = OT + lambda_C * CL + lambda_W * W (W includes Q(S)).

R_t = -[U(S_{t+1}) - U(S_t)] / 60, where S_{t+1} is the next decision state (or the final state after the
week is settled). OT and W are the "known" versions (see ScheduleState.overtime_ot_known / wait_w_known).
Mode "immediate" (P04c: U = OT + CL, S_t+ at the same time) is kept for regression only.
"""

from __future__ import annotations

from ot_ppo import config
from ot_ppo.env.schedule_state import ScheduleState


def compute_U(schedule: ScheduleState, t0: float, t1: float,
              t_now: float | None = None, w_weight: float | None = None,
              cl_weight: float | None = None, waiting=()) -> float:
    """U(S) in minutes. With ``t_now``: OT_known + lambda_C * CL + lambda_W * W_known (reward v3),
    ``waiting`` = Q(S). Without: OT + CL as in P04c."""
    cl_min = schedule.cancellation_cl() * 60.0
    if t_now is None:
        return schedule.overtime_ot(t0, t1) * 60.0 + cl_min
    w = config.W_REWARD_WEIGHT if w_weight is None else w_weight
    lc = config.CL_REWARD_WEIGHT if cl_weight is None else cl_weight
    return (schedule.overtime_ot_known(t0, t1, t_now) * 60.0 + lc * cl_min
            + w * schedule.wait_w_known(t_now, waiting) * 60.0)


def delta_reward(
    schedule_before: ScheduleState, schedule_after: ScheduleState, t0: float, t1: float
) -> tuple[float, float]:
    """P04c helper (mode "immediate"): returns (d_ot, d_cl) in reward units; W excluded."""
    before_ot = schedule_before.overtime_ot(t0, t1) * 60.0
    before_cl = schedule_before.cancellation_cl() * 60.0
    after_ot = schedule_after.overtime_ot(t0, t1) * 60.0
    after_cl = schedule_after.cancellation_cl() * 60.0
    d_ot = -(after_ot - before_ot) / config.REWARD_SCALE_MIN
    d_cl = -(after_cl - before_cl) / config.REWARD_SCALE_MIN
    return d_ot, d_cl
