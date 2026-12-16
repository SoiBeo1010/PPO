"""Build the v8 row, disruption, and action-mask observations."""

from __future__ import annotations

import numpy as np

from ot_ppo import config
from ot_ppo.env.tuple_search import TupleInfo
from ot_ppo.env.schedule_state import ScheduleState, CaseType


def build_rows(
    tuple_infos: list[TupleInfo],
    omega_max: int,
    t: float,
    specialty: int,
    arrival_abs_hr: float,
    d_bar: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.zeros((omega_max, config.F_ROW), dtype=np.float32)
    valid = np.zeros(omega_max, dtype=np.int8)
    mask = np.zeros(omega_max * 3, dtype=np.int8)
    for info in tuple_infos:
        i = info.row_idx
        if i >= omega_max:
            continue
        valid[i] = 1
        reserve = float(info.or_id in config.RESERVED_ORS if info.is_reserve is None else info.is_reserve)
        rows[i] = np.asarray([
            (info.G - t) / 24.0,
            (info.C - t) / 24.0,
            max(-1.0, min(1.0, info.O_r / 10.0)),
            max(-1.0, min(1.0, info.O_h / 10.0)),
            reserve,
            (info.G - arrival_abs_hr) / 24.0,
            len(info.I_next) / 10.0,
            1.0 if info.overlap else 0.0,
            max(0.0, min(1.0, info.delta / 10.0)),   # m2 shift (0 when m1)
            d_bar / 10.0,
        ], dtype=np.float32)
        mask[i * 3 + 0] = 1 if info.m1_valid else 0
        mask[i * 3 + 1] = 1 if info.m2_valid else 0
        mask[i * 3 + 2] = 1 if info.m3_valid else 0
    return rows, valid, mask


def compute_omega_max(static) -> int:
    omega = 0
    for s in range(1, 28):
        ors = len([r for r in range(1, 22) if static.or_equipped(s, r) or r in (9, 21)])
        surgeons = len(static.qualified_surgeons(s))
        omega = max(omega, ors * surgeons)
    return omega


def build_disruption(
    t: float,
    d_bar: float,
    specialty: int,
    schedule: ScheduleState,
    public_breakdowns: set[int],
    ne_x_this_day: int,
    reserve_busy_count: int,
) -> np.ndarray:
    d = np.zeros(config.D_BASE, dtype=np.float32)
    day = int(t // 24)
    tau = t - 24 * day
    dow = day % 7
    d[0] = tau / 24.0
    d[1] = d_bar / 10.0
    d[2 + specialty - 1] = 1.0
    d[29] = reserve_busy_count / 2.0
    d[30] = ne_x_this_day / 30.0
    elective_remaining = sum(
        c.expected_block_hr for c in schedule.pending_cases()
        if c.case_type == CaseType.ELECTIVE
        and int(c.baseline_start_hr // 24) == day
    )
    d[31] = elective_remaining / 190.0
    d[32 + dow] = 1.0
    if dow == 6:
        next_sunday = 0.0
    else:
        next_sunday = (7 - dow) * 24.0 - tau
    d[39] = max(0.0, next_sunday) / 168.0
    return d
