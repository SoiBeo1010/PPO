"""Spot-level free-window enumeration for (OR, surgeon) tuples (Prompt 08B Part A).

Uses the exact 08A environment feasibility rules via ``fast_find_G(..., d_bar=0.0)`` and
reads only public schedule information (planned times, expected blocks, sigma, running
start_actual_hr, and published breakdowns).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ot_ppo import config
from ot_ppo.env.or_hours import ne_or_start_rule, reserve_at
from ot_ppo.env.schedule_state import CaseStatus, ScheduleState
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.predict.resource_index import ResourceIndex, _StaticTables, fast_find_G, get_static_tables

EPS = 1e-9
_WINDOW_STEP_EPS = 1e-6
_EMPTY_INDEX = ResourceIndex().finalize()


@dataclass
class Window:
    or_id: int
    surgeon_id: int
    k: int
    a_plan: float
    s_max: float
    f_max: float
    ahead_ids: tuple[str, ...]
    n_ahead: int
    sigma_ahead: float
    overdue: float
    seg_start: float = 0.0


def compute_running_info(
    schedule: ScheduleState | None,
    t: float,
) -> tuple[set[str], dict[int, float], dict[int, float]]:
    """Return (running_case_ids, overdue_by_or, overdue_by_surgeon) from public state at time ``t``."""
    running_ids: set[str] = set()
    overdue_or: dict[int, float] = {}
    overdue_sg: dict[int, float] = {}
    if schedule is None:
        return running_ids, overdue_or, overdue_sg
    for c in schedule.cases.values():
        if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
            running_ids.add(c.case_id)
            ov = max(0.0, t - (c.start_actual_hr + c.expected_block_hr))
            if ov > 0.0:
                if c.or_id >= 0 and ov > overdue_or.get(c.or_id, 0.0):
                    overdue_or[c.or_id] = ov
                if c.surgeon_id >= 0 and ov > overdue_sg.get(c.surgeon_id, 0.0):
                    overdue_sg[c.surgeon_id] = ov
    return running_ids, overdue_or, overdue_sg


def _continuous_s_max(
    r: int,
    h: int,
    a: float,
    f_max: float,
    tbl: _StaticTables,
    breakdowns_by_day: dict[int, set[int]],
    t_limit: float,
    or_days=None,
) -> float:
    """Latest time in [a, f_max] up to which starting remains continuously legal from ``a``."""
    morn_tbl = tbl.morn
    aft_tbl = tbl.aft
    cur = a
    after_hours_reserved_only = config.NE_AFTER_HOURS_RESERVED_ONLY
    on_call = config.ON_CALL_OUTSIDE_REGULAR

    for _ in range(64):
        if cur >= f_max - EPS:
            return f_max
        d = int(math.floor(cur / 24.0))
        dow = d % 7
        tau = cur - 24.0 * d
        is_reserved = reserve_at(r, cur, or_days)

        if not is_reserved and after_hours_reserved_only:
            close_hr = 24.0 * d + config.T_CLOSE
            cap = min(f_max, close_hr)
            if tau < 5.0 - EPS and not aft_tbl[dow][h]:
                return min(cap, 24.0 * d + 5.0)
            return cap

        if tau < 5.0 - EPS:
            if not aft_tbl[dow][h]:
                return min(f_max, 24.0 * d + 5.0)
            cur_next = 24.0 * d + 5.0
        elif tau < 10.0 - EPS:
            if not on_call:
                return min(f_max, 24.0 * d + 10.0)
            cur_next = 24.0 * d + 10.0
        else:
            nxt_day = d + 1
            cur_next = 24.0 * nxt_day
            if cur_next >= f_max - EPS:
                return f_max
            if cur_next > t_limit:
                return f_max
            nxt_dow = nxt_day % 7
            if ne_or_start_rule(r, cur_next, 0., or_days) != cur_next or r in breakdowns_by_day.get(nxt_day, ()):
                return cur_next
            if not morn_tbl[nxt_dow][h]:
                return cur_next
        if cur_next >= f_max - EPS:
            return f_max
        cur = cur_next
    return f_max


def enumerate_windows(
    index: ResourceIndex,
    r: int,
    h: int,
    t: float,
    H: float,
    static: StaticParams,
    breakdowns_by_day: dict[int, set[int]],
    *,
    _tbl: _StaticTables | None = None,
    _running_ids: set[str] | None = None,
    _overdue_or: dict[int, float] | None = None,
    _overdue_sg: dict[int, float] | None = None,
    schedule: ScheduleState | None = None,
) -> list[Window]:
    """Enumerate all continuous start-feasible free windows for spot (r, h) in [t, t + H]."""
    tbl = _tbl if _tbl is not None else get_static_tables(static)
    if schedule is not None and (_running_ids is None or _overdue_or is None or _overdue_sg is None):
        _running_ids, _overdue_or, _overdue_sg = compute_running_info(schedule, t)
    running_ids = _running_ids if _running_ids is not None else set()
    ov = max(
        (_overdue_or.get(r, 0.0) if _overdue_or is not None else 0.0),
        (_overdue_sg.get(h, 0.0) if _overdue_sg is not None else 0.0),
    )

    windows: list[Window] = []
    g = t
    horizon_end = t + H
    t_limit = t + config.LOOKAHEAD_HR
    empty_index = _EMPTY_INDEX
    if index.or_days:
        empty_index = ResourceIndex()
        empty_index.or_days = index.or_days
    entries = index.entries(r, h)
    k = 0
    seg_a: float | None = None
    seg_end = -math.inf

    for _ in range(256):
        if g > horizon_end + EPS:
            break
        a = fast_find_G(index, r, h, g, 0.0, static, breakdowns_by_day, _tbl=tbl)
        if a is None or a > horizon_end + EPS:
            break

        while seg_end <= a + EPS:
            g_seg = t if seg_a is None else seg_end + _WINDOW_STEP_EPS
            seg_a = fast_find_G(empty_index, r, h, g_seg, 0.0, static, breakdowns_by_day, _tbl=tbl)
            if seg_a is None or seg_a > a + EPS:
                seg_a = a
                seg_end = math.inf
                break
            seg_end = _continuous_s_max(r, h, seg_a, math.inf, tbl, breakdowns_by_day, t_limit, index.or_days)

        nxt = index.next_start(r, h, a)
        f_max = math.inf if nxt is None else nxt
        if not reserve_at(r, a, index.or_days) and config.NE_AFTER_HOURS_RESERVED_ONLY:
            day_a = int(math.floor(a / 24.0))
            f_max = min(f_max, 24.0 * day_a + config.T_CLOSE)

        if f_max <= a + EPS:
            g = a + _WINDOW_STEP_EPS
            continue

        s_max = _continuous_s_max(r, h, a, f_max, tbl, breakdowns_by_day, t_limit, index.or_days)
        if s_max <= a + EPS:
            g = max(a, s_max) + _WINDOW_STEP_EPS
            continue

        seen: set[str] = set()
        ahead_list: list[str] = []
        sigma_ahead = 0.0
        for start, end, sigma, cid in entries:
            if cid in seen or cid == "__virtual__":
                continue
            seen.add(cid)
            if start < a - EPS and (end > t + EPS or cid in running_ids):
                ahead_list.append(cid)
                sigma_ahead += float(sigma)

        k += 1
        windows.append(
            Window(
                or_id=r,
                surgeon_id=h,
                k=k,
                a_plan=a,
                s_max=s_max,
                f_max=f_max,
                ahead_ids=tuple(ahead_list),
                n_ahead=len(ahead_list),
                sigma_ahead=float(sigma_ahead),
                overdue=float(ov),
                seg_start=float(min(seg_a, a) if seg_a is not None else a),
            )
        )

        if s_max < f_max - EPS:
            g = s_max + _WINDOW_STEP_EPS
        else:
            if math.isinf(f_max):
                break
            g = f_max

    return windows


def enumerate_specialty_windows(
    specialty: int,
    index: ResourceIndex,
    t: float,
    H: float,
    static: StaticParams,
    breakdowns_by_day: dict[int, set[int]],
    schedule: ScheduleState | None = None,
    *,
    _tbl: _StaticTables | None = None,
    _running_info: tuple[set[str], dict[int, float], dict[int, float]] | None = None,
) -> list[Window]:
    """Enumerate all free windows across all valid (r, h) spots for ``specialty``."""
    tbl = _tbl if _tbl is not None else get_static_tables(static)
    if _running_info is None:
        _running_info = compute_running_info(schedule, t)
    running_ids, ov_or, ov_sg = _running_info
    out: list[Window] = []
    for r in tbl.spec_ors[specialty]:
        for h in tbl.spec_surgeons[specialty]:
            out.extend(
                enumerate_windows(
                    index,
                    r,
                    h,
                    t,
                    H,
                    static,
                    breakdowns_by_day,
                    _tbl=tbl,
                    _running_ids=running_ids,
                    _overdue_or=ov_or,
                    _overdue_sg=ov_sg,
                )
            )
    return out


# Re-export Numba batch kernels for backward compatibility
from ot_ppo.predict.pwait._numba_windows import (  # noqa: E402, F401
    _nb_build_all_tables,
    _nb_enumerate_all_windows,
    pack_index_for_numba,
)
