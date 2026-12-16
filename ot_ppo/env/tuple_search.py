"""Tuple enumeration and the single v8 find_G implementation.

``find_G`` scans the whole schedule (simple, used by forced placement, re-planning and tests).
``enumerate_tuple_info`` builds per-OR / per-surgeon indexes once per call and runs the SAME rules through
``_find_G_core``; ``enumerate_tuple_info_reference`` is the original O(|Omega| x |cases|) version, kept so that
``test_S1`` can check that both give identical rows (Prompt 04b, speed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ot_ppo import config
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.env.or_hours import ne_or_start_rule, reserve_at
from ot_ppo.env.schedule_state import ScheduleState, CaseStatus, CaseType, WeekCase

EPS = 1e-9


@dataclass
class TupleInfo:
    or_id: int
    surgeon_id: int
    row_idx: int
    G: float
    C: float
    O_r: float
    O_h: float
    I_next: tuple[str, ...]
    overlap: bool
    m1_valid: bool
    m2_valid: bool
    m3_valid: bool
    wait_hr: float
    valid: bool = True
    delta: float = 0.0   # max(0, O_r, O_h): shift applied by m2
    is_reserve: bool | None = None


def _day_and_tau(t_abs: float) -> tuple[int, int, float]:
    day = int(math.floor(t_abs / 24.0))
    tau = t_abs - 24.0 * day
    return day, day % 7, tau


# ----------------------------------------------------------------------------------------------------------
# G search
# ----------------------------------------------------------------------------------------------------------
def _blocker(c: WeekCase, t: float, require_gap: bool):
    """(start, end, is_running) of a case that can block the new case, or None."""
    if c.status in (CaseStatus.CANCELLED, CaseStatus.COMPLETED):
        return None
    if c.status == CaseStatus.RUNNING:
        # busy until its expected end (public information), never before now
        c_start = c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr
        return (c_start, max(t, c_start + c.expected_block_hr), True)
    # PENDING: a placed NE is a hard block; a pending elective only blocks when a gap is required
    # (otherwise the overlap with it is measured as O_r / O_h and handled by m2/m3).
    if c.case_type == CaseType.ELECTIVE and not require_gap:
        return None
    return (c.start_planned_hr, c.end_planned_hr, False)


def _find_G_core(or_id, surgeon_id, t, d_bar, static, public_breakdowns, blockers,
                 or_days=None, elective_blockers=(), reserve_only=False) -> float | None:
    """Shift / Sunday / breakdown rules, then push G past every conflicting blocker; ``blockers`` are the blockers of
    the OR or of the surgeon (order and duplicates do not matter)."""
    eps = EPS
    limit_eps = t + config.LOOKAHEAD_HR + eps
    today = int(t // 24.0)
    or_broken_today = bool(public_breakdowns) and (or_id in public_breakdowns)
    on_call = config.ON_CALL_OUTSIDE_REGULAR
    after_hours_res = config.NE_AFTER_HOURS_RESERVED_ONLY
    reg_finish = config.NE_REGULAR_FINISH_BY_CLOSE
    d_bar_gt_10 = reg_finish and (d_bar > 10.0 + eps)
    is_res_21 = (or_id == 21)
    is_res_9 = (or_id == 9)
    morn_py = getattr(static, "_morn_py", None)
    aft_py = getattr(static, "_aft_py", None) if morn_py is not None else None
    has_or_days = bool(or_days)
    temp_blockers = None
    g = t

    for _ in range(2000):
        if g > limit_eps:
            return None
        day = int(g // 24.0)
        dow = day % 7
        tau = g - 24.0 * day

        # Fast inline of ne_or_start_rule + reserve_at (100% identical to or_hours.py)
        plan = or_days.get(day) if has_or_days else None
        if plan is not None and or_id in plan.broken:
            g = 24.0 * (day + 1)
            continue
        if plan is not None and g >= plan.activation and (or_id in plan.temporary or (is_res_9 and plan.sunday_or9)):
            is_res = True
        else:
            is_res = is_res_21 or (is_res_9 and dow != 6)

        if not is_res:
            can_act = (plan is not None) and (or_id in plan.temporary or (is_res_9 and plan.sunday_or9))
            if dow == 6 and not is_res_21:
                next_g = plan.activation if can_act else 24.0 * (day + 1)
                if next_g > g:
                    g = next_g
                    continue
            elif after_hours_res:
                if d_bar_gt_10:
                    next_g = plan.activation if can_act else math.inf
                    if next_g > g:
                        g = next_g
                        continue
                elif tau >= 10.0 or (reg_finish and tau + d_bar > 10.0 + eps):
                    next_g = plan.activation if can_act else 24.0 * (day + 1)
                    if next_g > g:
                        g = next_g
                        continue
            if reserve_only:
                if plan is not None and or_id in plan.temporary and g < plan.activation:
                    g = plan.activation
                else:
                    g = 24.0 * (day + 1)
                continue

        if or_broken_today and day == today:
            g = 24.0 * (day + 1)
            continue

        if tau < 5.0:
            avail_m = morn_py[dow][surgeon_id] if morn_py is not None else static.surgeon_avail_morn(dow, surgeon_id)
            if not avail_m:
                avail_a = aft_py[dow][surgeon_id] if aft_py is not None else static.surgeon_avail_aft(dow, surgeon_id)
                if avail_a:
                    g = 24.0 * day + 5.0
                    continue
                if on_call:
                    g = 24.0 * day + 10.0
                    continue
                g = 24.0 * (day + 1)
                continue
        elif tau < 10.0:
            avail_a = aft_py[dow][surgeon_id] if aft_py is not None else static.surgeon_avail_aft(dow, surgeon_id)
            if not avail_a:
                if on_call:
                    g = 24.0 * day + 10.0
                    continue
                g = 24.0 * (day + 1)
                continue

        g_end = g + d_bar
        conflict = None
        if plan is not None and or_id in plan.temporary and elective_blockers:
            if temp_blockers is None:
                temp_blockers = list(blockers) + list(elective_blockers)
            local_blockers = temp_blockers
        else:
            local_blockers = blockers
        g_end_eps = g_end - eps
        for start, end, running in local_blockers:
            if g < end - eps and (running or g_end_eps > start):
                if conflict is None or end > conflict:
                    conflict = end
        if conflict is not None:
            g = conflict
            continue
        return g
    return None


def find_G(
    or_id: int,
    surgeon_id: int,
    t: float,
    d_bar: float,
    schedule: ScheduleState,
    static: StaticParams,
    public_breakdowns: set[int],
    require_gap: bool = False,
    reserve_only: bool = False,
) -> float | None:
    """Earliest feasible absolute start under the v8 rules."""
    blockers = []
    for c in schedule.cases.values():
        if c.or_id != or_id and c.surgeon_id != surgeon_id:
            continue
        b = _blocker(c, t, require_gap)
        if b is not None:
            blockers.append(b)
    elective = [(c.start_planned_hr, c.end_planned_hr, False) for c in schedule.pending_cases()
                if c.case_type == CaseType.ELECTIVE and (c.or_id == or_id or c.surgeon_id == surgeon_id)]
    return _find_G_core(or_id, surgeon_id, t, d_bar, static, public_breakdowns, blockers,
                        schedule.or_days, elective, reserve_only)


# ----------------------------------------------------------------------------------------------------------
# tuple enumeration
# ----------------------------------------------------------------------------------------------------------
def _tuple_sets(specialty, static):
    cache = getattr(static, "_tuple_sets_py", None)
    if cache is not None:
        key = (specialty, bool(config.RESERVE_ALL_SPECIALTIES))
        pairs = cache.get(key)
        if pairs is None:
            valid_or_ids = [
                r for r in range(1, 22)
                if static.or_equipped(specialty, r) or (config.RESERVE_ALL_SPECIALTIES and r in (9, 21))
            ]
            valid_surgeons = sorted(static._qual_surg_py[specialty]) if getattr(static, "_qual_surg_py", None) is not None else sorted(static.qualified_surgeons(specialty))
            pairs = tuple((r, h) for r in valid_or_ids for h in valid_surgeons)
            cache[key] = pairs
        return pairs
    valid_or_ids = [
        r for r in range(1, 22)
        if static.or_equipped(specialty, r) or (config.RESERVE_ALL_SPECIALTIES and r in (9, 21))
    ]
    valid_surgeons = static.qualified_surgeons(specialty)
    return [(r, h) for r in sorted(valid_or_ids) for h in sorted(valid_surgeons)]


def _make_info(idx, or_id, surgeon_id, g, c, O_r, O_h, I_next, enable_m2_m3, arrival_abs_hr):
    overlap = O_r > 0 or O_h > 0
    return TupleInfo(
        or_id=or_id,
        surgeon_id=surgeon_id,
        row_idx=idx,
        G=g,
        C=c,
        O_r=O_r,
        O_h=O_h,
        I_next=I_next,
        overlap=overlap,
        m1_valid=not overlap,
        m2_valid=overlap and enable_m2_m3,
        # m3 is valid only if cancelling p_c (earliest baseline start in I_next) removes the whole overlap
        m3_valid=overlap and enable_m2_m3 and len(I_next) == 1,
        wait_hr=g - arrival_abs_hr,
        delta=max(0.0, O_r, O_h) if overlap else 0.0,
    )


def enumerate_tuple_info(
    specialty: int,
    t: float,
    d_bar: float,
    arrival_abs_hr: float,
    schedule: ScheduleState,
    static: StaticParams,
    public_breakdowns: set[int],
    enable_m2_m3: bool = False,
    allowed_ors: set[int] | None = None,
) -> tuple[list[TupleInfo], int]:
    """Build fixed (OR, surgeon) rows and overlap/mask information."""
    pairs = _tuple_sets(specialty, static)
    # one pass over the schedule: blockers (for G) and pending electives (for O_r, O_h, I_next) by OR and surgeon
    blk_or: dict[int, list] = {}
    blk_sg: dict[int, list] = {}
    el_or: dict[int, list] = {}
    el_sg: dict[int, list] = {}
    el_b_or: dict[int, list] = {}
    el_b_sg: dict[int, list] = {}
    for pos, c in enumerate(schedule.cases.values()):
        b = _blocker(c, t, False)
        if b is not None:
            blk_or.setdefault(c.or_id, []).append(b)
            blk_sg.setdefault(c.surgeon_id, []).append(b)
        if c.status == CaseStatus.PENDING and c.case_type == CaseType.ELECTIVE:
            e = (c.start_planned_hr, c.end_planned_hr, pos, c.case_id)
            eb = (c.start_planned_hr, c.end_planned_hr, False)
            el_or.setdefault(c.or_id, []).append(e)
            el_sg.setdefault(c.surgeon_id, []).append(e)
            el_b_or.setdefault(c.or_id, []).append(eb)
            el_b_sg.setdefault(c.surgeon_id, []).append(eb)
    rows = []
    empty_l = ()
    or_days = schedule.or_days
    legacy = schedule.legacy_reserves
    res_only = allowed_ors is not None and not legacy
    has_or_days = bool(or_days)
    or9_ok = legacy or static.or_equipped(specialty, 9)
    for idx, (or_id, surgeon_id) in enumerate(pairs):
        if allowed_ors is not None and or_id not in allowed_ors:
            continue
        if or_id == 9 and not or9_ok:
            continue
        bo = blk_or.get(or_id)
        bs = blk_sg.get(surgeon_id)
        if bo and bs:
            blks = bo + bs
        else:
            blks = bo or bs or empty_l
        if has_or_days:
            ebo = el_b_or.get(or_id)
            ebs = el_b_sg.get(surgeon_id)
            el_blks = (ebo + ebs) if (ebo and ebs) else (ebo or ebs or empty_l)
        else:
            el_blks = empty_l
        g = _find_G_core(
            or_id, surgeon_id, t, d_bar, static, public_breakdowns,
            blks, or_days, el_blks, res_only,
        )
        if g is None:
            continue
        c_end = g + d_bar
        ers = el_or.get(or_id, empty_l)
        ehs = el_sg.get(surgeon_id, empty_l)
        next_r = None
        for s, e, _, _ in ers:
            if e > g + EPS and (next_r is None or s < next_r):
                next_r = s
        next_h = None
        for s, e, _, _ in ehs:
            if e > g + EPS and (next_h is None or s < next_h):
                next_h = s
        O_r = c_end - next_r if next_r is not None else 0.0
        O_h = c_end - next_h if next_h is not None else 0.0
        if O_r > 0.0 or O_h > 0.0:
            hits = {}
            for s, e, pos, cid in ers:
                if g < e - EPS and s < c_end - EPS:
                    hits[pos] = cid
            for s, e, pos, cid in ehs:
                if g < e - EPS and s < c_end - EPS:
                    hits[pos] = cid
            I_next = tuple(hits[p] for p in sorted(hits)) if hits else ()
        else:
            I_next = ()
        protected = or_days.get(int(g // 24)) if has_or_days else None
        may_shift = enable_m2_m3 and not (protected and or_id in protected.temporary)
        if protected and I_next:
            may_shift = may_shift and not any(schedule.cases[cid].or_id in protected.temporary for cid in I_next)
        info = _make_info(idx, or_id, surgeon_id, g, c_end, O_r, O_h, I_next, may_shift, arrival_abs_hr)
        info.is_reserve = or_id in config.RESERVED_ORS if legacy else reserve_at(or_id, g, or_days)
        rows.append(info)
    return rows, 588


def enumerate_tuple_info_reference(
    specialty: int,
    t: float,
    d_bar: float,
    arrival_abs_hr: float,
    schedule: ScheduleState,
    static: StaticParams,
    public_breakdowns: set[int],
    enable_m2_m3: bool = False,
    allowed_ors: set[int] | None = None,
) -> tuple[list[TupleInfo], int]:
    """Original implementation (full schedule scans per tuple); reference for the speed-identity test."""
    pairs = _tuple_sets(specialty, static)
    rows = []
    for idx, (or_id, surgeon_id) in enumerate(pairs):
        if allowed_ors is not None and or_id not in allowed_ors:
            continue
        if not schedule.legacy_reserves and or_id == 9 and not static.or_equipped(specialty, 9):
            continue
        g = find_G(or_id, surgeon_id, t, d_bar, schedule, static, public_breakdowns, False,
                   reserve_only=allowed_ors is not None and not schedule.legacy_reserves)
        if g is None:
            continue
        c = g + d_bar
        next_r_cases = [
            x for x in schedule.pending_cases()
            if x.case_type == CaseType.ELECTIVE and x.or_id == or_id and x.end_planned_hr > g + 1e-9
        ]
        next_h_cases = [
            x for x in schedule.pending_cases()
            if x.case_type == CaseType.ELECTIVE and x.surgeon_id == surgeon_id and x.end_planned_hr > g + 1e-9
        ]
        next_r = min((x.start_planned_hr for x in next_r_cases), default=0.0)
        next_h = min((x.start_planned_hr for x in next_h_cases), default=0.0)
        O_r = c - next_r if next_r_cases else 0.0
        O_h = c - next_h if next_h_cases else 0.0
        I_next = tuple(
            x.case_id for x in schedule.pending_cases()
            if x.case_type == CaseType.ELECTIVE
            and (x.or_id == or_id or x.surgeon_id == surgeon_id)
            and g < x.end_planned_hr - 1e-9
            and x.start_planned_hr < c - 1e-9
        )
        protected = schedule.or_days.get(int(g // 24))
        may_shift = enable_m2_m3 and not (protected and or_id in protected.temporary)
        if protected and I_next:
            may_shift = may_shift and not any(schedule.cases[cid].or_id in protected.temporary for cid in I_next)
        info = _make_info(idx, or_id, surgeon_id, g, c, O_r, O_h, I_next, may_shift, arrival_abs_hr)
        info.is_reserve = or_id in config.RESERVED_ORS if schedule.legacy_reserves else reserve_at(or_id, g, schedule.or_days)
        rows.append(info)
    return rows, 588
