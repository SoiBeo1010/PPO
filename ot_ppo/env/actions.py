"""
env/actions.py – Action enumeration, feasibility checking, G/C/O computation,
action mask construction, and m1/m2/m3 transition logic.

Formulae (from report §6–7):
  e_r = expected finish time of current OR occupant (or t if idle)
  e_h = expected finish time of current surgeon  (or t if idle)
  G   = max(A, e_r, e_h) → adjusted to nearest valid shift window for h
  C   = G + d_bar  where d_bar = setup + duration_expected + cleanup
  O_r = C - S(next_r)  where next_r = earliest pending case on r after G;  -inf if none
  O_h = C - S(next_h)  where next_h = earliest pending case of h after G;  -inf if none

m1 valid  ⟺ O_r ≤ 0 AND O_h ≤ 0
m2/m3 valid ⟺ O_r > 0 OR O_h > 0
m2 masked if shift would move a fixed NE case or a started case
m3 masked if the case to cancel is not an elective-pending, or (M3_RESIDUAL='mask')
            if cancelling it still leaves overlap
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ot_ppo import config
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.env.schedule import CaseRecord, CaseStatus, CaseType, Schedule
from ot_ppo.scenario.schema import NEEvent

_NEG_INF = -math.inf


@dataclass
class PairInfo:
    """Pre-computed feasibility info for one (OR, surgeon) pair."""
    or_id: int
    surgeon_id: int
    row_idx: int           # index in the fixed row ordering
    # G / C / O values
    G: float               # earliest start for p* on this pair
    C: float               # G + d_bar
    O_r: float             # C - S(next_r); -inf if no next_r
    O_h: float             # C - S(next_h); -inf if no next_h
    # Conflict sets
    I_next: List[str]      # case_ids of conflicting elective-pending cases
    ne_conflict: bool      # True if [G, C] hits a fixed NE case on r or h
    # Mask per strategy
    m1_valid: bool
    m2_valid: bool
    m3_valid: bool
    # For extended features
    n_shift_m2: int        # number of cases right-shifted under m2
    n_cancel_m2: int       # number of cancellations under m2
    delta_ot_m1: float
    delta_ot_m2: float
    r_util: float


def _shift_window(G_raw: float, surgeon_id: int, dow: int,
                  static: StaticParams) -> float:
    """
    Adjust G to the earliest time ≥ G_raw at which surgeon h has a valid shift window.
    Windows (hours from 08:00):
      Morning  [0, 5)  → Avail_Morn[dow, h]
      Afternoon [5,10) → Avail_Aft[dow, h]
      After 10:        any qualified surgeon if ON_CALL_OUTSIDE_REGULAR=True
    If surgeon has no valid window at G_raw, advance to next window start.
    """
    t = G_raw
    if t >= config.AFTERNOON_SHIFT_END:
        # After 18:00 – allowed if ON_CALL_OUTSIDE_REGULAR
        return t if config.ON_CALL_OUTSIDE_REGULAR else _NEG_INF

    if t < config.MORNING_SHIFT_END:
        # Morning window [0,5)
        if static.surgeon_avail_morn(dow, surgeon_id):
            return t
        # Try afternoon
        if static.surgeon_avail_aft(dow, surgeon_id):
            return max(t, config.AFTERNOON_SHIFT_START)
        # Try on-call
        if config.ON_CALL_OUTSIDE_REGULAR:
            return max(t, config.AFTERNOON_SHIFT_END)
        return _NEG_INF

    # Afternoon window [5, 10)
    if static.surgeon_avail_aft(dow, surgeon_id):
        return t
    # Try on-call
    if config.ON_CALL_OUTSIDE_REGULAR:
        return max(t, config.AFTERNOON_SHIFT_END)
    return _NEG_INF


def compute_omega_max(static: StaticParams) -> int:
    """
    Ω_max = max over all specialties c of (|equipped ORs| × |qualified surgeons|).
    Computed at environment init and printed.
    """
    omega = 0
    for c in range(1, config.N_SPECIALTY + 1):
        n_or = len(static.equipped_ors(c))
        n_surg = len(static.qualified_surgeons(c))
        omega = max(omega, n_or * n_surg)
    print(f"[Actions] Ω_max = {omega}")
    return omega


def _case_planned_bounds(c: CaseRecord) -> Tuple[float, float]:
    """Return effective occupied window for case c."""
    if c.case_type == CaseType.ELECTIVE and config.ELECTIVE_POLICY == "fixed" and c.baseline_start_hr is not None:
        s = min(c.start_planned_hr, c.baseline_start_hr)
        e = max(c.end_planned_hr, c.baseline_start_hr + c.expected_block_hr)
        return s, e
    return c.start_planned_hr, c.end_planned_hr


def find_earliest_feasible_start(
    or_id: int,
    surgeon_id: int,
    t_now: float,
    d_bar: float,
    dow: int,
    schedule: Schedule,
    static: StaticParams,
    day_index: int = 0,
    broken_ors: Optional[Set[int]] = None,
    broken_ors_by_day: Optional[Dict[int, Set[int]]] = None,
    lookahead_hr: float = config.LOOKAHEAD_HR,
    force_gap_search: bool = False,
) -> float:
    """
    Find earliest feasible start time G >= t_now for an NE case with duration d_bar
    on OR or_id and surgeon_id.
    Integrates DAY_RULE (Sunday OR open, OR breakdowns, surgeon shift windows)
    and conflict checking / gap search across ELECTIVE, NE, and BLOCKER cases.
    """
    e_r = schedule.or_finish_time(or_id, t_now)
    e_h = schedule.surgeon_finish_time(surgeon_id, t_now)
    G = max(t_now, e_r, e_h)

    # Legacy mode when both switches are off
    if not config.FIXED_GAP_SEARCH and config.DAY_RULE == "by_arrival":
        while True:
            G = _shift_window(G, surgeon_id, dow, static)
            if G == _NEG_INF:
                return _NEG_INF
            C = G + d_bar
            conflicting_ne = None
            for c in schedule.all_cases():
                if (c.case_type == CaseType.NON_ELECTIVE or c.is_blocker()) and c.status != CaseStatus.CANCELLED:
                    if c.or_id == or_id or c.surgeon_id == surgeon_id:
                        if G < c.end_planned_hr - 1e-9 and C > c.start_planned_hr + 1e-9:
                            if conflicting_ne is None or c.end_planned_hr > conflicting_ne.end_planned_hr:
                                conflicting_ne = c
            if conflicting_ne is None:
                break
            if conflicting_ne.end_planned_hr <= G + 1e-9:
                break
            G = conflicting_ne.end_planned_hr
        return G

    # Enhanced mode with DAY_RULE and/or FIXED_GAP_SEARCH
    max_iters = 1000
    for _ in range(max_iters):
        if G > lookahead_hr:
            return _NEG_INF

        if config.DAY_RULE == "by_start":
            k = int(math.floor(G / 24.0))
            dow_G = (dow + k) % 7
            tau = G - 24.0 * k
            d_G = day_index + k

            # 1. OR Sunday rule: only OR_21 operates on Sunday
            if dow_G == 6 and or_id not in config.SUNDAY_OPEN_ORS:
                G = 24.0 * (k + 1)
                continue

            # 2. OR breakdown rule
            is_broken = False
            if config.APPLY_OR_BREAKDOWNS:
                if broken_ors_by_day is not None:
                    is_broken = (or_id in broken_ors_by_day.get(d_G, set()))
                elif broken_ors is not None and k == 0:
                    is_broken = (or_id in broken_ors)
            if is_broken:
                G = 24.0 * (k + 1)
                continue

            # 3. Surgeon shift rule according to day of G
            if tau < config.MORNING_SHIFT_END:  # [0, 5)
                if not static.surgeon_avail_morn(dow_G, surgeon_id):
                    if static.surgeon_avail_aft(dow_G, surgeon_id):
                        G = 24.0 * k + config.AFTERNOON_SHIFT_START
                    elif config.ON_CALL_OUTSIDE_REGULAR:
                        G = 24.0 * k + config.AFTERNOON_SHIFT_END
                    else:
                        G = 24.0 * (k + 1)
                    continue
            elif tau < config.AFTERNOON_SHIFT_END:  # [5, 10)
                if not static.surgeon_avail_aft(dow_G, surgeon_id):
                    if config.ON_CALL_OUTSIDE_REGULAR:
                        G = 24.0 * k + config.AFTERNOON_SHIFT_END
                    else:
                        G = 24.0 * (k + 1)
                    continue
            else:  # [10, 24)
                if not config.ON_CALL_OUTSIDE_REGULAR:
                    G = 24.0 * (k + 1)
                    continue
        else:
            # DAY_RULE == "by_arrival"
            if dow == 6 and or_id not in config.SUNDAY_OPEN_ORS:
                return _NEG_INF
            if config.APPLY_OR_BREAKDOWNS and broken_ors and or_id in broken_ors:
                return _NEG_INF
            G_shifted = _shift_window(G, surgeon_id, dow, static)
            if G_shifted == _NEG_INF:
                return _NEG_INF
            if G_shifted > G:
                G = G_shifted
                continue

        # 4. Overlap checking with committed cases
        C = G + d_bar
        conflicts: List[Tuple[float, float]] = []
        for c in schedule.all_cases():
            if c.status == CaseStatus.CANCELLED:
                continue
            if c.or_id == or_id or c.surgeon_id == surgeon_id:
                is_blocking = False
                if config.FIXED_GAP_SEARCH or force_gap_search or config.ELECTIVE_POLICY == "fixed":
                    is_blocking = True
                else:
                    is_blocking = (c.case_type == CaseType.NON_ELECTIVE or c.is_blocker())
                if is_blocking:
                    c_s, c_e = _case_planned_bounds(c)
                    if G < c_e - 1e-9 and C > c_s + 1e-9:
                        conflicts.append((c_s, c_e))

        if not conflicts:
            return G

        # Conflict exists – jump past the blocking case
        conflicts.sort(key=lambda x: (x[0], x[1]))
        blocking_at_G = [x for x in conflicts if x[0] <= G + 1e-9]
        if blocking_at_G:
            jump = max(x[1] for x in blocking_at_G)
        else:
            jump = conflicts[0][1]

        if jump <= G + 1e-9:
            G += 0.01
        else:
            G = jump

    return _NEG_INF


def enumerate_pairs(
    ne: NEEvent,
    schedule: Schedule,
    static: StaticParams,
    t_now: float,
    dow: int,          # day-of-week 0=Mon…6=Sun
    omega_max: int,
    ot_before: float,
    broken_ors: Optional[Set[int]] = None,
    next_day_cases: Optional[List[Any]] = None,
    day_index: int = 0,
    broken_ors_by_day: Optional[Dict[int, Set[int]]] = None,
) -> Tuple[List[PairInfo], np.ndarray]:
    """
    Enumerate all (OR, surgeon) pairs valid for NE case ne at time t_now.
    Returns (pair_info_list, action_mask) where action_mask has shape [omega_max, 3].

    The list is padded to omega_max with None-equivalent entries; row_valid array
    is returned separately via the PairInfo.row_idx field.
    """
    spec = ne.specialty
    d_bar = ne.block_expected_hr  # setup + expected + cleanup

    valid_ors = static.equipped_ors(spec)
    valid_surgs = static.qualified_surgeons(spec)
    # Prompt 02c & Prompt 05b: Filter ORs upfront only in by_arrival mode
    if config.DAY_RULE == "by_arrival":
        if dow == 6:
            valid_ors = [oid for oid in valid_ors if oid in config.SUNDAY_OPEN_ORS]
        if config.APPLY_OR_BREAKDOWNS and broken_ors:
            valid_ors = [oid for oid in valid_ors if oid not in broken_ors]

    # Prompt 05: In fixed mode without ledger, precompute next day's early elective starts
    next_day_surg_earliest: Dict[int, float] = {}
    next_day_or_earliest: Dict[int, float] = {}
    if config.ELECTIVE_POLICY == "fixed" and next_day_cases and not config.USE_GLOBAL_LEDGER:
        for ec in next_day_cases:
            next_day_surg_earliest[ec.surgeon_id] = min(
                next_day_surg_earliest.get(ec.surgeon_id, math.inf), ec.start_time_hr
            )
            next_day_or_earliest[ec.or_id] = min(
                next_day_or_earliest.get(ec.or_id, math.inf), ec.start_time_hr
            )

    pairs: List[PairInfo] = []
    row_idx = 0

    for or_id in sorted(valid_ors):
        for surgeon_id in sorted(valid_surgs):
            if config.FIXED_GAP_SEARCH:
                G = find_earliest_feasible_start(
                    or_id=or_id,
                    surgeon_id=surgeon_id,
                    t_now=t_now,
                    d_bar=d_bar,
                    dow=dow,
                    schedule=schedule,
                    static=static,
                    day_index=day_index,
                    broken_ors=broken_ors,
                    broken_ors_by_day=broken_ors_by_day,
                    lookahead_hr=config.LOOKAHEAD_HR,
                )
                if G == _NEG_INF:
                    row_idx += 1
                    continue
                C = G + d_bar
                next_r_start = _next_start_after(G, or_id, None, schedule)
                O_r = (C - next_r_start) if next_r_start is not None else _NEG_INF
                next_h_start = _next_start_after(G, None, surgeon_id, schedule)
                O_h = (C - next_h_start) if next_h_start is not None else _NEG_INF

                # By construction in FIXED_GAP_SEARCH, [G, C] does not conflict with any case
                m1_valid = True
                m2_valid = False
                m3_valid = False
                I_next: List[str] = []
                ne_conflict = False

                r_util = abs(min(C, config.T_CLOSE) - max(G, config.T_OPEN)) / d_bar if d_bar > 0 else 0.0
                r_util = max(0.0, min(1.0, r_util))
                delta_ot_m1 = max(0.0, C - max(G, config.T_CLOSE))

                info = PairInfo(
                    or_id=or_id,
                    surgeon_id=surgeon_id,
                    row_idx=row_idx,
                    G=G,
                    C=C,
                    O_r=O_r,
                    O_h=O_h,
                    I_next=I_next,
                    ne_conflict=ne_conflict,
                    m1_valid=m1_valid,
                    m2_valid=m2_valid,
                    m3_valid=m3_valid,
                    n_shift_m2=0,
                    n_cancel_m2=0,
                    delta_ot_m1=delta_ot_m1,
                    delta_ot_m2=delta_ot_m1,
                    r_util=r_util,
                )
                pairs.append(info)
                row_idx += 1
                continue

            # Standard logic when FIXED_GAP_SEARCH is False
            G = find_earliest_feasible_start(
                or_id=or_id,
                surgeon_id=surgeon_id,
                t_now=t_now,
                d_bar=d_bar,
                dow=dow,
                schedule=schedule,
                static=static,
                day_index=day_index,
                broken_ors=broken_ors,
                broken_ors_by_day=broken_ors_by_day,
                lookahead_hr=config.LOOKAHEAD_HR,
            )
            if G == _NEG_INF:
                row_idx += 1
                continue

            C = G + d_bar

            # In fixed mode: ensure overnight case does not delay next day's elective cases
            if config.ELECTIVE_POLICY == "fixed" and not config.USE_GLOBAL_LEDGER and C > 24.0:
                c_over = C - 24.0
                if next_day_surg_earliest.get(surgeon_id, math.inf) < c_over - 1e-6:
                    row_idx += 1
                    continue
                if next_day_or_earliest.get(or_id, math.inf) < c_over - 1e-6:
                    row_idx += 1
                    continue

            # Conflict: does [G, C] overlap a fixed NE case on r or of h?
            ne_conflict = _check_ne_conflict(G, C, or_id, surgeon_id, schedule)

            if ne_conflict:
                row_idx += 1
                continue

            # I_next: elective-pending cases whose slot overlaps [G, C] on r or h
            I_next = _find_I_next(G, C, or_id, surgeon_id, schedule)

            # Next case on r after G (by planned start)
            next_r_start = _next_start_after(G, or_id, None, schedule)
            O_r = (C - next_r_start) if next_r_start is not None else _NEG_INF

            # Next case of h after G (any OR)
            next_h_start = _next_start_after(G, None, surgeon_id, schedule)
            O_h = (C - next_h_start) if next_h_start is not None else _NEG_INF

            # Determine valid strategies
            m1_valid = not ne_conflict and (
                (O_r <= 1e-9 or O_r == _NEG_INF) and
                (O_h <= 1e-9 or O_h == _NEG_INF)
            )
            m2_or_m3_condition = (
                (O_r != _NEG_INF and O_r > 1e-9) or
                (O_h != _NEG_INF and O_h > 1e-9)
            )
            m2_valid = (not ne_conflict) and m2_or_m3_condition
            m3_valid = (not ne_conflict) and m2_or_m3_condition and bool(I_next)

            # m2: check that no NE-fixed or running case would need to be moved
            if m2_valid:
                m2_valid = _m2_feasible(I_next, schedule)

            # m3: candidate to cancel = earliest in I_next
            if m3_valid and I_next:
                cancel_cid = _pick_m3_cancel(I_next, schedule)
                if cancel_cid is None:
                    m3_valid = False
                elif config.M3_RESIDUAL == "mask":
                    # Check if cancelling it removes all overlap
                    residual = [cid for cid in I_next if cid != cancel_cid]
                    if residual:
                        m3_valid = False
            else:
                m3_valid = False

            # Prompt 05 Bản 2: ELECTIVE_POLICY enforcement
            if config.ELECTIVE_POLICY == "fixed":
                m2_valid = False
                m3_valid = False
            elif config.ELECTIVE_POLICY == "flexible_notice":
                if m2_valid:
                    for cid in I_next:
                        c = schedule.get_case(cid)
                        if c.case_type == CaseType.ELECTIVE:
                            if t_now + getattr(c, "notice_required_hr", 0.0) > c.start_planned_hr + 1e-9:
                                m2_valid = False
                                break
                if m3_valid:
                    cancel_cid = _pick_m3_cancel(I_next, schedule)
                    if cancel_cid is not None:
                        c = schedule.get_case(cancel_cid)
                        if c.case_type == CaseType.ELECTIVE:
                            if t_now + getattr(c, "notice_required_hr", 0.0) > c.start_planned_hr + 1e-9:
                                m3_valid = False

            # Extended features (compute lazily)
            r_util = abs(min(C, config.T_CLOSE) - max(G, config.T_OPEN)) / d_bar if d_bar > 0 else 0.0
            r_util = max(0.0, min(1.0, r_util))

            # Delta OT estimates (Prompt 01c: OT busy hours past t_close)
            delta_ot_m1 = max(0.0, C - max(G, config.T_CLOSE))
            delta_ot_m2 = delta_ot_m1  # approximation; exact computed in transition

            n_shift_m2 = len(I_next)
            n_cancel_m2 = sum(
                1 for cid in I_next
                if _would_cancel_under_m2(cid, schedule, C)
            )

            info = PairInfo(
                or_id=or_id,
                surgeon_id=surgeon_id,
                row_idx=row_idx,
                G=G,
                C=C,
                O_r=O_r,
                O_h=O_h,
                I_next=I_next,
                ne_conflict=ne_conflict,
                m1_valid=m1_valid,
                m2_valid=m2_valid,
                m3_valid=m3_valid,
                n_shift_m2=n_shift_m2,
                n_cancel_m2=n_cancel_m2,
                delta_ot_m1=delta_ot_m1,
                delta_ot_m2=delta_ot_m2,
                r_util=r_util,
            )
            pairs.append(info)
            row_idx += 1

    # Prompt 02c: Hard mode priority for reserve ORs (OR_9, OR_21)
    if config.RESERVED_PRIORITY_MODE == "hard":
        reserve_available = any(
            p.or_id in config.RESERVE_OR_IDS
            and p.G <= t_now + config.RESERVED_MAX_WAIT_HR + 1e-9
            and (p.m1_valid or p.m2_valid or p.m3_valid)
            for p in pairs
        )
        if reserve_available:
            for p in pairs:
                if p.or_id not in config.RESERVE_OR_IDS:
                    p.m1_valid = False
                    p.m2_valid = False
                    p.m3_valid = False

    # Build action_mask [omega_max, 3]
    action_mask = np.zeros((omega_max, 3), dtype=np.int8)
    for p in pairs:
        if p.row_idx < omega_max:
            action_mask[p.row_idx, config.M1_IDX] = int(p.m1_valid)
            action_mask[p.row_idx, config.M2_IDX] = int(p.m2_valid)
            action_mask[p.row_idx, config.M3_IDX] = int(p.m3_valid)

    return pairs, action_mask


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_ne_conflict(G: float, C: float, or_id: int,
                        surgeon_id: int, schedule: Schedule) -> bool:
    """True if [G,C] overlaps a fixed NE case already placed on r or of h."""
    for c in schedule.all_cases():
        if c.case_type != CaseType.NON_ELECTIVE:
            continue
        if c.status == CaseStatus.CANCELLED:
            continue
        if c.or_id == or_id or c.surgeon_id == surgeon_id:
            # Overlap check: [G,C) ∩ [start, end)
            if G < c.end_planned_hr - 1e-9 and C > c.start_planned_hr + 1e-9:
                return True
    return False


def _find_I_next(G: float, C: float, or_id: int,
                  surgeon_id: int, schedule: Schedule) -> List[str]:
    """
    I_next = elective-pending cases where:
      (r_pe == r OR h_pe == h) AND G_old(pe) < C AND C_old(pe) > G
    Returns sorted list of case_ids by planned start.
    """
    result = []
    for c in schedule.all_cases():
        if c.case_type != CaseType.ELECTIVE:
            continue
        if c.status != CaseStatus.PENDING:
            continue
        if c.or_id == or_id or c.surgeon_id == surgeon_id:
            c_s, c_e = _case_planned_bounds(c)
            if c_s < C - 1e-9 and c_e > G + 1e-9:
                result.append(c.case_id)
    result.sort(key=lambda cid: _case_planned_bounds(schedule.get_case(cid))[0])
    return result


def _next_start_after(G: float, or_id: Optional[int],
                       surgeon_id: Optional[int], schedule: Schedule) -> Optional[float]:
    """
    Find planned start of earliest pending case on given OR (or of given surgeon)
    that ends after G.
    Returns None if no such case.
    """
    best = None
    for c in schedule.all_cases():
        if c.status != CaseStatus.PENDING:
            continue
        match = False
        if or_id is not None and c.or_id == or_id:
            match = True
        if surgeon_id is not None and c.surgeon_id == surgeon_id:
            match = True
        if match:
            c_s, c_e = _case_planned_bounds(c)
            if c_e > G + 1e-9:
                if best is None or c_s < best:
                    best = c_s
    return best


def _m2_feasible(I_next: List[str], schedule: Schedule) -> bool:
    """
    m2 is infeasible if any case in I_next is a NE-fixed case or is running.
    """
    for cid in I_next:
        c = schedule.get_case(cid)
        if c.case_type == CaseType.NON_ELECTIVE:
            return False
        if c.status != CaseStatus.PENDING:
            return False
    return True


def _pick_m3_cancel(I_next: List[str], schedule: Schedule) -> Optional[str]:
    """
    m3: cancel the case with earliest G_old in I_next.
    Must be elective-pending.
    Returns None if no valid candidate.
    """
    for cid in I_next:
        c = schedule.get_case(cid)
        if c.case_type == CaseType.ELECTIVE and c.status == CaseStatus.PENDING:
            return cid
    return None


def _would_cancel_under_m2(cid: str, schedule: Schedule, ne_end: float) -> bool:
    """Estimate if case cid would be pushed past t_close under m2."""
    c = schedule.get_case(cid)
    return c.start_planned_hr + (ne_end - c.start_planned_hr) > config.T_CLOSE


# ---------------------------------------------------------------------------
# Transition: apply chosen action
# ---------------------------------------------------------------------------

def apply_action(
    action_index: int,
    pairs: List[PairInfo],
    ne: NEEvent,
    schedule: Schedule,
    omega_max: int,
) -> Tuple[str, int, List[str]]:
    """
    Apply the chosen action to the schedule.

    Parameters
    ----------
    action_index : int  = row_index * 3 + m_index
    pairs : list of PairInfo (valid pairs only, ordered by row_idx)
    ne : NEEvent being placed
    schedule : mutable Schedule
    omega_max : int

    Returns
    -------
    case_id : str  – placed NE case id
    n_cancelled : int – number of elective cases cancelled by this action
    shifted_ids : list[str] – case_ids that were right-shifted (m2 only)
    """
    row_idx = action_index // config.N_STRATEGIES
    m_idx = action_index % config.N_STRATEGIES

    # Find the PairInfo for this row
    pair = None
    for p in pairs:
        if p.row_idx == row_idx:
            pair = p
            break
    if pair is None:
        raise ValueError(f"No pair found for row_idx={row_idx}")

    # Build the NE CaseRecord
    d_bar = ne.block_expected_hr
    ne_record = CaseRecord(
        case_id=ne.case_id,
        case_type=CaseType.NON_ELECTIVE,
        specialty=ne.specialty,
        or_id=pair.or_id,
        surgeon_id=pair.surgeon_id,
        start_planned_hr=pair.G,
        end_planned_hr=pair.C,
        expected_block_hr=d_bar,
        status=CaseStatus.PENDING,
        baseline_start_hr=pair.G,
    )

    cancelled_before = schedule.cancel_list_len()
    shifted_ids: List[str] = []

    if m_idx == config.M1_IDX:
        # m1: insert only, no shift
        schedule.insert_ne_case(ne_record)

    elif m_idx == config.M2_IDX:
        # m2: insert, then right-shift propagation
        schedule.insert_ne_case(ne_record)
        shifted_ids = schedule.right_shift_propagate()

    elif m_idx == config.M3_IDX:
        # m3: cancel earliest conflicting elective, then insert
        cancel_cid = _pick_m3_cancel(pair.I_next, schedule)
        if cancel_cid is None:
            raise ValueError(f"m3 chosen but no cancellable case in I_next={pair.I_next}")
        schedule.cancel_case(cancel_cid)
        schedule.insert_ne_case(ne_record)
        # After insertion, run a minimal right-shift to fix any residual gaps
        schedule.right_shift_propagate()
    else:
        raise ValueError(f"Unknown strategy index: {m_idx}")

    n_cancelled = schedule.cancel_list_len() - cancelled_before
    # Validate after every transition
    schedule.validate_schedule()
    return ne.case_id, n_cancelled, shifted_ids


# ---------------------------------------------------------------------------
# Fallback / forced placement
# ---------------------------------------------------------------------------

def forced_placement(
    ne: NEEvent,
    schedule: Schedule,
    static: StaticParams,
    t_now: float,
    dow: int,
    broken_ors: Optional[Set[int]] = None,
    next_day_cases: Optional[List[Any]] = None,
    day_index: int = 0,
    broken_ors_by_day: Optional[Dict[int, Set[int]]] = None,
) -> CaseRecord:
    """
    Emergency fallback: place NE case.
    When FIXED_GAP_SEARCH is True, uses find_earliest_feasible_start to find the
    earliest non-conflicting slot preserving all baseline elective cases.
    """
    spec = ne.specialty
    d_bar = ne.block_expected_hr
    valid_ors = static.equipped_ors(spec)
    valid_surgs = static.qualified_surgeons(spec)

    # Prompt 02c & Prompt 05b: Filter ORs upfront only in by_arrival mode
    if config.DAY_RULE == "by_arrival":
        if dow == 6:
            valid_ors = [oid for oid in valid_ors if oid in config.SUNDAY_OPEN_ORS]
        if config.APPLY_OR_BREAKDOWNS and broken_ors:
            valid_ors = [oid for oid in valid_ors if oid not in broken_ors]

    best_G = None
    best_or = None
    best_surg = None

    for or_id in valid_ors:
        for surgeon_id in valid_surgs:
            G = find_earliest_feasible_start(
                or_id=or_id,
                surgeon_id=surgeon_id,
                t_now=t_now,
                d_bar=d_bar,
                dow=dow,
                schedule=schedule,
                static=static,
                day_index=day_index,
                broken_ors=broken_ors,
                broken_ors_by_day=broken_ors_by_day,
                lookahead_hr=config.LOOKAHEAD_HR,
                force_gap_search=(config.ELECTIVE_POLICY == "fixed" or config.FIXED_GAP_SEARCH),
            )
            if G != _NEG_INF:
                if best_G is None or G < best_G:
                    best_G = G
                    best_or = or_id
                    best_surg = surgeon_id

    if best_or is None:
        raise RuntimeError("forced_placement: no valid (OR, surgeon) found")

    ne_record = CaseRecord(
        case_id=ne.case_id,
        case_type=CaseType.NON_ELECTIVE,
        specialty=ne.specialty,
        or_id=best_or,
        surgeon_id=best_surg,
        start_planned_hr=best_G,
        end_planned_hr=best_G + d_bar,
        expected_block_hr=d_bar,
        status=CaseStatus.PENDING,
        baseline_start_hr=best_G,
    )
    schedule.insert_ne_case(ne_record)
    return ne_record
