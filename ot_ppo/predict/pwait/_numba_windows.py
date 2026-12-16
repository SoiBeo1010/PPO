"""Numba JIT batch kernels for spot free-window enumeration and specialty tables.

Exact mirror of the rules in ``spot_windows.py``, ``resource_index.py``, and ``tuple_table.py``.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from ot_ppo import config
from ot_ppo.predict.resource_index import ResourceIndex

EPS = 1e-9
_WINDOW_STEP_EPS = 1e-6

def pack_index_for_numba(
    index: ResourceIndex,
    breakdowns_by_day: dict[int, set[int]],
    t: float,
    H: float,
    lookahead: float,
    n_surg: int,
    running_ids: set[str],
    overdue_or: dict[int, float],
    overdue_sg: dict[int, float],
):
    """Pack ``ResourceIndex`` and day/running tables into flat CSR arrays for Numba kernels."""
    n_or = config.N_OR
    if index.by_surgeon:
        max_h = max(index.by_surgeon)
        if max_h > n_surg:
            n_surg = max_h

    cid_map: dict[str, int] = {}
    t_eps = t + EPS

    or_off = np.zeros(n_or + 2, dtype=np.int32)
    or_s_list: list[float] = []
    or_e_list: list[float] = []
    or_sig_list: list[float] = []
    or_cid_list: list[int] = []
    or_el_list: list[int] = []
    by_or = index.by_or
    cur = 0
    for r in range(1, n_or + 1):
        or_off[r] = cur
        lst = by_or.get(r)
        if lst:
            for st, en, sig, cid in lst:
                or_s_list.append(st)
                or_e_list.append(en)
                or_sig_list.append(sig)
                if cid == "__virtual__":
                    or_cid_list.append(-1)
                    or_el_list.append(0)
                else:
                    ci = cid_map.get(cid)
                    if ci is None:
                        ci = len(cid_map)
                        cid_map[cid] = ci
                    or_cid_list.append(ci)
                    or_el_list.append(1 if (en > t_eps or cid in running_ids) else 0)
            cur += len(lst)
    or_off[n_or + 1] = cur

    sg_off = np.zeros(n_surg + 2, dtype=np.int32)
    sg_s_list: list[float] = []
    sg_e_list: list[float] = []
    sg_sig_list: list[float] = []
    sg_cid_list: list[int] = []
    sg_el_list: list[int] = []
    by_sg = index.by_surgeon
    cur = 0
    for h in range(1, n_surg + 1):
        sg_off[h] = cur
        lst = by_sg.get(h)
        if lst:
            for st, en, sig, cid in lst:
                sg_s_list.append(st)
                sg_e_list.append(en)
                sg_sig_list.append(sig)
                if cid == "__virtual__":
                    sg_cid_list.append(-1)
                    sg_el_list.append(0)
                else:
                    ci = cid_map.get(cid)
                    if ci is None:
                        ci = len(cid_map)
                        cid_map[cid] = ci
                    sg_cid_list.append(ci)
                    sg_el_list.append(1 if (en > t_eps or cid in running_ids) else 0)
            cur += len(lst)
    sg_off[n_surg + 1] = cur

    day_base = int(math.floor(t / 24.0))
    day_end = int(math.floor((t + H + lookahead) / 24.0)) + 3
    n_days = max(1, day_end - day_base + 1)
    bd_mask = np.zeros(n_days, dtype=np.uint32)
    has_plan = np.zeros(n_days, dtype=np.int8)
    plan_broken = np.zeros(n_days, dtype=np.uint32)
    plan_temp = np.zeros(n_days, dtype=np.uint32)
    plan_act = np.zeros(n_days, dtype=np.float64)
    plan_sun9 = np.zeros(n_days, dtype=np.int8)

    for d, bset in breakdowns_by_day.items():
        off = d - day_base
        if 0 <= off < n_days and bset:
            m = 0
            for r in bset:
                if 0 <= r < 32:
                    m |= 1 << r
            bd_mask[off] = m
    for d, plan in index.or_days.items():
        off = d - day_base
        if 0 <= off < n_days:
            has_plan[off] = 1
            mb = 0
            for r in plan.broken:
                if 0 <= r < 32:
                    mb |= 1 << r
            plan_broken[off] = mb
            mt = 0
            for r in plan.temporary:
                if 0 <= r < 32:
                    mt |= 1 << r
            plan_temp[off] = mt
            plan_act[off] = float(plan.activation)
            plan_sun9[off] = 1 if plan.sunday_or9 else 0

    ov_or_arr = np.zeros(n_or + 1, dtype=np.float64)
    for r, v in overdue_or.items():
        if 0 <= r <= n_or:
            ov_or_arr[r] = v
    ov_sg_arr = np.zeros(n_surg + 1, dtype=np.float64)
    for h, v in overdue_sg.items():
        if 0 <= h <= n_surg:
            ov_sg_arr[h] = v

    res_mask = 0
    for r in config.RESERVED_ORS:
        res_mask |= 1 << int(r)

    return (
        or_off,
        np.asarray(or_s_list, dtype=np.float64),
        np.asarray(or_e_list, dtype=np.float64),
        np.asarray(or_sig_list, dtype=np.float64),
        np.asarray(or_cid_list, dtype=np.int32),
        np.asarray(or_el_list, dtype=np.int8),
        sg_off,
        np.asarray(sg_s_list, dtype=np.float64),
        np.asarray(sg_e_list, dtype=np.float64),
        np.asarray(sg_sig_list, dtype=np.float64),
        np.asarray(sg_cid_list, dtype=np.int32),
        np.asarray(sg_el_list, dtype=np.int8),
        len(cid_map),
        day_base,
        bd_mask,
        has_plan,
        plan_broken,
        plan_temp,
        plan_act,
        plan_sun9,
        ov_or_arr,
        ov_sg_arr,
        np.uint32(res_mask),
    )


@nb.njit(cache=True)
def _nb_reserve_at(
    r: int,
    start: float,
    day_base: int,
    n_days: int,
    has_plan: np.ndarray,
    plan_broken: np.ndarray,
    plan_temp: np.ndarray,
    plan_act: np.ndarray,
    plan_sun9: np.ndarray,
    res_mask: np.uint32,
) -> bool:
    day = int(math.floor(start / 24.0))
    d_off = day - day_base
    bit = np.uint32(1 << r)
    if 0 <= d_off < n_days and has_plan[d_off] != 0:
        if (plan_broken[d_off] & bit) != 0:
            return False
        if start >= plan_act[d_off] and ((plan_temp[d_off] & bit) != 0 or (r == 9 and plan_sun9[d_off] != 0)):
            return True
    return ((res_mask & bit) != 0) and (day % 7 != 6 or r == 21)


@nb.njit(cache=True)
def _nb_ne_or_start_rule(
    r: int,
    g: float,
    d_bar: float,
    day_base: int,
    n_days: int,
    has_plan: np.ndarray,
    plan_broken: np.ndarray,
    plan_temp: np.ndarray,
    plan_act: np.ndarray,
    plan_sun9: np.ndarray,
    res_mask: np.uint32,
    after_hours_reserved_only: bool,
    regular_finish_by_close: bool,
) -> float:
    day = int(math.floor(g / 24.0))
    dow = day % 7
    tau = g - 24.0 * day
    d_off = day - day_base
    bit = np.uint32(1 << r)
    hp = (0 <= d_off < n_days) and (has_plan[d_off] != 0)
    if hp and (plan_broken[d_off] & bit) != 0:
        return 24.0 * (day + 1)
    # inline reserve_at
    is_res = False
    if hp and g >= plan_act[d_off] and ((plan_temp[d_off] & bit) != 0 or (r == 9 and plan_sun9[d_off] != 0)):
        is_res = True
    elif ((res_mask & bit) != 0) and (dow != 6 or r == 21):
        is_res = True
    if is_res:
        return g
    can_activate = hp and ((plan_temp[d_off] & bit) != 0 or (r == 9 and plan_sun9[d_off] != 0))
    if dow == 6 and r != 21:
        return plan_act[d_off] if can_activate else 24.0 * (day + 1)
    if after_hours_reserved_only:
        if regular_finish_by_close and d_bar > 10.0 + EPS:
            return plan_act[d_off] if can_activate else math.inf
        if tau >= 10.0:
            return plan_act[d_off] if can_activate else 24.0 * (day + 1)
        if regular_finish_by_close and g + d_bar > 24.0 * day + 10.0 + EPS:
            return plan_act[d_off] if can_activate else 24.0 * (day + 1)
    return g


@nb.njit(cache=True)
def _nb_fast_find_G(
    r: int,
    h: int,
    t_call: float,
    d_bar: float,
    g_start: float,
    or_s0: int,
    or_s1: int,
    or_start: np.ndarray,
    or_end: np.ndarray,
    sg_s0: int,
    sg_s1: int,
    sg_start: np.ndarray,
    sg_end: np.ndarray,
    morn_arr: np.ndarray,
    aft_arr: np.ndarray,
    day_base: int,
    n_days: int,
    bd_mask: np.ndarray,
    has_plan: np.ndarray,
    plan_broken: np.ndarray,
    plan_temp: np.ndarray,
    plan_act: np.ndarray,
    plan_sun9: np.ndarray,
    res_mask: np.uint32,
    lookahead: float,
    on_call: bool,
    after_hours_reserved_only: bool,
    regular_finish_by_close: bool,
) -> float:
    limit = t_call + lookahead
    g = t_call if t_call >= g_start else g_start
    bit = np.uint32(1 << r) if r > 0 else np.uint32(0)

    for _ in range(2000):
        if g > limit + EPS:
            return math.nan
        if r > 0:
            next_g = _nb_ne_or_start_rule(
                r, g, d_bar, day_base, n_days, has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                res_mask, after_hours_reserved_only, regular_finish_by_close,
            )
            if next_g > g:
                g = next_g
                continue
        day = int(math.floor(g / 24.0))
        dow = day % 7
        tau = g - 24.0 * day
        if r > 0:
            d_off = day - day_base
            if 0 <= d_off < n_days and (bd_mask[d_off] & bit) != 0:
                g = 24.0 * (day + 1)
                continue
        if h > 0:
            if tau < 5.0:
                if morn_arr[dow, h] == 0:
                    if aft_arr[dow, h] != 0:
                        g = 24.0 * day + 5.0
                        continue
                    if on_call:
                        g = 24.0 * day + 10.0
                        continue
                    g = 24.0 * (day + 1)
                    continue
            elif tau < 10.0:
                if aft_arr[dow, h] == 0:
                    if on_call:
                        g = 24.0 * day + 10.0
                        continue
                    g = 24.0 * (day + 1)
                    continue
        c_end = g + d_bar
        has_conflict = False
        conflict_end = 0.0
        limit_start = c_end - EPS
        g_thr = g + EPS
        for idx in range(or_s0, or_s1):
            st = or_start[idx]
            if st >= limit_start:
                break
            en = or_end[idx]
            if g_thr <= en and (not has_conflict or en > conflict_end):
                conflict_end = en
                has_conflict = True
        for idx in range(sg_s0, sg_s1):
            st = sg_start[idx]
            if st >= limit_start:
                break
            en = sg_end[idx]
            if g_thr <= en and (not has_conflict or en > conflict_end):
                conflict_end = en
                has_conflict = True
        if has_conflict:
            g = conflict_end
            continue
        return g
    return math.nan


@nb.njit(cache=True)
def _nb_continuous_s_max(
    r: int,
    h: int,
    a: float,
    f_max: float,
    morn_arr: np.ndarray,
    aft_arr: np.ndarray,
    day_base: int,
    n_days: int,
    bd_mask: np.ndarray,
    has_plan: np.ndarray,
    plan_broken: np.ndarray,
    plan_temp: np.ndarray,
    plan_act: np.ndarray,
    plan_sun9: np.ndarray,
    res_mask: np.uint32,
    t_limit: float,
    t_close: float,
    on_call: bool,
    after_hours_reserved_only: bool,
    regular_finish_by_close: bool,
) -> float:
    cur = a
    bit = np.uint32(1 << r)
    for _ in range(64):
        if cur >= f_max - EPS:
            return f_max
        d = int(math.floor(cur / 24.0))
        dow = d % 7
        tau = cur - 24.0 * d
        is_reserved = _nb_reserve_at(
            r, cur, day_base, n_days, has_plan, plan_broken, plan_temp, plan_act, plan_sun9, res_mask
        )
        if not is_reserved and after_hours_reserved_only:
            close_hr = 24.0 * d + t_close
            cap = f_max if f_max < close_hr else close_hr
            if tau < 5.0 - EPS and aft_arr[dow, h] == 0:
                v = 24.0 * d + 5.0
                return cap if cap < v else v
            return cap
        if tau < 5.0 - EPS:
            if aft_arr[dow, h] == 0:
                v = 24.0 * d + 5.0
                return f_max if f_max < v else v
            cur_next = 24.0 * d + 5.0
        elif tau < 10.0 - EPS:
            if not on_call:
                v = 24.0 * d + 10.0
                return f_max if f_max < v else v
            cur_next = 24.0 * d + 10.0
        else:
            nxt_day = d + 1
            cur_next = 24.0 * nxt_day
            if cur_next >= f_max - EPS:
                return f_max
            if cur_next > t_limit:
                return f_max
            nxt_dow = nxt_day % 7
            nxt_off = nxt_day - day_base
            bd_nxt = (0 <= nxt_off < n_days) and ((bd_mask[nxt_off] & bit) != 0)
            if (
                _nb_ne_or_start_rule(
                    r, cur_next, 0.0, day_base, n_days, has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                    res_mask, after_hours_reserved_only, regular_finish_by_close,
                ) != cur_next
                or bd_nxt
            ):
                return cur_next
            if morn_arr[nxt_dow, h] == 0:
                return cur_next
        if cur_next >= f_max - EPS:
            return f_max
        cur = cur_next
    return f_max


@nb.njit(cache=True)
def _nb_bisect_left(arr: np.ndarray, lo: int, hi: int, target: float) -> int:
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@nb.njit(cache=True)
def _nb_enumerate_all_windows(
    spot_r: np.ndarray,
    spot_h: np.ndarray,
    t: float,
    H: float,
    lookahead: float,
    t_close: float,
    on_call: bool,
    after_hours_reserved_only: bool,
    regular_finish_by_close: bool,
    morn_arr: np.ndarray,
    aft_arr: np.ndarray,
    or_off: np.ndarray,
    or_start: np.ndarray,
    or_end: np.ndarray,
    or_sig: np.ndarray,
    or_cid: np.ndarray,
    or_elig: np.ndarray,
    sg_off: np.ndarray,
    sg_start: np.ndarray,
    sg_end: np.ndarray,
    sg_sig: np.ndarray,
    sg_cid: np.ndarray,
    sg_elig: np.ndarray,
    n_cids: int,
    day_base: int,
    bd_mask: np.ndarray,
    has_plan: np.ndarray,
    plan_broken: np.ndarray,
    plan_temp: np.ndarray,
    plan_act: np.ndarray,
    plan_sun9: np.ndarray,
    ov_or: np.ndarray,
    ov_sg: np.ndarray,
    res_mask: np.uint32,
):
    n_spots = len(spot_r)
    n_days = len(bd_mask)
    horizon_end = t + H
    t_limit = t + lookahead

    cap = n_spots * 8
    if cap < 512:
        cap = 512
    w_or = np.empty(cap, dtype=np.int32)
    w_sg = np.empty(cap, dtype=np.int32)
    w_k = np.empty(cap, dtype=np.int32)
    w_aplan = np.empty(cap, dtype=np.float64)
    w_smax = np.empty(cap, dtype=np.float64)
    w_fmax = np.empty(cap, dtype=np.float64)
    w_nahead = np.empty(cap, dtype=np.int32)
    w_sigahead = np.empty(cap, dtype=np.float64)
    w_overdue = np.empty(cap, dtype=np.float64)
    w_segstart = np.empty(cap, dtype=np.float64)

    spot_off = np.empty(n_spots + 1, dtype=np.int32)
    seen_stamp = np.zeros(n_cids if n_cids > 0 else 1, dtype=np.int32)
    stamp = 0
    out_n = 0

    for m in range(n_spots):
        spot_off[m] = out_n
        r = spot_r[m]
        h = spot_h[m]
        or_s0 = or_off[r]
        or_s1 = or_off[r + 1]
        sg_s0 = sg_off[h]
        sg_s1 = sg_off[h + 1]
        ov_r = ov_or[r]
        ov_h = ov_sg[h]
        ov = ov_r if ov_r >= ov_h else ov_h

        g = t
        k = 0
        has_seg_a = False
        seg_a = 0.0
        seg_end = -math.inf

        for _ in range(256):
            if g > horizon_end + EPS:
                break
            a = _nb_fast_find_G(
                r, h, g, 0.0, g,
                or_s0, or_s1, or_start, or_end,
                sg_s0, sg_s1, sg_start, sg_end,
                morn_arr, aft_arr, day_base, n_days, bd_mask,
                has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                res_mask, lookahead, on_call, after_hours_reserved_only, regular_finish_by_close,
            )
            if math.isnan(a) or a > horizon_end + EPS:
                break

            while seg_end <= a + EPS:
                g_seg = t if not has_seg_a else (seg_end + _WINDOW_STEP_EPS)
                sa = _nb_fast_find_G(
                    r, h, g_seg, 0.0, g_seg,
                    0, 0, or_start, or_end,
                    0, 0, sg_start, sg_end,
                    morn_arr, aft_arr, day_base, n_days, bd_mask,
                    has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                    res_mask, lookahead, on_call, after_hours_reserved_only, regular_finish_by_close,
                )
                has_seg_a = True
                if math.isnan(sa) or sa > a + EPS:
                    seg_a = a
                    seg_end = math.inf
                    break
                seg_a = sa
                seg_end = _nb_continuous_s_max(
                    r, h, seg_a, math.inf, morn_arr, aft_arr,
                    day_base, n_days, bd_mask, has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                    res_mask, t_limit, t_close, on_call, after_hours_reserved_only, regular_finish_by_close,
                )

            # next_start(r, h, a)
            f_max = math.inf
            if or_s0 < or_s1:
                i_or = _nb_bisect_left(or_start, or_s0, or_s1, a - EPS)
                if i_or < or_s1:
                    f_max = or_start[i_or]
            if sg_s0 < sg_s1:
                i_sg = _nb_bisect_left(sg_start, sg_s0, sg_s1, a - EPS)
                if i_sg < sg_s1:
                    v_sg = sg_start[i_sg]
                    if v_sg < f_max:
                        f_max = v_sg

            if (
                not _nb_reserve_at(
                    r, a, day_base, n_days, has_plan, plan_broken, plan_temp, plan_act, plan_sun9, res_mask
                )
                and after_hours_reserved_only
            ):
                day_a = int(math.floor(a / 24.0))
                cl = 24.0 * day_a + t_close
                if cl < f_max:
                    f_max = cl

            if f_max <= a + EPS:
                g = a + _WINDOW_STEP_EPS
                continue

            s_max = _nb_continuous_s_max(
                r, h, a, f_max, morn_arr, aft_arr,
                day_base, n_days, bd_mask, has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                res_mask, t_limit, t_close, on_call, after_hours_reserved_only, regular_finish_by_close,
            )
            if s_max <= a + EPS:
                g = (a if a >= s_max else s_max) + _WINDOW_STEP_EPS
                continue

            stamp += 1
            n_ahead = 0
            sigma_ahead = 0.0
            a_lim = a - EPS
            for idx in range(or_s0, or_s1):
                if or_start[idx] >= a_lim:
                    break
                cid = or_cid[idx]
                if cid < 0 or seen_stamp[cid] == stamp:
                    continue
                seen_stamp[cid] = stamp
                if or_elig[idx] != 0:
                    n_ahead += 1
                    sigma_ahead += or_sig[idx]
            for idx in range(sg_s0, sg_s1):
                if sg_start[idx] >= a_lim:
                    break
                cid = sg_cid[idx]
                if cid < 0 or seen_stamp[cid] == stamp:
                    continue
                seen_stamp[cid] = stamp
                if sg_elig[idx] != 0:
                    n_ahead += 1
                    sigma_ahead += sg_sig[idx]

            # Grow buffers if full
            if out_n >= cap:
                new_cap = cap * 2
                n_or_a = np.empty(new_cap, dtype=np.int32); n_or_a[:out_n] = w_or[:out_n]; w_or = n_or_a
                n_sg_a = np.empty(new_cap, dtype=np.int32); n_sg_a[:out_n] = w_sg[:out_n]; w_sg = n_sg_a
                n_k_a = np.empty(new_cap, dtype=np.int32); n_k_a[:out_n] = w_k[:out_n]; w_k = n_k_a
                n_ap = np.empty(new_cap, dtype=np.float64); n_ap[:out_n] = w_aplan[:out_n]; w_aplan = n_ap
                n_sm = np.empty(new_cap, dtype=np.float64); n_sm[:out_n] = w_smax[:out_n]; w_smax = n_sm
                n_fm = np.empty(new_cap, dtype=np.float64); n_fm[:out_n] = w_fmax[:out_n]; w_fmax = n_fm
                n_na = np.empty(new_cap, dtype=np.int32); n_na[:out_n] = w_nahead[:out_n]; w_nahead = n_na
                n_sa = np.empty(new_cap, dtype=np.float64); n_sa[:out_n] = w_sigahead[:out_n]; w_sigahead = n_sa
                n_ov = np.empty(new_cap, dtype=np.float64); n_ov[:out_n] = w_overdue[:out_n]; w_overdue = n_ov
                n_ss = np.empty(new_cap, dtype=np.float64); n_ss[:out_n] = w_segstart[:out_n]; w_segstart = n_ss
                cap = new_cap

            k += 1
            w_or[out_n] = r
            w_sg[out_n] = h
            w_k[out_n] = k
            w_aplan[out_n] = a
            w_smax[out_n] = s_max
            w_fmax[out_n] = f_max
            w_nahead[out_n] = n_ahead
            w_sigahead[out_n] = sigma_ahead
            w_overdue[out_n] = ov
            w_segstart[out_n] = seg_a if (has_seg_a and seg_a < a) else a
            out_n += 1

            if s_max < f_max - EPS:
                g = s_max + _WINDOW_STEP_EPS
            else:
                if math.isinf(f_max):
                    break
                g = f_max

    spot_off[n_spots] = out_n
    return (
        spot_off,
        w_or[:out_n],
        w_sg[:out_n],
        w_k[:out_n],
        w_aplan[:out_n],
        w_smax[:out_n],
        w_fmax[:out_n],
        w_nahead[:out_n],
        w_sigahead[:out_n],
        w_overdue[:out_n],
        w_segstart[:out_n],
    )


@nb.njit(cache=True)
def _nb_build_all_tables(
    spec_or_off: np.ndarray,
    spec_ors: np.ndarray,
    spec_sg_off: np.ndarray,
    spec_sgs: np.ndarray,
    spec_dbar: np.ndarray,
    t: float,
    lookahead: float,
    on_call: bool,
    after_hours_reserved_only: bool,
    regular_finish_by_close: bool,
    morn_arr: np.ndarray,
    aft_arr: np.ndarray,
    or_off: np.ndarray,
    or_start: np.ndarray,
    or_end: np.ndarray,
    sg_off: np.ndarray,
    sg_start: np.ndarray,
    sg_end: np.ndarray,
    day_base: int,
    bd_mask: np.ndarray,
    has_plan: np.ndarray,
    plan_broken: np.ndarray,
    plan_temp: np.ndarray,
    plan_act: np.ndarray,
    plan_sun9: np.ndarray,
    res_mask: np.uint32,
):
    """Batch Numba equivalent of ``tuple_table.build_specialty_table`` across all active specialties."""
    n_sp = len(spec_dbar)
    n_days = len(bd_mask)

    # Compute exact upper bound on total rows across all specialties
    total_max = 0
    total_ors = len(spec_ors)
    total_sgs = len(spec_sgs)
    for si in range(n_sp):
        total_max += (spec_or_off[si + 1] - spec_or_off[si]) * (spec_sg_off[si + 1] - spec_sg_off[si])

    row_off = np.empty(n_sp + 1, dtype=np.int32)
    out_or = np.empty(total_max if total_max > 0 else 1, dtype=np.int32)
    out_sg = np.empty(total_max if total_max > 0 else 1, dtype=np.int32)
    out_G = np.empty(total_max if total_max > 0 else 1, dtype=np.float64)
    g_or_all = np.empty(total_ors if total_ors > 0 else 1, dtype=np.float64)
    g_sg_all = np.empty(total_sgs if total_sgs > 0 else 1, dtype=np.float64)

    out_n = 0
    for si in range(n_sp):
        row_off[si] = out_n
        d_bar = spec_dbar[si]
        ro0 = spec_or_off[si]
        ro1 = spec_or_off[si + 1]
        so0 = spec_sg_off[si]
        so1 = spec_sg_off[si + 1]

        for j in range(ro0, ro1):
            r = spec_ors[j]
            g_or_all[j] = _nb_fast_find_G(
                r, 0, t, d_bar, t,
                or_off[r], or_off[r + 1], or_start, or_end,
                0, 0, sg_start, sg_end,
                morn_arr, aft_arr, day_base, n_days, bd_mask,
                has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                res_mask, lookahead, on_call, after_hours_reserved_only, regular_finish_by_close,
            )
        for j in range(so0, so1):
            h = spec_sgs[j]
            g_sg_all[j] = _nb_fast_find_G(
                0, h, t, d_bar, t,
                0, 0, or_start, or_end,
                sg_off[h], sg_off[h + 1], sg_start, sg_end,
                morn_arr, aft_arr, day_base, n_days, bd_mask,
                has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                res_mask, lookahead, on_call, after_hours_reserved_only, regular_finish_by_close,
            )

        for jr in range(ro0, ro1):
            gr = g_or_all[jr]
            if math.isnan(gr):
                continue
            r = spec_ors[jr]
            or_s0 = or_off[r]
            or_s1 = or_off[r + 1]
            for jh in range(so0, so1):
                gh = g_sg_all[jh]
                if math.isnan(gh):
                    continue
                h = spec_sgs[jh]
                if abs(gr - gh) <= EPS:
                    g = gr
                else:
                    g_st = gr if gr >= gh else gh
                    g = _nb_fast_find_G(
                        r, h, t, d_bar, g_st,
                        or_s0, or_s1, or_start, or_end,
                        sg_off[h], sg_off[h + 1], sg_start, sg_end,
                        morn_arr, aft_arr, day_base, n_days, bd_mask,
                        has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
                        res_mask, lookahead, on_call, after_hours_reserved_only, regular_finish_by_close,
                    )
                if not math.isnan(g):
                    out_or[out_n] = r
                    out_sg[out_n] = h
                    out_G[out_n] = g
                    out_n += 1
    row_off[n_sp] = out_n
    return row_off, out_or[:out_n], out_sg[:out_n], out_G[:out_n], g_or_all, g_sg_all
