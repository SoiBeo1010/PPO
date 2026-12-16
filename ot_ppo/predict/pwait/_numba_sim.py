"""Numba JIT kernels for continuous spot-availability P_wait simulation.

Exact mirror of ``simulate_specialty_reference`` in ``p_wait.py``.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

EPS = 1e-9
WAIT_EPS = 1e-6
K_MAX = 25
O_MAX = 30
Q_MAX = 10
_MAX_BUSY = 128

@nb.njit(cache=True)
def _nb_sample_window_starts(
    spot_off: np.ndarray,
    w_or: np.ndarray,
    w_sg: np.ndarray,
    w_aplan: np.ndarray,
    w_nahead: np.ndarray,
    w_segstart: np.ndarray,
    m_all: np.ndarray,
    sdp_all: np.ndarray,
    t: float,
    Z: np.ndarray,
    perm: np.ndarray,
    deterministic: bool,
) -> np.ndarray:
    n_w = len(w_or)
    n_o = len(Z)
    a_mat = np.empty((n_w, n_o), dtype=np.float64)
    n_spots = len(spot_off) - 1
    for s_i in range(n_spots):
        w0 = spot_off[s_i]
        w1 = spot_off[s_i + 1]
        if w0 >= w1:
            continue
        r = w_or[w0]
        h = w_sg[w0]
        for idx in range(w0, w1):
            if w_nahead[idx] == 0 or deterministic or sdp_all[idx] <= 0.0:
                ap = w_aplan[idx]
                for o in range(n_o):
                    a_mat[idx, o] = ap
            else:
                mi = m_all[idx]
                si = sdp_all[idx]
                seg = w_segstart[idx]
                for o in range(n_o):
                    z = Z[perm[r, h, o]]
                    val = math.expm1(mi + z * si)
                    if val < 0.0:
                        val = 0.0
                    cand = t + val
                    a_mat[idx, o] = seg if seg > cand else cand
            if idx > w0:
                prev = idx - 1
                for o in range(n_o):
                    if a_mat[prev, o] > a_mat[idx, o]:
                        a_mat[idx, o] = a_mat[prev, o]
    return a_mat



@nb.njit(cache=True)
def _nb_push_past(
    x: float,
    d: float,
    s_max: float,
    f_max: float,
    or_bs: np.ndarray,
    or_be: np.ndarray,
    or_len: int,
    sg_bs: np.ndarray,
    sg_be: np.ndarray,
    sg_len: int,
    fit_check: bool,
) -> float:
    while True:
        x_end = (x + d - EPS) if fit_check else (x + EPS)
        conflict = -1.0
        for idx in range(or_len):
            bs = or_bs[idx]
            be = or_be[idx]
            if bs < x_end and x < be - EPS and be > conflict:
                conflict = be
        for idx in range(sg_len):
            bs = sg_bs[idx]
            be = sg_be[idx]
            if bs < x_end and x < be - EPS and be > conflict:
                conflict = be
        if conflict < 0.0:
            break
        x = conflict
        if x > s_max + EPS or (fit_check and x + d > f_max + EPS):
            return -1.0
    if x > s_max + EPS or (fit_check and x + d > f_max + EPS):
        return -1.0
    return x


@nb.njit(cache=True)
def _nb_other_reserve(
    r: int,
    arr_t: float,
    dur: float,
    plan_bs: np.ndarray,
    plan_be: np.ndarray,
    sim_bs: np.ndarray,
    sim_be: np.ndarray,
    sim_len: int,
    tol: float,
) -> float:
    x = arr_t
    n_plan = len(plan_bs)
    while True:
        if r == 9:
            d = int(math.floor(x / 24.0))
            if d % 7 == 6:
                x = 24.0 * (d + 1)
                if x > arr_t + tol + EPS:
                    return -1.0
                continue
        conflict = -1.0
        x_end = x + dur - EPS
        for idx in range(n_plan):
            bs = plan_bs[idx]
            be = plan_be[idx]
            if bs < x_end and x < be - EPS and be > conflict:
                conflict = be
        for idx in range(sim_len):
            bs = sim_bs[idx]
            be = sim_be[idx]
            if bs < x_end and x < be - EPS and be > conflict:
                conflict = be
        if conflict < 0.0:
            return x if x <= arr_t + tol + EPS else -1.0
        x = conflict
        if x > arr_t + tol + EPS:
            return -1.0


@nb.njit(cache=True)
def _nb_surv_le(ia: int, ib: int, ao_col: np.ndarray, w_or: np.ndarray, w_sg: np.ndarray) -> bool:
    aoa = ao_col[ia]
    aob = ao_col[ib]
    if aoa != aob:
        return aoa < aob
    ra = w_or[ia]
    rb = w_or[ib]
    pa = 0 if (ra == 9 or ra == 21) else 1
    pb = 0 if (rb == 9 or rb == 21) else 1
    if pa != pb:
        return pa < pb
    if ra != rb:
        return ra < rb
    return w_sg[ia] <= w_sg[ib]


@nb.njit(cache=True)
def _nb_merge_sort_surv(
    arr: np.ndarray,
    tmp: np.ndarray,
    n: int,
    ao_col: np.ndarray,
    w_or: np.ndarray,
    w_sg: np.ndarray,
) -> None:
    """Stable O(N log N) bottom-up merge sort matching Python Timsort on (ao, res_pri, r, h)."""
    if n <= 1:
        return
    run = 16
    for start in range(0, n, run):
        end = start + run
        if end > n:
            end = n
        for i in range(start + 1, end):
            ki = arr[i]
            j = i - 1
            while j >= start and not _nb_surv_le(arr[j], ki, ao_col, w_or, w_sg):
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = ki
    width = run
    while width < n:
        for left in range(0, n, 2 * width):
            mid = left + width
            if mid >= n:
                break
            right = left + 2 * width
            if right > n:
                right = n
            if _nb_surv_le(arr[mid - 1], arr[mid], ao_col, w_or, w_sg):
                continue
            i = left
            j = mid
            k = left
            while i < mid and j < right:
                if _nb_surv_le(arr[i], arr[j], ao_col, w_or, w_sg):
                    tmp[k] = arr[i]
                    i += 1
                else:
                    tmp[k] = arr[j]
                    j += 1
                k += 1
            while i < mid:
                tmp[k] = arr[i]
                i += 1
                k += 1
            while j < right:
                tmp[k] = arr[j]
                j += 1
                k += 1
            for idx in range(left, right):
                arr[idx] = tmp[idx]
        width *= 2


@nb.njit(cache=True)
def _nb_sim_outer_loop(
    w_or: np.ndarray,
    w_sg: np.ndarray,
    w_k: np.ndarray,
    w_smax: np.ndarray,
    w_fmax: np.ndarray,
    a_mat: np.ndarray,
    e_s: np.ndarray,
    n_s: np.ndarray,
    e_o: np.ndarray,
    u_o: np.ndarray,
    n_o_arr: np.ndarray,
    n_q: np.ndarray,
    pend_is_s: np.ndarray,
    pend_res: np.ndarray,
    pend_mu: np.ndarray,
    pend_sig: np.ndarray,
    plan9_bs: np.ndarray,
    plan9_be: np.ndarray,
    plan21_bs: np.ndarray,
    plan21_be: np.ndarray,
    other_cdf: np.ndarray,
    other_mu: np.ndarray,
    other_sig: np.ndarray,
    t: float,
    H: float,
    lam_s: float,
    d_bar_s: float,
    mu_s: float,
    sig_s: float,
    setup_cleanup: float,
    lam_other: float,
    tol_res: float,
    max_surgeon: int,
    max_ne: int,
    reuse: bool,
    first_only: bool,
    use_reserved: bool,
    other_spec: bool,
    fit_check: bool,
    fixed_dur: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    n_w = len(w_or)
    n_outer = a_mat.shape[1]
    n_inner = e_s.shape[0]
    n_pend = len(pend_is_s)
    p_outer = np.zeros(n_outer, dtype=np.float64)
    ew_outer = np.zeros(n_outer, dtype=np.float64)
    n_overflow = 0

    # Pre-allocate scratch buffers for outer sort and inner busy tracking
    surv_idx = np.empty(n_w, dtype=np.int32)
    tmp_idx = np.empty(n_w, dtype=np.int32)
    ao_col = np.empty(n_w, dtype=np.float64)
    res_auto_idx = np.empty(n_w, dtype=np.int32)
    res_only_idx = np.empty(n_w, dtype=np.int32)

    max_ev = n_pend + K_MAX + O_MAX
    ev_t = np.empty(max_ev, dtype=np.float64)
    ev_ord = np.empty(max_ev, dtype=np.int32)
    ev_spec = np.empty(max_ev, dtype=np.int8)
    ev_res = np.empty(max_ev, dtype=np.int8)
    ev_dur = np.empty(max_ev, dtype=np.float64)
    ev_perm = np.empty(max_ev, dtype=np.int32)

    or_bs = np.empty((22, _MAX_BUSY), dtype=np.float64)
    or_be = np.empty((22, _MAX_BUSY), dtype=np.float64)
    or_len = np.zeros(22, dtype=np.int32)
    touched_or = np.empty(22, dtype=np.int32)

    sg_bs = np.empty((max_surgeon + 1, _MAX_BUSY), dtype=np.float64)
    sg_be = np.empty((max_surgeon + 1, _MAX_BUSY), dtype=np.float64)
    sg_len = np.zeros(max_surgeon + 1, dtype=np.int32)
    touched_sg = np.empty(max_ev + 4, dtype=np.int32)

    used_or = np.zeros(22, dtype=np.int8)
    used_sg = np.zeros(max_surgeon + 1, dtype=np.int8)
    used_spot = np.zeros((22, max_surgeon + 1), dtype=np.int8)

    # Pre-build inner arrival schedules (independent of outer sample o!)
    all_last_spec = np.empty(n_inner, dtype=np.int32)
    active_inners = np.empty(n_inner, dtype=np.int32)
    n_active_inner = 0
    all_t = np.empty((n_inner, max_ev), dtype=np.float64)
    all_spec = np.empty((n_inner, max_ev), dtype=np.int8)
    all_res = np.empty((n_inner, max_ev), dtype=np.int8)
    all_dur = np.empty((n_inner, max_ev), dtype=np.float64)

    n_other_cdf = len(other_cdf)
    for i in range(n_inner):
        cnt = 0
        for q in range(n_pend):
            d_val = setup_cleanup + math.exp(pend_mu[q] + pend_sig[q] * n_q[i, q % Q_MAX])
            ev_t[cnt] = t
            ev_ord[cnt] = q
            ev_spec[cnt] = pend_is_s[q]
            ev_res[cnt] = pend_res[q]
            ev_dur[cnt] = d_val
            cnt += 1

        if lam_s > 0.0:
            cur_t = t
            k_cnt = 0
            for k in range(K_MAX):
                cur_t += e_s[i, k] / lam_s
                if cur_t >= t + H - EPS:
                    break
                if max_ne >= 0 and k_cnt >= max_ne:
                    break
                k_cnt += 1
                if fixed_dur:
                    d_val = d_bar_s
                else:
                    d_val = setup_cleanup + math.exp(mu_s + sig_s * n_s[i, k])
                ev_t[cnt] = cur_t
                ev_ord[cnt] = 1000 + k
                ev_spec[cnt] = 1
                ev_res[cnt] = 0
                ev_dur[cnt] = d_val
                cnt += 1
                if k == K_MAX - 1 and cur_t < t + H - EPS and (max_ne < 0 or k_cnt < max_ne):
                    n_overflow += 1

        if other_spec and use_reserved and lam_other > 0.0:
            cur_t = t
            for k in range(O_MAX):
                cur_t += e_o[i, k] / lam_other
                if cur_t >= t + H - EPS:
                    break
                u = u_o[i, k]
                sp_idx = 0
                while sp_idx < n_other_cdf - 1 and other_cdf[sp_idx] <= u:
                    sp_idx += 1
                d_val = setup_cleanup + math.exp(other_mu[sp_idx] + other_sig[sp_idx] * n_o_arr[i, k])
                ev_t[cnt] = cur_t
                ev_ord[cnt] = 2000 + k
                ev_spec[cnt] = 0
                ev_res[cnt] = 0
                ev_dur[cnt] = d_val
                cnt += 1
                if k == O_MAX - 1:
                    n_overflow += 1

        # Sort events for inner i by (T, tier, ord)
        for idx in range(cnt):
            ev_perm[idx] = idx
        for a_i in range(1, cnt):
            key_idx = ev_perm[a_i]
            kt = ev_t[key_idx]
            ko = ev_ord[key_idx]
            ktier = 0 if ko < 1000 else (1 if ev_spec[key_idx] == 1 else 2)
            b_i = a_i - 1
            while b_i >= 0:
                pj = ev_perm[b_i]
                pt = ev_t[pj]
                po = ev_ord[pj]
                ptier = 0 if po < 1000 else (1 if ev_spec[pj] == 1 else 2)
                if (pt > kt) or (pt == kt and (ptier > ktier or (ptier == ktier and po > ko))):
                    ev_perm[b_i + 1] = pj
                    b_i -= 1
                else:
                    break
            ev_perm[b_i + 1] = key_idx

        last_sp = -1
        for p_i in range(cnt):
            idx = ev_perm[p_i]
            sp_flag = ev_spec[idx]
            all_t[i, p_i] = ev_t[idx]
            all_spec[i, p_i] = sp_flag
            all_res[i, p_i] = ev_res[idx]
            all_dur[i, p_i] = ev_dur[idx]
            if sp_flag == 1:
                last_sp = p_i
        all_last_spec[i] = last_sp
        if last_sp >= 0:
            active_inners[n_active_inner] = i
            n_active_inner += 1

    n_overflow_total = n_overflow * n_outer
    if n_active_inner == 0:
        return p_outer, ew_outer, n_overflow_total

    for o in range(n_outer):
        n_surv = 0
        n_res_only = 0
        n_res_auto = 0
        for idx in range(n_w):
            ao = a_mat[idx, o]
            ao_col[idx] = ao
            if first_only and w_k[idx] != 1:
                continue
            r = w_or[idx]
            if not use_reserved and (r == 9 or r == 21):
                continue
            if ao <= w_smax[idx] + EPS:
                surv_idx[n_surv] = idx
                n_surv += 1
                if r == 9 or r == 21:
                    res_auto_idx[n_res_auto] = idx
                    n_res_auto += 1

        _nb_merge_sort_surv(surv_idx, tmp_idx, n_surv, ao_col, w_or, w_sg)

        for idx_s in range(n_surv):
            idx = surv_idx[idx_s]
            r = w_or[idx]
            if r == 9 or r == 21:
                res_only_idx[n_res_only] = idx
                n_res_only += 1

        # Sort res_auto_idx by (0 if r==9 else 1, h, ao)
        for a_i in range(1, n_res_auto):
            ki = res_auto_idx[a_i]
            kr9 = 0 if w_or[ki] == 9 else 1
            kh = w_sg[ki]
            kao = ao_col[ki]
            b_i = a_i - 1
            while b_i >= 0:
                pj = res_auto_idx[b_i]
                pr9 = 0 if w_or[pj] == 9 else 1
                ph = w_sg[pj]
                pao = ao_col[pj]
                if (pr9 > kr9) or (pr9 == kr9 and (ph > kh or (ph == kh and pao > kao))):
                    res_auto_idx[b_i + 1] = pj
                    b_i -= 1
                else:
                    break
            res_auto_idx[b_i + 1] = ki

        waited_cnt = 0
        ew_sum = 0.0
        for ai in range(n_active_inner):
            i = active_inners[ai]
            n_tor = 0
            n_tsg = 0
            if not reuse:
                used_or[:] = 0
                used_sg[:] = 0
                used_spot[:, :] = 0

            ev_lim = all_last_spec[i] + 1
            any_waited = False

            for e_i in range(ev_lim):
                arr_t = all_t[i, e_i]
                is_spec = all_spec[i, e_i]
                r_only = all_res[i, e_i]
                dur = all_dur[i, e_i]

                if is_spec == 0:
                    x9 = _nb_other_reserve(9, arr_t, dur, plan9_bs, plan9_be, or_bs[9], or_be[9], or_len[9], tol_res)
                    if x9 >= 0.0:
                        pos = or_len[9]
                        if pos < _MAX_BUSY:
                            if pos == 0:
                                touched_or[n_tor] = 9
                                n_tor += 1
                            or_bs[9, pos] = x9
                            or_be[9, pos] = x9 + dur
                            or_len[9] = pos + 1
                    else:
                        x21 = _nb_other_reserve(21, arr_t, dur, plan21_bs, plan21_be, or_bs[21], or_be[21], or_len[21], tol_res)
                        if x21 >= 0.0:
                            pos = or_len[21]
                            if pos < _MAX_BUSY:
                                if pos == 0:
                                    touched_or[n_tor] = 21
                                    n_tor += 1
                                or_bs[21, pos] = x21
                                or_be[21, pos] = x21 + dur
                                or_len[21] = pos + 1
                    continue

                chosen_x = -1.0
                chosen_r = -1
                chosen_h = -1

                if use_reserved:
                    for j in range(n_res_auto):
                        w_i = res_auto_idx[j]
                        ao = ao_col[w_i]
                        if ao > arr_t + tol_res + EPS:
                            continue
                        r = w_or[w_i]
                        h = w_sg[w_i]
                        if not reuse and (used_spot[r, h] or (first_only and (used_or[r] or used_sg[h]))):
                            continue
                        x = _nb_push_past(
                            arr_t if arr_t > ao else ao,
                            dur,
                            w_smax[w_i],
                            w_fmax[w_i],
                            or_bs[r], or_be[r], or_len[r],
                            sg_bs[h], sg_be[h], sg_len[h],
                            fit_check,
                        )
                        if x >= 0.0 and x <= arr_t + tol_res + EPS:
                            chosen_x = x
                            chosen_r = r
                            chosen_h = h
                            break

                if chosen_x < 0.0:
                    best_x = -1.0
                    best_pri = 2
                    best_r = 999
                    best_h = 999999
                    n_cands = n_res_only if r_only else n_surv
                    for j in range(n_cands):
                        w_i = res_only_idx[j] if r_only else surv_idx[j]
                        ao = ao_col[w_i]
                        if best_x >= 0.0 and ao > best_x + EPS:
                            break
                        r = w_or[w_i]
                        h = w_sg[w_i]
                        if not reuse and (used_spot[r, h] or (first_only and (used_or[r] or used_sg[h]))):
                            continue
                        x = _nb_push_past(
                            arr_t if arr_t > ao else ao,
                            dur,
                            w_smax[w_i],
                            w_fmax[w_i],
                            or_bs[r], or_be[r], or_len[r],
                            sg_bs[h], sg_be[h], sg_len[h],
                            fit_check,
                        )
                        if x < 0.0:
                            continue
                        pri = 0 if (r == 9 or r == 21) else 1
                        if best_x < 0.0 or (x < best_x) or (
                            x == best_x and (pri < best_pri or (pri == best_pri and (r < best_r or (r == best_r and h < best_h))))
                        ):
                            best_x = x
                            best_pri = pri
                            best_r = r
                            best_h = h
                    if best_x >= 0.0:
                        chosen_x = best_x
                        chosen_r = best_r
                        chosen_h = best_h

                if chosen_x < 0.0:
                    any_waited = True
                    cens = t + H - arr_t
                    if cens > 0.0:
                        ew_sum += cens
                else:
                    if chosen_x - arr_t > WAIT_EPS:
                        any_waited = True
                    if chosen_x > arr_t:
                        ew_sum += chosen_x - arr_t
                    if reuse:
                        pr = or_len[chosen_r]
                        if pr < _MAX_BUSY:
                            if pr == 0:
                                touched_or[n_tor] = chosen_r
                                n_tor += 1
                            or_bs[chosen_r, pr] = chosen_x
                            or_be[chosen_r, pr] = chosen_x + dur
                            or_len[chosen_r] = pr + 1
                        ps = sg_len[chosen_h]
                        if ps < _MAX_BUSY:
                            if ps == 0:
                                touched_sg[n_tsg] = chosen_h
                                n_tsg += 1
                            sg_bs[chosen_h, ps] = chosen_x
                            sg_be[chosen_h, ps] = chosen_x + dur
                            sg_len[chosen_h] = ps + 1
                    else:
                        used_spot[chosen_r, chosen_h] = 1
                        if first_only:
                            used_or[chosen_r] = 1
                            used_sg[chosen_h] = 1

            for k_c in range(n_tor):
                or_len[touched_or[k_c]] = 0
            for k_c in range(n_tsg):
                sg_len[touched_sg[k_c]] = 0

            if any_waited:
                waited_cnt += 1
        p_outer[o] = waited_cnt / float(n_inner)
        ew_outer[o] = ew_sum / float(n_inner)

    return p_outer, ew_outer, n_overflow_total


@nb.njit(cache=True)
def _nb_sim_all_specialties(
    active_specs: np.ndarray,
    spec_spot_off: np.ndarray,
    spec_spot_idx: np.ndarray,
    spot_off: np.ndarray,
    w_or: np.ndarray,
    w_sg: np.ndarray,
    w_aplan: np.ndarray,
    w_smax: np.ndarray,
    w_fmax: np.ndarray,
    w_nahead: np.ndarray,
    sdp_all: np.ndarray,
    a_all: np.ndarray,
    sp_lam_s: np.ndarray,
    sp_dbar_s: np.ndarray,
    sp_mu_s: np.ndarray,
    sp_sig_s: np.ndarray,
    sp_lam_other: np.ndarray,
    sp_other_off: np.ndarray,
    sp_other_cdf: np.ndarray,
    sp_other_mu: np.ndarray,
    sp_other_sig: np.ndarray,
    setup_cleanup: float,
    E_s_all: np.ndarray,
    N_s_all: np.ndarray,
    E_o: np.ndarray,
    U_o: np.ndarray,
    N_o: np.ndarray,
    N_q: np.ndarray,
    pend_spec: np.ndarray,
    pend_res: np.ndarray,
    pend_mu: np.ndarray,
    pend_sig: np.ndarray,
    plan9_bs: np.ndarray,
    plan9_be: np.ndarray,
    plan21_bs: np.ndarray,
    plan21_be: np.ndarray,
    t: float,
    H: float,
    tol_res: float,
    max_surgeon: int,
):
    """Batch Numba simulation for all active specialties in one call (default config: reuse=True, fit_check=True)."""
    n_sp = len(active_specs)
    n_w_tot = len(w_or)
    n_outer = a_all.shape[1]
    n_inner = E_o.shape[0]
    n_pend = len(pend_spec)

    p_outer_all = np.zeros((n_sp, n_outer), dtype=np.float64)
    ew_outer_all = np.zeros((n_sp, n_outer), dtype=np.float64)
    best_tau_all = np.full((n_sp, n_outer), H, dtype=np.float64)
    sd1_all = np.zeros(n_sp, dtype=np.float64)
    overflow_all = np.zeros(n_sp, dtype=np.int32)

    # Shared scratch buffers allocated ONCE for all specialties
    buf_cap = n_w_tot if n_w_tot > 0 else 1
    sw_idx = np.empty(buf_cap, dtype=np.int32)
    sw_or = np.empty(buf_cap, dtype=np.int32)
    sw_sg = np.empty(buf_cap, dtype=np.int32)
    sw_smax = np.empty(buf_cap, dtype=np.float64)
    sw_fmax = np.empty(buf_cap, dtype=np.float64)
    sw_ao = np.empty(buf_cap, dtype=np.float64)
    surv_idx = np.empty(buf_cap, dtype=np.int32)
    tmp_idx = np.empty(buf_cap, dtype=np.int32)
    res_auto_idx = np.empty(buf_cap, dtype=np.int32)
    res_only_idx = np.empty(buf_cap, dtype=np.int32)

    max_ev = n_pend + K_MAX + O_MAX
    ev_t = np.empty(max_ev, dtype=np.float64)
    ev_ord = np.empty(max_ev, dtype=np.int32)
    ev_spec = np.empty(max_ev, dtype=np.int8)
    ev_res = np.empty(max_ev, dtype=np.int8)
    ev_dur = np.empty(max_ev, dtype=np.float64)
    ev_perm = np.empty(max_ev, dtype=np.int32)

    all_last_spec = np.empty(n_inner, dtype=np.int32)
    active_inners = np.empty(n_inner, dtype=np.int32)
    all_t = np.empty((n_inner, max_ev), dtype=np.float64)
    all_spec = np.empty((n_inner, max_ev), dtype=np.int8)
    all_res = np.empty((n_inner, max_ev), dtype=np.int8)
    all_dur = np.empty((n_inner, max_ev), dtype=np.float64)

    or_bs = np.empty((22, _MAX_BUSY), dtype=np.float64)
    or_be = np.empty((22, _MAX_BUSY), dtype=np.float64)
    or_len = np.zeros(22, dtype=np.int32)
    touched_or = np.empty(22, dtype=np.int32)

    sg_bs = np.empty((max_surgeon + 1, _MAX_BUSY), dtype=np.float64)
    sg_be = np.empty((max_surgeon + 1, _MAX_BUSY), dtype=np.float64)
    sg_len = np.zeros(max_surgeon + 1, dtype=np.int32)
    touched_sg = np.empty(max_ev + 4, dtype=np.int32)

    for si in range(n_sp):
        s = active_specs[si]
        lam_s = sp_lam_s[si]
        d_bar_s = sp_dbar_s[si]
        mu_s = sp_mu_s[si]
        sig_s = sp_sig_s[si]
        lam_other = sp_lam_other[si]
        o_off0 = sp_other_off[si]
        o_off1 = sp_other_off[si + 1]
        n_other_cdf = o_off1 - o_off0

        # Gather specialty windows in exact spec_ors x spec_surgeons order
        n_sw = 0
        earliest_wi = -1
        earliest_ap = math.inf
        earliest_r = 999999
        earliest_h = 999999
        for p in range(spec_spot_off[si], spec_spot_off[si + 1]):
            sp_i = spec_spot_idx[p]
            w0 = spot_off[sp_i]
            w1 = spot_off[sp_i + 1]
            for wi in range(w0, w1):
                sw_idx[n_sw] = wi
                r = w_or[wi]
                h = w_sg[wi]
                sw_or[n_sw] = r
                sw_sg[n_sw] = h
                sw_smax[n_sw] = w_smax[wi]
                sw_fmax[n_sw] = w_fmax[wi]
                ap = w_aplan[wi]
                if (ap < earliest_ap) or (ap == earliest_ap and (r < earliest_r or (r == earliest_r and h < earliest_h))):
                    earliest_ap = ap
                    earliest_r = r
                    earliest_h = h
                    earliest_wi = wi
                n_sw += 1

        if earliest_wi >= 0 and w_nahead[earliest_wi] > 0:
            sd1_all[si] = sdp_all[earliest_wi]
        else:
            sd1_all[si] = 0.0

        has_pend_s = False
        for q in range(n_pend):
            if pend_spec[q] == s:
                has_pend_s = True
                break

        if lam_s <= 0.0 and not has_pend_s:
            # Still compute best_tau_all for tau1_mid
            if n_sw > 0:
                for o in range(n_outer):
                    bt = math.inf
                    for u in range(n_sw):
                        ao = a_all[sw_idx[u], o]
                        if ao <= sw_smax[u] + EPS and ao + d_bar_s <= sw_fmax[u] + EPS:
                            dt = ao - t
                            if dt < bt:
                                bt = dt
                    if not math.isinf(bt):
                        best_tau_all[si, o] = bt
            continue

        # Build inner arrival schedules for specialty s
        n_overflow = 0
        n_active_inner = 0
        e_s = E_s_all[s]
        n_s = N_s_all[s]
        for i in range(n_inner):
            cnt = 0
            for q in range(n_pend):
                d_val = setup_cleanup + math.exp(pend_mu[q] + pend_sig[q] * N_q[i, q % Q_MAX])
                ev_t[cnt] = t
                ev_ord[cnt] = q
                ev_spec[cnt] = 1 if pend_spec[q] == s else 0
                ev_res[cnt] = pend_res[q]
                ev_dur[cnt] = d_val
                cnt += 1

            if lam_s > 0.0:
                cur_t = t
                for k in range(K_MAX):
                    cur_t += e_s[i, k] / lam_s
                    if cur_t >= t + H - EPS:
                        break
                    d_val = setup_cleanup + math.exp(mu_s + sig_s * n_s[i, k])
                    ev_t[cnt] = cur_t
                    ev_ord[cnt] = 1000 + k
                    ev_spec[cnt] = 1
                    ev_res[cnt] = 0
                    ev_dur[cnt] = d_val
                    cnt += 1
                    if k == K_MAX - 1 and cur_t < t + H - EPS:
                        n_overflow += 1

            if lam_other > 0.0:
                cur_t = t
                for k in range(O_MAX):
                    cur_t += E_o[i, k] / lam_other
                    if cur_t >= t + H - EPS:
                        break
                    u_v = U_o[i, k]
                    sp_idx = 0
                    while sp_idx < n_other_cdf - 1 and sp_other_cdf[o_off0 + sp_idx] <= u_v:
                        sp_idx += 1
                    d_val = setup_cleanup + math.exp(sp_other_mu[o_off0 + sp_idx] + sp_other_sig[o_off0 + sp_idx] * N_o[i, k])
                    ev_t[cnt] = cur_t
                    ev_ord[cnt] = 2000 + k
                    ev_spec[cnt] = 0
                    ev_res[cnt] = 0
                    ev_dur[cnt] = d_val
                    cnt += 1
                    if k == O_MAX - 1:
                        n_overflow += 1

            # Sort events for inner i by (T, tier, ord)
            for idx in range(cnt):
                ev_perm[idx] = idx
            for a_i in range(1, cnt):
                key_idx = ev_perm[a_i]
                kt = ev_t[key_idx]
                ko = ev_ord[key_idx]
                ktier = 0 if ko < 1000 else (1 if ev_spec[key_idx] == 1 else 2)
                b_i = a_i - 1
                while b_i >= 0:
                    pj = ev_perm[b_i]
                    pt = ev_t[pj]
                    po = ev_ord[pj]
                    ptier = 0 if po < 1000 else (1 if ev_spec[pj] == 1 else 2)
                    if (pt > kt) or (pt == kt and (ptier > ktier or (ptier == ktier and po > ko))):
                        ev_perm[b_i + 1] = pj
                        b_i -= 1
                    else:
                        break
                ev_perm[b_i + 1] = key_idx

            last_sp = -1
            for p_i in range(cnt):
                idx = ev_perm[p_i]
                sp_flag = ev_spec[idx]
                all_t[i, p_i] = ev_t[idx]
                all_spec[i, p_i] = sp_flag
                all_res[i, p_i] = ev_res[idx]
                all_dur[i, p_i] = ev_dur[idx]
                if sp_flag == 1:
                    last_sp = p_i
            all_last_spec[i] = last_sp
            if last_sp >= 0:
                active_inners[n_active_inner] = i
                n_active_inner += 1

        overflow_all[si] = n_overflow * n_outer

        if n_active_inner == 0:
            if n_sw > 0:
                for o in range(n_outer):
                    bt = math.inf
                    for u in range(n_sw):
                        ao = a_all[sw_idx[u], o]
                        if ao <= sw_smax[u] + EPS and ao + d_bar_s <= sw_fmax[u] + EPS:
                            dt = ao - t
                            if dt < bt:
                                bt = dt
                    if not math.isinf(bt):
                        best_tau_all[si, o] = bt
            continue

        for o in range(n_outer):
            n_surv = 0
            n_res_only = 0
            n_res_auto = 0
            bt = math.inf
            for u in range(n_sw):
                ao = a_all[sw_idx[u], o]
                sw_ao[u] = ao
                smax = sw_smax[u]
                if ao <= smax + EPS:
                    if ao + d_bar_s <= sw_fmax[u] + EPS:
                        dt = ao - t
                        if dt < bt:
                            bt = dt
                    surv_idx[n_surv] = u
                    n_surv += 1
                    r = sw_or[u]
                    if r == 9 or r == 21:
                        res_auto_idx[n_res_auto] = u
                        n_res_auto += 1
            if not math.isinf(bt):
                best_tau_all[si, o] = bt

            _nb_merge_sort_surv(surv_idx, tmp_idx, n_surv, sw_ao, sw_or, sw_sg)

            for idx_s in range(n_surv):
                u = surv_idx[idx_s]
                r = sw_or[u]
                if r == 9 or r == 21:
                    res_only_idx[n_res_only] = u
                    n_res_only += 1

            for a_i in range(1, n_res_auto):
                ki = res_auto_idx[a_i]
                kr9 = 0 if sw_or[ki] == 9 else 1
                kh = sw_sg[ki]
                kao = sw_ao[ki]
                b_i = a_i - 1
                while b_i >= 0:
                    pj = res_auto_idx[b_i]
                    pr9 = 0 if sw_or[pj] == 9 else 1
                    ph = sw_sg[pj]
                    pao = sw_ao[pj]
                    if (pr9 > kr9) or (pr9 == kr9 and (ph > kh or (ph == kh and pao > kao))):
                        res_auto_idx[b_i + 1] = pj
                        b_i -= 1
                    else:
                        break
                res_auto_idx[b_i + 1] = ki

            waited_cnt = 0
            ew_sum = 0.0
            for ai in range(n_active_inner):
                i = active_inners[ai]
                n_tor = 0
                n_tsg = 0
                ev_lim = all_last_spec[i] + 1
                any_waited = False

                for e_i in range(ev_lim):
                    arr_t = all_t[i, e_i]
                    is_spec = all_spec[i, e_i]
                    r_only = all_res[i, e_i]
                    dur = all_dur[i, e_i]

                    if is_spec == 0:
                        x9 = _nb_other_reserve(9, arr_t, dur, plan9_bs, plan9_be, or_bs[9], or_be[9], or_len[9], tol_res)
                        if x9 >= 0.0:
                            pos = or_len[9]
                            if pos < _MAX_BUSY:
                                if pos == 0:
                                    touched_or[n_tor] = 9
                                    n_tor += 1
                                or_bs[9, pos] = x9
                                or_be[9, pos] = x9 + dur
                                or_len[9] = pos + 1
                        else:
                            x21 = _nb_other_reserve(21, arr_t, dur, plan21_bs, plan21_be, or_bs[21], or_be[21], or_len[21], tol_res)
                            if x21 >= 0.0:
                                pos = or_len[21]
                                if pos < _MAX_BUSY:
                                    if pos == 0:
                                        touched_or[n_tor] = 21
                                        n_tor += 1
                                    or_bs[21, pos] = x21
                                    or_be[21, pos] = x21 + dur
                                    or_len[21] = pos + 1
                        continue

                    chosen_x = -1.0
                    chosen_r = -1
                    chosen_h = -1

                    for j in range(n_res_auto):
                        u = res_auto_idx[j]
                        ao = sw_ao[u]
                        if ao > arr_t + tol_res + EPS:
                            continue
                        r = sw_or[u]
                        h = sw_sg[u]
                        x = _nb_push_past(
                            arr_t if arr_t > ao else ao,
                            dur,
                            sw_smax[u],
                            sw_fmax[u],
                            or_bs[r], or_be[r], or_len[r],
                            sg_bs[h], sg_be[h], sg_len[h],
                            True,
                        )
                        if x >= 0.0 and x <= arr_t + tol_res + EPS:
                            chosen_x = x
                            chosen_r = r
                            chosen_h = h
                            break

                    if chosen_x < 0.0:
                        best_x = -1.0
                        best_pri = 2
                        best_r = 999
                        best_h = 999999
                        n_cands = n_res_only if r_only else n_surv
                        for j in range(n_cands):
                            u = res_only_idx[j] if r_only else surv_idx[j]
                            ao = sw_ao[u]
                            if best_x >= 0.0 and ao > best_x + EPS:
                                break
                            r = sw_or[u]
                            h = sw_sg[u]
                            x = _nb_push_past(
                                arr_t if arr_t > ao else ao,
                                dur,
                                sw_smax[u],
                                sw_fmax[u],
                                or_bs[r], or_be[r], or_len[r],
                                sg_bs[h], sg_be[h], sg_len[h],
                                True,
                            )
                            if x < 0.0:
                                continue
                            pri = 0 if (r == 9 or r == 21) else 1
                            if best_x < 0.0 or (x < best_x) or (
                                x == best_x and (pri < best_pri or (pri == best_pri and (r < best_r or (r == best_r and h < best_h))))
                            ):
                                best_x = x
                                best_pri = pri
                                best_r = r
                                best_h = h
                        if best_x >= 0.0:
                            chosen_x = best_x
                            chosen_r = best_r
                            chosen_h = best_h

                    if chosen_x < 0.0:
                        any_waited = True
                        cens = t + H - arr_t
                        if cens > 0.0:
                            ew_sum += cens
                    else:
                        if chosen_x - arr_t > WAIT_EPS:
                            any_waited = True
                        if chosen_x > arr_t:
                            ew_sum += chosen_x - arr_t
                        pr = or_len[chosen_r]
                        if pr < _MAX_BUSY:
                            if pr == 0:
                                touched_or[n_tor] = chosen_r
                                n_tor += 1
                            or_bs[chosen_r, pr] = chosen_x
                            or_be[chosen_r, pr] = chosen_x + dur
                            or_len[chosen_r] = pr + 1
                        ps = sg_len[chosen_h]
                        if ps < _MAX_BUSY:
                            if ps == 0:
                                touched_sg[n_tsg] = chosen_h
                                n_tsg += 1
                            sg_bs[chosen_h, ps] = chosen_x
                            sg_be[chosen_h, ps] = chosen_x + dur
                            sg_len[chosen_h] = ps + 1

                for k_c in range(n_tor):
                    or_len[touched_or[k_c]] = 0
                for k_c in range(n_tsg):
                    sg_len[touched_sg[k_c]] = 0

                if any_waited:
                    waited_cnt += 1
            p_outer_all[si, o] = waited_cnt / float(n_inner)
            ew_outer_all[si, o] = ew_sum / float(n_inner)

    return p_outer_all, ew_outer_all, best_tau_all, sd1_all, overflow_all


