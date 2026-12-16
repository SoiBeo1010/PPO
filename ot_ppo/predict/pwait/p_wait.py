"""P_wait simulation (Prompt 08B Part C): continuous spot-availability simulation across 64 GP x 32 inner NE draws.

Provides both ``simulate_specialty_reference`` (pure Python) and ``simulate_specialty_fast`` (numba.njit)
operating on identical fixed random draws and returning identical results.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ot_ppo import config
from ot_ppo.predict.pwait.spot_windows import Window
from ot_ppo.predict.resource_index import ResourceIndex

logger = logging.getLogger(__name__)

EPS = 1e-9
WAIT_EPS = 1e-6
K_MAX = 25
O_MAX = 30
Q_MAX = 10
_MAX_BUSY = 128


@dataclass
class PWaitResult:
    p_wait: float
    p_wait_p10: float
    p_wait_p90: float
    tau1_mid: float
    sd1: float
    n_kmax_overflow: int = 0
    # Expected total wait (minutes) of the specialty-s NE arriving in [t, t + H) (incl. pending NE of s at t),
    # same simulation as p_wait. An NE with no feasible window in the horizon waits until t + H (censored).
    ew: float = 0.0


class PWaitRNG:
    """Fixed random-number bank (Prompt 08B C1), generated once per Predictor/session."""

    def __init__(
        self,
        seed: int | None = None,
        n_outer: int | None = None,
        n_inner: int | None = None,
        n_specialty: int = config.N_SPECIALTY,
        max_surgeon: int = 150,
    ):
        self.seed = config.P_WAIT_SEED if seed is None else int(seed)
        self.n_outer = config.P_WAIT_N_OUTER if n_outer is None else int(n_outer)
        self.n_inner = config.P_WAIT_N_INNER if n_inner is None else int(n_inner)
        self.n_specialty = int(n_specialty)
        self.max_surgeon = int(max_surgeon)

        master = np.random.default_rng(self.seed)
        self.Z = master.standard_normal(self.n_outer).astype(np.float64)
        self.perm = np.zeros((config.N_OR + 1, self.max_surgeon + 1, self.n_outer), dtype=np.int32)
        for r in range(1, config.N_OR + 1):
            for h in range(1, self.max_surgeon + 1):
                rng_rh = np.random.default_rng([self.seed, r, h])
                self.perm[r, h] = rng_rh.permutation(self.n_outer).astype(np.int32)

        self.E_s = master.exponential(1.0, size=(self.n_specialty + 1, self.n_inner, K_MAX)).astype(np.float64)
        self.N_s = master.standard_normal((self.n_specialty + 1, self.n_inner, K_MAX)).astype(np.float64)
        self.E_o = master.exponential(1.0, size=(self.n_inner, O_MAX)).astype(np.float64)
        self.U_o = master.random((self.n_inner, O_MAX)).astype(np.float64)
        self.N_o = master.standard_normal((self.n_inner, O_MAX)).astype(np.float64)
        self.N_q = master.standard_normal((self.n_inner, Q_MAX)).astype(np.float64)

    def get_perm(self, r: int, h: int) -> np.ndarray:
        if r <= config.N_OR and h <= self.max_surgeon:
            return self.perm[r, h]
        return np.random.default_rng([self.seed, int(r), int(h)]).permutation(self.n_outer).astype(np.int32)


@dataclass
class SpecialtySimParams:
    lam_s: float
    d_bar_s: float
    mu_s: float
    sigma_s: float
    setup_cleanup: float
    lam_other: float
    other_cdf: np.ndarray      # cumulative probability over other_specs
    other_mu: np.ndarray
    other_sigma: np.ndarray


def build_specialty_params(ne_params) -> dict[int, SpecialtySimParams]:
    """Precompute simulation parameters for all 27 specialties from ``ne_params``."""
    setup_cleanup = float(ne_params.virtual_setup_hr + ne_params.virtual_cleanup_hr)
    active: list[tuple[int, float, float, float, float]] = []
    for s in range(1, config.N_SPECIALTY + 1):
        if s - 1 >= len(ne_params.lambda_s_per_hr):
            continue
        lam = float(ne_params.lambda_s_per_hr[s - 1])
        sp = ne_params.surgery_duration["by_specialty"].get(str(s))
        if lam <= 0.0 or sp is None:
            continue
        d_bar = setup_cleanup + float(sp["expected_hr"])
        active.append((s, lam, d_bar, float(sp["mu"]), float(sp["sigma"])))

    out: dict[int, SpecialtySimParams] = {}
    for s in range(1, config.N_SPECIALTY + 1):
        sp = ne_params.surgery_duration["by_specialty"].get(str(s))
        lam_s = float(ne_params.lambda_s_per_hr[s - 1]) if s - 1 < len(ne_params.lambda_s_per_hr) else 0.0
        d_bar_s = (setup_cleanup + float(sp["expected_hr"])) if sp is not None else 0.0
        mu_s = float(sp["mu"]) if sp is not None else 0.0
        sig_s = float(sp["sigma"]) if sp is not None else 0.0

        others = [x for x in active if x[0] != s]
        lam_other = sum(x[1] for x in others)
        if lam_other > 0.0 and others:
            cdf = np.cumsum([x[1] / lam_other for x in others], dtype=np.float64)
            cdf[-1] = 1.0
            o_mu = np.asarray([x[3] for x in others], dtype=np.float64)
            o_sig = np.asarray([x[4] for x in others], dtype=np.float64)
        else:
            cdf = np.zeros(0, dtype=np.float64)
            o_mu = np.zeros(0, dtype=np.float64)
            o_sig = np.zeros(0, dtype=np.float64)

        out[s] = SpecialtySimParams(
            lam_s=lam_s,
            d_bar_s=d_bar_s,
            mu_s=mu_s,
            sigma_s=sig_s,
            setup_cleanup=setup_cleanup,
            lam_other=lam_other,
            other_cdf=cdf,
            other_mu=o_mu,
            other_sigma=o_sig,
        )
    return out


def sample_window_starts(
    windows: Sequence[Window],
    m: np.ndarray,
    sd_prime: np.ndarray,
    t: float,
    rng_bank: PWaitRNG,
    deterministic: bool = False,
) -> np.ndarray:
    """Return ``[W, n_outer]`` sampled absolute start times with per-spot monotonicity enforced (C2)."""
    n_w = len(windows)
    n_o = rng_bank.n_outer
    if n_w == 0:
        return np.zeros((0, n_o), dtype=np.float64)

    a_mat = np.empty((n_w, n_o), dtype=np.float64)
    for idx, w in enumerate(windows):
        if w.n_ahead == 0 or deterministic or sd_prime[idx] <= 0.0:
            a_mat[idx, :] = w.a_plan
        else:
            perm = rng_bank.get_perm(w.or_id, w.surgeon_id)
            z = rng_bank.Z[perm]
            # 08B2 1d: clamp below by seg_start (not a_plan), so earlier completion allows earlier start
            a_mat[idx, :] = np.maximum(w.seg_start, t + np.maximum(0.0, np.expm1(m[idx] + z * sd_prime[idx])))

    # Enforce monotonicity across k within the same (or_id, surgeon_id) spot.
    last_by_spot: dict[tuple[int, int], int] = {}
    order = sorted(range(n_w), key=lambda i: (windows[i].or_id, windows[i].surgeon_id, windows[i].k))
    for i in order:
        key = (windows[i].or_id, windows[i].surgeon_id)
        prev = last_by_spot.get(key)
        if prev is not None:
            np.maximum(a_mat[i], a_mat[prev], out=a_mat[i])
        last_by_spot[key] = i
    return a_mat


def sample_window_starts_arrays(
    spot_off: np.ndarray,
    w_or: np.ndarray,
    w_sg: np.ndarray,
    w_aplan: np.ndarray,
    w_nahead: np.ndarray,
    w_segstart: np.ndarray,
    m_all: np.ndarray,
    sdp_all: np.ndarray,
    t: float,
    rng_bank: PWaitRNG,
    deterministic: bool = False,
) -> np.ndarray:
    """Array-native Numba equivalent of ``sample_window_starts`` (windows grouped by spot, ascending k)."""
    if len(w_or) == 0:
        return np.zeros((0, rng_bank.n_outer), dtype=np.float64)
    return _nb_sample_window_starts(
        spot_off, w_or, w_sg, w_aplan, w_nahead, w_segstart,
        m_all, sdp_all, float(t), rng_bank.Z, rng_bank.perm, bool(deterministic),
    )


def _compute_tau1_mid_and_sd1(
    windows: Sequence[Window],
    a_mat: np.ndarray,
    sd_prime: np.ndarray,
    d_bar_s: float,
    t: float,
    H: float,
    fit_check: bool,
    w_smax: np.ndarray | None = None,
    w_fmax: np.ndarray | None = None,
) -> tuple[float, float]:
    if not windows:
        return H, 0.0
    earliest_idx = min(range(len(windows)), key=lambda i: (windows[i].a_plan, windows[i].or_id, windows[i].surgeon_id))
    sd1 = float(sd_prime[earliest_idx]) if windows[earliest_idx].n_ahead > 0 else 0.0

    s_max_arr = (np.asarray([w.s_max for w in windows], dtype=np.float64) if w_smax is None else w_smax)[:, None]
    f_max_arr = (np.asarray([w.f_max for w in windows], dtype=np.float64) if w_fmax is None else w_fmax)[:, None]
    if fit_check:
        valid = (a_mat <= s_max_arr + EPS) & (a_mat + d_bar_s <= f_max_arr + EPS)
    else:
        valid = a_mat <= s_max_arr + EPS
    inf_mat = np.where(valid, a_mat - t, np.inf)
    best_per_o = np.min(inf_mat, axis=0)
    best_per_o = np.where(np.isfinite(best_per_o), best_per_o, H)
    return float(np.median(best_per_o)), sd1


def _extract_pending_arrays(
    pending_ne: Sequence,
    specialty: int,
    ne_params,
    setup_cleanup: float,
    d_bar_s: float,
    other_specialty: bool,
    fixed_duration: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (is_spec, reserved_only, mu, sigma) arrays for pending NEs at t."""
    is_spec, res_only, mus, sigs = [], [], [], []
    for ne in pending_ne:
        s_ne = int(ne.specialty)
        mine = s_ne == specialty
        if not mine and not other_specialty:
            continue
        is_spec.append(1 if mine else 0)
        res_only.append(1 if getattr(ne, "reserved_only", False) else 0)
        if mine and fixed_duration:
            mus.append(math.log(max(d_bar_s - setup_cleanup, 1e-6)))
            sigs.append(0.0)
        else:
            sp = ne_params.surgery_duration["by_specialty"].get(str(s_ne))
            if sp is not None:
                mus.append(float(sp["mu"]))
                sigs.append(float(sp["sigma"]))
            else:
                mus.append(float(ne.mu))
                sigs.append(float(ne.sigma))
    return (
        np.asarray(is_spec, dtype=np.int8),
        np.asarray(res_only, dtype=np.int8),
        np.asarray(mus, dtype=np.float64),
        np.asarray(sigs, dtype=np.float64),
    )


def _extract_reserve_plan_intervals(
    index: ResourceIndex | None,
    breakdowns_by_day: dict[int, set[int]] | None,
    t: float,
    H: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return planned busy intervals (bs, be) on OR 9 and OR 21 (including breakdowns/Sunday for OR 9)."""
    se9 = list(index._se_or.get(9, ())) if index is not None else []
    se21 = list(index._se_or.get(21, ())) if index is not None else []
    if breakdowns_by_day:
        d0 = int(math.floor(t / 24.0))
        d1 = int(math.floor((t + H) / 24.0)) + 1
        for d in range(d0, d1 + 1):
            bd = breakdowns_by_day.get(d, ())
            if 9 in bd:
                se9.append((24.0 * d, 24.0 * (d + 1)))
            if 21 in bd:
                se21.append((24.0 * d, 24.0 * (d + 1)))
    if se9:
        a9 = np.asarray(se9, dtype=np.float64)
        bs9, be9 = a9[:, 0].copy(), a9[:, 1].copy()
    else:
        bs9 = np.zeros(0, dtype=np.float64)
        be9 = np.zeros(0, dtype=np.float64)
    if se21:
        a21 = np.asarray(se21, dtype=np.float64)
        bs21, be21 = a21[:, 0].copy(), a21[:, 1].copy()
    else:
        bs21 = np.zeros(0, dtype=np.float64)
        be21 = np.zeros(0, dtype=np.float64)
    return bs9, be9, bs21, be21


# ---------------------------------------------------------------------------
# Pure-Python reference implementation (C6)
# ---------------------------------------------------------------------------
def _push_past_intervals(
    x: float,
    d: float,
    s_max: float,
    f_max: float,
    intervals_a: Sequence[tuple[float, float]],
    intervals_b: Sequence[tuple[float, float]],
    fit_check: bool,
) -> float | None:
    while True:
        x_end_chk = (x + d - EPS) if fit_check else (x + EPS)
        conflict = -1.0
        for bs, be in intervals_a:
            if bs < x_end_chk and x < be - EPS and be > conflict:
                conflict = be
        for bs, be in intervals_b:
            if bs < x_end_chk and x < be - EPS and be > conflict:
                conflict = be
        if conflict < 0.0:
            break
        x = conflict
        if x > s_max + EPS or (fit_check and x + d > f_max + EPS):
            return None
    if x > s_max + EPS or (fit_check and x + d > f_max + EPS):
        return None
    return x


def _other_reserve_earliest(
    r: int,
    arr_t: float,
    dur: float,
    plan_intervals: Sequence[tuple[float, float]],
    sim_intervals: Sequence[tuple[float, float]],
    tol: float,
) -> float | None:
    x = arr_t
    while True:
        if r == 9:
            d = int(math.floor(x / 24.0))
            if d % 7 == 6:
                x = 24.0 * (d + 1)
                if x > arr_t + tol + EPS:
                    return None
                continue
        conflict = -1.0
        x_end = x + dur - EPS
        for bs, be in plan_intervals:
            if bs < x_end and x < be - EPS and be > conflict:
                conflict = be
        for bs, be in sim_intervals:
            if bs < x_end and x < be - EPS and be > conflict:
                conflict = be
        if conflict < 0.0:
            return x if x <= arr_t + tol + EPS else None
        x = conflict
        if x > arr_t + tol + EPS:
            return None


def simulate_specialty_reference(
    specialty: int,
    windows: Sequence[Window],
    a_mat: np.ndarray,
    sd_prime: np.ndarray,
    params: SpecialtySimParams,
    t: float,
    H: float,
    rng_bank: PWaitRNG,
    index: ResourceIndex | None = None,
    breakdowns_by_day: dict[int, set[int]] | None = None,
    pending_ne: Sequence = (),
    ne_params=None,
    *,
    sim_reserve_tol_hr: float | None = None,
    reuse: bool = True,
    first_window_disjoint_only: bool = False,
    max_ne: int | None = None,
    use_reserved: bool = True,
    other_specialty: bool = True,
    fit_check: bool = True,
    fixed_duration: bool = False,
) -> PWaitResult:
    """Reference pure-Python implementation of P_wait simulation (Prompt 08B Part C)."""
    tol_res = float(getattr(config, "SIM_RESERVE_TOL_HR", 0.0)) if sim_reserve_tol_hr is None else float(sim_reserve_tol_hr)
    tau1_mid, sd1 = _compute_tau1_mid_and_sd1(windows, a_mat, sd_prime, params.d_bar_s, t, H, fit_check)

    has_pending_spec = any(int(ne.specialty) == specialty for ne in pending_ne)
    if params.lam_s <= 0.0 and not has_pending_spec:
        return PWaitResult(0.0, 0.0, 0.0, tau1_mid, sd1, 0)

    n_o = rng_bank.n_outer
    n_i = rng_bank.n_inner
    bs9, be9, bs21, be21 = _extract_reserve_plan_intervals(index, breakdowns_by_day, t, H)
    plan9 = list(zip(bs9.tolist(), be9.tolist()))
    plan21 = list(zip(bs21.tolist(), be21.tolist()))
    pend_is_s, pend_res, pend_mu, pend_sig = _extract_pending_arrays(
        pending_ne, specialty, ne_params, params.setup_cleanup, params.d_bar_s, other_specialty, fixed_duration
    )

    p_outer = np.zeros(n_o, dtype=np.float64)
    ew_outer = np.zeros(n_o, dtype=np.float64)
    n_overflow = 0

    for o in range(n_o):
        surv_all = []
        for idx, w in enumerate(windows):
            if first_window_disjoint_only and w.k != 1:
                continue
            if not use_reserved and w.or_id in config.RESERVED_ORS:
                continue
            ao = float(a_mat[idx, o])
            if ao <= w.s_max + EPS:
                surv_all.append((ao, 0 if w.or_id in config.RESERVED_ORS else 1, w.or_id, w.surgeon_id, w.s_max, w.f_max))
        surv_all.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        surv_res = [
            x for x in surv_all if x[2] in config.RESERVED_ORS
        ]
        surv_res_auto = sorted(surv_res, key=lambda x: (0 if x[2] == 9 else 1, x[3], x[0]))

        waited_cnt = 0
        ew_sum = 0.0
        for i in range(n_i):
            # Build arrival stream for inner draw i: (T, order_tie, is_spec, res_only, dur)
            events: list[tuple[float, int, int, int, float]] = []
            for q_idx in range(len(pend_is_s)):
                d_val = params.setup_cleanup + math.exp(float(pend_mu[q_idx]) + float(pend_sig[q_idx]) * float(rng_bank.N_q[i, q_idx % Q_MAX]))
                events.append((t, q_idx, int(pend_is_s[q_idx]), int(pend_res[q_idx]), d_val))

            if params.lam_s > 0.0:
                cur_t = t
                k_cnt = 0
                for k_idx in range(K_MAX):
                    cur_t += float(rng_bank.E_s[specialty, i, k_idx]) / params.lam_s
                    if cur_t >= t + H - EPS:
                        break
                    if max_ne is not None and k_cnt >= max_ne:
                        break
                    k_cnt += 1
                    if fixed_duration:
                        d_val = params.d_bar_s
                    else:
                        d_val = params.setup_cleanup + math.exp(params.mu_s + params.sigma_s * float(rng_bank.N_s[specialty, i, k_idx]))
                    events.append((cur_t, 1000 + k_idx, 1, 0, d_val))
                    if k_idx == K_MAX - 1:
                        nxt_t = cur_t
                        if nxt_t < t + H - EPS and (max_ne is None or k_cnt < max_ne):
                            n_overflow += 1

            if other_specialty and use_reserved and params.lam_other > 0.0:
                cur_t = t
                for k_idx in range(O_MAX):
                    cur_t += float(rng_bank.E_o[i, k_idx]) / params.lam_other
                    if cur_t >= t + H - EPS:
                        break
                    u = float(rng_bank.U_o[i, k_idx])
                    sp_idx = int(np.searchsorted(params.other_cdf, u, side="right"))
                    if sp_idx >= len(params.other_mu):
                        sp_idx = len(params.other_mu) - 1
                    d_val = params.setup_cleanup + math.exp(float(params.other_mu[sp_idx]) + float(params.other_sigma[sp_idx]) * float(rng_bank.N_o[i, k_idx]))
                    events.append((cur_t, 2000 + k_idx, 0, 0, d_val))
                    if k_idx == O_MAX - 1:
                        n_overflow += 1

            events.sort(key=lambda e: (e[0], 0 if e[1] < 1000 else (1 if e[2] == 1 else 2), e[1]))

            busy_or: dict[int, list[tuple[float, float]]] = {}
            busy_sg: dict[int, list[tuple[float, float]]] = {}
            used_spots: set[tuple[int, int]] = set()
            used_or_no_reuse: set[int] = set()
            used_sg_no_reuse: set[int] = set()
            any_waited = False

            for arr_t, _seq, is_spec, r_only, dur in events:
                if is_spec == 0:
                    # Other-specialty NE at OR 9 / OR 21
                    x9 = _other_reserve_earliest(9, arr_t, dur, plan9, busy_or.get(9, ()), tol_res)
                    if x9 is not None:
                        busy_or.setdefault(9, []).append((x9, x9 + dur))
                    else:
                        x21 = _other_reserve_earliest(21, arr_t, dur, plan21, busy_or.get(21, ()), tol_res)
                        if x21 is not None:
                            busy_or.setdefault(21, []).append((x21, x21 + dur))
                    continue

                # Specialty s NE
                chosen_x = None
                chosen_r = -1
                chosen_h = -1

                # Step 1: check reserve OR 9 / 21 within SIM_RESERVE_TOL_HR
                if use_reserved:
                    for ao, _res_pri, r, h, s_max, f_max in surv_res_auto:
                        if ao > arr_t + tol_res + EPS:
                            continue
                        if not reuse and ((r, h) in used_spots or (first_window_disjoint_only and (r in used_or_no_reuse or h in used_sg_no_reuse))):
                            continue
                        x = _push_past_intervals(
                            max(arr_t, ao), dur, s_max, f_max,
                            busy_or.get(r, ()), busy_sg.get(h, ()), fit_check,
                        )
                        if x is not None and x <= arr_t + tol_res + EPS:
                            chosen_x, chosen_r, chosen_h = x, r, h
                            break

                # Step 2: earliest x across eligible windows
                if chosen_x is None:
                    cands = surv_res if r_only else surv_all
                    best_key = None
                    for ao, res_pri, r, h, s_max, f_max in cands:
                        if best_key is not None and ao > best_key[0] + EPS:
                            break
                        if not reuse and ((r, h) in used_spots or (first_window_disjoint_only and (r in used_or_no_reuse or h in used_sg_no_reuse))):
                            continue
                        x = _push_past_intervals(
                            max(arr_t, ao), dur, s_max, f_max,
                            busy_or.get(r, ()), busy_sg.get(h, ()), fit_check,
                        )
                        if x is None:
                            continue
                        key = (x, res_pri, r, h)
                        if best_key is None or key < best_key:
                            best_key = key
                            chosen_x, chosen_r, chosen_h = x, r, h

                if chosen_x is None:
                    any_waited = True
                    ew_sum += max(0.0, t + H - arr_t)
                else:
                    if chosen_x - arr_t > WAIT_EPS:
                        any_waited = True
                    ew_sum += max(0.0, chosen_x - arr_t)
                    if reuse:
                        busy_or.setdefault(chosen_r, []).append((chosen_x, chosen_x + dur))
                        busy_sg.setdefault(chosen_h, []).append((chosen_x, chosen_x + dur))
                    else:
                        used_spots.add((chosen_r, chosen_h))
                        if first_window_disjoint_only:
                            used_or_no_reuse.add(chosen_r)
                            used_sg_no_reuse.add(chosen_h)

            if any_waited:
                waited_cnt += 1
        p_outer[o] = waited_cnt / float(n_i)
        ew_outer[o] = ew_sum / float(n_i)

    return PWaitResult(
        p_wait=float(np.mean(p_outer)),
        p_wait_p10=float(np.percentile(p_outer, 10)),
        p_wait_p90=float(np.percentile(p_outer, 90)),
        tau1_mid=tau1_mid,
        sd1=sd1,
        n_kmax_overflow=n_overflow,
        ew=float(np.mean(ew_outer)) * 60.0,
    )


# ---------------------------------------------------------------------------
# Numba-compiled fast implementation (C6)
# ---------------------------------------------------------------------------
# Re-export Numba simulation kernels from _numba_sim.py
from ot_ppo.predict.pwait._numba_sim import (  # noqa: E402, F401
    _nb_other_reserve,
    _nb_push_past,
    _nb_sample_window_starts,
    _nb_sim_all_specialties,
    _nb_sim_outer_loop,
)


def simulate_specialty_fast(
    specialty: int,
    windows: Sequence[Window],
    a_mat: np.ndarray,
    sd_prime: np.ndarray,
    params: SpecialtySimParams,
    t: float,
    H: float,
    rng_bank: PWaitRNG,
    index: ResourceIndex | None = None,
    breakdowns_by_day: dict[int, set[int]] | None = None,
    pending_ne: Sequence = (),
    ne_params=None,
    *,
    sim_reserve_tol_hr: float | None = None,
    reuse: bool = True,
    first_window_disjoint_only: bool = False,
    max_ne: int | None = None,
    use_reserved: bool = True,
    other_specialty: bool = True,
    fit_check: bool = True,
    fixed_duration: bool = False,
    _reserve_intervals: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    _win_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    _skip_tau1: bool = False,
) -> PWaitResult:
    """Numba-accelerated implementation of P_wait simulation (Prompt 08B Part C6).

    ``_skip_tau1``: return tau1_mid = sd1 = 0 (callers that only need p_wait / ew, e.g. the row deltas)."""
    tol_res = float(getattr(config, "SIM_RESERVE_TOL_HR", 0.0)) if sim_reserve_tol_hr is None else float(sim_reserve_tol_hr)

    has_pending_spec = any(int(ne.specialty) == specialty for ne in pending_ne)
    n_w = len(windows)
    if _win_arrays is not None:
        w_or, w_sg, w_k, w_smax, w_fmax = _win_arrays
    else:
        w_or = np.asarray([w.or_id for w in windows], dtype=np.int32)
        w_sg = np.asarray([w.surgeon_id for w in windows], dtype=np.int32)
        w_k = np.asarray([w.k for w in windows], dtype=np.int32)
        w_smax = np.asarray([w.s_max for w in windows], dtype=np.float64)
        w_fmax = np.asarray([w.f_max for w in windows], dtype=np.float64)

    if _skip_tau1:
        tau1_mid, sd1 = 0.0, 0.0
    else:
        tau1_mid, sd1 = _compute_tau1_mid_and_sd1(
            windows, a_mat, sd_prime, params.d_bar_s, t, H, fit_check, w_smax=w_smax, w_fmax=w_fmax
        )

    if params.lam_s <= 0.0 and not has_pending_spec:
        return PWaitResult(0.0, 0.0, 0.0, tau1_mid, sd1, 0)

    if _reserve_intervals is not None:
        bs9, be9, bs21, be21 = _reserve_intervals
    else:
        bs9, be9, bs21, be21 = _extract_reserve_plan_intervals(index, breakdowns_by_day, t, H)
    pend_is_s, pend_res, pend_mu, pend_sig = _extract_pending_arrays(
        pending_ne, specialty, ne_params, params.setup_cleanup, params.d_bar_s, other_specialty, fixed_duration
    )

    p_outer, ew_outer, n_overflow = _nb_sim_outer_loop(
        w_or, w_sg, w_k, w_smax, w_fmax,
        a_mat if n_w > 0 else np.zeros((0, rng_bank.n_outer), dtype=np.float64),
        rng_bank.E_s[specialty],
        rng_bank.N_s[specialty],
        rng_bank.E_o,
        rng_bank.U_o,
        rng_bank.N_o,
        rng_bank.N_q,
        pend_is_s, pend_res, pend_mu, pend_sig,
        bs9, be9, bs21, be21,
        params.other_cdf, params.other_mu, params.other_sigma,
        float(t), float(H), float(params.lam_s), float(params.d_bar_s),
        float(params.mu_s), float(params.sigma_s), float(params.setup_cleanup),
        float(params.lam_other), float(tol_res),
        int(rng_bank.max_surgeon),
        -1 if max_ne is None else int(max_ne),
        bool(reuse), bool(first_window_disjoint_only),
        bool(use_reserved), bool(other_specialty),
        bool(fit_check), bool(fixed_duration),
    )
    if n_overflow > 0:
        logger.warning("K_MAX overflow in P_wait simulation for specialty %d: %d", specialty, n_overflow)

    return PWaitResult(
        p_wait=float(np.mean(p_outer)),
        p_wait_p10=float(np.percentile(p_outer, 10)),
        p_wait_p90=float(np.percentile(p_outer, 90)),
        tau1_mid=tau1_mid,
        sd1=sd1,
        n_kmax_overflow=int(n_overflow),
        ew=float(np.mean(ew_outer)) * 60.0,
    )
