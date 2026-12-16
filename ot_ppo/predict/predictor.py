"""Predictor: computes the v8 predict block for the environment (spec Steps 4-5 & Prompt 08B).

Used by ``WeekOREnv`` (optional ``predictor=`` argument). Reads only public state
(``ScheduleState`` with expected times, published breakdowns) plus ``ne_params.json``
(lambda_s, mu, sigma) and, in "gp"/"pwait" mode, the trained GP model.

Modes (``config.PREDICT_MODE``):
  "pwait": spot-level GP + continuous availability simulation -> tau1_mid, sd1, P_wait (P10, P90), D=202;
           rows: gap_after/10 (+ P_fit_GP, dP_wait, dEW/60, GP lag/24 when ROW_GP_FEATURES) -> F=15 (F=11 without)
  "gp"   : legacy 5-feature specialty GP -> P_low / P_mid / P_high, F=13, D=337
  "plan" : P_het from plan tau_s only (no GP, no interval), F=13, D=337
  "off"  : no predict block (use predictor=None in the environment instead)
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ot_ppo import config
from ot_ppo.env.schedule_state import ScheduleState
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.predict import tuple_table as tt
from ot_ppo.predict.gp_model import GP_FEATURES, GPTauModel
from ot_ppo.predict.pwait.gp_spot_model import (
    DEFAULT_GP_SPOT_PATH,
    GPSpotModel,
    build_spot_feature_matrix,
    build_spot_feature_matrix_arrays,
)
from ot_ppo.predict.pwait.p_wait import (
    PWaitRNG,
    _extract_reserve_plan_intervals,
    _nb_sim_all_specialties,
    build_specialty_params,
    sample_window_starts,
    sample_window_starts_arrays,
    simulate_specialty_fast,
)
from ot_ppo.predict.pwait.row_features import N_ROW_GP, PWaitContext, RowGPFeatures
from ot_ppo.predict.pwait.spot_windows import (
    _nb_build_all_tables,
    _nb_enumerate_all_windows,
    compute_running_info,
    enumerate_windows,
    pack_index_for_numba,
)
from ot_ppo.predict.resource_index import ResourceIndex, get_static_tables

N_SPECIALTY = config.N_SPECIALTY
BLOCK_PER_SPECIALTY = 11
BLOCK_SIZE = N_SPECIALTY * BLOCK_PER_SPECIALTY   # 297 legacy ("gp"/"plan"), appended to disruption
ROW_EXTRA = 3                                    # gap_after/10, P_fit, dP_het legacy ("gp"/"plan")
PWAIT_BLOCK_PER_SPECIALTY = 6
PWAIT_BLOCK_SIZE = N_SPECIALTY * PWAIT_BLOCK_PER_SPECIALTY  # 162 ("pwait") -> D = 40 + 162 = 202
PWAIT_ROW_EXTRA = 1                                         # gap_after/10 ("pwait" without row GP) -> F = 11
N_ROW_PLAN = 2                                              # P_fit, dP_het from the planned tau (ROW_PLAN_FEATURES)
PWAIT_ROW_EXTRA_GP = PWAIT_ROW_EXTRA + N_ROW_GP              # + P_fit_GP, dP_wait, dEW/60, GP lag/24 -> F = 15
DEFAULT_GP_PATH = config.MODELS_DIR / "gp" / "gp_tau.joblib"
LOG_FIELDS = [
    "week_id", "day", "t_abs", "kind", "specialty", "tau_plan", "tau_room", "tau_surg",
    "tau_mid", "p_low", "p_mid", "p_high", "p_safe", "p2", "p_peak", "hour_peak",
    "p_wait", "p_wait_p10", "p_wait_p90", "tau1_mid", "sd1",
]


@dataclass
class PredictResult:
    t: float
    index: ResourceIndex
    breakdowns_by_day: dict[int, set[int]]
    tables: dict[int, tt.SpecialtyTable]
    summaries: dict[int, tt.SpecialtySummary]
    tau_mid: dict[int, float] = field(default_factory=dict)
    sd: dict[int, float] = field(default_factory=dict)
    p_low: dict[int, float] = field(default_factory=dict)
    p_mid: dict[int, float] = field(default_factory=dict)
    p_high: dict[int, float] = field(default_factory=dict)
    p_peak: dict[int, float] = field(default_factory=dict)
    hour_peak: dict[int, float] = field(default_factory=dict)
    p_wait: dict[int, float] = field(default_factory=dict)
    p_wait_p10: dict[int, float] = field(default_factory=dict)
    p_wait_p90: dict[int, float] = field(default_factory=dict)
    tau1_mid: dict[int, float] = field(default_factory=dict)
    sd1: dict[int, float] = field(default_factory=dict)
    ew: dict[int, float] = field(default_factory=dict)        # "pwait": expected NE wait (minutes, 12 h)
    n_windows: int = 0
    n_kmax_overflow: int = 0
    pw_ctx: PWaitContext | None = None   # "pwait": inputs reused by the per-row GP features


class Predictor:
    def __init__(
        self,
        static: StaticParams,
        ne_params,
        mode: str | None = None,
        gp_path: Path | str | None = None,
        risk_profile: bool | None = None,
        fit_threshold: float | None = None,
        log: bool = False,
        deterministic_gp: bool = False,
        n_outer: int | None = None,
        n_inner: int | None = None,
        row_gp: bool | None = None,
        row_plan: bool | None = None,
    ):
        self.static = static
        self.ne_params = ne_params
        self.mode = mode or config.PREDICT_MODE
        if self.mode not in ("gp", "plan", "pwait"):
            raise ValueError("Predictor mode must be 'pwait', 'gp', or 'plan'; for 'off' pass predictor=None to the env")
        self.risk_profile = config.RISK_PROFILE if risk_profile is None else risk_profile
        self.fit_threshold = config.FIT_THRESHOLD if fit_threshold is None else fit_threshold
        self.deterministic_gp = bool(deterministic_gp)
        self.log_enabled = log
        self.log_rows: list[dict] = []
        self.week_id = 0
        self.last_timing_ms: dict[str, float] = {"windows_ms": 0.0, "gp_ms": 0.0, "sim_ms": 0.0}
        self._layout_cache: dict[tuple[int, ...], tuple] = {}

        if self.mode == "pwait":
            self.row_gp = config.ROW_GP_FEATURES if row_gp is None else bool(row_gp)
            self.block_per_specialty = PWAIT_BLOCK_PER_SPECIALTY
            self.block_size = PWAIT_BLOCK_SIZE
            self.row_plan = config.ROW_PLAN_FEATURES if row_plan is None else bool(row_plan)
            # columns: gap_after/10 | P_fit, dP_het (row_plan) | 4 GP columns (row_gp)
            self.row_extra = PWAIT_ROW_EXTRA + (N_ROW_PLAN if self.row_plan else 0) + (N_ROW_GP if self.row_gp else 0)
            self.gp = None
            self.gp_spot = GPSpotModel.load(gp_path or DEFAULT_GP_SPOT_PATH)
            self.rng_bank = PWaitRNG(n_outer=n_outer, n_inner=n_inner)
            self.spec_params = build_specialty_params(ne_params)
            self.tbl = get_static_tables(static)
            self._h_horizon = float(config.P_WAIT_H_HR)
            self.row_engine = RowGPFeatures(self) if self.row_gp else None
            self._init_pwait_numba_caches()
        else:
            self.row_gp = False
            self.row_plan = False
            self.row_engine = None
            self.block_per_specialty = BLOCK_PER_SPECIALTY
            self.block_size = BLOCK_SIZE
            self.row_extra = ROW_EXTRA
            self.gp = GPTauModel.load(gp_path or DEFAULT_GP_PATH) if self.mode == "gp" else None
            self.gp_spot = None
            self.rng_bank = None
            self.spec_params = None
            self.tbl = None
            self._h_horizon = float(config.LOOKAHEAD_HR)

    # ------------------------------------------------------------------
    def compute(
        self,
        schedule: ScheduleState,
        t: float,
        public_breakdowns: set[int],
        kind: str = "before",
        with_risk: bool | None = None,
        pending_ne: Sequence = (),
    ) -> PredictResult:
        """Spec 4.0 / 08B: predict block at time ``t`` on the current schedule (public info only)."""
        index = ResourceIndex.from_schedule(schedule, t)
        by_day = {day: set(plan.broken) for day, plan in index.or_days.items()}
        by_day.setdefault(int(t // 24), set()).update(public_breakdowns)
        if self.mode == "pwait":
            res = self._compute_pwait(schedule, index, by_day, t, pending_ne, public_breakdowns)
        else:
            res = self._compute_on_index(index, by_day, t)
        want_risk = self.risk_profile if with_risk is None else with_risk
        if want_risk:
            self._add_risk_profile(res, schedule, public_breakdowns)
        if self.log_enabled:
            self._log(res, kind)
        return res

    def _init_pwait_numba_caches(self) -> None:
        """Precompute contiguous static arrays used by the batch Numba pwait pipeline."""
        morn_arr = getattr(self.static, "_morn_arr", None)
        aft_arr = getattr(self.static, "_aft_arr", None)
        if morn_arr is None or aft_arr is None:
            n_surg = self.static.n_surgeon
            morn_arr = np.zeros((7, n_surg + 1), dtype=np.int8)
            aft_arr = np.zeros((7, n_surg + 1), dtype=np.int8)
            for dow in range(7):
                for h in range(1, n_surg + 1):
                    morn_arr[dow, h] = 1 if self.tbl.morn[dow][h] else 0
                    aft_arr[dow, h] = 1 if self.tbl.aft[dow][h] else 0
        self._morn_arr = np.ascontiguousarray(morn_arr, dtype=np.int8)
        self._aft_arr = np.ascontiguousarray(aft_arr, dtype=np.int8)
        self._n_surg = int(self._morn_arr.shape[1] - 1)

        # Static table layout for all specialties that produce a SpecialtyTable (lam > 0)
        tbl_meta = []
        or_off = [0]
        ors_flat: list[int] = []
        sg_off = [0]
        sgs_flat: list[int] = []
        dbars: list[float] = []
        sc_val = float(self.ne_params.virtual_setup_hr + self.ne_params.virtual_cleanup_hr)
        for s in range(1, N_SPECIALTY + 1):
            params = self.ne_params.surgery_duration["by_specialty"].get(str(s))
            if params is None or s - 1 >= len(self.ne_params.lambda_s_per_hr):
                continue
            lam = float(self.ne_params.lambda_s_per_hr[s - 1])
            if lam <= 0.0:
                continue
            d_bar = tt.virtual_duration(params, self.ne_params)
            or_l = self.tbl.spec_ors[s]
            sg_l = self.tbl.spec_surgeons[s]
            tbl_meta.append((s, lam, d_bar, float(params["mu"]), float(params["sigma"]), sc_val, or_l, sg_l))
            ors_flat.extend(or_l)
            or_off.append(len(ors_flat))
            sgs_flat.extend(sg_l)
            sg_off.append(len(sgs_flat))
            dbars.append(d_bar)
        self._tbl_meta = tuple(tbl_meta)
        self._tbl_or_off = np.asarray(or_off, dtype=np.int32)
        self._tbl_ors = np.asarray(ors_flat, dtype=np.int32)
        self._tbl_sg_off = np.asarray(sg_off, dtype=np.int32)
        self._tbl_sgs = np.asarray(sgs_flat, dtype=np.int32)
        self._tbl_dbar = np.asarray(dbars, dtype=np.float64)

    def _get_active_layout(self, active_specs: list[int]) -> tuple:
        key = tuple(active_specs)
        cached = self._layout_cache.get(key)
        if cached is not None:
            return cached
        needed_spots = sorted({
            (int(r), int(h))
            for s in active_specs
            for r in self.tbl.spec_ors[s]
            for h in self.tbl.spec_surgeons[s]
        })
        spot_r = np.asarray([r for r, _ in needed_spots], dtype=np.int32)
        spot_h = np.asarray([h for _, h in needed_spots], dtype=np.int32)
        spot_pos = {sp: i for i, sp in enumerate(needed_spots)}

        spec_spot_off = [0]
        spec_spot_idx: list[int] = []
        sp_lam_s = []
        sp_dbar_s = []
        sp_mu_s = []
        sp_sig_s = []
        sp_lam_other = []
        sp_other_off = [0]
        sp_other_cdf: list[float] = []
        sp_other_mu: list[float] = []
        sp_other_sig: list[float] = []
        setup_cleanup = float(self.spec_params[active_specs[0]].setup_cleanup)

        for s in active_specs:
            for r in self.tbl.spec_ors[s]:
                for h in self.tbl.spec_surgeons[s]:
                    spec_spot_idx.append(spot_pos[(int(r), int(h))])
            spec_spot_off.append(len(spec_spot_idx))
            p = self.spec_params[s]
            sp_lam_s.append(p.lam_s)
            sp_dbar_s.append(p.d_bar_s)
            sp_mu_s.append(p.mu_s)
            sp_sig_s.append(p.sigma_s)
            sp_lam_other.append(p.lam_other)
            sp_other_cdf.extend(p.other_cdf.tolist())
            sp_other_mu.extend(p.other_mu.tolist())
            sp_other_sig.extend(p.other_sigma.tolist())
            sp_other_off.append(len(sp_other_cdf))

        can_fast_perm = (
            len(spot_h) == 0
            or (
                int(spot_r.max()) < self.rng_bank.perm.shape[0]
                and int(spot_h.max()) < self.rng_bank.perm.shape[1]
            )
        )
        cached = (
            spot_r,
            spot_h,
            np.asarray(active_specs, dtype=np.int32),
            np.asarray(spec_spot_off, dtype=np.int32),
            np.asarray(spec_spot_idx, dtype=np.int32),
            np.asarray(sp_lam_s, dtype=np.float64),
            np.asarray(sp_dbar_s, dtype=np.float64),
            np.asarray(sp_mu_s, dtype=np.float64),
            np.asarray(sp_sig_s, dtype=np.float64),
            np.asarray(sp_lam_other, dtype=np.float64),
            np.asarray(sp_other_off, dtype=np.int32),
            np.asarray(sp_other_cdf, dtype=np.float64),
            np.asarray(sp_other_mu, dtype=np.float64),
            np.asarray(sp_other_sig, dtype=np.float64),
            setup_cleanup,
            can_fast_perm,
        )
        self._layout_cache[key] = cached
        return cached

    def _compute_pwait(
        self,
        schedule: ScheduleState,
        index: ResourceIndex,
        by_day: dict[int, set[int]],
        t: float,
        pending_ne: Sequence,
        public_breakdowns: set[int] | None = None,
    ) -> PredictResult:
        pending_specs = {int(ne.specialty) for ne in pending_ne}
        active_specs = [
            s for s in range(1, N_SPECIALTY + 1)
            if self.spec_params[s].lam_s > 0.0 or s in pending_specs
        ]

        # Fast batch Numba path (used for config A/B when row_engine is None)
        if self.row_engine is None and active_specs:
            layout = self._get_active_layout(active_specs)
            if layout[15]:
                return self._compute_pwait_batch(schedule, index, by_day, t, pending_ne, active_specs, layout)

        tables, summaries = {}, {}
        for s in range(1, N_SPECIALTY + 1):
            tb = tt.build_specialty_table(s, t, index, self.static, self.ne_params, by_day)
            if tb is None:
                continue
            tables[s] = tb
            summaries[s] = tt.summarize(tb, t, index, self.fit_threshold)

        res = PredictResult(t=t, index=index, breakdowns_by_day=by_day, tables=tables, summaries=summaries)
        if not active_specs:
            self.last_timing_ms = {"windows_ms": 0.0, "gp_ms": 0.0, "sim_ms": 0.0}
            return res

        t0 = time.perf_counter()
        running_ids, ov_or, ov_sg = compute_running_info(schedule, t)
        needed_spots = sorted({
            (int(r), int(h))
            for s in active_specs
            for r in self.tbl.spec_ors[s]
            for h in self.tbl.spec_surgeons[s]
        })
        spot_windows: dict[tuple[int, int], list] = {}
        all_windows = []
        spot_slice: dict[tuple[int, int], slice] = {}
        for r, h in needed_spots:
            ws = enumerate_windows(
                index, r, h, t, self._h_horizon, self.static, by_day,
                _tbl=self.tbl, _running_ids=running_ids, _overdue_or=ov_or, _overdue_sg=ov_sg,
            )
            spot_windows[(r, h)] = ws
            start_idx = len(all_windows)
            all_windows.extend(ws)
            spot_slice[(r, h)] = slice(start_idx, len(all_windows))
        t1 = time.perf_counter()

        n_w = len(all_windows)
        res.n_windows = n_w
        m_all = np.zeros(n_w, dtype=np.float64)
        sdp_all = np.zeros(n_w, dtype=np.float64)
        if not self.deterministic_gp:
            ahead_idx = [i for i, w in enumerate(all_windows) if w.n_ahead > 0]
            if ahead_idx:
                X_ahead = build_spot_feature_matrix([all_windows[i] for i in ahead_idx], t)
                m_a, _sd_a, sdp_a = self.gp_spot.predict_spot(X_ahead, deduplicate=True)
                m_all[ahead_idx] = m_a
                sdp_all[ahead_idx] = sdp_a
        a_all = sample_window_starts(
            all_windows, m_all, sdp_all, t, self.rng_bank, deterministic=self.deterministic_gp
        )
        t2 = time.perf_counter()

        all_w_or = np.asarray([w.or_id for w in all_windows], dtype=np.int32)
        all_w_sg = np.asarray([w.surgeon_id for w in all_windows], dtype=np.int32)
        all_w_k = np.asarray([w.k for w in all_windows], dtype=np.int32)
        all_w_smax = np.asarray([w.s_max for w in all_windows], dtype=np.float64)
        all_w_fmax = np.asarray([w.f_max for w in all_windows], dtype=np.float64)

        res_ints = _extract_reserve_plan_intervals(index, by_day, t, self._h_horizon)
        n_overflow = 0
        for s in active_specs:
            win_s = []
            idx_parts = []
            for r in self.tbl.spec_ors[s]:
                for h in self.tbl.spec_surgeons[s]:
                    sl = spot_slice[(int(r), int(h))]
                    if sl.start < sl.stop:
                        win_s.extend(spot_windows[(int(r), int(h))])
                        idx_parts.append(sl)
            if idx_parts:
                a_s = np.vstack([a_all[sl] for sl in idx_parts])
                sd_s = np.concatenate([sdp_all[sl] for sl in idx_parts])
                w_arr_s = (
                    np.concatenate([all_w_or[sl] for sl in idx_parts]),
                    np.concatenate([all_w_sg[sl] for sl in idx_parts]),
                    np.concatenate([all_w_k[sl] for sl in idx_parts]),
                    np.concatenate([all_w_smax[sl] for sl in idx_parts]),
                    np.concatenate([all_w_fmax[sl] for sl in idx_parts]),
                )
            else:
                a_s = np.zeros((0, self.rng_bank.n_outer), dtype=np.float64)
                sd_s = np.zeros(0, dtype=np.float64)
                w_arr_s = (
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                )
            pw = simulate_specialty_fast(
                s, win_s, a_s, sd_s, self.spec_params[s], t, self._h_horizon,
                self.rng_bank, index=index, breakdowns_by_day=by_day,
                pending_ne=pending_ne, ne_params=self.ne_params,
                _reserve_intervals=res_ints,
                _win_arrays=w_arr_s,
            )
            res.p_wait[s] = pw.p_wait
            res.p_wait_p10[s] = pw.p_wait_p10
            res.p_wait_p90[s] = pw.p_wait_p90
            res.tau1_mid[s] = pw.tau1_mid
            res.sd1[s] = pw.sd1
            res.ew[s] = pw.ew
            n_overflow += pw.n_kmax_overflow
        t3 = time.perf_counter()

        res.n_kmax_overflow = n_overflow
        if self.row_engine is not None:
            res.pw_ctx = PWaitContext(
                schedule=schedule, t=t, by_day=by_day,
                public_breakdowns=set(public_breakdowns) if public_breakdowns is not None else set(by_day.get(int(t // 24), ())),
                pending_ne=list(pending_ne), index=index, running=(running_ids, ov_or, ov_sg),
                spots=needed_spots, spot_windows=spot_windows,
                spot_m={sp: m_all[sl] for sp, sl in spot_slice.items()},
                spot_sdp={sp: sdp_all[sl] for sp, sl in spot_slice.items()},
                spot_a={sp: a_all[sl] for sp, sl in spot_slice.items()},
                active_specs=list(active_specs), res_ints=res_ints,
            )
        self.last_timing_ms = {
            "windows_ms": (t1 - t0) * 1000.0,
            "gp_ms": (t2 - t1) * 1000.0,
            "sim_ms": (t3 - t2) * 1000.0,
        }
        return res

    def _compute_pwait_batch(
        self,
        schedule: ScheduleState,
        index: ResourceIndex,
        by_day: dict[int, set[int]],
        t: float,
        pending_ne: Sequence,
        active_specs: list[int],
        layout: tuple,
    ) -> PredictResult:
        """Zero-object batch Numba pipeline for pwait mode (mathematically identical to _compute_pwait)."""
        (
            spot_r, spot_h, active_specs_arr, spec_spot_off, spec_spot_idx,
            sp_lam_s, sp_dbar_s, sp_mu_s, sp_sig_s, sp_lam_other,
            sp_other_off, sp_other_cdf, sp_other_mu, sp_other_sig, setup_cleanup, _,
        ) = layout

        running_ids, ov_or, ov_sg = compute_running_info(schedule, t)
        lookahead = float(config.LOOKAHEAD_HR)
        on_call = bool(config.ON_CALL_OUTSIDE_REGULAR)
        ah_res_only = bool(config.NE_AFTER_HOURS_RESERVED_ONLY)
        reg_fin_close = bool(config.NE_REGULAR_FINISH_BY_CLOSE)
        t_close = float(config.T_CLOSE)

        packed = pack_index_for_numba(
            index, by_day, t, self._h_horizon, lookahead, self._n_surg, running_ids, ov_or, ov_sg
        )
        (
            or_off, or_start, or_end, or_sig, or_cid, or_elig,
            sg_off, sg_start, sg_end, sg_sig, sg_cid, sg_elig,
            n_cids, day_base, bd_mask, has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
            ov_or_arr, ov_sg_arr, res_mask,
        ) = packed

        # 1. Batch build all specialty tables in one Numba call
        tables: dict[int, tt.SpecialtyTable] = {}
        summaries: dict[int, tt.SpecialtySummary] = {}
        if self._tbl_meta:
            row_off, out_or, out_sg, out_G, g_or_all, g_sg_all = _nb_build_all_tables(
                self._tbl_or_off, self._tbl_ors, self._tbl_sg_off, self._tbl_sgs, self._tbl_dbar,
                float(t), lookahead, on_call, ah_res_only, reg_fin_close,
                self._morn_arr, self._aft_arr,
                or_off, or_start, or_end, sg_off, sg_start, sg_end,
                day_base, bd_mask, has_plan, plan_broken, plan_temp, plan_act, plan_sun9, res_mask,
            )
            need_full_summary = self.log_enabled
            for si, (s, lam, d_bar, mu, sig, sc_val, or_l, sg_l) in enumerate(self._tbl_meta):
                r0, r1 = int(row_off[si]), int(row_off[si + 1])
                g_slice = out_G[r0:r1]
                ro0, ro1 = int(self._tbl_or_off[si]), int(self._tbl_or_off[si + 1])
                so0, so1 = int(self._tbl_sg_off[si]), int(self._tbl_sg_off[si + 1])
                g_or_d = {int(r): float(g_or_all[ro0 + j]) for j, r in enumerate(or_l) if not np.isnan(g_or_all[ro0 + j])}
                g_sg_d = {int(h): float(g_sg_all[so0 + j]) for j, h in enumerate(sg_l) if not np.isnan(g_sg_all[so0 + j])}
                tb = tt.SpecialtyTable(
                    specialty=s, lam=lam, d_bar=d_bar, mu=mu, sigma=sig,
                    setup_cleanup=sc_val,
                    or_ids=out_or[r0:r1], surgeon_ids=out_sg[r0:r1], G=g_slice,
                    G_or=g_or_d, G_surgeon=g_sg_d,
                )
                tables[s] = tb
                if need_full_summary:
                    summaries[s] = tt.summarize(tb, t, index, self.fit_threshold)
                else:
                    tau_plan = float(g_slice.min() - t) if len(g_slice) else tt.LOOKAHEAD
                    summaries[s] = tt.SpecialtySummary(
                        specialty=s, lam=lam, d_bar=d_bar, tau_plan=tau_plan,
                    )

        res = PredictResult(t=t, index=index, breakdowns_by_day=by_day, tables=tables, summaries=summaries)

        # 2. Batch enumerate all windows in one Numba call
        t0 = time.perf_counter()
        (
            spot_off, w_or, w_sg, w_k, w_aplan, w_smax, w_fmax,
            w_nahead, w_sigahead, w_overdue, w_segstart,
        ) = _nb_enumerate_all_windows(
            spot_r, spot_h, float(t), self._h_horizon, lookahead, t_close,
            on_call, ah_res_only, reg_fin_close,
            self._morn_arr, self._aft_arr,
            or_off, or_start, or_end, or_sig, or_cid, or_elig,
            sg_off, sg_start, sg_end, sg_sig, sg_cid, sg_elig,
            n_cids, day_base, bd_mask, has_plan, plan_broken, plan_temp, plan_act, plan_sun9,
            ov_or_arr, ov_sg_arr, res_mask,
        )
        t1 = time.perf_counter()

        # 3. Spot GP + window start sampling
        n_w = len(w_or)
        res.n_windows = n_w
        m_all = np.zeros(n_w, dtype=np.float64)
        sdp_all = np.zeros(n_w, dtype=np.float64)
        if not self.deterministic_gp and n_w > 0:
            ahead_mask = w_nahead > 0
            if np.any(ahead_mask):
                X_ahead = build_spot_feature_matrix_arrays(
                    w_aplan[ahead_mask], w_nahead[ahead_mask],
                    w_sigahead[ahead_mask], w_overdue[ahead_mask], t,
                )
                m_a, _sd_a, sdp_a = self.gp_spot.predict_spot(X_ahead, deduplicate=True)
                m_all[ahead_mask] = m_a
                sdp_all[ahead_mask] = sdp_a
        a_all = sample_window_starts_arrays(
            spot_off, w_or, w_sg, w_aplan, w_nahead, w_segstart,
            m_all, sdp_all, t, self.rng_bank, deterministic=self.deterministic_gp,
        )
        t2 = time.perf_counter()

        # 4. Batch simulate all active specialties in one Numba call
        bs9, be9, bs21, be21 = _extract_reserve_plan_intervals(index, by_day, t, self._h_horizon)
        if pending_ne:
            p_spec, p_res, p_mu, p_sig = [], [], [], []
            by_spec = self.ne_params.surgery_duration["by_specialty"]
            for ne in pending_ne:
                s_ne = int(ne.specialty)
                p_spec.append(s_ne)
                p_res.append(1 if getattr(ne, "reserved_only", False) else 0)
                sp = by_spec.get(str(s_ne))
                if sp is not None:
                    p_mu.append(float(sp["mu"]))
                    p_sig.append(float(sp["sigma"]))
                else:
                    p_mu.append(float(ne.mu))
                    p_sig.append(float(ne.sigma))
            pend_spec = np.asarray(p_spec, dtype=np.int32)
            pend_res = np.asarray(p_res, dtype=np.int8)
            pend_mu = np.asarray(p_mu, dtype=np.float64)
            pend_sig = np.asarray(p_sig, dtype=np.float64)
        else:
            pend_spec = np.zeros(0, dtype=np.int32)
            pend_res = np.zeros(0, dtype=np.int8)
            pend_mu = np.zeros(0, dtype=np.float64)
            pend_sig = np.zeros(0, dtype=np.float64)

        tol_res = float(getattr(config, "SIM_RESERVE_TOL_HR", 0.0))
        p_outer_all, ew_outer_all, best_tau_all, sd1_all, overflow_all = _nb_sim_all_specialties(
            active_specs_arr, spec_spot_off, spec_spot_idx, spot_off,
            w_or, w_sg, w_aplan, w_smax, w_fmax, w_nahead, sdp_all, a_all,
            sp_lam_s, sp_dbar_s, sp_mu_s, sp_sig_s, sp_lam_other,
            sp_other_off, sp_other_cdf, sp_other_mu, sp_other_sig, setup_cleanup,
            self.rng_bank.E_s, self.rng_bank.N_s,
            self.rng_bank.E_o, self.rng_bank.U_o, self.rng_bank.N_o, self.rng_bank.N_q,
            pend_spec, pend_res, pend_mu, pend_sig,
            bs9, be9, bs21, be21,
            float(t), self._h_horizon, tol_res, int(self.rng_bank.max_surgeon),
        )

        p_wait_arr = np.mean(p_outer_all, axis=1)
        p10_arr, p90_arr = np.percentile(p_outer_all, [10, 90], axis=1)
        tau1_arr = np.median(best_tau_all, axis=1)
        ew_arr = np.mean(ew_outer_all, axis=1) * 60.0

        n_overflow = 0
        for si, s in enumerate(active_specs):
            res.p_wait[s] = float(p_wait_arr[si])
            res.p_wait_p10[s] = float(p10_arr[si])
            res.p_wait_p90[s] = float(p90_arr[si])
            res.tau1_mid[s] = float(tau1_arr[si])
            res.sd1[s] = float(sd1_all[si])
            res.ew[s] = float(ew_arr[si])
            ov_s = int(overflow_all[si])
            n_overflow += ov_s
        t3 = time.perf_counter()

        res.n_kmax_overflow = n_overflow
        self.last_timing_ms = {
            "windows_ms": (t1 - t0) * 1000.0,
            "gp_ms": (t2 - t1) * 1000.0,
            "sim_ms": (t3 - t2) * 1000.0,
        }
        return res

    def _compute_on_index(self, index: ResourceIndex, by_day: dict[int, set[int]], t: float) -> PredictResult:
        tables, summaries = {}, {}
        for s in range(1, N_SPECIALTY + 1):
            tb = tt.build_specialty_table(s, t, index, self.static, self.ne_params, by_day)
            if tb is None:
                continue
            tables[s] = tb
            summaries[s] = tt.summarize(tb, t, index, self.fit_threshold)
        res = PredictResult(t=t, index=index, breakdowns_by_day=by_day, tables=tables, summaries=summaries)
        self._fill_intervals(res)
        return res

    def _fill_intervals(self, res: PredictResult) -> None:
        """tau mid/low/high and P low/mid/high per specialty (spec 5.3)."""
        active = [s for s, sm in res.summaries.items() if sm.tau_plan > 0.0]
        for s, sm in res.summaries.items():
            if sm.tau_plan <= 0.0:
                res.tau_mid[s] = res.sd[s] = 0.0
                res.p_low[s] = res.p_mid[s] = res.p_high[s] = 0.0
            else:
                res.tau_mid[s], res.sd[s] = sm.tau_plan, 0.0
                res.p_low[s] = res.p_mid[s] = res.p_high[s] = sm.p1
        if self.mode != "gp" or not active:
            return
        feats = np.asarray(
            [[getattr(res.summaries[s], f) for f in GP_FEATURES] for s in active], dtype=float
        )
        sd, lo, mid, hi = self.gp.predict_tau(feats)   # one call for all specialties
        for k, s in enumerate(active):
            lam = res.summaries[s].lam
            res.tau_mid[s], res.sd[s] = float(mid[k]), float(sd[k])
            res.p_low[s] = tt.p_het(lam, float(lo[k]))
            res.p_mid[s] = tt.p_het(lam, float(mid[k]))
            res.p_high[s] = tt.p_het(lam, float(hi[k]))

    # ------------------------------------------------------------------
    def _add_risk_profile(self, res: PredictResult, schedule: ScheduleState, public_breakdowns: set[int]) -> None:
        """Spec 4.0 'ho so rui ro': P_het(s, h) for virtual arrivals h = t, t+1, ... until 08:00 next day."""
        t0 = res.t
        t_end = 24.0 * (int(t0 // 24) + 1)
        h = t0
        peaks: dict[int, tuple[float, float]] = {}
        while h < t_end - 1e-9:
            idx = ResourceIndex.from_schedule(schedule, h)
            by_day = {int(h // 24): set(public_breakdowns)}
            for s in res.tables:
                tb = tt.build_specialty_table(s, h, idx, self.static, self.ne_params, by_day)
                if tb is None:
                    continue
                tau = float(tb.G.min() - h) if len(tb.G) else tt.LOOKAHEAD
                p = tt.p_het(tb.lam, tau)
                if s not in peaks or p > peaks[s][0]:
                    peaks[s] = (p, h)
            h += 1.0
        for s, (p, hp) in peaks.items():
            res.p_peak[s], res.hour_peak[s] = p, hp

    # ------------------------------------------------------------------
    def block(self, res: PredictResult) -> np.ndarray:
        """Predict block appended to the disruption vector (27*6=162 for 'pwait'; 27*11=297 for 'gp'/'plan')."""
        if self.mode == "pwait":
            out = np.zeros((N_SPECIALTY, PWAIT_BLOCK_PER_SPECIALTY), dtype=np.float32)
            for s in range(1, N_SPECIALTY + 1):
                if s not in res.p_wait and s not in res.summaries:
                    continue
                tau_plan = res.summaries[s].tau_plan if s in res.summaries else 0.0
                out[s - 1] = [
                    tau_plan / 24.0,
                    res.tau1_mid.get(s, 0.0) / 24.0,
                    res.sd1.get(s, 0.0),
                    res.p_wait.get(s, 0.0),
                    res.p_wait_p10.get(s, 0.0),
                    res.p_wait_p90.get(s, 0.0),
                ]
            return out.reshape(-1)
        out = np.zeros((N_SPECIALTY, BLOCK_PER_SPECIALTY), dtype=np.float32)
        for s, sm in res.summaries.items():
            out[s - 1] = [
                sm.tau_plan / 24.0, sm.tau_room / 24.0, sm.tau_surg / 24.0,
                res.tau_mid[s] / 24.0, res.sd[s],
                res.p_low[s], res.p_mid[s], res.p_high[s],
                sm.p_safe, sm.p2, sm.n_disjoint_1h / 10.0,
            ]
        return out.reshape(-1)

    def row_features(self, res: PredictResult, infos, ne) -> np.ndarray:
        """Extra row columns.

        'pwait': [gap_after/10] (+ [P_fit, dP_het] from the planned tau when ``row_plan``)
                 (+ [P_fit_GP, dP_wait, dEW/60, GP lag/24] when ``row_gp``), in this column order;
        'gp'/'plan': (gap_after/10, P_fit, dP_het)."""
        if self.mode == "pwait":
            out = np.zeros((len(infos), self.row_extra), dtype=np.float32)
            setup_cleanup = float(ne.setup_hr + ne.cleanup_hr)
            cand = []
            for k, info in enumerate(infos):
                gap = tt._gap_after(res.index, info.or_id, info.surgeon_id, info.G, ne.expected_block_hr)
                out[k, 0] = gap / 10.0
                if self.row_plan:
                    out[k, 1] = tt.p_fit(gap, float(ne.mu), float(ne.sigma), setup_cleanup)
                    cand.append((info.or_id, info.surgeon_id, info.G, info.C))
            col = 1
            if self.row_plan:
                if cand:
                    t0 = time.perf_counter()
                    deltas = tt.delta_p_het_list(
                        res.tables, res.index, res.t, self.static, res.breakdowns_by_day, cand
                    )
                    for k, dv in enumerate(deltas):
                        out[k, 2] = dv
                    self.last_timing_ms["row_plan_ms"] = (time.perf_counter() - t0) * 1000.0
                col += N_ROW_PLAN
            if self.row_engine is not None and res.pw_ctx is not None and infos:
                t0 = time.perf_counter()
                out[:, col:col + N_ROW_GP] = self.row_engine.compute(res.pw_ctx, infos, ne)
                self.last_timing_ms["row_gp_ms"] = (time.perf_counter() - t0) * 1000.0
            return out
        out = np.zeros((len(infos), ROW_EXTRA), dtype=np.float32)
        setup_cleanup = float(ne.setup_hr + ne.cleanup_hr)
        cand = []
        for k, info in enumerate(infos):
            gap = tt._gap_after(res.index, info.or_id, info.surgeon_id, info.G, ne.expected_block_hr)
            out[k, 0] = gap / 10.0
            out[k, 1] = tt.p_fit(gap, float(ne.mu), float(ne.sigma), setup_cleanup)
            cand.append((info.or_id, info.surgeon_id, info.G, info.C))
        deltas = tt.delta_p_het_list(
            res.tables, res.index, res.t, self.static, res.breakdowns_by_day, cand
        )
        for k, dv in enumerate(deltas):
            out[k, 2] = dv
        return out

    # ------------------------------------------------------------------
    def _log(self, res: PredictResult, kind: str) -> None:
        all_specs = sorted(set(res.summaries) | set(res.p_wait))
        for s in all_specs:
            sm = res.summaries.get(s)
            self.log_rows.append({
                "week_id": self.week_id,
                "day": int(res.t // 24),
                "t_abs": round(res.t, 4),
                "kind": kind,
                "specialty": s,
                "tau_plan": round(sm.tau_plan, 4) if sm is not None else 0.0,
                "tau_room": round(sm.tau_room, 4) if sm is not None else 0.0,
                "tau_surg": round(sm.tau_surg, 4) if sm is not None else 0.0,
                "tau_mid": round(res.tau_mid.get(s, float("nan")), 4),
                "p_low": round(res.p_low.get(s, float("nan")), 5),
                "p_mid": round(res.p_mid.get(s, float("nan")), 5),
                "p_high": round(res.p_high.get(s, float("nan")), 5),
                "p_safe": round(sm.p_safe, 5) if sm is not None else float("nan"),
                "p2": round(sm.p2, 5) if sm is not None else float("nan"),
                "p_peak": round(res.p_peak.get(s, float("nan")), 5),
                "hour_peak": round(res.hour_peak.get(s, float("nan")), 3),
                "p_wait": round(res.p_wait.get(s, float("nan")), 5),
                "p_wait_p10": round(res.p_wait_p10.get(s, float("nan")), 5),
                "p_wait_p90": round(res.p_wait_p90.get(s, float("nan")), 5),
                "tau1_mid": round(res.tau1_mid.get(s, float("nan")), 4),
                "sd1": round(res.sd1.get(s, float("nan")), 4),
            })

    def write_log(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=LOG_FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(self.log_rows)
