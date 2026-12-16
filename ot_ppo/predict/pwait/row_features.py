"""Per-row GP features of the PPO state (docx ``GP_trong_state_PPO_P_cho_ban_chot``, sections 3, 5, 7, 8).

For every candidate row i = (OR r, surgeon h, start G) of the current emergency case p*:

  P_fit_GP : (1/N_o) sum_o Phi([ln(N - x_o - setup - cleanup) - mu] / sigma)
             x_o = max(G, a_w^(o)): sampled free time of the spot window w just before G (spot GP, main bank),
             N = next planned start on OR r or surgeon h after G once the row's action is applied.
             phi = 0 when the gap is not larger than setup + cleanup, 1 when nothing follows.
  dP_wait  : sum over specialties s' of [P_wait,s'(draft) - P_wait,s'(current)]
  dEW      : sum over specialties s' of [EW_s'(draft) - EW_s'(current)]   (minutes)
  GP lag   : E[a_w] - a_plan(w)   (hours; 0 when no case is ahead of the window)

Draft schedule of a row: p* placed with the row's own strategy (m1 if valid, else m2, else m3); the state has one
row per (OR, surgeon), not one per action. Re-planning of the cancelled electives (rule 6b) is not applied in the
draft (it only places them on later days, outside the 12 h horizon in practice).

Both schedules leave p* out of the pending NE list and use one fixed random bank (common random numbers), so the
difference comes from the schedule change only. Only the windows of the spots that share an OR or a surgeon with a
changed interval are enumerated again, and only the specialties that use such a spot are simulated again.

Spot signature: the windows of spot (r, h) only read the planned intervals of OR r and surgeon h that start by
t + H, plus the first one after (the "next start" of the last window). A draft that changes nothing there leaves the
spot as it is: it is neither enumerated nor simulated again.

Speed (exact, same values): the m2 / m3 draft is replayed on a light per-observation ledger (``_Ledger``, same rules
as ``transitions.apply_m2`` / ``apply_m3``, checked against them in test_P09); each specialty keeps one packed
window array and a draft only splices in the changed spots; the numba loop is called directly.

Public information only: planned times, expected blocks, sigma, published breakdowns.
"""

from __future__ import annotations

import copy
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.special import ndtr

from ot_ppo import config
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState
from ot_ppo.env.transitions import CLOSE_TAU, apply_action, on_duty_throughout_start
from ot_ppo.predict.pwait.gp_spot_model import build_spot_feature_matrix
from ot_ppo.predict.pwait.p_wait import (
    PWaitRNG,
    _extract_pending_arrays,
    _extract_reserve_plan_intervals,
    _nb_sim_outer_loop,
    sample_window_starts,
)
from ot_ppo.predict.pwait.spot_windows import Window, enumerate_windows
from ot_ppo.predict.resource_index import ResourceIndex

EPS = 1e-9
_NEXT_EPS = 1e-6
N_ROW_GP = 4   # P_fit_GP, dP_wait, dEW / 60, GP lag / 24

Spot = tuple[int, int]


@dataclass
class PWaitContext:
    """What ``Predictor._compute_pwait`` saw at time t; reused by the row features of the same observation."""

    schedule: ScheduleState
    t: float
    by_day: dict[int, set[int]]
    public_breakdowns: set[int]
    pending_ne: list
    index: ResourceIndex
    running: tuple[set[str], dict[int, float], dict[int, float]]
    spots: list[Spot]
    spot_windows: dict[Spot, list[Window]]
    spot_m: dict[Spot, np.ndarray]
    spot_sdp: dict[Spot, np.ndarray]
    spot_a: dict[Spot, np.ndarray]          # main-bank samples [n_w, n_outer]
    active_specs: list[int]
    res_ints: tuple
    # caches filled by RowGPFeatures for this observation (delta bank); results are identical with or without them
    spot_cache: dict = field(default_factory=dict)   # key -> packed spot array [n_w, 6 + n_outer]
    sim_cache: dict = field(default_factory=dict)    # (specialty, changed spot keys, reserve key) -> (p, ew)
    spec_base: dict = field(default_factory=dict)    # specialty -> (packed array, {spot: (lo, hi)})
    pend_arrays: dict = field(default_factory=dict)  # specialty -> pending NE arrays (p* excluded)
    ledger: object = None
    spot_pos: dict = field(default_factory=dict)     # spot -> position in ``spots``
    spots_by_or: dict = field(default_factory=dict)  # OR -> [spot]
    spots_by_sg: dict = field(default_factory=dict)  # surgeon -> [spot]
    base_sig_or: dict = field(default_factory=dict)  # OR -> horizon signature on the current schedule
    base_sig_sg: dict = field(default_factory=dict)
    gp_memo: dict = field(default_factory=dict)      # spot-GP feature row -> (m, sd')


_N_META = 6   # packed columns: or, surgeon, k, s_max, f_max, sd'; then the n_outer start samples


def _pack(windows: list, sdp: np.ndarray, a: np.ndarray) -> np.ndarray:
    n = len(windows)
    out = np.empty((n, _N_META + a.shape[1] if a.ndim == 2 else _N_META), dtype=np.float64)
    if n == 0:
        return out
    out[:, 0] = [w.or_id for w in windows]
    out[:, 1] = [w.surgeon_id for w in windows]
    out[:, 2] = [w.k for w in windows]
    out[:, 3] = [w.s_max for w in windows]
    out[:, 4] = [w.f_max for w in windows]
    out[:, 5] = sdp
    out[:, _N_META:] = a
    return out


class _Ledger:
    """Light copy of the schedule for m2 / m3 drafts (same rules as ``transitions.apply_m2`` / ``apply_m3``).

    Built once per observation; a draft only keeps its own changed starts and cancellations."""

    def __init__(self, schedule: ScheduleState, t_now: float, cut: float = float("inf")):
        self.t = t_now
        # Cases whose original start is >= cut are not propagated (they keep their time). A case is only pushed by a
        # fixed case or by one with an earlier original start, so every case starting before ``cut`` ends exactly
        # where apply_m2 puts it; later ones only matter as the "next start" of a window more than cut - (t + H) away.
        self.cut = cut
        self.cases = {}
        self.by_or: dict[int, list[str]] = {}
        self.by_sg: dict[int, list[str]] = {}
        self.old_start = {c.case_id: c.start_planned_hr for c in schedule.cases.values()}
        for c in schedule.cases.values():
            if c.status in (CaseStatus.CANCELLED, CaseStatus.COMPLETED) or c.or_id < 0:
                continue
            self.cases[c.case_id] = c
            self.by_or.setdefault(c.or_id, []).append(c.case_id)
            self.by_sg.setdefault(c.surgeon_id, []).append(c.case_id)
        self.movable = {
            cid for cid, c in self.cases.items()
            if c.status == CaseStatus.PENDING and c.case_type == CaseType.ELECTIVE
        }

    def i_next(self, info) -> list[str]:
        g, cc = float(info.G), float(info.C)
        ids = set(self.by_or.get(info.or_id, ())) | set(self.by_sg.get(info.surgeon_id, ()))
        out = []
        for cid in ids:
            if cid not in self.movable:
                continue
            c = self.cases[cid]
            if g < c.end_planned_hr - EPS and c.start_planned_hr < cc - EPS:
                out.append(cid)
        return out

    def draft(self, info, ne, strategy: int, static, public: set[int]):
        """Return (removed [(or, sg, id)], added [(or, sg, s, e, sigma, id)]) of the draft."""
        g = float(info.G)
        star = (info.or_id, info.surgeon_id, g, g + float(ne.expected_block_hr), float(ne.sigma), ne.case_id)
        affected = self.i_next(info)
        if strategy == 2:   # m3: cancel argmin baseline over I_next
            pc = min((self.cases[c] for c in affected), key=lambda c: (c.baseline_start_hr, c.case_id))
            return [(pc.or_id, pc.surgeon_id, pc.case_id)], [star]
        return self._m2(info, ne, star, affected, static, public)

    def _m2(self, info, ne, star, affected, static, public):
        t = self.t
        cases, old = self.cases, self.old_start
        st: dict[str, float] = {}
        cancelled: set[str] = set()
        moved: list[str] = []
        pid = ne.case_id
        p_or, p_sg, p_s, p_e = star[0], star[1], star[2], star[3]

        def start_of(cid):
            if cid == pid:
                return p_s
            c = cases[cid]
            if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
                return c.start_actual_hr
            return st.get(cid, c.start_planned_hr)

        def end_of(cid):
            if cid == pid:
                return p_e
            c = cases[cid]
            if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
                return max(t, c.start_actual_hr + c.expected_block_hr)
            s0 = st.get(cid)
            return c.end_planned_hr if s0 is None else s0 + c.expected_block_hr

        def key(cid):
            return (old.get(cid, p_s if cid == pid else cases[cid].start_planned_hr), cid)

        def fixed(cid):
            if cid == pid:
                return True
            c = cases[cid]
            return c.status == CaseStatus.RUNNING or c.case_type != CaseType.ELECTIVE

        def related(cid):
            if cid == pid:
                r, h = p_or, p_sg
            else:
                r, h = cases[cid].or_id, cases[cid].surgeon_id
            seen, out = {cid}, []
            for lst, extra in ((self.by_or.get(r, ()), r == p_or), (self.by_sg.get(h, ()), h == p_sg)):
                for x in lst:
                    if x not in seen and x not in cancelled:
                        seen.add(x)
                        out.append(x)
                if extra and pid not in seen:
                    seen.add(pid)
                    out.append(pid)
            return out

        def move(cid, new_start):
            c = cases[cid]
            day = int(old.get(cid, c.start_planned_hr) // 24)
            tau = new_start - 24.0 * day
            if (
                tau >= CLOSE_TAU - EPS
                or not on_duty_throughout_start(static, day % 7, c.surgeon_id, tau)
                or (day == int(t // 24) and c.or_id in public)
            ):
                cancelled.add(cid)
                return True
            st[cid] = new_start
            if cid not in moved:
                moved.append(cid)
            return False

        cut = self.cut
        delta = max(0.0, info.O_r, info.O_h)
        for cid in sorted(affected, key=lambda x: (old[x], x)):
            move(cid, old[cid] + delta)
        dirty = set(affected)
        for cid in affected:
            dirty.update(related(cid))
        for _ in range(100000):
            todo = [x for x in dirty if x in self.movable and x not in cancelled and old[x] < cut]
            if not todo:
                break
            dirty = set()
            for e in sorted(todo, key=key):
                if e in cancelled:
                    continue
                s_e = start_of(e)
                e_e = end_of(e)
                need = s_e
                ke = key(e)
                for c in related(e):
                    ec = end_of(c)
                    if s_e < ec - EPS and start_of(c) < e_e - EPS and (fixed(c) or key(c) < ke):
                        need = max(need, ec)
                if need > s_e + EPS:
                    if not move(e, need):
                        dirty.update(related(e))
        else:
            raise RuntimeError("m2 propagation did not terminate")

        removed = [(cases[c].or_id, cases[c].surgeon_id, c) for c in cancelled]
        added = [star]
        for cid in moved:
            if cid in cancelled:
                continue
            c = cases[cid]
            added.append((c.or_id, c.surgeon_id, st[cid], st[cid] + c.expected_block_hr, float(c.sigma), cid))
        return removed, added


def _overlay_index(
    base: ResourceIndex,
    removed: Sequence[tuple[int, int, str]],
    added: Sequence[tuple[int, int, float, float, float, str]],
) -> tuple[ResourceIndex, set[int], set[int]]:
    """Copy-on-write index: drop ``removed`` (or, surgeon, case_id), add ``added`` (or, surgeon, s, e, sigma, id).

    Returns (index, changed ORs, changed surgeons)."""
    drop = {cid for _, _, cid in removed} | {a[5] for a in added}
    add_or: dict[int, list] = {}
    add_sg: dict[int, list] = {}
    keys_or: set[int] = set()
    keys_sg: set[int] = set()
    for r, h, _cid in removed:
        if r is not None and r >= 0:
            keys_or.add(r)
        if h is not None and h >= 0:
            keys_sg.add(h)
    for r, h, s, e, sig, cid in added:
        entry = (float(s), float(e), float(sig), cid)
        if r >= 0:
            add_or.setdefault(r, []).append(entry)
            keys_or.add(r)
        if h >= 0:
            add_sg.setdefault(h, []).append(entry)
            keys_sg.add(h)

    new = ResourceIndex()
    new.by_or = dict(base.by_or)
    new.by_surgeon = dict(base.by_surgeon)
    new._starts_or = dict(base._starts_or)
    new._starts_surgeon = dict(base._starts_surgeon)
    new._se_or = dict(base._se_or)
    new._se_sg = dict(base._se_sg)
    for keys, adds, store, starts, se in (
        (keys_or, add_or, new.by_or, new._starts_or, new._se_or),
        (keys_sg, add_sg, new.by_surgeon, new._starts_surgeon, new._se_sg),
    ):
        for k in keys:
            lst = [e for e in store.get(k, ()) if e[3] not in drop]
            lst.extend(adds.get(k, ()))
            lst.sort()
            store[k] = lst
            starts[k] = [e[0] for e in lst]
            se[k] = [(e[0], e[1]) for e in lst]
    return new, keys_or, keys_sg


def _horizon_sig(store: dict, starts: dict, key: int, hz: float) -> tuple:
    lst = store.get(key)
    if not lst:
        return ()
    i = bisect_right(starts[key], hz + 1e-6)
    return tuple(lst[: i + 1])


class RowGPFeatures:
    """Computes the 4 per-row GP columns for one observation (``Predictor.row_features`` in mode "pwait")."""

    def __init__(self, predictor, n_outer: int | None = None, n_inner: int | None = None):
        self.pred = predictor
        self.bank = PWaitRNG(
            n_outer=config.ROW_DELTA_N_OUTER if n_outer is None else n_outer,
            n_inner=config.ROW_DELTA_N_INNER if n_inner is None else n_inner,
        )
        tbl = predictor.tbl
        self.spec_spots: dict[int, list[Spot]] = {
            s: [(int(r), int(h)) for r in tbl.spec_ors[s] for h in tbl.spec_surgeons[s]]
            for s in range(1, config.N_SPECIALTY + 1)
        }
        self.spec_pos: dict[int, dict[Spot, int]] = {
            s: {sp: i for i, sp in enumerate(spots)} for s, spots in self.spec_spots.items()
        }
        self.spot_specs: dict[Spot, list[int]] = {}
        for s, spots in self.spec_spots.items():
            for sp in spots:
                self.spot_specs.setdefault(sp, []).append(s)
        self.last_timing_ms: dict[str, float] = {}

    # ------------------------------------------------------------------
    def compute(self, ctx: PWaitContext, infos, ne) -> np.ndarray:
        """Return [len(infos), 4]: P_fit_GP, dP_wait, dEW / 60, GP lag / 24."""
        out = np.zeros((len(infos), N_ROW_GP), dtype=np.float32)
        if not infos:
            return out
        pending = [p for p in ctx.pending_ne if p.case_id != ne.case_id]
        sc = float(ne.setup_hr + ne.cleanup_hr)
        for k, info in enumerate(infos):
            p_fit, lag = self._fit_and_lag(ctx, info, ne, sc)
            d_p = d_ew = 0.0
            if config.ROW_DELTA:
                draft_index, ao, asg = self._draft(ctx, info, ne)
                d_p, d_ew = self._delta(ctx, draft_index, ao, asg, pending)
            out[k] = [p_fit, d_p, d_ew / 60.0, lag / 24.0]
        return out

    @staticmethod
    def _next_start_after(ctx: PWaitContext, info) -> float | None:
        """First planned start after G on OR r or surgeon h once the row's strategy is applied.

        m1: unchanged; m2: the electives of I_next start delta later; m3: the cancelled elective of I_next is gone.
        The m2 chain delay only moves later cases, so it does not change this first start."""
        g = float(info.G)
        i_next = set(info.I_next)
        m2 = (not info.m1_valid) and info.m2_valid
        m3 = (not info.m1_valid) and (not info.m2_valid)
        best = None
        for start, _end, _sig, cid in ctx.index.entries(info.or_id, info.surgeon_id):
            if cid in i_next:
                if m3:
                    continue
                if m2:
                    start = start + float(info.delta)
            if start > g + _NEXT_EPS and (best is None or start < best):
                best = start
        return best

    # ------------------------------------------------------------------
    def _draft(self, ctx: PWaitContext, info, ne) -> tuple[ResourceIndex, set[int], set[int]]:
        """Index of the schedule after the row's strategy (m1, else m2, else m3) - light ledger version."""
        g = float(info.G)
        if info.m1_valid:
            added = [(info.or_id, info.surgeon_id, g, g + float(ne.expected_block_hr), float(ne.sigma), ne.case_id)]
            return _overlay_index(ctx.index, (), added)
        if ctx.ledger is None:
            ctx.ledger = _Ledger(ctx.schedule, ctx.t, ctx.t + self.pred._h_horizon + float(config.ROW_CASCADE_CUT_HR))
        removed, added = ctx.ledger.draft(
            info, ne, 1 if info.m2_valid else 2, self.pred.static, ctx.public_breakdowns
        )
        return _overlay_index(ctx.index, removed, added)

    def _draft_reference(self, ctx: PWaitContext, info, ne) -> tuple[ResourceIndex, set[int], set[int]]:
        """Same as ``_draft`` through a full schedule copy and ``transitions.apply_action`` (tests only)."""
        if info.m1_valid:
            g = float(info.G)
            added = [(info.or_id, info.surgeon_id, g, g + float(ne.expected_block_hr), float(ne.sigma), ne.case_id)]
            return _overlay_index(ctx.index, (), added)
        strategy = 1 if info.m2_valid else 2
        clone = ScheduleState()
        clone.cases = {
            cid: (copy.copy(c) if c.status == CaseStatus.PENDING and c.case_type == CaseType.ELECTIVE else c)
            for cid, c in ctx.schedule.cases.items()
        }
        ne_c = copy.copy(ne)
        res = apply_action(clone, ne_c, info, strategy, self.pred.static, ctx.t, ctx.public_breakdowns)
        removed = []
        for c in res.cancelled:
            removed.append((c.or_id, c.surgeon_id, c.case_id))
        added = [(ne_c.or_id, ne_c.surgeon_id, ne_c.start_planned_hr, ne_c.end_planned_hr, float(ne_c.sigma), ne_c.case_id)]
        for cid in res.moved:
            c = clone.cases[cid]
            if c.status == CaseStatus.CANCELLED:
                removed.append((c.or_id, c.surgeon_id, c.case_id))
            else:
                added.append((c.or_id, c.surgeon_id, c.start_planned_hr, c.end_planned_hr, float(c.sigma), c.case_id))
        return _overlay_index(ctx.index, removed, added)

    # ------------------------------------------------------------------
    def _fit_and_lag(self, ctx: PWaitContext, info, ne, sc: float) -> tuple[float, float]:
        r, h, g = int(info.or_id), int(info.surgeon_id), float(info.G)
        ws = ctx.spot_windows.get((r, h), [])
        w_idx = -1
        for i, w in enumerate(ws):
            if w.a_plan <= g + EPS and g <= w.f_max + EPS and (w_idx < 0 or w.a_plan >= ws[w_idx].a_plan):
                w_idx = i
        if w_idx >= 0:
            a = ctx.spot_a[(r, h)][w_idx]
            x = np.maximum(g, a)
            lag = float(np.mean(a) - ws[w_idx].a_plan) if ws[w_idx].n_ahead > 0 else 0.0
        else:
            x = np.asarray([g])
            lag = 0.0
        nxt = self._next_start_after(ctx, info)
        if nxt is None:
            return 1.0, lag
        usable = nxt - x - sc
        mu, sig = float(ne.mu), max(float(ne.sigma), 1e-6)
        phi = np.zeros_like(usable)
        ok = usable > EPS
        phi[ok] = ndtr((np.log(usable[ok]) - mu) / sig)
        return float(np.mean(phi)), lag

    # ------------------------------------------------------------------
    def _prepare(self, ctx: PWaitContext) -> None:
        if ctx.spot_pos:
            return
        for i, sp in enumerate(ctx.spots):
            ctx.spot_pos[sp] = i
            ctx.spots_by_or.setdefault(sp[0], []).append(sp)
            ctx.spots_by_sg.setdefault(sp[1], []).append(sp)
        # GP memo seeded with the predictions of the current windows (same model, same features)
        ws = [w for sp in ctx.spots for w in ctx.spot_windows.get(sp, ())]
        ms = [x for sp in ctx.spots for x in ctx.spot_m.get(sp, ())]
        sds = [x for sp in ctx.spots for x in ctx.spot_sdp.get(sp, ())]
        # delta-bank samples of every current window, one batched call, packed per spot
        sd_arr = np.asarray(sds, dtype=np.float64)
        a_all = sample_window_starts(ws, np.asarray(ms, dtype=np.float64), sd_arr, ctx.t, self.bank,
                                     deterministic=self.pred.deterministic_gp)
        pos = 0
        for sp in ctx.spots:
            n = len(ctx.spot_windows.get(sp, ()))
            key = self._base_key(ctx, sp)
            if key not in ctx.spot_cache:
                ctx.spot_cache[key] = _pack(ctx.spot_windows.get(sp, []), sd_arr[pos:pos + n],
                                            a_all[pos:pos + n].reshape(n, self.bank.n_outer))
            pos += n
        ahead = [i for i, w in enumerate(ws) if w.n_ahead > 0]
        if ahead and not self.pred.deterministic_gp:
            X = build_spot_feature_matrix([ws[i] for i in ahead], ctx.t)
            for row, i in zip(map(tuple, X.tolist()), ahead):
                ctx.gp_memo.setdefault(row, (ms[i], sds[i]))

    def _base_key(self, ctx: PWaitContext, sp: Spot) -> tuple:
        r, h = sp
        hz = ctx.t + self.pred._h_horizon
        so = ctx.base_sig_or.get(r)
        if so is None:
            so = ctx.base_sig_or[r] = _horizon_sig(ctx.index.by_or, ctx.index._starts_or, r, hz)
        sg = ctx.base_sig_sg.get(h)
        if sg is None:
            sg = ctx.base_sig_sg[h] = _horizon_sig(ctx.index.by_surgeon, ctx.index._starts_surgeon, h, hz)
        return (sp, so, sg)

    def _base_spot(self, ctx: PWaitContext, sp: Spot) -> np.ndarray:
        key = self._base_key(ctx, sp)
        d = ctx.spot_cache.get(key)
        if d is None:
            ws = ctx.spot_windows.get(sp, [])
            sdp = ctx.spot_sdp.get(sp, np.zeros(0))
            a = sample_window_starts(ws, ctx.spot_m.get(sp, np.zeros(0)), sdp, ctx.t, self.bank,
                                     deterministic=self.pred.deterministic_gp)
            d = _pack(ws, sdp, a.reshape(len(ws), self.bank.n_outer))
            ctx.spot_cache[key] = d
        return d

    def _spec_base(self, ctx: PWaitContext, s: int):
        got = ctx.spec_base.get(s)
        if got is None:
            parts, seg, pos = [], {}, 0
            for sp in self.spec_spots[s]:
                d = self._base_spot(ctx, sp)
                seg[sp] = (pos, pos + len(d))
                pos += len(d)
                if len(d):
                    parts.append(d)
            arr = np.concatenate(parts) if parts else np.zeros((0, _N_META + self.bank.n_outer))
            got = (arr, seg)
            ctx.spec_base[s] = got
        return got

    def _simulate(self, ctx: PWaitContext, s: int, packed: np.ndarray, res_ints, pending) -> tuple[float, float]:
        prm = self.pred.spec_params[s]
        pend = ctx.pend_arrays.get(s)
        if pend is None:
            pend = _extract_pending_arrays(pending, s, self.pred.ne_params, prm.setup_cleanup, prm.d_bar_s, True, False)
            ctx.pend_arrays[s] = (pend, any(int(x.specialty) == s for x in pending))
            pend = ctx.pend_arrays[s]
        (pend_is_s, pend_res, pend_mu, pend_sig), has_pending_s = pend
        if prm.lam_s <= 0.0 and not has_pending_s:
            return 0.0, 0.0
        bank = self.bank
        bs9, be9, bs21, be21 = res_ints
        p_outer, ew_outer, _ov = _nb_sim_outer_loop(
            packed[:, 0].astype(np.int32), packed[:, 1].astype(np.int32), packed[:, 2].astype(np.int32),
            np.ascontiguousarray(packed[:, 3]), np.ascontiguousarray(packed[:, 4]),
            np.ascontiguousarray(packed[:, _N_META:]),
            bank.E_s[s], bank.N_s[s], bank.E_o, bank.U_o, bank.N_o, bank.N_q,
            pend_is_s, pend_res, pend_mu, pend_sig,
            bs9, be9, bs21, be21,
            prm.other_cdf, prm.other_mu, prm.other_sigma,
            float(ctx.t), float(self.pred._h_horizon), float(prm.lam_s), float(prm.d_bar_s),
            float(prm.mu_s), float(prm.sigma_s), float(prm.setup_cleanup),
            float(prm.lam_other), float(getattr(config, "SIM_RESERVE_TOL_HR", 0.0)),
            int(bank.max_surgeon), -1,
            True, False, True, True, True, False,
        )
        return float(np.mean(p_outer)), float(np.mean(ew_outer)) * 60.0

    def _delta(self, ctx: PWaitContext, draft: ResourceIndex, ao: set[int], asg: set[int], pending) -> tuple[float, float]:
        self._prepare(ctx)
        hz = ctx.t + self.pred._h_horizon
        or_sig = {r: _horizon_sig(draft.by_or, draft._starts_or, r, hz) for r in ao}
        sg_sig = {h: _horizon_sig(draft.by_surgeon, draft._starts_surgeon, h, hz) for h in asg}
        for r in ao:
            if r not in ctx.base_sig_or:
                ctx.base_sig_or[r] = _horizon_sig(ctx.index.by_or, ctx.index._starts_or, r, hz)
        for h in asg:
            if h not in ctx.base_sig_sg:
                ctx.base_sig_sg[h] = _horizon_sig(ctx.index.by_surgeon, ctx.index._starts_surgeon, h, hz)
        ao_eff = {r for r in ao if or_sig[r] != ctx.base_sig_or[r]}
        asg_eff = {h for h in asg if sg_sig[h] != ctx.base_sig_sg[h]}
        cand: set[Spot] = set()
        for r in ao_eff:
            cand.update(ctx.spots_by_or.get(r, ()))
        for h in asg_eff:
            cand.update(ctx.spots_by_sg.get(h, ()))

        reserve_changed = False
        res_ints, res_key = ctx.res_ints, None
        if ao & set(config.RESERVED_ORS):
            ri = _extract_reserve_plan_intervals(draft, ctx.by_day, ctx.t, self.pred._h_horizon)
            if not all(np.array_equal(x, y) for x, y in zip(ri, ctx.res_ints)):
                reserve_changed = True
                res_ints = ri
                res_key = tuple(tuple(np.round(x, 9).tolist()) for x in ri)
        if not cand and not reserve_changed:
            return 0.0, 0.0

        changed = sorted(cand, key=ctx.spot_pos.__getitem__)
        running_ids, ov_or, ov_sg = ctx.running
        spot_key: dict[Spot, tuple] = {}
        todo: list[tuple[tuple, list[Window]]] = []
        for r, h in changed:
            key = ((r, h), or_sig[r] if r in ao_eff else ctx.base_sig_or.setdefault(
                       r, _horizon_sig(ctx.index.by_or, ctx.index._starts_or, r, hz)),
                   sg_sig[h] if h in asg_eff else ctx.base_sig_sg.setdefault(
                       h, _horizon_sig(ctx.index.by_surgeon, ctx.index._starts_surgeon, h, hz)))
            spot_key[(r, h)] = key
            if key in ctx.spot_cache:
                continue
            ws = enumerate_windows(
                draft, r, h, ctx.t, self.pred._h_horizon, self.pred.static, ctx.by_day,
                _tbl=self.pred.tbl, _running_ids=running_ids, _overdue_or=ov_or, _overdue_sg=ov_sg,
            )
            todo.append((key, ws))
        if todo:
            all_new = [w for _k, ws in todo for w in ws]
            m_all = np.zeros(len(all_new), dtype=np.float64)
            sdp_all = np.zeros(len(all_new), dtype=np.float64)
            if not self.pred.deterministic_gp:
                ahead = [i for i, w in enumerate(all_new) if w.n_ahead > 0]
                if ahead:
                    X = build_spot_feature_matrix([all_new[i] for i in ahead], ctx.t)
                    rows = list(map(tuple, X.tolist()))
                    miss = [k for k, row in enumerate(rows) if row not in ctx.gp_memo]
                    if miss:
                        m_a, _sd, sdp_a = self.pred.gp_spot.predict_spot(X[miss], deduplicate=True)
                        for k, mm, ss in zip(miss, m_a, sdp_a):
                            ctx.gp_memo[rows[k]] = (float(mm), float(ss))
                    for k, i in enumerate(ahead):
                        m_all[i], sdp_all[i] = ctx.gp_memo[rows[k]]
            a_new = sample_window_starts(all_new, m_all, sdp_all, ctx.t, self.bank,
                                         deterministic=self.pred.deterministic_gp)
            pos = 0
            for key, ws in todo:
                n = len(ws)
                ctx.spot_cache[key] = _pack(ws, sdp_all[pos:pos + n], a_new[pos:pos + n].reshape(n, self.bank.n_outer))
                pos += n

        if reserve_changed:
            specs = set(ctx.active_specs)
        else:
            active = set(ctx.active_specs)
            specs = {s for sp in changed for s in self.spot_specs.get(sp, ()) if s in active}

        d_p = 0.0
        d_ew = 0.0
        for s in sorted(specs):
            base_arr, seg = self._spec_base(ctx, s)
            k0 = (s, (), None)
            got0 = ctx.sim_cache.get(k0)
            if got0 is None:
                got0 = self._simulate(ctx, s, base_arr, ctx.res_ints, pending)
                ctx.sim_cache[k0] = got0
            pos_s = self.spec_pos[s]
            mine = sorted((pos_s[sp], sp) for sp in changed if sp in pos_s)
            ck = tuple(spot_key[sp] for _i, sp in mine)
            k1 = (s, ck, res_key)
            got1 = ctx.sim_cache.get(k1)
            if got1 is None:
                pieces, cur = [], 0
                for _i, sp in mine:
                    lo, hi = seg[sp]
                    if lo > cur:
                        pieces.append(base_arr[cur:lo])
                    new = ctx.spot_cache[spot_key[sp]]
                    if len(new):
                        pieces.append(new)
                    cur = hi
                if cur < len(base_arr):
                    pieces.append(base_arr[cur:])
                arr = np.concatenate(pieces) if pieces else base_arr[:0]
                got1 = self._simulate(ctx, s, arr, res_ints, pending)
                ctx.sim_cache[k1] = got1
            d_p += got1[0] - got0[0]
            d_ew += got1[1] - got0[1]
        return d_p, d_ew
