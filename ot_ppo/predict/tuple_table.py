"""Full (OR, surgeon) tuple table per specialty and the tau_s / P_het summaries (spec 4.1-4.2, 4.1b, 4.4).

Everything here uses only public information (expected times, published breakdowns).
No actual durations, no scenario object: see ``tau_actual.py`` for the offline label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ot_ppo import config
from ot_ppo.env.or_hours import ne_or_start_rule
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.predict.resource_index import ResourceIndex, fast_find_G, get_static_tables

EPS = 1e-9
LOOKAHEAD = config.LOOKAHEAD_HR


def p_het(lam: float, tau: float) -> float:
    """Spec 4.2: P_het = 1 - exp(-lambda * tau)  (lambda in cases/hour, tau in hours)."""
    return 1.0 - math.exp(-lam * tau)


def p_het_two(lam: float, tau2: float) -> float:
    """P(>= 2 arrivals before two disjoint tuples exist) = 1 - e^{-x}(1 + x), x = lambda * tau2."""
    x = lam * tau2
    return 1.0 - math.exp(-x) * (1.0 + x)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def p_fit(gap_after: float, mu: float, sigma: float, setup_cleanup: float) -> float:
    """Probability that a NE case (lognormal mu, sigma) fits into ``gap_after`` (spec 4.1b)."""
    if gap_after >= LOOKAHEAD - EPS:  # no next case at all
        return 1.0
    usable = gap_after - setup_cleanup
    if usable <= EPS:
        return 0.0
    return _phi((math.log(usable) - mu) / max(sigma, 1e-6))


@dataclass
class SpecialtyTable:
    specialty: int
    lam: float
    d_bar: float
    mu: float
    sigma: float
    or_ids: np.ndarray
    surgeon_ids: np.ndarray
    G: np.ndarray          # earliest start of the virtual NE case on each tuple
    setup_cleanup: float = 0.25                                # virtual setup + cleanup (hours)
    G_or: dict[int, float] = field(default_factory=dict)       # single-resource G (OR only)
    G_surgeon: dict[int, float] = field(default_factory=dict)  # single-resource G (surgeon only)


@dataclass
class SpecialtySummary:
    specialty: int
    lam: float
    d_bar: float
    tau_plan: float = 0.0
    tau_room: float = 0.0
    tau_surg: float = 0.0
    p1: float = 0.0          # P_het of the earliest tuple
    p_safe: float = 0.0      # P_het of the earliest tuple with P_fit >= FIT_THRESHOLD
    tau_safe: float = 0.0
    p2: float = 0.0          # P(>= 2 arrivals before two disjoint tuples)
    tau2: float = 0.0
    n_disjoint_1h: int = 0
    # public features for the GP
    best_or: int = -1
    best_surgeon: int = -1
    sigma_ahead: float = 0.0
    hour: float = 0.0
    sunday: float = 0.0


def virtual_duration(spec_params: dict, ne_params) -> float:
    """d_bar_s = setup + exp(mu + sigma^2/2) + cleanup (spec 4.1 step 1)."""
    return ne_params.virtual_setup_hr + float(spec_params["expected_hr"]) + ne_params.virtual_cleanup_hr


def build_specialty_table(
    specialty: int,
    t: float,
    index: ResourceIndex,
    static: StaticParams,
    ne_params,
    breakdowns_by_day: dict[int, set[int]],
) -> SpecialtyTable | None:
    """All valid tuples of ``specialty`` with the earliest feasible start of a virtual NE case at ``t``."""
    params = ne_params.surgery_duration["by_specialty"].get(str(specialty))
    if params is None or specialty - 1 >= len(ne_params.lambda_s_per_hr):
        return None
    lam = float(ne_params.lambda_s_per_hr[specialty - 1])
    if lam <= 0.0:
        return None
    d_bar = virtual_duration(params, ne_params)
    tbl = get_static_tables(static)
    or_list = tbl.spec_ors[specialty]
    surgeons = tbl.spec_surgeons[specialty]

    # Single-resource G first: it is a valid lower bound for every tuple using that resource.
    g_or = {r: fast_find_G(index, r, None, t, d_bar, static, breakdowns_by_day, _tbl=tbl) for r in or_list}
    g_sg = {h: fast_find_G(index, None, h, t, d_bar, static, breakdowns_by_day, _tbl=tbl) for h in surgeons}

    ors, sgs, gs = [], [], []
    valid_sgs = [(h, g_sg[h]) for h in surgeons if g_sg[h] is not None]
    morn_tbl = tbl.morn
    aft_tbl = tbl.aft
    se_or_map = index._se_or
    se_sg_map = index._se_sg
    limit = t + LOOKAHEAD
    on_call = config.ON_CALL_OUTSIDE_REGULAR

    for r in or_list:
        gr = g_or[r]
        if gr is None:
            continue
        or_se = se_or_map.get(r, ())
        for h, gh in valid_sgs:
            if abs(gr - gh) <= EPS:
                # Exact lower bound already verified for both r alone and h alone.
                ors.append(r)
                sgs.append(h)
                gs.append(gr)
                continue
            g = gr if gr >= gh else gh
            # Quick check: does g already satisfy both resources without looping in fast_find_G?
            ok = False
            if g <= limit + EPS and ne_or_start_rule(r, g, d_bar, index.or_days) == g:
                day = int(g // 24.0)
                dow = day % 7
                tau = g - 24.0 * day
                if r not in breakdowns_by_day.get(day, ()):
                    shift_ok = True
                    if tau < 5.0:
                        shift_ok = morn_tbl[dow][h]
                    elif tau < 10.0:
                        shift_ok = aft_tbl[dow][h]
                    elif not on_call:
                        shift_ok = False
                    if shift_ok:
                        lim_s = g + d_bar - EPS
                        g_thr = g + EPS
                        conflict = False
                        if g > gr + EPS:
                            for start, end in or_se:
                                if start >= lim_s:
                                    break
                                if g_thr <= end:
                                    conflict = True
                                    break
                        if not conflict and g > gh + EPS:
                            for start, end in se_sg_map.get(h, ()):
                                if start >= lim_s:
                                    break
                                if g_thr <= end:
                                    conflict = True
                                    break
                        if not conflict:
                            ok = True
            if not ok:
                g = fast_find_G(
                    index, r, h, t, d_bar, static, breakdowns_by_day,
                    g_start=g, _tbl=tbl,
                )
            if g is not None:
                ors.append(r)
                sgs.append(h)
                gs.append(g)
    return SpecialtyTable(
        specialty=specialty, lam=lam, d_bar=d_bar,
        mu=float(params["mu"]), sigma=float(params["sigma"]),
        setup_cleanup=ne_params.virtual_setup_hr + ne_params.virtual_cleanup_hr,
        or_ids=np.asarray(ors, dtype=np.int32),
        surgeon_ids=np.asarray(sgs, dtype=np.int32),
        G=np.asarray(gs, dtype=np.float64),
        G_or={r: g for r, g in g_or.items() if g is not None},
        G_surgeon={h: g for h, g in g_sg.items() if g is not None},
    )


def _gap_after(index: ResourceIndex, r: int, h: int, g: float, d_bar: float) -> float:
    nxt = index.next_start(r, h, g + d_bar - EPS)
    return LOOKAHEAD if nxt is None else max(0.0, nxt - g)


def summarize(
    table: SpecialtyTable,
    t: float,
    index: ResourceIndex,
    fit_threshold: float = config.FIT_THRESHOLD,
) -> SpecialtySummary:
    """Spec 4.1 / 4.1b: tau_s (plan), tau_room, tau_surg, P_het1, P_het safe, P_het2, #disjoint tuples."""
    s = SpecialtySummary(specialty=table.specialty, lam=table.lam, d_bar=table.d_bar)
    day = int(t // 24)
    s.hour = t - 24.0 * day
    s.sunday = 1.0 if day % 7 == 6 else 0.0
    s.tau_room = min((g - t for g in table.G_or.values()), default=LOOKAHEAD)
    s.tau_surg = min((g - t for g in table.G_surgeon.values()), default=LOOKAHEAD)
    if len(table.G) == 0:
        s.tau_plan = s.tau_safe = s.tau2 = LOOKAHEAD
        s.p1 = s.p_safe = p_het(table.lam, LOOKAHEAD)
        s.p2 = p_het_two(table.lam, LOOKAHEAD)
        return s

    order = np.argsort(table.G, kind="stable")
    order_l = order.tolist()
    g_sorted = table.G[order]
    best = order_l[0]
    s.best_or, s.best_surgeon = int(table.or_ids[best]), int(table.surgeon_ids[best])
    s.tau_plan = float(g_sorted[0] - t)
    s.p1 = p_het(table.lam, s.tau_plan)

    # P_het "safe": earliest tuple whose NE case fits the gap before the next baseline case.
    s.tau_safe = LOOKAHEAD
    or_list = table.or_ids.tolist()
    sg_list = table.surgeon_ids.tolist()
    g_list = table.G.tolist()
    for k in order_l:
        g = g_list[k]
        gap = _gap_after(index, or_list[k], sg_list[k], g, table.d_bar)
        if p_fit(gap, table.mu, table.sigma, table.setup_cleanup) >= fit_threshold:
            s.tau_safe = g - t
            break
    s.p_safe = p_het(table.lam, s.tau_safe)

    # Two disjoint tuples (no shared OR, no shared surgeon): earliest time the 2nd one is available.
    s.tau2 = LOOKAHEAD
    ors_sorted = [or_list[k] for k in order_l]
    sgs_sorted = [sg_list[k] for k in order_l]
    seen_pairs: list[tuple[int, int]] = [(ors_sorted[0], sgs_sorted[0])]
    for j in range(1, len(order_l)):
        rj, hj = ors_sorted[j], sgs_sorted[j]
        if any(ri != rj and hi != hj for ri, hi in seen_pairs):
            s.tau2 = float(g_sorted[j] - t)
            break
        seen_pairs.append((rj, hj))
    s.p2 = p_het_two(table.lam, s.tau2)

    # Greedy count of disjoint tuples available within the next hour.
    used_or, used_sg, count = set(), set(), 0
    g_lim = t + 1.0 + EPS
    for k in order_l:
        if g_list[k] > g_lim:
            break
        r, h = or_list[k], sg_list[k]
        if r in used_or or h in used_sg:
            continue
        used_or.add(r)
        used_sg.add(h)
        count += 1
    s.n_disjoint_1h = count

    # Public GP features of the best tuple.
    seen: set[str] = set()
    sigma_ahead = 0.0
    g_best = float(g_sorted[0])
    for start, end, sigma, cid in index.entries(s.best_or, s.best_surgeon):
        if cid in seen or cid == "__virtual__":
            continue
        seen.add(cid)
        if end > t + EPS and start < g_best - EPS:
            sigma_ahead += sigma
    s.sigma_ahead = float(sigma_ahead)
    return s


def delta_p_het_list(
    tables: dict[int, SpecialtyTable],
    index: ResourceIndex,
    t: float,
    static: StaticParams,
    breakdowns_by_day: dict[int, set[int]],
    candidates: list[tuple[int, int, float, float]],
) -> list[float]:
    """Same as ``delta_p_het`` but returns a list aligned 1-to-1 with ``candidates`` (supports multiple G per (r, h))."""
    out: list[float] = []
    tbl = get_static_tables(static)
    prep = []
    for s, tb in tables.items():
        if len(tb.G) == 0:
            continue
        gmin = float(tb.G.min())
        or_l = tb.or_ids.tolist()
        sg_l = tb.surgeon_ids.tolist()
        g_l = tb.G.tolist()
        best_pairs = tuple(
            (or_l[i], sg_l[i]) for i, g_val in enumerate(g_l) if g_val <= gmin + EPS
        )
        best_ors = frozenset(bo for bo, _ in best_pairs)
        best_sgs = frozenset(bs for _, bs in best_pairs)
        prep.append((
            s, tb, gmin, best_pairs, best_ors, best_sgs,
            p_het(tb.lam, gmin - t), or_l, sg_l, g_l,
        ))

    lazy_idx: dict[int, tuple[dict[int, list[int]], dict[int, list[int]], list[int]]] = {}

    for r, h, g_c, c_c in candidates:
        delta = 0.0
        extra = None
        for (s, tb, gmin, best_pairs, best_ors, best_sgs, p_before, or_l, sg_l, g_l) in prep:
            # Fast O(1) skip: interval must overlap [g_c, c_c) and (r or h) must touch at least one best pair
            if gmin >= c_c - EPS or gmin + tb.d_bar <= g_c + EPS:
                continue
            if r not in best_ors and h not in best_sgs:
                continue
            hit_all = True
            for bo, bs in best_pairs:
                if bo != r and bs != h:
                    hit_all = False
                    break
            if not hit_all:
                continue

            # Lazily build per-OR/surgeon index and sorted order only for specialties actually hit
            cached = lazy_idx.get(s)
            if cached is None:
                by_or_k: dict[int, list[int]] = {}
                by_sg_k: dict[int, list[int]] = {}
                for k, (rk, hk) in enumerate(zip(or_l, sg_l)):
                    by_or_k.setdefault(rk, []).append(k)
                    by_sg_k.setdefault(hk, []).append(k)
                order_l = np.argsort(tb.G, kind="stable").tolist()
                cached = (by_or_k, by_sg_k, order_l)
                lazy_idx[s] = cached
            by_or_k, by_sg_k, order_l = cached

            d_bar = tb.d_bar
            touch_ks = set(by_or_k.get(r, ()))
            touch_ks.update(by_sg_k.get(h, ()))
            affected_ks = [
                k for k in touch_ks
                if g_l[k] < c_c - EPS and g_l[k] + d_bar > g_c + EPS
            ]
            affected_set = set(affected_ks)
            new_min = None
            for k in order_l:
                if k not in affected_set:
                    new_min = g_l[k]
                    break
            if extra is None:
                extra = index.with_extra(r, h, g_c, c_c)
            for k in affected_ks:
                g_new = fast_find_G(
                    extra, or_l[k], sg_l[k], t, d_bar, static,
                    breakdowns_by_day, g_start=g_l[k], _tbl=tbl,
                )
                if g_new is not None and (new_min is None or g_new < new_min):
                    new_min = g_new
            tau_new = LOOKAHEAD if new_min is None else new_min - t
            delta += p_het(tb.lam, tau_new) - p_before
        out.append(delta)
    return out


def delta_p_het(
    tables: dict[int, SpecialtyTable],
    index: ResourceIndex,
    t: float,
    static: StaticParams,
    breakdowns_by_day: dict[int, set[int]],
    candidates: list[tuple[int, int, float, float]],
) -> dict[tuple[int, int], float]:
    """Spec 4.4: sum over specialties of P_after - P_before if the current NE case is placed on (r, h).

    Uses the plan P_het of the earliest tuple (no GP). Only specialties whose *every* earliest
    tuple is hit by the inserted case [G, C) can change; for those only the tuples that touch
    OR r or surgeon h and overlap [G, C) are searched again.
    """
    vals = delta_p_het_list(tables, index, t, static, breakdowns_by_day, candidates)
    return {(r, h): d for (r, h, _g, _c), d in zip(candidates, vals)}
