"""One-step counterfactuals for PlanOREnv. No writes to a real schedule."""
import copy
from dataclasses import replace
import hashlib
import json
import math
from functools import lru_cache

import numpy as np
from scipy.special import ndtri_exp, log_ndtr

from ot_ppo import config
from ot_ppo.env.schedule_state import WeekCase, CaseType, CaseStatus, ScheduleState
from ot_ppo.env.plan_options import arrival_of
from ot_ppo.env.plan_des import PlanDES
from ot_ppo.inputs.ne_runtime import load_ne_runtime
from ot_ppo.scenario.monte_carlo import draw_closed_ors


def seed_for(*keys):
    # Only stable labels, never a future event list, actual duration or hidden bank seed.
    data = json.dumps(keys, separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'little')


@lru_cache(maxsize=1)
def breakdown_rate():
    path = config.NE_PARAMS_FILE.parent / 'input_model' / 'breakdown_params.json'
    return float(json.loads(path.read_text(encoding='utf8'))['p'])


def sample_block(c, now, rng):
    # A running block must survive setup + surgery + cleanup up to now.
    fixed = c.setup_hr + c.cleanup_hr
    elapsed = now - c.start_actual_hr if c.status == CaseStatus.RUNNING else 0.
    lower = elapsed - fixed
    if c.sigma == 0:
        duration = math.exp(c.mu)
        if duration <= lower:
            raise ValueError('Impossible deterministic running duration')
    elif lower <= 0:
        duration = rng.lognormal(c.mu, c.sigma)
    else:
        z = (math.log(lower) - c.mu) / c.sigma
        log_survival = log_ndtr(-z) + math.log1p(-rng.random())
        duration = math.exp(c.mu - c.sigma * ndtri_exp(log_survival))
    return max(fixed + duration, elapsed + 1.e-7)


def new_arrivals(t, end, rng):
    """Independent Poisson increments, same laws as generate_ne_week, on (t,end)."""
    for spec, params in sorted(load_ne_runtime()['specialties'].items()):
        count = rng.poisson(params['lam'] * max(end - t, 0.))
        for j, at in enumerate(sorted(rng.uniform(t, end, count))):
            if at <= t or at >= end:
                continue
            setup, clean = np.round(rng.uniform(0, .25, 2), 2)
            expected = float(setup + params['expected'] + clean)
            actual = float(setup + rng.lognormal(params['mu'], params['sigma']) + clean)
            yield WeekCase(f'RX_FUTURE_{spec}_{j}', CaseType.NON_ELECTIVE, int(spec), -1, -1,
                           float(at), float(at), float(at + expected), float(at),
                           expected, actual, params['mu'], params['sigma'], float(setup),
                           float(clean), orig_arrival_abs_hr=float(at))


def clone(env, *, for_future=False, for_branch=False):
    # Fast structural clone of PlanOREnv / ReactiveEnv: avoids slow copy.deepcopy of
    # immutable spaces, static tables, PlanContext internals, and completed cases while
    # preserving 100% isolation of all mutable episode state.
    p = env.predictor
    if p is not None and (p.log_enabled or p.mode != 'pwait' or p.row_engine is not None):
        raise ValueError('Use pwait with logging and row GP off')
    _copy = copy.copy
    e = _copy(env)
    e.provider = None
    e._predict_result = None
    e._skip_terminal_obs = False
    if p is not None:
        proxy = _copy(p)
        proxy.last_timing_ms = {}
        proxy.log_rows = []
        e.predictor = proxy

    old_sched = env.schedule
    new_sched = ScheduleState()
    new_sched.legacy_reserves = old_sched.legacy_reserves
    new_sched.or_days = dict(old_sched.or_days)
    case_map = {}
    new_cases = {}
    skip_done = for_future or for_branch
    for cid, c in old_sched.cases.items():
        if skip_done and (c.status == CaseStatus.COMPLETED or c.status == CaseStatus.CANCELLED):
            new_cases[cid] = c
            case_map[id(c)] = c
        else:
            cc = _copy(c)
            if cc.cancel_detail is not None:
                cc.cancel_detail = dict(cc.cancel_detail)
            new_cases[cid] = cc
            case_map[id(c)] = cc
    new_sched.cases = new_cases
    e.schedule = new_sched

    def _dup_case(c):
        if c is None:
            return None
        hit = case_map.get(id(c))
        if hit is not None:
            return hit
        cc = _copy(c)
        if cc.cancel_detail is not None:
            cc.cancel_detail = dict(cc.cancel_detail)
        case_map[id(c)] = cc
        return cc

    e.pending_queue = [_dup_case(c) for c in env.pending_queue]
    e.capacity_waiting = [_dup_case(c) for c in env.capacity_waiting]
    e.current_ne = _dup_case(env.current_ne)
    e.orig = env.orig if for_branch else {cid: _copy(c) for cid, c in env.orig.items()}
    e.public_breakdowns = set(env.public_breakdowns)
    e._breakdown_day_done = set(env._breakdown_day_done)
    e.list_ne = set(env.list_ne)
    e.list_br = set(env.list_br)
    e.list_c = set(env.list_c)
    e.c_log = dict(env.c_log) if env.c_log else {}
    e.capacity_shortfalls = [dict(x) for x in env.capacity_shortfalls] if env.capacity_shortfalls else []
    e.actual_history = dict(env.actual_history) if env.actual_history else {}
    e._carry = list(env._carry)
    e._rejected = set(env._rejected) if env._rejected else set()
    e.ne_moved = dict(env.ne_moved) if env.ne_moved else {}
    e.k_counts = list(env.k_counts)
    e.current_plans = list(env.current_plans)

    if env._ctx is not None:
        ctx = _copy(env._ctx)
        ctx.schedule = new_sched
        ctx.orig = e.orig
        ctx.public = e.public_breakdowns
        e._ctx = ctx

    old_des = env.des
    if for_future or old_des is None:
        e.des = None
    else:
        des = _copy(old_des)
        des.schedule = new_sched
        des.public_breakdowns = e._public_on
        des.heap = list(old_des.heap)
        des.ne_events = list(old_des.ne_events)
        des.running = {cid: _dup_case(c) for cid, c in old_des.running.items()}
        des._pending_ne = set(old_des._pending_ne)
        des.late_ne = [_dup_case(c) for c in old_des.late_ne]
        e.des = des
    return e


def future(env, key):
    e = clone(env, for_future=True)
    t, end = e.t_now, e.t0 + 168.
    rng_ne, rng_bd, rng_d = [np.random.default_rng(x) for x in
                             np.random.SeedSequence(key).spawn(3)]
    # Keep known queue entries, including already announced breakdown cases.
    known = [c for c in e.pending_queue
             if c.case_type == CaseType.BREAKDOWN_NE or arrival_of(c) <= t]
    # Retry times chosen by _wait_for_next_event depend on hidden arrivals
    # and completion times. Restore any such capacity_waiting cases as well.
    known += [c for c in e.capacity_waiting if getattr(c,'rx_retry',None)=='event']
    e.capacity_waiting = [c for c in e.capacity_waiting if getattr(c,'rx_retry',None)!='event']
    cases = list(e.schedule.cases.values()) + known + e.capacity_waiting + [e.current_ne]
    for c in sorted(cases, key=lambda item: item.case_id):
        if c.status in (CaseStatus.PENDING, CaseStatus.RUNNING):
            c.actual_block_hr = sample_block(c, t, rng_d)
            c.end_actual_hr = (c.start_actual_hr + c.actual_block_hr
                               if c.status == CaseStatus.RUNNING else None)
    for cid, orig in e.orig.items():
        orig.actual_block_hr = e.schedule.cases[cid].actual_block_hr if cid in e.schedule.cases else orig.expected_block_hr
    bd = [(d, r) for d, r in e.scenario.breakdowns if d in e._breakdown_day_done]
    for d in range(int(e.t0 // 24), int(e.t0 // 24) + 7):
        if d not in e._breakdown_day_done:
            bd.extend((d, r) for r in draw_closed_ors(rng_bd, breakdown_rate()))
    e.scenario = replace(e.scenario, ne_events=(), elective_actual_block_hr={},
                         breakdowns=tuple(bd), seed_entropy='simulated')
    e.schedule.or_days = {d:v for d,v in e.schedule.or_days.items() if d in e._breakdown_day_done}
    # Rebuild pending starts as well: some may have been requeued at a hidden end.
    e.des = PlanDES(e.schedule, (), t).bind(e.static, e._public_on)
    for c in e.schedule.cases.values():
        if c.status == CaseStatus.RUNNING:
            e.des.running[c.case_id] = c
            e.des.push_completion(c)
    incoming = list(new_arrivals(t, end, rng_ne))
    # A no-plan retry in PlanOREnv may have been keyed to an unrevealed
    # completion/arrival. Recompute its wake-up using this simulated future.
    retry_ids = {c.case_id for c in known if getattr(c,'rx_retry',None)=='event'}
    wake = [24. * (int(t // 24) + 1)] + [c.arrival_abs_hr for c in incoming]
    if e.des.next_completion() is not None:
        wake.append(e.des.next_completion())
    wake.extend(c.arrival_abs_hr for c in known if c.case_id not in retry_ids and c.arrival_abs_hr > t+1.e-6)
    for c in known:
        if c.case_id in retry_ids and c.arrival_abs_hr != t:
            c.arrival_abs_hr = min(wake)
    e.capacity_waiting.extend(c for c in known if c.arrival_abs_hr >= end)
    e.pending_queue = sorted([c for c in known if c.arrival_abs_hr < end] + incoming,
                             key=e._queue_key)
    e.list_ne = {c.case_id for c in e._waiting_ne() if c.case_type == CaseType.NON_ELECTIVE}
    e._u_dec = e._u_components()
    return e
