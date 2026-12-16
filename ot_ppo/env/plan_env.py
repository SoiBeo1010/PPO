"""Weekly environment with action (r, h, m, k): PPO picks one complete schedule (env/plan_options.py).

Differences with ``WeekOREnv`` (kept unchanged for the previous version):
- One row and one action per plan: the new NE, the placed NE that k1 moves and every elective get their slot at once.
- U = OT + 2 * (NE wait + sum lambda_i * days moved). The wait ends at the start of surgery (slot start + set-up).
- An NE that finds an immediately free reserve OR is still placed by the V9 rule; one valid plan is applied directly;
  no plan keeps the NE in the queue until the next event, its original arrival unchanged.
- Cases that finish early let placed NE start earlier on the same OR and surgeon (env/plan_des.py).
"""

from __future__ import annotations

import copy
import math

import numpy as np
from gymnasium import spaces

from ot_ppo import config
from ot_ppo.env.breakdowns import breakdowns_at
from ot_ppo.env.observation import build_disruption
from ot_ppo.env.plan_des import PlanDES
from ot_ppo.env.plan_options import (
    Plan, PlanContext, apply_plan, arrival_of, check_plan, day_of, generate_plans, move_penalty,
)
from ot_ppo.env.schedule_state import CaseStatus, CaseType, WeekCase
from ot_ppo.env.tuple_search import TupleInfo, enumerate_tuple_info
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.deadlines import fill_missing_deadlines

PLAN_FEATURES = (
    "slot_start", "wait_new", "on_time", "dwait_old_ne", "n_ne_moved", "n_elective", "n_same_time", "n_same_day",
    "n_other_day", "d_days", "d_move_penalty", "n_room_changed", "n_surgeon_changed", "d_overtime", "d_cost",
    "reserve_or", "m1", "m2", "m3", "k1", "block_hr",
)
F_PLAN = len(PLAN_FEATURES)


class PlanOREnv(WeekOREnv):
    n_strategies = 1            # one action per row

    def __init__(self, loader, static, scenario_provider=None, seed: int = 42, predictor=None):
        super().__init__(loader, static, scenario_provider, seed, predictor)
        if getattr(predictor, "row_engine", None) is not None:
            raise ValueError("ROW_GP_FEATURES describes the V9 tuple and is not defined for complete plans")
        self.f_row = F_PLAN + (self.f_row - config.F_ROW)
        self.omega_max = config.MAX_PLANS
        self.observation_space = spaces.Dict({
            "rows": spaces.Box(-np.inf, np.inf, (self.omega_max, self.f_row), dtype=np.float32),
            "row_valid": spaces.Box(0, 1, (self.omega_max,), dtype=np.int8),
            "disruption": spaces.Box(-np.inf, np.inf, (self.d_dim,), dtype=np.float32),
            "action_mask": spaces.Box(0, 1, (self.omega_max,), dtype=np.int8),
            "guide": spaces.Box(0, 1, (self.omega_max,), dtype=np.int8),
        })
        self.action_space = spaces.Discrete(self.omega_max)

    # ---- episode ---------------------------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        scenario = (options or {}).get("scenario")
        if scenario is not None:
            fill_missing_deadlines(self.loader, scenario.instance_id)
        self.current_plans: list[Plan] = []
        self._ctx: PlanContext | None = None
        self._open_tuple = None
        self._rejected: set = set()
        self.ne_moved: dict[str, int] = {}
        self.k_counts = [0, 0]
        self.n_plans_total = self.n_decisions = self.n_truncated = self.n_check_failed = 0
        return super().reset(seed=seed, options=options)

    def _make_des(self) -> PlanDES:
        """Called by ``reset`` once the published electives are loaded and before anything moves."""
        self.orig = {c.case_id: copy.copy(c) for c in self.schedule.cases.values() if c.case_type == CaseType.ELECTIVE}
        bad = [cid for cid, c in self.orig.items() if not math.isfinite(c.days_left_start)]
        if bad:
            raise ValueError(f"{len(bad)} electives without a deadline, e.g. {bad[:3]}")
        first = int(self.t0 // 24)
        next_week = any(day_of(c) >= first + 7 for c in self.orig.values())
        self.last_day = first + 6 + (int(config.LOOKAHEAD_HR // 24) if next_week else 0)
        return PlanDES(self.schedule, (), self.t0 - 1e-6).bind(self.static, self._public_on)

    def _public_on(self, day: int) -> set[int]:
        return breakdowns_at(self.scenario, day) if day in self._breakdown_day_done else set()

    # ---- objective -------------------------------------------------------------------------------------------
    def _info(self) -> dict:
        info = super()._info()
        for field in ("R_CL", "n_cancel_m2", "n_cancel_m3", "n_replanned", "n_unplaced", "n_list_c"):
            del info[field]
        info["R_move_penalty"] = 0.0
        return info

    def _u_components(self) -> tuple[float, float, float]:
        """(OT, moved days, W) in minutes; the last two still without the weight 2."""
        wait = sum(max(0.0, self.t_now - arrival_of(c)) for c in {c.case_id: c for c in self._waiting_ne()}.values()
                   if c.case_id not in self.schedule.cases)
        for c in self.schedule.cases.values():
            if c.case_type != CaseType.ELECTIVE and c.status != CaseStatus.CANCELLED and c.or_id >= 0:
                start = c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr
                wait += max(0.0, start + c.setup_hr - arrival_of(c))
        return (self.schedule.overtime_ot_known(self.t0, self.t0 + 264, self.t_now) * 60.0,
                move_penalty(self.orig, self.schedule.cases)[0], wait * 60.0)

    @staticmethod
    def _u_total(comp) -> float:
        return comp[0] + config.W_REWARD_WEIGHT * (comp[1] + comp[2])

    # ---- decision --------------------------------------------------------------------------------------------
    def _handle_auto_or_forced(self, ne: WeekCase) -> None:
        self.current_plans, self._ctx, self._open_tuple = [], None, None
        allowed = self._reserve_candidates() if ne.reserved_only else None
        infos, _ = enumerate_tuple_info(
            ne.specialty, self.t_now, ne.expected_block_hr, ne.arrival_abs_hr, self.schedule, self.static,
            self.public_breakdowns, True, allowed_ors=allowed,
        )
        # V9 rules for a broken reserve OR: wait for the temporary OR, or keep an uncovered specialty in the queue
        day = int(self.t_now // 24)
        plan = self.schedule.or_days.get(day)
        if plan is not None:
            earliest = min((i.G for i in infos), default=math.inf)
            if self.t_now < plan.activation <= earliest:
                self._queue_ne_until(ne, plan.activation)
                self._process_next_arrival()
                return
            active = list(self._reserve_candidates())
            if not ne.reserved_only and day % 7 != 6 and self.t_now < 24 * day + config.T_CLOSE:
                active.extend(range(1, 22))
            if not any(r not in plan.broken and self._equipped(ne.specialty, r) for r in active):
                self._record_capacity_shortfall(ne, retry=True)
                self._process_next_arrival()
                return
        # V9 branch kept: a reserve OR and a surgeon are free right now
        free = [i for i in infos if i.is_reserve and abs(i.G - self.t_now) <= 1e-9 and not i.overlap]
        if free:
            i = min(free, key=lambda i: (i.or_id not in config.RESERVED_ORS, i.or_id, i.surgeon_id))
            self._auto(ne, Plan(i.or_id, i.surgeon_id, i.G, 0, 0, "gap"))
            return
        self._ctx = PlanContext(self.schedule, self.static, self.t_now, self.public_breakdowns, self.orig,
                                self.last_day)
        k0_starts = {(i.or_id, i.surgeon_id): i.G for i in infos}
        plans = generate_plans(self._ctx, ne, self._rejected, k0_starts=k0_starts)
        if not plans:
            self._wait_for_next_event(ne)
            self._process_next_arrival()
            return
        if len(plans) == 1:
            self._auto(ne, plans[0])
            return
        self._open_tuple = self._open_choice(infos)
        if len(plans) > self.omega_max:
            self.n_truncated += 1
            plans.sort(key=lambda p: (not self._is_open(p), p.d_cost))
            plans = plans[:self.omega_max]
        self.n_decisions += 1
        self.n_plans_total += len(plans)
        self.current_plans = plans

    @staticmethod
    def _open_choice(infos: list[TupleInfo]):
        """(OR, surgeon, m) OpenHeu picks: earliest release, m1 before m2, then the first row; m3 as last resort."""
        options = [(i.G, m, i.row_idx, i) for i in infos for m, ok in enumerate((i.m1_valid, i.m2_valid)) if ok]
        options = options or [(i.G, 2, i.row_idx, i) for i in infos if i.m3_valid]
        if not options:
            return None
        _, m, _, i = min(options, key=lambda o: o[:3])
        return i.or_id, i.surgeon_id, m

    def _is_open(self, p: Plan) -> bool:
        return (p.or_id, p.surgeon_id, p.m) == self._open_tuple

    def _auto(self, ne: WeekCase, p: Plan) -> None:
        self._commit(ne, p)
        self.n_auto += 1
        self._process_next_arrival()

    def _commit(self, ne: WeekCase, p: Plan) -> None:
        """Apply the whole plan at once."""
        for c in apply_plan(self.schedule, ne, p):
            self.des.register(c)
            if c.case_type != CaseType.ELECTIVE and c is not ne:
                self.ne_moved[c.case_id] = self.ne_moved.get(c.case_id, 0) + 1
        self.ne_count += 1
        self.k_counts[p.k] += 1
        self.n_shifted += p.n_elective if p.m == 1 else 0
        self._ot_action_min += 60.0 * p.d_ot
        self.list_ne.discard(ne.case_id)
        self.list_br.discard(ne.case_id)
        self._rejected = set()

    def _wait_for_next_event(self, ne: WeekCase) -> None:
        """No valid plan: try again at the next completion, arrival or 08:00. The original arrival never changes."""
        day = int(self.t_now // 24)
        times = [24.0 * (day + 1), self.des.next_completion()] + [c.arrival_abs_hr for c in self.pending_queue]
        retry = min(x for x in times if x is not None and x > self.t_now + 1e-6)
        if not any(s["case_id"] == ne.case_id for s in self.capacity_shortfalls):
            self.capacity_shortfalls.append({"case_id": ne.case_id, "specialty": ne.specialty, "day": day})
        if retry < self.t0 + 168.0:
            self._queue_ne_until(ne, retry)
        else:
            self.capacity_waiting.append(ne)

    # ---- observation -----------------------------------------------------------------------------------------
    def _plan_row(self, ne: WeekCase, p: Plan) -> list[float]:
        return [
            (p.G - self.t_now) / 24.0, p.wait / 24.0, float(p.on_time), p.dwait_old / 10.0, p.n_ne_moved / 5.0,
            p.n_elective / 10.0, p.n_same_time / 10.0, p.n_same_day / 10.0, p.n_other_day / 10.0, p.days / 10.0,
            p.move_min / 30.0, p.n_room / 10.0, p.n_surgeon / 10.0, p.d_ot / 10.0, p.d_cost / 600.0,
            float(self._counts_as_reserve(p.or_id, p.G)), float(p.m == 0), float(p.m == 1), float(p.m == 2),
            float(p.k), ne.expected_block_hr / 10.0,
        ]

    def _observation(self) -> dict[str, np.ndarray]:
        ne = self.current_ne
        plans = self.current_plans if ne is not None else []
        rows = np.zeros((self.omega_max, self.f_row), dtype=np.float32)
        mask = np.zeros(self.omega_max, dtype=np.int8)
        guide = np.zeros(self.omega_max, dtype=np.int8)
        for i, p in enumerate(plans):
            rows[i, :F_PLAN] = self._plan_row(ne, p)
            mask[i] = 1
            guide[i] = self._is_open(p)
        specialty, d_bar = (ne.specialty, ne.expected_block_hr) if ne is not None else (1, 1.0)
        cases = self.schedule.cases.values()
        disruption = build_disruption(
            self.t_now, d_bar, specialty, self.schedule, self.public_breakdowns,
            sum(c.case_type != CaseType.ELECTIVE and int(c.arrival_abs_hr // 24) == int(self.t_now // 24) for c in cases),
            sum(c.status == CaseStatus.RUNNING and self._counts_as_reserve(c.or_id, self.t_now) for c in cases),
        )
        if self.predictor is not None:
            waiting = ([ne] if ne is not None else []) + [c for c in self.pending_queue
                                                          if c.arrival_abs_hr <= self.t_now + 1e-9]
            res = self.predictor.compute(self.schedule, self.t_now, self.public_breakdowns, "before", pending_ne=waiting)
            self._predict_result = res
            if plans:
                rows[:len(plans), F_PLAN:] = self._predict_rows(res, ne, plans)
            disruption = np.concatenate([disruption, self.predictor.block(res)]).astype(np.float32)
        return {"rows": rows, "row_valid": mask.copy(), "disruption": disruption, "action_mask": mask, "guide": guide}

    def _predict_rows(self, res, ne: WeekCase, plans: list[Plan]) -> np.ndarray:
        """Forecast columns of every unique slot (r, h, G) in a single predictor call."""
        slots = list(dict.fromkeys((p.or_id, p.surgeon_id, p.G) for p in plans))
        infos = [TupleInfo(r, h, 0, g, g + ne.expected_block_hr, 0.0, 0.0, (), False, True, False, False, 0.0)
                 for r, h, g in slots]
        feats = self.predictor.row_features(res, infos, ne)
        found = dict(zip(slots, feats))
        return np.stack([found[p.or_id, p.surgeon_id, p.G] for p in plans])

    # ---- step ------------------------------------------------------------------------------------------------
    def step(self, action: int):
        if self.terminated:
            raise RuntimeError("Episode already terminated")
        if not 0 <= action < len(self.current_plans):
            raise ValueError("Invalid action")
        ne, p, u_prev, scale = self.current_ne, self.current_plans[action], self._u_dec, config.REWARD_SCALE_MIN
        if check_plan(self._ctx, ne, p):                     # keep the old schedule, build the choices again
            self.n_check_failed += 1
            self._rejected.add(p.signature)
            u_plus = u_prev
            self._handle_auto_or_forced(ne)
        else:
            self._commit(ne, p)
            u_plus = self._u_components()
            if self.predictor is not None and self.predictor.log_enabled:
                self.predictor.compute(self.schedule, self.t_now, self.public_breakdowns, "after")
            self._process_next_arrival()
        if self.terminated:
            self._settle_week_components()
        self._u_dec = u_next = self._u_components()
        r_act = -(self._u_total(u_plus) - self._u_total(u_prev)) / scale
        r_exo = -(self._u_total(u_next) - self._u_total(u_plus)) / scale
        self._r_act_total += r_act * scale
        self._r_exo_total += r_exo * scale
        w = config.W_REWARD_WEIGHT
        info = self._info()
        info.update({
            "R_OT": -(u_next[0] - u_prev[0]) / scale, "R_move_penalty": -w * (u_next[1] - u_prev[1]) / scale,
            "R_W": -w * (u_next[2] - u_prev[2]) / scale, "R_act": r_act, "R_exo": r_exo,
            "strategy": p.m, "k": p.k, "wait_min": p.wait * 60.0,
        })
        return self._observation(), r_act + r_exo, self.terminated, False, info

    # ---- results ---------------------------------------------------------------------------------------------
    def episode_kpis(self) -> dict:
        k = super().episode_kpis()
        for field in ("CL_min", "CL_final_min", "CL_REWARD_WEIGHT", "n_cancel_m2", "n_cancel_m3", "n_replanned", "n_unplaced"):
            del k[field]
        waits, late_wait = [], 0
        for c in self.schedule.cases.values():
            if c.case_type != CaseType.ELECTIVE and c.status != CaseStatus.CANCELLED and c.or_id >= 0:
                start = c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr
                waits.append(60.0 * max(0.0, start + c.setup_hr - arrival_of(c)))
                late_wait += c.start_actual_hr is None
        waits += [60.0 * max(0.0, self.t_now - arrival_of(c)) for c in self.capacity_waiting]
        pen, days = move_penalty(self.orig, self.schedule.cases)
        moved = {1: 0, 2: 0, 3: 0}
        room = surgeon = 0
        for cid, o in self.orig.items():
            c = self.schedule.cases[cid]
            moved[o.urgency_category] += day_of(c) != day_of(o)
            room += c.or_id != o.or_id
            surgeon += c.surgeon_id != o.surgeon_id
        k.update({
            "W_total_min": sum(waits), "W_mean_min": float(np.mean(waits)) if waits else 0.0,
            "W_p95_min": float(np.percentile(waits, 95)) if waits else 0.0,
            "pct_ne_over_2h": 100.0 * float(np.mean([w > 60 * config.NE_DEADLINE_HR + 1e-6 for w in waits])) if waits else 0.0,
            "n_ne_not_started": late_wait,
            "move_penalty_min": pen, "move_days": days, "n_elective_moved_day": sum(moved.values()),
            "n_moved_30": moved[1], "n_moved_90": moved[2], "n_moved_360": moved[3],
            "n_elective_room_changed": room, "n_elective_surgeon_changed": surgeon,
            "n_ne_moved": len(self.ne_moved), "n_k1": self.k_counts[1],
            "n_ne_pulled_earlier": self.des.n_pulled, "pulled_min": 60.0 * self.des.pulled_hr,
            "plans_per_decision": self.n_plans_total / self.n_decisions if self.n_decisions else 0.0,
            "n_plans_truncated": self.n_truncated, "n_final_check_failed": self.n_check_failed,
        })
        return k
