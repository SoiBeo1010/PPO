"""Gymnasium environment for the v8 one-week OR scheduling episode.

Reward v3 (Reward_Action2_MDP_VI_v3), REWARD_MODE == "next_state" (default):
- U(S) = OT_known + CL_REWARD_WEIGHT * CL + W_REWARD_WEIGHT * W_known (minutes); W_known = E(S) part
  + Q(S) part (emergency cases arrived but not yet in the schedule, wait t - a_e; see _waiting_ne).
- R_t = -[U(S_{t+1}) - U(S_t)] / REWARD_SCALE_MIN, S_{t+1} = next decision state, or the final state after the
  week is settled (DES run to t0 + 168). Everything that changes U between two decisions enters R_t (action,
  actual durations, chain delay, 08:00 breakdowns, auto and forced placements). R_t = R_act + R_exo. No clipping.
- Auto steps before the first decision point are part of U(S_0) (v8 3.6).
REWARD_MODE == "immediate" keeps the Prompt 04c behaviour (U = OT + CL, S_t+ at the same time, DES not in reward)
for regression only. info["W_kpi_min"] and the W_* KPIs keep the old definition.

Prompt 04c changes (still valid):
- WAIT_TOL_HR: after enumerate_tuple_info, only keep tuples with G <= G_min + WAIT_TOL_HR.
- List(C) decision points removed; cancelled electives are re-planned immediately by the
  fixed v8 rule 6b (replan_cancelled() in transitions.py).
- orig_arrival_abs_hr set for NE cases (D1) so W KPI uses original arrival even if displaced.
- Week settling: DES runs to t0+168; in "next_state" mode its effect enters the last reward (File 1 v2).
"""

from __future__ import annotations

import heapq
import copy
import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ot_ppo import config
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.env.schedule_state import ScheduleState, WeekCase, CaseStatus, CaseType
from ot_ppo.env.tuple_search import enumerate_tuple_info, find_G, TupleInfo
from ot_ppo.env.des_week import WeekDES
from ot_ppo.env.breakdowns import apply_morning_breakdowns, breakdowns_at, plan_or_day
from ot_ppo.env.or_hours import reserve_at
from ot_ppo.env.reward_u import compute_U
from ot_ppo.env.observation import build_rows, build_disruption, compute_omega_max
from ot_ppo.env.transitions import apply_action, replan_cancelled
from ot_ppo.scenario.schema import WeekScenario
from ot_ppo.predict.predictor import BLOCK_SIZE, ROW_EXTRA


class WeekOREnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, loader: BaselineLoader, static: StaticParams, scenario_provider=None, seed: int = 42,
                 predictor=None):
        """``predictor``: optional ``ot_ppo.predict.Predictor``. None keeps the Prompt 03 observation
        (rows F=10, disruption D=40); with a predictor, rows get +3 columns and the disruption vector
        gets the 27x11 predict block (F=13, D=337)."""
        super().__init__()
        self._validate_reward_config()
        self.loader = loader
        self.static = static
        self.provider = scenario_provider
        self.seed = seed
        self.predictor = predictor
        row_extra = getattr(predictor, "row_extra", ROW_EXTRA) if predictor is not None else 0
        block_size = getattr(predictor, "block_size", BLOCK_SIZE) if predictor is not None else 0
        self.f_row = config.F_ROW + row_extra
        self.d_dim = config.D_BASE + block_size
        self.omega_max = compute_omega_max(static)
        if self.omega_max != 588:
            raise AssertionError(f"Omega max mismatch: expected 588, got {self.omega_max}")
        self.observation_space = spaces.Dict({
            "rows": spaces.Box(-np.inf, np.inf, (self.omega_max, self.f_row), dtype=np.float32),
            "row_valid": spaces.Box(0, 1, (self.omega_max,), dtype=np.int8),
            "disruption": spaces.Box(-np.inf, np.inf, (self.d_dim,), dtype=np.float32),
            "action_mask": spaces.Box(0, 1, (self.omega_max * 3,), dtype=np.int8),
        })
        self.action_space = spaces.Discrete(self.omega_max * 3)
        self.schedule = ScheduleState()
        self.public_breakdowns: set[int] = set()
        self.t_now = 0.0
        self.t0 = 0.0
        self.week_id = 1
        self.scenario: WeekScenario | None = None
        self.pending_queue: list[WeekCase] = []
        self.capacity_waiting: list[WeekCase] = []
        self.capacity_shortfalls: list[dict] = []
        self.current_ne: WeekCase | None = None
        self.current_infos: list[TupleInfo] = []
        self.ne_count = 0
        self.n_auto = 0
        self.n_forced = 0
        self.n_displaced = 0
        self.n_ne_late_rerouted = 0
        self.terminated = False
        self.returned_reward = 0.0
        self.des: WeekDES | None = None
        self.actual_history: dict[str, float] = {}
        self._predict_result = None
        self._last_morning_day = -1
        self._breakdown_day_done: set[int] = set()
        # lists of the report (4.1.2.3): unresolved disruptions by kind, and the cancelled electives of the episode
        self.list_ne: set[str] = set()
        self.list_br: set[str] = set()
        self.list_c: set[str] = set()      # cancelled electives: either replanned or unplaced
        self.c_log: dict[str, dict] = {}   # per cancelled elective: cancel info and re-plan outcome
        self.n_replanned = 0
        self.n_unplaced = 0   # cancelled and could not be re-placed (stays in list_c)
        self.n_cancel_m2 = 0
        self.n_cancel_m3 = 0
        self.n_shifted = 0
        self._carry = [0.0, 0.0]   # (OT_min, CL_min) of auto steps since the last decision
        self._ot_plan_min = 0.0
        self._ot_action_min = 0.0
        self._u_dec = (0.0, 0.0, 0.0)
        self._u_initial = 0.0
        self._r_act_total = 0.0
        self._r_exo_total = 0.0

    @staticmethod
    def _validate_reward_config() -> None:
        if config.REWARD_MODE not in ("next_state", "immediate"):
            raise ValueError(f"Invalid REWARD_MODE {config.REWARD_MODE!r}")
        if config.W_REWARD_WEIGHT < 0:
            raise ValueError("W_REWARD_WEIGHT must be >= 0")
        if config.CL_REWARD_WEIGHT < 0:
            raise ValueError("CL_REWARD_WEIGHT must be >= 0")

    def _waiting_ne(self) -> list[WeekCase]:
        """Q(S) candidates (reward v3): emergency cases not in the schedule at t_now (the current decision case,
        cases in the queue: displaced, rerouted to OR 9/21, breakdown NE of the day). Cases that have not
        arrived yet contribute max(0, t - a_e) = 0; wait_w_known skips cases already placed."""
        out = list(self.pending_queue) + self.capacity_waiting
        if self.current_ne is not None:
            out.append(self.current_ne)
        return out

    def _u_components(self) -> tuple[float, float, float]:
        """(OT, CL, W) in minutes at self.t_now per reward v3. CL and W are not yet multiplied by their weights."""
        t1 = self.t0 + 264
        return (self.schedule.overtime_ot_known(self.t0, t1, self.t_now) * 60.0,
                self.schedule.cancellation_cl() * 60.0,
                self.schedule.wait_w_known(self.t_now, self._waiting_ne()) * 60.0)

    @staticmethod
    def _u_total(comp) -> float:
        return comp[0] + config.CL_REWARD_WEIGHT * comp[1] + config.W_REWARD_WEIGHT * comp[2]

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._validate_reward_config()
        options = options or {}
        scenario = options.get("scenario")
        if scenario is None:
            raise ValueError("WeekOREnv.reset requires options={'scenario': WeekScenario}")
        self.scenario = scenario
        self.week_id = scenario.week_id
        if self.predictor is not None:
            self.predictor.week_id = scenario.week_id
        self.t0 = 168.0 * (self.week_id - 1)
        self.t_now = self.t0
        self.public_breakdowns = set()
        self.schedule = ScheduleState()
        self.pending_queue = []
        self.schedule.legacy_reserves = scenario.bank_version == 8
        self.capacity_waiting = []
        self.capacity_shortfalls = []
        self.ne_count = 0
        self.n_auto = 0
        self.n_forced = 0
        self.n_displaced = 0
        self.n_ne_late_rerouted = 0
        self.terminated = False
        self.returned_reward = 0.0
        self._last_morning_day = -1
        self._breakdown_day_done = set()
        self.list_ne, self.list_br, self.list_c = set(), set(), set()
        self.c_log = {}
        self.n_replanned = 0
        self.n_unplaced = 0
        self.n_cancel_m2 = self.n_cancel_m3 = self.n_shifted = 0
        self._carry = [0.0, 0.0]
        self._ot_plan_min = 0.0
        self._ot_action_min = 0.0
        self._r_act_total = 0.0
        self._r_exo_total = 0.0

        window_end = self.t0 + 168.0 + config.LOOKAHEAD_HR
        for case in self.loader.get_window_cases(self.t0, window_end):
            actual = scenario.elective_actual_block_hr.get(case.case_id)
            if actual is None:
                from ot_ppo.scenario.monte_carlo import elective_actual_block_hr
                actual = elective_actual_block_hr(
                    (scenario.split, scenario.instance_id, scenario.week_id, scenario.k),
                    case,
                )
            start_abs = 24.0 * case.day_index + case.start_time_hr
            expected = case.duration_hr
            wc = WeekCase(
                case_id=case.case_id,
                case_type=CaseType.ELECTIVE,
                specialty=case.specialty,
                or_id=case.or_id,
                surgeon_id=case.surgeon_id,
                arrival_abs_hr=case.day_index * 24.0,
                start_planned_hr=start_abs,
                end_planned_hr=start_abs + expected,
                baseline_start_hr=start_abs,
                expected_block_hr=expected,
                actual_block_hr=actual,
                mu=case.mu,
                sigma=case.sigma,
                setup_hr=case.setup_hr,
                cleanup_hr=case.cleanup_hr,
                notice_required_hr=case.notice_required_hr,
                urgency_category=case.urgency_category,
                days_left_start=case.days_left_start,
            )
            self.schedule.add(wc)

        # just before t0: the breakdowns of the first day are published before any case of that day starts
        self.des = self._make_des()
        for ne in scenario.ne_events:
            if ne.arrival_abs_hr < self.t0 or ne.arrival_abs_hr >= self.t0 + 168:
                continue
            wc = WeekCase(
                case_id=ne.case_id,
                case_type=CaseType.NON_ELECTIVE,
                specialty=ne.specialty,
                or_id=-1,
                surgeon_id=-1,
                arrival_abs_hr=ne.arrival_abs_hr,
                start_planned_hr=ne.arrival_abs_hr,
                end_planned_hr=ne.arrival_abs_hr + ne.block_expected_hr,
                baseline_start_hr=ne.arrival_abs_hr,
                expected_block_hr=ne.block_expected_hr,
                actual_block_hr=ne.block_actual_hr,
                mu=ne.mu,
                sigma=ne.sigma,
                setup_hr=ne.setup_hr,
                cleanup_hr=ne.cleanup_hr,
                orig_arrival_abs_hr=ne.arrival_abs_hr,  # D1: preserved even if displaced by breakdown
            )
            self.pending_queue.append(wc)
            self.list_ne.add(wc.case_id)

        self.pending_queue.sort(key=self._queue_key)
        self._process_next_arrival()
        self._carry = [0.0, 0.0]   # auto steps before the first decision point are ignored (spec 3.6)
        if self.terminated:
            self._settle_week()
        # S_0: auto steps before the first decision point are inside U(S_0) and never enter the reward
        self._u_dec = self._u_components()
        self._u_initial = self._u_total(self._u_dec)
        return self._observation(), self._info()

    def _make_des(self) -> WeekDES:
        return WeekDES(self.schedule, (), self.t0 - 1e-6)

    def _queue_key(self, c: WeekCase):
        """Same arrival: BREAKDOWN_NE first, then NE."""
        if c.case_type == CaseType.BREAKDOWN_NE:
            return (c.arrival_abs_hr, 0, c.case_id)
        return (c.arrival_abs_hr, 1, c.case_id)

    def _info(self) -> dict[str, Any]:
        w_kpi_min = self.schedule.wait_w() * 60.0
        return {
            "R_OT": 0.0,
            "R_CL": 0.0,
            "R_W": 0.0,
            "R_act": 0.0,
            "R_exo": 0.0,
            "W_kpi_min": w_kpi_min,
            "n_auto": self.n_auto,
            "n_forced": self.n_forced,
            "n_displaced": self.n_displaced,
            "n_capacity_shortfalls": len(self.capacity_shortfalls),
            "dOT_delay_min": 0.0,
            "n_cancel_m2": self.n_cancel_m2,
            "n_cancel_m3": self.n_cancel_m3,
            "n_shifted": self.n_shifted,
            "n_replanned": self.n_replanned,
            "n_unplaced": self.n_unplaced,
            "n_list_c": len(self.list_c),
        }

    def _apply_wait_tol(self, infos: list[TupleInfo]) -> list[TupleInfo]:
        """Part B: filter tuples by WAIT_TOL_HR window. G_min tuple always kept."""
        tol = config.WAIT_TOL_HR
        if tol is None or not infos:
            return infos
        g_min = min(i.G for i in infos)
        return [i for i in infos if i.G <= g_min + tol + 1e-9]

    def _observation(self) -> dict[str, np.ndarray]:
        ne = self.current_ne
        if ne is None:
            rows = np.zeros((self.omega_max, config.F_ROW), dtype=np.float32)
            self._predict_result = None
            valid = np.zeros(self.omega_max, dtype=np.int8)
            mask = np.zeros(self.omega_max * 3, dtype=np.int8)
            specialty = 1
            d_bar = 1.0
            arrival = self.t_now
            infos = []
        else:
            specialty = ne.specialty
            d_bar = ne.expected_block_hr
            arrival = ne.arrival_abs_hr
            cache = getattr(self, "_infos_cache", None)
            if cache is not None and cache[0] == ne.case_id and cache[1] == self.t_now:
                infos = cache[2]
            else:
                allowed_ors = self._reserve_candidates() if ne.reserved_only else None
                all_infos, _ = enumerate_tuple_info(
                    specialty, self.t_now, d_bar, arrival, self.schedule,
                    self.static, self.public_breakdowns, config.ENABLE_M2_M3,
                    allowed_ors=allowed_ors,
                )
                # B1: apply wait-window filter (Part B)
                infos = self._apply_wait_tol(all_infos)
            rows, valid, mask = build_rows(
                infos, self.omega_max, self.t_now, specialty, arrival, d_bar
            )
        self.current_infos = infos
        reserve_busy = sum(
            1 for c in self.schedule.cases.values()
            if c.status == CaseStatus.RUNNING and self._counts_as_reserve(c.or_id, self.t_now)
        )
        ne_today = sum(
            1 for c in self.schedule.cases.values()
            if c.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE)
            and int(c.arrival_abs_hr // 24) == int(self.t_now // 24)
        )
        disruption = build_disruption(
            self.t_now, d_bar if ne is not None else 1.0,
            specialty, self.schedule, self.public_breakdowns,
            ne_today, reserve_busy,
        )
        if self.predictor is not None:
            # "before placement" refresh of forecast at the arrival time (public info only).
            pending_ne = ([ne] if ne is not None else []) + [
                c for c in self.pending_queue if c.arrival_abs_hr <= self.t_now + 1e-9
            ]
            res = self.predictor.compute(
                self.schedule, self.t_now, self.public_breakdowns, "before", pending_ne=pending_ne
            )
            self._predict_result = res
            row_extra = getattr(self.predictor, "row_extra", ROW_EXTRA)
            extra = np.zeros((self.omega_max, row_extra), dtype=np.float32)
            if ne is not None and infos:
                feats = self.predictor.row_features(res, infos, ne)
                for k, info in enumerate(infos):
                    if info.row_idx < self.omega_max:
                        extra[info.row_idx] = feats[k]
            rows = np.concatenate([rows, extra], axis=1)
            disruption = np.concatenate([disruption, self.predictor.block(res)]).astype(np.float32)
        return {
            "rows": rows,
            "row_valid": valid,
            "disruption": disruption,
            "action_mask": mask,
        }

    def _reroute_late_ne(self, enqueue: bool = True) -> list[WeekCase]:
        """Remove regular-OR NE cases delayed past 18:00 + NE_LATE_TOL_MIN (or Sunday) and reroute to OR 9/21."""
        if not self.des or not self.des.late_ne:
            return []
        late = list(self.des.late_ne)
        self.des.late_ne.clear()
        rerouted: list[WeekCase] = []
        t_detect = self.des.t
        for c in late:
            if c.case_id not in self.schedule.cases:
                continue
            del self.schedule.cases[c.case_id]
            c.status = CaseStatus.PENDING
            c.or_id = -1
            c.surgeon_id = -1
            c.start_actual_hr = None
            c.end_actual_hr = None
            if c.orig_arrival_abs_hr is None:
                c.orig_arrival_abs_hr = c.arrival_abs_hr
            c.arrival_abs_hr = t_detect
            c.baseline_start_hr = t_detect
            c.start_planned_hr = t_detect
            c.end_planned_hr = t_detect + c.expected_block_hr
            c.reserved_only = True
            self.ne_count -= 1
            self.n_ne_late_rerouted += 1
            (self.list_br if c.case_type == CaseType.BREAKDOWN_NE else self.list_ne).add(c.case_id)
            rerouted.append(c)
        if enqueue and rerouted:
            self.pending_queue.extend(rerouted)
            self.pending_queue.sort(key=self._queue_key)
        return rerouted

    def _force_place_reserved(self, ne: WeekCase, public_breakdowns: set[int]) -> None:
        forced = []
        for or_id in self._reserve_candidates():
            if not self._equipped(ne.specialty, or_id):
                continue
            for surgeon_id in self.static.qualified_surgeons(ne.specialty):
                g = find_G(
                    or_id, surgeon_id, self.t_now, ne.expected_block_hr,
                    self.schedule, self.static, public_breakdowns, True,
                    reserve_only=not self.schedule.legacy_reserves,
                )
                if g is not None:
                    forced.append((g, or_id, surgeon_id))
        if not forced:
            self._record_capacity_shortfall(ne, retry=False)
            return
        g, or_id, surgeon_id = min(forced)
        info = TupleInfo(
            or_id, surgeon_id, 0, g, g + ne.expected_block_hr,
            0.0, 0.0, (), False, True, False, False,
            g - ne.arrival_abs_hr,
        )
        self._apply(ne, info, 0)
        self.n_forced += 1

    def _settle_week_components(self) -> tuple[float, float]:
        """Run DES to end of week (t0 + 168); return (dOT, dCL) in minutes of the plan-based metrics.
        In "next_state" mode the full effect is in the last reward via U(S_T) (File 1 v2); in "immediate"
        mode it is KPI only."""
        before_ot = self.schedule.overtime_ot(self.t0, self.t0 + 264) * 60.0
        before_cl = self.schedule.cancellation_cl() * 60.0
        self._ot_plan_min = before_ot
        while True:
            self.des.advance_to(self.t0 + 168.0 - 1e-6)  # next week's cases (lookahead) must not start
            self.t_now = max(self.t_now, self.des.t)
            rerouted = self._reroute_late_ne(enqueue=False)
            if not rerouted:
                break
            bd = breakdowns_at(self.scenario, int(self.t_now // 24))
            for ne in rerouted:
                self._force_place_reserved(ne, bd)
        self.t_now = max(self.t_now, self.t0 + 168.0)
        after_ot = self.schedule.overtime_ot(self.t0, self.t0 + 264) * 60.0
        after_cl = self.schedule.cancellation_cl() * 60.0
        return after_ot - before_ot, after_cl - before_cl

    def _settle_week(self) -> None:
        self._settle_week_components()

    def _process_next_arrival(self) -> bool:
        first_day = int(self.t0 // 24)
        last_day = first_day + 6
        # Publish each day's breakdowns (in day order) before choosing the next event; never pop-and-drop.
        while True:
            head_day = int(self.pending_queue[0].arrival_abs_hr // 24) if self.pending_queue else last_day
            todo = [d for d in range(first_day, min(head_day, last_day) + 1)
                    if d not in self._breakdown_day_done]
            if not todo:
                break
            day = todo[0]
            self._breakdown_day_done.add(day)
            # The simulation day starts at 08:00. Process earlier starts first.
            self.des.advance_to(24.0 * day - 1e-6)
            self._reroute_late_ne()
            day_public: set[int] = set()
            breakdown_ne, displaced = apply_morning_breakdowns(
                self.schedule, self.scenario, day, day_public
            )
            if not self.schedule.legacy_reserves and day_public.intersection(config.RESERVED_ORS):
                from ot_ppo.inputs.ne_runtime import load_ne_runtime

                rates = {int(s): sp["lam"] for s, sp in load_ne_runtime()["specialties"].items()}
                self.schedule.or_days[day] = plan_or_day(self.static, day, day_public, rates)
            if breakdown_ne or displaced:
                # reward v3: BREAKDOWN_NE keep a_e = max(08:00, original planned start) set in apply_morning_breakdowns
                self.pending_queue.extend(breakdown_ne + displaced)
                for c in breakdown_ne + displaced:
                    (self.list_br if c.case_type == CaseType.BREAKDOWN_NE else self.list_ne).add(c.case_id)
                self.n_displaced += len(displaced)
                # a displaced case is placed again later, so it must not count twice in ne_count
                self.ne_count -= len(displaced)
                self.pending_queue.sort(key=self._queue_key)
        if not self.pending_queue:
            self.terminated = True
            self.current_ne = None  # no decision point left: the final observation has an empty mask
            return False
        ne = self.pending_queue.pop(0)
        self.t_now = max(self.t_now, ne.arrival_abs_hr)
        day = int(ne.arrival_abs_hr // 24)
        self.public_breakdowns = breakdowns_at(self.scenario, day)
        self.des.advance_to(self.t_now)
        self._reroute_late_ne()
        if self.predictor is not None and self.predictor.log_enabled and day != self._last_morning_day:
            # 08:00 forecast of the day (spec 4.0); only logged, the state uses the refresh at arrival.
            self._last_morning_day = day
            self.predictor.compute(self.schedule, 24.0 * day, self.public_breakdowns, "08:00")
        self.current_ne = ne
        self._handle_auto_or_forced(ne)
        return not self.terminated

    def _metrics(self) -> tuple[float, float]:
        """(OT, CL) of the current schedule in minutes (plan-based; used by mode "immediate")."""
        t1 = self.t0 + 264
        return (
            self.schedule.overtime_ot(self.t0, t1) * 60.0,
            self.schedule.cancellation_cl() * 60.0,
        )

    def list_c_report(self) -> list[dict]:
        """Report for every cancelled elective: replanned (day, OR, G) or unplaced (reason)."""
        out = []
        for cid in sorted(self.c_log):
            log = self.c_log[cid]
            entry = {"case_id": cid, "outcome": log.get("outcome", "unplaced"), "reason": log.get("reason", "unknown")}
            if entry["outcome"] == "replanned":
                entry["replan_day"] = log.get("replan_day")
                entry["replan_or"] = log.get("replan_or")
                entry["replan_G"] = log.get("replan_G")
            entry["log"] = dict(log)
            out.append(entry)
        return out

    def episode_kpis(self) -> dict:
        """KPIs at end of episode (call after terminated=True)."""
        w_all = [
            max(0.0, c.start_planned_hr - (c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr)) * 60.0
            for c in self.schedule.cases.values()
            if c.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE)
            and c.status != CaseStatus.CANCELLED
        ]
        w_total = sum(w_all)
        w_mean = w_total / len(w_all) if w_all else 0.0
        w_p95 = float(np.percentile(w_all, 95)) if w_all else 0.0
        t1 = self.t0 + 264
        ot_plan = self._ot_plan_min if self.terminated else self.schedule.overtime_ot(self.t0, t1) * 60.0
        ot_actual = self.schedule.overtime_ot_actual(self.t0, t1) * 60.0
        cl = self.schedule.cancellation_cl() * 60.0
        tol_hr = config.NE_LATE_TOL_MIN / 60.0
        n_ne_late_kept = 0
        late_kept_min_total = 0.0
        n_ne_regular_started_after_close = 0
        for c in self.schedule.cases.values():
            if c.case_type not in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE):
                continue
            if c.status == CaseStatus.CANCELLED or c.or_id < 0:
                continue
            s = c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr
            if self._counts_as_reserve(c.or_id, s):
                continue
            placed = c.placed_start_hr if c.placed_start_hr is not None else c.start_planned_hr
            day = int(math.floor(placed / 24.0))
            close_hr = 24.0 * day + config.T_CLOSE
            s_day = int(math.floor(s / 24.0))
            if s > close_hr + 1e-9 or s_day % 7 == 6:
                n_ne_regular_started_after_close += 1
                if s_day % 7 != 6 and s <= close_hr + tol_hr + 1e-9:
                    n_ne_late_kept += 1
                    late_kept_min_total += (s - close_hr) * 60.0
        return {
            "n_capacity_shortfalls": len(self.capacity_shortfalls),
            "capacity_shortfalls": list(self.capacity_shortfalls),
            "n_ne_waiting_at_end": len(self.capacity_waiting),
            "W_total_min": w_total,
            "W_mean_min": w_mean,
            "W_p95_min": w_p95,
            "OT_plan_min": ot_plan,
            "OT_actual_min": ot_actual,
            "OT_action_min": self._ot_action_min,
            "OT_des_min": ot_plan - self._ot_action_min,
            "CL_min": cl,
            "n_cancel_m2": self.n_cancel_m2,
            "n_cancel_m3": self.n_cancel_m3,
            "n_replanned": self.n_replanned,
            "n_unplaced": self.n_unplaced,
            "U_initial_min": self._u_initial,
            "U_final_min": self._u_total(self._u_components()),
            "OT_known_final_min": self._u_components()[0],
            "CL_final_min": self._u_components()[1],
            "W_known_final_min": self._u_components()[2],
            "R_act_total": self._r_act_total,
            "R_exo_total": self._r_exo_total,
            "W_REWARD_WEIGHT": config.W_REWARD_WEIGHT,
            "CL_REWARD_WEIGHT": config.CL_REWARD_WEIGHT,
            "n_ne_late_kept": n_ne_late_kept,
            "n_ne_late_rerouted": self.n_ne_late_rerouted,
            "late_kept_min_total": late_kept_min_total,
            "n_ne_regular_started_after_close": n_ne_regular_started_after_close,
        }

    def _apply(self, ne: WeekCase, info: TupleInfo, strategy: int):
        """Apply (tuple, strategy) and return the change of (OT, CL) in minutes plus the action result.
        Fixed re-plan (Part C) is called immediately for any cancelled electives.
        """
        self._infos_cache = None                 # the schedule changes: the cached rows are stale
        before = self._metrics()
        res = apply_action(self.schedule, ne, info, strategy, self.static, self.t_now, self.public_breakdowns)
        # Part C: fixed re-plan immediately after cancel
        if res.cancelled:
            rp_results = replan_cancelled(
                res.cancelled, self.schedule, self.static, self.t_now,
                self.t0, self.public_breakdowns,
            )
            for c in res.cancelled:
                rp_case, reason = rp_results.get(c.case_id, (None, "no_gap"))
                log = {"cancel_day": int(self.t_now // 24), "cancel_time_hr": self.t_now, "reason": reason}
                if rp_case is not None:
                    log["outcome"] = "replanned"
                    log["replan_day"] = int(rp_case.start_planned_hr // 24)
                    log["replan_or"] = rp_case.or_id
                    log["replan_G"] = rp_case.start_planned_hr
                    self.list_c.discard(c.case_id)
                    self.n_replanned += 1
                    # Register the ~R case with the DES so upcoming NE sees it
                    self.des.register(rp_case)
                else:
                    log["outcome"] = "unplaced"
                    self.list_c.add(c.case_id)
                    self.n_unplaced += 1
                self.c_log[c.case_id] = log

        self.ne_count += 1
        self.des.register(ne)
        # List(NE) / List(BR) lose p*
        self.list_ne.discard(ne.case_id)
        self.list_br.discard(ne.case_id)
        if strategy == 1:
            self.n_cancel_m2 += len(res.cancelled)
            self.n_shifted += len(res.moved)
        elif strategy == 2:
            self.n_cancel_m3 += len(res.cancelled)
        after = self._metrics()
        d_ot_action = after[0] - before[0]
        self._ot_action_min += d_ot_action
        return tuple(a - b for a, b in zip(after, before)), res

    def _auto_place(self, ne: WeekCase, info: TupleInfo, strategy: int, forced: bool) -> None:
        delta, _ = self._apply(ne, info, strategy)
        for k in range(2):                      # credited to the last PPO decision (spec 3.6)
            self._carry[k] += delta[k]
        if forced:
            self.n_forced += 1
        else:
            self.n_auto += 1
        self._process_next_arrival()

    def _reserve_candidates(self):
        day = self.schedule.or_days.get(int(self.t_now // 24))
        return set(config.RESERVED_ORS) | (day.temporary if day else set())

    def _equipped(self, specialty, or_id):
        reserves = config.RESERVED_ORS if self.schedule.legacy_reserves else (21,)
        return self.static.or_equipped(specialty, or_id) or (or_id in reserves and config.RESERVE_ALL_SPECIALTIES)

    def _counts_as_reserve(self, or_id, start):
        if self.schedule.legacy_reserves:
            return or_id in config.RESERVED_ORS
        return reserve_at(or_id, start, self.schedule.or_days)

    def _record_capacity_shortfall(self, ne: WeekCase, *, retry: bool) -> None:
        day = int(self.t_now // 24)
        self.capacity_shortfalls.append({"case_id": ne.case_id, "specialty": ne.specialty, "day": day})
        next_day = 24.0 * (day + 1)
        if retry and next_day < self.t0 + 168.0:
            self._queue_ne_until(ne, next_day)
        else:
            self.capacity_waiting.append(ne)

    def _queue_ne_until(self, ne: WeekCase, retry_at: float) -> None:
        if ne.orig_arrival_abs_hr is None:
            ne.orig_arrival_abs_hr = ne.arrival_abs_hr
        ne.arrival_abs_hr = retry_at
        self.pending_queue.append(ne)
        self.pending_queue.sort(key=self._queue_key)

    def _handle_auto_or_forced(self, ne: WeekCase) -> None:
        allowed_ors = self._reserve_candidates() if ne.reserved_only else None
        all_infos, _ = enumerate_tuple_info(
            ne.specialty, self.t_now, ne.expected_block_hr, ne.arrival_abs_hr,
            self.schedule, self.static, self.public_breakdowns, config.ENABLE_M2_M3,
            allowed_ors=allowed_ors,
        )
        day = int(self.t_now // 24)
        plan = self.schedule.or_days.get(day)
        if plan is not None:
            earliest = min((i.G for i in all_infos if i.m1_valid or i.m2_valid or i.m3_valid), default=math.inf)
            if self.t_now < plan.activation <= earliest:
                self._queue_ne_until(ne, plan.activation)
                self._process_next_arrival()
                return
            # A physically uncovered specialty cannot use a placement on an
            # assumed future day. Keep it in Q(S) until that day is published.
            active = list(self._reserve_candidates())
            may_use_regular = not ne.reserved_only and day % 7 != 6 and self.t_now < 24*day+config.T_CLOSE
            if may_use_regular:
                active.extend(range(1, 22))
            if not any(r not in plan.broken and self._equipped(ne.specialty, r) for r in active):
                self._record_capacity_shortfall(ne, retry=True)
                self._process_next_arrival()
                return
        # Reserve OR 9 then 21, exact arrival G and no overlap (before wait-window filter)
        reserve = [
            i for i in all_infos
            if (i.or_id in config.RESERVED_ORS if self.schedule.legacy_reserves else i.is_reserve)
            and abs(i.G - (ne.arrival_abs_hr if self.schedule.legacy_reserves else self.t_now)) <= 1e-9
            and i.O_r <= 0 and i.O_h <= 0
        ]
        reserve.sort(key=lambda i: (i.or_id not in config.RESERVED_ORS, i.or_id, i.surgeon_id))
        if reserve:
            self._auto_place(ne, reserve[0], 0, forced=False)
            return
        # B2: apply wait-window filter AFTER reserve check
        infos = self._apply_wait_tol(all_infos)
        pairs = [
            (i, s) for i in infos
            for s, ok in enumerate((i.m1_valid, i.m2_valid, i.m3_valid)) if ok
        ]
        if len(pairs) == 1:
            self._auto_place(ne, pairs[0][0], pairs[0][1], forced=False)
            return
        if len(pairs) >= 2:
            self._infos_cache = (ne.case_id, self.t_now, infos)   # reused by _observation (same state)
            return
        # Forced: no wait-window applied (B2)
        forced = []
        candidates = allowed_ors if allowed_ors is not None else range(1, 22)
        or_ids = [r for r in candidates if self._equipped(ne.specialty, r)]
        for or_id in or_ids:
            for surgeon_id in self.static.qualified_surgeons(ne.specialty):
                g = find_G(
                    or_id, surgeon_id, self.t_now, ne.expected_block_hr,
                    self.schedule, self.static, self.public_breakdowns, True,
                    reserve_only=ne.reserved_only and not self.schedule.legacy_reserves,
                )
                if g is not None:
                    forced.append((g, or_id, surgeon_id))
        if not forced:
            self._record_capacity_shortfall(ne, retry=True)
            self._process_next_arrival()
            return
        g, or_id, surgeon_id = min(forced)
        info = TupleInfo(
            or_id, surgeon_id, 0, g, g + ne.expected_block_hr,
            0.0, 0.0, (), False, True, False, False,
            g - ne.arrival_abs_hr,
        )
        self._auto_place(ne, info, 0, forced=True)

    def step(self, action: int):
        if self.terminated:
            raise RuntimeError("Episode already terminated")
        if action < 0 or action >= self.omega_max * 3:
            raise ValueError("Invalid action")
        row = action // 3
        strategy = action % 3
        info = next((i for i in self.current_infos if i.row_idx == row), None)
        if info is None:
            raise ValueError("Invalid padded row")
        if not (info.m1_valid, info.m2_valid, info.m3_valid)[strategy]:
            raise ValueError(f"Strategy m{strategy + 1} is not valid for this tuple")
        ne = self.current_ne
        if ne is None:
            raise RuntimeError("No decision point")
        if config.REWARD_MODE == "next_state":
            return self._step_next_state(ne, info, strategy)
        d_ot, d_cl = self._apply(ne, info, strategy)[0]      # S_t -> S_t+ at the same time t_k
        if self.predictor is not None and self.predictor.log_enabled:
            # update of the forecast right after placement (spec 4.0), logged only
            self.predictor.compute(self.schedule, self.t_now, self.public_breakdowns, "after")
        self._carry = [0.0, 0.0]
        self._process_next_arrival()
        if self.terminated:
            # mode "immediate": week closing runs DES for KPI only, it does NOT enter the reward
            self._settle_week_components()
        d_ot += self._carry[0]
        d_cl += self._carry[1]
        scale = config.REWARD_SCALE_MIN
        reward = -(d_ot + d_cl) / scale
        info_out = self._info()
        info_out.update({"R_OT": -d_ot / scale, "R_CL": -d_cl / scale})
        return self._observation(), reward, self.terminated, False, info_out

    def _step_next_state(self, ne: WeekCase, info: TupleInfo, strategy: int):
        """File 1 v2: R_t = -[U(S_{t+1}) - U(S_t)] / scale, split into R_act (S_t -> S_t+) and R_exo."""
        scale = config.REWARD_SCALE_MIN
        lam = config.W_REWARD_WEIGHT
        u_prev = self._u_dec
        self._apply(ne, info, strategy)                  # S_t -> S_t+ (same t_now)
        u_plus = self._u_components()
        if self.predictor is not None and self.predictor.log_enabled:
            self.predictor.compute(self.schedule, self.t_now, self.public_breakdowns, "after")
        self._carry = [0.0, 0.0]
        self._process_next_arrival()                     # DES, 08:00 breakdowns, auto and forced steps
        if self.terminated:
            self._settle_week_components()               # DES to t0 + 168: S_T
        u_next = self._u_components()
        r_act = -(self._u_total(u_plus) - self._u_total(u_prev)) / scale
        r_exo = -(self._u_total(u_next) - self._u_total(u_plus)) / scale
        reward = r_act + r_exo
        self._u_dec = u_next
        self._r_act_total += r_act * scale
        self._r_exo_total += r_exo * scale
        info_out = self._info()
        info_out.update({
            "R_OT": -(u_next[0] - u_prev[0]) / scale,
            "R_CL": -config.CL_REWARD_WEIGHT * (u_next[1] - u_prev[1]) / scale,
            "R_W": -lam * (u_next[2] - u_prev[2]) / scale,
            "R_act": r_act,
            "R_exo": r_exo,
        })
        return self._observation(), reward, self.terminated, False, info_out
