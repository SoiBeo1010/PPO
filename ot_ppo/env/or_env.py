"""
env/or_env.py – Gymnasium environment for Operating Theatre scheduling (MDP).

Episode = 1 baseline day. Decision epochs = NE arrivals.
Agent sees expected durations ONLY; actual durations are hidden inside DES.

reset(seed, options={"day_index": int, "scenario": DayScenario | None})
step(action_index: int) -> obs, reward, terminated, truncated, info

Observation space (gymnasium.spaces.Dict):
  "rows"        : float32 [Ω_max, F]
  "row_valid"   : int8    [Ω_max]
  "disruption"  : float32 [D]
  "action_mask" : int8    [Ω_max * 3]  (flattened for easy use)
"""

from __future__ import annotations

import copy
import math
import dataclasses
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Any, Dict, List, Optional, Tuple

from ot_ppo import config
from ot_ppo.inputs.loader import BaselineLoader, ElectiveCase
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.env.actions import (
    PairInfo, enumerate_pairs, apply_action, forced_placement, compute_omega_max
)
from ot_ppo.env.des import DESClock
from ot_ppo.env.reward import RewardComponents, ScheduleSnapshot, compute_reward
from ot_ppo.env.schedule import CaseRecord, CaseStatus, CaseType, Schedule
from ot_ppo.scenario.providers import StubScenarioProvider
from ot_ppo.scenario.schema import DayScenario, NEEvent
from ot_ppo.scenario.sampling import sample_elective_actuals


def _build_specialty_params(loader: BaselineLoader) -> dict:
    """Build mean (mu, sigma) per specialty from baseline for StubScenarioProvider."""
    from collections import defaultdict
    spec_data: dict = defaultdict(list)
    for c in loader.cases:
        spec_data[c.specialty].append((c.mu, c.sigma))
    return {spec: (
        float(np.mean([x[0] for x in vals])),
        float(np.mean([x[1] for x in vals]))
    ) for spec, vals in spec_data.items()}


class OREnv(gym.Env):
    """
    Gymnasium environment for OR scheduling with PPO.

    Parameters
    ----------
    loader : BaselineLoader (already .load()-ed)
    static_params : StaticParams (already .load()-ed)
    scenario_provider : object with .sample(day_index, rng) -> DayScenario
    seed : int  (master seed)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        loader: BaselineLoader,
        static_params: StaticParams,
        scenario_provider=None,
        seed: int = 42,
    ):
        super().__init__()
        self._loader = loader
        self._static = static_params
        self._master_seed = seed

        # Compute Ω_max once
        self._omega_max = compute_omega_max(static_params)

        # Feature dimensions
        F_report = config.REPORT_FEATURES_PER_ROW
        F_extended = config.TOTAL_EXTENDED_FEATURES_PER_ROW
        self._F = F_extended if config.FEATURE_SET == "extended" else F_report
        self._D = config.N_DISRUPTION_FEATURES

        # Default scenario provider
        if scenario_provider is None:
            spec_params = _build_specialty_params(loader)
            self._provider = StubScenarioProvider(
                baseline_specialties=loader.baseline_specialties,
                specialty_params=spec_params,
            )
        else:
            self._provider = scenario_provider

        # Observation space
        self.observation_space = spaces.Dict({
            "rows": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self._omega_max, self._F), dtype=np.float32
            ),
            "row_valid": spaces.Box(
                low=0, high=1,
                shape=(self._omega_max,), dtype=np.int8
            ),
            "disruption": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self._D,), dtype=np.float32
            ),
            "action_mask": spaces.Box(
                low=0, high=1,
                shape=(self._omega_max * config.N_STRATEGIES,), dtype=np.int8
            ),
        })

        # Action space (flat integer)
        self.action_space = spaces.Discrete(self._omega_max * config.N_STRATEGIES)

        # Episode state (initialised in reset)
        self._schedule: Optional[Schedule] = None
        self._des: Optional[DESClock] = None
        self._scenario: Optional[DayScenario] = None
        self._current_ne: Optional[NEEvent] = None
        self._pairs: Optional[List[PairInfo]] = None
        self._action_mask_2d: Optional[np.ndarray] = None
        self._t_now: float = 0.0
        self._day_index: int = 0
        self._dow: int = 0
        self._broken_ors: set[int] = set()
        self._next_day_cases: Optional[List[Any]] = None
        self._ne_count: int = 0  # NE decisions made so far
        self._step_count: int = 0
        self._terminated: bool = False
        self._rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict, Dict]:
        super().reset(seed=seed)
        rng_seed = seed if seed is not None else self._master_seed
        self._rng = np.random.default_rng(rng_seed)

        options = options or {}
        # Choose day
        if "day_index" in options:
            self._day_index = int(options["day_index"])
        else:
            self._day_index = int(self._rng.integers(0, config.N_BASELINE_DAYS))

        self._dow = self._day_index % 7
        self._broken_ors_by_day = options.get("or_breakdowns_by_day", {})
        self._broken_ors = set(options.get("or_breakdowns", [])) if "or_breakdowns" in options else self._broken_ors_by_day.get(self._day_index, set())
        self._next_day_cases = options.get("next_day_cases", None)

        # Get or sample scenario
        if "scenario" in options and options["scenario"] is not None:
            self._scenario = options["scenario"]
        else:
            self._scenario = self._provider.sample(self._day_index, self._rng)

        # Build schedule from elective baseline
        self._schedule = Schedule(t_close=config.T_CLOSE)
        elective_cases = self._loader.get_day_cases(self._day_index)
        meta = {ec.case_id: (ec.setup_hr, ec.cleanup_hr) for ec in elective_cases}

        # Prompt 05b: Global busy ledger blockers OR legacy carry-in
        if config.USE_GLOBAL_LEDGER:
            blockers = options.get("blockers", [])
            for b in blockers:
                # b is BusyInterval from GlobalBusyLedger
                s_day = b.start_abs_hr - 24.0 * self._day_index
                e_day = b.end_abs_hr - 24.0 * self._day_index
                act_s_day = (b.actual_start_abs_hr - 24.0 * self._day_index) if b.actual_start_abs_hr is not None else None
                act_e_day = (b.actual_end_abs_hr - 24.0 * self._day_index) if b.actual_end_abs_hr is not None else None

                if e_day <= 1e-6:
                    continue

                is_running = (s_day <= 1e-6 and e_day > 1e-6)
                s_day_eff = max(0.0, s_day)
                dur = max(1e-4, e_day - s_day_eff)

                cr = CaseRecord(
                    case_id=f"BLOCKER_{b.case_id}",
                    case_type=CaseType.BLOCKER,
                    specialty=b.specialty,
                    or_id=b.or_id,
                    surgeon_id=b.surgeon_id,
                    start_planned_hr=s_day_eff,
                    end_planned_hr=e_day,
                    expected_block_hr=dur,
                    status=CaseStatus.RUNNING if is_running else CaseStatus.PENDING,
                    start_actual_hr=act_s_day if (is_running and act_s_day is not None and act_s_day >= 0) else (0.0 if is_running else None),
                    end_actual_hr=act_e_day if is_running else None,
                    baseline_start_hr=s_day_eff,
                )
                self._schedule.insert_blocker_case(cr)
        else:
            # Prompt 05: Handle carry-in cases from previous day
            carry_in = options.get("carry_in", [])
            if carry_in:
                for idx, item in enumerate(carry_in):
                    or_id = int(item[0])
                    surgeon_id = int(item[1])
                    if len(item) >= 5:
                        start_hr = float(item[2])
                        end_hr = float(item[3])
                        orig_cid = str(item[4])
                    elif len(item) == 4:
                        start_hr = float(item[2])
                        end_hr = float(item[3])
                        orig_cid = f"IDX{idx}"
                    else:
                        start_hr = 0.0
                        end_hr = float(item[2])
                        orig_cid = f"IDX{idx}"

                    s_day = max(0.0, start_hr - 24.0 if start_hr >= 24.0 else 0.0)
                    e_day = end_hr - 24.0 if end_hr >= 24.0 else end_hr
                    dur = max(1e-4, e_day - s_day)

                    if e_day > 1e-6:
                        cid = f"CARRYIN_D{self._day_index}_{orig_cid}"
                        is_running = (s_day <= 1e-6)
                        cr = CaseRecord(
                            case_id=cid,
                            case_type=CaseType.NON_ELECTIVE,
                            specialty=1,
                            or_id=or_id,
                            surgeon_id=surgeon_id,
                            start_planned_hr=s_day,
                            end_planned_hr=e_day,
                            expected_block_hr=dur,
                            status=CaseStatus.RUNNING if is_running else CaseStatus.PENDING,
                            start_actual_hr=0.0 if is_running else None,
                            end_actual_hr=None,
                            baseline_start_hr=s_day,
                        )
                        self._schedule.add_case(cr)

        # Prompt 02 Section 0a: In lognormal mode, sample actual durations if not provided
        if config.ELECTIVE_DURATION_MODE == "lognormal":
            _attr = "elective_actual_" + "hr"
            if getattr(self._scenario, _attr, None) is None:
                scenario_rng = np.random.default_rng(self._scenario.seed)
                actuals = sample_elective_actuals(elective_cases, scenario_rng)
                self._scenario = dataclasses.replace(self._scenario, **{_attr: actuals})

        for ec in elective_cases:
            cr = CaseRecord(
                case_id=ec.case_id,
                case_type=CaseType.ELECTIVE,
                specialty=ec.specialty,
                or_id=ec.or_id,
                surgeon_id=ec.surgeon_id,
                start_planned_hr=ec.start_time_hr,
                end_planned_hr=ec.end_time_hr,
                expected_block_hr=ec.duration_hr,
                status=CaseStatus.PENDING,
                baseline_start_hr=ec.start_time_hr,
                notice_required_hr=getattr(ec, "notice_required_hr", 0.0),
            )
            self._schedule.add_case(cr)

        # Build DES
        self._des = DESClock(
            schedule=self._schedule,
            ne_events=list(self._scenario.ne_events),
            scenario=self._scenario,
            elective_case_meta=meta,
        )

        self._t_now = 0.0
        self._ne_count = 0
        self._step_count = 0
        self._terminated = False

        # Advance to first NE event
        self._current_ne = self._des.advance_to_next_ne()
        if self._current_ne is None:
            # No NE events today – episode is immediately done
            self._terminated = True
            self._des.run_to_end()
            obs = self._build_zero_obs()
            return obs, {"forced": False, "day_index": self._day_index}

        self._t_now = self._current_ne.time_hr
        self._pairs, self._action_mask_2d = self._compute_pairs_and_mask()

        return self._build_obs(), {"day_index": self._day_index}

    # ------------------------------------------------------------------
    # step
    # ------------------------------------------------------------------

    def step(self, action_index: int) -> Tuple[Dict, float, bool, bool, Dict]:
        if self._terminated:
            raise RuntimeError("step() called on terminated episode; call reset() first.")

        self._step_count += 1
        truncated = False

        # Safety truncation
        if self._step_count > config.MAX_STEPS_PER_EPISODE:
            truncated = True
            return self._build_obs(), 0.0, False, truncated, {"truncated": True}

        ne = self._current_ne
        pairs = self._pairs
        mask_2d = self._action_mask_2d

        # Validate action
        row_idx = action_index // config.N_STRATEGIES
        m_idx = action_index % config.N_STRATEGIES
        forced = False

        if row_idx >= self._omega_max or mask_2d[row_idx, m_idx] == 0:
            # No valid action – use forced placement
            forced = True
            ne_record = forced_placement(
                ne, self._schedule, self._static, self._t_now, self._dow,
                broken_ors=self._broken_ors,
                next_day_cases=self._next_day_cases,
                day_index=self._day_index,
                broken_ors_by_day=self._broken_ors_by_day,
            )
            # Build a dummy reward
            reward_components = RewardComponents()
            reward = 0.0
            self._des.notify_ne_placed(ne)
            self._des.notify_schedule_updated()
        else:
            # Snapshot OT before action
            snap_before = ScheduleSnapshot.capture(self._schedule)

            # Apply transition
            case_id, n_cancelled, shifted = apply_action(
                action_index, pairs, ne, self._schedule, self._omega_max
            )
            placed = self._schedule.get_case(case_id)

            # Reward
            reward_components = compute_reward(
                G=placed.start_planned_hr,
                C=placed.end_planned_hr,
                d_bar=placed.duration_hr,
                A=ne.time_hr,
                t_arrival=ne.time_hr,
                or_id=placed.or_id,
                surgeon_id=placed.surgeon_id,
                schedule_before=snap_before,
                schedule_after=self._schedule,
                n_cancelled_by_action=n_cancelled,
            )
            reward = reward_components.total

            # Notify DES
            self._des.notify_ne_placed(ne)
            self._des.notify_schedule_updated()

        self._ne_count += 1

        # Advance to next NE event
        self._current_ne = self._des.advance_to_next_ne()

        if self._current_ne is None:
            # No more NE events – run simulation to completion
            self._des.run_to_end()
            self._terminated = True
            obs = self._build_zero_obs()
            info = {
                "forced": forced,
                "day_index": self._day_index,
                "reward_components": reward_components.to_dict() if not forced else {},
                "n_ne_total": self._ne_count,
            }
            return obs, reward, True, False, info

        # Update time and compute new pairs
        self._t_now = self._current_ne.time_hr
        self._pairs, self._action_mask_2d = self._compute_pairs_and_mask()

        obs = self._build_obs()
        info = {
            "forced": forced,
            "day_index": self._day_index,
            "reward_components": reward_components.to_dict() if not forced else {},
            "row_pairs": [(p.or_id, p.surgeon_id) for p in self._pairs],
        }
        return obs, reward, False, False, info

    # ------------------------------------------------------------------
    # Observation construction
    # ------------------------------------------------------------------

    def _compute_pairs_and_mask(self):
        return enumerate_pairs(
            ne=self._current_ne,
            schedule=self._schedule,
            static=self._static,
            t_now=self._t_now,
            dow=self._dow,
            omega_max=self._omega_max,
            ot_before=self._schedule.compute_ot(),
            broken_ors=self._broken_ors,
            next_day_cases=self._next_day_cases,
            day_index=self._day_index,
            broken_ors_by_day=self._broken_ors_by_day,
        )

    def _build_obs(self) -> Dict:
        """Build observation dict for the current decision step."""
        ne = self._current_ne
        pairs = self._pairs
        mask_2d = self._action_mask_2d

        # rows: [omega_max, F]
        rows = np.zeros((self._omega_max, self._F), dtype=np.float32)
        row_valid = np.zeros(self._omega_max, dtype=np.int8)

        for p in pairs:
            ri = p.row_idx
            if ri >= self._omega_max:
                continue
            row_valid[ri] = 1

            O_r_clipped = np.clip(p.O_r / 10.0, -1.0, 1.0) if p.O_r != -math.inf else -1.0
            O_h_clipped = np.clip(p.O_h / 10.0, -1.0, 1.0) if p.O_h != -math.inf else -1.0

            # Report features
            rows[ri, 0] = (p.G - self._t_now) / 24.0
            rows[ri, 1] = (p.C - self._t_now) / 24.0
            rows[ri, 2] = float(O_r_clipped)
            rows[ri, 3] = float(O_h_clipped)

            if config.FEATURE_SET == "extended" and self._F >= 10:
                rows[ri, 4] = 1.0 if p.or_id in config.RESERVE_OR_IDS else 0.0
                rows[ri, 5] = float(p.r_util)
                rows[ri, 6] = float(p.n_shift_m2) / 10.0
                rows[ri, 7] = float(p.n_cancel_m2)
                rows[ri, 8] = float(p.delta_ot_m1) / 10.0
                rows[ri, 9] = float(p.delta_ot_m2) / 10.0

        # disruption: [D]
        d_bar = ne.block_expected_hr
        t_norm = self._t_now / 24.0
        d_norm = d_bar / 10.0
        # one-hot specialty (27)
        spec_onehot = np.zeros(config.N_SPECIALTY, dtype=np.float32)
        spec_onehot[ne.specialty - 1] = 1.0
        # reserve ORs busy (excluding external blockers)
        reserve_busy = sum(
            1 for or_id in config.RESERVE_OR_IDS
            if (self._schedule.or_running_case(or_id) is not None and not self._schedule.or_running_case(or_id).is_blocker())
            or any(not c.is_blocker() for c in self._schedule.or_pending_cases(or_id))
        )
        reserve_busy_norm = float(reserve_busy) / 2.0
        # NE count so far / 30
        ne_count_norm = float(self._ne_count) / 30.0
        # Remaining elective hours in business hours
        remaining_elec = sum(
            max(0.0, min(c.end_planned_hr, config.T_CLOSE) - max(c.start_planned_hr, config.T_OPEN))
            for c in self._schedule.all_cases()
            if c.case_type == CaseType.ELECTIVE and c.status == CaseStatus.PENDING
            and c.start_planned_hr >= self._t_now - 1e-9
        )
        remaining_norm = remaining_elec / 190.0

        disruption = np.array(
            [t_norm, d_norm] + spec_onehot.tolist() +
            [reserve_busy_norm, ne_count_norm, remaining_norm],
            dtype=np.float32
        )
        assert len(disruption) == self._D, \
            f"Disruption vector length {len(disruption)} != D={self._D}"

        # action_mask: flatten [omega_max, 3]
        action_mask_flat = mask_2d.flatten().astype(np.int8)

        return {
            "rows": rows,
            "row_valid": row_valid,
            "disruption": disruption,
            "action_mask": action_mask_flat,
        }

    def _build_zero_obs(self) -> Dict:
        """Zero observation for terminated episodes."""
        return {
            "rows": np.zeros((self._omega_max, self._F), dtype=np.float32),
            "row_valid": np.zeros(self._omega_max, dtype=np.int8),
            "disruption": np.zeros(self._D, dtype=np.float32),
            "action_mask": np.zeros(self._omega_max * config.N_STRATEGIES, dtype=np.int8),
        }

    # ------------------------------------------------------------------
    # Properties / utilities
    # ------------------------------------------------------------------

    @property
    def omega_max(self) -> int:
        return self._omega_max

    @property
    def F(self) -> int:
        return self._F

    @property
    def f_dim(self) -> int:
        return self._F

    @property
    def D(self) -> int:
        return self._D

    @property
    def d_dim(self) -> int:
        return self._D

    @property
    def schedule(self) -> Optional[Schedule]:
        return self._schedule

    @property
    def current_ne(self) -> Optional[NEEvent]:
        return self._current_ne

    @property
    def action_mask_2d(self) -> Optional[np.ndarray]:
        return self._action_mask_2d

    @property
    def pairs(self) -> Optional[List[PairInfo]]:
        return self._pairs
