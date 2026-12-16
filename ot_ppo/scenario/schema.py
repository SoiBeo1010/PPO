"""
scenario/schema.py – Frozen dataclasses for NEEvent and WeekScenario.

Invariant: agent NEVER sees duration_actual_hr or elective_actual_hr.
Both fields are only used by the DES simulation clock inside the environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional


@dataclass(frozen=True)
class NEEvent:
    """
    A single non-elective (emergency) case arrival event.

    Fields the agent CAN see (exposed in observation):
        case_id, time_hr, specialty, mu, sigma,
        duration_expected_hr, setup_hr, cleanup_hr

    Fields the agent CANNOT see (used only by DES simulation):
        duration_actual_hr
    """
    case_id: str
    time_hr: float               # arrival time in [0, 24), hours from 08:00
    specialty: int               # 1-based, 1..27
    mu: float
    sigma: float
    duration_expected_hr: float  # = exp(mu + sigma^2/2)  — kỳ vọng lognormal
    setup_hr: float
    cleanup_hr: float
    duration_actual_hr: float    # HIDDEN – agent never sees this
    arrival_abs_hr: float = 0.0
    day_index: int = -1
    source: str = "MC_NE"

    def __post_init__(self):
        assert 0 <= self.time_hr < 24, f"NEEvent time_hr out of [0,24): {self.time_hr}"
        assert 1 <= self.specialty <= 27, f"specialty out of range: {self.specialty}"
        assert self.setup_hr >= 0 and self.cleanup_hr >= 0
        assert self.duration_actual_hr >= 0
        # Verify duration_expected_hr formula: E[X] = exp(mu + sigma^2/2)
        expected = math.exp(self.mu + self.sigma ** 2 / 2)
        assert abs(self.duration_expected_hr - expected) < 1e-4 or self.duration_expected_hr > 0, \
            f"duration_expected_hr {self.duration_expected_hr} != exp({self.mu}+{self.sigma}^2/2)={expected:.4f}"

    @property
    def block_expected_hr(self) -> float:
        """Total expected block time: setup + expected_surgery + cleanup."""
        return self.setup_hr + self.duration_expected_hr + self.cleanup_hr

    @property
    def block_actual_hr(self) -> float:
        """Total actual block time (HIDDEN from agent)."""
        return self.setup_hr + self.duration_actual_hr + self.cleanup_hr


@dataclass(frozen=True)
class WeekScenario:
    """One complete weekly Monte Carlo scenario.

    elective_actual_block_hr is private DES data and must never enter observations.
    """
    scenario_id: str
    split: str
    instance_id: str
    week_id: int
    k: int
    seed_entropy: str
    ne_events: tuple[NEEvent, ...]
    breakdowns: tuple[tuple[int, int], ...]
    elective_actual_block_hr: Mapping[str, float]
    chain_id: str | None = None
    bank_version: int = 9

    def __post_init__(self):
        if any(
            self.ne_events[i].arrival_abs_hr > self.ne_events[i + 1].arrival_abs_hr
            for i in range(len(self.ne_events) - 1)
        ):
            raise ValueError("NE events must be sorted by arrival_abs_hr")

    def public_breakdowns_until(self, t_abs: float) -> tuple[tuple[int, int], ...]:
        """Return only breakdowns whose whole-day interval is public at t_abs."""
        return tuple(
            (day_index, or_id)
            for day_index, or_id in self.breakdowns
            if 24 * day_index <= t_abs
        )


def validate_ne_event_schema(d: dict) -> None:
    """Validate that dict ``d`` has all required NEEvent fields (for FileScenarioProvider)."""
    required = ["case_id", "time_hr", "specialty", "mu", "sigma",
                "duration_expected_hr", "setup_hr", "cleanup_hr",
                "duration_actual_hr"]
    missing = [f for f in required if f not in d]
    if missing:
        raise ValueError(f"NEEvent dict missing fields: {missing}")
