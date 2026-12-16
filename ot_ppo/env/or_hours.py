"""Shared OR opening-hours rule for non-elective (NE) placement (Prompt 08A)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ot_ppo import config

EPS = 1e-9


@dataclass(frozen=True)
class ORDay:
    broken: frozenset[int]
    temporary: frozenset[int]
    activation: float
    sunday_or9: bool = False


def reserve_at(or_id, start, or_days=None):
    day = int(start // 24)
    plan = (or_days or {}).get(day)
    if plan and or_id in plan.broken:
        return False
    if plan and start >= plan.activation and (or_id in plan.temporary or (or_id == 9 and plan.sunday_or9)):
        return True
    return or_id in config.RESERVED_ORS and (day % 7 != 6 or or_id == 21)


def temporary_at(or_id, start, or_days):
    plan = or_days.get(int(start // 24))
    return bool(plan and or_id in plan.temporary and start >= plan.activation)


def ne_or_start_rule(or_id: int, g: float, d_bar: float, or_days=None) -> float:
    """Return ``g`` if OR ``or_id`` allows an NE case to start at ``g`` with expected block ``d_bar``;
    otherwise return the earliest time > ``g`` to retry (``math.inf`` if never feasible).
    """
    day = int(math.floor(g / 24.0))
    dow = day % 7
    tau = g - 24.0 * day
    plan = (or_days or {}).get(day)

    if plan and or_id in plan.broken:
        return 24.0 * (day + 1)
    if reserve_at(or_id, g, or_days):
        return g
    can_activate = plan and (or_id in plan.temporary or (or_id == 9 and plan.sunday_or9))

    if dow == 6 and or_id != 21:
        return plan.activation if can_activate else 24.0 * (day + 1)

    if config.NE_AFTER_HOURS_RESERVED_ONLY:
        if config.NE_REGULAR_FINISH_BY_CLOSE and d_bar > 10.0 + EPS:
            return plan.activation if can_activate else math.inf
        if tau >= 10.0:
            return plan.activation if can_activate else 24.0 * (day + 1)
        if config.NE_REGULAR_FINISH_BY_CLOSE and g + d_bar > 24.0 * day + 10.0 + EPS:
            return plan.activation if can_activate else 24.0 * (day + 1)

    return g
