"""Elective deadlines missing in the baselines of I2-I5, prepared by tools/data_prep/build_elective_deadlines.py."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from ot_ppo import config


@lru_cache(maxsize=1)
def _table() -> dict[str, dict[str, tuple[int, float, float]]]:
    out: dict[str, dict] = {}
    for r in pd.read_csv(config.ELECTIVE_DEADLINES_FILE).itertuples():
        out.setdefault(r.instance_id, {})[r.case_id] = (r.category, r.mu, float(r.days_left_start))
    return out


def fill_missing_deadlines(loader, instance_id: str) -> int:
    """Fill ``days_left_start`` (last allowed day, counted from day 0) in memory; the baselines are not changed."""
    missing = [c for c in loader.cases if c.days_left_start != c.days_left_start]
    if not missing:
        return 0
    table = _table().get(instance_id, {})
    for c in missing:
        category, mu, days = table.get(c.case_id, (None, 0.0, 0.0))
        if category != c.urgency_category or abs(mu - c.mu) > 1e-6:
            raise ValueError(f"{c.case_id} has no matching deadline in {instance_id}")
        c.days_left_start = days
    return len(missing)
