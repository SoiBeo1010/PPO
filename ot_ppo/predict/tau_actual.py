"""'True' tau_s used ONLY as the target of the Gaussian Process (spec 4.3).

!!! LEAK GUARD !!!  This module reads ``actual_block_hr`` and the scenario's breakdowns.
It may be imported only by offline tools (``tools/gp/collect_gp_data.py``) and tests.
``predictor.py``, ``observation.py`` and ``week_env.py`` must never import it
(``test_G1_predict`` greps for this).

Method: copy the plan at time t, let every unfinished case run for its *actual* duration
(each case starts when its planned start, baseline start, its OR and its surgeon allow),
then run the same tuple search as the plan tau on the resulting actual busy intervals.
No NE case arriving after t is added: arrivals are already handled by lambda_s.
"""

from __future__ import annotations

import math

from ot_ppo import config
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.predict import tuple_table as tt
from ot_ppo.predict.resource_index import ResourceIndex


def actual_intervals(schedule: ScheduleState, t: float) -> list[tuple[int, int, float, float, float, str]]:
    """(or, surgeon, start, end, sigma, case_id) of every unfinished case under actual durations."""
    free_or: dict[int, float] = {}
    free_sg: dict[int, float] = {}
    out = []
    pending = []
    for c in schedule.all_cases():
        if c.status in (CaseStatus.CANCELLED, CaseStatus.COMPLETED):
            continue
        if c.or_id < 0 and c.surgeon_id < 0:
            continue
        if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
            end = max(t, c.start_actual_hr + c.actual_block_hr)
            out.append((c.or_id, c.surgeon_id, c.start_actual_hr, end, float(c.sigma), c.case_id))
            free_or[c.or_id] = max(free_or.get(c.or_id, t), end)
            free_sg[c.surgeon_id] = max(free_sg.get(c.surgeon_id, t), end)
        else:
            pending.append(c)
    for c in sorted(pending, key=lambda x: (x.start_planned_hr, x.case_id)):
        start = max(t, c.start_planned_hr, free_or.get(c.or_id, t), free_sg.get(c.surgeon_id, t))
        if c.case_type == CaseType.ELECTIVE:
            start = max(start, c.baseline_start_hr)
        end = start + c.actual_block_hr
        out.append((c.or_id, c.surgeon_id, start, end, float(c.sigma), c.case_id))
        free_or[c.or_id] = end
        free_sg[c.surgeon_id] = end
    return out


def compute_tau_actual(
    schedule: ScheduleState,
    t: float,
    breakdowns_by_day: dict[int, set[int]],
    static: StaticParams,
    ne_params,
    specialties: list[int] | None = None,
) -> dict[int, float]:
    """tau_real(s) for every specialty with lambda_s > 0 (or only ``specialties``)."""
    index = ResourceIndex.from_intervals(actual_intervals(schedule, t))
    out: dict[int, float] = {}
    for s in specialties or range(1, 28):
        tb = tt.build_specialty_table(s, t, index, static, ne_params, breakdowns_by_day)
        if tb is None:
            continue
        out[s] = float(tb.G.min() - t) if len(tb.G) else tt.LOOKAHEAD
    return out


def scenario_breakdowns_by_day(scenario) -> dict[int, set[int]]:
    """All breakdown days of the scenario (the 'true' future)."""
    by_day: dict[int, set[int]] = {}
    for day, or_id in scenario.breakdowns:
        by_day.setdefault(int(day), set()).add(int(or_id))
    return by_day


def compute_window_tau_actual(
    schedule: ScheduleState,
    t: float,
    breakdowns_truth_by_day: dict[int, set[int]],
    static: StaticParams,
    windows,
) -> list[float | None]:
    """True time until spot (r, h) becomes physically free (08B2 Part 1b).

    Replays ``actual_intervals(schedule, t)`` (no future NE arrivals added). For each window:
      - If OR ``w.or_id`` has a true breakdown on the day of ``w.a_plan``, returns ``None`` (window does not exist).
      - Otherwise ``end_real = max(actual_end(ahead_ids))`` (or 0 if none), and
        ``tau_real = max(w.seg_start, end_real) - t``.
    No opening-hours push is applied (closing / Sunday / broken-OR cuts belong to ``s_max`` / ``f_max``).
    """
    if not windows:
        return []
    actual_end = {cid: end for _, _, _, end, _, cid in actual_intervals(schedule, t)}
    out: list[float | None] = []
    for w in windows:
        day_w = int(math.floor(w.a_plan / 24.0))
        if w.or_id in breakdowns_truth_by_day.get(day_w, ()):
            out.append(None)
            continue
        end_real = float(w.seg_start)
        for cid in w.ahead_ids:
            end_val = actual_end.get(cid)
            if end_val is not None and end_val > end_real:
                end_real = end_val
        out.append(max(0.0, float(end_real - t)))
    return out
