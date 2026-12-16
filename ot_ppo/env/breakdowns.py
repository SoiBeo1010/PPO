"""v8 OR breakdown publication and BREAKDOWN_NE conversion."""

from __future__ import annotations

from ot_ppo.env.schedule_state import ScheduleState, CaseStatus, CaseType, WeekCase
from ot_ppo.scenario.schema import WeekScenario
from ot_ppo import config
from ot_ppo.env.or_hours import ORDay


def plan_or_day(static, day, broken, ne_rates):
    """Choose temporary rooms without looking ahead to cases or failures."""
    delay = config.RESERVE_ACTIVATION_HR
    if not 0 <= delay < 24:
        raise ValueError("RESERVE_ACTIVATION_HR must be in [0, 24)")
    candidates = set(range(1, 22)) - set(config.RESERVED_ORS) - broken
    specialties = set(range(1, 28))
    equipment = {r: {s for s in specialties if static.or_equipped(s, r)} for r in candidates}

    def best(needed):
        return min(candidates, key=lambda r: (
            -len(equipment[r] & needed),
            -sum(ne_rates.get(s, 0.) for s in sorted(equipment[r] & needed)),
            r,
        ))

    selected = set()
    if 21 in broken:
        needed = {s for s in specialties if 9 in broken or not static.or_equipped(s, 9)}
        while candidates and needed:
            room = best(needed)
            coverage = equipment[room] & needed
            if not coverage:
                break
            selected.add(room)
            candidates.remove(room)
            needed -= coverage
    elif 9 in broken and day % 7 != 6 and candidates:
        selected.add(best(specialties))
    return ORDay(frozenset(broken), frozenset(selected), 24 * day + delay, day % 7 == 6 and 21 in broken)


def breakdowns_at(scenario: WeekScenario, day_index: int) -> set[int]:
    return {or_id for d, or_id in scenario.breakdowns if d == day_index}


def apply_morning_breakdowns(
    schedule: ScheduleState,
    scenario: WeekScenario,
    day_index: int,
    public_breakdowns: set[int],
) -> tuple[list[WeekCase], list[WeekCase]]:
    """Convert elective cases on broken ORs and displace pending NE cases."""
    public_breakdowns.update(breakdowns_at(scenario, day_index))
    breakdown_ne = []
    displaced = []
    day_start = 24.0 * day_index
    day_end = day_start + 24.0

    for case in list(schedule.pending_cases()):
        # an elective of that day, or one pushed into that day by a chain delay (the DES settles at 24 d - 1e-6)
        if case.case_type == CaseType.ELECTIVE and (
            int(case.baseline_start_hr // 24) == day_index or day_start - 1e-5 <= case.start_planned_hr < day_end
        ):
            if case.or_id in public_breakdowns:
                case.status = CaseStatus.CANCELLED
                case.cancelled_by = "BREAKDOWN"
                ne = WeekCase(
                    case_id=f"BREAKDOWN_NE_{case.case_id}",
                    case_type=CaseType.BREAKDOWN_NE,
                    specialty=case.specialty,
                    or_id=-1,
                    surgeon_id=-1,
                    arrival_abs_hr=day_start,
                    start_planned_hr=day_start,
                    end_planned_hr=day_start + case.expected_block_hr,
                    baseline_start_hr=day_start,
                    expected_block_hr=case.expected_block_hr,
                    actual_block_hr=case.actual_block_hr,
                    mu=case.mu,
                    sigma=case.sigma,
                    setup_hr=case.setup_hr,
                    cleanup_hr=case.cleanup_hr,
                    displaced_by_breakdown=False,
                    # reward v3: a_e = max(08:00 of the breakdown day, original planned start)
                    orig_arrival_abs_hr=max(day_start, case.baseline_start_hr),
                )
                breakdown_ne.append(ne)
        elif case.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE):
            if case.or_id in public_breakdowns and day_start <= case.start_planned_hr < day_end:
                # pending_cases() only returns PENDING cases, so RUNNING/COMPLETED are never displaced.
                # Remove from the schedule so the caller can re-place it (schedule.add) without a
                # duplicate case_id; the caller re-queues it as a new decision point.
                del schedule.cases[case.case_id]
                case.status = CaseStatus.PENDING
                case.displaced_by_breakdown = True
                case.or_id = -1
                case.surgeon_id = -1
                if case.orig_arrival_abs_hr is None:
                    case.orig_arrival_abs_hr = case.arrival_abs_hr
                case.arrival_abs_hr = day_start
                case.baseline_start_hr = day_start
                case.start_planned_hr = day_start
                case.end_planned_hr = day_start + case.expected_block_hr
                case.start_actual_hr = None
                case.end_actual_hr = None
                displaced.append(case)
    return breakdown_ne, displaced
