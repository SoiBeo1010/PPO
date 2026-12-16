"""Action transitions m1 / m2 / m3 (v8 section 3.4b, report 4.1.2.3).

Prompt 04c: cancelled electives are re-planned by a fixed rule (v8 6b) immediately after m2/m3,
using ``replan_cancelled()``.  There are NO more List(C) decision points.

Time is absolute hours; the working day of day ``d`` is ``[24 d, 24 d + 10)`` (08:00-18:00 in report time).
Placed NE cases are fixed blocks: they are never moved or cancelled. Only PENDING electives (not started) are
moved or cancelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ot_ppo import config
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase
from ot_ppo.env.tuple_search import TupleInfo, find_G

CLOSE_TAU = 10.0      # 18:00 in the 08:00-based clock used everywhere in the environment
EPS = 1e-9


@dataclass
class ActionResult:
    strategy: int
    cancelled: list[WeekCase] = field(default_factory=list)      # electives cancelled by this action -> List(C)
    moved: list[str] = field(default_factory=list)               # case_ids shifted by m2


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------
def _place(case: WeekCase, info: TupleInfo) -> None:
    case.or_id = info.or_id
    case.surgeon_id = info.surgeon_id
    case.start_planned_hr = info.G
    case.end_planned_hr = info.G + case.expected_block_hr
    case.placed_start_hr = info.G
    case.status = CaseStatus.PENDING


def i_next(schedule: ScheduleState, info: TupleInfo) -> list[WeekCase]:
    """Pending electives sharing the OR or the surgeon of the tuple and overlapping [G, C) (report 4.1.2.3)."""
    return [
        x for x in schedule.pending_cases()
        if x.case_type == CaseType.ELECTIVE
        and (x.or_id == info.or_id or x.surgeon_id == info.surgeon_id)
        and info.G < x.end_planned_hr - EPS
        and x.start_planned_hr < info.C - EPS
    ]


def _cancel(case: WeekCase, by: str, t_now: float, **detail) -> None:
    case.status = CaseStatus.CANCELLED
    case.cancelled_by = by
    case.cancel_time_hr = t_now
    case.cancel_detail = detail


def apply_m1(schedule: ScheduleState, case: WeekCase, info: TupleInfo) -> WeekCase:
    """Insert p* at (r, h) from G; every elective keeps its time. Adds the case to the schedule."""
    if not info.m1_valid:
        raise ValueError("m1 is not valid for this tuple")
    _place(case, info)
    schedule.add(case)
    return case


# ----------------------------------------------------------------------------------------------------------
# m2: insert and shift
# ----------------------------------------------------------------------------------------------------------
def apply_m2(
    schedule: ScheduleState, case: WeekCase, info: TupleInfo, static, t_now: float,
    public_breakdowns: set[int],
) -> ActionResult:
    """Insert p* and shift every case of I_next by delta = max(0, O_r, O_h), then propagate the shift.

    A shifted elective is cancelled instead when its new start is >= 18:00 of its day, or its surgeon is not on duty
    at the new time, or its OR is publicly broken on the new day (constraints (iii), (iv), (vii)).
    """
    if not info.m2_valid:
        raise ValueError("m2 is not valid for this tuple")
    affected = i_next(schedule, info)
    old_start = {c.case_id: c.start_planned_hr for c in schedule.cases.values()}
    _place(case, info)
    schedule.add(case)
    result = ActionResult(strategy=1)
    delta = max(0.0, info.O_r, info.O_h)
    ctx = _Ctx(schedule, static, t_now, public_breakdowns, old_start, result)
    for e in sorted(affected, key=lambda c: (old_start[c.case_id], c.case_id)):
        ctx.move(e, old_start[e.case_id] + delta)
    ctx.cascade({e.case_id for e in affected} | ctx.neighbours(affected))
    return result


class _Ctx:
    """Shared state of one m2 transition: busy ledger by OR and by surgeon, the move rule and the cascade."""

    def __init__(self, schedule, static, t_now, public_breakdowns, old_start, result):
        self.schedule = schedule
        self.static = static
        self.t_now = t_now
        self.public = public_breakdowns
        self.old_start = old_start
        self.result = result
        self.by_or: dict[int, list[WeekCase]] = {}
        self.by_sg: dict[int, list[WeekCase]] = {}
        for c in schedule.cases.values():
            if c.status in (CaseStatus.CANCELLED, CaseStatus.COMPLETED) or c.or_id < 0:
                continue
            self.by_or.setdefault(c.or_id, []).append(c)
            self.by_sg.setdefault(c.surgeon_id, []).append(c)

    # -- ordering and blocks ---------------------------------------------------------------------------
    def key(self, c: WeekCase):
        return (self.old_start.get(c.case_id, c.start_planned_hr), c.case_id)

    @staticmethod
    def fixed(c: WeekCase) -> bool:
        return c.status == CaseStatus.RUNNING or c.case_type != CaseType.ELECTIVE

    def end_of(self, c: WeekCase) -> float:
        if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
            return max(self.t_now, c.start_actual_hr + c.expected_block_hr)
        return c.end_planned_hr

    def start_of(self, c: WeekCase) -> float:
        if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
            return c.start_actual_hr
        return c.start_planned_hr

    def related(self, c: WeekCase) -> list[WeekCase]:
        seen, out = {c.case_id}, []
        for lst in (self.by_or.get(c.or_id, ()), self.by_sg.get(c.surgeon_id, ())):
            for x in lst:
                if x.case_id not in seen and x.status not in (CaseStatus.CANCELLED, CaseStatus.COMPLETED):
                    seen.add(x.case_id)
                    out.append(x)
        return out

    def neighbours(self, cases) -> set[str]:
        ids: set[str] = set()
        for c in cases:
            ids.update(x.case_id for x in self.related(c))
        return ids

    # -- one move --------------------------------------------------------------------------------------
    def move(self, e: WeekCase, new_start: float) -> bool:
        """Shift an elective later. Returns True when it is cancelled instead of moved."""
        day = int(self.old_start.get(e.case_id, e.start_planned_hr) // 24)
        tau = new_start - 24.0 * day
        dow = day % 7
        if tau >= CLOSE_TAU - EPS:
            why = "closing"
        elif not on_duty_throughout_start(self.static, dow, e.surgeon_id, tau):
            why = "duty"
        elif day == int(self.t_now // 24) and e.or_id in self.public:
            why = "broken_or"
        else:
            why = None
        if why is not None:
            _cancel(e, "M2", self.t_now, reason=why, new_start=new_start, day=day, old_start=self.old_start.get(e.case_id))
            self.result.cancelled.append(e)
            return True
        e.start_planned_hr = new_start
        e.end_planned_hr = new_start + e.expected_block_hr
        e.placed_start_hr = new_start
        if e.case_id not in self.result.moved:
            self.result.moved.append(e.case_id)
        return False

    # -- chain delay -----------------------------------------------------------------------------------
    def cascade(self, dirty: set[str]) -> None:
        for _ in range(100000):
            todo = [
                c for c in self.schedule.pending_cases()
                if c.case_id in dirty and c.case_type == CaseType.ELECTIVE and c.status == CaseStatus.PENDING
            ]
            if not todo:
                return
            dirty = set()
            for e in sorted(todo, key=self.key):
                if e.status == CaseStatus.CANCELLED:
                    continue
                need = e.start_planned_hr
                for c in self.related(e):
                    if (
                        e.start_planned_hr < self.end_of(c) - EPS
                        and self.start_of(c) < e.end_planned_hr - EPS
                        and (self.fixed(c) or self.key(c) < self.key(e))
                    ):
                        need = max(need, self.end_of(c))
                if need > e.start_planned_hr + EPS:
                    if not self.move(e, need):
                        dirty.update(self.neighbours([e]))
        raise RuntimeError("m2 propagation did not terminate")


def on_duty_throughout_start(static, dow: int, surgeon_id: int, tau: float) -> bool:
    """Constraint (iii): on duty in the half-day that contains the new start (08:00-13:00 morning, then afternoon)."""
    if tau < 5.0:
        return static.surgeon_avail_morn(dow, surgeon_id)
    if tau < CLOSE_TAU:
        return static.surgeon_avail_aft(dow, surgeon_id)
    return False


# ----------------------------------------------------------------------------------------------------------
# m3: insert and cancel
# ----------------------------------------------------------------------------------------------------------
def apply_m3(schedule: ScheduleState, case: WeekCase, info: TupleInfo, t_now: float) -> ActionResult:
    """Insert p* and cancel p_c = argmin baseline start over I_next (valid only when I_next = {p_c})."""
    if not info.m3_valid:
        raise ValueError("m3 is not valid for this tuple")
    affected = i_next(schedule, info)
    if len(affected) != 1:
        raise ValueError("m3 needs exactly one overlapping elective")
    p_c = min(affected, key=lambda c: (c.baseline_start_hr, c.case_id))
    _cancel(
        p_c, "M3", t_now, reason="earliest_baseline", i_next=[x.case_id for x in affected],
        i_next_baselines=[x.baseline_start_hr for x in affected], baseline=p_c.baseline_start_hr,
    )
    _place(case, info)
    schedule.add(case)
    result = ActionResult(strategy=2)
    result.cancelled.append(p_c)
    return result


def on_duty_throughout(static, dow: int, surgeon_id: int, tau_start: float, duration_hr: float) -> bool:
    """C2 rule 5: surgeon must be on duty throughout [tau_start, tau_start + duration_hr] in [0, 10]."""
    tau_end = tau_start + duration_hr
    if tau_start < -EPS or tau_end > CLOSE_TAU + EPS:
        return False
    morn_py = getattr(static, "_morn_py", None)
    if morn_py is not None:
        if tau_start < 5.0 - EPS and not morn_py[dow][surgeon_id]:
            return False
        if tau_end > 5.0 + EPS and not static._aft_py[dow][surgeon_id]:
            return False
        return True
    if tau_start < 5.0 - EPS and not static.surgeon_avail_morn(dow, surgeon_id):
        return False
    if tau_end > 5.0 + EPS and not static.surgeon_avail_aft(dow, surgeon_id):
        return False
    return True


# ----------------------------------------------------------------------------------------------------------
# Part C (Prompt 04c): fixed re-plan rule 6b of v8 3.2 step 5
# ----------------------------------------------------------------------------------------------------------
def replan_cancelled(
    cancelled: list[WeekCase],
    schedule: ScheduleState,
    static,
    t_now: float,
    t0: float,
    public_breakdowns: set[int],
) -> dict[str, tuple[WeekCase | None, str]]:
    """Fixed re-plan of cancelled electives (v8 rule 6b).

    For each cancelled case (processed in baseline order):
      - Try days d = next_working_day, d+1, d+2, ... within [t0, t0+264).
      - Surgeon: original surgeon of the cancelled case.
      - OR: regular ORs (not 9/21) equipped for the specialty, not broken.
      - G = find_G(require_gap=True) from max(24*d, t_cancel+notice), must satisfy
        24*d <= G and G + d_p <= 24*d + 10  (finish before 18:00).
      - Surgeon on duty throughout: before 13:00 per Avail_Morn, from 13:00 per Avail_Aft.
      - Pick smallest G; ties broken by smallest OR id.
      - On success: create "<id>~R" case (ELECTIVE, PENDING) and add to schedule.
      - On failure: case stays in List(C) as "unplaced" with reason.

    Returns mapping from cancelled case_id -> (newly created ~R WeekCase or None, reason).
    """
    result: dict[str, tuple[WeekCase | None, str]] = {}
    for c in sorted(cancelled, key=lambda x: (x.baseline_start_hr, x.case_id)):
        rp_case, reason = _try_replan_one(c, schedule, static, t_now, t0, public_breakdowns)
        result[c.case_id] = (rp_case, reason)
        if rp_case is not None:
            schedule.add(rp_case)
    return result


def _next_working_day_abs(cancel_abs_hr: float) -> float:
    """Return 08:00 absolute of the first working day (Mon-Sat, not Sunday) after the cancel day."""
    cancel_day = int(cancel_abs_hr // 24)
    d = cancel_day + 1
    while d % 7 >= config.ELECTIVE_DAYS_PER_WEEK:
        d += 1
    return float(24 * d)


def _try_replan_one(
    c: WeekCase,
    schedule: ScheduleState,
    static,
    t_now: float,
    t0: float,
    public_breakdowns: set[int],
) -> tuple[WeekCase | None, str]:
    """Try every working day within the loaded window; return (new WeekCase or None, outcome/reason)."""
    t_cancel = c.cancel_time_hr if c.cancel_time_hr is not None else t_now
    notice = c.notice_required_hr
    t0_sched = _next_working_day_abs(t_cancel)
    window_end = t0 + 264.0

    or_ids = sorted(
        r for r in range(1, 22)
        if r not in (9, 21) and static.or_equipped(c.specialty, r)
    )
    surgeon_id = c.surgeon_id

    best_g: float | None = None
    best_or: int | None = None
    best_day: int | None = None

    tried_any_day = False
    any_duty_day = False
    any_after_notice = False

    d_abs = t0_sched
    while d_abs < window_end - EPS:
        day = int(d_abs // 24)
        if day % 7 >= config.ELECTIVE_DAYS_PER_WEEK:
            d_abs += 24.0
            continue
        tried_any_day = True
        dow = day % 7
        if not (static.surgeon_avail_morn(dow, surgeon_id) or static.surgeon_avail_aft(dow, surgeon_id)):
            d_abs += 24.0
            continue
        any_duty_day = True

        min_start_abs = max(d_abs, t_cancel + notice)
        if min_start_abs + c.expected_block_hr > 24.0 * day + CLOSE_TAU + EPS:
            d_abs += 24.0
            continue
        any_after_notice = True

        # Only breakdowns for day == int(t_now // 24) are public; future days have no public breakdowns yet.
        day_bd = public_breakdowns if day == int(t_now // 24) else set()

        for or_id in or_ids:
            if or_id in day_bd:
                continue
            g = find_G(
                or_id, surgeon_id, min_start_abs, c.expected_block_hr,
                schedule, static, day_bd, require_gap=True,
            )
            if g is None:
                continue
            g_day = int(g // 24)
            if g_day != day:
                continue
            g_tau = g - 24.0 * day
            if g + c.expected_block_hr > 24.0 * day + CLOSE_TAU + EPS:
                continue
            if not on_duty_throughout(static, dow, surgeon_id, g_tau, c.expected_block_hr):
                continue
            if best_g is None or g < best_g - EPS or (abs(g - best_g) < EPS and or_id < best_or):
                best_g = g
                best_or = or_id
                best_day = day

        if best_g is not None and best_day == day:
            break

        d_abs += 24.0

    if best_g is None:
        if not tried_any_day:
            return None, "no_days_in_window"
        if not any_duty_day:
            return None, "surgeon_off_duty"
        if not any_after_notice:
            return None, "notice"
        return None, "no_gap"

    rp_id = f"{c.case_id}~R"
    rp = WeekCase(
        case_id=rp_id,
        case_type=CaseType.ELECTIVE,
        specialty=c.specialty,
        or_id=best_or,
        surgeon_id=surgeon_id,
        arrival_abs_hr=best_g,
        start_planned_hr=best_g,
        end_planned_hr=best_g + c.expected_block_hr,
        baseline_start_hr=best_g,
        expected_block_hr=c.expected_block_hr,
        actual_block_hr=c.actual_block_hr,
        mu=c.mu,
        sigma=c.sigma,
        setup_hr=c.setup_hr,
        cleanup_hr=c.cleanup_hr,
        notice_required_hr=c.notice_required_hr,
        urgency_category=c.urgency_category,
        days_left_start=c.days_left_start,
        cancel_time_hr=t_cancel,
        rescheduled_from=c.case_id,
        status=CaseStatus.PENDING,
    )
    return rp, "replanned"


# ----------------------------------------------------------------------------------------------------------
def apply_action(
    schedule: ScheduleState, case: WeekCase, info: TupleInfo, strategy: int, static, t_now: float,
    public_breakdowns: set[int],
) -> ActionResult:
    """Apply (tuple, strategy). Cancelled electives are returned in ``result.cancelled``.
    The environment calls ``replan_cancelled()`` immediately after to apply the fixed rule 6b.
    """
    if strategy == 0:
        apply_m1(schedule, case, info)
        return ActionResult(strategy=0)
    if strategy == 1:
        return apply_m2(schedule, case, info, static, t_now, public_breakdowns)
    return apply_m3(schedule, case, info, t_now)
