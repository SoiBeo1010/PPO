"""Rolling weekly re-planning of the elective baseline with Algorithm 1.

Start    : plan the whole initial waiting list (same result as run_baseline.py).
End of w : lock week w as operated (cases listed in --returned go back to the waiting list), add the elective
           requests received during week w, and re-plan every case that has not been operated, from week w + 1 on.

Policies (--policy):
  freeze_fill (default): the next week keeps its announced schedule; its free gaps are filled by due date (EDD) with
                waiting cases that get NoticeRequired hours of notice counted from now; later weeks are re-planned.
                A case planned after its due date may be given to another surgeon of the same specialty, in a slot
                that is free in the plan, only if that makes it earlier (reassigned.csv keeps the original surgeon).
                Cases still late are listed in due_risk.csv with a possible swap (a frozen case of the same surgeon
                that can wait). Nothing frozen is moved automatically, except by the simulated week itself:
                advance(moved=...) keeps the new slots chosen by the environment (m2 shift, rule 6b).
  full        : every case that has not been operated is re-planned, next week included.

The planner is baseline.simulate_full_dataset(mode="weekly_plan"), unchanged: each call plans one week and the
remaining cases move to the next one. Only information known at the planning time is used: no OR breakdowns, no
actual durations, no cancellation flags. A new request is planned only in weeks that start at least
NoticeRequired hours after its arrival. ArrivalTime of requests = real hours since Monday 08:00 of week 1.

    python tools/baseline/rolling_replan.py init
    python tools/baseline/rolling_replan.py advance  --requests new.csv [--returned not_operated.csv]
    python tools/baseline/rolling_replan.py simulate --requests mc_sample_weeks.csv --weeks 20

State (data_processed/baseline/rolling): pool.csv (waiting), plan.csv (planned, not operated), review.csv (cannot be
planned, with the reason), due_risk.csv, reassigned.csv, executed.csv (locked weeks), history.csv. Known_Week = first week in which the slot
of a case is known (frozen next-week cases: the week before; gap fillers: the week itself).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import baseline  # noqa: E402

DATA = ROOT / "data_processed" / "baseline" / "data"
STATE = ROOT / "data_processed" / "baseline" / "rolling"
WEEK_HR = 168.0
HIDDEN = ["Duration (Actual)", "Will Cancel?"]       # never shown to the planner
REQUEST_COLS = ["ArrivalTime", "Category", "SpecialtyNum", "SurgeonNum", "Mu", "Sigma", "Duration (Expected)",
                "NoticeRequired (hours)", "CleanUp (hours)", "SetUp (hours)"]
MAX_HORIZON = 60
BLOCKED = {"MISSING_SURGEON", "NO_COMPATIBLE_OR", "SURGEON_NOT_ELIGIBLE", "DURATION_EXCEEDS_DAY",
           "SURGEON_OFF_ALL_WEEK"}


def initial_pool(waitlist: pd.DataFrame) -> pd.DataFrame:
    pool = waitlist.drop(columns=HIDDEN, errors="ignore").copy()
    pool["Ready_Abs_hr"] = 0.0
    pool["Arrival_Abs_hr"] = np.nan
    return pool


def requests_to_pool(requests: pd.DataFrame, week: int) -> pd.DataFrame:
    """Requests of one week in the waiting-list schema (due date in days from day 0)."""
    missing = [c for c in REQUEST_COLS if c not in requests.columns]
    if missing:
        raise ValueError(f"Requests are missing columns: {missing}")
    r = requests.copy()
    num = r[REQUEST_COLS].apply(pd.to_numeric, errors="coerce")
    if num.isna().any().any():
        raise ValueError(f"Requests contain non-numeric values in {num.columns[num.isna().any()].tolist()}")
    r[REQUEST_COLS] = num
    lo, hi = (week - 1) * WEEK_HR, week * WEEK_HR
    if not r["ArrivalTime"].between(lo, hi, inclusive="left").all():
        raise ValueError(f"Requests of week {week} must have ArrivalTime in [{lo}, {hi})")
    if "Elective?" in r and not pd.to_numeric(r["Elective?"]).eq(1).all():
        raise ValueError("Requests must contain elective cases only")
    if not r["Category"].isin(baseline.CATEGORY_DUE_DAYS).all():
        raise ValueError("Category must be 1, 2 or 3")
    r = r.sort_values("ArrivalTime", kind="stable").reset_index(drop=True)
    if "Case_ID" not in r:
        r["Case_ID"] = [f"REQ_{week:02d}_{i + 1:04d}" for i in range(len(r))]
    waited = pd.to_numeric(r["DaysWaiting"]) if "DaysWaiting" in r else 0.0
    out = r[["Case_ID", *REQUEST_COLS[1:]]].copy()
    out["PatientType"] = "Elective"
    out["DaysWaiting"] = waited
    out["Due_Date_Days"] = r["ArrivalTime"] / 24.0 + r["Category"].map(baseline.CATEGORY_DUE_DAYS) - waited
    out["DaysLeftStart"] = out["Due_Date_Days"]
    out["Duration_Total_hr"] = r["Duration (Expected)"] + r["SetUp (hours)"] + r["CleanUp (hours)"]
    out["Arrival_Abs_hr"] = r["ArrivalTime"]
    out["Ready_Abs_hr"] = r["ArrivalTime"] + r["NoticeRequired (hours)"]
    return out


def _plan_one_week(pool: pd.DataFrame, week: int, work: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Baseline_Plan rows with global days, Unscheduled rows) of one week."""
    offset = (week - 1) * 7
    waitlist = pool.copy()
    waitlist["Due_Date_Days"] -= offset
    arrivals = pd.DataFrame(columns=["Case_ID", "ArrivalTime", "Elective?", "SpecialtyNum", "SurgeonNum", "Category",
                                     "Mu", "Sigma", "Duration (expected)", "NoticeRequired (hours)",
                                     "CleanUp (hours)", "SetUp (hours)"])
    with pd.ExcelWriter(work / "cleaned_patient_schedule.xlsx") as writer:
        waitlist.to_excel(writer, sheet_name="WaitList", index=False)
        arrivals.to_excel(writer, sheet_name="Arrivals", index=False)
        pd.DataFrame(columns=["Day", "Number Cancelled", "OR"]).to_excel(writer, sheet_name="ORBreakdowns", index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        baseline.simulate_full_dataset(
            base_dir=str(work), mode="weekly_plan", output_excel="week.xlsx",
            handoff_json=str(work / "handoff.json"), waitlist_state_path=str(work / "state.json"),
            reset_handoff_queue=True,
        )
    tables = pd.read_excel(work / "week.xlsx", sheet_name=["Validation", "Baseline_Plan", "Unscheduled_Electives"])
    hard = tables["Validation"].query("Check_Type == 'HARD'")
    if not hard.Result.eq("PASS").all():
        raise RuntimeError(f"Week {week} failed hard validation: {hard[hard.Result != 'PASS'].Check.tolist()}")
    plan = tables["Baseline_Plan"].copy()
    plan["Day_Index"] += offset
    plan.insert(0, "Week_ID", week)
    return plan, tables["Unscheduled_Electives"]


def replan(pool: pd.DataFrame, first_week: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plan the whole pool from first_week on. Returns (plan, cases Algorithm 1 cannot place)."""
    remaining = pool.copy()
    plans, review = [], {}
    with tempfile.TemporaryDirectory(prefix="rolling_") as directory:
        work = Path(directory)
        static = "StaticParameters_Formatted.xlsx"
        (work / static).write_bytes((DATA / static).read_bytes())
        for week in range(first_week, first_week + MAX_HORIZON):
            if remaining.empty:
                break
            ready = remaining[remaining["Ready_Abs_hr"] <= (week - 1) * WEEK_HR]
            if ready.empty:
                continue
            plan, unscheduled = _plan_one_week(ready, week, work)
            plans.append(plan)
            for _, u in unscheduled.iterrows():
                if str(u["Feasibility_Screen"]) in BLOCKED:
                    review[u["Case_ID"]] = str(u["Feasibility_Screen"])
            remaining = remaining[~remaining["Case_ID"].isin(set(plan["Case_ID"]) | set(review))]
            if plan.empty and len(ready) >= len(remaining):
                break                                     # nothing can be placed any more
    rows = list(review.items()) + [(c, "NO_SLOT_IN_HORIZON") for c in remaining["Case_ID"]]
    plan = pd.concat(plans, ignore_index=True) if plans else pd.DataFrame(columns=["Week_ID", "Case_ID"])
    return plan, pd.DataFrame(rows, columns=["Case_ID", "Reason"])


def _surgeon_idx(name: str) -> int:
    return int(str(name).split("_")[1]) - 1


def _week_schedulers(planned: pd.DataFrame, week: int, static) -> dict:
    """One Algorithm1Scheduler per day (Monday-Saturday) of a week, with the planned cases as busy intervals."""
    O_rc_df, E_ph_df, morn, aft = static
    O_rc, E_ph = O_rc_df.values.astype(int), E_ph_df.values.astype(int)
    first_day = (week - 1) * 7
    schedulers = {}
    for d in range(6):
        name = baseline.DAYS_OF_WEEK[d]
        release, windows = {}, {}
        for h in range(E_ph.shape[0]):
            m, a = morn.loc[name, f"Surgeon_{h + 1}"] == 1, aft.loc[name, f"Surgeon_{h + 1}"] == 1
            windows[h] = (0.0 if m else 5.0, 10.0 if a else 5.0) if m or a else None
            release[h] = windows[h][0] if windows[h] else float("inf")
        rooms = [baseline.OperatingRoom(o) for o in O_rc_df.index if o not in baseline.NE_RESERVED_OR_IDS]
        sched = baseline.Algorithm1Scheduler(rooms, [], [], release, O_rc, E_ph, surgeon_work_windows=windows)
        for _, f in planned[planned["Day_Index"] == first_day + d].iterrows():
            slot = (float(f["Start_Time_hr"]), float(f["End_Time_hr"]))
            sched.working_ors[f["Scheduled_OR"]].busy_intervals.append(slot)
            sched.surgeon_busy_intervals.setdefault(_surgeon_idx(f["Scheduled_Surgeon"]), []).append(slot)
        schedulers[d] = sched
    return schedulers


def _load_static():
    return baseline.load_clean_static_parameters(str(DATA / "StaticParameters_Formatted.xlsx"))


def fill_gaps(frozen: pd.DataFrame, waiting: pd.DataFrame, week: int) -> pd.DataFrame:
    """Insert waiting cases, earliest due date first, in the free slots of a frozen week (surgeon and OR rules of
    Algorithm 1). Returns the inserted rows only; frozen rows are never touched."""
    static = _load_static()
    E_ph = static[1].values.astype(int)
    now, first_day = (week - 1) * WEEK_HR, (week - 1) * 7
    schedulers = _week_schedulers(frozen, week, static)
    inserted = []
    for _, c in waiting.sort_values("Due_Date_Days", kind="stable").iterrows():
        s, h, dur = int(c["SpecialtyNum"]) - 1, int(c["SurgeonNum"]) - 1, float(c["Duration_Total_hr"])
        if not (0 <= h < E_ph.shape[0] and E_ph[h, s] == 1):
            continue
        earliest = max(float(c["Ready_Abs_hr"]), now + float(c["NoticeRequired (hours)"]))
        for d, sched in schedulers.items():
            if sched.surgeon_work_windows[h] is None:
                continue
            options = []
            for or_id, room in sched.working_ors.items():
                if sched._is_or_equipped(room, s):
                    start = sched._earliest_feasible_start(room, h, dur, max(0.0, earliest - 24.0 * (first_day + d)))
                    if start is not None:
                        options.append((start, int(or_id.split("_")[1]), room))
            if not options:
                continue
            start, _, room = min(options, key=lambda o: o[:2])
            slot = (start, start + dur)
            room.busy_intervals.append(slot)
            sched.surgeon_busy_intervals.setdefault(h, []).append(slot)
            inserted.append({
                "Week_ID": week, "Day_Index": first_day + d, "Day_Of_Week": baseline.DAYS_OF_WEEK[d],
                "Case_ID": c["Case_ID"], "Patient_Type": "Elective", "Specialty": f"Specialty_{s + 1}",
                "Source": "WAITLIST", "Assigned_OR": room.or_id, "Scheduled_OR": room.or_id,
                "Scheduled_Surgeon": f"Surgeon_{h + 1}", "Start_Time_hr": start, "End_Time_hr": start + dur,
                "Clock_HHMM": baseline.format_clock_hhmm(start), "Start_Clock_HHMM": baseline.format_clock_hhmm(start),
                "End_Clock_HHMM": baseline.format_clock_hhmm(start + dur), "Duration_hr": dur, "Disrupted": False,
            })
            break
    return pd.DataFrame(inserted)


def reassign_late(plan: pd.DataFrame, pool: pd.DataFrame, frozen_ids: set, week: int) -> pd.DataFrame:
    """Give the cases planned after their due date to another surgeon of the same specialty when a free slot makes
    them earlier. ``week`` is the next week. No other case moves; frozen cases are never touched. EDD order; the
    earliest slot wins, then the surgeon with the fewest booked hours that week."""
    plan = plan.copy()
    info = pool.set_index("Case_ID")
    plan["Due"] = info["Due_Date_Days"].reindex(plan["Case_ID"]).to_numpy()
    late = plan[(plan["Day_Index"] > plan["Due"]) & ~plan["Case_ID"].isin(frozen_ids)].sort_values("Due", kind="stable")
    if late.empty:
        return plan.drop(columns="Due")
    static = _load_static()
    E_ph = static[1].values.astype(int)
    now = (week - 1) * WEEK_HR
    cache: dict[int, dict] = {}
    for idx, r in late.iterrows():
        c = info.loc[r["Case_ID"]]
        s, dur = int(c["SpecialtyNum"]) - 1, float(c["Duration_Total_hr"])
        original = int(c["SurgeonNum"]) - 1
        earliest = max(float(c["Ready_Abs_hr"]), now + float(c["NoticeRequired (hours)"]))
        others = [h for h in range(E_ph.shape[0]) if E_ph[h, s] == 1 and h != original]
        best = None
        for wk in range(week, int(r["Week_ID"]) + 1):
            if wk not in cache:
                cache[wk] = _week_schedulers(plan[plan["Week_ID"] == wk], wk, static)
            for d, sched in cache[wk].items():
                day = (wk - 1) * 7 + d
                if day >= r["Day_Index"]:
                    break
                for h in others:
                    if sched.surgeon_work_windows[h] is None:
                        continue
                    for or_id, room in sched.working_ors.items():
                        if not sched._is_or_equipped(room, s):
                            continue
                        start = sched._earliest_feasible_start(room, h, dur, max(0.0, earliest - 24.0 * day))
                        if start is not None:
                            load = sum(b - a for x in cache[wk].values() for a, b in x.surgeon_busy_intervals.get(h, []))
                            key = (day, start, load, h, int(or_id.split("_")[1]))
                            if best is None or key < best[0]:
                                best = (key, wk, d, h, or_id)
                if best is not None:
                    break
            if best is not None:
                break
        if best is None:
            continue
        (day, start, *_), wk, d, h, or_id = best
        old_slot = (float(r["Start_Time_hr"]), float(r["End_Time_hr"]))
        old_wk = int(r["Week_ID"])
        if old_wk in cache:
            old = cache[old_wk][int(r["Day_Index"]) % 7]
            old.working_ors[r["Scheduled_OR"]].busy_intervals.remove(old_slot)
            old.surgeon_busy_intervals[_surgeon_idx(r["Scheduled_Surgeon"])].remove(old_slot)
        slot = (start, start + dur)
        cache[wk][d].working_ors[or_id].busy_intervals.append(slot)
        cache[wk][d].surgeon_busy_intervals.setdefault(h, []).append(slot)
        for col, val in {
            "Week_ID": wk, "Day_Index": day, "Day_Of_Week": baseline.DAYS_OF_WEEK[d], "Assigned_OR": or_id,
            "Scheduled_OR": or_id, "Scheduled_Surgeon": f"Surgeon_{h + 1}", "Start_Time_hr": start,
            "End_Time_hr": start + dur, "Clock_HHMM": baseline.format_clock_hhmm(start),
            "Start_Clock_HHMM": baseline.format_clock_hhmm(start),
            "End_Clock_HHMM": baseline.format_clock_hhmm(start + dur),
            "Original_Surgeon": f"Surgeon_{original + 1}",
        }.items():
            plan.loc[idx, col] = val
    return plan.drop(columns="Due")


def due_risk(plan: pd.DataFrame, pool: pd.DataFrame, frozen: pd.DataFrame, week: int) -> pd.DataFrame:
    """Waiting cases planned after their due date, with a frozen case that could give up its slot (advice only).

    A swap candidate has the same surgeon and specialty, a slot that is long enough, on time and late enough for the
    notice, and a due date after the end of the following week, so that it can be re-planned without being late."""
    info = pool.set_index("Case_ID")
    first_day = (week - 1) * 7
    rows, used = [], set()
    if len(plan):
        late = plan.assign(Due=info["Due_Date_Days"].reindex(plan["Case_ID"]).to_numpy())
        late = late[(late["Day_Index"] > late["Due"]) & ~late["Case_ID"].isin(set(frozen["Case_ID"]))]
        for _, r in late.sort_values("Due").iterrows():
            c = info.loc[r["Case_ID"]]
            ready = max(float(c["Ready_Abs_hr"]), (week - 1) * WEEK_HR + float(c["NoticeRequired (hours)"]))
            swap = ""
            same = frozen[(frozen["Scheduled_Surgeon"] == r["Scheduled_Surgeon"])
                          & (frozen["Specialty"] == r["Specialty"])] if len(frozen) else frozen
            for _, f in same.iterrows():
                if (f["Case_ID"] not in used and f["Duration_hr"] >= r["Duration_hr"] and f["Day_Index"] <= r["Due"]
                        and f["Day_Index"] * 24.0 + f["Start_Time_hr"] >= ready
                        and info.loc[f["Case_ID"], "Due_Date_Days"] > first_day + 14):
                    swap = f["Case_ID"]
                    used.add(swap)
                    break
            rows.append({"Case_ID": r["Case_ID"], "Category": c["Category"], "Surgeon": r["Scheduled_Surgeon"],
                         "Due_Day": r["Due"], "Planned_Day": r["Day_Index"], "Days_Late": r["Day_Index"] - r["Due"],
                         "Already_Overdue": bool(r["Due"] < first_day), "Swap_Candidate": swap})
    return pd.DataFrame(rows, columns=["Case_ID", "Category", "Surgeon", "Due_Day", "Planned_Day", "Days_Late",
                                       "Already_Overdue", "Swap_Candidate"])


def check_plan(plan: pd.DataFrame, pool: pd.DataFrame, first_week: int) -> None:
    """Independent checks of a whole plan."""
    if plan.empty:
        return
    if plan["Case_ID"].duplicated().any():
        raise RuntimeError("A case is planned twice")
    if int(plan["Week_ID"].min()) < first_week:
        raise RuntimeError("A case is planned in a locked week")
    if plan["Day_Index"].mod(7).eq(6).any() or plan["Scheduled_OR"].isin(baseline.NE_RESERVED_OR_IDS).any():
        raise RuntimeError("Sunday or reserved OR used")
    regular = plan[~plan["Moved_By_Env"].eq(True)] if "Moved_By_Env" in plan else plan
    if plan["Start_Time_hr"].lt(-1e-9).any() or regular["End_Time_hr"].gt(10 + 1e-9).any():  # m2 may shift past 18:00
        raise RuntimeError("A case is outside 08:00-18:00")
    ready = pool.set_index("Case_ID")["Ready_Abs_hr"].reindex(plan["Case_ID"]).to_numpy()
    if (plan["Day_Index"].to_numpy() * 24.0 + plan["Start_Time_hr"].to_numpy() < ready - 1e-9).any():
        raise RuntimeError("NoticeRequired violated")
    for key in ("Scheduled_OR", "Scheduled_Surgeon"):
        s = plan.sort_values([key, "Day_Index", "Start_Time_hr"])
        same = s[key].eq(s[key].shift()) & s["Day_Index"].eq(s["Day_Index"].shift())
        if (same & (s["Start_Time_hr"] < s["End_Time_hr"].shift() - 1e-6)).any():
            raise RuntimeError(f"Overlap on {key}")


class Rolling:
    """Waiting list + current plan + operated weeks."""

    def __init__(self, pool, plan, review, executed, current_week, history, risk=None):
        self.risk = due_risk(plan, pool, plan.iloc[0:0], current_week) if risk is None else risk
        self.pool, self.plan, self.review = pool, plan, review
        self.executed, self.current_week, self.history = executed, current_week, history

    @classmethod
    def start(cls, waitlist: pd.DataFrame) -> "Rolling":
        pool = initial_pool(waitlist)
        plan, review = replan(pool, 1)
        check_plan(plan, pool, 1)
        plan["Known_Week"] = plan["Week_ID"]
        roll = cls(pool, plan, review, plan.iloc[0:0].copy(), 1, [])
        roll._log(0, 0, 0, 0, 0, 0, 0)
        return roll

    def _log(self, closed, operated, new, frozen, filled, moved, moved_next):
        self.history.append({
            "Closed_Week": closed, "Operated": operated, "New_Requests": new, "Waiting_After": len(self.pool),
            "Planned": len(self.plan), "Needs_Review": len(self.review),
            "Last_Planned_Week": int(self.plan["Week_ID"].max()) if len(self.plan) else 0,
            "Frozen_Next_Week": frozen, "Filled_Next_Week": filled, "Moved_Cases": moved,
            "Moved_From_Next_Week": moved_next, "Planned_Late": len(self.risk),
            "Planned_Late_Avoidable": int((~self.risk["Already_Overdue"].astype(bool)).sum()),
            "With_Swap": int(self.risk["Swap_Candidate"].fillna("").ne("").sum()),
        })

    def advance(self, requests: pd.DataFrame, returned_ids=(), policy: str = "freeze_fill", moved=None) -> None:
        """Close the current week, then re-plan the cases not operated according to the policy.

        ``returned_ids``: cases of this or the next week that lost their slot (back to the waiting list).
        ``moved``: {Case_ID: (Day_Index, OR_k, Start_Time_hr)} slots of this or the next week chosen by the
        environment (freeze_fill only)."""
        if policy not in ("freeze_fill", "full"):
            raise ValueError(f"Unknown policy {policy!r}")
        week = self.current_week
        returned_ids, moved = set(returned_ids), dict(moved or {})
        near = set(self.plan.loc[self.plan["Week_ID"].isin([week, week + 1]), "Case_ID"])
        unknown = (returned_ids | set(moved)) - near
        if unknown:
            raise ValueError(f"Returned cases are not in the plan of weeks {week}-{week + 1}: {sorted(unknown)[:5]}")
        if moved and (policy != "freeze_fill" or returned_ids & set(moved)
                      or any(day // 7 + 1 not in (week, week + 1) for day, _, _ in moved.values())):
            raise ValueError("Moved cases need policy freeze_fill, a slot in this or the next week and no return")
        before = self.plan                                # announced plan, to count the changes
        current = self._with_moves(moved)
        this_week = current[current["Week_ID"] == week]
        operated = this_week[~this_week["Case_ID"].isin(returned_ids)]
        new = requests_to_pool(requests, week)
        known = set(self.pool["Case_ID"]) | set(self.executed["Case_ID"])
        if new["Case_ID"].duplicated().any() or known & set(new["Case_ID"]):
            raise ValueError("Duplicate Case_ID in the new requests")
        pool = self.pool[~self.pool["Case_ID"].isin(operated["Case_ID"])].reset_index(drop=True)
        if len(new):
            pool = pd.concat([pool, new], ignore_index=True)
        frozen = current[current["Week_ID"] == week + 1] if policy == "freeze_fill" else current.iloc[0:0]
        frozen = frozen[~frozen["Case_ID"].isin(returned_ids)].assign(Known_Week=week)
        filled = 0
        if policy == "freeze_fill":
            waiting = pool[~pool["Case_ID"].isin(set(frozen["Case_ID"]))]
            inserted = fill_gaps(frozen, waiting, week + 1)
            filled = len(inserted)
            placed = set(frozen["Case_ID"]) | (set(inserted["Case_ID"]) if filled else set())
            later, review = replan(pool[~pool["Case_ID"].isin(placed)], week + 2)
            parts = [f for f in (frozen, inserted, later) if len(f)]
            plan = pd.concat(parts, ignore_index=True) if parts else later
            if len(plan):
                if "Original_Surgeon" not in plan:
                    plan["Original_Surgeon"] = ""
                plan["Original_Surgeon"] = plan["Original_Surgeon"].fillna("").astype(object)
                plan = reassign_late(plan, pool, set(frozen["Case_ID"]), week + 1)
        else:
            plan, review = replan(pool, week + 1)
        if len(plan):
            known_at = plan["Known_Week"] if "Known_Week" in plan else plan["Week_ID"]
            plan["Known_Week"] = known_at.fillna(plan["Week_ID"]).astype(int)
            plan.loc[~plan["Case_ID"].isin(frozen["Case_ID"]), "Known_Week"] = plan["Week_ID"]
        check_plan(plan, pool, week + 1)
        if len(plan) + len(review) != len(pool):
            raise RuntimeError("A waiting case was lost during re-planning")
        cols = ["Day_Index", "Scheduled_OR", "Start_Time_hr"]
        old = before[before["Week_ID"] > week].set_index("Case_ID")[["Week_ID", *cols]]
        both = old.join(plan.set_index("Case_ID")[cols], rsuffix="_new", how="inner")
        changed = ((both["Day_Index"] != both["Day_Index_new"])
                     | (both["Scheduled_OR"] != both["Scheduled_OR_new"])
                     | ((both["Start_Time_hr"] - both["Start_Time_hr_new"]).abs() > 1e-6))
        n_moved, moved_next = int(changed.sum()), int((changed & (both["Week_ID"] == week + 1)).sum())
        self.executed = pd.concat([self.executed, operated], ignore_index=True) if len(self.executed) \
            else operated.reset_index(drop=True)
        self.pool, self.plan, self.review = pool, plan, review
        self.risk = due_risk(plan, pool, frozen, week + 1)
        self.current_week = week + 1
        self._log(week, len(operated), len(new), len(frozen), filled, n_moved, moved_next)

    def _with_moves(self, moved: dict) -> pd.DataFrame:
        """Current plan with the slots chosen by the environment."""
        if not moved:
            return self.plan
        plan = self.plan.copy()
        if "Moved_By_Env" not in plan:
            plan["Moved_By_Env"] = False
        plan["Moved_By_Env"] = plan["Moved_By_Env"].eq(True)
        row_of = dict(zip(plan["Case_ID"], plan.index))
        for case_id, (day, or_id, start) in moved.items():
            i = row_of[case_id]
            end = start + plan.at[i, "Duration_hr"]
            for col, val in {"Week_ID": day // 7 + 1, "Day_Index": day,
                             "Day_Of_Week": baseline.DAYS_OF_WEEK[day % 7], "Assigned_OR": or_id, "Scheduled_OR": or_id, "Start_Time_hr": start, "End_Time_hr": end,
                             "Clock_HHMM": baseline.format_clock_hhmm(start),
                             "Start_Clock_HHMM": baseline.format_clock_hhmm(start),
                             "End_Clock_HHMM": baseline.format_clock_hhmm(end), "Moved_By_Env": True}.items():
                plan.at[i, col] = val
        return plan

    def reassigned(self) -> pd.DataFrame:
        """Every operated or planned case that changed surgeon."""
        frames = [f.assign(Status=st) for f, st in ((self.executed, "operated"), (self.plan, "planned"))
                  if "Original_Surgeon" in f]
        cols = ["Case_ID", "Status", "Specialty", "Original_Surgeon", "Scheduled_Surgeon", "Scheduled_OR", "Week_ID",
                "Day_Index", "Start_Time_hr"]
        if not frames:
            return pd.DataFrame(columns=cols)
        both = pd.concat(frames, ignore_index=True)
        return both[both["Original_Surgeon"].fillna("").ne("")][cols].reset_index(drop=True)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in (("pool", self.pool), ("plan", self.plan), ("review", self.review), ("due_risk", self.risk),
                            ("reassigned", self.reassigned()),
                            ("executed", self.executed), ("history", pd.DataFrame(self.history))):
            frame.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")

    @classmethod
    def load(cls, folder: Path) -> "Rolling":
        f = {n: pd.read_csv(folder / f"{n}.csv") for n in ("pool", "plan", "review", "due_risk", "executed", "history")}
        current = int(f["history"]["Closed_Week"].max()) + 1
        return cls(f["pool"], f["plan"], f["review"], f["executed"], current, f["history"].to_dict("records"),
                   f["due_risk"])


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["init", "advance", "simulate"])
    ap.add_argument("--requests", type=Path)
    ap.add_argument("--returned", type=Path, help="csv with a Case_ID column: planned this week but not operated")
    ap.add_argument("--weeks", type=int, default=None)
    ap.add_argument("--state", type=Path, default=STATE)
    ap.add_argument("--policy", choices=["freeze_fill", "full"], default="freeze_fill")
    args = ap.parse_args()
    if args.command != "init" and args.requests is None:
        ap.error("--requests is required")

    if args.command == "advance":
        roll = Rolling.load(args.state)
        returned = pd.read_csv(args.returned)["Case_ID"].tolist() if args.returned else []
        roll.advance(pd.read_csv(args.requests), returned, args.policy)
    else:
        if (args.state / "history.csv").exists():
            ap.error(f"{args.state} already holds a state: use another --state or remove it first")
        roll = Rolling.start(pd.read_excel(DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList"))
    roll.save(args.state)
    print(roll.history[-1], flush=True)
    if args.command == "simulate":
        requests = pd.read_csv(args.requests)
        for week in range(1, (args.weeks or int(requests["Week"].max())) + 1):
            t0 = time.time()
            roll.advance(requests[requests["Week"] == week], policy=args.policy)
            roll.save(args.state)
            print(roll.history[-1], f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
