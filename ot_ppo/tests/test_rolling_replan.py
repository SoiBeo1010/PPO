"""Rolling re-planning: new requests enter the waiting list, operated weeks stay locked."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "baseline"))

import rolling_replan as rr  # noqa: E402


def _request(**kw):
    row = {"ArrivalTime": 10.0, "Category": 1, "DaysWaiting": 0, "SpecialtyNum": 16, "SurgeonNum": 25, "Mu": -0.47,
           "Sigma": 0.68, "Duration (Expected)": 0.79, "Duration (Actual)": 9.9, "Will Cancel?": 1, "Elective?": 1,
           "NoticeRequired (hours)": 12, "CleanUp (hours)": 0.1, "SetUp (hours)": 0.1}
    return {**row, **kw}


def test_request_conversion_hides_actuals_and_sets_due_date():
    out = rr.requests_to_pool(pd.DataFrame([_request(ArrivalTime=48.0)]), 1)
    assert out.loc[0, "Due_Date_Days"] == 2.0 + 30
    assert out.loc[0, "Ready_Abs_hr"] == 60.0
    assert not set(rr.HIDDEN) & set(out.columns)


def test_request_outside_week_is_rejected():
    with pytest.raises(ValueError):
        rr.requests_to_pool(pd.DataFrame([_request(ArrivalTime=200.0)]), 1)


def test_advance_locks_week_returns_cancelled_and_respects_notice(tmp_path):
    waitlist = pd.read_excel(rr.DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList").head(60)
    roll = rr.Rolling.start(waitlist)
    week1 = roll.plan[roll.plan["Week_ID"] == 1]
    back = week1["Case_ID"].iloc[0]
    with pytest.raises(ValueError):
        roll.advance(pd.DataFrame([_request()]), ["NOT_PLANNED"])
    late = _request(ArrivalTime=167.0)               # 12 h notice: cannot be planned in week 2
    roll.save(tmp_path)
    roll = rr.Rolling.load(tmp_path)                 # the state survives a restart
    roll.advance(pd.DataFrame([_request(), late]), [back], policy="full")
    assert roll.current_week == 2
    assert set(roll.executed["Case_ID"]) == set(week1["Case_ID"]) - {back}
    assert back in set(roll.plan["Case_ID"])
    weeks = roll.plan.set_index("Case_ID")["Week_ID"]
    assert weeks["REQ_01_0001"] >= 2 and weeks["REQ_01_0002"] >= 3
    assert not set(roll.plan["Case_ID"]) & set(roll.executed["Case_ID"])


def test_freeze_fill_keeps_next_week_and_fills_by_due_date():
    waitlist = pd.read_excel(rr.DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList").head(900)
    roll = rr.Rolling.start(waitlist)
    cols = ["Case_ID", "Day_Index", "Scheduled_OR", "Scheduled_Surgeon", "Start_Time_hr"]
    frozen = roll.plan[roll.plan["Week_ID"] == 2][cols]
    assert len(frozen)
    roll.advance(pd.DataFrame([_request()]))
    after = roll.plan.set_index("Case_ID").loc[frozen["Case_ID"]].reset_index()[cols]
    pd.testing.assert_frame_equal(frozen.reset_index(drop=True), after)
    extra = roll.plan[(roll.plan["Week_ID"] == 2) & ~roll.plan["Case_ID"].isin(frozen["Case_ID"])]
    assert len(extra) == roll.history[-1]["Filled_Next_Week"] > 0
    assert roll.history[-1]["Moved_From_Next_Week"] == 0
    notice = roll.pool.set_index("Case_ID")["NoticeRequired (hours)"].reindex(extra["Case_ID"]).to_numpy()
    assert (extra["Day_Index"] * 24 + extra["Start_Time_hr"] >= 168 + notice - 1e-9).all()


def test_due_risk_flags_late_case_and_proposes_swap():
    plan = pd.DataFrame([
        {"Case_ID": "F", "Week_ID": 2, "Day_Index": 9, "Scheduled_Surgeon": "Surgeon_1", "Specialty": "Specialty_1",
         "Start_Time_hr": 0.0, "Duration_hr": 2.0},
        {"Case_ID": "N", "Week_ID": 3, "Day_Index": 15, "Scheduled_Surgeon": "Surgeon_1", "Specialty": "Specialty_1",
         "Start_Time_hr": 0.0, "Duration_hr": 1.0}])
    pool = pd.DataFrame([{"Case_ID": "F", "Due_Date_Days": 90.0}, {"Case_ID": "N", "Due_Date_Days": 12.0}])
    pool["Ready_Abs_hr"], pool["NoticeRequired (hours)"], pool["Category"] = 0.0, 4.0, 1
    risk = rr.due_risk(plan, pool, plan.iloc[:1], 2)
    assert risk["Case_ID"].tolist() == ["N"] and risk["Swap_Candidate"].tolist() == ["F"]
    assert not risk["Already_Overdue"].iloc[0]


def test_reassign_late_moves_only_late_cases_to_a_qualified_surgeon():
    """Surgeon_103 / specialty 23 late case moves to another surgeon; the on-time and the frozen case do not."""
    cols = {"Week_ID": 3, "Day_Of_Week": "Monday", "Specialty": "Specialty_23", "Scheduled_Surgeon": "Surgeon_103",
            "Assigned_OR": "OR_1", "Scheduled_OR": "OR_1", "Start_Time_hr": 0.0, "End_Time_hr": 1.0,
            "Clock_HHMM": "", "Start_Clock_HHMM": "", "End_Clock_HHMM": "", "Original_Surgeon": ""}
    plan = pd.DataFrame([{**cols, "Case_ID": c, "Day_Index": d} for c, d in (("LATE", 35), ("OK", 36), ("FROZEN", 37))])
    plan["Week_ID"] = plan["Day_Index"] // 7 + 1
    pool = pd.DataFrame([{"Case_ID": "LATE", "Due_Date_Days": 12.0}, {"Case_ID": "OK", "Due_Date_Days": 90.0},
                         {"Case_ID": "FROZEN", "Due_Date_Days": 12.0}])
    pool["SpecialtyNum"], pool["SurgeonNum"], pool["Duration_Total_hr"] = 23, 103, 1.0
    pool["Ready_Abs_hr"], pool["NoticeRequired (hours)"] = 0.0, 4.0
    out = rr.reassign_late(plan, pool, {"FROZEN"}, 2).set_index("Case_ID")
    late = out.loc["LATE"]
    assert late["Original_Surgeon"] == "Surgeon_103" and late["Scheduled_Surgeon"] != "Surgeon_103"
    assert 7 <= late["Day_Index"] <= 12
    assert late["Day_Index"] * 24 + late["Start_Time_hr"] >= 168 + 4
    static = rr._load_static()
    assert static[1].values[rr._surgeon_idx(late["Scheduled_Surgeon"]), 22] == 1
    for c, d in (("OK", 36), ("FROZEN", 37)):
        assert out.loc[c, "Day_Index"] == d and out.loc[c, "Scheduled_Surgeon"] == "Surgeon_103"


def test_known_week_and_slots_chosen_by_the_environment():
    """A gap filler of week 2 is unknown in week 1; moved and returned cases of weeks 1-2 follow the environment."""
    waitlist = pd.read_excel(rr.DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList").head(900)
    roll = rr.Rolling.start(waitlist)
    week2 = roll.plan[roll.plan["Week_ID"] == 2]
    first, dropped = roll.plan[roll.plan["Week_ID"] == 1]["Case_ID"].iloc[0], week2["Case_ID"].iloc[0]
    with pytest.raises(ValueError):
        roll.advance(pd.DataFrame([_request()]), moved={first: (14, "OR_1", 0.0)})
    roll.advance(pd.DataFrame([_request()]), [dropped], moved={first: (12, "OR_20", 9.9)})   # ends after 18:00
    plan = roll.plan.set_index("Case_ID")
    assert tuple(plan.loc[first, ["Week_ID", "Day_Index", "Scheduled_OR"]]) == (2, 12, "OR_20")
    assert plan.loc[first, "Known_Week"] == 1 and first not in set(roll.executed["Case_ID"])
    frozen = set(week2["Case_ID"]) - {dropped}
    assert plan.loc[list(frozen), "Known_Week"].eq(1).all()
    fillers = plan[(plan["Week_ID"] == 2) & ~plan.index.isin(frozen | {first})]
    assert len(fillers) and fillers["Known_Week"].eq(2).all()
    assert dropped in plan.index


def test_window_hides_slots_not_known_yet(tmp_path):
    import run_closed_loop as cl
    from ot_ppo.inputs.loader import BaselineLoader

    loader = BaselineLoader(verbose=False).load()
    for w in (5, 10, 20):
        seen = loader.get_window_cases(168.0 * (w - 1), 168.0 * w + 96.0)
        assert all(c.known_week <= w for c in seen)
        hidden = [c for c in loader.get_week_cases(w + 1) if c.known_week == w + 1]
        assert hidden and not {c.case_id for c in hidden} & {c.case_id for c in seen}
    assert cl.case_info(None).index.is_unique


def test_bank_seed_numbers_are_unique():
    from ot_ppo.inputs.loader import BaselineLoader
    from ot_ppo.scenario.monte_carlo import _case_num

    ids = [c.case_id for c in BaselineLoader(verbose=False).load().cases]
    assert _case_num("WAIT_0152") == 152
    assert len({_case_num(i) for i in ids}) == len(ids)


def test_closed_loop_keeps_every_case():
    import run_closed_loop as cl
    from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy

    waitlist = pd.read_excel(rr.DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList")
    requests = pd.read_csv(cl.REQUESTS)
    roll, results = cl.run(1, lambda env, obs: OpenSchedulingPolicy(env.omega_max).select(obs), None, requests,
                           "val", 0, log=lambda r: None)
    new = int((requests["Week"] == 1).sum())
    assert len(roll.executed) + len(roll.pool) == len(waitlist) + new
    assert not set(roll.executed["Case_ID"]) & set(roll.pool["Case_ID"])
    assert results[0]["Returned"] >= results[0]["n_unplaced"] > 0
