"""Build the Instance 0 elective csv read by ot_ppo from the rolling schedule (A62)."""

from __future__ import annotations

import hashlib
import math
import re
import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data_raw"
OUT = ROOT / "data_processed" / "I0_baseline_electives.csv"
REPORT = ROOT / "results" / "step1_parameters" / "I0_baseline_electives_report.md"
STATE = ROOT / "data_processed" / "baseline" / "rolling_train"    # tools/baseline/run_baseline.py
REQUESTS = RAW / "mc_sample_weeks.csv"
sys.path.insert(0, str(ROOT / "tools" / "baseline"))


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def parse_id(value: object) -> int:
    match = re.search(r"(\d+)$", str(value))
    if not match:
        raise ValueError(f"Cannot parse numeric ID: {value}")
    return int(match.group(1))


def case_info(requests: pd.DataFrame | None) -> pd.DataFrame:
    """Public parameters of every elective case (initial waiting list + weekly requests), by Case_ID."""
    import rolling_replan as rr

    frames = [rr.initial_pool(pd.read_excel(rr.DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList"))]
    if requests is not None:
        frames += [rr.requests_to_pool(requests[requests["Week"] == w], int(w)) for w in sorted(requests["Week"].unique())]
    return pd.concat(frames, ignore_index=True).set_index("Case_ID")


def electives_frame(plan: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """Rolling plan rows -> csv schema read by ot_ppo. ``known_week`` = first week in which the slot is known."""
    rows = []
    for _, b in plan.sort_values(["Day_Index", "Scheduled_OR", "Start_Time_hr"], kind="stable").iterrows():
        case_id = str(b["Case_ID"])
        w = info.loc[case_id]
        specialty = parse_id(b["Specialty"])
        if int(w["SpecialtyNum"]) != specialty:
            raise RuntimeError(f"Specialty mismatch for {case_id}")
        mu, sigma = float(w["Mu"]), float(w["Sigma"])
        setup, cleanup = float(w["SetUp (hours)"]), float(w["CleanUp (hours)"])
        expected, duration = math.exp(mu + sigma * sigma / 2.0), float(b["Duration_hr"])
        if abs(expected + setup + cleanup - duration) >= 0.01:
            raise RuntimeError(f"Duration mismatch for {case_id}: {expected + setup + cleanup:.6f} vs {duration:.6f}")
        day_index = int(b["Day_Index"])
        rows.append({
            "instance_id": "I0", "case_id": case_id, "week_id": int(b["Week_ID"]), "day_index": day_index,
            "dow": day_index % 7, "specialty": specialty, "or_id": parse_id(b["Scheduled_OR"]),
            "surgeon_id": parse_id(b["Scheduled_Surgeon"]), "start_hr": float(b["Start_Time_hr"]),
            "end_hr": float(b["End_Time_hr"]), "duration_hr": duration, "mu": mu, "sigma": sigma,
            "setup_hr": setup, "cleanup_hr": cleanup, "expected_surgery_hr": expected,
            "notice_required_hr": float(w["NoticeRequired (hours)"]),
            "urgency_category": int(w["Category"]),          # 1 = most urgent
            "days_left_start": float(w["DaysLeftStart"]),
            "known_week": int(b["Known_Week"]),
            "param_source": "WaitList" if case_id.startswith("WAIT_") else "Requests",
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--requests", type=Path, default=REQUESTS)
    args = parser.parse_args()
    global OUT, REPORT
    if args.out_dir:
        out_dir = Path(args.out_dir)
        OUT = out_dir / "I0_baseline_electives.csv"
        REPORT = out_dir / "I0_baseline_electives_report.md"
    executed, plan = pd.read_csv(args.state / "executed.csv"), pd.read_csv(args.state / "plan.csv")
    last = int(executed["Week_ID"].max())
    # locked weeks + the announced next week (look-ahead of the last locked week)
    schedule = pd.concat([executed, plan[plan["Week_ID"] == last + 1]], ignore_index=True)
    out = electives_frame(schedule, case_info(pd.read_csv(args.requests)))
    if out["case_id"].duplicated().any():
        raise RuntimeError("Duplicate case_id")

    week_counts = out.groupby("week_id").size().to_dict()
    if not out["known_week"].isin([1]).where(out["week_id"] == 1, True).all() \
            or not (out["week_id"] - out["known_week"]).between(0, 1).all():
        raise RuntimeError("known_week must be the week of the slot or the week before")
    if out["case_id"].nunique() != len(out):
        raise RuntimeError("Case IDs are not unique")

    formula_errors = (out["expected_surgery_hr"] + out["setup_hr"] + out["cleanup_hr"] - out["duration_hr"]).abs()
    if (formula_errors >= 0.01).any():
        raise RuntimeError("One or more duration formula checks failed")
    if ((out["start_hr"] < 0) | (out["end_hr"] > 10)).any():
        raise RuntimeError("A case is outside [0,10]")
    if ((out["dow"] == 6) | (out["or_id"].isin([9, 21]))).any():
        raise RuntimeError("Sunday or reserved OR case found")

    overlap_errors = []
    for (day, or_id), group in out.groupby(["day_index", "or_id"]):
        g = group.sort_values("start_hr")
        if (g["end_hr"].iloc[:-1].to_numpy() > g["start_hr"].iloc[1:].to_numpy() + 1e-6).any():
            overlap_errors.append(f"OR day={day}, or={or_id}")
    for (day, surgeon), group in out.groupby(["day_index", "surgeon_id"]):
        g = group.sort_values("start_hr")
        if (g["end_hr"].iloc[:-1].to_numpy() > g["start_hr"].iloc[1:].to_numpy() + 1e-6).any():
            overlap_errors.append(f"surgeon day={day}, surgeon={surgeon}")
    if overlap_errors:
        raise RuntimeError("Schedule overlaps: " + ", ".join(overlap_errors[:20]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("") if False else None
    out.to_csv(OUT, index=False, lineterminator="\n", float_format="%.10f")

    day_counts = out.groupby("day_index").size()
    day_usage = out.groupby(["day_index", "or_id"])["duration_hr"].sum()
    usage_lines = []
    for day in sorted(out["day_index"].unique()):
        if day % 7 == 6:
            continue
        hours = sum(day_usage.get((day, or_id), 0.0) for or_id in range(1, 22) if or_id not in (9, 21))
        utilization = hours / 190.0
        usage_lines.append(f"| {day} | {hours:.3f} | {utilization:.3f} ({utilization:.1%}) |")

    report = [
        "# I0 Baseline Electives Report",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat()}",
        f"- Rows: **{len(out)}**",
        "",
        "## Source hashes",
        f"- `{args.state.name}/executed.csv`: `{sha12(args.state / 'executed.csv')}`",
        f"- `{args.state.name}/plan.csv`: `{sha12(args.state / 'plan.csv')}`",
        f"- `{args.requests.name}`: `{sha12(args.requests)}`",
        "",
        "## Week counts",
        "| Week | Cases | Requests | Known the week before |",
        "|---:|---:|---:|---:|",
    ]
    report.extend(f"| {week} | {count} | {(g['param_source'] == 'Requests').sum()} | {(g['known_week'] < week).sum()} |"
                  for (week, count), (_, g) in zip(sorted(week_counts.items()), out.groupby("week_id")))
    report.extend([
        "",
        "## HARD checks",
        "- Unique case IDs: PASS",
        "- Duration formula: PASS",
        "- Time window and reserved OR/Sunday: PASS",
        "- OR and surgeon overlaps: PASS",
        "- known_week is the week of the slot or the week before: PASS",
        "",
        "## Regular-OR busy hours and utilization by day",
        "| Day | Busy OR-hours | Utilization (hours / 190) |",
        "|---:|---:|---:|",
        *usage_lines,
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(out)} rows)")
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
