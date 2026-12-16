"""Build the Instance 0 elective baseline with the Algorithm 1 heuristic and the rolling weekly re-planning, then
the csv used by ot_ppo.

  data_raw/Instance0.xlsx + StaticParameters.xlsx
    -> Data_Cleaning.py  -> data_processed/baseline/data/*.xlsx
    -> baseline.py       -> data_processed/baseline/results/10_weeks_WeekID.xlsx  (waiting list only, kept for reference)
    -> rolling_replan.py -> data_processed/baseline/rolling_train  (same start, then weekly requests of --requests)
    -> build_baseline_input.py -> data_processed/I0_baseline_electives.csv

    python tools/baseline/run_baseline.py [--requests data_raw/mc_sample_weeks.csv]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import baseline  # noqa: E402
import Data_Cleaning as cleaning  # noqa: E402
import rolling_replan as rr  # noqa: E402

RAW = ROOT / "data_raw"
WORK = ROOT / "data_processed" / "baseline"
STATE = WORK / "rolling_train"


def clean_inputs() -> None:
    data = WORK / "data"
    data.mkdir(parents=True, exist_ok=True)
    instance = str(RAW / "Instance0.xlsx")
    arrivals = cleaning.clean_and_process_patient_data(instance)
    waitlist = cleaning.clean_and_process_waitlist_data(instance)
    breakdowns = pd.read_excel(instance, sheet_name="ORBreakdowns")
    with pd.ExcelWriter(data / "cleaned_patient_schedule.xlsx", engine="openpyxl") as writer:
        arrivals.to_excel(writer, sheet_name="Arrivals", index=False)
        waitlist.to_excel(writer, sheet_name="WaitList", index=False)
        breakdowns.to_excel(writer, sheet_name="ORBreakdowns", index=False)
    sheets = cleaning.process_all_static_parameter_sheets(str(RAW / "StaticParameters.xlsx"))
    shapes = {name: frame.shape for name, frame in sheets.items()}
    if shapes != {"Member_of": (133, 27), "Equipped": (21, 27), "Avail_Mon": (7, 133), "Avail_Aft": (7, 133)}:
        raise RuntimeError(f"Unexpected StaticParameters shapes: {shapes}")
    with pd.ExcelWriter(data / "StaticParameters_Formatted.xlsx", engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=Path, default=RAW / "mc_sample_weeks.csv")
    args = ap.parse_args()
    clean_inputs()
    baseline.ten_week_main(WORK)
    requests = pd.read_csv(args.requests)
    roll = rr.Rolling.start(pd.read_excel(rr.DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList"))
    for week in range(1, int(requests["Week"].max()) + 1):
        roll.advance(requests[requests["Week"] == week])
        print(roll.history[-1], flush=True)
    roll.save(STATE)
    subprocess.run([sys.executable, str(ROOT / "tools" / "data_prep" / "build_baseline_input.py"),
                    "--requests", str(args.requests)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
