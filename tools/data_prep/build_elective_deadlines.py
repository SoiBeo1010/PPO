"""Elective deadlines that the baselines of I2-I5 do not have: H_i (30/90/360) - days already waited on day 0.

Offline step. Reads the WaitList of the cleaned instances and writes data_processed/elective_deadlines_v9.csv, the only
file the environment reads (ot_ppo/inputs/deadlines.py). Run from the project root:
    .venv/Scripts/python.exe -m tools.data_prep.build_elective_deadlines
"""

import pandas as pd

from ot_ppo import config

INSTANCES = ("I2", "I3", "I4", "I5")


def build() -> pd.DataFrame:
    parts = []
    for instance in INSTANCES:
        path = config.DATA_RAW_DIR / "instances_clean" / f"Instance{instance[1:]}_clean.xlsx"
        w = pd.read_excel(path, sheet_name="WaitList", usecols=["Category", "DaysWaiting", "Mu"])
        parts.append(pd.DataFrame({
            "instance_id": instance,
            "case_id": [f"WAIT_{i + 1:04d}" for i in range(len(w))],
            "category": w.Category.astype(int),
            "mu": w.Mu,
            "days_left_start": w.Category.map(config.ELECTIVE_LIMIT_DAYS) - w.DaysWaiting,
        }))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    out = config.ELECTIVE_DEADLINES_FILE
    if out.exists():
        raise SystemExit(f"{out} already exists")
    table = build()
    table.to_csv(out, index=False)
    print(out, table.groupby("instance_id").days_left_start.describe())
