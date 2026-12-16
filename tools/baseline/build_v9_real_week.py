"""Build the two held-out real benchmark weeks with the existing rolling planner."""
from dataclasses import asdict
import json
from unittest.mock import patch

import pandas as pd

from run_rolling_pilot import ROOT, builder, cleaning, rr
from run_rolling_all import save_worker_excel, sha
from ot_ppo.scenario.schema import NEEvent


def main():
    folder = ROOT / "data_processed/benchmark"
    folder.mkdir(exist_ok=True)
    for instance, expected in (("I4", (369, 106, 2744)), ("I5", (373, 112, 2780))):
        workbook = ROOT / f"data_raw/instances_clean/Instance{instance[1:]}_clean.xlsx"
        path = folder / f"{instance}_week1_scenario.json"
        plan_path = folder / f"{instance}_week1_baseline.csv"
        digest = sha(workbook)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved["workbook_sha256"] != digest or saved["baseline_sha256"] != sha(plan_path)
                    or tuple(saved["reference_counts"]) != expected):
                raise ValueError(f"Benchmark provenance mismatch: {instance}")
            continue
        if plan_path.exists():
            raise FileExistsError(f"Unpaired benchmark baseline: {plan_path}")
        arrivals = pd.read_excel(workbook, sheet_name="Arrivals")
        arrivals = arrivals[arrivals.ArrivalTime.between(0, 168, inclusive="left")]
        requests = arrivals[arrivals["Elective?"].eq(1)].copy()
        ne = arrivals[arrivals["Elective?"].eq(0)].sort_values("ArrivalTime", kind="stable")
        wait = cleaning.clean_and_process_waitlist_data(str(workbook))
        counts = (len(requests), len(ne), len(wait))
        if counts != expected:
            raise ValueError(f"{instance}: Key Reference counts {counts} != {expected}")
        requests["Case_ID"] = requests.Original_ExcelRow.map(lambda row: f"REQ_REAL_{row:04d}")
        with patch.object(rr.baseline, "safe_save_excel", save_worker_excel):
            rolling = rr.Rolling.start(wait)
            rolling.advance(requests, policy="freeze_fill")
        # The announced week-two plan after advance includes requests that
        # were still in the future at the start of the real benchmark week.
        schedule = rolling.executed.loc[rolling.executed.Week_ID.eq(1)]
        info = pd.concat([rr.initial_pool(wait), rr.requests_to_pool(requests, 1)], ignore_index=True).set_index("Case_ID")
        frame = builder.electives_frame(schedule, info)
        frame["instance_id"] = instance
        wait_actual = pd.read_excel(workbook, sheet_name="WaitList")["Duration (Actual)"]
        actual = {f"WAIT_{i:04d}": v for i, v in enumerate(wait_actual, start=1)}
        actual.update(requests.set_index("Case_ID")["Duration (Actual)"].to_dict())
        actual = {r.case_id: float(actual[r.case_id] + r.setup_hr + r.cleanup_hr) for r in frame.itertuples()}
        events = []
        for r in ne.to_dict("records"):
            t = float(r["ArrivalTime"])
            events.append(asdict(NEEvent(f"REAL_NE_{r['Original_ExcelRow']}", t % 24,
                                         int(r["SpecialtyNum"]), float(r["Mu"]), float(r["Sigma"]),
                                         float(r["Duration (Expected)"]), float(r["SetUp (hours)"]),
                                         float(r["CleanUp (hours)"]), float(r["Duration (Actual)"]),
                                         t, int(t // 24), "REAL_NE")))
        breaks = pd.read_excel(workbook, sheet_name="ORBreakdowns")
        breakdowns = []
        for row in breaks[breaks.Day.lt(7)].to_dict("records"):
            ids = [] if pd.isna(row["OR"]) else [int(float(r)) for r in str(row["OR"]).split(";")]
            if len(ids) != int(row["Number Cancelled"]):
                raise ValueError(f"{instance}: bad breakdown row {row}")
            breakdowns.extend((int(row["Day"]), room) for room in ids)
        frame.to_csv(plan_path, index=False, mode="x")
        with path.open("x", encoding="utf-8") as handle:
            json.dump(dict(instance_id=instance, reference_counts=counts, workbook_sha256=digest,
                           baseline_sha256=sha(plan_path), ne_events=events, breakdowns=breakdowns,
                           elective_actual_block_hr=actual), handle, indent=2, allow_nan=False)
        print(f"{instance}: matched Key Reference {counts}; saved {len(frame)} baseline rows", flush=True)


if __name__ == "__main__":
    main()
