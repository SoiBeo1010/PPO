"""Build and verify the real I4/I5 test weeks 1–5 without resampling inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from run_rolling_pilot import builder, cleaning, rr
from run_rolling_all import save_worker_excel, sha
from ot_ppo import config
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.scenario import monte_carlo
from ot_ppo.scenario.real_week_provider import load_real_multiweek
from ot_ppo.scenario.schema import NEEvent


WEEKS = range(1, 6)
EXPECTED = {"I4": ((369, 106, 2744), (106, 100, 105, 121, 68)),
            "I5": ((373, 112, 2780), (112, 118, 114, 99, 57))}
REFERENCE = ROOT / "data_processed/benchmark"


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def build_instance(folder, instance):
    workbook = ROOT / f"data_raw/instances_clean/Instance{instance[1:]}_clean.xlsx"
    arrivals = pd.read_excel(workbook, sheet_name="Arrivals")
    requests = arrivals[arrivals["Elective?"].eq(1)].copy()
    requests["Case_ID"] = requests.Original_ExcelRow.map(lambda row: f"REQ_REAL_{row:04d}")
    arrivals_ne = arrivals[arrivals["Elective?"].eq(0)].sort_values("ArrivalTime", kind="stable")
    wait = cleaning.clean_and_process_waitlist_data(str(workbook))
    actual = wait.set_index("Case_ID")["Duration (Actual)"].to_dict()
    actual.update(requests.set_index("Case_ID")["Duration (Actual)"].to_dict())
    sources = [rr.initial_pool(wait)]
    counts = {}
    with patch.object(rr.baseline, "safe_save_excel", save_worker_excel):
        rolling = rr.Rolling.start(wait)
        for week in WEEKS:
            start = (week - 1) * 168
            incoming = requests[requests.ArrivalTime.between(start, start + 168, inclusive="left")]
            sources.append(rr.requests_to_pool(incoming, week))
            rolling.advance(incoming, policy="freeze_fill")
            counts[week] = len(incoming)
            print(f"{instance}: locked week {week}/5", flush=True)
    info = pd.concat(sources, ignore_index=True).set_index("Case_ID", verify_integrity=True)
    frame = builder.electives_frame(rolling.executed, info)
    frame["instance_id"] = instance
    if (tuple(sorted(frame.week_id.unique())) != tuple(WEEKS)
            or frame.case_id.duplicated().any() or not set(frame.case_id) <= set(info.index)
            or not (frame.day_index // 7 + 1).eq(frame.week_id).all()):
        raise ValueError(f"{instance}: invalid weeks, duplicate or unknown elective cases")
    plan_path = folder / f"{instance}_weeks1_5_baseline.csv"
    frame.to_csv(plan_path, index=False, mode="x", lineterminator="\n")
    expected_counts = frame.groupby("week_id").size().to_dict()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    BaselineLoader(plan_path, verbose=False).load().validate(
        static_params=static, expected_counts=expected_counts, expected_total=len(frame),
    )

    reference_plan = REFERENCE / f"{instance}_week1_baseline.csv"
    reference_scenario = REFERENCE / f"{instance}_week1_scenario.json"
    exported = pd.read_csv(plan_path, float_precision="round_trip")
    pd.testing.assert_frame_equal(
        exported.loc[exported.week_id.eq(1)].reset_index(drop=True),
        pd.read_csv(reference_plan, float_precision="round_trip"),
        check_exact=True, check_dtype=False,
    )
    source_breaks = pd.read_excel(workbook, sheet_name="ORBreakdowns")
    weeks = {}
    for week in WEEKS:
        start = (week - 1) * 168
        ne = arrivals_ne[arrivals_ne.ArrivalTime.between(start, start + 168, inclusive="left")]
        if len(ne) != EXPECTED[instance][1][week - 1]:
            raise ValueError(f"{instance} W{week}: unexpected emergency arrivals count {len(ne)}")
        observed_days = tuple(sorted(set(ne.ArrivalTime.floordiv(24).astype(int))))
        expected_days = tuple(range((week - 1) * 7, (week - 1) * 7 + (4 if week == 5 else 7)))
        if observed_days != expected_days:
            raise ValueError(f"{instance} W{week}: unexpected emergency arrival coverage {observed_days}")
        events = []
        for row in ne.to_dict("records"):
            t = float(row["ArrivalTime"])
            events.append(asdict(NEEvent(
                f"REAL_NE_{row['Original_ExcelRow']}", t % 24, int(row["SpecialtyNum"]),
                float(row["Mu"]), float(row["Sigma"]), float(row["Duration (Expected)"]),
                float(row["SetUp (hours)"]), float(row["CleanUp (hours)"]),
                float(row["Duration (Actual)"]), t, int(t // 24), "REAL_NE",
            )))
        breaks = []
        days = source_breaks[source_breaks.Day.between((week - 1) * 7, week * 7, inclusive="left")]
        if sorted(days.Day.tolist()) != list(range((week - 1) * 7, week * 7)):
            raise ValueError(f"{instance} W{week}: missing or duplicate breakdown source days")
        for row in days.to_dict("records"):
            rooms = [] if pd.isna(row["OR"]) else [int(float(room)) for room in str(row["OR"]).split(";")]
            if len(set(rooms)) != len(rooms) or len(rooms) != int(row["Number Cancelled"]):
                raise ValueError(f"{instance}: invalid breakdown row {row}")
            breaks.extend([int(row["Day"]), room] for room in rooms)

        scheduled = frame[frame.week_id.eq(week)]
        actual_blocks = {}
        for case in scheduled.itertuples():
            duration = float(actual[case.case_id])
            if not math.isfinite(duration) or duration < 0:
                raise ValueError(f"{instance} W{week}: missing real duration for {case.case_id}")
            actual_blocks[case.case_id] = float(duration + case.setup_hr + case.cleanup_hr)
        data = dict(instance_id=instance, week_id=week, partial_week=week == 5,
                    ne_events=events, breakdowns=breaks, elective_actual_block_hr=actual_blocks)
        if week == 1:
            legacy = json.loads(reference_scenario.read_text(encoding="utf-8"))
            totals = (counts[week], len(events), len(wait))
            if (totals != EXPECTED[instance][0] or tuple(legacy["reference_counts"]) != totals
                    or legacy["workbook_sha256"] != sha(workbook)
                    or legacy["baseline_sha256"] != sha(reference_plan)
                    or any(data[key] != legacy[key] for key in
                           ("instance_id", "ne_events", "breakdowns", "elective_actual_block_hr"))):
                raise ValueError(f"{instance}: week-one benchmark scenario differs")
        write_json(folder / f"{instance}_week{week}_scenario.json", data)
        weeks[str(week)] = dict(elective_requests=counts[week], elective_cases=len(scheduled),
                                ne_cases=len(events), breakdowns=len(breaks), partial_week=week == 5,
                                ne_observed_days=len(observed_days))
    return weeks


def smoke(folder, instance, week, static):
    loader, scenario = load_real_multiweek(folder, instance, week)
    traces = []
    with patch.object(monte_carlo, "elective_actual_block_hr",
                      side_effect=AssertionError("Real benchmark attempted to draw a duration")):
        for _ in range(2):
            env = WeekOREnv(loader, static, None, seed=0)
            obs, _ = env.reset(options={"scenario": scenario})
            policy = OpenSchedulingPolicy(env.omega_max)
            trace = hashlib.sha256()
            while not env.terminated:
                action = policy.select(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                trace.update(repr((action, reward, terminated, truncated, env.t_now)).encode("ascii"))
                if truncated:
                    raise RuntimeError(f"{instance} W{week}: truncated smoke episode")
            traces.append(trace.digest())
    if traces[0] != traces[1]:
        raise RuntimeError(f"{instance} W{week}: A2 smoke episodes differ")
    print(f"{instance} W{week}: both A2 smoke runs matched", flush=True)


def build(folder):
    folder.mkdir(exist_ok=False)
    inputs = [config.STATIC_PARAMS_FILE, rr.DATA / "StaticParameters_Formatted.xlsx"]
    for instance in EXPECTED:
        inputs.extend([ROOT / f"data_raw/instances_clean/Instance{instance[1:]}_clean.xlsx",
                       REFERENCE / f"{instance}_week1_scenario.json",
                       REFERENCE / f"{instance}_week1_baseline.csv"])
    input_hashes = {path.relative_to(ROOT).as_posix(): sha(path) for path in inputs}
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {instance: pool.submit(build_instance, folder, instance) for instance in EXPECTED}
        weeks = {instance: job.result() for instance, job in jobs.items()}
    output_hashes = {path.name: sha(path) for path in sorted(folder.iterdir())}
    write_json(folder / "manifest.json", dict(format_version=1, split="test", weeks=weeks,
                                              input_sha256=input_hashes, output_sha256=output_hashes))
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    for instance in EXPECTED:
        for week in WEEKS:
            smoke(folder, instance, week, static)
    if any(sha(ROOT / name) != digest for name, digest in input_hashes.items()):
        raise RuntimeError("One or more source files changed during the build")
    print(f"Validated {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data_processed/benchmark_multiweek")
    args = parser.parse_args()
    try:
        build(args.out_dir.resolve())
    except Exception:
        with (ROOT / "results/v9_errors.md").open("a", encoding="utf-8") as log:
            log.write(f"\n## P7 RealWeeks — {datetime.now():%Y-%m-%d %H:%M:%S}\n\n"
                      f"Lệnh: {sys.executable} {sys.argv!r}\n\n"
                      "```text\n" + traceback.format_exc() + "```\n")
        raise


if __name__ == "__main__":
    main()
