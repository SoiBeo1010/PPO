"""Extract v8 non-elective parameters for Instance 0."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data_raw"
INSTANCE = RAW / "Instance0.xlsx"
REQUEST = RAW / "Data_surgical_request.xlsx"
OUT = ROOT / "data_processed" / "ne_params.json"
REPORT = ROOT / "results" / "step1_parameters" / "I0_ne_params_report.md"


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    global OUT, REPORT
    if args.out_dir:
        out_dir = Path(args.out_dir)
        OUT = out_dir / "ne_params.json"
        REPORT = out_dir / "I0_ne_params_report.md"
    request = pd.read_excel(REQUEST, sheet_name="Waiting List", header=1, usecols=["Specialty", "Non-Elective"])
    request = request[pd.notna(request["Specialty"])].copy()
    request = request[request["Specialty"].astype(str).str.lower().ne("total")]
    request["specialty"] = request["Specialty"].astype(int)
    request["weekly"] = pd.to_numeric(request["Non-Elective"], errors="raise")

    lambda_total = {spec: 0.0 for spec in range(1, 28)}
    for row in request.itertuples(index=False):
        lambda_total[row.specialty] = float(row.weekly) / 168.0

    arrivals = pd.read_excel(
        INSTANCE,
        sheet_name="Arrivals",
        usecols=["ArrivalTime", "SpecialtyNum", "Mu", "Sigma", "SetUp (hours)", "CleanUp (hours)", "Elective?"],
    )
    ne = arrivals[arrivals["Elective?"].fillna(0).astype(int) == 0].copy()

    surgery = {}
    mu_sigma_missing = []
    for spec in range(1, 28):
        subset = ne[ne["SpecialtyNum"].astype(int) == spec]
        if subset.empty:
            mu_sigma_missing.append(spec)
            continue
        mu = subset["Mu"].to_numpy(dtype=float)
        sigma = subset["Sigma"].to_numpy(dtype=float)
        if len(set(mu)) != 1 or len(set(sigma)) != 1:
            raise RuntimeError(f"Mu/Sigma are not constant for specialty {spec}")
        mu_v = float(mu[0])
        sigma_v = float(sigma[0])
        surgery[str(spec)] = {
            "mu": mu_v,
            "sigma": sigma_v,
            "expected_hr": math.exp(mu_v + sigma_v * sigma_v / 2.0),
        }

    dropped = [spec for spec in range(1, 28) if lambda_total[spec] > 0 and str(spec) not in surgery]
    lambda_s = [0.0] * 27
    for spec in range(1, 28):
        if str(spec) in surgery:
            lambda_s[spec - 1] = lambda_total[spec]
        else:
            lambda_s[spec - 1] = 0.0
    sum_lambda = sum(lambda_s)
    lambda_global_per_day = 24.0 * sum_lambda
    specialty_prob = [value / sum_lambda for value in lambda_s]

    setup_values = ne["SetUp (hours)"].dropna().to_numpy(dtype=float)
    cleanup_values = ne["CleanUp (hours)"].dropna().to_numpy(dtype=float)
    def validate_grid(values: list[float] | object) -> None:
        for value in values:
            scaled = round(float(value) * 100)
            if abs(float(value) - scaled / 100.0) > 1e-9 or scaled < 0 or scaled > 25:
                raise RuntimeError(f"Observed setup/cleanup value outside 0.01 grid: {value}")
    validate_grid(setup_values)
    validate_grid(cleanup_values)

    breakdown = pd.read_excel(
        INSTANCE,
        sheet_name="ORBreakdowns",
        usecols=["Day", "Number Cancelled", "OR"],
    )
    breakdown["day"] = pd.to_numeric(breakdown["Day"], errors="raise").astype(int)
    breakdown["cancelled"] = pd.to_numeric(breakdown["Number Cancelled"], errors="raise").astype(int)
    breakdown_workdays = breakdown[(breakdown["day"] % 7) != 6]
    workday_rows = len(breakdown_workdays)
    breakdown_occurrences = int(breakdown_workdays["cancelled"].sum())
    sunday_occurrences = int(breakdown.loc[breakdown["day"] % 7 == 6, "cancelled"].sum())
    breakdown_rate = breakdown_occurrences / workday_rows
    breakable_or_ids = [or_id for or_id in range(1, 22) if or_id not in (9, 21)]

    expected_lambda = 15.4971
    if abs(lambda_global_per_day - expected_lambda) > 1e-3:
        raise RuntimeError(f"lambda_global_per_day mismatch: {lambda_global_per_day} vs {expected_lambda}")
    if dropped != [1, 4, 19]:
        raise RuntimeError(f"dropped_specialties mismatch: {dropped}")
    if abs(breakdown_rate - 3.0 / 61.0) > 1e-4:
        raise RuntimeError(f"breakdown_rate_per_day mismatch: {breakdown_rate}")
    if sum(prob > 0 for prob in specialty_prob) != 18:
        raise RuntimeError("Expected 18 positive specialties")
    if abs(sum(specialty_prob) - 1.0) > 1e-12:
        raise RuntimeError("specialty_prob sum mismatch")

    params = {
        "lambda_s_per_hr": lambda_s,
        "lambda_global_per_day": lambda_global_per_day,
        "specialty_prob": specialty_prob,
        "dropped_specialties": dropped,
        "surgery_duration": {
            "by_specialty": surgery,
        },
        "setup_hr": {"type": "discrete_uniform", "low": 0.0, "high": 0.25, "step": 0.01},
        "cleanup_hr": {"type": "discrete_uniform", "low": 0.0, "high": 0.25, "step": 0.01},
        "virtual_setup_hr": 0.125,
        "virtual_cleanup_hr": 0.125,
        "breakdown_rate_per_day": breakdown_rate,
        "breakable_or_ids": breakable_or_ids,
        "breakdown_meta": {
            "workday_occurrences": breakdown_occurrences,
            "workday_days_observed": workday_rows,
            "sunday_occurrences_dropped": sunday_occurrences,
        },
        "meta": {
            "files": [
                {"file": "Data_surgical_request.xlsx", "hash": sha12(REQUEST)},
                {"file": "Instance0.xlsx", "hash": sha12(INSTANCE)},
            ],
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(params, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    arrival_time_max_hr = float(ne["ArrivalTime"].max())
    arrival_lambda_per_hr = len(ne) / arrival_time_max_hr
    arrival_lambda_per_day = 24.0 * arrival_lambda_per_hr
    request_total_before_drop = sum(v for v in lambda_total.values())
    positive_specs = [spec for spec in range(1, 28) if lambda_s[spec - 1] > 0]
    report = [
        "# I0 NE Parameters Report",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat()}",
        f"- lambda_global_per_day: **{lambda_global_per_day:.4f}**",
        f"- dropped_specialties: **{dropped}**",
        f"- Positive specialties: **{len(positive_specs)}**",
        f"- breakdown_rate_per_day: **{breakdown_rate:.5f}** ({breakdown_occurrences}/{workday_rows})",
        f"- breakable_or_ids: **{breakable_or_ids}**",
        "",
        "## Source hashes",
        f"- `Data_surgical_request.xlsx`: `{sha12(REQUEST)}`",
        f"- `Instance0.xlsx`: `{sha12(INSTANCE)}`",
        "",
        "## Cross-check",
        f"- 500 arrivals / 772,855 giờ: `500 / 772.855 = {arrival_lambda_per_hr:.4f} ca/giờ = {arrival_lambda_per_day:.2f} ca/ngày`",
        f"- Pre-drop Data_surgical_request total: `{request_total_before_drop:.4f}` ca/hr",
        f"- Arrivals-based daily estimate: `{arrival_lambda_per_day:.2f} ca/ngày`",
        "",
        "## Specialty comparison",
        "| Specialty | NE/tuần | λ_s ca/hr | specialty_prob | mu | sigma | expected_hr |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec in positive_specs:
        value = surgery[str(spec)]
        weekly = lambda_total[spec] * 168.0
        prob = specialty_prob[spec - 1]
        report.append(
            f"| {spec} | {weekly:.2f} | {lambda_s[spec - 1]:.5f} | {prob:.4f} | "
            f"{value['mu']:.4f} | {value['sigma']:.4f} | {value['expected_hr']:.3f} |"
        )
    report.extend([
        "",
        "## Expected-value comparison",
        "| Check | Calculated | Expected | Difference |",
        "|---|---:|---:|---:|",
        f"| lambda_global_per_day | {lambda_global_per_day:.4f} | 15.4971 | {lambda_global_per_day - 15.4971:.4f} |",
        f"| dropped_specialties | {dropped} | [1, 4, 19] | 0 |",
        f"| breakdown_rate_per_day | {breakdown_rate:.5f} | 0.04918 | {breakdown_rate - 3/61:.5f} |",
        "",
        "## Breakdown meta",
        f"- Monday–Saturday occurrences: {breakdown_occurrences}",
        f"- Monday–Saturday observed days: {workday_rows}",
        f"- Sunday occurrences dropped: {sunday_occurrences}",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
