"""Train the frozen Gaussian Process for tau_s (spec 5.2).

Input : data_processed/gp/gp_train.csv, gp_val.csv (from collect_gp_data.py)
Output: models/gp/gp_tau.joblib ({"gp", "scaler", "feats"}; loaded by ot_ppo.predict.gp_model)
        results/step5_gp/I0_gp_train_report_open_sched.md
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config
from ot_ppo.predict.gp_model import GP_FEATURES, Z95

BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, float("inf"))]
BIN_LABELS = ["(0, 1]", "(1, 2]", "(2, 4]", "> 4"]


def _eval_model(gp, scaler, v: pd.DataFrame) -> dict:
    m, sd = gp.predict(scaler.transform(v[GP_FEATURES].values), return_std=True)
    ytrue = np.log1p(v["tau_real"].values)
    lo = np.maximum(0.0, np.expm1(m - Z95 * sd))
    mid = np.maximum(0.0, np.expm1(m))
    hi = np.maximum(0.0, np.expm1(m + Z95 * sd))
    covered = (np.abs(ytrue - m) <= Z95 * sd)
    width = hi - lo

    # Group coverage (v8 7.1 preview; informational only)
    in_hours = (v["hour"].values >= 0.0) & (v["hour"].values < 10.0) & (v["sunday"].values == 0.0)
    after_hours = (v["hour"].values >= 10.0) & (v["sunday"].values == 0.0)
    weekday = v["sunday"].values == 0.0
    sunday = v["sunday"].values == 1.0

    groups = {
        "regular_hours": (int(in_hours.sum()), float(covered[in_hours].mean()) if in_hours.any() else float("nan")),
        "after_hours": (int(after_hours.sum()), float(covered[after_hours].mean()) if after_hours.any() else float("nan")),
        "weekday": (int(weekday.sum()), float(covered[weekday].mean()) if weekday.any() else float("nan")),
        "sunday": (int(sunday.sum()), float(covered[sunday].mean()) if sunday.any() else float("nan")),
    }
    for (lo_b, hi_b), lbl in zip(BINS, BIN_LABELS):
        mask = (v["tau_plan"].values > lo_b) & (v["tau_plan"].values <= hi_b)
        groups[f"tau_plan {lbl}"] = (int(mask.sum()), float(covered[mask].mean()) if mask.any() else float("nan"))

    return {
        "n": len(v),
        "coverage": float(covered.mean()),
        "mean_width": float(width.mean()),
        "rmse_mid": float(np.sqrt(np.mean((mid - v["tau_real"].values) ** 2))),
        "rmse_plan": float(np.sqrt(np.mean((v["tau_plan"].values - v["tau_real"].values) ** 2))),
        "groups": groups,
    }


def _bench_predict_27(gp, scaler, X_sample: np.ndarray, n_iters: int = 200) -> tuple[float, float]:
    probe_raw = X_sample[:27] if len(X_sample) >= 27 else np.tile(X_sample[:1], (27, 1))
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        gp.predict(scaler.transform(probe_raw), return_std=True)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return float(arr.mean()), float(np.percentile(arr, 95))


def main() -> int:
    import joblib
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=config.DATA_PROCESSED_DIR / "gp" / "gp_train.csv")
    ap.add_argument("--val", type=Path, default=config.DATA_PROCESSED_DIR / "gp" / "gp_val.csv")
    ap.add_argument("--out", type=Path, default=config.MODELS_DIR / "gp" / "gp_tau.joblib")
    ap.add_argument("--report", type=Path, default=config.RESULTS_DIR / "step5_gp" / "I0_gp_train_report_open_sched.md")
    ap.add_argument("--restarts", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.train)
    forbidden = {"case_id", "instance_id", "day_index", "scenario_id", "moment"} & set(df.columns)
    if forbidden:
        raise ValueError(f"gp_train.csv must not contain identifier columns: {sorted(forbidden)}")

    X = df[GP_FEATURES].values
    y = np.log1p(df["tau_real"].values)           # learn log(1 + tau) so tau >= 0
    scaler = StandardScaler().fit(X)
    kernel = ConstantKernel() * RBF(length_scale=np.ones(len(GP_FEATURES))) + WhiteKernel()
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=args.restarts, random_state=0)
    t0 = time.time()
    gp.fit(scaler.transform(X), y)
    fit_s = time.time() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"gp": gp, "scaler": scaler, "feats": GP_FEATURES}, args.out)

    mean_ms, p95_ms = _bench_predict_27(gp, scaler, X, n_iters=200)

    v = pd.read_csv(args.val)
    ev_new = _eval_model(gp, scaler, v)

    lines = [
        "# I0 GP tau_s Training Report (50% open scheduling / 50% random)",
        "",
        f"- Train rows: **{len(df)}** | Val rows: **{len(v)}**",
        f"- Fit time: **{fit_s:.2f} s** (`n_restarts_optimizer={args.restarts}`, `random_state=0`)",
        f"- Predict 27 specialties (200 calls): mean = **{mean_ms:.3f} ms**, p95 = **{p95_ms:.3f} ms** (limit `< 10 ms`)",
        f"- Kernel: `{gp.kernel_}`",
        "",
        "## Stratified bin counts",
        "| tau_plan bin | train rows | val rows |",
        "|---|---:|---:|",
    ]
    for (lo_b, hi_b), lbl in zip(BINS, BIN_LABELS):
        ct = int(((df["tau_plan"] > lo_b) & (df["tau_plan"] <= hi_b)).sum())
        cv = int(((v["tau_plan"] > lo_b) & (v["tau_plan"] <= hi_b)).sum())
        lines.append(f"| {lbl} | {ct} | {cv} |")

    for sp_name, pool_path in (("train pool", args.train.parent / "_pool_train.csv"), ("val pool", args.val.parent / "_pool_val.csv")):
        if pool_path.exists():
            pdf = pd.read_csv(pool_path)
            mc = pdf["moment"].value_counts().to_dict()
            lines.append(f"- `{sp_name}` ({len(pdf)} rows) moment counts: `{mc}`")

    lines += [
        "",
        "## Kernel length_scales (standardized features)",
        "| Feature | length_scale | Note |",
        "|---|---:|---|",
    ]
    ls = gp.kernel_.k1.k2.length_scale
    for f, val in zip(GP_FEATURES, ls):
        note = "nearly unused (`> 100`)" if val > 100.0 else ""
        lines.append(f"| {f} | {val:.3f} | {note} |")

    lines += [
        "",
        "## Validation comparison (`gp_val.csv`, 1,000 rows)",
        "| Model | 95% Coverage | Mean width (h) | RMSE(tau_mid) (h) | RMSE(tau_plan) (h) | Predict 27 mean (ms) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| GP (open scheduling + random) | {ev_new['coverage']:.4f} | {ev_new['mean_width']:.3f} | {ev_new['rmse_mid']:.3f} | {ev_new['rmse_plan']:.3f} | {mean_ms:.3f} |",
    ]

    lines += [
        "",
        "## Group coverage on `gp_val.csv` (v8 7.1 preview; informational only)",
        "| Group | Rows | 95% Coverage |",
        "|---|---:|---:|",
    ]
    for gname, (cnt, cov) in ev_new["groups"].items():
        lines.append(f"| {gname} | {cnt} | {cov:.4f} |")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {args.out} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
