"""Train the spot-level Gaussian Process with finite-sample conformal calibration & speed selection (08B + 08B2).

Input : data_processed/gp_spot/gp_spot_{train,val}.csv, _pool_spot_{train,val}.csv
Output: models/gp_spot/gp_spot_tau.joblib ({"gp", "scaler", "feats", "kappa"})
        results/step5_gp_spot/I0_gp_spot_train_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config
from ot_ppo.predict.pwait.gp_spot_model import GP_SPOT_FEATURES, GPSpotModel

Z95 = 1.96
Z80 = 1.2816
BINS = [(-1e-9, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 12.0 + 1e-9)]
BIN_LABELS = ["[0, 1]", "(1, 2]", "(2, 4]", "(4, 8]", "(8, 12]"]


def _stratified_val_split(v: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split val rows half/half stratified by the 5 tau_plan bins (1,000 calib / 1,000 eval)."""
    rng = np.random.default_rng(seed)
    cal_parts, ev_parts = [], []
    groups = [part for _,part in v.groupby("instance_id")] if "instance_id" in v else [v]
    for group in groups:
        bins = [group[(group["tau_plan"] > lo) & (group["tau_plan"] <= hi)] for lo,hi in BINS]
        if sum(map(len,bins)) != len(group):
            raise ValueError("Validation data contains delays outside the five bins")
        spare = len(group)//2 - sum(len(part)//2 for part in bins)
        for sub in bins:
            perm = rng.permutation(len(sub))
            half = len(sub)//2
            if "instance_id" in v and len(sub)%2 and spare:
                half += 1
                spare -= 1
            cal_parts.append(sub.iloc[perm[:half]])
            ev_parts.append(sub.iloc[perm[half:]])
    cal_df = pd.concat(cal_parts).sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    ev_df = pd.concat(ev_parts).sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    return cal_df, ev_df


def _stratified_train_subset(df: pd.DataFrame, n_target: int, seed: int = 0) -> pd.DataFrame:
    if n_target >= len(df):
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    per_bin = n_target // len(BINS)
    parts = []
    for lo_b, hi_b in BINS:
        sub = df[(df["tau_plan"] > lo_b) & (df["tau_plan"] <= hi_b)]
        parts.append(sub.sample(n=min(per_bin, len(sub)), random_state=int(rng.integers(1 << 31))))
    return pd.concat(parts).sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)


def _bench_predict_fast(model: GPSpotModel, X_probe: np.ndarray, n_iters: int = 100) -> tuple[float, float]:
    model.predict_fast(X_probe)
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        model.predict_fast(X_probe)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return float(arr.mean()), float(np.percentile(arr, 95))


def _group_table(df_ev: pd.DataFrame, cov95: np.ndarray, cov80: np.ndarray) -> list[tuple[str, int, float, float]]:
    rows: list[tuple[str, int, float, float]] = []

    def add(name: str, mask: np.ndarray):
        cnt = int(mask.sum())
        c95 = float(cov95[mask].mean()) if cnt else float("nan")
        c80 = float(cov80[mask].mean()) if cnt else float("nan")
        rows.append((name, cnt, c95, c80))

    for (lo_b, hi_b), lbl in zip(BINS, BIN_LABELS):
        add(f"tau_plan {lbl}", (df_ev["tau_plan"].values > lo_b) & (df_ev["tau_plan"].values <= hi_b))

    if "k" in df_ev.columns:
        k_vals = df_ev["k"].values
        add("k = 1", k_vals == 1)
        add("k = 2", k_vals == 2)
        add("k >= 3", k_vals >= 3)

    sun = df_ev["sunday"].values == 1.0
    hr = df_ev["hour"].values
    add("regular_hours (08-18h Mon-Sat)", (~sun) & (hr >= 0.0) & (hr < 10.0))
    add("after_hours (18-08h Mon-Sat)", (~sun) & (hr >= 10.0))
    add("weekday (Mon-Sat)", ~sun)
    add("sunday", sun)
    return rows


def _fit_and_eval(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    X_load_p50: np.ndarray,
    X_load_p90: np.ndarray,
    restarts: int,
) -> dict:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    X_train = train_df[GP_SPOT_FEATURES].values
    y_train = np.log1p(train_df["tau_real"].values)
    scaler = StandardScaler().fit(X_train)
    kernel = ConstantKernel() * RBF(length_scale=np.ones(len(GP_SPOT_FEATURES))) + WhiteKernel()
    gp = GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, n_restarts_optimizer=restarts, random_state=0
    )
    t0 = time.time()
    gp.fit(scaler.transform(X_train), y_train)
    fit_s = time.time() - t0

    tmp_model = GPSpotModel(gp, scaler, GP_SPOT_FEATURES, 1.0)
    m_cal, sd_cal = tmp_model.predict_fast(cal_df[GP_SPOT_FEATURES].values)
    y_cal = np.log1p(cal_df["tau_real"].values)
    r_sorted = np.sort(np.abs(y_cal - m_cal) / np.maximum(sd_cal, 1e-12))
    n_cal = len(r_sorted)
    r_hat_80 = float(r_sorted[min(n_cal - 1, int(math.ceil((n_cal + 1) * 0.80)) - 1)])
    r_hat_95 = float(r_sorted[min(n_cal - 1, int(math.ceil((n_cal + 1) * 0.95)) - 1)])
    kappa_80 = r_hat_80 / Z80
    kappa_95 = r_hat_95 / Z95
    kappa = max(kappa_80, kappa_95)

    model = GPSpotModel(gp, scaler, GP_SPOT_FEATURES, kappa)

    X_ev = ev_df[GP_SPOT_FEATURES].values
    m_sk, sd_sk = gp.predict(scaler.transform(X_ev), return_std=True)
    m_ev, sd_ev = model.predict_fast(X_ev)
    fast_diff = float(max(np.max(np.abs(m_sk - m_ev)), np.max(np.abs(sd_sk - sd_ev))))

    p50_mean_ms, p50_p95_ms = _bench_predict_fast(model, X_load_p50, n_iters=100)
    p90_mean_ms, p90_p95_ms = _bench_predict_fast(model, X_load_p90, n_iters=100)

    sd_ev_p = kappa * sd_ev
    y_ev = np.log1p(ev_df["tau_real"].values)
    tau_mid = np.maximum(0.0, np.expm1(m_ev))
    tau_lo95 = np.maximum(0.0, np.expm1(m_ev - Z95 * sd_ev_p))
    tau_hi95 = np.maximum(0.0, np.expm1(m_ev + Z95 * sd_ev_p))
    cov95 = np.abs(y_ev - m_ev) <= Z95 * sd_ev_p
    cov80 = np.abs(y_ev - m_ev) <= Z80 * sd_ev_p
    cov95_raw = np.abs(y_ev - m_ev) <= Z95 * sd_ev
    cov80_raw = np.abs(y_ev - m_ev) <= Z80 * sd_ev

    rmse_mid = float(np.sqrt(np.mean((tau_mid - ev_df["tau_real"].values) ** 2)))
    rmse_plan = float(np.sqrt(np.mean((ev_df["tau_plan"].values - ev_df["tau_real"].values) ** 2)))
    c95_total = float(cov95.mean())
    c80_total = float(cov80.mean())
    width_95 = float((tau_hi95 - tau_lo95).mean())

    quality_ok = (
        (rmse_mid < rmse_plan)
        and (rmse_mid <= 4.0)
        and (0.93 <= c95_total <= 0.98)
        and (c80_total >= 0.78)
        and (fast_diff <= 1e-8)
    )
    speed_ok = (p50_mean_ms <= 15.0) and (p90_mean_ms <= 30.0)

    return {
        "n_train": len(train_df),
        "fit_s": fit_s,
        "model": model,
        "gp": gp,
        "scaler": scaler,
        "kappa": kappa,
        "kappa_80": kappa_80,
        "kappa_95": kappa_95,
        "fast_diff": fast_diff,
        "p50_mean_ms": p50_mean_ms,
        "p50_p95_ms": p50_p95_ms,
        "p90_mean_ms": p90_mean_ms,
        "p90_p95_ms": p90_p95_ms,
        "rmse_mid": rmse_mid,
        "rmse_plan": rmse_plan,
        "c95": c95_total,
        "c80": c80_total,
        "c95_raw": float(cov95_raw.mean()),
        "c80_raw": float(cov80_raw.mean()),
        "width_95": width_95,
        "cov95_arr": cov95,
        "cov80_arr": cov80,
        "quality_ok": quality_ok,
        "speed_ok": speed_ok,
    }


def main() -> int:
    import joblib

    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=config.DATA_PROCESSED_DIR / "gp_spot" / "gp_spot_train.csv")
    ap.add_argument("--val", type=Path, default=config.DATA_PROCESSED_DIR / "gp_spot" / "gp_spot_val.csv")
    ap.add_argument("--out", type=Path, default=config.MODELS_DIR / "gp_spot" / "gp_spot_tau.joblib")
    ap.add_argument("--report", type=Path, default=config.RESULTS_DIR / "step5_gp_spot" / "I0_gp_spot_train_report.md")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--v9", action="store_true")
    ap.add_argument("--compare-model", type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.train)
    forbidden = {"case_id", "instance_id", "day_index", "scenario_id", "moment"} & set(df.columns)
    if forbidden:
        raise ValueError(f"gp_spot_train.csv must not contain identifier columns: {sorted(forbidden)}")

    v = pd.read_csv(args.val)
    if args.v9:
        if len(df) != 1500 or len(v) != 2000 or "instance_id" not in v:
            ap.error("V9 requires 1,500 train samples and 2,000 labeled validation samples")
        if v.groupby("instance_id").size().to_dict() != {f"I{i}": 500 for i in range(4)}:
            ap.error("V9 requires 500 validation samples from each training instance")
        if args.compare_model is None or not args.compare_model.is_file():
            ap.error("V9 requires --compare-model pointing to the frozen v8 model")
        if args.out.exists() or args.report.exists():
            ap.error("Use new V9 model and report paths")
    cal_df, ev_df = _stratified_val_split(v, seed=0)

    pool_val_path = args.val.parent / "_pool_spot_val.csv"
    pool_tr_path = args.train.parent / "_pool_spot_train.csv"
    pool_df = pd.read_csv(pool_val_path if pool_val_path.exists() else pool_tr_path)
    nw = pool_df["n_windows_at_t"].values
    nu = pool_df["n_unique_feat_at_t"].values
    load_stats = {
        "raw_p50": float(np.percentile(nw, 50)),
        "raw_p90": float(np.percentile(nw, 90)),
        "raw_max": int(nw.max()),
        "uniq_p50": float(np.percentile(nu, 50)),
        "uniq_p90": float(np.percentile(nu, 90)),
        "uniq_max": int(nu.max()),
    }
    n_p50 = max(1, int(math.ceil(load_stats["uniq_p50"])))
    n_probe = max(1, int(math.ceil(load_stats["uniq_p90"])))
    X_ev_all = ev_df[GP_SPOT_FEATURES].values
    reps_50 = (n_p50 + len(X_ev_all) - 1) // len(X_ev_all)
    reps_90 = (n_probe + len(X_ev_all) - 1) // len(X_ev_all)
    X_load_p50 = np.tile(X_ev_all, (reps_50, 1))[:n_p50]
    X_load_probe = np.tile(X_ev_all, (reps_90, 1))[:n_probe]

    candidates = []
    chosen = None
    for n_tr in ((1500,) if args.v9 else (1500, 1000, 750)):
        if n_tr > len(df):
            continue
        sub_tr = _stratified_train_subset(df, n_tr, seed=0)
        res = _fit_and_eval(sub_tr, cal_df, ev_df, X_load_p50, X_load_probe, args.restarts)
        if args.v9:
            coverage_by_instance = pd.Series(res["cov95_arr"],index=ev_df.index).groupby(ev_df.instance_id).mean()
            res["quality_ok"] = (res["quality_ok"] and .936 <= res["c95"] <= .964
                                 and set(coverage_by_instance.index) == {f"I{i}" for i in range(4)}
                                 and coverage_by_instance.ge(.90).all())
        candidates.append(res)
        print(
            f"[n_train={n_tr}] fit={res['fit_s']:.1f}s p50({n_p50})={res['p50_mean_ms']:.2f}ms p90({n_probe})={res['p90_mean_ms']:.2f}ms "
            f"RMSE_mid={res['rmse_mid']:.3f} vs plan={res['rmse_plan']:.3f} "
            f"cov95={res['c95']:.4f} cov80={res['c80']:.4f} fast_diff={res['fast_diff']:.2e}",
            flush=True,
        )
        if res["speed_ok"] and res["quality_ok"]:
            chosen = res
            break

    if chosen is None:
        chosen = candidates[-1]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"gp": chosen["gp"], "scaler": chosen["scaler"], "feats": GP_SPOT_FEATURES, "kappa": chosen["kappa"]},
        args.out,
    )

    meta_info = {}
    for sp in ("train", "val"):
        mp = args.train.parent / f"collect_meta_{sp}.json"
        if mp.exists():
            meta_info[sp] = json.loads(mp.read_text(encoding="utf-8"))

    diff = v["tau_real"].values - v["tau_plan"].values
    hist_edges = [-12.0, -2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0]
    hist_counts, _ = np.histogram(diff, bins=hist_edges)
    hist_lines = [
        f"| [{hist_edges[i]:.1f}, {hist_edges[i+1]:.1f}) | {int(hist_counts[i])} |"
        for i in range(len(hist_counts))
    ]

    grp_rows = _group_table(ev_df, chosen["cov95_arr"], chosen["cov80_arr"])
    warnings_list = [
        f"Group `{name}` 95% coverage = {c95:.4f} < 0.85 (n={cnt})"
        for name, cnt, c95, _ in grp_rows
        if cnt > 0 and c95 < 0.85
    ]

    gp = chosen["gp"]
    ls = gp.kernel_.k1.k2.length_scale

    lines = [
        "# V9 GP spot training report" if args.v9 else "# I0 Spot-Level GP Training Report (v1, Prompt 08B2)",
        "",
        f"- Selected train rows: **{chosen['n_train']}** (candidates tried: {[c['n_train'] for c in candidates]}) | Val rows: **{len(v)}** (calib={len(cal_df)}, eval={len(ev_df)}, stratified seed=0)",
        f"- Fit time: **{chosen['fit_s']:.2f} s** (`n_restarts_optimizer={args.restarts}`, `random_state=0`)",
        f"- Kernel: `{gp.kernel_}`",
        f"- Finite-sample conformal calibration (`calib` n={len(cal_df)}): `kappa_0.80 = {chosen['kappa_80']:.4f}`, `kappa_0.95 = {chosen['kappa_95']:.4f}` -> **`kappa = {chosen['kappa']:.4f}`**",
        f"- `predict_fast` max diff vs `sklearn` on eval (n={len(ev_df)}): **`{chosen['fast_diff']:.2e}`** (limit `<= 1e-8`)",
        f"- Real DP load (`_pool_spot_val.csv`, windows with `n_ahead > 0`): raw p50={load_stats['raw_p50']:.0f} / p90={load_stats['raw_p90']:.0f} / max={load_stats['raw_max']}; **unique (round 1e-6) p50={load_stats['uniq_p50']:.0f} / p90={load_stats['uniq_p90']:.0f} / max={load_stats['uniq_max']}**",
        f"- `predict_fast` at real DP unique load (`{n_p50}` / `{n_probe}` vectors, 100 calls): p50 mean = **{chosen['p50_mean_ms']:.3f} ms** (<= 15 ms), p90 mean = **{chosen['p90_mean_ms']:.3f} ms** (<= 30 ms)",
    ]
    if meta_info:
        lines.append(
            f"- `n_drop_true_breakdown`: train={meta_info.get('train', {}).get('n_drop_true_breakdown', '?')}, "
            f"val={meta_info.get('val', {}).get('n_drop_true_breakdown', '?')}"
        )

    lines += [
        "",
        "## Comparison v0 (08B) vs v1 (08B2)",
        "| Metric | v0 (08B, old tau_real) | v1 (08B2, physical tau_real) |",
        "|---|---:|---:|",
        f"| Train / Val rows | 1,500 / 1,500 (750/750) | {chosen['n_train']} / {len(v)} ({len(cal_df)}/{len(ev_df)}) |",
        f"| RMSE(tau_plan) on eval | 12.1856 h | {chosen['rmse_plan']:.4f} h |",
        f"| RMSE(tau_mid) on eval | 10.6955 h | **{chosen['rmse_mid']:.4f} h** |",
        f"| Conformal `kappa` | 1.0702 | {chosen['kappa']:.4f} |",
        f"| 95% coverage on eval | 0.9267 | **{chosen['c95']:.4f}** |",
        f"| 80% coverage on eval | 0.8827 | **{chosen['c80']:.4f}** |",
        f"| 95% mean interval width | 24.828 h | {chosen['width_95']:.3f} h |",
        f"| GP predict latency | 51.752 ms (500 raw, sklearn) | **{chosen['p90_mean_ms']:.3f} ms** ({n_probe} unique p90, `predict_fast`) |",
    ]

    if len(candidates) > 1:
        lines += [
            "",
            "## Train size sweep (08B2 4c)",
            "| n_train | p90 load mean (ms) | RMSE(tau_mid) | RMSE(tau_plan) | 95% cov | 80% cov | Pass speed & quality? |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
        for c in candidates:
            ok = c["speed_ok"] and c["quality_ok"]
            lines.append(
                f"| {c['n_train']} | {c['p90_mean_ms']:.3f} | {c['rmse_mid']:.4f} | {c['rmse_plan']:.4f} | "
                f"{c['c95']:.4f} | {c['c80']:.4f} | {'YES' if ok else 'NO'} |"
            )

    lines += [
        "",
        "## Stratified bin counts (`tau_plan`)",
        "| tau_plan bin | train rows (full) | val rows (calib / eval) |",
        "|---|---:|---:|",
    ]
    for (lo_b, hi_b), lbl in zip(BINS, BIN_LABELS):
        ct = int(((df["tau_plan"] > lo_b) & (df["tau_plan"] <= hi_b)).sum())
        cc = int(((cal_df["tau_plan"] > lo_b) & (cal_df["tau_plan"] <= hi_b)).sum())
        ce = int(((ev_df["tau_plan"] > lo_b) & (ev_df["tau_plan"] <= hi_b)).sum())
        lines.append(f"| {lbl} | {ct} | {cc} / {ce} |")

    lines += [
        "",
        "## Kernel length_scales (standardized features)",
        "| Feature | length_scale | Note |",
        "|---|---:|---|",
    ]
    for f, val in zip(GP_SPOT_FEATURES, ls):
        note = "unused (`> 100`)" if val > 100.0 else ""
        lines.append(f"| {f} | {val:.3f} | {note} |")

    lines += [
        "",
        f"## Eval thresholds (`eval`, n={len(ev_df)})",
        "| Metric | Value | Threshold | Pass? |",
        "|---|---:|---|---|",
        f"| RMSE(tau_mid) vs RMSE(tau_plan) | {chosen['rmse_mid']:.4f} h vs {chosen['rmse_plan']:.4f} h | tau_mid < tau_plan | {'YES' if chosen['rmse_mid'] < chosen['rmse_plan'] else 'NO (STOP)'} |",
        f"| RMSE(tau_mid) | {chosen['rmse_mid']:.4f} h | <= 4.0 h | {'YES' if chosen['rmse_mid'] <= 4.0 else 'NO (STOP)'} |",
        f"| 95% coverage (calibrated sd') | {chosen['c95']:.4f} (raw {chosen['c95_raw']:.4f}) | {'[0.936, 0.964]' if args.v9 else '[0.93, 0.98]'} | {'YES' if ((.936 <= chosen['c95'] <= .964) if args.v9 else (.93 <= chosen['c95'] <= .98)) else 'NO (STOP)'} |",
        f"| 80% coverage (calibrated sd') | {chosen['c80']:.4f} (raw {chosen['c80_raw']:.4f}) | >= 0.78 | {'YES' if chosen['c80'] >= 0.78 else 'NO (STOP)'} |",
        f"| `predict_fast` max diff | {chosen['fast_diff']:.2e} | <= 1e-8 | {'YES' if chosen['fast_diff'] <= 1e-8 else 'NO (STOP)'} |",
        f"| GP at real unique DP load (p50={n_p50} / p90={n_probe} vectors) | {chosen['p50_mean_ms']:.3f} ms / {chosen['p90_mean_ms']:.3f} ms | p50 <= 15 ms AND p90 <= 30 ms | {'YES' if chosen['speed_ok'] else 'NO (STOP)'} |",
        "",
        "## Group coverage on `eval` (calibrated `sd' = kappa * sd`)",
        "| Group | Rows | 95% Coverage | 80% Coverage |",
        "|---|---:|---:|---:|",
    ]
    for gname, cnt, c95, c80 in grp_rows:
        lines.append(f"| {gname} | {cnt} | {c95:.4f} | {c80:.4f} |")

    if args.v9:
        old = GPSpotModel.load(args.compare_model)
        x = ev_df[GP_SPOT_FEATURES].to_numpy()
        target = ev_df.tau_real.to_numpy()
        new_m, _, _ = chosen["model"].predict_spot(x)
        old_m, _, old_sd = old.predict_spot(x)
        old_covered = np.abs(np.log1p(target) - old_m) <= Z95 * old_sd
        lines += ["", "## v8 and v9 evaluated on the same v9 validation rows",
                  "| Instance | Rows | RMSE v8 (h) | RMSE v9 (h) | Coverage 95% v8 | Coverage 95% v9 | V9 minimum 0.90 |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for instance in [f"I{i}" for i in range(4)] + ["all"]:
            mask = (ev_df.instance_id.eq(instance).to_numpy() if instance != "all"
                    else np.ones(len(ev_df), dtype=bool))
            def rmse(log_predictions):
                return float(np.sqrt(np.mean((np.maximum(0, np.expm1(log_predictions[mask]))-target[mask])**2)))
            cov_new = chosen["cov95_arr"][mask].mean()
            lines.append(f"| {instance} | {mask.sum()} | {rmse(old_m):.4f} | {rmse(new_m):.4f} | {old_covered[mask].mean():.4f} | {cov_new:.4f} | {'YES' if cov_new >= .90 else 'NO (STOP)'} |")
        lines += ["", "## SHA-256"]
        for path in (args.train, args.val, args.out, args.compare_model):
            lines.append(f"- `{path}` · `{hashlib.sha256(path.read_bytes()).hexdigest()}`")

    lines += [
        "",
        "## Histogram of `tau_real - tau_plan` on `gp_spot_val.csv` (n=2,000)",
        "| Bin (hours) | Count |",
        "|---|---:|",
    ] + hist_lines

    if warnings_list:
        lines += ["", "## Warnings"] + [f"- {w}" for w in warnings_list]

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {args.out} and {args.report}")

    if not (chosen["speed_ok"] and chosen["quality_ok"]):
        print("STOP THRESHOLD FAILED!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
