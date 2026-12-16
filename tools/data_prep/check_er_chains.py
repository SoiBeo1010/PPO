"""P1 D1b: check the actual saved CSVs using the source model's helpers.

The replication is one complete 20-week chain (20 independent seeds), never
an individual case. Verification reuses instance_metrics/theoretical_values;
SciPy computes t tests and confidence intervals; Holm is the source helper.
As in Input Modeling 6.2, report 95% simultaneous Bonferroni intervals (K=11
ER metrics); also show marginal 95% intervals explicitly for transparency.
Validation and band tests use only ER and the complete real-data windows.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ot_ppo.scenario.input_model import input_modeling as im
from make_er_chains import BASES, PARAMS, sha256


def table(frame):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.9g}"
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                      "|" + "---|" * len(frame.columns),
                      *["| " + " | ".join(cell(v) for v in row) + " |"
                        for row in frame.itertuples(index=False, name=None)]])


def annotate_sim(frame, replication, weeks):
    frame = frame.copy()
    frame["Instance"] = replication
    frame["Stream"] = "ER"
    frame["Key"] = frame.Category.astype(int)
    frame["WindowDays"] = 7 * weeks
    frame["In_Window"] = 1
    frame["Day"] = (frame.ArrivalTime // 24).astype(int)
    frame["Weekday"] = frame.Day % 7
    frame["HourOffset"] = (frame.ArrivalTime % 24).astype(int)
    return frame


def distribution_table(params, sim, daily, validation):
    rows = []
    names = {"counts": [f"Cases on {d}" for d in im.DAYS] + ["Cases per week"],
             "hour": ["Hour of arrival (24 cells)"], "specialty": ["Specialty mix"],
             "duration": ["log(actual duration)"], "setup": ["SetUp"], "cleanup": ["CleanUp"],
             "notice": ["NoticeRequired"], "cancel": ["Will Cancel?"]}
    def verdict(k, kind):
        f = validation[(validation.Stream == f"ER cat {k}") & validation.Feature.isin(names[kind])]
        return f"{len(f)} tests; min p Holm={f['p Holm (per stream)'].min():.6g}; " + (
            "REJECT" if f['p Holm (per stream)'].lt(.05).any() else "not rejected")
    def add(k, kind, label, law, parameters, observed):
        rows.append({"Category": k, "Input": label, "Distribution (Table 1)": law,
                     "Parameters": json.dumps(parameters, ensure_ascii=False),
                     "Measured on saved CSV": json.dumps(observed, ensure_ascii=False),
                     "Validation test": verdict(k, kind)})
    for k, cp in params["ER"]["categories"].items():
        k = int(k)
        g, d = sim[sim.Key == k], daily[daily.Key == k]
        measured = {im.DAYS[j]: {"mean": float(x.Count.mean()), "variance": float(x.Count.var())}
                    for j, x in d.groupby("Weekday")}
        add(k, "counts", "Cases/day", cp["kind"] + ": Poisson/NegBin/zero as specified",
            {a: cp[a] for a in ("count", "p_active", "p_active_week1") if a in cp}, measured)
        add(k, "hour", "Hour of arrival", "24-cell probabilities + uniform fraction of hour", cp["hour"],
            {str(h): float(p) for h, p in g.HourOffset.value_counts(normalize=True).sort_index().items()})
        add(k, "specialty", "Specialty", "Categorical P(specialty|category)", cp["specialty_prob"],
            {str(s): float(p) for s, p in g.SpecialtyNum.value_counts(normalize=True).sort_index().items()})
        rows.append({"Category": k, "Input": "Surgeon conditional on specialty",
                     "Distribution (Table 1)": "Categorical P(surgeon|specialty)",
                     "Parameters": "simulation_params.json: ER.surgeon_prob (unchanged source)",
                     "Measured on saved CSV": json.dumps({str(int(s)): {str(int(h)): float(p) for h, p in x.SurgeonNum.value_counts(normalize=True).items()} for s, x in g.groupby('SpecialtyNum')}),
                     "Validation test": "100% row match to source generator; mc_vs_data has no surgeon feature"})
        add(k, "duration", "Surgery duration (hours)", "Lognormal(mu_E, sigma_E); expected=exp(mu+sigma²/2)",
            {s: params["ER"]["duration"][s] for s in cp["specialty_prob"]},
            {str(s): {"mean_actual_hr": float(x['Duration (Actual)'].mean()), "mean_log": float(np.log(x['Duration (Actual)']).mean())}
             for s, x in g.groupby("SpecialtyNum")})
        for kind, col in [("setup", im.SETUP), ("cleanup", im.CLEAN)]:
            add(k, kind, col, "U(0,0.25) rounded to 0.01 hours", {"range": [0, .25], "grid": .01},
                {"mean_hr": float(g[col].mean()), "min": float(g[col].min()), "max": float(g[col].max())})
        add(k, "notice", "NoticeRequired (hours)", "Discrete uniform", params["ER"]["notice_values"],
            {str(int(n)): float(p) for n, p in g[im.NOTICE].value_counts(normalize=True).sort_index().items()})
        add(k, "cancel", "Will Cancel?", "Bernoulli", {"p": cp["p_cancel"]}, {"share": float(g[im.CANCEL].mean())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain-dir", type=Path, default=ROOT / "data_processed/er_chains/train")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "results/step2_scenario_bank")
    parser.add_argument("--all-splits", action="store_true", help="Check the complete v9 train/val/test collection.")
    args = parser.parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    params = im.load_simulation_params(PARAMS)
    expected_splits = {"train": (range(4), 5), "val": (range(4), 2), "test": (range(4, 6), 5)}
    if args.all_splits and any(args.report_dir.glob("v9_D1b_*")):
        raise FileExistsError("Use a new --report-dir to preserve previous checks")
    chain_entries = []
    for split in (expected_splits if args.all_splits else ("train",)):
        folder = args.chain_dir.parent / split if args.all_splits else args.chain_dir
        meta = json.loads((folder / "er_chains_meta.json").read_text(encoding="utf-8"))
        if sha256(PARAMS) != meta["params_sha256"] or sha256(im.__file__) != meta["generator_sha256"]:
            raise RuntimeError("STOP: generator or parameter hash differs from chain metadata")
        instances, n = expected_splits[split]
        expected_ids = {(f"I{i}", r) for i in instances for r in range(n)}
        ids = {(x["instance_id"], x["r"]) for x in meta["chains"]}
        if meta["split"] != split or ids != expected_ids or len(meta["chains"]) != len(expected_ids):
            raise RuntimeError(f"STOP: unexpected chain collection for {split}")
        if {x["file"] for x in meta["chains"]} != {p.name for p in folder.glob("I*_R*.csv")}:
            raise RuntimeError(f"STOP: chain files differ from metadata for {split}")
        chain_entries.extend((split, folder, x) for x in meta["chains"])
    matches, metrics, frames = [], [], []
    for rep, (split, folder, entry) in enumerate(chain_entries):
        path = folder / entry["file"]
        saved = pd.read_csv(path, float_precision="round_trip")
        expected = im.generate_scenario(params, n_weeks=entry["weeks"], seed=entry["seed"])
        expected = expected.loc[expected['Elective?'].eq(1)].reset_index(drop=True)
        reason = ""
        error = float("inf")
        try:
            pd.testing.assert_frame_equal(saved, expected, check_dtype=False, check_exact=False, rtol=0, atol=1e-9)
            error = float(np.max(np.abs(saved.to_numpy(float) - expected.to_numpy(float))))
            counts = {str(int(k)): int(v) for k, v in saved.Category.value_counts().items()}
            assert sha256(path) == entry["sha256"] and len(saved) == entry["rows"]
            assert counts == entry["category_counts"]
            assert entry["seed"] == BASES[split] + 1000 * int(entry["instance_id"][1:]) + entry["r"]
            assert saved['Elective?'].eq(1).all()
            assert saved.Week.eq((saved.ArrivalTime // 168).astype(int) + 1).all()
        except (AssertionError, ValueError) as exc:
            reason = str(exc)[:1000] or "metadata mismatch"
        matches.append({"Split": split, "Chain": entry["chain_id"], "Seed": entry["seed"], "Rows": len(saved),
                        "Max absolute error": error, "Match 100%": not reason, "Reason": reason})
        m = im.instance_metrics(saved, entry["weeks"])
        metrics.append({k: v for k, v in m.items() if not k.startswith("NE ")})
        frames.append(annotate_sim(saved, rep, entry["weeks"]))
    match = pd.DataFrame(matches)
    match.to_csv(args.report_dir / "v9_D1b_row_matches.csv", index=False)
    if not match['Match 100%'].all():
        (args.report_dir / "v9_D1b_check.md").write_text("# D1b STOP: row mismatch\n\n" + table(match), encoding="utf-8")
        return 2
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(args.report_dir / "v9_D1b_replication_metrics.csv", index=False)
    W = 20
    if any(int(e['weeks']) != W for _, _, e in chain_entries):
        raise RuntimeError("STOP: this pilot requires 20-week chains")
    theo = im.theoretical_values(params, W=W)
    verification = []
    for col in metrics:
        test = stats.ttest_1samp(metrics[col], theo[col])
        ci = test.confidence_interval(confidence_level=1 - .05 / len(metrics.columns))
        marginal = test.confidence_interval(confidence_level=.95)
        verification.append({"Metric": col, "Rule": theo[col], "MC mean": metrics[col].mean(),
                             "Marginal 95% low": marginal.low, "Marginal 95% high": marginal.high,
                             "Joint 95% low": ci.low, "Joint 95% high": ci.high,
                             "Rule inside joint CI": bool(ci.low <= theo[col] <= ci.high), "t-test p": test.pvalue})
    ver = pd.DataFrame(verification)
    ver['p Holm'] = im.holm(ver['t-test p'])
    ver['Decision (Holm)'] = ver['p Holm'].map(im.decide)
    sim = pd.concat(frames, ignore_index=True)
    # Stage copies under the loader's documented cleaned/ layout; never alter BASE.
    with tempfile.TemporaryDirectory(prefix='v9_validation_') as directory:
        stage = Path(directory)
        (stage / 'cleaned').mkdir()
        for i in range(6):
            shutil.copy2(ROOT / f'data_raw/instances_clean/Instance{i}_clean.xlsx', stage / f'cleaned/Instance{i}_clean.xlsx')
        old_data_dir = im.DATA_DIR
        try:
            im.DATA_DIR = stage
            real = im.add_windows(im.load_arrivals())
        finally:
            im.DATA_DIR = old_data_dir
    real = real.loc[real['Elective?'].eq(1)].copy()
    daily = im.daily_counts(real)
    weekly = im.weekly_counts(daily)
    validation, mdaily, mweekly = im.mc_vs_data(real, daily, weekly, sim)
    bands = im.band_coverage(weekly, daily, mweekly, mdaily)
    bands['p Holm'] = im.holm(bands['Binomial p'])
    bands['Decision (Holm)'] = bands['p Holm'].map(im.decide)
    distribution = distribution_table(params, sim, mdaily, validation)
    windows = real.groupby(['Instance', 'Key']).agg(complete_days=('WindowDays', 'first'), rows_used=('In_Window', 'sum')).reset_index()
    tables = {'verification': ver, 'validation': validation, 'bands': bands, 'distributions': distribution, 'real_windows': windows}
    for name, frame in tables.items():
        frame.to_csv(args.report_dir / f'v9_D1b_{name}.csv', index=False, float_format='%.17g')
    failures = []
    if not ver['Rule inside joint CI'].all():
        failures.append('rule outside simultaneous 95% CI')
    if ver['p Holm'].lt(.05).any():
        failures.append('verification rejected after Holm')
    if validation['p Holm (per stream)'].lt(.05).any():
        failures.append('validation feature rejected after Holm')
    if bands['p Holm'].lt(.05).any():
        failures.append('band coverage rejected after Holm')
    summary = {'passed': not failures, 'failures': failures, 'chains': len(match), 'rows': int(match.Rows.sum()),
               'max_row_error': float(match['Max absolute error'].max()), 'verification_metrics': len(ver),
               'verification_rejected_holm': int(ver['p Holm'].lt(.05).sum()),
               'validation_features': len(validation), 'validation_rejected_holm': int(validation['p Holm (per stream)'].lt(.05).sum()),
               'band_tests': len(bands), 'band_rejected_holm': int(bands['p Holm'].lt(.05).sum()),
               'ci_convention': '95% simultaneous Bonferroni over 11 ER metrics, source document 6.2; marginal 95% also reported'}
    (args.report_dir / 'v9_D1b_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    report = ['# Kiểm tra phân phối D1b', '', '**' + ('PASS' if not failures else 'STOP / FAIL') + '**',
              '', f'{len(chain_entries)} chuỗi độc lập × 20 tuần; số đo và kiểm định lấy từ chính CSV đã ghi.',
              'Tái sử dụng instance_metrics, theoretical_values(W=20), load_arrivals, add_windows, daily_counts, weekly_counts, mc_vs_data, band_coverage và holm.',
              'KTC 95% đồng thời Bonferroni cho 11 chỉ số ER theo mục 6.2; kèm KTC 95% riêng lẻ. t-test một mẫu, Holm trên 11 chỉ số.',
              'Không có NE trong kiểm tra này. SetUp/CleanUp cũng chỉ tính ER. Đây là kiểm tra ghép dữ liệu với mẫu nhỏ, không thay thế kiểm chứng bộ sinh trong tài liệu.',
              'Validation giữ nguyên chuỗi 20 tuần đã sinh; hiệu ứng tuần 1 của loại 3 vì vậy xuất hiện 1/20 tuần, khác mô phỏng 10 tuần trong tài liệu.',
              'Holm validation theo từng Category như hàm nguồn; Holm dải phủ trên 6 test ER. Không bác bỏ không phải là chứng minh phân phối đúng.',
              '', '## Khớp từng dòng', '', table(match), '', '## Verification', '', table(ver),
              '', '## Ngày dữ liệu thật đầy đủ', '', table(windows), '', '## Validation', '', table(validation),
              '', '## Dải 95%', '', table(bands), '', '## Đối chiếu phân phối (Bảng 1)', '', table(distribution)]
    if failures:
        report += ['', '## Điều kiện dừng', '', *['- ' + f for f in failures]]
    (args.report_dir / 'v9_D1b_check.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if not failures else 2


if __name__ == '__main__':
    raise SystemExit(main())
