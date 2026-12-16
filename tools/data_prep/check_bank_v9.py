"""Check saved v9 bank tables against the manifest and modeling targets."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ot_ppo import config
from ot_ppo.inputs.loader import MultiBaselineLoader
from ot_ppo.scenario.input_model import input_modeling as im
from ot_ppo.scenario.monte_carlo import BREAKDOWN_EXCLUSIONS
from tools.data_prep.build_bank_v9 import _sha256, read_v9_schedule_manifest
from ot_ppo.scenario.providers import FileScenarioProvider


def save_weekly_loads(out, groups):
    import matplotlib.pyplot as plt

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    for ax, (split, schedules) in zip(axes, groups.items()):
        for instance, chain, _, path in schedules:
            frame = pd.read_csv(path, usecols=["week_id", "duration_hr"])
            hours = frame.groupby("week_id").duration_hr.sum().reindex(config.V9_BANK_WEEKS)
            deviation = 100 * (hours / hours.mean() - 1)
            rows.extend({"split":split, "instance_id":instance, "chain_id":chain, "week_id":w,
                         "duration_hr":hours[w], "deviation_percent":deviation[w]} for w in hours.index)
            ax.plot(hours.index, deviation, color=f"C{int(instance[1:])}", alpha=.55)
        ax.axhline(10,color=".45",linestyle="--")
        ax.axhline(-10,color=".45",linestyle="--")
        ax.axhline(0,color=".75",linewidth=.8)
        ax.set(title=split, xlabel="Week", xticks=[1, 3, 5, 7, 10], ylim=(-11, 11))
    axes[0].set_ylabel("Deviation from chain mean (%)")
    pd.DataFrame(rows).to_csv(out/"v9_bank_weekly_loads.csv",index=False,mode="x")
    with (out/"v9_bank_weekly_loads.png").open("xb") as handle:
        fig.savefig(handle,format="png",dpi=150)
    plt.close(fig)


def main():
    folder = config.SCENARIO_BANK_V9_DIR
    meta = json.loads((folder / "bank_meta.json").read_text(encoding="utf-8"))
    groups, hashes = read_v9_schedule_manifest()
    input_dir = config.NE_PARAMS_FILE.parent / "input_model"
    source_params = input_dir / "simulation_params.json"
    breakdown_params = input_dir / "breakdown_params.json"
    assert (meta["bank_version"], meta["R"], meta["K"]) == (9, 5, config.V9_BANK_K)
    assert meta["schedule_hashes"] == hashes
    for field, path in (("manifest_sha256", config.ROLLING_V9_MANIFEST),
                        ("simulation_params_sha256", source_params), ("breakdown_params_sha256", breakdown_params)):
        assert meta[field] == _sha256(path), field
    for name, digest in meta["file_hashes"].items():
        assert digest == _sha256(folder / name), name

    params = im.load_simulation_params(source_params)
    expected_ne = im.theoretical_values(params)["NE cases/week"]
    expected_or = json.loads(breakdown_params.read_text(encoding="utf-8"))["expected_weekly_breakdowns_post_filter"]
    by_split, scenario_rows, simulated = {}, [], []
    provider = FileScenarioProvider(folder)
    failures = []
    for split, schedules in groups.items():
        k_count = config.V9_BANK_K[split]
        scenarios = pd.read_csv(folder / f"scenarios_{split}.csv").set_index("scenario_id", verify_integrity=True)
        ne = pd.read_csv(folder / f"ne_cases_{split}.csv")
        breakdowns = pd.read_csv(folder / f"breakdowns_{split}.csv")
        elective = pd.read_csv(folder / f"elective_actual_{split}.csv")
        expected = {(i, r, w, k) for i, r, _, _ in schedules for w in config.V9_BANK_WEEKS for k in range(k_count)}
        keys = list(zip(scenarios.instance_id, scenarios.chain_id, scenarios.week_id, scenarios.k))
        assert len(keys) == len(expected) and set(keys) == expected and set(scenarios.split) == {split}
        scenario_rows.append(scenarios.reset_index())
        for name, frame, key in [("ne_cases", ne, ["case_id"]), ("breakdowns", breakdowns, ["day_index","or_id"]),
                                 ("elective_actual", elective, ["case_id"])]:
            assert len(frame) == meta["row_counts"][f"{name}_{split}.csv"], (split, name)
            assert not frame.duplicated(["scenario_id", *key]).any(), (split, name)
            assert set(frame.scenario_id) <= set(scenarios.index), (split, name)
        for frame, count in [(ne,"n_ne"), (breakdowns,"n_breakdowns")]:
            actual = frame.groupby("scenario_id").size().reindex(scenarios.index, fill_value=0)
            assert actual.eq(scenarios[count]).all(), (split, count)
        assert not any(set(pair) <= set(rooms) for rooms in breakdowns.groupby(["scenario_id","day_index"]).or_id
                       .apply(list) for pair in BREAKDOWN_EXCLUSIONS)
        assert breakdowns.or_id.between(1,21).all() and breakdowns.end_abs_hr.sub(breakdowns.start_abs_hr).eq(24).all()
        assert ne.specialty.between(1,27).all() and elective.actual_block_hr.gt(0).all()
        loader = MultiBaselineLoader({(split, i, r): path for i, r, _, path in schedules})
        provider.load_bank(folder, split)
        for scenario in provider.iter_split(split):
            start = 168 * (scenario.week_id - 1)
            cases = loader.for_scenario(scenario).get_window_cases(start, start + 168 + config.LOOKAHEAD_HR)
            assert set(scenario.elective_actual_block_hr) == {c.case_id for c in cases}, scenario.scenario_id
            assert all(start <= n.arrival_abs_hr < start + 168 for n in scenario.ne_events), scenario.scenario_id
            assert all(start // 24 <= d < start // 24 + 7 for d, _ in scenario.breakdowns), scenario.scenario_id
        for col, target in (("n_ne", expected_ne), ("n_breakdowns", expected_or)):
            ci = stats.ttest_1samp(scenarios[col], target).confidence_interval()
            by_split.setdefault(split, {})[col] = (float(scenarios[col].mean()), float(ci.low), float(ci.high))
        by_split[split]["episodes"] = len(scenarios)
        elapsed = ne.arrival_abs_hr - (ne.scenario_id.map(scenarios.week_id) - 1) * 168
        simulated.append(pd.DataFrame({
            "Instance":ne.scenario_id, "Key":0, "In_Window":1, "WindowDays":7,
            "Day":ne.dow, "Weekday":ne.dow, "HourOffset":ne.arrival_hr_of_day.astype(int),
            "ArrivalTime":elapsed, "SpecialtyNum":ne.specialty, im.SETUP:ne.setup_hr, im.CLEAN:ne.cleanup_hr,
            "Duration (Actual)":ne.actual_block_hr-ne.setup_hr-ne.cleanup_hr,
        }))
        print(f"{split}: checked {len(scenarios)} episodes, {len(ne)} NE cases, {len(breakdowns)} breakdowns", flush=True)
    all_scenarios = pd.concat(scenario_rows, ignore_index=True)
    assert not all_scenarios.scenario_id.duplicated().any() and not all_scenarios.seed_entropy.duplicated().any()
    pooled = {}
    for col, target in (("n_ne", expected_ne), ("n_breakdowns", expected_or)):
        values = all_scenarios[col]
        ci = stats.ttest_1samp(values,target).confidence_interval()
        pooled[col] = (float(values.mean()), float(ci.low), float(ci.high), float(target))
        if not ci.low <= target <= ci.high:
            failures.append(f"{col}: target {target:.6f} outside pooled 95% CI [{ci.low:.6f}, {ci.high:.6f}]")
    observed = []
    for i in range(6):
        data = pd.read_excel(config.DATA_RAW_DIR / "instances_clean" / f"Instance{i}_clean.xlsx", sheet_name="Arrivals")
        data = data.rename(columns=im.COLUMN_MAP)
        observed.append(data.loc[data["Elective?"].eq(0)].assign(Instance=i,Stream="NE",Key=0))
    real = im.add_windows(pd.concat(observed, ignore_index=True))
    daily = im.daily_counts(real)
    weekly = im.weekly_counts(daily)
    validation, sim_daily, sim_weekly = im.mc_vs_data(real,daily,weekly,pd.concat(simulated,ignore_index=True))
    bands = im.band_coverage(weekly,daily,sim_weekly,sim_daily)
    bands["p Holm"] = im.holm(bands["Binomial p"])
    failures.extend(validation.loc[validation["p Holm (per stream)"].lt(.05),"Feature"].tolist())
    failures.extend(bands.loc[bands["p Holm"].lt(.05),"Quantity"].tolist())
    out = config.RESULTS_DIR / "step2_scenario_bank"
    save_weekly_loads(out, groups)
    validation.to_csv(out/"v9_bank_NE_validation.csv",index=False,mode="x")
    bands.to_csv(out/"v9_bank_NE_bands.csv",index=False,mode="x")
    result = {"passed":not failures,"by_split":by_split,"pooled":pooled,"failures":failures}
    with (out/"v9_bank_check.json").open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2)
    lines = ["# S3 — kiểm tra scenario bank v9", "", "**Đạt**" if not failures else "**DỪNG**", "",
             "| Tập | Episode | NE trung bình/tuần | OR hỏng trung bình/tuần |", "|---|---:|---:|---:|"]
    lines.extend(f"| {split} | {r['episodes']} | {r['n_ne'][0]:.4f} | {r['n_breakdowns'][0]:.4f} |" for split,r in by_split.items())
    lines += ["", "38 lịch đạt tải, khớp hash. Episode cân bằng, không trùng seed/ID. Tất cả episode nạp được và dùng đúng lịch. Không có cặp OR cấm cùng hỏng.", ""]
    lines.extend(f"- {col}: TB {m:.4f}, KTC 95% [{lo:.4f}; {hi:.4f}], mục tiêu {goal:.4f}." for col,(m,lo,hi,goal) in pooled.items())
    lines += ["", "Kiểm định NE theo Holm và dải phủ xem hai CSV đính kèm trong thư mục báo cáo.", ""]
    lines.extend(f"- Không đạt: {failure}" for failure in failures)
    with (out/"v9_bank_check.md").open("x",encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")
    print(json.dumps(result,indent=2))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
