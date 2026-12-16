"""Check 2,000 independent v9 NE weeks against the source model and real data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ot_ppo import config
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.scenario.input_model import input_modeling as im
from tools.data_prep.build_bank_v9 import _sample_week_ne_v8

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/step2_scenario_bank"


def main():
    params = im.load_simulation_params(ROOT / "data_processed/input_model/simulation_params.json")
    old_params = load_ne_params(config.NE_PARAMS_FILE)
    old_rows, old_counts, weeks = [], [], []
    for k in range(2000):
        week = im.generate_ne_week(params["NE"], np.random.default_rng(90000+k))
        week["Instance"] = k
        weeks.append(week)
        old, _, _ = _sample_week_ne_v8(old_params, "train", "I0", 1, k, f"check_{k}")
        old_counts.append(len(old))
        old_rows.extend(old)
    sim = pd.concat(weeks, ignore_index=True)
    sim = sim.assign(Stream="NE", Key=0, WindowDays=7, In_Window=1,
                     Day=(sim.ArrivalTime // 24).astype(int),
                     Weekday=(sim.ArrivalTime // 24).astype(int) % 7,
                     HourOffset=(sim.ArrivalTime % 24).astype(int))
    frames = []
    for i in range(6):
        frame = pd.read_excel(ROOT / f"data_raw/instances_clean/Instance{i}_clean.xlsx",
                              sheet_name="Arrivals").rename(columns=im.COLUMN_MAP)
        frames.append(frame.loc[frame["Elective?"].eq(0)].assign(Instance=i, Stream="NE", Key=0))
    real = im.add_windows(pd.concat(frames, ignore_index=True))
    daily = im.daily_counts(real)
    weekly = im.weekly_counts(daily)
    validation, mdaily, mweekly = im.mc_vs_data(real, daily, weekly, sim)
    bands = im.band_coverage(weekly, daily, mweekly, mdaily)
    bands["p Holm"] = im.holm(bands["Binomial p"])

    theory = im.theoretical_values(params, W=1)
    rows = []
    rates = np.array([sp["lam"] for sp in params["NE"]["spec"].values()])
    for label, values, target in [
        ("NE cases/week", mweekly.Total, theory["NE cases/week"]),
        ("NE mean duration (h)", sim.groupby("Instance")["Duration (Actual)"].mean(), theory["NE mean duration (h)"]),
        ("NE setup", sim.groupby("Instance")[im.SETUP].mean(), .125),
        ("NE cleanup", sim.groupby("Instance")[im.CLEAN].mean(), .125),
    ]:
        test = stats.ttest_1samp(values, target)
        ci = test.confidence_interval(confidence_level=1-.05/4)
        rows.append(dict(metric=label,mean=values.mean(),target=target,low=ci.low,high=ci.high,p=test.pvalue))
    verification = pd.DataFrame(rows)
    verification["p Holm"] = im.holm(verification.p)
    old = pd.DataFrame(old_rows)
    old_dur = old.actual_block_hr-old.setup_hr-old.cleanup_hr
    dropped = set(old_params.dropped_specialties)
    shared = sim.loc[~sim.SpecialtyNum.isin(dropped), "SpecialtyNum"]
    compare = pd.DataFrame([
        ("weekly counts", stats.ks_2samp(old_counts,mweekly.Total).pvalue),
        ("specialty mix", im.chi2_table(pd.concat([old.specialty.value_counts(),sim.SpecialtyNum.value_counts()],axis=1).fillna(0).T)[1]),
        ("shared specialty mix", im.chi2_table(pd.concat([old.specialty.value_counts(),shared.value_counts()],axis=1).fillna(0).T)[1]),
        ("duration", stats.ks_2samp(old_dur,sim["Duration (Actual)"]).pvalue),
        ("hour", im.chi2_table(pd.concat([old.arrival_hr_of_day.astype(int).value_counts(),sim.HourOffset.value_counts()],axis=1).fillna(0).T)[1]),
    ],columns=["metric","p"])
    compare["p Holm"] = im.holm(compare.p)
    for tag, frame in [("verification",verification),("validation",validation),("bands",bands),("old_vs_new",compare)]:
        frame.to_csv(OUT/f"v9_P2_NE_{tag}_explained.csv",index=False,mode="x")
    result = {
        "weeks": 2000, "theoretical_rate_per_week": float(rates.sum()*168),
        "verification_rejected": verification.loc[verification["p Holm"].lt(.05),"metric"].tolist(),
        "validation_rejected": validation.loc[validation["p Holm (per stream)"].lt(.05),"Feature"].tolist(),
        "bands_rejected": bands.loc[bands["p Holm"].lt(.05),"Quantity"].tolist(),
        "old_vs_new_rejected": compare.loc[compare["p Holm"].lt(.05),"metric"].tolist(),
        "verification_ci_misses": verification.loc[~verification.target.between(verification.low,verification.high),"metric"].tolist(),
    }
    with (OUT/"v9_P2_NE_summary_explained.json").open("x",encoding="utf8") as handle:
        json.dump(result,handle,indent=2)
    print(json.dumps(result,indent=2))
    other = [result[key] for key in ("verification_rejected", "validation_rejected", "bands_rejected", "verification_ci_misses")]
    unexplained = set(result["old_vs_new_rejected"]) - {"specialty mix"}
    return 2 if any(other) or unexplained else 0


if __name__ == "__main__":
    raise SystemExit(main())
