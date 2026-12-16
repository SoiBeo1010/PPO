"""Offline comparison between the v8 bank and the legacy MC workbook."""

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data_raw" / "NE_MonteCarlo_Weeks.xlsx"
OUT = ROOT / "results" / "step2_scenario_bank" / "I0_bank_compare_old_MC.md"
BANK = ROOT / "data_processed" / "scenario_bank"


def main() -> int:
    old = pd.read_excel(RAW, sheet_name="NE_Scenarios")
    train_ne = pd.read_csv(BANK / "ne_cases_train.csv")
    out = [
        "# I0 Bank Comparison with Legacy NE Monte Carlo",
        "",
        "| Metric | Legacy workbook | v8 bank (train) |",
        "|---|---:|---:|",
        f"| Rows / scenarios | {len(old)} | {len(train_ne)} |",
        f"| Mean arrivals per day | {len(old) / 35:.4f} | {len(train_ne) / 5600:.4f} |",
        f"| Specialty 17 frequency | {(old['SpecialtyNum'] == 17).mean():.4f} | {(train_ne['specialty'] == 17).mean():.4f} |",
        f"| Specialty 2 frequency | {(old['SpecialtyNum'] == 2).mean():.4f} | {(train_ne['specialty'] == 2).mean():.4f} |",
        f"| Specialty 18 frequency | {(old['SpecialtyNum'] == 18).mean():.4f} | {(train_ne['specialty'] == 18).mean():.4f} |",
    ]
    if "Duration_Actual_Total_hr" in old:
        pass
    if "Duration_Actual_Total_hr" in old.columns:
        old_actual = old["Duration_Actual_Total_hr"]
    elif "Duration (Actual)" in old.columns:
        old_actual = old["Duration (Actual)"]
    else:
        old_actual = pd.Series(dtype=float)
    new_actual_surgery = (
        train_ne["actual_block_hr"] - train_ne["setup_hr"] - train_ne["cleanup_hr"]
    )
    old_actual_surgery = pd.to_numeric(old_actual, errors="coerce")
    out.append(
        f"| Mean actual surgery/block | {old_actual_surgery.mean():.4f} | "
        f"{new_actual_surgery.mean():.4f} (surgery); {train_ne['actual_block_hr'].mean():.4f} (block) |"
    )
    out.extend([
        "",
        "Differences are informational only. The legacy workbook uses Instance 0 frequencies instead of Data_surgical_request for specialties, has rounded Mu/Sigma, covers 5 weeks, and does not provide OR breakdowns or observed elective surgery times.",
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
