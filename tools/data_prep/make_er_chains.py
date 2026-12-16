"""Generate ER chains using the unchanged, copied input-modeling generator.

Column mapping to mc_sample_weeks.csv / rolling_replan.py is the identity:
Week and every input_modeling.OUT_COLUMNS column retain their names and values.
ArrivalTime is continuous HOURS since Monday 08:00 of week 1 (not working hours).
Duration (Expected), Duration (Actual), SetUp (hours), CleanUp (hours), and
NoticeRequired (hours) are HOURS; DaysWaiting is DAYS. Category, SpecialtyNum,
SurgeonNum are 1-based IDs; Elective? and Will Cancel? are 0/1 flags.
No rounding, resampling, time shift, row reordering, or extra random draws occur.
Hidden actual durations/cancellation flags remain in the chain for validation;
the existing requests_to_pool removes them before scheduling (A61).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ot_ppo.scenario.input_model import input_modeling as im

PARAMS = ROOT / "data_processed/input_model/simulation_params.json"
BASES = {"train": 10000, "val": 20000, "test": 30000}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=BASES, required=True)
    parser.add_argument("--instances", nargs="+", required=True)
    parser.add_argument("--n-chains", type=int, required=True)
    parser.add_argument("--weeks", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data_processed/er_chains")
    args = parser.parse_args()
    if not 1 <= args.n_chains <= 1000 or args.weeks < 1:
        parser.error("n-chains must be 1..1000 and weeks must be positive")
    try:
        ids = [int(s[1:]) for s in args.instances if s.startswith("I")]
        if len(ids) != len(args.instances) or len(set(ids)) != len(ids) or not set(ids) <= set(range(6)):
            raise ValueError()
    except ValueError:
        parser.error("instances must be unique I0..I5")
    allowed = {"train": {0, 1, 2, 3}, "val": {0, 1, 2, 3}, "test": {4, 5}}
    if not set(ids) <= allowed[args.split]:
        parser.error("instance roles must follow v9 train/val I0-I3; test I4-I5")
    folder = args.out_dir / args.split
    paths = [folder / f"I{i}_R{r:02d}.csv" for i in ids for r in range(args.n_chains)]
    meta_path = folder / "er_chains_meta.json"
    if meta_path.exists() or any(p.exists() for p in paths):
        parser.error("refusing to overwrite existing chains or metadata")
    folder.mkdir(parents=True, exist_ok=True)
    params = im.load_simulation_params(PARAMS)
    meta = {"split": args.split, "weeks": args.weeks, "seed_formula": "base + 1000*i + r",
            "base": BASES[args.split], "params_sha256": sha256(PARAMS),
            "generator_sha256": sha256(im.__file__), "column_mapping": "identity; see module docstring",
            "chains": []}
    for i in ids:
        for r in range(args.n_chains):
            seed = BASES[args.split] + 1000 * i + r
            scenario = im.generate_scenario(params, n_weeks=args.weeks, seed=seed)
            er = scenario.loc[scenario["Elective?"].eq(1)].reset_index(drop=True)
            path = folder / f"I{i}_R{r:02d}.csv"
            er.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")
            row = {"file": path.name, "instance_id": f"I{i}", "chain_id": f"I{i}_R{r:02d}",
                   "r": r, "seed": seed, "weeks": args.weeks, "rows": len(er),
                   "category_counts": {str(int(k)): int(v) for k, v in er.Category.value_counts().items()},
                   "sha256": sha256(path)}
            meta["chains"].append(row)
            print(f"{path.name}: seed={seed}, rows={len(er)}, sha256={row['sha256'][:12]}", flush=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
