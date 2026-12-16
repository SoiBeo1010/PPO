"""Collect (public features -> true tau_s) rows for the Gaussian Process (spec 5.1).

Runs WeekOREnv on train or val split (never test) with 50% OpenSchedulingPolicy / 50% RandomPolicy
and WAIT_TOL_HR = 2.0. Records at all 3 moments of v8 4.0:
  - "0800"  : predictor.compute(schedule, 24*day, public_breakdowns, "08:00") on new day
  - "before": env._predict_result before env.step()
  - "after" : predictor.compute(schedule, env.t_now, public_breakdowns, "after") right after env.step()

Intermediate pool (with ``moment`` column) -> data_processed/gp/_pool_{split}.csv (gitignored).
Final stratified 1,000 rows (6 columns: GP_FEATURES + tau_real, no ID/moment columns) -> data_processed/gp/gp_{split}.csv.

    python tools/gp/collect_gp_data.py --split train --pool-rows 6000 --n-rows 1000
    python tools/gp/collect_gp_data.py --split val   --pool-rows 2000 --n-rows 1000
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
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.policies.random_policy import RandomPolicy
from ot_ppo.predict import Predictor
from ot_ppo.predict.gp_model import GP_FEATURES
from ot_ppo.predict.tau_actual import compute_tau_actual, scenario_breakdowns_by_day  # offline only
from ot_ppo.scenario.providers import FileScenarioProvider

BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, float("inf"))]
BIN_LABELS = ["(0, 1]", "(1, 2]", "(2, 4]", "> 4"]


def stratified_sample(df: pd.DataFrame, n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Stratified sample across the 4 tau_plan bins; shortfalls redistributed evenly to remaining bins."""
    if len(df) <= n_rows:
        return df.reset_index(drop=True)
    bin_dfs = [
        df[(df["tau_plan"] > lo) & (df["tau_plan"] <= hi)]
        for lo, hi in BINS
    ]
    takes = [0] * len(BINS)
    remaining = n_rows
    active = list(range(len(BINS)))
    while remaining > 0 and active:
        quota = max(1, remaining // len(active))
        next_active = []
        for idx in active:
            avail = len(bin_dfs[idx]) - takes[idx]
            add = min(avail, quota, remaining)
            takes[idx] += add
            remaining -= add
            if len(bin_dfs[idx]) - takes[idx] > 0:
                next_active.append(idx)
            if remaining == 0:
                break
        if next_active == active and quota == 0:
            break
        active = next_active

    parts = [
        bin_dfs[idx].sample(n=takes[idx], random_state=int(rng.integers(1 << 31)))
        for idx in range(len(BINS)) if takes[idx] > 0
    ]
    got = pd.concat(parts)
    return got.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)


def _record_moment(records: list[dict], res, schedule, truth_days, static, ne_params, moment: str,
                   per_decision: int, rng: np.random.Generator) -> None:
    if res is None:
        return
    eligible = [s for s, sm in res.summaries.items() if sm.tau_plan > 0.0 and sm.lam > 0.0]
    if not eligible:
        return
    chosen = rng.choice(eligible, size=min(per_decision, len(eligible)), replace=False)
    real = compute_tau_actual(
        schedule, res.t, truth_days, static, ne_params, [int(s) for s in chosen]
    )
    for s in chosen:
        sm = res.summaries[int(s)]
        row = {f: float(getattr(sm, f)) for f in GP_FEATURES}
        row["tau_real"] = float(real[int(s)])
        row["moment"] = moment
        records.append(row)


def collect(split: str, n_rows: int, pool_rows: int, max_weeks: int, seed: int,
            per_decision: int, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, split)
    predictor = Predictor(static, ne_params, mode="plan", risk_profile=False, log=False)

    all_scenarios = list(provider.iter_split(split))
    perm = rng.permutation(len(all_scenarios))
    scenarios = [all_scenarios[int(i)] for i in perm]

    records: list[dict] = []
    t_start = time.time()

    for w, scenario in enumerate(scenarios):
        if w >= max_weeks or len(records) >= pool_rows:
            break
        env = WeekOREnv(loader, static, provider, seed=seed + w, predictor=predictor)
        obs, _ = env.reset(options={"scenario": scenario})
        open_sched = OpenSchedulingPolicy(env.omega_max)
        rand = RandomPolicy(seed=seed + w)
        truth_days = scenario_breakdowns_by_day(scenario)
        seen_days: set[int] = set()

        while not env.terminated and len(records) < pool_rows:
            day = int(env.t_now // 24)
            if day not in seen_days:
                seen_days.add(day)
                res_0800 = predictor.compute(env.schedule, 24.0 * day, env.public_breakdowns, "08:00")
                _record_moment(records, res_0800, env.schedule, truth_days, static, ne_params, "0800", per_decision, rng)

            _record_moment(records, env._predict_result, env.schedule, truth_days, static, ne_params, "before", per_decision, rng)

            action = open_sched.select(obs) if rng.random() < 0.5 else rand.select_action(obs["action_mask"])
            if not np.asarray(obs["action_mask"])[action]:
                action = int(np.flatnonzero(obs["action_mask"])[0])
            obs, _r, _term, _trunc, _info = env.step(action)

            if not env.terminated and len(records) < pool_rows:
                res_after = predictor.compute(env.schedule, env.t_now, env.public_breakdowns, "after")
                _record_moment(records, res_after, env.schedule, truth_days, static, ne_params, "after", per_decision, rng)

        if verbose:
            print(f"[{split}] week {w + 1} ({scenario.scenario_id}): {len(records)} pool rows ({time.time() - t_start:.1f}s)", flush=True)

    pool_df = pd.DataFrame.from_records(records, columns=GP_FEATURES + ["tau_real", "moment"])
    sampled_with_moment = stratified_sample(pool_df, n_rows, rng)
    final_df = sampled_with_moment[GP_FEATURES + ["tau_real"]].copy()
    return final_df, pool_df, sampled_with_moment


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--n-rows", type=int, default=1000)
    ap.add_argument("--pool-rows", type=int, default=None)
    ap.add_argument("--max-weeks", type=int, default=80)
    ap.add_argument("--per-decision", type=int, default=4, help="specialties sampled per moment")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pool_target = args.pool_rows or (6000 if args.split == "train" else 2000)
    out = args.out or (config.DATA_PROCESSED_DIR / "gp" / f"gp_{args.split}.csv")
    pool_out = out.parent / f"_pool_{args.split}.csv"

    final_df, pool_df, sampled_meta = collect(
        args.split, args.n_rows, pool_target, args.max_weeks, args.seed + (0 if args.split == "train" else 1000),
        args.per_decision,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pool_df.to_csv(pool_out, index=False, lineterminator="\n", float_format="%.10f")
    final_df.to_csv(out, index=False, lineterminator="\n", float_format="%.10f")

    print(f"Wrote pool {len(pool_df)} rows to {pool_out}")
    print(f"Wrote {len(final_df)} rows to {out}")
    print("Pool moment counts:", pool_df["moment"].value_counts().to_dict())
    print("Sampled moment counts:", sampled_meta["moment"].value_counts().to_dict())
    for (lo, hi), label in zip(BINS, BIN_LABELS):
        c_pool = int(((pool_df["tau_plan"] > lo) & (pool_df["tau_plan"] <= hi)).sum())
        c_samp = int(((final_df["tau_plan"] > lo) & (final_df["tau_plan"] <= hi)).sum())
        print(f"  bin {label}: pool={c_pool}, sampled={c_samp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
