"""Reward v3 (Reward_Action2_MDP_VI_v3): weekly cost of simple policies for several lambda_C.

U = OT + lambda_C * CL + lambda_W * W, lambda_W = 2, W includes Q(S). Policies do not read the reward, so each
policy is run once and U for every lambda_C is computed from the end-of-week components (OT, CL, W in minutes,
OT_known / CL / W_known of the final state S_T). Also reports the number of decision points per week and the
share of emergency cases decided by the auto rules of WeekOREnv._handle_auto_or_forced.

Output: results/step3_environment/reward_v3/I0_reward_v3_lambda_c.md and .csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config  # noqa: E402
from ot_ppo.env.week_env import WeekOREnv  # noqa: E402
from ot_ppo.env.schedule_state import CaseType  # noqa: E402
from ot_ppo.inputs.loader import BaselineLoader  # noqa: E402
from ot_ppo.inputs.static_params import StaticParams  # noqa: E402
from ot_ppo.scenario.providers import FileScenarioProvider  # noqa: E402
from tools.audit.wait_tol_sensitivity import POLICIES, _make_policy  # noqa: E402

LAMBDA_C = [1.0, 1.5, 2.0, 3.0]
LAMBDA_W = 2.0
OUT_DIR = ROOT / "results" / "step3_environment" / "reward_v3"


def run_policy(pname, scenarios, loader, static, provider):
    saved = (config.REWARD_MODE, config.W_REWARD_WEIGHT, config.WAIT_TOL_HR)
    config.REWARD_MODE, config.W_REWARD_WEIGHT, config.WAIT_TOL_HR = "next_state", LAMBDA_W, 2.0
    try:
        rows = []
        for idx, scen in enumerate(scenarios):
            env = WeekOREnv(loader, static, provider, seed=5000 + idx)
            obs, _ = env.reset(options={"scenario": scen})
            pol = _make_policy(pname, env.omega_max, 5000 + idx)
            steps = 0
            while not env.terminated:
                act = pol.select_action(np.asarray(obs["action_mask"])) if pname == "random" else pol.select(obs)
                obs, _, _, _, _ = env.step(act)
                steps += 1
            k = env.episode_kpis()
            n_ne = sum(1 for c in env.schedule.cases.values()
                       if c.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE))
            rows.append({
                "policy": pname, "week": scen.week_id, "k": scen.k, "steps": steps,
                "OT": k["OT_known_final_min"], "CL": k["CL_final_min"], "W": k["W_known_final_min"],
                "n_cancel": k["n_cancel_m2"] + k["n_cancel_m3"], "n_ne": n_ne,
                "n_auto": env.n_auto, "n_forced": env.n_forced,
            })
        return rows
    finally:
        config.REWARD_MODE, config.W_REWARD_WEIGHT, config.WAIT_TOL_HR = saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    scenarios = list(provider.iter_split("val"))[:args.episodes]
    t_start = time.perf_counter()

    all_rows = []
    for p in POLICIES:
        rows = run_policy(p, scenarios, loader, static, provider)
        all_rows += rows
        print(f"{p}: OT={np.mean([r['OT'] for r in rows]):.0f} CL={np.mean([r['CL'] for r in rows]):.0f} "
              f"W={np.mean([r['W'] for r in rows]):.0f} steps={np.mean([r['steps'] for r in rows]):.1f}", flush=True)

    with open(OUT_DIR / "I0_reward_v3_lambda_c.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)

    L = ["# I0 reward v3: weekly cost U = OT + lambda_C * CL + 2 W of simple policies", "",
         f"Split `val`, {len(scenarios)} weeks, WAIT_TOL_HR = 2.0, PREDICT_MODE env without predictor, "
         f"seeds 5000+idx. Elapsed {time.perf_counter() - t_start:.1f}s. Minutes per week (mean).", "",
         "| Policy | OT | CL | W | Cancels/week | " + " | ".join(f"U (lambda_C={lc:g})" for lc in LAMBDA_C) + " |",
         "|---|---:|---:|---:|---:|" + "---:|" * len(LAMBDA_C)]
    for p in POLICIES:
        rs = [r for r in all_rows if r["policy"] == p]
        ot, cl, wt = (float(np.mean([r[x] for r in rs])) for x in ("OT", "CL", "W"))
        nc = float(np.mean([r["n_cancel"] for r in rs]))
        us = [ot + lc * cl + LAMBDA_W * wt for lc in LAMBDA_C]
        L.append(f"| {p} | {ot:.0f} | {cl:.0f} | {wt:.0f} | {nc:.1f} | " + " | ".join(f"{u:.0f}" for u in us) + " |")
    L += ["", "## Decision points and auto rules", "",
          "| Policy | Steps/week mean | min | max | NE/week | Auto (i)+(ii) % | Forced (iii) % | W per NE (min) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in POLICIES:
        rs = [r for r in all_rows if r["policy"] == p]
        st = [r["steps"] for r in rs]
        ne = sum(r["n_ne"] for r in rs)
        L.append(f"| {p} | {np.mean(st):.1f} | {min(st)} | {max(st)} | {ne / len(rs):.1f} | "
                 f"{100 * sum(r['n_auto'] for r in rs) / max(1, ne):.2f} | "
                 f"{100 * sum(r['n_forced'] for r in rs) / max(1, ne):.2f} | "
                 f"{sum(r['W'] for r in rs) / max(1, ne):.1f} |")
    (OUT_DIR / "I0_reward_v3_lambda_c.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'I0_reward_v3_lambda_c.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
