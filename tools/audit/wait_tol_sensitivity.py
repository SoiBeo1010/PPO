"""Sensitivity analysis for WAIT_TOL_HR (Prompt 04c Part B5).

Runs WAIT_TOL_HR in {0.5, 1.0, 2.0, 4.0, None} x 5 policies (greedy, random, greedy_m2, greedy_m3, lazy_m1)
over the first 20 validation weeks and writes results/step3_environment/I0_wait_tol_sensitivity.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config  # noqa: E402
from ot_ppo.env.week_env import WeekOREnv  # noqa: E402
from ot_ppo.inputs.loader import BaselineLoader  # noqa: E402
from ot_ppo.inputs.static_params import StaticParams  # noqa: E402
from ot_ppo.policies.greedy_policy import GreedyEarliestPolicy, GreedyM2Policy, GreedyM3Policy, LazyM1Policy  # noqa: E402
from ot_ppo.policies.random_policy import RandomPolicy  # noqa: E402
from ot_ppo.scenario.providers import FileScenarioProvider  # noqa: E402

TOLS = [0.5, 1.0, 2.0, 4.0, None]
POLICIES = ["greedy", "random", "greedy_m2", "greedy_m3", "lazy_m1"]


def _make_policy(name: str, omega_max: int, seed: int):
    if name == "random":
        return RandomPolicy(seed=seed)
    return {
        "greedy": GreedyEarliestPolicy,
        "greedy_m2": GreedyM2Policy,
        "greedy_m3": GreedyM3Policy,
        "lazy_m1": LazyM1Policy,
    }[name](omega_max)


def run_cell(tol: float | None, policy_name: str, scenarios, loader, static, provider) -> dict:
    saved = config.WAIT_TOL_HR
    config.WAIT_TOL_HR = tol
    try:
        w_all: list[float] = []
        ots, cls, cancels, returns = [], [], [], []
        dp_total, dp_with_m1 = 0, 0
        for idx, scen in enumerate(scenarios):
            env = WeekOREnv(loader, static, provider, seed=5000 + idx)
            obs, _ = env.reset(options={"scenario": scen})
            pol = _make_policy(policy_name, env.omega_max, 5000 + idx)
            ret = 0.0
            while not env.terminated:
                mask = np.asarray(obs["action_mask"])
                dp_total += 1
                if mask[0::3].any():
                    dp_with_m1 += 1
                act = pol.select_action(mask) if policy_name == "random" else pol.select(obs)
                obs, r, *_ = env.step(act)
                ret += r
            kpis = env.episode_kpis()
            for c in env.schedule.cases.values():
                if c.case_type.value in ("NON_ELECTIVE", "BREAKDOWN_NE") and c.status.value != "CANCELLED":
                    arr = c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr
                    w_all.append(max(0.0, c.start_planned_hr - arr) * 60.0)
            ots.append(kpis["OT_plan_min"])
            cls.append(kpis["CL_min"])
            cancels.append(kpis["n_cancel_m2"] + kpis["n_cancel_m3"])
            returns.append(ret)
        arr_w = np.asarray(w_all, dtype=float)
        return {
            "tol": "None" if tol is None else f"{tol:.1f}",
            "policy": policy_name,
            "w_mean": float(arr_w.mean()) if len(arr_w) else 0.0,
            "w_p95": float(np.percentile(arr_w, 95)) if len(arr_w) else 0.0,
            "w_max": float(arr_w.max()) if len(arr_w) else 0.0,
            "ot_mean": float(np.mean(ots)),
            "cl_mean": float(np.mean(cls)),
            "cancel_mean": float(np.mean(cancels)),
            "pct_m1": (100.0 * dp_with_m1 / dp_total) if dp_total else 0.0,
            "ret_mean": float(np.mean(returns)),
        }
    finally:
        config.WAIT_TOL_HR = saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "step3_environment" / "I0_wait_tol_sensitivity.md")
    args = ap.parse_args()

    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, args.split)
    scenarios = list(provider.iter_split(args.split))[:args.episodes]

    t0 = time.perf_counter()
    rows = []
    for tol in TOLS:
        for pol in POLICIES:
            r = run_cell(tol, pol, scenarios, loader, static, provider)
            rows.append(r)
            print(
                f"tol={r['tol']:>4} pol={pol:<10} W_mean={r['w_mean']:6.1f} W_p95={r['w_p95']:6.1f} "
                f"W_max={r['w_max']:6.1f} OT={r['ot_mean']:6.1f} CL={r['cl_mean']:6.1f} "
                f"m1%={r['pct_m1']:5.1f} ret={r['ret_mean']:7.2f}",
                flush=True,
            )

    lines = [
        "# I0 WAIT_TOL_HR Sensitivity Analysis (Prompt 04c)",
        "",
        f"Split: `{args.split}`, episodes per cell: `{len(scenarios)}` (environment check only, no PPO). Elapsed: {time.perf_counter() - t0:.1f}s.",
        "",
        "| WAIT_TOL_HR (h) | Policy | W mean (min) | W p95 (min) | W max (min) | OT plan (min) | CL (min) | Cancels/ep | DP w/ m1 (%) | Mean return |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['tol']} | {r['policy']} | {r['w_mean']:.1f} | {r['w_p95']:.1f} | {r['w_max']:.1f} | "
            f"{r['ot_mean']:.1f} | {r['cl_mean']:.1f} | {r['cancel_mean']:.2f} | {r['pct_m1']:.1f}% | {r['ret_mean']:.3f} |"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
