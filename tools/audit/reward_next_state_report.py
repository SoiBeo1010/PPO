"""Prompt 06R Part D3: reward next_state (File 1 v2) per policy, 20 val weeks, WAIT_TOL_HR = 2.0.

Reward does not change the trajectory (test N9), so each policy is run once in mode next_state with
lambda_W = 1, and the return for other lambda_W values is obtained by telescoping:
    return(lambda) = -[U_final(lambda) - U_initial(lambda)] / 60.
A second run in mode "immediate" gives the P04c return for comparison.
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
from ot_ppo.scenario.providers import FileScenarioProvider  # noqa: E402
from tools.audit.wait_tol_sensitivity import POLICIES, _make_policy  # noqa: E402

LAMBDAS = [0.0, 0.5, 1.0, 2.0]


def run_policy(pname, scenarios, loader, static, provider, mode):
    saved = (config.REWARD_MODE, config.W_REWARD_WEIGHT, config.WAIT_TOL_HR)
    config.REWARD_MODE, config.W_REWARD_WEIGHT, config.WAIT_TOL_HR = mode, 1.0, 2.0
    try:
        eps = []
        for idx, scen in enumerate(scenarios):
            env = WeekOREnv(loader, static, provider, seed=5000 + idx)
            obs, _ = env.reset(options={"scenario": scen})
            u0 = env._u_dec
            pol = _make_policy(pname, env.omega_max, 5000 + idx)
            ret, r_act, r_exo, rewards = 0.0, [], [], []
            while not env.terminated:
                act = pol.select_action(np.asarray(obs["action_mask"])) if pname == "random" else pol.select(obs)
                obs, r, _, _, info = env.step(act)
                ret += r
                rewards.append(r)
                r_act.append(info.get("R_act", 0.0))
                r_exo.append(info.get("R_exo", 0.0))
            k = env.episode_kpis()
            eps.append({"ret": ret, "u0": u0, "u1": (k["OT_known_final_min"], k["CL_final_min"], k["W_known_final_min"]),
                        "r_act": r_act, "r_exo": r_exo, "rewards": rewards})
        return eps
    finally:
        config.REWARD_MODE, config.W_REWARD_WEIGHT, config.WAIT_TOL_HR = saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "step3_environment" / "I0_reward_next_state_p06r.md")
    args = ap.parse_args()
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    scenarios = list(provider.iter_split("val"))[:args.episodes]
    t_start = time.perf_counter()

    res = {}
    for p in POLICIES:
        ns = run_policy(p, scenarios, loader, static, provider, "next_state")
        im = run_policy(p, scenarios, loader, static, provider, "immediate")
        res[p] = (ns, im)
        print(f"{p}: return(l=1) mean={np.mean([e['ret'] for e in ns]):.3f} immediate={np.mean([e['ret'] for e in im]):.3f}", flush=True)

    L = ["# I0 reward next_state (File 1 v2) – Prompt 06R", "",
         f"Split `val`, {len(scenarios)} weeks, WAIT_TOL_HR = 2.0, no predictor, seeds 5000+idx "
         f"(same as `wait_tol_sensitivity.py`). Elapsed {time.perf_counter() - t_start:.1f}s.", "",
         "Return for each lambda_W by telescoping: -[U_final - U_initial]/60 on the same trajectory (test N9).", ""]

    def ret_l(e, lam):
        u0 = e["u0"][0] + e["u0"][1] + lam * e["u0"][2]
        u1 = e["u1"][0] + e["u1"][1] + lam * e["u1"][2]
        return -(u1 - u0) / 60.0

    for lam in LAMBDAS:
        L += [f"## lambda_W = {lam}", "",
              "| Policy | Return mean | Return std | OT_known final (min) | CL final (min) | W_known final (min) | Rank |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        means = {p: float(np.mean([ret_l(e, lam) for e in res[p][0]])) for p in POLICIES}
        rank = {p: i + 1 for i, p in enumerate(sorted(POLICIES, key=lambda q: -means[q]))}
        for p in POLICIES:
            ns = res[p][0]
            rs = [ret_l(e, lam) for e in ns]
            L.append(f"| {p} | {np.mean(rs):.3f} | {np.std(rs):.3f} | {np.mean([e['u1'][0] for e in ns]):.1f} | "
                     f"{np.mean([e['u1'][1] for e in ns]):.1f} | {np.mean([e['u1'][2] for e in ns]):.1f} | {rank[p]} |")
        L.append("")
        if lam == 1.0:
            worst = min(POLICIES, key=lambda q: means[q])
            ok = worst == "lazy_m1"
            check = ("OK: lazy_m1 has the lowest return." if ok
                     else f"NOT MET: lowest return is `{worst}`, not lazy_m1 (code not changed, see note).")
            L += [f"**Direction check (lambda_W = 1):** {check}", ""]

    L += ["## Per-step components (lambda_W = 1)", "",
          "| Policy | R_act mean | R_act std | R_exo mean | R_exo std | Steps with reward > 0 |",
          "|---|---:|---:|---:|---:|---:|"]
    for p in POLICIES:
        ns = res[p][0]
        a = np.concatenate([e["r_act"] for e in ns]); x = np.concatenate([e["r_exo"] for e in ns])
        rw = np.concatenate([e["rewards"] for e in ns])
        L.append(f"| {p} | {a.mean():.4f} | {a.std():.4f} | {x.mean():.4f} | {x.std():.4f} | {100 * (rw > 0).mean():.1f}% |")
    L += ["", "## next_state (lambda_W = 1) vs immediate (P04c)", "",
          "| Policy | Return next_state | Return immediate | Difference |", "|---|---:|---:|---:|"]
    for p in POLICIES:
        a = np.mean([e["ret"] for e in res[p][0]]); b = np.mean([e["ret"] for e in res[p][1]])
        L.append(f"| {p} | {a:.3f} | {b:.3f} | {a - b:.3f} |")
    L += ["", "## GP", "",
          "GP data was not collected again and the GP was not retrained: `collect_gp_data.py` does not use the reward, "
          "and the action mask and observation are unchanged by Prompt 06R.", ""]
    args.out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
