"""Environment smoke & speed benchmark with and without GP predictor (Prompt 05R3 Part E).

Runs 10 validation weeks x 5 policies x 2 configs (no predict; Predictor(mode="gp") with
risk_profile=False, log=False) and writes results/step3_4_environment_smoke/I0_env_smoke_val_p05r3.md.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config  # noqa: E402
from ot_ppo.env.schedule_state import CaseStatus, CaseType  # noqa: E402
from ot_ppo.env.week_env import WeekOREnv  # noqa: E402
from ot_ppo.inputs.loader import BaselineLoader  # noqa: E402
from ot_ppo.inputs.ne_params import load_ne_params  # noqa: E402
from ot_ppo.inputs.static_params import StaticParams  # noqa: E402
from ot_ppo.policies.greedy_policy import GreedyEarliestPolicy, GreedyM2Policy, GreedyM3Policy, LazyM1Policy  # noqa: E402
from ot_ppo.policies.random_policy import RandomPolicy  # noqa: E402
from ot_ppo.predict import Predictor  # noqa: E402
from ot_ppo.scenario.providers import FileScenarioProvider  # noqa: E402

OUT_PATH = ROOT / "results" / "step3_4_environment_smoke" / "I0_env_smoke_val_p05r3.md"
POLICIES = ("greedy", "random", "greedy_m2", "greedy_m3", "lazy_m1")


def _make_policy(name: str, omega_max: int, seed: int):
    if name == "random":
        return RandomPolicy(seed=seed)
    return {
        "greedy": GreedyEarliestPolicy,
        "greedy_m2": GreedyM2Policy,
        "greedy_m3": GreedyM3Policy,
        "lazy_m1": LazyM1Policy,
    }[name](omega_max)


def run_cell(cfg_name: str, predictor, policy_name: str, scenarios, loader, static, provider) -> dict:
    reset_ms, step_ms = [], []
    returns, r_ots, r_cls = [], [], []
    w_all = []
    ot_actions, ot_dess, cls = [], [], []
    autos, forceds, placements = 0, 0, 0
    m2_cancels, m3_cancels, replanned, unplaced = 0, 0, 0, 0
    steps_per_ep = []
    obs_shapes = None

    for idx, scen in enumerate(scenarios):
        env = WeekOREnv(loader, static, provider, seed=5000 + idx, predictor=predictor)
        t_r = time.perf_counter()
        obs, _ = env.reset(options={"scenario": scen})
        reset_ms.append((time.perf_counter() - t_r) * 1000.0)
        if obs_shapes is None:
            obs_shapes = (obs["rows"].shape, obs["disruption"].shape, obs["action_mask"].shape)
        pol = _make_policy(policy_name, env.omega_max, 5000 + idx)
        ep_ret, ep_rot, ep_rcl, ep_steps = 0.0, 0.0, 0.0, 0
        while not env.terminated:
            act = pol.select_action(obs["action_mask"]) if policy_name == "random" else pol.select(obs)
            t0 = time.perf_counter()
            obs, rew, _, _, info = env.step(act)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            ep_ret += rew
            ep_rot += info["R_OT"]
            ep_rcl += info["R_CL"]
            ep_steps += 1
        steps_per_ep.append(ep_steps)
        returns.append(ep_ret)
        r_ots.append(ep_rot)
        r_cls.append(ep_rcl)
        kpis = env.episode_kpis()
        ot_actions.append(kpis["OT_action_min"])
        ot_dess.append(kpis["OT_des_min"])
        cls.append(kpis["CL_min"])
        autos += env.n_auto
        forceds += env.n_forced
        placements += env.n_auto + env.n_forced + ep_steps
        m2_cancels += kpis["n_cancel_m2"]
        m3_cancels += kpis["n_cancel_m3"]
        replanned += kpis["n_replanned"]
        unplaced += kpis["n_unplaced"]
        for c in env.schedule.cases.values():
            if c.case_type in (CaseType.NON_ELECTIVE, CaseType.BREAKDOWN_NE) and c.status != CaseStatus.CANCELLED:
                arr = c.orig_arrival_abs_hr if c.orig_arrival_abs_hr is not None else c.arrival_abs_hr
                w_all.append(max(0.0, c.start_planned_hr - arr) * 60.0)

    arr_s = np.asarray(step_ms, dtype=float)
    arr_w = np.asarray(w_all, dtype=float)
    return {
        "config": cfg_name,
        "policy": policy_name,
        "obs_shapes": obs_shapes,
        "mean_steps": float(np.mean(steps_per_ep)),
        "reset_ms": float(np.mean(reset_ms)),
        "step_mean_ms": float(arr_s.mean()) if len(arr_s) else 0.0,
        "step_p95_ms": float(np.percentile(arr_s, 95)) if len(arr_s) else 0.0,
        "step_max_ms": float(arr_s.max()) if len(arr_s) else 0.0,
        "mean_return": float(np.mean(returns)),
        "mean_r_ot": float(np.mean(r_ots)),
        "mean_r_cl": float(np.mean(r_cls)),
        "w_mean_min": float(arr_w.mean()) if len(arr_w) else 0.0,
        "w_p95_min": float(np.percentile(arr_w, 95)) if len(arr_w) else 0.0,
        "ot_action_min": float(np.mean(ot_actions)),
        "ot_des_min": float(np.mean(ot_dess)),
        "cl_min": float(np.mean(cls)),
        "pct_auto": (100.0 * autos / placements) if placements else 0.0,
        "pct_forced": (100.0 * forceds / placements) if placements else 0.0,
        "m2_cancels": m2_cancels,
        "m3_cancels": m3_cancels,
        "replanned": replanned,
        "unplaced": unplaced,
    }


def _profile_episode(policy_name: str, scen, loader, static, provider, pred) -> str:
    env = WeekOREnv(loader, static, provider, seed=5000, predictor=pred)
    pr = cProfile.Profile()
    pr.enable()
    obs, _ = env.reset(options={"scenario": scen})
    pol = _make_policy(policy_name, env.omega_max, 5000)
    while not env.terminated:
        act = pol.select_action(obs["action_mask"]) if policy_name == "random" else pol.select(obs)
        obs, *_ = env.step(act)
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumtime").print_stats(15)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, args.split)
    scenarios = list(provider.iter_split(args.split))[:args.episodes]
    pred_gp = Predictor(static, ne_params, mode="gp", risk_profile=False, log=False)

    rows = []
    for cfg_name, pred in (("no_predict", None), ("gp_predict", pred_gp)):
        for pol in POLICIES:
            r = run_cell(cfg_name, pred, pol, scenarios, loader, static, provider)
            rows.append(r)
            print(
                f"[{cfg_name:<10}] {pol:<10} steps={r['mean_steps']:4.1f} reset={r['reset_ms']:5.1f}ms "
                f"step={r['step_mean_ms']:5.1f}/{r['step_p95_ms']:5.1f}/{r['step_max_ms']:5.1f}ms "
                f"ret={r['mean_return']:6.2f} OT_act={r['ot_action_min']:6.1f} OT_des={r['ot_des_min']:7.1f} "
                f"CL={r['cl_min']:6.1f}",
                flush=True,
            )

    gp_rows = [r for r in rows if r["config"] == "gp_predict"]
    no_rows = [r for r in rows if r["config"] == "no_predict"]
    obs_no = no_rows[0]["obs_shapes"]
    obs_gp = gp_rows[0]["obs_shapes"]

    lines = [
        "# I0 Environment Smoke & Speed Report (Prompt 05R3)",
        "",
        f"Environment verification on `{args.episodes}` `{args.split}` weeks (`WAIT_TOL_HR = {config.WAIT_TOL_HR}`); **no PPO training**.",
        "",
        "## Observation dimensions",
        f"- Without predict (`predictor=None`): `rows={obs_no[0]}`, `disruption={obs_no[1]}`, `action_mask={obs_no[2]}`",
        f"- With GP predict (`Predictor(mode='gp', risk_profile=False, log=False)`): `rows={obs_gp[0]}`, `disruption={obs_gp[1]}`, `action_mask={obs_gp[2]}`",
        "",
        "## Performance & KPI summary (10 val episodes per cell)",
        "| Config | Policy | Steps | Reset (ms) | Step mean/p95/max (ms) | Return | R_OT (h) | R_CL (h) | W mean/p95 (min) | OT_action (min) | OT_des (min) | CL (min) | Auto% / Forced% | Cancel m2/m3 | Replanned / Unplaced |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['policy']} | {r['mean_steps']:.1f} | {r['reset_ms']:.1f} | "
            f"{r['step_mean_ms']:.1f} / {r['step_p95_ms']:.1f} / {r['step_max_ms']:.1f} | "
            f"{r['mean_return']:.3f} | {r['mean_r_ot']:.3f} | {r['mean_r_cl']:.3f} | "
            f"{r['w_mean_min']:.1f} / {r['w_p95_min']:.1f} | "
            f"{r['ot_action_min']:.1f} | {r['ot_des_min']:.1f} | {r['cl_min']:.1f} | "
            f"{r['pct_auto']:.1f}% / {r['pct_forced']:.1f}% | "
            f"{r['m2_cancels']} / {r['m3_cancels']} | {r['replanned']} / {r['unplaced']} |"
        )

    # E3: Training time estimate per seed (v8 6.3 step 1); weeks = EPISODES_PER_UPDATE x N_UPDATES (P07b)
    from ot_ppo.ppo.config_ppo import PPOConfig

    ppo_cfg = PPOConfig()
    train_weeks = ppo_cfg.episodes_per_update * ppo_cfg.n_updates
    lines += [
        "",
        f"## Training time estimate per seed (v8 6.3: mean_DP/week x {train_weeks:,} weeks x step_mean_ms; "
        f"{ppo_cfg.episodes_per_update} weeks/update x {ppo_cfg.n_updates} updates)",
        f"| Policy (`gp_predict`) | Mean DP / week | Step mean (ms) | {train_weeks:,} weeks env time (s) | "
        f"{train_weeks:,} weeks env time (min) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in gp_rows:
        env_s = r["mean_steps"] * train_weeks * r["step_mean_ms"] / 1000.0
        lines.append(
            f"| {r['policy']} | {r['mean_steps']:.1f} | {r['step_mean_ms']:.2f} | {env_s:.1f} | {env_s / 60.0:.2f} |"
        )
    avg_dp = float(np.mean([r["mean_steps"] for r in gp_rows]))
    avg_ms = float(np.mean([r["step_mean_ms"] for r in gp_rows]))
    avg_s = avg_dp * train_weeks * avg_ms / 1000.0
    lines.append(
        f"| **Average across 5 policies** | **{avg_dp:.1f}** | **{avg_ms:.2f}** | **{avg_s:.1f}** | **{avg_s / 60.0:.2f}** |"
    )

    exceeded = [r for r in gp_rows if r["step_mean_ms"] > config.STEP_TIME_TARGET_MS]
    if exceeded:
        prof = _profile_episode(exceeded[0]["policy"], scenarios[0], loader, static, provider, pred_gp)
        lines += ["", "## STOP: step() > 50 ms cProfile (top 15 cumtime)", "```", prof, "```"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 1 if exceeded else 0


if __name__ == "__main__":
    raise SystemExit(main())
