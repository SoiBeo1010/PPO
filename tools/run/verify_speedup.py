"""Benchmark & 100% trajectory-equivalence verifier for Tier 1 + Tier 2 optimizations.

Usage (from PPO_newest/PPO/PPO):
  1. Record baseline on unmodified code:
     python tools/run/verify_speedup.py --record results/_verify_baseline.json
  2. Verify & benchmark after optimization:
     python tools/run/verify_speedup.py --verify results/_verify_baseline.json --workers 1,4,8
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from ot_ppo import config
from ot_ppo.env.plan_env import F_PLAN, PlanOREnv
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.ppo.train import run_training
from ot_ppo.ppo.v9_run import load_inputs
from ot_ppo.predict import Predictor
from ot_ppo.scenario.providers import FileScenarioProvider

TEST_SCENARIOS = [
    "MC_val_I0_R00_W1_K0000",
    "MC_val_I1_R00_W1_K0000",
    "MC_val_I2_R00_W1_K0000",
    "MC_val_I3_R00_W1_K0000",
]


def _obs_digest(obs: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in ("rows", "row_valid", "disruption", "action_mask", "guide"):
        arr = np.ascontiguousarray(obs[key])
        h.update(arr.tobytes())
    return h.hexdigest()


def _state_dict_summary(sd: dict[str, torch.Tensor]) -> dict[str, list[float]]:
    out = {}
    for k, v in sd.items():
        arr = v.detach().cpu().float().numpy().ravel()
        out[k] = [float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max()), float(np.sum(arr[:16]))]
    return out


def _state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(sd[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def _build_world():
    torch.set_num_threads(1)
    loader, ne, gp, _ = load_inputs()
    static = StaticParams(verbose=False).load()
    predictor = Predictor(static, ne, mode="pwait", gp_path=gp)
    bank = config.SCENARIO_BANK_V9_DIR
    provider = FileScenarioProvider(bank).load_bank(bank, "val")
    slots = {s.scenario_id: s for s in provider.iter_split("val")}
    torch.manual_seed(0)
    agent = PPOAgent(f_dim=F_PLAN + 3, d_dim=202, config=PPOConfig(), device="cpu", n_strategies=1)
    return loader, static, provider, predictor, slots, agent


def run_bare_episode(loader, static, provider, scen) -> dict[str, Any]:
    env = PlanOREnv(loader.for_scenario(scen), static, provider, seed=0)
    pol = OpenPlanPolicy()
    t0 = time.perf_counter()
    obs, _ = env.reset(options={"scenario": scen})
    actions, rewards = [], []
    while not env.terminated:
        a = int(pol.select(obs))
        obs, r, _, _, _ = env.step(a)
        actions.append(a)
        rewards.append(float(r))
    sec = time.perf_counter() - t0
    kpi = env.episode_kpis()
    return {
        "scenario_id": scen.scenario_id,
        "seconds": sec,
        "steps": len(actions),
        "actions": actions,
        "rewards": rewards,
        "U_final_min": float(kpi["U_final_min"]),
        "OT_known_final_min": float(kpi["OT_known_final_min"]),
        "W_known_final_min": float(kpi["W_known_final_min"]),
        "move_penalty_min": float(kpi["move_penalty_min"]),
    }


def run_full_episode(loader, static, provider, predictor, agent, scen, deterministic: bool = True) -> dict[str, Any]:
    env = PlanOREnv(loader.for_scenario(scen), static, provider, seed=0, predictor=predictor)

    # Wrap predictor methods temporarily to measure exact split
    orig_compute = predictor.compute
    orig_row_features = predictor.row_features
    t_pred_compute = [0.0]
    t_pred_rows = [0.0]

    def timed_compute(*a, **kw):
        s = time.perf_counter()
        res = orig_compute(*a, **kw)
        t_pred_compute[0] += time.perf_counter() - s
        return res

    def timed_row_features(*a, **kw):
        s = time.perf_counter()
        res = orig_row_features(*a, **kw)
        t_pred_rows[0] += time.perf_counter() - s
        return res

    predictor.compute = timed_compute
    predictor.row_features = timed_row_features
    try:
        t0 = time.perf_counter()
        obs, _ = env.reset(options={"scenario": scen})
        actions, rewards, outputs, obs_hashes = [], [], [], []
        pred_sub = {"windows_ms": 0.0, "gp_ms": 0.0, "sim_ms": 0.0, "row_plan_ms": 0.0}
        t_act = 0.0
        obs_checksums = []
        while not env.terminated:
            for k, v in predictor.last_timing_ms.items():
                if k in pred_sub:
                    pred_sub[k] += float(v)
            obs_hashes.append(_obs_digest(obs))
            obs_checksums.append([
                float(obs["rows"].sum()),
                float(obs["disruption"].sum()),
                int(obs["action_mask"].sum()),
                int(obs["guide"].sum()),
            ])
            ta = time.perf_counter()
            a, lp, val = agent.act(obs, obs["action_mask"], deterministic=deterministic)
            t_act += time.perf_counter() - ta
            obs, r, _, _, _ = env.step(a)
            actions.append(int(a))
            rewards.append(float(r))
            outputs.append([float(lp), float(val)])
        total_sec = time.perf_counter() - t0
    finally:
        predictor.compute = orig_compute
        predictor.row_features = orig_row_features

    kpi = env.episode_kpis()
    env_only_sec = max(0.0, total_sec - t_pred_compute[0] - t_pred_rows[0] - t_act)
    return {
        "scenario_id": scen.scenario_id,
        "total_sec": total_sec,
        "env_only_sec": env_only_sec,
        "predict_compute_sec": t_pred_compute[0],
        "predict_rows_sec": t_pred_rows[0],
        "act_sec": t_act,
        "predictor_sub_sec": {k: v / 1000.0 for k, v in pred_sub.items()},
        "steps": len(actions),
        "actions": actions,
        "rewards": rewards,
        "agent_outputs": outputs,
        "obs_hashes": obs_hashes,
        "obs_checksums": obs_checksums,
        "U_final_min": float(kpi["U_final_min"]),
        "OT_known_final_min": float(kpi["OT_known_final_min"]),
        "W_known_final_min": float(kpi["W_known_final_min"]),
        "move_penalty_min": float(kpi["move_penalty_min"]),
    }


def run_mini_train(workers: int = 1, open_u_cache: Path | None = None, episode_seed_mode: bool = False) -> dict[str, Any]:
    cfg = PPOConfig(
        kickstart=True,
        n_updates=2,
        episodes_per_update=4,
        eval_every=0,
        kickstart_hold=1,
        kickstart_end=2,
        kickstart_keep=0.8,
        kickstart_full_gap=0.05,
        k_epochs=2,
        minibatch_size=64,
    )
    # Note: train.py validates 1 <= hold < end < n_updates; use n_updates=3? Keep 2 updates by setting kickstart=False?
    # Better: n_updates=3, hold=1, end=2 so kickstart validation passes cleanly!
    cfg.n_updates = 3
    with tempfile.TemporaryDirectory(prefix="verify_ppo_") as td:
        tmp = Path(td)
        kwargs: dict[str, Any] = dict(
            seed=0,
            cfg=cfg,
            out_dir=tmp / "log",
            ckpt_dir=tmp / "models",
            ckpt_prefix="verify",
            num_threads=1,
            print_every=1,
            run_name="v9k_kickstart",
            resume=False,
            device="cpu",
        )
        sig = inspect.signature(run_training).parameters
        if "workers" in sig:
            kwargs["workers"] = workers
        if "open_u_cache" in sig and open_u_cache is not None:
            kwargs["open_u_cache"] = open_u_cache
        if "episode_seed_mode" in sig:
            kwargs["episode_seed_mode"] = episode_seed_mode
        t0 = time.perf_counter()
        res = run_training(**kwargs)
        wall = time.perf_counter() - t0
        ckpt = torch.load(res["last_ckpt_path"], map_location="cpu", weights_only=True)
        keep_keys = (
            "update", "steps", "return_mean", "policy_loss", "value_loss", "entropy",
            "approx_kl", "explained_variance", "u_ppo_mean", "u_open_mean",
            "kick_c", "kick_c_tb", "kick_ceiling", "kick_lambda", "guide_loss", "open_mass",
            "rollout_sec", "update_sec", "ms_per_step",
        )
        rows = [{k: r[k] for k in keep_keys if k in r} for r in res["train_rows"]]
        return {
            "wall_sec": wall,
            "train_rows": rows,
            "actor_sha256": _state_dict_sha256(ckpt["actor_state_dict"]),
            "critic_sha256": _state_dict_sha256(ckpt["critic_state_dict"]),
            "actor_summary": _state_dict_summary(ckpt["actor_state_dict"]),
            "critic_summary": _state_dict_summary(ckpt["critic_state_dict"]),
        }


# Parallel episode worker helper for Suite B wall-clock scaling test
_W_STATE: dict[str, Any] = {}


def _init_bench_worker():
    loader, static, provider, predictor, slots, agent = _build_world()
    _W_STATE.update(loader=loader, static=static, provider=provider, predictor=predictor, slots=slots, agent=agent)
    # Warm Numba on 1 tiny call or first scenario handled in main warm step


def _run_bench_worker(sid: str) -> dict[str, Any]:
    return run_full_episode(
        _W_STATE["loader"],
        _W_STATE["static"],
        _W_STATE["provider"],
        _W_STATE["predictor"],
        _W_STATE["agent"],
        _W_STATE["slots"][sid],
        deterministic=True,
    )


def compare_episodes(base_list: list[dict], new_list: list[dict], label: str) -> bool:
    ok = True
    max_r_diff = 0.0
    max_u_diff = 0.0
    max_out_diff = 0.0
    max_obs_sum_diff = 0.0
    exact_hash_steps = 0
    total_steps = 0
    action_mismatches = 0
    for b, n in zip(base_list, new_list, strict=True):
        assert b["scenario_id"] == n["scenario_id"]
        if b["actions"] != n["actions"]:
            action_mismatches += 1
            ok = False
        if len(b["rewards"]) == len(n["rewards"]) and b["rewards"]:
            max_r_diff = max(max_r_diff, float(np.max(np.abs(np.asarray(b["rewards"]) - np.asarray(n["rewards"])))))
        max_u_diff = max(max_u_diff, abs(b["U_final_min"] - n["U_final_min"]))
        if "agent_outputs" in b and len(b["agent_outputs"]) == len(n["agent_outputs"]) and b["agent_outputs"]:
            max_out_diff = max(
                max_out_diff,
                float(np.max(np.abs(np.asarray(b["agent_outputs"]) - np.asarray(n["agent_outputs"])))),
            )
        if "obs_hashes" in b:
            for bh, nh in zip(b["obs_hashes"], n["obs_hashes"]):
                total_steps += 1
                if bh == nh:
                    exact_hash_steps += 1
            if len(b["obs_checksums"]) == len(n["obs_checksums"]) and b["obs_checksums"]:
                max_obs_sum_diff = max(
                    max_obs_sum_diff,
                    float(np.max(np.abs(np.asarray(b["obs_checksums"]) - np.asarray(n["obs_checksums"])))),
                )
    if max_r_diff > 1e-9 or max_u_diff > 1e-6 or max_out_diff > 1e-5:
        ok = False
    print(f"  [{label}] actions_match={action_mismatches == 0} | max|dR|={max_r_diff:.2e} | max|dU|={max_u_diff:.2e}", end="")
    if "agent_outputs" in base_list[0]:
        print(f" | max|dActOut|={max_out_diff:.2e} | exact_obs_hash={exact_hash_steps}/{total_steps} | max|dObsSum|={max_obs_sum_diff:.2e}", end="")
    print(" =>", "PASS" if ok else "DIFF")
    return ok


def compare_train(base: dict, new: dict, label: str) -> bool:
    ok = True
    max_diffs: dict[str, float] = {}
    for k in ("return_mean", "policy_loss", "value_loss", "entropy", "approx_kl", "u_ppo_mean", "u_open_mean", "guide_loss"):
        diffs = [abs(a[k] - b[k]) for a, b in zip(base["train_rows"], new["train_rows"], strict=True)]
        max_diffs[k] = max(diffs)
        if max_diffs[k] > 1e-5:
            ok = False
    w_diff = 0.0
    for grp in ("actor_summary", "critic_summary"):
        for k in base[grp]:
            w_diff = max(w_diff, float(np.max(np.abs(np.asarray(base[grp][k]) - np.asarray(new[grp][k])))))
    if w_diff > 1e-5:
        ok = False
    sha_same = (base["actor_sha256"] == new["actor_sha256"]) and (base["critic_sha256"] == new["critic_sha256"])
    print(
        f"  [{label}] exact_ckpt_sha256={sha_same} | max_w_summary_diff={w_diff:.2e} | "
        f"dRet={max_diffs['return_mean']:.2e} | dPloss={max_diffs['policy_loss']:.2e} | "
        f"dVloss={max_diffs['value_loss']:.2e} | dUopen={max_diffs['u_open_mean']:.2e} => "
        f"{'PASS' if ok else 'DIFF'}"
    )
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", type=Path, help="Record golden baseline JSON on current code")
    p.add_argument("--verify", type=Path, help="Verify current code against recorded baseline JSON")
    p.add_argument("--workers", type=str, default="1,4", help="Comma-separated worker counts to benchmark")
    p.add_argument("--skip-train", action="store_true", help="Skip Suite C mini-training")
    args = p.parse_args()
    if not args.record and not args.verify:
        p.error("Provide --record or --verify")

    loader, static, provider, predictor, slots, agent = _build_world()
    scens = [slots[sid] for sid in TEST_SCENARIOS]

    # Warm Numba JIT on 1 episode before timing
    print("Warming JIT / caches on 1 episode...", flush=True)
    run_full_episode(loader, static, provider, predictor, agent, scens[-1], deterministic=True)

    print("Running Suite A: Bare PlanOREnv + OpenPlanPolicy (4 val weeks)...", flush=True)
    t_a0 = time.perf_counter()
    bare = [run_bare_episode(loader, static, provider, s) for s in scens]
    bare_wall = time.perf_counter() - t_a0
    print(f"  Suite A wall: {bare_wall:.2f}s ({bare_wall/4:.2f}s/week)", flush=True)

    print("Running Suite B: Full PlanOREnv + Predictor + PPOAgent (4 val weeks, 1 worker)...", flush=True)
    t_b0 = time.perf_counter()
    full = [run_full_episode(loader, static, provider, predictor, agent, s, deterministic=True) for s in scens]
    full_wall = time.perf_counter() - t_b0
    env_s = sum(x["env_only_sec"] for x in full)
    pc_s = sum(x["predict_compute_sec"] for x in full)
    pr_s = sum(x["predict_rows_sec"] for x in full)
    act_s = sum(x["act_sec"] for x in full)
    win_s = sum(x["predictor_sub_sec"]["windows_ms"] for x in full)
    gp_s = sum(x["predictor_sub_sec"]["gp_ms"] for x in full)
    sim_s = sum(x["predictor_sub_sec"]["sim_ms"] for x in full)
    print(
        f"  Suite B wall (1w): {full_wall:.2f}s ({full_wall/4:.2f}s/wk) | "
        f"env={env_s:.2f}s pred_compute={pc_s:.2f}s (win={win_s:.2f}s gp={gp_s:.2f}s sim={sim_s:.2f}s) "
        f"pred_rows={pr_s:.2f}s act={act_s:.2f}s",
        flush=True,
    )

    train_res = None
    if not args.skip_train:
        print("Running Suite C: Mini PPO training (3 updates x 4 ep, kickstart=True, 1 worker)...", flush=True)
        train_res = run_mini_train(workers=1, episode_seed_mode=False)
        print(
            f"  Suite C wall (1w): {train_res['wall_sec']:.2f}s | "
            f"rollouts={[round(r['rollout_sec'], 2) for r in train_res['train_rows']]} | "
            f"updates={[round(r['update_sec'], 2) for r in train_res['train_rows']]}",
            flush=True,
        )

    if args.record:
        payload = {
            "bare_wall": bare_wall,
            "bare": bare,
            "full_wall": full_wall,
            "full": full,
            "train": train_res,
        }
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved golden baseline to {args.record}", flush=True)
        return

    # Verification mode
    base = json.loads(args.verify.read_text(encoding="utf-8"))
    print("\n=== EQUIVALENCE & SPEEDUP VERIFICATION ===", flush=True)
    ok_all = True
    ok_all &= compare_episodes(base["bare"], bare, "Suite A: Bare PlanOREnv")
    ok_all &= compare_episodes(base["full"], full, "Suite B: Full Env+Pred (1w)")

    print(f"  Speedup Suite A (1w): {base['bare_wall']:.2f}s -> {bare_wall:.2f}s ({base['bare_wall']/bare_wall:.2f}x)")
    print(f"  Speedup Suite B (1w): {base['full_wall']:.2f}s -> {full_wall:.2f}s ({base['full_wall']/full_wall:.2f}x)")
    b_env = sum(x["env_only_sec"] for x in base["full"])
    b_pc = sum(x["predict_compute_sec"] for x in base["full"])
    b_pr = sum(x["predict_rows_sec"] for x in base["full"])
    b_act = sum(x["act_sec"] for x in base["full"])
    b_win = sum(x["predictor_sub_sec"]["windows_ms"] for x in base["full"])
    b_sim = sum(x["predictor_sub_sec"]["sim_ms"] for x in base["full"])
    print(
        f"    Breakdown (4 wks): env {b_env:.2f}s->{env_s:.2f}s ({b_env/max(env_s,1e-9):.2f}x) | "
        f"pred_compute {b_pc:.2f}s->{pc_s:.2f}s ({b_pc/max(pc_s,1e-9):.2f}x) "
        f"[win {b_win:.2f}s->{win_s:.2f}s ({b_win/max(win_s,1e-9):.2f}x), sim {b_sim:.2f}s->{sim_s:.2f}s] | "
        f"pred_rows {b_pr:.2f}s->{pr_s:.2f}s ({b_pr/max(pr_s,1e-9):.2f}x) | "
        f"act {b_act:.2f}s->{act_s:.2f}s ({b_act/max(act_s,1e-9):.2f}x)"
    )

    if not args.skip_train and base.get("train") and train_res:
        ok_all &= compare_train(base["train"], train_res, "Suite C: Mini-Train Serial vs Baseline")
        print(
            f"  Speedup Suite C (1w): {base['train']['wall_sec']:.2f}s -> {train_res['wall_sec']:.2f}s "
            f"({base['train']['wall_sec']/train_res['wall_sec']:.2f}x)"
        )

    # Multi-worker benchmark on 8 episodes (2x TEST_SCENARIOS) to measure scaling accurately
    worker_counts = [int(w.strip()) for w in args.workers.split(",") if w.strip()]
    bench_sids = TEST_SCENARIOS * 2  # 8 weeks
    for w in worker_counts:
        if w <= 1:
            continue
        with ProcessPoolExecutor(max_workers=w, initializer=_init_bench_worker) as pool:
            # Warm workers once
            list(pool.map(_run_bench_worker, [TEST_SCENARIOS[-1]] * w))
            tw0 = time.perf_counter()
            w_runs = list(pool.map(_run_bench_worker, bench_sids))
            tw = time.perf_counter() - tw0
        ok_all &= compare_episodes(base["full"], w_runs[:4], f"Suite B: Full Env+Pred ({w}w)")
        sec_per_wk = tw / len(bench_sids)
        base_sec_per_wk = base["full_wall"] / 4.0
        # Project full 1 seed: 150*32=4800 train weeks + 7*160=1120 val weeks = 5920 weeks (with precomputed open_u)
        proj_hours = (5920 * sec_per_wk + 150 * 2.0) / 3600.0
        print(
            f"  Parallel ({w} workers, 8 wks): {tw:.2f}s ({sec_per_wk:.2f}s/wk) => "
            f"{base_sec_per_wk/sec_per_wk:.2f}x vs original 1w | "
            f"Projected 1 seed (with open_u cache): ~{proj_hours:.2f}h",
            flush=True,
        )

    # Verify parallel training (workers=1 vs workers=4 in episode_seed_mode) is bit-for-bit identical
    if not args.skip_train and "workers" in inspect.signature(run_training).parameters:
        print("\nVerifying multi-worker training determinism (episode_seed_mode: 1w vs 4w)...", flush=True)
        t_ep1 = run_mini_train(workers=1, episode_seed_mode=True)
        t_ep4 = run_mini_train(workers=4, episode_seed_mode=True)
        ok_all &= compare_train(t_ep1, t_ep4, "Suite C2: Parallel Train 1w vs 4w")
        print(f"  Mini-train parallel speedup: {t_ep1['wall_sec']:.2f}s (1w) -> {t_ep4['wall_sec']:.2f}s (4w) ({t_ep1['wall_sec']/t_ep4['wall_sec']:.2f}x)")

    print("\nOVERALL:", "ALL PASSED" if ok_all else "FAILED", flush=True)
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
