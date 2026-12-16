"""
ppo/train.py – PPO training loop for OR-PPO (v8 Bước 6).

Run:
    python -m ot_ppo.ppo.train --seed 0

Reads only env observations, rewards, step info, and env.episode_kpis().
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ot_ppo import config
from ot_ppo.env.plan_env import F_PLAN, PlanOREnv
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.buffer import RolloutBuffer
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
from ot_ppo.ppo.evaluate import LEGACY_SCHEDULING_KPIS, PLAN_KPIS, decision_stats, evaluate
from ot_ppo.ppo import kickstart, v9_run
from ot_ppo.ppo.plotting import _moving_average, plot_curves
from ot_ppo.ppo.progress import LiveLogger, ProgressBar, format_duration, suppress_noisy_warnings
from ot_ppo.ppo.schemas import (
    KICKSTART_LOG_FIELDS,
    PLAN_TRAIN_LOG_FIELDS,
    PLAN_VAL_LOG_FIELDS,
    TRAIN_LOG_FIELDS,
    VAL_LOG_FIELDS,
)
from ot_ppo.predict import Predictor
from ot_ppo.predict.predictor import DEFAULT_GP_PATH
from ot_ppo.scenario.providers import FileScenarioProvider


MAX_EMPTY_FACTOR = 10   # stop if an update needs more than 10x as many empty weeks as weeks with decisions


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(config.PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def run_training(
    seed: int,
    cfg: PPOConfig,
    out_dir: Path | None = None,
    ckpt_dir: Path | None = None,
    ckpt_prefix: str | None = None,
    cli_overrides: dict[str, Any] | None = None,
    eval_max_episodes: int | None = None,
    num_threads: int | None = None,
    print_every: int = 1,
    run_name: str | None = None,
    resume: bool = False,
    device: str = "cpu",
    workers: int = 1,
    open_u_cache: Path | str | None = None,
    episode_seed_mode: bool = False,
    max_wall_sec: float | None = None,
) -> dict[str, Any]:
    """Execute full PPO training loop for one seed and return summary dictionary."""
    suppress_noisy_warnings()
    t_train_start = time.perf_counter()
    workers = max(1, int(workers))
    if workers > 1:
        episode_seed_mode = True
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Requested PPO device unavailable: {device}")
    print(f"PPO device: {device} (workers={workers})", flush=True)
    rng = _set_seed(seed)

    if resume and not run_name:
        raise ValueError("--resume requires --run-name")
    if run_name and (cfg.episodes_per_update % 4 or cfg.episodes_per_update < 4):
        raise ValueError("Rollout size must be a positive multiple of four")
    if run_name and eval_max_episodes is not None:
        raise ValueError("V9 validation uses the whole validation bank")
    if cfg.kickstart != ("kickstart" in (run_name or "")):
        raise ValueError("Kickstarting is used by, and only by, the *kickstart* runs")
    if cfg.kickstart and not (1 <= cfg.kickstart_hold < cfg.kickstart_end < cfg.n_updates
                              and 0.0 <= cfg.kickstart_keep < 1.0):
        raise ValueError("Kickstarting needs 1 <= hold < end < n_updates and 0 <= keep < 1")
    if cfg.kickstart and not (np.isfinite(cfg.kickstart_full_gap) and cfg.kickstart_full_gap > 0):
        raise ValueError("kickstart_full_gap must be finite and positive")
    run_folder = ("v9" if run_name == "v9_main" else run_name) or ""
    log_dir = out_dir or (config.RESULTS_DIR / "step6_ppo_training" / run_folder / f"seed{seed}")
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ckpt_dir or (config.MODELS_DIR / "ppo")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_base = ckpt_prefix or (f"{run_folder}_seed{seed}" if run_name else f"I0_ppo_seed{seed}")
    best_ckpt_path = ckpt_dir / f"{ckpt_base}_best_val.pt"
    last_ckpt_path = ckpt_dir / f"{ckpt_base}_last.pt"
    if run_name and not resume and any(p.exists() for p in (last_ckpt_path,best_ckpt_path,log_dir/"run_config.json")):
        raise FileExistsError("Run already exists. Resume the checkpoint or choose a fresh run directory.")
    if resume and not last_ckpt_path.is_file():
        raise FileNotFoundError(last_ckpt_path)
    live = LiveLogger(
        log_dir,
        meta={
            "job": ckpt_base,
            "seed": seed,
            "run_name": run_name,
            "device": device,
            "workers": workers,
            "n_updates": cfg.n_updates,
            "episodes_per_update": cfg.episodes_per_update,
            "eval_every": cfg.eval_every,
        },
    )
    live.emit(
        f"=== TRAIN START: job={ckpt_base} | seed={seed} | device={device} | workers={workers} | "
        f"updates={cfg.n_updates} x {cfg.episodes_per_update} ep | eval_every={cfg.eval_every} | resume={resume} ==="
    )
    live.emit(f"Logs: train_log={log_dir / 'train_log.csv'} | progress={live.log_path} | status={live.status_path}")
    live.status({"state": "INITIALIZING", "phase": "load_inputs", "update": 0})
    bank = config.SCENARIO_BANK_V9_DIR if run_name else config.SCENARIO_BANK_DIR
    if run_name:
        loader, ne_params, gp_path, provenance = v9_run.load_inputs()
    else:
        loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
        ne_params = load_ne_params(config.NE_PARAMS_FILE)
        gp_path, provenance = None, {}

    run_config = {
        "seed": seed,
        "config": cfg.to_dict(),
        "cli_overrides": cli_overrides or {},
        "git_commit": _git_commit(),
        "gp_tau_joblib_sha256": _sha256_file(gp_path or DEFAULT_GP_PATH),
        "baseline_csv_sha256": None if run_name else _sha256_file(config.TRAIN_INSTANCES["I0"]),
        "bank_meta_json_sha256": _sha256_file(bank / "bank_meta.json"),
        **provenance,
        "python_version": sys.version.split()[0],
        "torch_num_threads": torch.get_num_threads(),
        "device": device,
        "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
        "eval_max_episodes": eval_max_episodes,
        "row_features": {
            "ROW_PLAN_FEATURES": config.ROW_PLAN_FEATURES,
            "ROW_GP_FEATURES": config.ROW_GP_FEATURES,
            "ROW_DELTA": config.ROW_DELTA,
        },
        "plan_action": {
            "NE_DEADLINE_HR": config.NE_DEADLINE_HR,
            "ELECTIVE_LIMIT_DAYS": {str(k): v for k, v in config.ELECTIVE_LIMIT_DAYS.items()},
            "MOVE_WEIGHT_SCALE": config.MOVE_WEIGHT_SCALE,
            "MAX_PLANS": config.MAX_PLANS,
        } if run_name else None,
    }
    config_path = log_dir / "run_config.json"
    if resume:
        original = json.loads(config_path.read_text(encoding="utf8"))
        if original.get("device", "cpu") != device:
            raise ValueError("Resume device differs")
        for key in ("files_sha256","code_hash","seed","config","row_features","torch_num_threads"):
            if run_config[key] != original[key]:
                raise ValueError(f"Resume configuration differs: {key}")
    else:
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)

    # Load static inputs, scenario banks, and frozen GP once
    live.emit("Loading static parameters, GP model, and scenario banks...")
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    predictor = Predictor(
        static,
        ne_params,
        mode=cfg.predict_mode,
        deterministic_gp=cfg.deterministic_gp,
        gp_path=gp_path,
        risk_profile=cfg.risk_profile,
        log=cfg.predict_log,
    )
    train_provider = FileScenarioProvider(bank).load_bank(bank,"train")
    val_provider = FileScenarioProvider(bank).load_bank(bank,"val")
    val_scenarios = list(val_provider.iter_split("val"))

    # Named runs train on complete plans (r, h, m, k); without a name the previous V8 environment is kept.
    env_cls = PlanOREnv if run_name else WeekOREnv
    env = env_cls(loader, static, train_provider, seed=seed, predictor=predictor)
    if run_name and (len(val_scenarios) != 160 or (env.f_row,env.d_dim) != (F_PLAN + 3,202)):
        raise ValueError(f"V9 requires all 160 validation weeks and configuration B (F={F_PLAN + 3}, D=202)")
    # Open runs in its own env, without the (slow) predictor, which it never reads.
    open_env = env_cls(loader, static, train_provider, seed=seed) if cfg.kickstart else None
    open_u: dict[str, float] = {}         # U of Open per train week, computed once
    if cfg.kickstart:
        cache_candidate = open_u_cache or os.environ.get("G12_OPEN_TRAIN_CACHE")
        if cache_candidate is None and run_name:
            default_cache = config.DATA_PROCESSED_DIR / "open_u_train_v9k.json"
            if default_cache.is_file():
                cache_candidate = default_cache
        if cache_candidate is not None:
            cp = Path(cache_candidate)
            if cp.is_file():
                blob = json.loads(cp.read_text(encoding="utf-8"))
                if blob.get("bank_meta_sha256") == run_config["bank_meta_json_sha256"]:
                    open_u.update({str(k): float(v) for k, v in blob.get("open_u", {}).items()})
                    live.emit(f"Loaded {len(open_u)} precomputed open_u entries from {cp}")
    c_tb: float | None = None
    agent = PPOAgent(device=device, f_dim=env.f_row, d_dim=env.d_dim, config=cfg, n_strategies=1 if run_name else config.N_STRATEGIES)
    buffer = RolloutBuffer()
    pool = None
    if workers > 1:
        live.status({"state": "INITIALIZING", "phase": "spawn_workers", "update": 0})
        from ot_ppo.ppo.parallel import RolloutPool
        pool = RolloutPool(workers=workers, cfg=cfg, run_name=run_name)

    train_log_path = log_dir / "train_log.csv"
    val_log_path = log_dir / "val_log.csv"
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    best_val_return = -float("inf")
    best_val_update = -1
    best_u = float("inf")
    episode_rows, instance_rows = [], []
    train_fields = PLAN_TRAIN_LOG_FIELDS if run_name else TRAIN_LOG_FIELDS
    if cfg.kickstart:
        train_fields = train_fields + KICKSTART_LOG_FIELDS
    val_fields = PLAN_VAL_LOG_FIELDS if run_name else VAL_LOG_FIELDS
    first_update = 1
    def sync_history():
        for path,rows,fields in ((train_log_path,train_rows,train_fields),(val_log_path,val_rows,val_fields),
                                 (log_dir/"val_episodes.csv",episode_rows,None),
                                 (log_dir/"val_by_instance.csv",instance_rows,None)):
            if rows or fields:
                v9_run.write_rows(path, rows, fields or list(rows[0]))

    def checkpoint(update):
        history = dict(update=update, train=train_rows,val=val_rows,episodes=episode_rows,instances=instance_rows,
                       best_u=best_u,best_return=best_val_return,best_update=best_val_update)
        if cfg.kickstart:
            history["kickstart"] = dict(c_tb=c_tb, open_u=open_u)
        v9_run.save_state(agent,last_ckpt_path,rng,train_provider,history)

    if resume:
        history = v9_run.restore_state(agent,last_ckpt_path,rng,train_provider)
        first_update = history["update"]+1
        train_rows,val_rows,episode_rows,instance_rows = [history[k] for k in ("train","val","episodes","instances")]
        best_u,best_val_return,best_val_update = [history[k] for k in ("best_u","best_return","best_update")]
        if cfg.kickstart:
            c_tb = history["kickstart"]["c_tb"]
            open_u.update(history["kickstart"]["open_u"])
        live.emit(f"Resumed from {last_ckpt_path} -> continuing at update {first_update}/{cfg.n_updates} (best_u={best_u:.2f} @ u={best_val_update})")
    sync_history()

    last_eval_is_new_best = False

    def _run_eval(update_idx: int) -> dict[str, Any]:
        nonlocal best_val_return, best_val_update, best_u, last_eval_is_new_best
        t_eval0 = time.perf_counter()
        records = [] if run_name else None
        n_val_tot = min(len(val_scenarios), eval_max_episodes) if eval_max_episodes is not None else len(val_scenarios)
        vbar = ProgressBar(n_val_tot, prefix=f"[u={update_idx:>3}/{cfg.n_updates} Val    ]", unit="wk")
        live.status({
            "state": "RUNNING",
            "phase": "validation",
            "update": update_idx,
            "val_done": 0,
            "val_total": n_val_tot,
            "elapsed_sec": round(time.perf_counter() - t_train_start, 1),
        })

        def _on_val_ep(done: int, tot: int, sid: str, ep_ret: float) -> None:
            vbar.set(done, suffix=f"{sid} ret={ep_ret:.0f}")
            live.status(
                {
                    "state": "RUNNING",
                    "phase": "validation",
                    "update": update_idx,
                    "val_done": done,
                    "val_total": tot,
                    "elapsed_sec": round(time.perf_counter() - t_train_start, 1),
                },
                min_interval_sec=1.0,
            )

        try:
            metrics = evaluate(
                agent,
                split="val",
                predictor=predictor,
                loader=loader,
                static=static,
                provider=val_provider,
                max_episodes=eval_max_episodes,
                scenarios=val_scenarios,
                episode_rows=records,
                env_cls=env_cls,
                pool=pool,
                on_episode_done=_on_val_ep,
            )
        finally:
            vbar.close()
        metrics["update"] = update_idx
        metrics["weeks_seen"] = update_idx * cfg.episodes_per_update
        metrics["eval_sec"] = time.perf_counter() - t_eval0
        if run_name:
            metrics.update(v9_run.validation_summary(records, v9_run.PLAN_COST_FIELDS))
            metrics.update({k: float(np.mean([r[k] for r in records])) for k in PLAN_KPIS})
            episode_rows.extend(dict(update=update_idx,**record) for record in records)
            for instance in sorted({r["instance"] for r in records}):
                group = [r for r in records if r["instance"]==instance]
                instance_rows.append(dict(update=update_idx, instance=instance, n=len(group),
                                          **v9_run.validation_summary(group, v9_run.PLAN_COST_FIELDS)))
        row = {k: metrics[k] for k in val_fields}
        val_rows.append(row)
        with open(val_log_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=val_fields).writerow(row)
        # Kickstarting: best_val only among checkpoints after the guide is off (lambda = 0)
        eligible = not cfg.kickstart or update_idx >= cfg.kickstart_end
        is_new_best = False
        if eligible and (metrics["U"] < best_u if run_name else metrics["return_mean"] > best_val_return):
            best_val_return = float(metrics["return_mean"])
            best_val_update = update_idx
            best_u = metrics.get("U", best_u)
            pending = best_ckpt_path.with_suffix(".tmp")
            agent.save(pending)
            pending.replace(best_ckpt_path)
            is_new_best = True
        if run_name:
            sync_history()
            open_reference = Path(__import__("os").environ.get("G12_OPEN_REFERENCE", log_dir.parent.parent / "open_val.csv"))
            if open_reference.is_file():
                from G12_Reactive.improvement import generate
                generate(open_reference, log_dir / "val_episodes.csv", log_dir.parent / "report")
            if update_idx == 0 and metrics["U_ci_half"] > .05 * abs(metrics["U"]):
                raise RuntimeError(f"STOP E-0: 95% CI half-width {metrics['U_ci_half']:.3f} exceeds 5% of U={metrics['U']:.3f}")
        if train_rows:
            try:
                plot_curves(train_rows, val_rows, log_dir / "curves.png", seed=seed, target_kl=cfg.target_kl,
                            best_from=cfg.kickstart_end if cfg.kickstart else 0)
            except Exception:
                pass
        last_eval_is_new_best = is_new_best
        return row

    update_durations: list[float] = []
    eval_durations: list[float] = []
    stopped_by_budget = False
    try:
        if run_name and not resume:
            checkpoint(-1)
        if cfg.eval_every > 0 and (not resume or first_update == 0):
            r0 = _run_eval(0)
            eval_durations.append(float(r0["eval_sec"]))
            if run_name:
                checkpoint(0)
                live.emit(
                    f"[seed={seed} u=0/{cfg.n_updates} VAL] U={r0['U']:.1f}+/-{r0['U_ci_half']:.1f}m "
                    f"(OT={r0['OT']:.1f}m W={r0['W']:.1f}m Move={r0['move_penalty_min']:.1f}m) | "
                    f"ret={r0['return_mean']:.2f} | eval={format_duration(r0['eval_sec'])}"
                )
            else:
                live.emit(
                    f"[seed={seed} u=0] VAL ret={r0['return_mean']:.3f}+/-{r0['return_std']:.3f} "
                    f"W_mean={r0['w_mean_min']:.1f}m pct_forced={r0['pct_forced']:.2f}% ({r0['eval_sec']:.1f}s)"
                )

        lr0_actor = [cfg.lr_actor for g in agent.actor_optimizer.param_groups]
        lr0_critic = [cfg.lr_critic for g in agent.critic_optimizer.param_groups]
        lr_decay_start = cfg.kickstart_end if cfg.kickstart else 1
        lr_decay_updates = max(1, cfg.n_updates - lr_decay_start)
        penalty_reward_key = "R_move_penalty" if run_name else "R_CL"
        penalty_log_key = "r_move_penalty_mean" if run_name else "r_cl_mean"
        penalty_kpi_key = "move_penalty_min" if run_name else "CL_min"
        penalty_kpi_log_key = "move_penalty_min_mean" if run_name else "cl_min_mean"
        count_fields = ("n_ne_waiting_at_end",) if run_name else LEGACY_SCHEDULING_KPIS
        for update in range(max(1, first_update), cfg.n_updates + 1):
            t_upd_wall0 = time.perf_counter()
            # Hold the initial LR through kickstart, then decay linearly to the configured final factor.
            frac = max(0, update - lr_decay_start) / lr_decay_updates
            lr_mult = 1.0 - (1.0 - cfg.lr_end_factor) * frac
            for g, lr0 in zip(agent.actor_optimizer.param_groups, lr0_actor):
                g["lr"] = lr0 * lr_mult
            for g, lr0 in zip(agent.critic_optimizer.param_groups, lr0_critic):
                g["lr"] = lr0 * lr_mult
            buffer.clear()
            t_roll0 = time.perf_counter()

            ep_returns: list[float] = []
            ep_r_ots: list[float] = []
            ep_r_penalties: list[float] = []
            ep_r_ws: list[float] = []
            ep_ot_act: list[float] = []
            ep_ot_des: list[float] = []
            ep_penalty_min: list[float] = []
            ep_w_mean: list[float] = []
            ep_w_p95: list[float] = []
            ppo_w_steps: list[float] = []
            m_counts = [0, 0, 0]
            n_auto = 0
            n_forced = 0
            counts = dict.fromkeys(count_fields, 0)
            n_empty = 0
            rollout_list = train_provider.sample_train_rollout(rng, cfg.episodes_per_update // 4) if run_name else None
            steps_by_instance = {f"I{i}": 0 for i in range(4)}
            week_kpis: dict[str, list[float]] = {k: [] for k in PLAN_KPIS}
            week_u_ppo: list[float] = []
            week_u_open: list[float] = []

            rbar = ProgressBar(cfg.episodes_per_update, prefix=f"[u={update:>3}/{cfg.n_updates} Rollout]", unit="ep")
            live.status({
                "state": "RUNNING",
                "phase": "rollout",
                "update": update,
                "ep_done": 0,
                "ep_total": cfg.episodes_per_update,
                "elapsed_sec": round(time.perf_counter() - t_train_start, 1),
            })

            def _on_roll_ep(done: int, tot: int, sid: str, ep_ret: float) -> None:
                rbar.set(done, suffix=f"{sid} ret={ep_ret:.0f}")
                live.status(
                    {
                        "state": "RUNNING",
                        "phase": "rollout",
                        "update": update,
                        "ep_done": done,
                        "ep_total": tot,
                        "elapsed_sec": round(time.perf_counter() - t_train_start, 1),
                    },
                    min_interval_sec=1.0,
                )

            try:
                if pool is not None and run_name:
                    from ot_ppo.ppo.parallel import unpack_transition_to_buffer
                    ep_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(cfg.episodes_per_update)]
                    need_open = [bool(cfg.kickstart and s.scenario_id not in open_u) for s in rollout_list]
                    ep_results = pool.run_episodes(
                        agent,
                        "train",
                        rollout_list,
                        ep_seeds=ep_seeds,
                        deterministic=False,
                        collect_transitions=True,
                        need_open_u=need_open,
                        on_episode_done=lambda d, tot, er: _on_roll_ep(d, tot, er["scenario_id"], float(er["ep_ret"])),
                    )
                    for scen, er in zip(rollout_list, ep_results):
                        if er["empty"]:
                            n_empty += 1
                            if n_empty > MAX_EMPTY_FACTOR * cfg.episodes_per_update:
                                raise RuntimeError(f"{n_empty} empty weeks in update {update}: bank has no decision points?")
                        for tr in er["transitions"]:
                            unpack_transition_to_buffer(buffer, tr, er["omega_max"], er["f_row"], er["n_strategies"])
                        steps_by_instance[scen.instance_id] += er["steps"]
                        for idx_m in range(3):
                            m_counts[idx_m] += er["m_counts"][idx_m]
                        ppo_w_steps.extend(er["ppo_w_steps"])
                        kpis = er["kpis"]
                        ep_returns.append(er["ep_ret"])
                        ep_r_ots.append(er["ep_rot"])
                        ep_r_penalties.append(er["ep_r_penalty"])
                        ep_r_ws.append(er["ep_rw"])
                        ep_ot_act.append(float(kpis["OT_action_min"]))
                        ep_ot_des.append(float(kpis["OT_des_min"]))
                        ep_penalty_min.append(float(kpis[penalty_kpi_key]))
                        ep_w_mean.append(float(kpis["W_mean_min"]))
                        ep_w_p95.append(float(kpis["W_p95_min"]))
                        n_auto += er["n_auto"]
                        n_forced += er["n_forced"]
                        for field in counts:
                            counts[field] += er["counts"][field]
                        for name, values in week_kpis.items():
                            values.append(float(kpis.get(name, 0.0)))
                        if cfg.kickstart:
                            if er["open_u"] is not None:
                                open_u[scen.scenario_id] = float(er["open_u"])
                            week_u_ppo.append(float(kpis["U_final_min"]))
                            week_u_open.append(open_u[scen.scenario_id])
                else:
                    rollout = iter(rollout_list) if rollout_list is not None else None
                    ep_seeds_iter = None
                    saved_torch_rng = None
                    if episode_seed_mode:
                        ep_seeds_iter = iter([int(rng.integers(0, 2**31 - 1)) for _ in range(cfg.episodes_per_update)])
                        saved_torch_rng = torch.get_rng_state()

                    while len(ep_returns) < cfg.episodes_per_update:
                        scen = next(rollout) if rollout is not None else train_provider.sample_train(rng)
                        if ep_seeds_iter is not None:
                            torch.manual_seed(next(ep_seeds_iter))
                        if run_name:
                            env.loader = loader.for_scenario(scen)
                        obs, info = env.reset(options={"scenario": scen})
                        if env.terminated:                      # empty week: skipped, does not count (P07b)
                            n_empty += 1
                            if n_empty > MAX_EMPTY_FACTOR * cfg.episodes_per_update:
                                raise RuntimeError(f"{n_empty} empty weeks in update {update}: bank has no decision points?")
                            if not run_name:
                                continue

                        ep_ret = 0.0
                        ep_rot = 0.0
                        ep_r_penalty = 0.0
                        ep_rw = 0.0
                        last_info = info

                        while not env.terminated:
                            mask = obs["action_mask"]
                            action, logp, val = agent.act(obs, mask, deterministic=False)
                            if run_name:
                                steps_by_instance[scen.instance_id] += 1
                            obs2, reward, term, trunc, info = env.step(action)
                            strategy, wait_min = decision_stats(obs, action, info)
                            m_counts[strategy] += 1
                            ppo_w_steps.append(wait_min)
                            done = bool(term or trunc)
                            buffer.add(obs, mask, action, logp, val, float(reward), done)

                            obs = obs2
                            ep_ret += float(reward)
                            ep_rot += float(info["R_OT"])
                            ep_r_penalty += float(info[penalty_reward_key])
                            ep_rw += float(info.get("R_W", 0.0))
                            last_info = info
                            if done:
                                break

                        kpis = env.episode_kpis()
                        ep_returns.append(ep_ret)
                        ep_r_ots.append(ep_rot)
                        ep_r_penalties.append(ep_r_penalty)
                        ep_r_ws.append(ep_rw)
                        ep_ot_act.append(float(kpis["OT_action_min"]))
                        ep_ot_des.append(float(kpis["OT_des_min"]))
                        ep_penalty_min.append(float(kpis[penalty_kpi_key]))
                        ep_w_mean.append(float(kpis["W_mean_min"]))
                        ep_w_p95.append(float(kpis["W_p95_min"]))
                        n_auto += int(last_info["n_auto"])
                        n_forced += int(last_info["n_forced"])
                        for field in counts:
                            counts[field] += int(kpis[field])
                        for name, values in week_kpis.items():
                            values.append(float(kpis.get(name, 0.0)))
                        if cfg.kickstart:
                            if scen.scenario_id not in open_u:
                                open_env.loader = env.loader
                                open_u[scen.scenario_id] = kickstart.open_week_u(open_env, scen, OpenPlanPolicy())
                            week_u_ppo.append(float(kpis["U_final_min"]))
                            week_u_open.append(open_u[scen.scenario_id])
                        _on_roll_ep(len(ep_returns), cfg.episodes_per_update, scen.scenario_id, ep_ret)
                    if saved_torch_rng is not None:
                        torch.set_rng_state(saved_torch_rng)
            finally:
                rbar.close()

            kick_row: dict[str, float] = {}
            kick_lambda = 0.0
            if cfg.kickstart:
                c = kickstart.loss_clarity(week_u_ppo, week_u_open, full_gap=cfg.kickstart_full_gap)
                c_tb = kickstart.smooth(c_tb, c, cfg.kickstart_keep)
                cap = kickstart.ceiling(update, cfg.kickstart_hold, cfg.kickstart_end)
                kick_lambda = cap * c_tb
                kick_row = dict(u_ppo_mean=float(np.mean(week_u_ppo)), u_open_mean=float(np.mean(week_u_open)),
                                kick_full_gap=cfg.kickstart_full_gap,
                                kick_c=c, kick_c_tb=c_tb, kick_ceiling=cap, kick_lambda=kick_lambda)

            rollout_sec = time.perf_counter() - t_roll0
            n_steps = len(buffer)

            # Compute GAE
            t_upd0 = time.perf_counter()
            lr_actor_cur = float(agent.actor_optimizer.param_groups[0]["lr"])
            lr_critic_cur = float(agent.critic_optimizer.param_groups[0]["lr"])
            p_losses: list[float] = []
            v_losses: list[float] = []
            entropies: list[float] = []
            kls: list[float] = []
            clip_fracs: list[float] = []
            guide_losses: list[float] = []
            open_masses: list[float] = []
            guided_shares: list[float] = []
            epochs_run = 0
            first_epoch_kl = 0.
            explained_var = 0.0

            if n_steps > 0:
                buffer.compute_returns_and_advantages(gamma=cfg.gamma, lam=cfg.lam)
                y_pred = np.asarray(buffer.values, dtype=np.float64)
                y_true = np.asarray(buffer.returns, dtype=np.float64)
                var_y = float(np.var(y_true))
                explained_var = 1.0 - float(np.var(y_true - y_pred)) / var_y if var_y > 1e-12 else 0.0

                agent.update_value_norm(y_true)   # PopArt: update (mu, sigma), rescale last critic layer
                agent.actor.train()
                agent.critic.train()
                for _ in range(cfg.k_epochs):
                    epoch_kls: list[float] = []
                    for batch in buffer.get_minibatch_generator(cfg.minibatch_size, agent.device,
                                                                normalize_advantage=cfg.normalize_advantage):
                        if cfg.kickstart:
                            new_lp, values, entropy, masked_logits = agent.evaluate_actions(
                                rows=batch["rows"],
                                row_valid=batch["row_valid"],
                                disruption=batch["disruption"],
                                action_mask=batch["action_mask"],
                                actions=batch["actions"],
                                return_logits=True,
                            )
                        else:
                            new_lp, values, entropy = agent.evaluate_actions(
                                rows=batch["rows"],
                                row_valid=batch["row_valid"],
                                disruption=batch["disruption"],
                                action_mask=batch["action_mask"],
                                actions=batch["actions"],
                            )
                            masked_logits = None
                        log_ratio = new_lp - batch["old_log_probs"]
                        ratio = torch.exp(log_ratio)

                        with torch.no_grad():
                            kl = float(((ratio - 1.0) - log_ratio).mean().item())
                            clip_frac = float(((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item())

                        surr1 = ratio * batch["advantages"]
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * batch["advantages"]
                        policy_loss = -torch.min(surr1, surr2).mean() - cfg.entropy_coef * entropy.mean()
                        if cfg.kickstart:
                            # Reuse masked_logits from evaluate_actions (avoids duplicate actor forward pass)
                            if kick_lambda > 0:
                                guide = kickstart.guide_loss(masked_logits, batch["guide"])
                                policy_loss = policy_loss + kick_lambda * guide.mean()
                            else:
                                with torch.no_grad():
                                    guide = kickstart.guide_loss(masked_logits.detach(), batch["guide"])
                            guide_losses.append(float(guide.mean().item()))
                            guided = batch["guide"].any(-1)
                            guided_shares.append(100.0 * float(guided.float().mean().item()))
                            if bool(guided.any()):
                                open_masses.append(float(torch.exp(-guide.detach()[guided]).mean().item()))
                        value_loss = ((values - agent.norm_targets(batch["returns"])) ** 2).mean()

                        agent.actor_optimizer.zero_grad()
                        policy_loss.backward()
                        nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.grad_clip_norm)
                        agent.actor_optimizer.step()

                        agent.critic_optimizer.zero_grad()
                        value_loss.backward()
                        nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.grad_clip_norm)
                        agent.critic_optimizer.step()

                        p_losses.append(float(policy_loss.item()))
                        v_losses.append(float(value_loss.item()))
                        entropies.append(float(entropy.mean().item()))
                        kls.append(kl)
                        epoch_kls.append(kl)
                        clip_fracs.append(clip_frac)

                    epochs_run += 1
                    if epochs_run == 1 and epoch_kls:
                        first_epoch_kl = float(np.mean(epoch_kls))
                    if epoch_kls and float(np.mean(epoch_kls)) > cfg.target_kl:
                        break

            if not run_name:
                agent.step_schedulers()
            update_sec = time.perf_counter() - t_upd0

            total_place = n_steps + n_auto + n_forced
            arr_w_ppo = np.asarray(ppo_w_steps, dtype=float)
            row = {
                "update": update,
                "weeks_seen": update * cfg.episodes_per_update,
                "episodes": len(ep_returns),
                "empty_episodes": n_empty,
                "steps": n_steps,
                "bank_pass": train_provider.bank_pass,
                "return_mean": float(np.mean(ep_returns)) if ep_returns else 0.0,
                "return_std": float(np.std(ep_returns, ddof=0)) if ep_returns else 0.0,
                "r_ot_mean": float(np.mean(ep_r_ots)) if ep_r_ots else 0.0,
                penalty_log_key: float(np.mean(ep_r_penalties)) if ep_r_penalties else 0.0,
                "r_w_mean": float(np.mean(ep_r_ws)) if ep_r_ws else 0.0,
                "ot_action_min_mean": float(np.mean(ep_ot_act)) if ep_ot_act else 0.0,
                "ot_des_min_mean": float(np.mean(ep_ot_des)) if ep_ot_des else 0.0,
                penalty_kpi_log_key: float(np.mean(ep_penalty_min)) if ep_penalty_min else 0.0,
                "w_mean_min": float(np.mean(ep_w_mean)) if ep_w_mean else 0.0,
                "w_ep_p95_min": float(np.mean(ep_w_p95)) if ep_w_p95 else 0.0,
                "w_ppo_p90_min": float(np.percentile(arr_w_ppo, 90)) if len(arr_w_ppo) else 0.0,
                "w_ppo_p95_min": float(np.percentile(arr_w_ppo, 95)) if len(arr_w_ppo) else 0.0,
                "w_ppo_max_min": float(arr_w_ppo.max()) if len(arr_w_ppo) else 0.0,
                "pct_ppo": (100.0 * n_steps / total_place) if total_place else 0.0,
                "pct_auto": (100.0 * n_auto / total_place) if total_place else 0.0,
                "pct_forced": (100.0 * n_forced / total_place) if total_place else 0.0,
                "pct_m1": (100.0 * m_counts[0] / n_steps) if n_steps else 0.0,
                "pct_m2": (100.0 * m_counts[1] / n_steps) if n_steps else 0.0,
                "pct_m3": (100.0 * m_counts[2] / n_steps) if n_steps else 0.0,
                "policy_loss": float(np.mean(p_losses)) if p_losses else 0.0,
                "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
                "entropy": float(np.mean(entropies)) if entropies else 0.0,
                "approx_kl": float(np.mean(kls)) if kls else 0.0,
                "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
                "explained_variance": explained_var,
                "epochs_run": epochs_run,
                "lr_actor": lr_actor_cur,
                "lr_critic": lr_critic_cur,
                "rollout_sec": rollout_sec,
                "update_sec": update_sec,
                "ms_per_step": (1000.0 * rollout_sec / n_steps) if n_steps else 0.0,
            }
            if run_name:
                row["n_ne_waiting_at_end_total"] = counts["n_ne_waiting_at_end"]
            else:
                row.update(counts)
            train_rows.append(row)
            if run_name:
                if not all(np.isfinite(row[k]) for k in ("policy_loss","value_loss","approx_kl","entropy")):
                    raise RuntimeError(f"STOP: nonfinite training metrics at update {update}")
                row.update(bank_pass_by_instance=json.dumps(train_provider.instance_passes),
                           steps_by_instance=json.dumps(steps_by_instance),first_epoch_kl=first_epoch_kl,
                           **{k: float(np.mean(v)) for k, v in week_kpis.items()})
            if cfg.kickstart:
                row.update(kick_row, guide_loss=float(np.mean(guide_losses)) if guide_losses else 0.0,
                           open_mass=float(np.mean(open_masses)) if open_masses else 0.0,
                           pct_guided=float(np.mean(guided_shares)) if guided_shares else 0.0)
                if not all(np.isfinite(row[k]) for k in KICKSTART_LOG_FIELDS):
                    raise RuntimeError(f"STOP: nonfinite kickstarting metrics at update {update}")
            with open(train_log_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=train_fields).writerow(row)

            update_durations.append(time.perf_counter() - t_upd_wall0)
            avg_upd = float(np.mean(update_durations[-10:]))
            rem_updates = cfg.n_updates - update
            rem_evals = (
                sum(1 for u_f in range(update + 1, cfg.n_updates + 1) if u_f % cfg.eval_every == 0 or u_f == cfg.n_updates)
                if cfg.eval_every > 0
                else 0
            )
            avg_eval = float(np.mean(eval_durations)) if eval_durations else (avg_upd * 4.0)
            eta_sec = rem_updates * avg_upd + rem_evals * avg_eval
            elapsed_total = time.perf_counter() - t_train_start

            if update % max(1, print_every) == 0 or update == 1 or update == cfg.n_updates:
                pct_done = 100.0 * update / max(1, cfg.n_updates)
                kick_str = (
                    f" U={row['u_ppo_mean']:.0f}/{row['u_open_mean']:.0f} klam={row['kick_lambda']:.3f}"
                    if cfg.kickstart
                    else ""
                )
                live.emit(
                    f"[seed={seed} u={update}/{cfg.n_updates} ({pct_done:5.1f}%)] ret={row['return_mean']:.2f} "
                    f"ent={row['entropy']:.3f} kl={row['approx_kl']:.4f} vloss={row['value_loss']:.3f} "
                    f"ev={row['explained_variance']:.3f} ep={epochs_run}{kick_str} | "
                    f"roll={rollout_sec:.1f}s upd={update_sec:.2f}s | "
                    f"elapsed={format_duration(elapsed_total)} ETA={format_duration(eta_sec)}"
                )
            live.status({
                "state": "RUNNING",
                "phase": "train_update_done",
                "update": update,
                "pct_done": round(100.0 * update / max(1, cfg.n_updates), 2),
                "return_mean": round(float(row["return_mean"]), 3),
                "u_ppo_mean": round(float(row.get("u_ppo_mean", 0.0)), 2) if cfg.kickstart else None,
                "u_open_mean": round(float(row.get("u_open_mean", 0.0)), 2) if cfg.kickstart else None,
                "entropy": round(float(row["entropy"]), 4),
                "approx_kl": round(float(row["approx_kl"]), 5),
                "value_loss": round(float(row["value_loss"]), 4),
                "rollout_sec": round(rollout_sec, 2),
                "update_sec": round(update_sec, 2),
                "elapsed_sec": round(elapsed_total, 1),
                "eta_sec": round(eta_sec, 1),
                "eta_human": format_duration(eta_sec),
                "best_val_update": best_val_update,
                "best_u": (round(float(best_u), 2) if np.isfinite(best_u) else None),
            })

            if cfg.eval_every > 0 and (update % cfg.eval_every == 0 or update == cfg.n_updates):
                rk = _run_eval(update)
                eval_durations.append(float(rk["eval_sec"]))
                best_tag = " * NEW BEST *" if last_eval_is_new_best else ""
                if run_name:
                    best_s = f"{best_u:.1f}m @ u={best_val_update}" if np.isfinite(best_u) else "pending"
                    live.emit(
                        f"[seed={seed} u={update}/{cfg.n_updates} VAL] U={rk['U']:.1f}+/-{rk['U_ci_half']:.1f}m "
                        f"(OT={rk['OT']:.1f}m W={rk['W']:.1f}m Move={rk['move_penalty_min']:.1f}m) | "
                        f"ret={rk['return_mean']:.2f} | best={best_s} | eval={format_duration(rk['eval_sec'])}{best_tag}"
                    )
                else:
                    live.emit(
                        f"[seed={seed} u={update}] VAL ret={rk['return_mean']:.3f}+/-{rk['return_std']:.3f} "
                        f"W_mean={rk['w_mean_min']:.1f}m pct_forced={rk['pct_forced']:.2f}% "
                        f"(best={best_val_return:.3f} @ u={best_val_update}){best_tag}"
                    )

            if run_name:
                checkpoint(update)
            if max_wall_sec is not None and update < cfg.n_updates and (time.perf_counter() - t_train_start) >= max_wall_sec:
                stopped_by_budget = True
                live.emit(
                    f"[TIME BUDGET] Clean checkpoint saved at u={update}/{cfg.n_updates} after "
                    f"{(time.perf_counter() - t_train_start)/3600:.2f}h. Re-run with --resume to continue."
                )
                live.status({
                    "state": "STOPPED_BUDGET",
                    "phase": "checkpoint_saved",
                    "update": update,
                    "elapsed_sec": round(time.perf_counter() - t_train_start, 1),
                    "best_val_update": best_val_update,
                    "best_u": (round(float(best_u), 2) if np.isfinite(best_u) else None),
                })
                break
        if not run_name:
            agent.save(last_ckpt_path)
    except Exception as exc:
        live.emit(f"[ERROR] Training aborted: {type(exc).__name__}: {exc}")
        live.status({
            "state": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_sec": round(time.perf_counter() - t_train_start, 1),
        })
        raise
    finally:
        if pool is not None:
            pool.close()
    plot_curves(train_rows, val_rows, log_dir / "curves.png", seed=seed, target_kl=cfg.target_kl,
                best_from=cfg.kickstart_end if cfg.kickstart else 0)
    if not stopped_by_budget:
        total_sec = time.perf_counter() - t_train_start
        live.emit(
            f"=== TRAIN DONE: job={ckpt_base} | updates={cfg.n_updates} | "
            f"best_val_u={best_val_update} | total={format_duration(total_sec)} | curves={log_dir / 'curves.png'} ==="
        )
        live.status({
            "state": "DONE",
            "phase": "finished",
            "update": cfg.n_updates,
            "pct_done": 100.0,
            "elapsed_sec": round(total_sec, 1),
            "eta_sec": 0.0,
            "best_val_update": best_val_update,
            "best_u": (round(float(best_u), 2) if np.isfinite(best_u) else None),
        })

    return {
        "seed": seed,
        "best_val_update": best_val_update,
        "best_val_return": best_val_return,
        "best_ckpt_path": str(best_ckpt_path),
        "last_ckpt_path": str(last_ckpt_path),
        "log_dir": str(log_dir),
        "train_rows": train_rows,
        "val_rows": val_rows,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train OR-PPO (v8 Step 6).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="v9k_main", choices=["v9k_smoke","v9k_main","v9k_kickstart_smoke","v9k_kickstart"],
                   help="runs with action (r, h, m, k) on PlanOREnv (default v9k_main); the v9_* runs belong to the previous action")
    p.add_argument("--kickstart-hold", type=int, default=None, help="last update with ceiling 1 (default 75)")
    p.add_argument("--kickstart-end", type=int, default=None, help="update where the ceiling reaches 0 (default 100)")
    p.add_argument("--kickstart-full-gap", type=float, default=None,
                   help="relative excess PPO cost at which c reaches 1 (default 0.05 for 5%%)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--n-updates", "--n_updates", type=int, default=None)
    p.add_argument("--episodes-per-update", "--episodes_per_update", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--clip-eps", type=float, default=None)
    p.add_argument("--entropy-coef", type=float, default=None)
    p.add_argument("--lr-actor", type=float, default=None)
    p.add_argument("--lr-critic", type=float, default=None)
    p.add_argument("--k-epochs", type=int, default=None)
    p.add_argument("--minibatch-size", type=int, default=None)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--grad-clip-norm", type=float, default=None)
    p.add_argument("--adam-eps", type=float)
    p.add_argument("--lr-end-factor", type=float)
    p.add_argument("--value-norm-beta", type=float)
    p.add_argument("--value-norm", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--normalize-advantage", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--eval-every", "--eval_every", type=int, default=None)
    p.add_argument("--eval-max-episodes", "--eval_max_episodes", type=int, default=None)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--print-every", "--print_every", type=int, default=1,
                   help="print a progress line to the terminal every N updates (default 1 = every update)")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--ckpt-prefix", type=str, default=None)
    p.add_argument("--workers", type=int, default=1, help="Number of parallel rollout/eval CPU workers")
    p.add_argument("--open-u-cache", type=Path, default=None, help="Precomputed open_u JSON cache for kickstart")
    p.add_argument("--episode-seed-mode", action="store_true", help="Per-episode deterministic seeding")
    p.add_argument("--max-hours", type=float, default=None, help="Graceful stop & checkpoint after N hours")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = PPOConfig()
    overrides: dict[str, Any] = {}
    for field_name in (
        "n_updates",
        "episodes_per_update",
        "gamma",
        "lam",
        "clip_eps",
        "entropy_coef",
        "lr_actor",
        "lr_critic",
        "k_epochs",
        "minibatch_size",
        "target_kl",
        "grad_clip_norm",
        "adam_eps", "lr_end_factor", "value_norm_beta", "value_norm", "normalize_advantage",
        "eval_every",
        "kickstart_hold", "kickstart_end", "kickstart_full_gap",
    ):
        val = getattr(args, field_name)
        if val is not None:
            setattr(cfg, field_name, val)
            overrides[field_name] = val
    cfg.kickstart = "kickstart" in (args.run_name or "")
    run_training(
        seed=args.seed,
        cfg=cfg,
        out_dir=args.out_dir,
        ckpt_dir=args.ckpt_dir,
        ckpt_prefix=args.ckpt_prefix,
        cli_overrides=overrides,
        eval_max_episodes=args.eval_max_episodes,
        num_threads=args.num_threads,
        print_every=args.print_every,
        run_name=args.run_name,
        resume=args.resume,
        device=args.device,
        workers=args.workers,
        open_u_cache=args.open_u_cache,
        episode_seed_mode=args.episode_seed_mode,
        max_wall_sec=(args.max_hours * 3600.0 if args.max_hours is not None else None),
    )


if __name__ == "__main__":
    main()
