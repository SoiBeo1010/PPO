"""Persistent multi-process rollout & validation worker pool for OR-PPO.

Design goals:
- Spawn workers ONCE per training run and reuse across all updates & validations.
- Sync lightweight (~530 KB) CPU policy weights via atomic temp file + version integer (1 read/worker/update).
- Dynamic load balancing (longest instances I0/I1 submitted first) while re-assembling results in exact
  input episode order for 100% deterministic buffers & metrics across any worker count.
- Compact IPC: trim zero-padded row arrays to `last_valid` rows (~16x smaller IPC payload).
"""

from __future__ import annotations

import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch

from ot_ppo import config
from ot_ppo.env.plan_env import F_PLAN, PlanOREnv
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
from ot_ppo.ppo import kickstart, v9_run
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.ppo.evaluate import LEGACY_SCHEDULING_KPIS, PLAN_KPIS, decision_stats
from ot_ppo.ppo.progress import suppress_noisy_warnings
from ot_ppo.predict import Predictor
from ot_ppo.scenario.providers import FileScenarioProvider

_WORKER: dict[str, Any] = {}


def _worker_init(init_cfg: dict[str, Any]) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    suppress_noisy_warnings()
    torch.set_num_threads(1)

    run_name = init_cfg["run_name"]
    cfg = PPOConfig(**init_cfg["cfg_dict"])
    bank = config.SCENARIO_BANK_V9_DIR if run_name else config.SCENARIO_BANK_DIR
    if run_name:
        loader, ne_params, gp_path, _ = v9_run.load_inputs()
    else:
        loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
        ne_params = load_ne_params(config.NE_PARAMS_FILE)
        gp_path = None

    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    predictor = Predictor(
        static,
        ne_params,
        mode=cfg.predict_mode,
        deterministic_gp=cfg.deterministic_gp,
        gp_path=gp_path,
        risk_profile=cfg.risk_profile,
        log=False,
    )
    env_cls = PlanOREnv if run_name else WeekOREnv
    env = env_cls(loader, static, None, seed=0, predictor=predictor)
    open_env = env_cls(loader, static, None, seed=0, predictor=None) if cfg.kickstart else None
    n_strategies = 1 if run_name else config.N_STRATEGIES
    agent = PPOAgent(
        f_dim=env.f_row,
        d_dim=env.d_dim,
        config=cfg,
        device="cpu",
        n_strategies=n_strategies,
    )
    _WORKER.clear()
    _WORKER.update(
        run_name=run_name,
        cfg=cfg,
        bank=bank,
        loader=loader,
        static=static,
        predictor=predictor,
        env=env,
        open_env=open_env,
        open_policy=OpenPlanPolicy() if cfg.kickstart else None,
        agent=agent,
        n_strategies=n_strategies,
        slots={},          # split -> dict[scenario_id, WeekScenario]
        weights_version=-1,
    )


def _get_scenario(split: str, scenario_id: str):
    slots = _WORKER["slots"]
    if split not in slots:
        bank = _WORKER["bank"]
        prov = FileScenarioProvider(bank).load_bank(bank, split)
        slots[split] = {s.scenario_id: s for s in prov.iter_split(split)}
    return slots[split][scenario_id]


def _sync_weights(weights_path: str, version: int) -> None:
    if _WORKER["weights_version"] == version:
        return
    data = torch.load(weights_path, map_location="cpu", weights_only=True)
    agent: PPOAgent = _WORKER["agent"]
    agent.actor.load_state_dict(data["actor_state_dict"])
    agent.critic.load_state_dict(data["critic_state_dict"])
    agent.vn_mu = float(data["vn_mu"])
    agent.vn_sigma = float(data["vn_sigma"])
    agent.vn_init = bool(data["vn_init"])
    _WORKER["weights_version"] = version


def _run_episode_task(task: tuple) -> dict[str, Any]:
    (
        ep_idx,
        split,
        scenario_id,
        ep_seed,
        deterministic,
        collect_transitions,
        need_open_u,
        weights_path,
        version,
    ) = task
    _sync_weights(weights_path, version)
    if ep_seed is not None:
        torch.manual_seed(int(ep_seed))

    scen = _get_scenario(split, scenario_id)
    env = _WORKER["env"]
    agent: PPOAgent = _WORKER["agent"]
    run_name = _WORKER["run_name"]
    n_strat = _WORKER["n_strategies"]
    plan_metrics = isinstance(env, PlanOREnv)
    penalty_reward_key = "R_move_penalty" if plan_metrics else "R_CL"
    penalty_kpi_key = "move_penalty_min" if plan_metrics else "CL_min"
    count_fields = ("n_ne_waiting_at_end",) if plan_metrics else LEGACY_SCHEDULING_KPIS

    if run_name:
        env.loader = _WORKER["loader"].for_scenario(scen)

    obs, info = env.reset(options={"scenario": scen})
    empty = bool(env.terminated)

    transitions: list[tuple] = []
    ep_ret = 0.0
    ep_rot = 0.0
    ep_r_penalty = 0.0
    ep_rw = 0.0
    m_counts = [0, 0, 0]
    ppo_w_steps: list[float] = []
    ep_steps = 0
    last_info = info

    while not env.terminated:
        mask = obs["action_mask"]
        action, logp, val = agent.act(obs, mask, deterministic=deterministic)
        obs2, reward, term, trunc, info = env.step(action)
        strategy, wait_min = decision_stats(obs, action, info)
        m_counts[strategy] += 1
        ppo_w_steps.append(float(wait_min))
        done = bool(term or trunc)
        if collect_transitions:
            rv = obs["row_valid"]
            nz = np.flatnonzero(rv)
            nv = int(nz[-1]) + 1 if len(nz) else 0
            guide = obs.get("guide")
            transitions.append((
                np.ascontiguousarray(obs["rows"][:nv], dtype=np.float32),
                np.ascontiguousarray(rv[:nv], dtype=np.int8),
                np.ascontiguousarray(obs["disruption"], dtype=np.float32),
                np.ascontiguousarray(mask[: nv * n_strat], dtype=np.int8),
                np.ascontiguousarray(guide[:nv], dtype=np.int8) if guide is not None else None,
                int(action),
                float(logp),
                float(val),
                float(reward),
                done,
            ))
        obs = obs2
        ep_ret += float(reward)
        ep_rot += float(info["R_OT"])
        ep_r_penalty += float(info[penalty_reward_key])
        ep_rw += float(info.get("R_W", 0.0))
        ep_steps += 1
        last_info = info
        if done:
            break

    kpis = env.episode_kpis()
    open_u_val = None
    if need_open_u and _WORKER["open_env"] is not None:
        oenv = _WORKER["open_env"]
        if run_name:
            oenv.loader = env.loader
        open_u_val = kickstart.open_week_u(oenv, scen, _WORKER["open_policy"])

    return {
        "ep_idx": ep_idx,
        "scenario_id": scenario_id,
        "instance_id": scen.instance_id,
        "empty": empty,
        "steps": ep_steps,
        "ep_ret": ep_ret,
        "ep_rot": ep_rot,
        "ep_r_penalty": ep_r_penalty,
        "ep_rw": ep_rw,
        "m_counts": m_counts,
        "ppo_w_steps": ppo_w_steps,
        "n_auto": int(last_info["n_auto"]),
        "n_forced": int(last_info["n_forced"]),
        "counts": {f: int(kpis[f]) for f in count_fields},
        "kpis": {
            "OT_action_min": float(kpis["OT_action_min"]),
            "OT_des_min": float(kpis["OT_des_min"]),
            penalty_kpi_key: float(kpis[penalty_kpi_key]),
            "W_mean_min": float(kpis["W_mean_min"]),
            "W_p95_min": float(kpis["W_p95_min"]),
            "U_final_min": float(kpis.get("U_final_min", 0.0)),
            "OT_known_final_min": float(kpis.get("OT_known_final_min", 0.0)),
            "W_known_final_min": float(kpis.get("W_known_final_min", 0.0)),
            **({} if plan_metrics else {"CL_final_min": float(kpis.get("CL_final_min", 0.0))}),
            **{k: float(kpis.get(k, 0.0)) for k in PLAN_KPIS},
        },
        "open_u": open_u_val,
        "transitions": transitions,
        "omega_max": env.omega_max,
        "f_row": env.f_row,
        "n_strategies": n_strat,
    }


def unpack_transition_to_buffer(buffer, tr: tuple, omega_max: int, f_row: int, n_strategies: int) -> None:
    """Restore compact trimmed worker transition into RolloutBuffer (identical padded arrays)."""
    rows_c, rv_c, disr, mask_c, guide_c, action, logp, val, reward, done = tr
    nv = rows_c.shape[0]
    rows = np.zeros((omega_max, f_row), dtype=np.float32)
    rv = np.zeros(omega_max, dtype=np.int8)
    mask = np.zeros(omega_max * n_strategies, dtype=np.int8)
    if nv > 0:
        rows[:nv] = rows_c
        rv[:nv] = rv_c
        mask[: nv * n_strategies] = mask_c
    obs = {"rows": rows, "row_valid": rv, "disruption": disr}
    if guide_c is not None:
        guide = np.zeros(omega_max, dtype=np.int8)
        if nv > 0:
            guide[:nv] = guide_c
        obs["guide"] = guide
    buffer.add(obs, mask, action, logp, val, reward, done)


def _worker_ping(_: int) -> int:
    return os.getpid()


class RolloutPool:
    """Persistent ProcessPoolExecutor reused across all training updates & validations."""

    def __init__(self, workers: int, cfg: PPOConfig, run_name: str | None, *, verbose: bool = True):
        self.workers = int(workers)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="ot_ppo_pool_")
        self._weights_path = Path(self._tmpdir.name) / "policy_sync.pt"
        self._version = 0
        init_cfg = {
            "run_name": run_name,
            "cfg_dict": cfg.to_dict(),
        }
        t0 = time.perf_counter()
        if verbose:
            print(
                f"[{time.strftime('%H:%M:%S')}] [Pool] Starting {self.workers} worker processes "
                f"(loading data & GP model)...",
                flush=True,
            )
        self._pool = ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_worker_init,
            initargs=(init_cfg,),
        )
        # Force eager worker initialization now so user sees readiness before update 1 starts
        list(self._pool.map(_worker_ping, range(self.workers)))
        if verbose:
            print(
                f"[{time.strftime('%H:%M:%S')}] [Pool] {self.workers} workers ready in {time.perf_counter() - t0:.1f}s.",
                flush=True,
            )

    def _publish_weights(self, agent: PPOAgent) -> tuple[str, int]:
        self._version += 1
        payload = {
            "actor_state_dict": {k: v.detach().cpu() for k, v in agent.actor.state_dict().items()},
            "critic_state_dict": {k: v.detach().cpu() for k, v in agent.critic.state_dict().items()},
            "vn_mu": agent.vn_mu,
            "vn_sigma": agent.vn_sigma,
            "vn_init": agent.vn_init,
        }
        # Unique versioned file avoids Windows atomic replace lock contention if a worker is still opening old file
        path = Path(self._tmpdir.name) / f"policy_v{self._version}.pt"
        torch.save(payload, path)
        # Clean up previous version file safely
        prev = Path(self._tmpdir.name) / f"policy_v{self._version - 2}.pt"
        if prev.exists():
            try:
                prev.unlink()
            except OSError:
                pass
        return str(path), self._version

    def run_episodes(
        self,
        agent: PPOAgent,
        split: str,
        scenarios: list,
        *,
        ep_seeds: list[int | None] | None = None,
        deterministic: bool = False,
        collect_transitions: bool = True,
        need_open_u: list[bool] | None = None,
        progress_every: int = 0,
        on_episode_done: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        weights_path, ver = self._publish_weights(agent)
        n = len(scenarios)
        if ep_seeds is None:
            ep_seeds = [None] * n
        if need_open_u is None:
            need_open_u = [False] * n

        # Submit heaviest instances (I0, I1) first for optimal dynamic load balancing
        order = sorted(range(n), key=lambda i: (scenarios[i].instance_id, i))
        futures = {}
        for idx in order:
            s = scenarios[idx]
            task = (
                idx,
                split,
                s.scenario_id,
                ep_seeds[idx],
                deterministic,
                collect_transitions,
                bool(need_open_u[idx]),
                weights_path,
                ver,
            )
            futures[self._pool.submit(_run_episode_task, task)] = idx

        results: list[dict[str, Any] | None] = [None] * n
        done = 0
        for fut in as_completed(futures):
            res = fut.result()
            results[res["ep_idx"]] = res
            done += 1
            if on_episode_done is not None:
                on_episode_done(done, n, res)
            elif progress_every > 0 and (done % progress_every == 0 or done == n):
                print(f"Validation: {done}/{n} episodes", flush=True)
        return results  # type: ignore[return-value]

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._tmpdir.cleanup()

    def __enter__(self) -> "RolloutPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
