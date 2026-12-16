"""
ppo/evaluate.py – Deterministic policy evaluation over scenario bank splits (v8 6.3).
Reads only observations, rewards, step info, and env.episode_kpis().
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ot_ppo import config
from ot_ppo.env.plan_env import PlanOREnv
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader, MultiBaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.predict import Predictor
from ot_ppo.scenario.providers import FileScenarioProvider


# Extra weekly results of PlanOREnv (action r, h, m, k)
PLAN_KPIS = (
    "pct_ne_over_2h", "n_ne_not_started", "n_ne_moved", "n_k1", "n_ne_pulled_earlier", "n_elective_moved_day",
    "move_days", "n_moved_30", "n_moved_90", "n_moved_360", "n_elective_room_changed", "n_elective_surgeon_changed",
    "plans_per_decision", "n_plans_truncated", "n_final_check_failed",
)
LEGACY_SCHEDULING_KPIS = ("n_cancel_m2", "n_cancel_m3", "n_replanned", "n_unplaced")


def decision_stats(obs: dict, action: int, info: dict) -> tuple[int, float]:
    """(strategy m, wait of the NE in minutes) of the action that was just played."""
    if "strategy" in info:
        return int(info["strategy"]), float(info["wait_min"])
    return action % config.N_STRATEGIES, max(0.0, float(obs["rows"][action // config.N_STRATEGIES, 5]) * 1440.0)


def evaluate(
    agent: PPOAgent,
    split: str = "val",
    predictor: Predictor | None = None,
    loader: BaselineLoader | None = None,
    static: StaticParams | None = None,
    provider: FileScenarioProvider | None = None,
    max_episodes: int | None = None,
    scenarios: list | None = None,
    episode_rows: list | None = None,
    env_cls: type = WeekOREnv,
    pool=None,
    on_episode_done: Callable[[int, int, str, float], None] | None = None,
) -> dict[str, Any]:
    """
    Run deterministic PPO policy (masked argmax) over all weeks in ``split`` in fixed order.
    Does not modify network weights or touch any rollout buffer.
    """
    if loader is None:
        loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    if static is None:
        static = StaticParams(config.STATIC_PARAMS_FILE).load()
    if predictor is None:
        ne_params = load_ne_params(config.NE_PARAMS_FILE)
        predictor = Predictor(
            static,
            ne_params,
            mode=agent.cfg.predict_mode,
            risk_profile=agent.cfg.risk_profile,
            log=False,
        )
    if scenarios is None:
        if provider is None:
            provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(
                config.SCENARIO_BANK_DIR, split
            )
        scenarios = list(provider.iter_split(split))
    if max_episodes is not None:
        scenarios = scenarios[:max_episodes]

    plan_metrics = env_cls is PlanOREnv or issubclass(env_cls, PlanOREnv)
    penalty_reward_key = "R_move_penalty" if plan_metrics else "R_CL"
    penalty_log_key = "r_move_penalty_mean" if plan_metrics else "r_cl_mean"
    count_fields = ("n_ne_waiting_at_end",) if plan_metrics else LEGACY_SCHEDULING_KPIS
    counts = dict.fromkeys(count_fields, 0)

    returns: list[float] = []
    r_ots: list[float] = []
    r_penalties: list[float] = []
    r_ws: list[float] = []
    ot_actions: list[float] = []
    ot_dess: list[float] = []
    cls: list[float] = []
    w_ep_means: list[float] = []
    w_ep_p95s: list[float] = []
    w_ppo_steps: list[float] = []
    steps_per_ep: list[int] = []
    m_counts = [0, 0, 0]
    n_auto_total = 0
    n_forced_total = 0
    n_ppo_total = 0
    n_empty = 0

    if pool is not None:
        pool_cb = None
        if on_episode_done is not None:
            pool_cb = lambda done, tot, er: on_episode_done(done, tot, er["scenario_id"], float(er["ep_ret"]))
        ep_results = pool.run_episodes(
            agent,
            split,
            scenarios,
            deterministic=True,
            collect_transitions=False,
            progress_every=(0 if on_episode_done is not None else (10 if episode_rows is not None else 0)),
            on_episode_done=pool_cb,
        )
        for scen, er in zip(scenarios, ep_results):
            if er["empty"]:
                n_empty += 1
                if episode_rows is None:
                    continue
            kpis = er["kpis"]
            ep_steps = er["steps"]
            if episode_rows is not None:
                record = {
                    "scenario_id": scen.scenario_id,
                    "instance": scen.instance_id,
                    "U": kpis["U_final_min"],
                    "OT": kpis["OT_known_final_min"],
                    "W": kpis["W_known_final_min"],
                    "steps": ep_steps,
                }
                if plan_metrics:
                    record.update(
                        move_penalty_min=kpis["move_penalty_min"],
                        n_ne_waiting_at_end=er["counts"]["n_ne_waiting_at_end"],
                    )
                else:
                    record["CL"] = kpis["CL_final_min"]
                record.update({k: float(kpis.get(k, 0.0)) for k in PLAN_KPIS})
                episode_rows.append(record)
            returns.append(er["ep_ret"])
            r_ots.append(er["ep_rot"])
            r_penalties.append(er["ep_r_penalty"])
            r_ws.append(er["ep_rw"])
            ot_actions.append(float(kpis["OT_action_min"]))
            ot_dess.append(float(kpis["OT_des_min"]))
            if not plan_metrics:
                cls.append(float(kpis["CL_min"]))
            w_ep_means.append(float(kpis["W_mean_min"]))
            w_ep_p95s.append(float(kpis["W_p95_min"]))
            w_ppo_steps.extend(er["ppo_w_steps"])
            steps_per_ep.append(ep_steps)
            for idx_m in range(3):
                m_counts[idx_m] += er["m_counts"][idx_m]
            n_auto_total += er["n_auto"]
            n_forced_total += er["n_forced"]
            n_ppo_total += ep_steps
            for field in counts:
                counts[field] += er["counts"][field]
    else:
        env = env_cls(loader, static, provider, seed=0, predictor=predictor)
        n_total_scens = len(scenarios)
        for ep_i, scen in enumerate(scenarios, start=1):
            if isinstance(loader, MultiBaselineLoader):
                env.loader = loader.for_scenario(scen)
            obs, info = env.reset(options={"scenario": scen})
            if env.terminated:
                n_empty += 1
                if episode_rows is None:
                    if on_episode_done is not None:
                        on_episode_done(ep_i, n_total_scens, scen.scenario_id, 0.0)
                    continue

            ep_ret = 0.0
            ep_rot = 0.0
            ep_r_penalty = 0.0
            ep_rw = 0.0
            ep_steps = 0
            last_info = info

            while not env.terminated:
                action, _, _ = agent.act(obs, obs["action_mask"], deterministic=True)
                obs2, reward, term, trunc, info = env.step(action)
                strategy, wait_min = decision_stats(obs, action, info)
                w_ppo_steps.append(wait_min)
                m_counts[strategy] += 1
                obs = obs2
                ep_ret += float(reward)
                ep_rot += float(info["R_OT"])
                ep_r_penalty += float(info[penalty_reward_key])
                ep_rw += float(info.get("R_W", 0.0))
                ep_steps += 1
                last_info = info
                if term or trunc:
                    break

            kpis = env.episode_kpis()
            if episode_rows is not None:
                record = {"scenario_id": scen.scenario_id, "instance": scen.instance_id,
                          "U": kpis["U_final_min"], "OT": kpis["OT_known_final_min"],
                          "W": kpis["W_known_final_min"], "steps": ep_steps}
                if plan_metrics:
                    record.update(move_penalty_min=kpis["move_penalty_min"],
                                  n_ne_waiting_at_end=kpis["n_ne_waiting_at_end"])
                else:
                    record["CL"] = kpis["CL_final_min"]
                record.update({k: float(kpis.get(k, 0.0)) for k in PLAN_KPIS})
                episode_rows.append(record)
                if on_episode_done is None and len(episode_rows) % 10 == 0:
                    print(f"Validation: {len(episode_rows)}/{len(scenarios)} episodes", flush=True)
            if on_episode_done is not None:
                on_episode_done(ep_i, n_total_scens, scen.scenario_id, ep_ret)
            returns.append(ep_ret)
            r_ots.append(ep_rot)
            r_penalties.append(ep_r_penalty)
            r_ws.append(ep_rw)
            ot_actions.append(float(kpis["OT_action_min"]))
            ot_dess.append(float(kpis["OT_des_min"]))
            if not plan_metrics:
                cls.append(float(kpis["CL_min"]))
            w_ep_means.append(float(kpis["W_mean_min"]))
            w_ep_p95s.append(float(kpis["W_p95_min"]))
            steps_per_ep.append(ep_steps)

            n_auto_total += int(last_info["n_auto"])
            n_forced_total += int(last_info["n_forced"])
            n_ppo_total += ep_steps
            for field in counts:
                counts[field] += int(kpis[field])

    arr_ret = np.asarray(returns, dtype=float)
    arr_w_ppo = np.asarray(w_ppo_steps, dtype=float)
    total_placements = n_ppo_total + n_auto_total + n_forced_total

    metrics = {
        "split": split,
        "n_episodes": len(returns),
        "n_empty_episodes": n_empty,
        "mean_steps": float(np.mean(steps_per_ep)) if steps_per_ep else 0.0,
        "return_mean": float(arr_ret.mean()) if len(arr_ret) else 0.0,
        "return_std": float(arr_ret.std(ddof=0)) if len(arr_ret) else 0.0,
        "r_ot_mean": float(np.mean(r_ots)) if r_ots else 0.0,
        penalty_log_key: float(np.mean(r_penalties)) if r_penalties else 0.0,
        "r_w_mean": float(np.mean(r_ws)) if r_ws else 0.0,
        "ot_action_min_mean": float(np.mean(ot_actions)) if ot_actions else 0.0,
        "ot_des_min_mean": float(np.mean(ot_dess)) if ot_dess else 0.0,
        "w_mean_min": float(np.mean(w_ep_means)) if w_ep_means else 0.0,
        "w_ep_p95_min": float(np.mean(w_ep_p95s)) if w_ep_p95s else 0.0,
        "w_ppo_mean_min": float(arr_w_ppo.mean()) if len(arr_w_ppo) else 0.0,
        "w_ppo_p90_min": float(np.percentile(arr_w_ppo, 90)) if len(arr_w_ppo) else 0.0,
        "w_ppo_p95_min": float(np.percentile(arr_w_ppo, 95)) if len(arr_w_ppo) else 0.0,
        "w_ppo_max_min": float(arr_w_ppo.max()) if len(arr_w_ppo) else 0.0,
        "pct_m1": (100.0 * m_counts[0] / n_ppo_total) if n_ppo_total else 0.0,
        "pct_m2": (100.0 * m_counts[1] / n_ppo_total) if n_ppo_total else 0.0,
        "pct_m3": (100.0 * m_counts[2] / n_ppo_total) if n_ppo_total else 0.0,
        "pct_ppo": (100.0 * n_ppo_total / total_placements) if total_placements else 0.0,
        "pct_auto": (100.0 * n_auto_total / total_placements) if total_placements else 0.0,
        "pct_forced": (100.0 * n_forced_total / total_placements) if total_placements else 0.0,
    }
    metrics.update({f"{field}_total": total for field, total in counts.items()})
    metrics.update({f"{field}_mean": total / len(returns) if returns else 0.0 for field, total in counts.items()})
    if not plan_metrics:
        metrics["cl_min_mean"] = float(np.mean(cls)) if cls else 0.0
    return metrics
