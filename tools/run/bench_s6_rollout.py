"""Compare rollout execution from a frozen checkpoint, without writing training files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ot_ppo import config
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.ppo.v9_run import load_inputs
from ot_ppo.predict import Predictor
from ot_ppo.scenario.providers import FileScenarioProvider


def initialize(checkpoint, threads):
    global provider, loaders, static, predictor, agent, slots
    torch.set_num_threads(threads)
    loaders, ne, gp, _ = load_inputs()
    static = StaticParams(verbose=False).load()
    predictor = Predictor(static, ne, mode="pwait", gp_path=gp)
    bank = config.SCENARIO_BANK_V9_DIR
    provider = FileScenarioProvider(bank).load_bank(bank, "val")
    slots = {s.scenario_id: s for s in provider.iter_split("val")}
    agent = PPOAgent(13, 202, PPOConfig())
    agent.load(checkpoint)


def episode(job):
    sid, seed = job
    torch.manual_seed(seed)
    scen = slots[sid]
    env = WeekOREnv(loaders.for_scenario(scen), static, provider, predictor=predictor)
    start = time.perf_counter()
    obs, _ = env.reset(options={"scenario": scen})
    actions, rewards, outputs = [], [], []
    timings = {}
    obs_hash = hashlib.sha256()
    while not env.terminated:
        for key, ms in predictor.last_timing_ms.items():
            timings[key] = timings.get(key, 0.) + ms / 1000
        for value in obs.values():
            obs_hash.update(value.tobytes())
        action, logp, value = agent.act(obs, obs["action_mask"], deterministic=False)
        obs, reward, *_ = env.step(action)
        actions.append(action)
        rewards.append(reward)
        outputs.append((logp, value))
    return dict(id=sid, seconds=time.perf_counter()-start, actions=actions, rewards=rewards,
                agent_outputs=outputs, obs_sha256=obs_hash.hexdigest(), predictor_seconds=timings,
                U=env.episode_kpis()["U_final_min"])


def check(baseline, results):
    same_trajectory = True
    max_meaningful_diff = 0.
    for expected, got in zip(baseline, results, strict=True):
        assert expected["id"] == got["id"]
        same = all(expected[k] == got[k] for k in ("actions", "rewards", "obs_sha256", "U"))
        same_trajectory &= same
        if same:
            max_meaningful_diff = max(max_meaningful_diff, float(np.max(np.abs(
                np.asarray(expected["agent_outputs"])-np.asarray(got["agent_outputs"])))))
    return dict(same_trajectory=same_trajectory,
                max_agent_output_difference=max_meaningful_diff if same_trajectory else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(f"MC_val_I{i}_R00_W1_K0000", 200+i) for i in range(4)]
    initialize(args.checkpoint, 4)
    # Compile/warm the same NumPy/Numba paths before the measurement.
    episode(jobs[0])
    results = {}
    baseline = None
    for threads in (4,1,1,4):
        torch.set_num_threads(threads)
        start = time.perf_counter()
        runs = [episode(job) for job in jobs]
        if baseline is None:
            baseline = runs
        row = dict(wall=time.perf_counter()-start,
                   times=[(x["id"],x["seconds"],x["predictor_seconds"]) for x in runs],
                   **check(baseline,runs))
        results.setdefault(f"serial_{threads}_threads",[]).append(row)
        print(threads, json.dumps(row), flush=True)
    with ProcessPoolExecutor(max_workers=2, initializer=initialize, initargs=(args.checkpoint,1)) as pool:
        list(pool.map(episode, jobs[:2]))  # Spawn, load, and warm both workers.
        start = time.perf_counter()
        runs = list(pool.map(episode, jobs))
        row = dict(wall=time.perf_counter()-start, times=[(x["id"],x["seconds"]) for x in runs],
                   **check(baseline,runs))
        results["two_workers_1_thread"] = row
        print("two workers",json.dumps(row),flush=True)
    with args.output.open("x",encoding="utf8") as handle:
        json.dump(results,handle,indent=2)


if __name__ == "__main__":
    main()
