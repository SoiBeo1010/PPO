"""R0 regression test: action and reward frozen per Prompt 04c (A54-A56).

Replays 5 validation weeks (MC_val_I0_W{1..4}_K0000 and MC_val_I0_W1_K0001) across 5 policies
(greedy, greedy_m2, greedy_m3, random seed=0, lazy_m1) without predictor and checks every step's
(action, reward, R_OT, R_CL, W_kpi_min) against the pre-P05R3 fixture within 1e-9.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ot_ppo import config
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.greedy_policy import GreedyEarliestPolicy, GreedyM2Policy, GreedyM3Policy, LazyM1Policy
from ot_ppo.policies.random_policy import RandomPolicy
from ot_ppo.scenario.providers import FileScenarioProvider

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "R0_reward_trace.json"
SCENARIOS = [(1, 0), (2, 0), (3, 0), (4, 0), (1, 1)]
POLICIES = ("greedy", "greedy_m2", "greedy_m3", "random", "lazy_m1")


def _make_policy(name: str, omega_max: int):
    if name == "random":
        return RandomPolicy(seed=0)
    return {
        "greedy": GreedyEarliestPolicy,
        "greedy_m2": GreedyM2Policy,
        "greedy_m3": GreedyM3Policy,
        "lazy_m1": LazyM1Policy,
    }[name](omega_max)


def collect_traces() -> dict[str, list[list[float]]]:
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    traces: dict[str, list[list[float]]] = {}
    for w, k in SCENARIOS:
        scen = provider.get("val", "I0", w, k)
        for pname in POLICIES:
            env = WeekOREnv(loader, static, provider, seed=0, predictor=None)
            obs, _ = env.reset(options={"scenario": scen})
            pol = _make_policy(pname, env.omega_max)
            seq: list[list[float]] = []
            while not env.terminated:
                act = int(pol.select_action(obs["action_mask"]) if pname == "random" else pol.select(obs))
                obs, rew, _, _, info = env.step(act)
                seq.append([
                    act,
                    float(rew),
                    float(info["R_OT"]),
                    float(info["R_CL"]),
                    float(info["W_kpi_min"]),
                ])
            traces[f"{scen.scenario_id}__{pname}"] = seq
    return traces


def test_R0_action_and_reward_frozen(monkeypatch):
    monkeypatch.setattr(config, "REWARD_MODE", "immediate")  # P06R: fixture is the P04c reward
    assert FIXTURE.exists(), f"Missing R0 fixture: {FIXTURE}"
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    actual = collect_traces()
    assert set(actual.keys()) == set(expected.keys())
    for key, exp_seq in expected.items():
        act_seq = actual[key]
        assert len(act_seq) == len(exp_seq), f"{key}: length {len(act_seq)} != {len(exp_seq)}"
        for step_idx, (a_row, e_row) in enumerate(zip(act_seq, exp_seq)):
            assert a_row[0] == e_row[0], f"{key} step {step_idx}: action {a_row[0]} != {e_row[0]}"
            for col_idx, name in ((1, "reward"), (2, "R_OT"), (3, "R_CL"), (4, "W_kpi_min")):
                assert abs(a_row[col_idx] - e_row[col_idx]) <= 1e-9, (
                    f"{key} step {step_idx} {name}: {a_row[col_idx]} != {e_row[col_idx]}"
                )


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    data = collect_traces()
    FIXTURE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {FIXTURE} ({len(data)} traces, {sum(len(v) for v in data.values())} steps)")
