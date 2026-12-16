"""Random draws shared by the simulator and the offline bank builder."""
import hashlib
import re

import numpy as np

from ot_ppo import config
from ot_ppo.inputs.loader import ElectiveCase


def _case_num(case_id: str) -> int:
    match = re.fullmatch(r"WAIT_(\d+)", str(case_id))
    if match:
        return int(match.group(1))
    return 1_000_000 + int.from_bytes(hashlib.sha256(str(case_id).encode()).digest()[:8], "big")


def elective_actual_block_hr(scenario_key, case: ElectiveCase, *, chain_idx: int | None = None) -> float:
    """Reproduce one elective actual block time using its private per-case seed."""
    if isinstance(scenario_key, dict):
        scenario_key = tuple(scenario_key[key] for key in ("split", "instance_id", "week_id", "k"))
    if not isinstance(scenario_key, (tuple, list)) or len(scenario_key) != 4:
        raise ValueError("scenario_key must contain split, instance_id, week_id, k")
    split, instance_id, week_id, k = scenario_key
    instances = sorted(config.TRAIN_INSTANCES) if chain_idx is None else [f"I{i}" for i in range(6)]
    if str(instance_id) not in instances:
        raise KeyError(f"Unknown instance: {instance_id}")
    ss = np.random.SeedSequence([
        config.BANK_SEED, config.SPLIT_IDS[str(split)], instances.index(str(instance_id)),
        *([] if chain_idx is None else [chain_idx]), int(week_id), int(k), 2, _case_num(case.case_id),
    ])
    surgical = float(np.random.default_rng(ss).lognormal(mean=case.mu, sigma=case.sigma))
    return round(float(case.setup_hr + surgical + case.cleanup_hr), 10)


BREAKDOWN_EXCLUSIONS = ((9, 21), (20, 21))


def draw_closed_ors(rng, p: float) -> list[int]:
    """Draw 21 ORs, then resolve conflicts using the same RNG stream."""
    chosen = set(np.flatnonzero(rng.random(21) < p) + 1)
    while conflicts := [pair for pair in BREAKDOWN_EXCLUSIONS if set(pair) <= chosen]:
        pair = conflicts[int(rng.integers(len(conflicts)))]
        chosen.remove(pair[int(rng.integers(2))])
    return sorted(int(room) for room in chosen)
