"""Precompute OpenPlanPolicy weekly cost U for all V9 training scenarios in parallel.

Why: `train.py` with `kickstart=True` computes `open_u[scenario_id]` once per scenario on pass 1
(2,000 train weeks -> ~5 hours per seed when run serially!). Since `open_u` is completely
deterministic and independent of PPO seed / hyperparameters, computing it once and reusing
the cached JSON saves ~5 hours for EVERY seed and experiment.

Usage (from PPO_newest/PPO/PPO):
    python tools/run/precompute_open_train.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config
from ot_ppo.env.plan_env import PlanOREnv
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
from ot_ppo.ppo import kickstart
from ot_ppo.ppo.progress import ProgressBar, format_duration, suppress_noisy_warnings
from ot_ppo.ppo.v9_run import digest, load_inputs
from ot_ppo.scenario.providers import FileScenarioProvider

DEFAULT_OUT = config.DATA_PROCESSED_DIR / "open_u_train_v9k.json"

_WORKER: dict = {}


def _init_worker():
    loader, _, _, _ = load_inputs()
    static = StaticParams(verbose=False).load()
    bank = config.SCENARIO_BANK_V9_DIR
    provider = FileScenarioProvider(bank).load_bank(bank, "train")
    slots = {s.scenario_id: s for s in provider.iter_split("train")}
    _WORKER.update(loader=loader, static=static, provider=provider, slots=slots, policy=OpenPlanPolicy())


def _run_chunk(sids: list[str]) -> list[tuple[str, float]]:
    loader = _WORKER["loader"]
    static = _WORKER["static"]
    provider = _WORKER["provider"]
    slots = _WORKER["slots"]
    policy = _WORKER["policy"]
    env = PlanOREnv(loader, static, provider, seed=0)
    out = []
    for sid in sids:
        scen = slots[sid]
        env.loader = loader.for_scenario(scen)
        out.append((sid, kickstart.open_week_u(env, scen, policy)))
    return out


def compute_open_u_cache(output: Path = DEFAULT_OUT, workers: int = 4, limit: int | None = None) -> dict[str, float]:
    suppress_noisy_warnings()
    bank = config.SCENARIO_BANK_V9_DIR
    bank_meta_sha = digest(bank / "bank_meta.json")
    manifest_sha = digest(config.ROLLING_V9_MANIFEST)

    if output.is_file() and limit is None:
        existing = json.loads(output.read_text(encoding="utf-8"))
        if (
            existing.get("bank_meta_sha256") == bank_meta_sha
            and existing.get("manifest_sha256") == manifest_sha
            and len(existing.get("open_u", {})) == 2000
        ):
            print(f"Cache already valid: {output} (2000 scenarios)", flush=True)
            return {k: float(v) for k, v in existing["open_u"].items()}

    provider = FileScenarioProvider(bank).load_bank(bank, "train")
    sids = [s.scenario_id for s in provider.iter_split("train")]
    if limit is not None:
        sids = sids[:limit]

    t0 = time.perf_counter()
    open_u: dict[str, float] = {}
    n_tot = len(sids)
    print(f"[{time.strftime('%H:%M:%S')}] Precomputing OpenHeu train cache ({n_tot} weeks, {workers} workers)...", flush=True)
    pbar = ProgressBar(n_tot, prefix="[open_u train]", unit="wk")
    try:
        if workers <= 1:
            _init_worker()
            for sid in sids:
                _, val = _run_chunk([sid])[0]
                open_u[sid] = val
                pbar.update(1, suffix=sid)
        else:
            chunk_size = max(1, min(4, n_tot // (workers * 8) or 1))
            chunks = [sids[i : i + chunk_size] for i in range(0, n_tot, chunk_size)]
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
                futs = [pool.submit(_run_chunk, ch) for ch in chunks]
                for fut in as_completed(futs):
                    chunk_res = fut.result()
                    last_sid = ""
                    for sid, val in chunk_res:
                        open_u[sid] = val
                        last_sid = sid
                    pbar.update(len(chunk_res), suffix=last_sid)
    finally:
        pbar.close()

    wall = time.perf_counter() - t0
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "bank_meta_sha256": bank_meta_sha,
        "manifest_sha256": manifest_sha,
        "count": len(open_u),
        "compute_sec": wall,
        "workers": workers,
        "open_u": open_u,
    }
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(output)
    print(f"[{time.strftime('%H:%M:%S')}] Saved {len(open_u)} open_u entries to {output} in {format_duration(wall)} ({wall/max(len(open_u),1):.2f}s/wk)", flush=True)
    return open_u


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 1, 8)))
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=None, help="Only compute first N scenarios (for smoke test)")
    args = p.parse_args()
    compute_open_u_cache(output=args.output, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
