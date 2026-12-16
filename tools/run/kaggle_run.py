"""Turnkey fast runner for Kaggle (CPU / T4 / 2x T4) and multi-core local machines.

Features:
- Automatically precomputes / reuses `open_u_train_v9k.json` (saves ~5h/seed) and parallel `open_val.csv`.
- Reuses a persistent multi-worker ProcessPoolExecutor across all training updates & validations.
- Supports `--max-hours` graceful checkpoint stop (default 11.2h on Kaggle) and `--auto-resume`
  so long jobs survive Kaggle's 12-hour session limit without losing a single update.
- Supports `--dual-gpu` to run 2 independent jobs concurrently on Kaggle's 2x T4 GPUs (splitting vCPUs).

Examples (from PPO_newest/PPO/PPO):
  # Single seed on Kaggle (4 workers, GPU for PPO updates, auto-resume, safe 11.2h budget):
  python tools/run/kaggle_run.py P0 --workers 4 --device auto --auto-resume --max-hours 11.2

  # Single seed on local multi-core PC (e.g. 8 workers -> keeps laptop cool & fast):
  python tools/run/kaggle_run.py P0 --workers 8 --device auto --auto-resume

  # Two seeds in parallel on Kaggle 2x T4 (2 workers + 1 GPU each):
  python tools/run/kaggle_run.py P0 P1 --dual-gpu --workers 4 --auto-resume --max-hours 11.2
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "G12_Reactive") not in sys.path:
    sys.path.insert(0, str(ROOT / "G12_Reactive"))


def _ensure_open_val(path: Path, workers: int) -> Path:
    if path.is_file():
        return path
    from ot_ppo import config
    from ot_ppo.env.plan_env import PlanOREnv
    from ot_ppo.inputs.static_params import StaticParams
    from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
    from ot_ppo.ppo import kickstart
    from ot_ppo.ppo.progress import ProgressBar, format_duration, suppress_noisy_warnings
    from ot_ppo.ppo.v9_run import load_inputs
    from ot_ppo.scenario.providers import FileScenarioProvider

    suppress_noisy_warnings()
    print(f"[{time.strftime('%H:%M:%S')}] Precomputing OpenHeu validation baseline -> {path} ({workers} workers)...", flush=True)
    t0 = time.perf_counter()
    bank = config.SCENARIO_BANK_V9_DIR
    provider = FileScenarioProvider(bank).load_bank(bank, "val")
    sids = [s.scenario_id for s in provider.iter_split("val")]
    pbar = ProgressBar(len(sids), prefix="[open_val    ]", unit="wk")
    rows_by_sid: dict[str, tuple[str, str, float]] = {}
    try:
        if workers <= 1:
            loader, _, _, _ = load_inputs()
            static = StaticParams(verbose=False).load()
            env = PlanOREnv(loader, static, provider, seed=0)
            pol = OpenPlanPolicy()
            for s in provider.iter_split("val"):
                env.loader = loader.for_scenario(s)
                rows_by_sid[s.scenario_id] = (s.scenario_id, s.instance_id, kickstart.open_week_u(env, s, pol))
                pbar.update(1, suffix=s.scenario_id)
        else:
            chunks = [sids[i : i + 2] for i in range(0, len(sids), 2)]
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_val_worker) as pool:
                futs = [pool.submit(_run_val_chunk, ch) for ch in chunks]
                for fut in as_completed(futs):
                    part = fut.result()
                    last_sid = ""
                    for row in part:
                        rows_by_sid[row[0]] = row
                        last_sid = row[0]
                    pbar.update(len(part), suffix=last_sid)
    finally:
        pbar.close()
    rows = [rows_by_sid[sid] for sid in sids]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario_id", "instance", "U"])
        w.writerows(rows)
    tmp.replace(path)
    print(f"[{time.strftime('%H:%M:%S')}] Saved {len(rows)} OpenHeu val weeks in {format_duration(time.perf_counter() - t0)}", flush=True)
    return path


_VAL_W: dict = {}


def _init_val_worker():
    from ot_ppo import config
    from ot_ppo.inputs.static_params import StaticParams
    from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
    from ot_ppo.ppo.v9_run import load_inputs
    from ot_ppo.scenario.providers import FileScenarioProvider

    loader, _, _, _ = load_inputs()
    static = StaticParams(verbose=False).load()
    bank = config.SCENARIO_BANK_V9_DIR
    provider = FileScenarioProvider(bank).load_bank(bank, "val")
    slots = {s.scenario_id: s for s in provider.iter_split("val")}
    _VAL_W.update(loader=loader, static=static, provider=provider, slots=slots, policy=OpenPlanPolicy())


def _run_val_chunk(sids: list[str]) -> list[tuple[str, str, float]]:
    from ot_ppo.env.plan_env import PlanOREnv
    from ot_ppo.ppo import kickstart

    env = PlanOREnv(_VAL_W["loader"], _VAL_W["static"], _VAL_W["provider"], seed=0)
    out = []
    for sid in sids:
        s = _VAL_W["slots"][sid]
        env.loader = _VAL_W["loader"].for_scenario(s)
        out.append((s.scenario_id, s.instance_id, kickstart.open_week_u(env, s, _VAL_W["policy"])))
    return out


def _run_single_job(
    job: str,
    *,
    device: str,
    workers: int,
    output: Path,
    open_u_cache: Path | None,
    auto_resume: bool,
    max_hours: float | None,
    num_threads: int,
) -> None:
    import torch
    from G12_Reactive.jobs_v4 import spec
    from ot_ppo.ppo.config_ppo import PPOConfig
    from ot_ppo.ppo.train import run_training

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    seed, opts = spec(job)
    folder = (output / job).resolve()
    last_ckpt = folder / "models" / f"{job}_last.pt"
    resume = bool(auto_resume and last_ckpt.is_file())
    if not resume and folder.exists() and (folder / "log" / "run_config.json").is_file():
        raise FileExistsError(f"Run already exists at {folder}. Pass --auto-resume or choose a fresh --output.")

    print(
        f"=== Launching {job} | seed={seed} | device={device} | workers={workers} | "
        f"resume={resume} | max_hours={max_hours} ===",
        flush=True,
    )
    run_training(
        seed=seed,
        cfg=PPOConfig(**opts),
        out_dir=folder / "log",
        ckpt_dir=folder / "models",
        ckpt_prefix=job,
        cli_overrides=opts,
        num_threads=num_threads,
        run_name="v9k_kickstart",
        resume=resume,
        device=device,
        workers=workers,
        open_u_cache=open_u_cache,
        episode_seed_mode=(workers > 1),
        max_wall_sec=(max_hours * 3600.0 if max_hours is not None else None),
    )


def main():
    from G12_Reactive.jobs_v4 import jobs as valid_jobs
    from ot_ppo.ppo.progress import suppress_noisy_warnings
    from tools.run.precompute_open_train import DEFAULT_OUT as DEFAULT_OPEN_U, compute_open_u_cache

    suppress_noisy_warnings()

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", choices=valid_jobs)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 1, 4)))
    p.add_argument("--num-threads", type=int, default=4, help="PyTorch threads in main process (update step)")
    p.add_argument("--output", type=Path, default=Path("results/plan_v4_fast"))
    p.add_argument("--open-u-cache", type=Path, default=DEFAULT_OPEN_U)
    p.add_argument("--skip-open-cache", action="store_true")
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--max-hours", type=float, default=None, help="Graceful stop & checkpoint after N hours (e.g. 11.2 on Kaggle)")
    p.add_argument("--dual-gpu", action="store_true", help="Run 2 jobs concurrently on GPU 0 and GPU 1 (splitting --workers)")
    args = p.parse_args()

    # Precompute shared caches ONCE before spawning any dual-gpu children
    open_u_path = None
    if not args.skip_open_cache:
        compute_open_u_cache(output=args.open_u_cache, workers=args.workers)
        open_u_path = args.open_u_cache

    open_val_path = args.output / "open_val.csv"
    _ensure_open_val(open_val_path, workers=args.workers)
    os.environ["G12_OPEN_REFERENCE"] = str(open_val_path.resolve())

    if args.dual_gpu and len(args.jobs) == 2:
        w_each = max(1, args.workers // 2)
        procs = []
        for gpu_idx, job in enumerate(args.jobs):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            cmd = [
                sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                job,
                "--device", args.device,
                "--workers", str(w_each),
                "--num-threads", str(max(1, args.num_threads // 2)),
                "--output", str(args.output),
                "--open-u-cache", str(args.open_u_cache),
            ]
            if args.skip_open_cache:
                cmd.append("--skip-open-cache")
            if args.auto_resume:
                cmd.append("--auto-resume")
            if args.max_hours is not None:
                cmd.extend(["--max-hours", str(args.max_hours)])
            print(f"Spawning {job} on GPU {gpu_idx} ({w_each} workers)...", flush=True)
            procs.append((job, subprocess.Popen(cmd, cwd=str(ROOT), env=env)))
        codes = {job: proc.wait() for job, proc in procs}
        print("Dual-GPU exit codes:", codes, flush=True)
        sys.exit(int(any(codes.values())))

    for job in args.jobs:
        _run_single_job(
            job,
            device=args.device,
            workers=args.workers,
            output=args.output,
            open_u_cache=open_u_path,
            auto_resume=args.auto_resume,
            max_hours=args.max_hours,
            num_threads=args.num_threads,
        )


if __name__ == "__main__":
    main()
