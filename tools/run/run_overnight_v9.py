"""Unattended local S5 -> S6 -> S7, stopping at the first failed gate."""
import argparse
import ctypes
from datetime import datetime
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/step6_ppo_training"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
LOGS = ROOT / "audit/run_logs"
STATUS = OUT / "v9_overnight_status.json"
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
           PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")


def status(stage, state, detail, **extra):
    record = dict(stage=stage, state=state, detail=detail, updated=datetime.now().isoformat(),
                  pid=os.getpid(), run=STAMP, **extra)
    temp = STATUS.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(STATUS)
    print(f"{record['updated']} {stage} {state}: {detail}", flush=True)


def progress(stage, state, detail):
    path = ROOT / "results/v9_progress.md"
    lines = path.read_text(encoding="utf8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| {stage} ") or line.startswith(f"| {stage} |"):
            name = line.split("|")[1].strip()
            lines[i] = f"| {name} | {state} | {datetime.now():%Y-%m-%d %H:%M} | {detail} | — | v9_overnight_status.json |"
            break
    else:
        raise ValueError(f"Missing progress row for {stage}")
    temp = path.with_name(f"{path.stem}_{STAMP}.tmp")
    updated = "\n".join(lines) + "\n"
    temp.write_text(updated, encoding="utf8")
    try:
        temp.replace(path)
    except PermissionError as exc:
        # The tracker can be held open by an editor, or replacement can
        # be denied even when updating its contents is permitted.
        try:
            path.write_text(updated, encoding="utf8")
        except PermissionError:
            print(f"Progress tracker locked ({exc}). Live status remains in {STATUS}. "
                  f"Snapshot saved at {temp}.", flush=True)
        else:
            print(f"Progress tracker updated in place after Windows denied replacement: {exc}", flush=True)


def launch(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a",encoding="utf8") as handle:
        return subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, env=ENV,
                                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)


def checked(args, name):
    log = LOGS/f"{name}_{STAMP}.log"
    proc = launch(args, log)
    code = proc.wait()
    if code:
        tail = log.read_text(encoding="utf8", errors="replace").splitlines()[-6:]
        raise RuntimeError(f"{name} exit={code}; {log.name}: " + " / ".join(tail))
    return log


def train_seeds(seed_logs):
    workers = {}
    try:
        for seed in range(3):
            args = ["-m","ot_ppo.ppo.train","--seed",str(seed),"--num-threads","4","--run-name","v9_main"]
            if (ROOT/f"models/ppo/v9_seed{seed}_last.pt").is_file():
                args.append("--resume")
            log = seed_logs[seed] / "train_stdout.log"
            args.extend(["--out-dir", str(log.parent)])
            workers[seed] = launch(args, log)
        while workers:
            for seed,proc in list(workers.items()):
                code = proc.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f"S6 seed {seed} exit={code}; see {seed_logs[seed] / 'train_stdout.log'}")
                del workers[seed]
            if workers:
                time.sleep(10)
    finally:
        # Only workers launched by this supervisor. Keep their last atomic checkpoint.
        for proc in workers.values():
            if proc.poll() is None:
                subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"], capture_output=True)
                proc.wait()


def references():
    from ot_ppo import config
    from ot_ppo.env.week_env import WeekOREnv
    from ot_ppo.inputs.static_params import StaticParams
    from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
    from ot_ppo.ppo.v9_run import load_inputs
    from ot_ppo.scenario.providers import FileScenarioProvider
    import numpy as np

    loaders,_,_,_ = load_inputs()
    static = StaticParams(verbose=False).load()
    bank = config.SCENARIO_BANK_V9_DIR
    provider = FileScenarioProvider(bank).load_bank(bank,"val")
    values = {}
    for policy in ("KeyRef-A1","KeyRef-A2"):
        scores = []
        for scenario in provider.iter_split("val"):
            env = WeekOREnv(loaders.for_scenario(scenario),static,provider,seed=0)
            obs,_ = env.reset(options={"scenario":scenario})
            open_policy = OpenSchedulingPolicy(env.omega_max)
            while not env.terminated:
                if policy == "KeyRef-A2":
                    action = open_policy.select(obs)
                else:
                    mask = np.flatnonzero(obs["action_mask"])
                    feasible = [int(a) for a in mask if a%3 != 2]
                    if not feasible:
                        raise ValueError("KeyRef-A1 has no m1/m2 action")
                    action = min(feasible,key=lambda a:(-obs["rows"][a//3,4],obs["rows"][a//3,0],a//3,a%3))
                obs,*_ = env.step(action)
            scores.append(env.episode_kpis()["U_final_min"])
        if len(scores)!=160 or not np.isfinite(scores).all():
            raise ValueError(f"Incomplete {policy} validation")
        values[policy]=float(np.mean(scores))
    return values


def report_training(seed_logs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    import torch
    fig, ax = plt.subplots()
    lines = ["# V9 PPO training", "", "| Seed | Best update | Best U | Last U | Last change | Train + val hours | Checkpoint SHA-256 |",
             "|---:|---:|---:|---:|---:|---:|---|"]
    for seed in range(3):
        folder = seed_logs[seed]
        tr = pd.read_csv(folder/"train_log.csv")
        val = pd.read_csv(folder/"val_log.csv")
        eps = pd.read_csv(folder/"val_episodes.csv")
        if (tr["update"].tolist() != list(range(1,151)) or val["update"].tolist() != list(range(0,151,25))
                or not np.isfinite(tr.select_dtypes("number")).all().all()
                or not np.isfinite(val.U).all() or val.U.iloc[-1] > val.U.iloc[0]
                or eps.groupby("update").scenario_id.nunique().tolist() != [160]*7):
            raise ValueError(f"Seed {seed} failed the 150-update validation gate")
        best = val.loc[val.U.idxmin()]
        path = ROOT/f"models/ppo/v9_seed{seed}_best_val.pt"
        last = torch.load(ROOT/f"models/ppo/v9_seed{seed}_last.pt",weights_only=True,map_location="cpu")
        if last["training_state"]["history"]["best_update"] != int(best["update"]):
            raise ValueError(f"Seed {seed}: best checkpoint disagrees with val")
        hours = (tr.rollout_sec.sum()+tr.update_sec.sum()+val.eval_sec.sum())/3600
        lines.append(f"| {seed} | {int(best['update'])} | {best.U:.3f} | {val.U.iloc[-1]:.3f} | {val.U.diff().iloc[-1]:+.3f} | {hours:.2f} | {hashlib.sha256(path.read_bytes()).hexdigest()} |")
        ax.plot(val.weeks_seen,val.U,marker="o",label=f"seed {seed}")
    for name,u in references().items():
        ax.axhline(u,linestyle="--",label=name)
        lines += ["",f"{name}: U = {u:.3f}"]
    ax.set(xlabel="Training weeks",ylabel="Mean validation U (min)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"v9/curves_all_seeds.png")
    plt.close(fig)
    (OUT/"v9_train_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-log-dir", action="append", nargs=2, default=[], metavar=("SEED", "PATH"),
                        help="Continue a seed with logs in an alternate folder containing its run_config.json.")
    parser.add_argument("--s7-only", action="store_true", help="Retry the full suite after S6 has completed.")
    args = parser.parse_args()
    seed_logs = {seed: OUT / f"v9/seed{seed}" for seed in range(3)}
    redirected = {}
    for seed_text, folder in args.seed_log_dir:
        if seed_text not in ("0", "1", "2") or seed_text in redirected:
            parser.error(f"Expected a unique seed 0, 1 or 2, got {seed_text!r}")
        directory = (ROOT / folder).resolve()
        if not (directory / "run_config.json").is_file():
            parser.error(f"Missing training configuration in {directory}")
        seed_logs[int(seed_text)] = directory
        redirected[seed_text] = str(directory)
    if len(set(seed_logs.values())) != len(seed_logs):
        parser.error("Each seed must have its own log directory")

    OUT.mkdir(parents=True,exist_ok=True)
    LOGS.mkdir(parents=True,exist_ok=True)
    with (OUT/"v9_overnight.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.s7_only:
            tracker = (ROOT / "results/v9_progress.md").read_text(encoding="utf8")
            if "| S6 (P6) | XONG |" not in tracker or not (OUT / "v9_train_report.md").is_file():
                parser.error("--s7-only requires a completed S6 and its training report")
        stage = "S5"
        try:
            if not args.s7_only:
                status(stage,"running","PPO smoke, E-0 and 10 updates")
                checked(["tools/run/run_v9_smoke.py"],"v9_overnight_S5")
                progress(stage,"XONG","Smoke đạt, xem v9_smoke_report.md")
                stage = "S6"
                status(stage,"running","3 seeds, 150 updates each", seed_log_dirs=redirected)
                progress(stage,"ĐANG CHẠY","3 seed PPO đang chạy")
                train_seeds(seed_logs)
                report_training(seed_logs)
                progress(stage,"XONG","Đủ 3 seed và checkpoint, xem v9_train_report.md")
            stage = "S7"
            status(stage,"running","Full pytest")
            progress(stage,"ĐANG CHẠY","Đang kiểm thử đầy đủ")
            log = checked(["-m","pytest","ot_ppo/tests","-q","-p","no:cacheprovider",
                           f"--basetemp=results/_pytest_s7_{STAMP}"],"v9_overnight_S7")
            progress(stage,"XONG",f"Full pytest đạt, {log.name}")
            status(stage,"complete",str(log))
        except Exception as exc:
            status(stage,"stopped",str(exc))
            progress(stage,"DỪNG",str(exc).replace("|","/").replace("\n"," ")[:360])
            with (ROOT/"results/v9_errors.md").open("a",encoding="utf8") as out:
                out.write(f"\n## {stage} — {datetime.now():%Y-%m-%d %H:%M}\n\n```text\n{traceback.format_exc()}```\n")
            return 1
    return 0


if __name__ == "__main__":
    sys.path.insert(0,str(ROOT))
    raise SystemExit(main())
