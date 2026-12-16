"""Run/resume the S5 smoke on Windows and summarize the ten updates."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/step6_ppo_training"


def peak_mib(process):
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak", ctypes.c_size_t), ("working", ctypes.c_size_t),
                    ("other", ctypes.c_size_t*6)]
    counts = Counters()
    counts.cb = ctypes.sizeof(counts)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(process._handle)),
                                                  ctypes.byref(counts), counts.cb)
    return counts.peak / 2**20 if ok else 0.


def main():
    folder = RESULTS / "v9_smoke/seed0"
    checkpoint = ROOT / "models/ppo/v9_smoke_seed0_last.pt"
    command = [sys.executable, "-u", "-m", "ot_ppo.ppo.train", "--run-name", "v9_smoke",
               "--seed", "0", "--n-updates", "10", "--eval-every", "5", "--num-threads", "4"]
    if checkpoint.is_file():
        command.append("--resume")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = ROOT / f"audit/run_logs/v9_S5_smoke_{stamp}.log"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    print(f"Log: {log_path}", flush=True)
    with log_path.open("x", encoding="utf8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        peak = peak_mib(process)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            peak = max(peak, peak_mib(process))
        code = process.wait()
        if code:
            print(f"S5_SMOKE_EXIT_CODE={code}", flush=True)
            return code
    tr = pd.read_csv(folder/"train_log.csv")
    val = pd.read_csv(folder/"val_log.csv")
    episodes = pd.read_csv(folder/"val_episodes.csv")
    step_counts = pd.DataFrame([json.loads(x) for x in tr.steps_by_instance])
    if (tr["update"].tolist() != list(range(1,11)) or val["update"].tolist() != [0,5,10]
            or episodes.groupby("update").scenario_id.nunique().tolist() != [160]*3):
        raise RuntimeError("Incomplete smoke logs")
    failed = []
    if (tr.first_epoch_kl > .03).all():
        failed.append("First-epoch KL exceeded target in every update")
    if not step_counts.sum().gt(0).all():
        failed.append("An instance had no decisions")
    secs = 150 * (tr.rollout_sec.mean()+tr.update_sec.mean()) + 7*val.eval_sec.mean()
    report = RESULTS / "v9_smoke_report.md"
    if report.exists():
        report = RESULTS / f"v9_smoke_report_{stamp}.md"
    lines = ["# S5 PPO smoke", "", "DỪNG" if failed else "ĐẠT", "",
             f"- Rollout TB {tr.rollout_sec.mean():.2f} s, cập nhật {tr.update_sec.mean():.2f} s, val {val.eval_sec.mean():.2f} s.",
             f"- Quyết định/tuần theo instance: {(step_counts.mean()/8).to_dict()}.",
             f"- Peak working set của tiến trình hiện tại: {peak:.1f} MiB.",
             f"- Ước lượng một seed {secs/3600:.2f} giờ, ba seed tuần tự {3*secs/3600:.2f} giờ. Ba seed song song lý tưởng {secs/3600:.2f} giờ, chưa đo cạnh tranh CPU.",
             f"- U val qua các lần đánh giá: {val.U.tolist()}. Nửa CI tương đối lần 0: {val.U_ci_half.iloc[0]/abs(val.U.iloc[0]):.2%}.",
             *failed]
    report.write_text("\n".join(lines)+"\n",encoding="utf8")
    print(f"Report: {report}\nS5_SMOKE_EXIT_CODE={int(bool(failed))}",flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
