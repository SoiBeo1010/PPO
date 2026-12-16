"""G12 unattended workflow. Python 3.10+, standard library supervisor."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULE = ROOT / "G12_Reactive"
RESULTS = ROOT / "results"
ROLES = {"lenovo": "P0", "dell": "P1", "p1-backup": "P1", "lab": "P2",
         "hp": "HP", "pilot": "pilot", "gp-full": "P0_noGP"}

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

class Workflow:
    def __init__(self, args):
        self.args = args
        self.job = ROLES[args.role]
        self.root = RESULTS / "overnight" / self.job
        self.root.mkdir(parents=True, exist_ok=True)

    def status(self, state, step, **extra):
        data = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), state=state, step=step,
                    job=self.job, **extra)
        tmp = self.root / "status.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(self.root / "status.json")
        print(state, step, flush=True)

    def call(self, step, script, *args):
        self.status("RUNNING", step)
        with (self.root / "console.log").open("a", encoding="utf8") as log:
            print(time.ctime(), step, *args, file=log, flush=True)
            subprocess.run([sys.executable, "-B", "-u", str(MODULE / script), *map(str,args)],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)

    def train(self, job, device):
        work = RESULTS / "plan_v4" / job
        target = 20 if job.startswith("S") else 150
        best = work / "models" / (job+"_best_val.pt")
        last = work / "models" / (job+"_last.pt")
        val = work / "log/val_log.csv"
        def complete():
            if not (val.exists() and best.is_file() and last.is_file()): return False
            records = rows(val)
            cfg = json.loads((work / "log/run_config.json").read_text(encoding="utf8"))
            if cfg.get("device","cpu") != device: raise ValueError("Device mismatch: "+job)
            return bool(records and int(records[-1]["update"]) == target and
                        cfg["config"]["n_updates"] == target and best.stat().st_size and last.stat().st_size)
        with exclusive(RESULTS / "overnight/locks" / (job+".lock")):
            if not complete():
                flags = ["--resume"] if last.is_file() else []
                self.call("train "+job, "jobs_v4.py", job, "--device", device, "--run", *flags)
            if not complete(): raise RuntimeError("Incomplete final validation: "+job)
        return best

    def wait_test(self):
        from datetime import datetime,timezone,timedelta
        deadline=datetime(2026,12,19,9,tzinfo=timezone(timedelta(hours=7))).timestamp()
        self.status("WAIT","test window")
        while (remaining:=deadline-time.time())>0:
            time.sleep(min(60,remaining))

    def finish_test(self, root, methods):
        for part,count in (("real",2),("mc",200)):
            data = rows(root / part / "weeks.csv")
            if {r["method"] for r in data} != set(methods): raise ValueError("Unexpected methods")
            for m in methods:
                ids = [r["scenario"] for r in data if r["method"]==m]
                if len(ids)!=count or len(set(ids))!=count: raise ValueError("Incomplete "+part)

    def run(self):
        self.call("inputs", "check_install.py")
        if self.args.role in ("hp","pilot"):
            if self.args.role == "hp":
                val = RESULTS / "plan_v4/open_val.csv"
                if not val.exists(): self.call("OpenHeu validation","open_val.py","--run")
                if len({r["scenario_id"] for r in rows(val)})!=160: raise ValueError("Incomplete OpenHeu validation")
                jobs = ["S0",*(["S1","S2"] if self.args.hp_all else []),"S3","S4","S5","S6","S7","S8"]
            else:
                jobs = ["S0","S1","S2"]
            if self.args.role=="hp": jobs.insert(1,"S0_noGP")
            for job in jobs:
                self.train(job,"cpu")
                if self.args.role=="hp":
                    extra=["--with-gp","S0"] if job=="S0_noGP" else []
                    self.call("report "+job,"improvement.py","--job",job,*extra)
            if self.args.role=="hp":
                out=RESULTS/"ReactiveG12/A"
                self.wait_test()
                self.call("OpenHeu test","reactive.py","baseline","--out",out)
                self.finish_test(out,"A")
            return
        device="cuda" if self.args.role=="lab" else "cpu"
        self.call("device "+device,"preflight.py","--device",device)
        # Use the published HP baseline when available; otherwise reproduce it locally.
        baseline=RESULTS/"plan_v4/open_val.csv"
        if not baseline.exists():
            baseline=self.root/"open_val.csv"
            if not baseline.exists():
                self.call("fixed OpenHeu reference","open_val.py","--run","--output",baseline)
        os.environ["G12_OPEN_REFERENCE"]=str(baseline)
        ckpt=self.train(self.job,device)
        self.call("report "+self.job,"improvement.py","--job",self.job,"--open",baseline)
        if self.args.role=="gp-full" or (self.args.role=="lab" and not self.args.lab_eval): return
        out=RESULTS/"ReactiveG12"/self.job
        flags=["--checkpoint",ckpt,"--out",out,"--methods",self.args.methods]
        if not (out/"frozen.json").exists():
            if self.args.methods=="BFE":
                smoke=self.root/"smoke"
                self.call("leakage check","reactive.py","smoke","--out",smoke)
                if json.loads((smoke/"smoke.json").read_text())["status"]!="PASS": raise RuntimeError("Smoke failed")
            if not (out/"bank.json").exists(): self.call("case base","reactive.py","build",*flags)
            self.call("development","reactive.py","dev",*flags)
            dev=rows(out/"dev/weeks.csv")
            if len(dev)!=80*len(self.args.methods): raise ValueError("Incomplete development")
            if sum(float(r["seconds"]) for r in dev)/80 > 300:
                raise RuntimeError("Development exceeds 300 seconds/week. Review schedule before test.")
        self.wait_test()
        self.call("held-out evaluation","reactive.py","test",*flags)
        self.finish_test(out,self.args.methods)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=ROLES)
    p.add_argument("--run",action="store_true")
    p.add_argument("--hp-all",action="store_true",help="HP owns S1 and S2 as well")
    p.add_argument("--lab-eval",action="store_true",help="Also prepare and test P2 when time permits")
    p.add_argument("--methods",choices=["BF","BFE"],default="BFE")
    a=p.parse_args()
    if not a.run:
        print("Preview:",a.role,ROLES[a.role],a.methods,"HP all:",a.hp_all,"lab eval:",a.lab_eval)
        return
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONHASHSEED="0",PYTHONUTF8="1")
    w=Workflow(a)
    with exclusive(w.root/"owner.lock"):
        try: w.run()
        except Exception as exc:
            w.status("ERROR","see console.log",error=str(exc))
            raise
        w.status("DONE","verified role outputs")
if __name__=="__main__": main()
