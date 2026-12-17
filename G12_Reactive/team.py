"""One code release per PC. From the PlanOREnv repo root run team.py --help."""
import argparse
from pathlib import Path
import subprocess,sys,os

here=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=["P0","P1","P2","Alt1","Alt2","A"])
    p.add_argument("phase",choices=["train","prepare","train-prepare","test"])
    p.add_argument("--methods",choices=["BF","BFE"],default="BFE")
    p.add_argument("--workers",type=int,default=1,help="Parallel CPU workers")
    p.add_argument("--resume",action="store_true",help="Only for a previously started training run")
    p.add_argument("--run",action="store_true",help="Default prints commands only")
    a=p.parse_args()
    if not Path("ot_ppo/env/plan_env.py").is_file():
        p.error("Run from the root that contains ot_ppo/env/plan_env.py")
    if a.job=="A" and a.phase!="test":p.error("Use A test for held-out OpenHeu")
    if a.resume and not a.phase.startswith("train"):p.error("Reactive automatically skips complete weeks")
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONHASHSEED="0",PYTHONUTF8="1")
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
    def call(script,*args):
        cmd=[sys.executable,"-B","-u",str(here/script),*map(str,args)]
        print(subprocess.list2cmdline(cmd),flush=True)
        if a.run:subprocess.run(cmd,check=True)
    out=Path('results/ReactiveG12')/a.job
    checkpoint=Path('results/plan_v4')/a.job/'models'/(a.job+'_best_val.pt')
    w_flags=["--workers",str(a.workers)] if a.workers>1 else []
    if a.job=="A":
        call('reactive.py','baseline','--out',out,*w_flags)
        return
    if a.phase.startswith("train"):
        call('jobs_v4.py',a.job,'--run',*w_flags,*(['--resume'] if a.resume else []))
    def stage(action):
        call('reactive.py',action,'--out',out,'--checkpoint',checkpoint,'--methods',a.methods,*w_flags)
    if a.phase.endswith('prepare'):
        stage('build')
        stage('dev')
    if a.phase=='test':stage('test')
if __name__=='__main__':main()
