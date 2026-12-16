"""Generate OpenHeu comparator on val only. Default: smoke on one week, no files."""
import argparse,csv,os,sys,statistics
from pathlib import Path
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',action='store_true')
    ap.add_argument("--output",type=Path,default=Path("results/plan_v4/open_val.csv"))
    args=ap.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    from ot_ppo.ppo.v9_run import load_inputs
    from ot_ppo.env.plan_env import PlanOREnv
    from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
    from ot_ppo.ppo.kickstart import open_week_u
    from ot_ppo.inputs.static_params import StaticParams
    from ot_ppo.scenario.providers import FileScenarioProvider
    from ot_ppo.config import SCENARIO_BANK_V9_DIR as bank
    loader,_,_,_=load_inputs()
    static=StaticParams(verbose=False).load()
    provider=FileScenarioProvider(bank).load_bank(bank,'val')
    weeks=list(provider.iter_split('val'))
    if len(weeks)!=160 or len(set(w.scenario_id for w in weeks))!=160:
        raise ValueError('Expected 160 distinct validation weeks.')
    dest=args.output
    if args.run:
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists(): raise FileExistsError(dest)
    else: weeks=weeks[:1]
    rows=[]
    for w in weeks:
        env=PlanOREnv(loader.for_scenario(w),static,provider,seed=0)
        cost=open_week_u(env,w,OpenPlanPolicy())
        rows.append((w.scenario_id,w.instance_id,cost))
        if len(rows)%10==0: print(len(rows),flush=True)
    if args.run:
        with dest.open('x',encoding='utf8',newline='') as stream:
            wr=csv.writer(stream)
            wr.writerow(['scenario_id','instance','U'])
            wr.writerows(rows)
    print(len(rows),'weeks, U_Open',statistics.mean(row[2] for row in rows))
if __name__=='__main__':main()
