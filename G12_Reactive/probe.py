"""Run from the PlanOREnv project root: python path/to/probe.py --workers 2"""
import os,sys,multiprocessing as mp,argparse,time
from pathlib import Path
sys.path.insert(0,os.getcwd())
def worker(i,n,sync):
 try:
  import torch
  torch.set_num_threads(4)
  from ot_ppo import config
  from ot_ppo.ppo.v9_run import load_inputs
  from ot_ppo.ppo.agent import PPOAgent
  from ot_ppo.ppo.config_ppo import PPOConfig
  from ot_ppo.inputs.static_params import StaticParams
  from ot_ppo.predict import Predictor
  from ot_ppo.scenario.providers import FileScenarioProvider
  from ot_ppo.env import plan_env as pe, plan_options as po
  from ot_ppo.ppo.kickstart import open_week_u
  from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
  clock=time.perf_counter
  loaders,ne,gp,_=load_inputs()
  st=StaticParams(verbose=False).load()
  pred=Predictor(st, ne, mode='pwait', gp_path=gp)
  provider=FileScenarioProvider(config.SCENARIO_BANK_V9_DIR).load_bank(config.SCENARIO_BANK_V9_DIR,'val')
  weeks=list(provider.iter_split('val'))
  torch.manual_seed(0)
  agent=PPOAgent(pe.F_PLAN+3,202,PPOConfig(),n_strategies=1)
  def episode(idx,warm=False):
   w=next(s for s in weeks if s.instance_id=='I'+str(idx))
   loader=loaders.for_scenario(w)
   env=pe.PlanOREnv(loader,st,provider,predictor=pred)
   oe=pe.PlanOREnv(loader,st,provider)
   torch.manual_seed(333+idx)
   obs,_=env.reset(options={'scenario':w})
   steps=0
   while not env.terminated:
    a,_,_=agent.act(obs,obs["action_mask"],deterministic=False)
    obs,*_=env.step(a)
    steps+=1
    if warm and steps==3:return
   return (steps,round(env.episode_kpis()['U_final_min'],6),round(open_week_u(oe,w,OpenPlanPolicy()),6))
  episode(0,True)
  print("ready",i,flush=True)
  for count in range(1,n+1):
   sync.wait(400)
   if i<count:
    start=clock()
    check=[episode(idx) for idx in (2,3)]
    print('workers',count,'process',i,'seconds',round(clock()-start,2),'check',check,flush=True)
   sync.wait(400)
 except BaseException:
  sync.abort()
  raise
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--workers',type=int,choices=(1,2),default=1)
 n=p.parse_args().workers
 assert Path('ot_ppo/env/plan_env.py').exists(),'Run from the PlanOREnv project root'
 os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='0')
 sync=mp.Barrier(n)
 procs=[mp.Process(target=worker,args=(i,n,sync)) for i in range(n)]
 for proc in procs:proc.start()
 for proc in procs:proc.join()
 sys.exit(int(any(proc.exitcode for proc in procs)))
