from __future__ import annotations
import argparse, concurrent.futures, json, math, time
from pathlib import Path
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/'tools/baseline')); sys.path.insert(0,str(ROOT/'tools/data_prep'))
from run_rolling_pilot import run_one

def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=4); a=p.parse_args()
 out=ROOT/'data_processed/baselines/pilot'; chain_dir=ROOT/'data_processed/er_chains/train'; log=ROOT/'results/step2_scenario_bank/v9_S1_pilot_continue.json'
 if not 1 <= a.workers <= 6: p.error('workers must be 1..6')
 if log.exists(): raise FileExistsError(f'Refusing to overwrite {log}; inspect the existing result first')
 runtime_log=log.with_suffix('.jsonl')
 tasks=[]
 for i in range(4):
  for r in range(5):
   chain=f'I{i}_R{r:02d}'; dest=out/f'{chain}_baseline_electives.csv'
   if not dest.exists(): tasks.append((f'I{i}',chain_dir/f'{chain}.csv',ROOT/f'data_raw/instances_clean/Instance{i}_clean.xlsx',dest,chain))
 print(f'pending={len(tasks)} workers={a.workers}',flush=True)
 runs=[]; started=time.perf_counter()
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
  fs={ex.submit(run_one,*t):t[-1] for t in tasks}
  for f in concurrent.futures.as_completed(fs):
   _,weekly,rt=f.result(); runs.append(rt)
   with runtime_log.open('a',encoding='utf8') as fh: fh.write(json.dumps(rt)+'\n')
   print(json.dumps(rt),flush=True)
 allruns=runs
 for i in range(4):
  for r in range(5):
   c=f'I{i}_R{r:02d}'; pth=out/f'{c}_baseline_electives.csv'
   if pth.exists() and not any(x['chain_id']==c for x in allruns):
    df=pd.read_csv(pth); loads=df.groupby('week_id').duration_hr.sum().reindex(range(1,22),fill_value=0); m=loads.loc[1:10].mean(); allruns.append({'instance_id':f'I{i}','chain_id':c,'seconds':None,'mean_hours_week1_10':float(m),'max_abs_deviation_week1_10':float((loads.loc[1:10]/m-1).abs().max()),'load_passed':bool((loads.loc[1:10]/m-1).abs().le(.1).all()),'rows':len(df)})
 rows=[]
 for i in range(4):
  g=pd.DataFrame([x for x in allruns if x['instance_id']==f'I{i}']); cv=float(g.mean_hours_week1_10.std(ddof=1)/g.mean_hours_week1_10.mean()); req=math.ceil((stats.t.ppf(.975,4)*cv/.05)**2); rows.append({'instance_id':f'I{i}','CV':cv,'R_calculated':req,'R_proposed':max(5,req)})
 result={'passed':all(x['load_passed'] for x in allruns),'state':'complete','runs':allruns,'R':rows,'R_common':max(x['R_proposed'] for x in rows),'elapsed_seconds':time.perf_counter()-started}
 log.write_text(json.dumps(result,indent=2,default=str)+'\n',encoding='utf8'); print(json.dumps(result,indent=2,default=str))
if __name__=='__main__': main()
