"""Command-line runner. Start from the root of the repository containing PlanOREnv."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
if os.getcwd() not in sys.path:
    sys.path.insert(0,os.getcwd())
if str(HERE) not in sys.path:
    sys.path.insert(0,str(HERE))
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
torch.set_num_threads(4)
import numpy as np
from ot_ppo import config
from ot_ppo.ppo.v9_run import load_inputs
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.ppo.progress import LiveLogger,ProgressBar,format_duration,suppress_noisy_warnings
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.predict import Predictor
from ot_ppo.scenario.providers import FileScenarioProvider
from ot_ppo.env.plan_env import PlanOREnv,F_PLAN
from rx_future import seed_for,clone,future
from rx_policy import Bank,FEATURES,choose,rank,translate,describe,signature,evaluate_q
import argparse
import json
import csv
import hashlib
import math
import time
import copy
from dataclasses import replace
from ot_ppo.ppo.v9_run import digest
from ot_ppo.inputs.loader import MultiBaselineLoader
from ot_ppo.scenario.real_week_provider import load_real_week
from ot_ppo.env.schedule_state import CaseStatus,CaseType
from ot_ppo.env.plan_options import arrival_of
from rx_future import breakdown_rate

suppress_noisy_warnings()
BANK=config.SCENARIO_BANK_V9_DIR

def native(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v))

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,default=native,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def write_table(path,rows):
    if not rows:return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(path)

def scenarios(part):
    split={'cases':'train','cal':'val','dev':'val','mc':'test'}[part]
    provider=FileScenarioProvider(BANK).load_bank(BANK,split)
    weeks=list(provider.iter_split(split))
    if part=='cases':
        # 5 chains x 5 weeks x 4 instances; one replication per selected week.
        chosen=[]
        for i in range(4):
            for j in range(5):
                group=[s for s in weeks if s.chain_id==f'I{i}_R{j:02d}']
                rng=np.random.default_rng(100+i*5+j)
                for week in sorted(rng.choice(np.arange(1,11),size=5,replace=False)):
                    options=sorted([s for s in group if s.week_id==week],key=lambda s:s.scenario_id)
                    chosen.append(options[int(rng.integers(len(options)))])
        weeks=chosen
    elif part!='mc':
        suffix='_R00' if part=='cal' else '_R01'
        weeks=[s for s in weeks if s.chain_id.endswith(suffix)]
    required={'cases':100,'cal':80,'dev':80,'mc':200}[part]
    if len(weeks)!=required or len({s.scenario_id for s in weeks})!=required:
        raise ValueError('Unexpected split size: '+part)
    return weeks

def test_loaders():
    paths={}
    for row in read(config.ROLLING_V9_MANIFEST)['schedules']:
        if row['input']['split']=='test':
            path=config.PROJECT_ROOT/row['path']
            if digest(path)!=read(BANK/'bank_meta.json')['schedule_hashes'][row['path']]:
                raise ValueError('Changed test baseline')
            paths['test',row['instance_id'],row['chain_id']]=path
    return MultiBaselineLoader(paths)

def load_agent(checkpoint):
    raw=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if (raw.get('f_dim'),raw.get('d_dim'))!=(F_PLAN+3,202):
        raise ValueError('Wrong checkpoint: need PlanOREnv F=24 D=202')
    a=PPOAgent(F_PLAN+3,202,PPOConfig(),n_strategies=1)
    a.actor.load_state_dict(raw['actor_state_dict'])
    a.critic.load_state_dict(raw['critic_state_dict'])
    a.vn_mu=float(raw['vn_mu'])
    a.vn_sigma=float(raw['vn_sigma'])
    a.vn_init=bool(raw['vn_init'])
    return a

def summarize(log):
    gates=[x for x in log if 'gate' in x]
    no=[x for x in gates if x['gate']=='no_match']
    stats={'attempts':len(log),'gate_calls':len(gates),'no_match_n':len(no),
           'match_n':sum(x['gate']=='match' for x in gates),
           'sparse_n':sum(x['gate']=='sparse' for x in gates),
           'duplicates_n':sum(x.get('duplicates',0)>0 for x in no),
           'changed_n':sum(x['accepted'] and x['action']!=x['ppo'] for x in gates),
           'raw_override_n':sum('raw_best' in x and x['raw_best']!=x['ppo'] for x in no)}
    for group in ('match','no_match','sparse'):
        rows=[x for x in gates if x['gate']==group]
        if rows:
            stats[group+'_ms']=float(np.mean([x['select_ms'] for x in rows]))
            stats[group+'_mae']=float(np.mean([abs(x['G']-x['V']) for x in rows]))
    if log:
        stats['select_mean_ms']=float(np.mean([x['select_ms'] for x in log]))
        stats['select_max_ms']=max(x['select_ms'] for x in log)
    return stats

def play(e,s,method,agent,bank,seed):
    t0=time.perf_counter()
    obs,_=e.reset(options={'scenario':s})
    log=[]
    retry=False
    while not e.terminated:
        started=time.perf_counter()
        ne=e.current_ne
        key=seed_for(seed,s.scenario_id,len(log),ne.case_id)
        a,row=choose(e,obs,agent,bank,method,key,retry)
        if not obs['action_mask'][a]:raise ValueError('Masked selection')
        p=e.current_plans[a]
        row.update(at=e.t_now-e.t0,case=ne.case_id,decision=len(log),action=a,
                   room=p.or_id,surgeon=p.surgeon_id,G_plan=p.G,chosen=signature(e,p),
                   select_ms=1000*(time.perf_counter()-started))
        failed=e.n_check_failed
        obs,r,_,truncated,info=e.step(a)
        rejected=e.n_check_failed>failed
        retry=bool(rejected and e.current_ne is not None and e.current_ne.case_id==ne.case_id)
        if truncated or not math.isfinite(r):raise RuntimeError('Bad transition')
        row.update(reward=float(r),accepted=not rejected)
        log.append(row)
    g=0.
    for row in reversed(log):
        g+=row['reward']
        row['G']=g
    kpi=e.episode_kpis()
    u=float(kpi['U_final_min'])
    if not math.isclose(g,(e._u_initial-u)/config.REWARD_SCALE_MIN,abs_tol=1.e-6):
        raise ValueError('Weekly return is inconsistent with U')
    stats={k:v for k,v in kpi.items() if isinstance(v,(int,float,np.number)) and np.isfinite(v)}
    stats.update(scenario=s.scenario_id,instance=s.instance_id,method=method,
                 seconds=time.perf_counter()-t0,U=u,**summarize(log))
    return dict(stats=stats,log=log)

class ReactiveEnv(PlanOREnv):
    """Trace retries without changing the original scheduling rules."""
    def _handle_auto_or_forced(self, ne):
        ne.rx_retry = None
        return super()._handle_auto_or_forced(ne)

    def _wait_for_next_event(self, ne):
        ne.rx_retry = 'event'
        return super()._wait_for_next_event(ne)

    def _observation(self):
        if self.terminated and getattr(self, '_skip_terminal_obs', False):
            return None
        return super()._observation()


def split_summary(records):
    return [dict(scenario=w['stats']['scenario'],method=w['stats']['method'],**r)
            for w in records for r in w['log']]


_RX_W: dict = {}
_METHOD_PRIORITY = {'E': 0, 'F': 1, 'B': 2, 'A': 3}


def _rx_worker_init(init_cfg: dict) -> None:
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    suppress_noisy_warnings()
    torch.set_num_threads(1)

    static = StaticParams(verbose=False).load()
    loaders, ne, gp, _ = load_inputs()
    t_loaders = test_loaders() if init_cfg.get('need_test_loaders') else None
    pred = Predictor(static, ne, mode='pwait', gp_path=gp, log=False) if init_cfg.get('need_pred') else None
    ckpt = init_cfg.get('checkpoint')
    agent = load_agent(Path(ckpt)) if ckpt else None
    bank = None
    if init_cfg.get('bank_path'):
        idx = read(Path(init_cfg['bank_path']))
        bank = Bank(idx['cases'], idx['tau'])
    elif init_cfg.get('bank_payload') is not None:
        rows_b, tau_b = init_cfg['bank_payload']
        bank = Bank(rows_b, tau_b)
    _RX_W.clear()
    _RX_W.update(
        static=static, loaders=loaders, test_loaders=t_loaders,
        pred=pred, agent=agent, bank=bank, split_map={},
    )


def _rx_get_scenario(part: str, scenario_id: str):
    split = {'cases': 'train', 'cal': 'val', 'dev': 'val', 'mc': 'test'}[part]
    by_id = _RX_W['split_map'].get(split)
    if by_id is None:
        provider = FileScenarioProvider(BANK).load_bank(BANK, split)
        by_id = {s.scenario_id: s for s in provider.iter_split(split)}
        _RX_W['split_map'][split] = by_id
    return by_id[scenario_id]


def _rx_worker_run(task: tuple) -> tuple:
    task_idx, part, m, scen_id, out_path_str, seed = task
    if part == 'real':
        loader, w = load_real_week(config.DATA_PROCESSED_DIR / 'benchmark', scen_id)
    else:
        w = _rx_get_scenario(part, scen_id)
        loaders_obj = _RX_W['test_loaders'] if part == 'mc' else _RX_W['loaders']
        loader = loaders_obj.for_scenario(w)
    env = ReactiveEnv(loader, _RX_W['static'], None, predictor=None if m == 'A' else _RX_W['pred'])
    result = play(env, w, m, _RX_W['agent'], _RX_W['bank'], seed)
    write_json(Path(out_path_str), result)
    return task_idx, w.scenario_id, m, result


def _make_worker_init_cfg(methods, out, bank, checkpoint, need_test_loaders):
    need_pred = any(m != 'A' for m in methods)
    bank_path = None
    bank_payload = None
    if bank is not None:
        bp = out / 'bank.json'
        if bp.is_file():
            bank_path = str(bp)
        else:
            bank_payload = (bank.rows, bank.tau)
    return dict(
        need_test_loaders=bool(need_test_loaders),
        need_pred=need_pred,
        checkpoint=str(checkpoint) if (checkpoint is not None and need_pred) else None,
        bank_path=bank_path,
        bank_payload=bank_payload,
    )


def collect(agent,pred,static,loaders,part,out,bank,methods,seed,limit=None,*,workers=1,checkpoint=None,pool=None,live=None):
    workers=max(1,int(workers))
    t_part0=time.perf_counter()
    if part=='real':
        real_ids=('I4','I5')
        pairs=[load_real_week(config.DATA_PROCESSED_DIR/'benchmark',i) for i in real_ids]
    else:
        weeks=scenarios(part)
        if part=='mc':loaders=test_loaders()
        pairs=[(loaders.for_scenario(w),w) for w in weeks]
        real_ids=None

    sliced=pairs[:limit]
    total=len(sliced)*len(methods)
    records_by_idx=[None]*total
    pending=[]
    method_done={m:0 for m in methods}
    idx=0
    for pair_i,(loader,w) in enumerate(sliced):
        for m in methods:
            path=out/part/m/(w.scenario_id+'.json')
            if path.exists():
                records_by_idx[idx]=read(path)
                method_done[m]+=1
            else:
                scen_payload=real_ids[pair_i] if part=='real' else w.scenario_id
                pending.append((idx,pair_i+1,loader,w,m,scen_payload,path))
            idx+=1

    done_cached=total-len(pending)
    if live is not None:
        live.emit(f"[{part}] Starting {len(pending)} pending / {total} total runs ({done_cached} cached, methods={methods}, workers={workers})")
        live.status({
            'state':'RUNNING','part':part,'methods':methods,
            'done':done_cached,'total':total,'cached':done_cached,
            'pct_done':round(100.0*done_cached/max(1,total),2),
            'method_done':dict(method_done),'elapsed_sec':0.0,'eta_sec':None,'eta_human':'--',
        })

    if not pending:
        if live is not None:
            live.emit(f"[{part}] All {total} runs already cached (0.0s)")
        return records_by_idx

    done_count=done_cached
    newly_done=0
    next_log_pct=10
    while next_log_pct<=int(100*done_cached/max(1,total)):
        next_log_pct+=10

    def _on_done(sid,m,result,t_work0):
        nonlocal done_count,newly_done,next_log_pct
        done_count+=1
        newly_done+=1
        method_done[m]=method_done.get(m,0)+1
        work_sec=time.perf_counter()-t_work0
        rem=total-done_count
        eta_sec=(rem*work_sec/newly_done) if newly_done>0 else None
        pct=100.0*done_count/max(1,total)
        u_val=float(result['stats']['U'])
        sec_val=float(result['stats']['seconds'])
        if live is not None:
            live.status({
                'state':'RUNNING','part':part,'methods':methods,
                'done':done_count,'total':total,'cached':done_cached,
                'pct_done':round(pct,2),'method_done':dict(method_done),
                'last_scenario':sid,'last_method':m,
                'last_u':round(u_val,2),'last_sec':round(sec_val,2),
                'elapsed_sec':round(time.perf_counter()-t_part0,1),
                'eta_sec':round(eta_sec,1) if eta_sec is not None else None,
                'eta_human':format_duration(eta_sec),
            },min_interval_sec=0.0 if done_count>=total else 1.0)
            if pct>=next_log_pct or done_count>=total:
                while next_log_pct<=pct:
                    next_log_pct+=10
                live.emit(
                    f"[{part}] {done_count}/{total} ({pct:5.1f}%) | elapsed={format_duration(time.perf_counter()-t_part0)} "
                    f"| ETA={format_duration(eta_sec)} | last={m} {sid} U={u_val:.1f} ({sec_val:.1f}s)",
                    also_stdout=False,
                )

    if workers<=1 or len(pending)<=1:
        pbar=ProgressBar(total,prefix=f'[{part:<5} {methods:<4}]',unit='run')
        if done_cached:
            pbar.set(done_cached,suffix='cached')
        t_work0=time.perf_counter()
        try:
            for task_idx,n,loader,w,m,_,path in pending:
                env=ReactiveEnv(loader,static,None,predictor=None if m=='A' else pred)
                result=play(env,w,m,agent,bank,seed)
                write_json(path,result)
                records_by_idx[task_idx]=result
                _on_done(w.scenario_id,m,result,t_work0)
                pbar.update(1,suffix=f"{m} {w.scenario_id} U={result['stats']['U']:.0f} ({result['stats']['seconds']:.1f}s)")
        finally:
            pbar.close()
        if live is not None:
            live.emit(f"[{part}] Finished {total}/{total} runs in {format_duration(time.perf_counter()-t_part0)}")
        return records_by_idx

    # Sort pending tasks so heaviest methods (E -> F -> B -> A) start first for better tail balance.
    ordered_pending=sorted(pending,key=lambda item:(_METHOD_PRIORITY.get(item[4],9),item[0]))
    worker_tasks=[(t[0],part,t[4],t[5],str(t[6]),seed) for t in ordered_pending]

    own_pool=pool is None
    if own_pool:
        n_proc=min(workers,len(worker_tasks))
        msg=f"[ReactivePool] Starting {n_proc} workers for {part} ({len(worker_tasks)} tasks)..."
        if live is not None:
            live.emit(msg)
        else:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}",flush=True)
        init_cfg=_make_worker_init_cfg(methods,out,bank,checkpoint,need_test_loaders=(part=='mc'))
        pool=ProcessPoolExecutor(max_workers=n_proc,initializer=_rx_worker_init,initargs=(init_cfg,))

    pbar=ProgressBar(total,prefix=f'[{part:<5} {methods:<4}]',unit='run')
    if done_cached:
        pbar.set(done_cached,suffix='cached')
    t_work0=time.perf_counter()
    try:
        futs=[pool.submit(_rx_worker_run,wt) for wt in worker_tasks]
        for fut in as_completed(futs):
            task_idx,sid,m,result=fut.result()
            records_by_idx[task_idx]=result
            _on_done(sid,m,result,t_work0)
            pbar.update(1,suffix=f"{m} {sid} U={result['stats']['U']:.0f} ({result['stats']['seconds']:.1f}s)")
    finally:
        pbar.close()
        if own_pool:
            pool.shutdown(wait=True)
    if live is not None:
        live.emit(f"[{part}] Finished {total}/{total} runs in {format_duration(time.perf_counter()-t_part0)}")
    return records_by_idx


def fit_index(rows,cal):
    bank=Bank(rows)
    dist=sorted(hit[0] for r in cal if (hit:=bank.query(r)) is not None)
    if not dist:
        raise ValueError('No eligible calibration distances')
    bank.tau=dist[math.ceil(.95*len(dist))-1]
    return bank,dict(cases=rows,tau=bank.tau,eligible=len(dist),cal_total=len(cal),
                     mean=bank.scaler.mean_.tolist(),scale=bank.scaler.scale_.tolist(),
                     features=FEATURES)


def prepare(agent,pred,static,loaders,out,seed,*,workers=1,checkpoint=None,live=None):
    data={}
    workers=max(1,int(workers))
    pool=None
    if workers>1:
        # Check if any work remains across cases + cal before spawning a shared pool.
        need_any=any(not (out/part/'B'/(w.scenario_id+'.json')).exists()
                     for part in ('cases','cal') for w in scenarios(part))
        if need_any:
            msg=f"[ReactivePool] Starting {workers} workers for build (cases+cal)..."
            if live is not None:
                live.emit(msg)
            else:
                print(f"[{time.strftime('%H:%M:%S')}] {msg}",flush=True)
            init_cfg=_make_worker_init_cfg('B',out,None,checkpoint,need_test_loaders=False)
            pool=ProcessPoolExecutor(max_workers=workers,initializer=_rx_worker_init,initargs=(init_cfg,))
    try:
        for part in ('cases','cal'):
            weeks=collect(agent,pred,static,loaders,part,out,None,'B',seed,workers=workers,checkpoint=checkpoint,pool=pool,live=live)
            data[part]=[dict(group=r['group'],x=r['x'],sig=r['sig'],scenario=w['stats']['scenario'],
                             decision=r['decision']) for w in weeks for r in w['log'] if r['accepted']]
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    bank,artifact=fit_index(data['cases'],data['cal'])
    write_json(out/'bank.json',artifact)
    summary_msg=f"Bank {len(bank.rows)} cases | threshold tau={bank.tau:.6f} | eligible={artifact['eligible']}/{artifact['cal_total']}"
    if live is not None:
        live.emit(summary_msg)
    else:
        print('Bank',len(bank.rows),'threshold',bank.tau,'eligible',artifact['eligible'],flush=True)
    return bank


def report(out,part,records,live=None):
    stats=[r['stats'] for r in records]
    write_table(out/part/'weeks.csv',stats)
    flat=[]
    for row in split_summary(records):
        flat.append({k:json.dumps(v,default=native) if isinstance(v,(list,tuple,dict)) else v for k,v in row.items()})
    write_table(out/part/'decisions.csv',flat)
    paired=[]
    for sid in sorted({r['scenario'] for r in stats}):
        by={r['method']:r['U'] for r in stats if r['scenario']==sid}
        paired.append(dict(scenario=sid,**by,**{a+'_minus_'+b:by[a]-by[b]
                      for a,b in [('A','B'),('F','B'),('E','B'),('E','F')] if a in by and b in by}))
    write_table(out/part/'paired.csv',paired)
    metrics=[]
    for m in sorted({r['method'] for r in stats}):
        group=[s for s in stats if s['method']==m]
        metrics.append(dict(method=m,weeks=len(group),mean_U=float(np.mean([s['U'] for s in group])),
                      **summarize([r for w in records if w['stats']['method']==m for r in w['log']])))
    write_table(out/part/'summary.csv',metrics)
    parts_str=', '.join(
        f"{s['method']}: U={s['mean_U']:.1f} (no_match={s['no_match_n']}/{s['gate_calls']}, chg={s['changed_n']})"
        if s['gate_calls'] else f"{s['method']}: U={s['mean_U']:.1f}"
        for s in metrics
    )
    if live is not None:
        live.emit(f"[{part} SUMMARY] {parts_str} | saved {out / part / 'summary.csv'}")
    else:
        print(part,[(s['method'],round(s['mean_U'],3)) for s in metrics],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['smoke','build','dev','test','baseline'])
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--out',type=Path,required=True,help='One local output directory per seed')
    p.add_argument('--methods',choices=['BF','BFE','ABF','ABFE'],default='BFE')
    p.add_argument('--seed',type=int,default=20261215,help='Common lookahead seed')
    p.add_argument('--limit',type=int,help='First development weeks only, for pilot')
    p.add_argument('--workers',type=int,default=1,help='Parallel CPU workers for week evaluation (bit-exact)')
    args=p.parse_args()
    workers=max(1,int(args.workers))
    if args.limit is not None and (args.stage!='dev' or not 1<=args.limit<=80):
        p.error('limit is only for development, 1 to 80')
    if args.stage not in ('smoke','baseline') and not args.checkpoint:
        p.error('Supply --checkpoint for build, dev or test')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    loaders,ne,gp,prov=load_inputs()
    static=StaticParams(verbose=False).load()
    checkpoint=args.checkpoint
    mode='smoke' if args.stage=='smoke' else ('baseline' if args.stage=='baseline' else 'trained')
    meta=dict(mode=mode,scenario_seed=args.seed,checkpoint=digest(checkpoint) if checkpoint else None,
              model_code=prov['code_hash'],inputs=prov['files_sha256'],
              scripts={s:digest(HERE/s) for s in ['reactive.py','rx_future.py','rx_policy.py']},
              breakdown_p=breakdown_rate(),torch=str(torch.__version__),numpy=np.__version__)
    runfile=out/'run.json'
    if runfile.exists():
        if read(runfile)!=meta:raise ValueError('Different run, checkpoint, inputs or code. Use a new --out.')
    elif any(out.iterdir()):raise ValueError('Non-empty directory without metadata')
    else:write_json(runfile,meta)

    t_stage0=time.perf_counter()
    methods_eff='A' if mode=='baseline' else args.methods
    live=LiveLogger(out,meta=dict(
        stage=args.stage,mode=mode,methods=methods_eff,workers=workers,
        seed=args.seed,checkpoint=str(checkpoint) if checkpoint else None,out_dir=str(out),
    ))
    live.emit(
        f"=== G12_REACTIVE START: stage={args.stage} | methods={methods_eff} | workers={workers} | out={out} ==="
    )
    live.emit(f"Logs: progress={live.log_path} | status={live.status_path}")
    live.status({'state':'INITIALIZING','part':args.stage,'done':0,'total':0,'pct_done':0.0,'elapsed_sec':0.0})

    try:
        bank=None
        pred=agent=None
        if mode!='baseline':
            pred=Predictor(static,ne,mode='pwait',gp_path=gp,log=False)
            if pred.row_extra!=3:raise ValueError('Requires row-plan features')
            if checkpoint:agent=load_agent(checkpoint)
            else:
                torch.manual_seed(0)
                agent=PPOAgent(F_PLAN+3,202,PPOConfig(),n_strategies=1)
        if mode=='smoke':
            smoke(agent,pred,static,loaders,out)
            live.emit(f"=== G12_REACTIVE DONE: stage=smoke | total={format_duration(time.perf_counter()-t_stage0)} ===")
            live.status({'state':'DONE','part':'smoke','pct_done':100.0,'elapsed_sec':round(time.perf_counter()-t_stage0,1)})
            return
        lock=out/'frozen.json'
        if mode=='trained':
            if args.stage=='build':
                if lock.exists():raise ValueError('Already frozen')
                prepare(agent,pred,static,loaders,out,args.seed,workers=workers,checkpoint=checkpoint,live=live)
                live.emit(f"=== G12_REACTIVE DONE: stage=build | total={format_duration(time.perf_counter()-t_stage0)} ===")
                live.status({'state':'DONE','part':'build','pct_done':100.0,'elapsed_sec':round(time.perf_counter()-t_stage0,1)})
                return
            index=read(out/'bank.json')
            bank=Bank(index['cases'],index['tau'])
            if not np.array_equal(bank.scaler.scale_,index['scale']):raise ValueError('Scaler mismatch')
        if args.stage=='dev':
            if lock.exists():raise ValueError('Already frozen')
            rows=collect(agent,pred,static,loaders,'dev',out,bank,args.methods,args.seed,args.limit,
                         workers=workers,checkpoint=checkpoint,live=live)
            report(out,'dev',rows,live=live)
            live.emit(f"=== G12_REACTIVE DONE: stage=dev | total={format_duration(time.perf_counter()-t_stage0)} ===")
            live.status({'state':'DONE','part':'dev','pct_done':100.0,'elapsed_sec':round(time.perf_counter()-t_stage0,1)})
            return
        methods='A' if mode=='baseline' else args.methods
        if mode=='trained':
            for m in methods:
                if m!='A' and len(list((out/'dev'/m).glob('*.json')))!=80:
                    raise ValueError('Complete dev before test: '+m)
        frozen=dict(methods=methods,bank=digest(out/'bank.json') if bank else None,
                    real={f.name:digest(f) for f in (config.DATA_PROCESSED_DIR/'benchmark').glob('I[45]_week1_*')})
        if lock.exists() and read(lock)!=frozen: raise ValueError('Frozen configuration differs')
        if not lock.exists():write_json(lock,frozen)
        pool=None
        if workers>1:
            live.emit(f"[ReactivePool] Starting {workers} workers for {args.stage} (real+mc, methods={methods})...")
            init_cfg=_make_worker_init_cfg(methods,out,bank,checkpoint,need_test_loaders=True)
            pool=ProcessPoolExecutor(max_workers=workers,initializer=_rx_worker_init,initargs=(init_cfg,))
        try:
            for part in ('real','mc'):
                rows=collect(agent,pred,static,loaders,part,out,bank,methods,args.seed,
                             workers=workers,checkpoint=checkpoint,pool=pool,live=live)
                report(out,part,rows,live=live)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        live.emit(f"=== G12_REACTIVE DONE: stage={args.stage} | total={format_duration(time.perf_counter()-t_stage0)} ===")
        live.status({'state':'DONE','part':args.stage,'pct_done':100.0,'elapsed_sec':round(time.perf_counter()-t_stage0,1)})
    except Exception as exc:
        live.emit(f"[ERROR] G12_Reactive aborted at stage={args.stage}: {type(exc).__name__}: {exc}")
        live.status({'state':'ERROR','error':f"{type(exc).__name__}: {exc}",'elapsed_sec':round(time.perf_counter()-t_stage0,1)})
        raise

def smoke(agent,pred,static,loaders,out):
    """Exercise all branches without consuming any held-out weeks or publishing KPIs."""
    from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
    from rx_future import sample_block
    import tempfile
    if not __debug__:raise RuntimeError('Do not use python -O for smoke')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path=Path(tmp)/'agent.pt'
        agent.save(path)
        agent=load_agent(path)
    cal,dev=scenarios('cal'),scenarios('dev')
    assert not ({w.chain_id for w in cal}&{w.chain_id for w in dev})
    s=next(w for w in cal if w.instance_id=='I3')
    e=ReactiveEnv(loaders.for_scenario(s),static,None,predictor=pred)
    base=play(e,s,'B',agent,None,0)
    print('B week',len(base['log']),flush=True)
    refs=[r for r in base['log'] if r['accepted']]
    # Artificial tie fixtures, only for testing the two sides of the gate.
    f=ReactiveEnv(loaders.for_scenario(s),static,None,predictor=pred)
    obs,_=f.reset(options={'scenario':s})
    a,row=choose(f,obs,agent,None,'B',9)
    assert a==base['log'][0]['action']
    assert choose(f,obs,None,None,'A',9)[0]==OpenPlanPolicy().select(obs)
    assert choose(f,obs,agent,Bank([row]*4,0),'E',9)[1]['gate']=='sparse'
    bank,meta=fit_index([row]*5,[row]*19+[dict(row,x=[z+1 for z in row['x']])])
    assert bank.tau==0 and meta['eligible']==20
    assert choose(f,obs,agent,bank,'E',9)[1]['gate']=='match'
    # Seek an actual in-progress case and a second distinct plan.
    while not f.terminated:
        a,row=choose(f,obs,agent,None,'B',9)
        other=next((signature(f,p) for p in f.current_plans if translate(f,obs,signature(f,p))!=a),None)
        if other and f.des.running:break
        obs,*_=f.step(a)
    assert not f.terminated and other
    row['sig']=other
    row['x'][0]+=1
    bank=Bank([row]*5,0)
    fa,fr=choose(f,obs,agent,bank,'F',9)
    assert len(fr['costs'])>=2 and fr['costs'][fa]==min(fr['costs'].values())
    print('testing E at',f.t_now,'candidates',len(fr['costs']),flush=True)
    def state(e):
        return repr((e.t_now,e.schedule.cases,e.des.heap,e.pending_queue,e.scenario,
                     e.current_ne,e.current_plans,e.n_decisions,e.predictor.last_timing_ms))
    original=state(f)
    t=time.perf_counter()
    ea,er=choose(f,obs,agent,bank,'E',9)
    elapsed=time.perf_counter()-t
    assert original==state(f) and er['reason']=='lookahead'
    alt=clone(f)
    alt.pending_queue=[c for c in alt.pending_queue if arrival_of(c)<=alt.t_now or
                       c.case_type==CaseType.BREAKDOWN_NE]
    alt.scenario=replace(alt.scenario,ne_events=(),elective_actual_block_hr={},
                        breakdowns=tuple(alt.scenario.public_breakdowns_until(alt.t_now))+
                                   ((int(alt.t_now//24)+1,9),))
    alt.current_ne.actual_block_hr+=30.
    for c in list(alt.schedule.cases.values())+alt.pending_queue:
        if c.status in (CaseStatus.PENDING,CaseStatus.RUNNING): c.actual_block_hr+=22.
        if c.status==CaseStatus.RUNNING:c.end_actual_hr+=22.
    alt.des.heap=[(x+22 if k==0 else x,k,cid) for x,k,cid in alt.des.heap]
    altobs=alt._observation()
    assert all(np.array_equal(obs[k],altobs[k]) for k in obs)
    assert choose(alt,altobs,agent,bank,'F',9)[1]['costs']==fr['costs']
    q=evaluate_q(alt,agent,list(reversed(list(fr['costs']))),9)
    assert q==er['q'] and rank(q,a)[0]==ea and state(f)==original
    assert rank({0:[0]*4,1:[5,5,3,2]},0)[0]==1
    assert rank({0:[0]*4,1:[30,-5,-5,-5]},0)[0]==0
    assert rank({0:[-1,1,0,0],1:[0]*4},1)[0]==1
    # A terminal branch and retry fallback must not bootstrap or open another search.
    assert choose(f,obs,agent,bank,'E',9,retry=True)[0]==a
    assert all(c.end_actual_hr>f.t_now for c in future(f,42).des.running.values())
    print('Q repeat and hidden-future perturbation PASS',elapsed,flush=True)
    # Replay PPO on the same week with B diagnostics and confirm identical behavior.
    replay=play(e,s,'B',agent,bank,0)
    assert replay['stats']['U']==base['stats']['U']
    assert [r['action'] for r in replay['log']]==[r['action'] for r in base['log']]
    result=dict(status='PASS',scope='engineering only, forced kNN fixtures, no performance claim',
                scenario=s.scenario_id,week_decisions=len(base['log']),candidates=len(q),
                E_seconds=elapsed,chosen=ea,ppo=a,quality_test=False)
    write_json(out/'smoke.json',result)
    print(result)

if __name__=='__main__':main()
