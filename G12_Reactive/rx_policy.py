"""Frozen reference cases and the A/B/F/E decision rules."""
import math
from collections import defaultdict
import numpy as np
import torch
from sklearn.neighbors import KDTree
from sklearn.preprocessing import StandardScaler
from ot_ppo.env.plan_options import arrival_of, check_plan
from ot_ppo.env.schedule_state import CaseStatus
from ot_ppo.policies.open_plan_policy import OpenPlanPolicy
from rx_future import future, clone, seed_for

FEATURES = ['duration_h','remaining_week','until_close','load','earliest_h',
            'other_waiting','p_wait','log_plan_count']


def signature(e,p):
    return (p.m+1,p.k,p.way if p.m==2 else '',bool(e._counts_as_reserve(p.or_id,p.G)))


def translate(e,obs,sig):
    plans=e.current_plans
    fits=[i for i,p in enumerate(plans) if obs['action_mask'][i] and signature(e,p)==tuple(sig)]
    return min(fits,key=lambda i:(plans[i].G,plans[i].d_cost,i),default=None)


def describe(e,obs):
    ne=e.current_ne
    spec=int(ne.specialty)
    t=e.t_now
    start=24.*int(t//24)
    close=start+10.
    rooms={int(p.or_id) for p in e.current_plans}
    hours=0.
    for c in e.schedule.cases.values():
        if c.or_id not in rooms or c.status==CaseStatus.CANCELLED:
            continue
        a=c.start_actual_hr if c.start_actual_hr is not None else c.start_planned_hr
        b=c.end_actual_hr if c.status==CaseStatus.COMPLETED else a+c.expected_block_hr
        if c.status==CaseStatus.RUNNING:
            b=max(b,t)
        hours+=max(0.,min(b,close)-max(a,start))
    count=len({c.case_id for c in e._waiting_ne() if c is not ne and arrival_of(c)<=t})
    # The last 27 x 6 columns are the pwait block in Predictor.block.
    pw=float(obs['disruption'][-162:].reshape(27,6)[spec-1,3])
    plans=e.current_plans
    x=[float(ne.expected_block_hr),(e.t0+168.-t)/168.,max(0.,close-t)/10.,
       hours/(10*len(rooms)),float(min(p.G for p in plans)-t),count,pw,math.log1p(len(plans))]
    if not np.isfinite(x).all():
        raise ValueError('Non-finite matching feature')
    return {'group':f'{ne.case_type.value}/{spec}','x':x}


class Bank:
    def __init__(self,rows,tau=None):
        self.rows=rows
        self.tau=tau
        if not rows:
            raise ValueError('Empty reference bank')
        self.scaler=StandardScaler()
        self.z=self.scaler.fit_transform([r['x'] for r in rows])
        self._mean=np.asarray(self.scaler.mean_,dtype=np.float64)
        self._scale=np.asarray(self.scaler.scale_,dtype=np.float64)
        by=defaultdict(list)
        for i,row in enumerate(rows):
            by[row['group']].append(i)
        self.index={g:(np.array(ids),KDTree(self.z[ids])) for g,ids in by.items() if len(ids)>=5}

    def query(self,record):
        group=record['group']
        if group not in self.index:
            return None
        ids,tree=self.index[group]
        z=((np.asarray(record['x'],dtype=np.float64)-self._mean)/self._scale).reshape(1,-1)
        dist,_=tree.query(z,k=5)
        # Resolve exact ties by original bank order, even at the fifth neighbor.
        found=tree.query_radius(z,r=dist[0,-1]+1.e-10)[0]
        ordered=sorted((float(np.linalg.norm(self.z[i]-z[0])),int(i)) for i in ids[found])[:5]
        if len(ordered)!=5: raise ArithmeticError('Incomplete neighbor query')
        return float(np.mean([d for d,i in ordered])),ordered[0][1]


def rank(scores,ppo):
    totals={i:float(np.mean(row)) for i,row in scores.items()}
    if not all(len(x)==4 and np.isfinite(x).all() for x in scores.values()):
        raise ValueError('Expected four finite Q samples per action')
    best=min(totals,key=lambda i:(-totals[i],i!=ppo,i))
    wins=sum(a>b for a,b in zip(scores[best],scores[ppo]))
    final=best if totals[best]>totals[ppo] and wins>=3 else ppo
    return final,dict(q_mean=totals,raw_best=best,wins=int(wins))


def _critic_value(agent,obs):
    agent.critic.eval()
    with torch.no_grad():
        t_rows=torch.from_numpy(np.ascontiguousarray(obs['rows'],dtype=np.float32)).to(agent.device).unsqueeze(0)
        t_rv=torch.from_numpy(np.ascontiguousarray(obs['row_valid'],dtype=np.int8)).to(agent.device).unsqueeze(0)
        t_disr=torch.from_numpy(np.ascontiguousarray(obs['disruption'],dtype=np.float32)).to(agent.device).unsqueeze(0)
        return float(agent.denorm(agent.critic(t_rows,t_rv,t_disr)).item())


def evaluate_q(e,agent,choices,key):
    scores={i:[] for i in choices}
    n_choices=len(choices)
    for j in range(4):
        template=future(e,seed_for(key,j))
        for idx_c,i in enumerate(choices):
            branch=template if idx_c==n_choices-1 else clone(template,for_branch=True)
            branch._skip_terminal_obs=True
            rejected=branch.n_check_failed
            obs,reward,done,trunc,info=branch.step(i)
            if trunc or branch.n_check_failed!=rejected:
                raise RuntimeError('Invalid simulated transition')
            if not math.isclose(reward,info['R_act']+info['R_exo'],abs_tol=1e-8):
                raise ArithmeticError('Reward decomposition mismatch')
            # PPOAgent.denorm matches agent.act()[2] bit-for-bit without running the actor.
            value=0. if done else _critic_value(agent,obs)
            scores[i].append(float(reward+value))
    return scores


def choose(e,obs,agent,bank,method,key,retry=False):
    if method=='A':
        return OpenPlanPolicy().select(obs),{'reason':'open'}
    a,_,v=agent.act(obs,obs['action_mask'],deterministic=True)
    row=describe(e,obs)
    row.update(ppo=a,V=float(v),sig=signature(e,e.current_plans[a]))
    if retry or bank is None:
        return a,dict(row,reason='retry' if retry else 'ppo')
    hit=bank.query(row)
    row['tau']=bank.tau
    if hit is None:
        return a,dict(row,gate='sparse',reason='too_few')
    distance,idx=hit
    row.update(distance=distance,nearest=idx,gate='match' if distance<=bank.tau else 'no_match')
    if method=='B' or row['gate']=='match':
        return a,dict(row,reason='ppo')
    sources={'ppo':a,'open':OpenPlanPolicy().select(obs),
             'case':translate(e,obs,bank.rows[idx]['sig'])}
    plans=e.current_plans
    choices=sorted({i for i in sources.values() if i is not None and obs['action_mask'][i]})
    row.update(sources=sources,duplicates=sum(i is not None for i in sources.values())-len(choices))
    # Never score an invalid plan as though the environment accepted it.
    invalid=[i for i in choices if check_plan(e._ctx,e.current_ne,plans[i])]
    row['invalid']=invalid
    if a in invalid:
        return a,dict(row,reason='ppo_needs_recheck')
    choices=[i for i in choices if i not in invalid]
    costs={i:float(plans[i].d_cost) for i in choices}
    row['costs']=costs
    if len(choices)==1:
        return a,dict(row,reason='single')
    if method=='F':
        return min(choices,key=lambda i:(costs[i],i!=a,i)),dict(row,reason='min_cost')
    if method!='E':raise ValueError(method)
    scores=evaluate_q(e,agent,choices,key)
    choice,detail=rank(scores,a)
    return choice,dict(row,reason='lookahead',future_key=key,q=scores,**detail)
