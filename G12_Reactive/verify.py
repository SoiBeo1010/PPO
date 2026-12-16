"""Small, reproducible I3 integration check. Never dispatches a held-out test."""
from reactive import (torch, load_inputs, StaticParams, Predictor, PPOAgent, PPOConfig, F_PLAN,
                      Path, scenarios, ReactiveEnv, play, fit_index, write_json, report, smoke, Bank, read)
import argparse
import time


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    out=ap.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter()
    loaders,ne,gp,_=load_inputs()
    static=StaticParams(verbose=False).load()
    pred=Predictor(static,ne,mode='pwait',gp_path=gp,log=False)
    torch.manual_seed(0)
    agent=PPOAgent(F_PLAN+3,202,PPOConfig(),n_strategies=1)
    smoke(agent,pred,static,loaders,out)

    def weeks(part,n):
        return [s for s in scenarios(part) if s.instance_id=='I3'][:n]

    def run(s,m,bank=None):
        e=ReactiveEnv(loaders.for_scenario(s),static,None,predictor=None if m=='A' else pred)
        w=play(e,s,m,agent,bank,20261215)
        print(m,s.scenario_id,w['stats']['attempts'],w['stats']['seconds'],flush=True)
        return w

    src=weeks('cases',3)
    print('train weeks selected',len(src),flush=True)
    refs=[r for s in src for r in run(s,'B')['log'] if r['accepted']]
    cal=[r for s in weeks('cal',1) for r in run(s,'B')['log'] if r['accepted']]
    _,raw=fit_index(refs,cal)
    write_json(out/'index_sample.json',raw)
    saved=read(out/'index_sample.json')
    bank=Bank(saved['cases'],saved['tau'])
    print('index',len(refs),'tau',bank.tau,'eligible',raw['eligible'],flush=True)
    dev=weeks('dev',1)[0]
    rows=[run(dev,m,bank) for m in 'ABFE']
    for w in rows:
        if w['stats']['method']!='A':
            assert w['stats']['gate_calls']==sum(w['stats'][k+'_n'] for k in ['sparse','match','no_match'])
    (out/'dev').mkdir()
    report(out,'dev',rows)
    write_json(out/'integration.json',dict(status='PASS',elapsed=time.perf_counter()-t,seed=0,
        untrained=True,ref_count=len(refs),n_cal=raw['eligible'],tau=bank.tau,
        dev=dev.scenario_id,methods=[x['stats']['method'] for x in rows]))
    print('integration PASS',flush=True)

if __name__=='__main__':main()
