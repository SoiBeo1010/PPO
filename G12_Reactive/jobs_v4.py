"""Run from the PlanOREnv repo. Dry run by default. One independent job per name."""
from pathlib import Path
import argparse
import os
import sys

variants = {
    'S0_noGP': {'deterministic_gp': True},
    'S0': {}, 'S1': {'kickstart_keep': .5}, 'S2': {'kickstart_keep': .95},
    'S3': {'kickstart_full_gap': .025}, 'S4': {'kickstart_full_gap': .1},
    'S5': {'lr_actor': .00015}, 'S6': {'lr_actor': .0006},
    'S7': {'lr_critic': .0005}, 'S8': {'lr_critic': .002},
}
jobs = ['P0_noGP','P0','P1','P2','Alt1','Alt2',*variants]
def spec(job):
    opts=dict(kickstart=True, n_updates=150, episodes_per_update=32,eval_every=25,
              kickstart_hold=75,kickstart_end=100,kickstart_keep=.8,kickstart_full_gap=.05,
              lr_actor=.0003,lr_critic=.001)
    if job in ('Alt1','Alt2'):
        opts.update(variants['S'+job[-1]])
        return 0,opts
    if job=='P0_noGP':
        opts['deterministic_gp']=True
        return 0,opts
    if job in variants:
        opts.update(n_updates=20,episodes_per_update=8,eval_every=20,kickstart_hold=10,kickstart_end=14)
        opts.update(variants[job])
        return 0,opts
    return int(job[1]),opts

def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',nargs='+',choices=jobs)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--run',action='store_true',help='start real training')
    parser.add_argument('--resume',action='store_true',help='resume a single last checkpoint')
    parser.add_argument('--output',type=Path,default=Path('results/plan_v4'))
    parser.add_argument('--workers',type=int,default=1,help='parallel rollout/eval CPU workers')
    parser.add_argument('--open-u-cache',type=Path,default=None,help='precomputed open_u JSON cache')
    parser.add_argument('--max-hours',type=float,default=None,help='graceful stop after N hours')
    args=parser.parse_args()
    if len(set(args.jobs))!=len(args.jobs) or (args.resume and len(args.jobs)!=1):
        parser.error('Use unique jobs. Resume one job at a time.')
    root=Path.cwd()
    if not (root/'ot_ppo/env/plan_env.py').is_file():
        parser.error('Run in the repo containing ot_ppo/env/plan_env.py')
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['OMP_NUM_THREADS']='1'
    sys.path.insert(0,str(root))
    from ot_ppo.ppo.config_ppo import PPOConfig
    from ot_ppo.ppo.train import run_training
    import inspect
    for job in args.jobs:
        seed,opts=spec(job)
        folder=(args.output/job).resolve()
        params=dict(device=args.device,seed=seed,cfg=PPOConfig(**opts),out_dir=folder/'log',ckpt_dir=folder/'models',
                    ckpt_prefix=job,cli_overrides=opts,num_threads=4,
                    run_name='v9k_kickstart',resume=args.resume,workers=args.workers,
                    open_u_cache=args.open_u_cache,
                    max_wall_sec=(args.max_hours*3600.0 if args.max_hours is not None else None))
        inspect.signature(run_training).bind(**params)
        print(job,seed,args.device,opts,folder,flush=True)
        if not args.run:continue
        if not args.resume and folder.exists():
            raise FileExistsError(f'Existing run: {folder}. Use another output folder or --resume.')
        if args.resume and not (folder/'models'/f'{job}_last.pt').is_file():
            raise FileNotFoundError('Missing last checkpoint')
        run_training(**params)
if __name__=='__main__':main()
