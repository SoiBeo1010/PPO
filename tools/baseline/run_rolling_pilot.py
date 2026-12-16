"""P1 D3 pilot: unchanged Algorithm 1 / freeze_fill, isolated output paths.

Use the existing wait-list cleaner, Rolling.start/advance and electives_frame.
Each run closes exactly 20 weeks and exports locked weeks plus announced week
21, as A62. Only the instance_id output field is parameterized here; no planner
or scheduling rule is modified. A failed load check immediately stops the pilot.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/baseline'))
sys.path.insert(0, str(ROOT / 'tools/data_prep'))
import Data_Cleaning as cleaning
import rolling_replan as rr
import build_baseline_input as builder

OUT = ROOT / 'data_processed/baselines/pilot'
RESULTS = ROOT / 'results/step2_scenario_bank'


def run_one(instance, requests_path, waitlist_path, out_path, chain_id):
    if out_path.exists():
        raise FileExistsError(f'Refusing to overwrite {out_path}')
    started = time.perf_counter()
    requests = pd.read_csv(requests_path, float_precision='round_trip')
    waitlist = cleaning.clean_and_process_waitlist_data(str(waitlist_path))
    roll = rr.Rolling.start(waitlist)
    print(f'{chain_id}: initial plan ready ({time.perf_counter()-started:.1f}s)', flush=True)
    for week in range(1, 21):
        roll.advance(requests[requests.Week == week], policy='freeze_fill')
        print(f'{chain_id}: closed week {week}/20 ({time.perf_counter()-started:.1f}s)', flush=True)
    schedule = pd.concat([roll.executed, roll.plan[roll.plan.Week_ID == 21]], ignore_index=True)
    info_frames = [rr.initial_pool(waitlist)]
    info_frames += [rr.requests_to_pool(requests[requests.Week == w], w) for w in range(1, 21)]
    info = pd.concat(info_frames, ignore_index=True).set_index('Case_ID')
    out = builder.electives_frame(schedule, info)
    out['instance_id'] = instance
    if chain_id != 'regression_I0':
        out['chain_id'] = chain_id
    if out.case_id.duplicated().any():
        raise RuntimeError(f'{chain_id}: duplicate case IDs')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, float_format='%.10f', lineterminator='\n')
    elapsed = time.perf_counter() - started
    loads = out.groupby('week_id').duration_hr.sum().reindex(range(1, 22), fill_value=0.0)
    mean = float(loads.loc[1:10].mean())
    deviation = loads / mean - 1 if mean > 0 else loads * np.nan
    accepted = bool(mean > 0 and deviation.loc[1:10].abs().le(.1 + 1e-12).all())
    weekly = pd.DataFrame({'instance_id': instance, 'chain_id': chain_id, 'week_id': loads.index,
                           'duration_hr': loads.values, 'deviation_from_week1_10_mean': deviation.values})
    return out, weekly, {'instance_id': instance, 'chain_id': chain_id, 'seconds': elapsed,
                         'mean_hours_week1_10': mean, 'max_abs_deviation_week1_10': float(deviation.loc[1:10].abs().max()),
                         'load_passed': accepted, 'rows': len(out)}


def plot_loads(weekly):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for i, ax in enumerate(axes.flat):
        data = weekly[weekly.instance_id == f'I{i}']
        for chain, g in data.groupby('chain_id', sort=True):
            ax.plot(g.week_id, g.duration_hr, marker='.', label=chain)
        ax.set(title=f'Instance {i}', xlabel='Week', ylabel='Scheduled block hours')
        ax.set_xticks([1, 5, 10, 15, 21])
        ax.axvspan(1, 10, color='lightgrey', alpha=.25)
        ax.grid(alpha=.25)
        if len(data):
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / 'v9_pilot_weekly_load.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chain-dir', type=Path, default=ROOT / 'data_processed/er_chains/train')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('workers must be 1..8')
    RESULTS.mkdir(parents=True, exist_ok=True)
    status_path = RESULTS / 'v9_D3_summary.json'
    if status_path.exists():
        raise FileExistsError('Pilot already has results; refusing to overwrite')
    check = json.loads((RESULTS / 'v9_D1b_summary.json').read_text(encoding='utf-8'))
    if not check['passed']:
        raise RuntimeError('STOP: D1b must pass before D3')
    status = {'passed': False, 'state': 'running', 'regression': None, 'runs': [], 'R': [],
              'R_common': None, 'estimated_seconds_58': None, 'workers': args.workers}
    weekly_frames = []
    def save():
        status_path.write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
        pd.DataFrame(status['runs']).to_csv(RESULTS / 'v9_pilot_runtimes.csv', index=False)
        if weekly_frames:
            weekly = pd.concat(weekly_frames, ignore_index=True)
            weekly.to_csv(RESULTS / 'v9_pilot_weekly_load.csv', index=False)
            plot_loads(weekly)
    try:
        # Establish compatibility with A62 using the original raw WaitList and ER.
        actual, _, regression = run_one('I0', ROOT / 'data_raw/mc_sample_weeks.csv',
                                        ROOT / 'data_raw/Instance0.xlsx',
                                        OUT / 'regression_I0_baseline_electives.csv', 'regression_I0')
        expected = pd.read_csv(ROOT / 'data_processed/I0_baseline_electives.csv', float_precision='round_trip')
        actual = pd.read_csv(OUT / 'regression_I0_baseline_electives.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, rtol=0, atol=1e-9)
        status['regression'] = {'passed': True, 'rows': len(actual), 'seconds': regression['seconds'],
                                'comparison': 'same column/order/values, numeric atol=1e-9, rtol=0'}
        save()
        batch_start = time.perf_counter()
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers)
        futures = {}
        try:
            for i in range(4):
                for r in range(5):
                    chain = f'I{i}_R{r:02d}'
                    future = executor.submit(run_one, f'I{i}', args.chain_dir / f'{chain}.csv',
                                             ROOT / f'data_raw/instances_clean/Instance{i}_clean.xlsx',
                                             OUT / f'{chain}_baseline_electives.csv', chain)
                    futures[future] = chain
            for future in concurrent.futures.as_completed(futures):
                _, weekly, runtime = future.result()
                weekly_frames.append(weekly)
                status['runs'].append(runtime)
                save()
                if not runtime['load_passed']:
                    raise RuntimeError(f'STOP: {runtime["chain_id"]} weekly load 1-10 exceeds +/-10%: {runtime["max_abs_deviation_week1_10"]:.2%}')
        except BaseException:
            # Stop running workers too, rather than allowing more chains past a failed gate.
            for process in executor._processes.values():
                process.terminate()
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
        status['pilot_batch_seconds'] = time.perf_counter() - batch_start
        status['estimated_parallel_seconds_58'] = 58 / 20 * status['pilot_batch_seconds']
        runs = pd.DataFrame(status['runs'])
        for instance, g in runs.groupby('instance_id'):
            x = g.mean_hours_week1_10.to_numpy()
            cv = float(np.std(x, ddof=1) / np.mean(x))
            required = math.ceil((stats.t.ppf(.975, 4) * cv / .05) ** 2)
            status['R'].append({'instance_id': instance, 'CV': cv, 'R_calculated': required, 'R_proposed': max(5, required)})
        status['R_common'] = max(x['R_proposed'] for x in status['R'])
        status['mean_seconds_per_chain'] = float(runs.seconds.mean())
        status['estimated_seconds_58'] = 58 * status['mean_seconds_per_chain']
        status['timing_note'] = 'Per-chain wall times measured with concurrent workers; 58*mean is a conservative serial projection. Parallel projection uses 58/20 times the measured whole batch elapsed time.'
        status.update(passed=True, state='complete')
        save()
        print(json.dumps(status, indent=2), flush=True)
        return 0
    except Exception as exc:
        status.update(state='STOP', error=str(exc))
        save()
        print(f'STOP: {exc}', flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
