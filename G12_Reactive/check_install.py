"""Check a local PlanOREnv checkout before distributing jobs. Does not start training."""
import hashlib,json,platform,sys,subprocess
from pathlib import Path
from importlib.metadata import version
root=Path.cwd()
here=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()

def fingerprint():
    files=[root/p for p in [
      'data_raw/StaticParameters.xlsx','data_processed/ne_params.json',
      'data_processed/elective_deadlines_v9.csv','data_processed/ne_runtime_v9.json',
      'data_processed/input_model/breakdown_params.json','models/gp_spot/gp_spot_tau_v9.joblib',
      'data_processed/baselines/v9_rolling_manifest.json','data_processed/scenario_bank_v9/bank_meta.json']]
    inputs=json.loads(files[-2].read_text(encoding='utf8'))
    files.extend(root/r['path'] for r in inputs['schedules'])
    bank=files[7].parent
    files.extend(bank/name for name in json.loads(files[7].read_text(encoding='utf8'))['file_hashes'])
    files.extend(sorted((root/'data_processed/benchmark').glob('I[45]_week1_*')))
    files.extend(p for p in sorted((root/'ot_ppo').rglob('*.py')) if 'tests' not in p.parts)
    hashes={p.relative_to(root).as_posix():sha(p) for p in files}
    return dict(python=platform.python_version(),packages={k:version(k) for k in
        ['torch','numpy','scipy','scikit-learn','pandas','gymnasium','numba','openpyxl','joblib','matplotlib']},
        files=hashes)

if __name__=='__main__':
    if not (root/'ot_ppo/env/plan_env.py').exists():sys.exit('Wrong repo root')
    manifest=here/'reference.json'
    data=fingerprint()
    if sys.argv[1:]==['--record']:
        with manifest.open('x',encoding='utf8') as f:json.dump(data,f,indent=2)
    else:
        other=json.loads(manifest.read_text(encoding='utf8'))
        files=set(data['files'])|set(other['files'])
        mismatch=[k for k in sorted(files) if data['files'].get(k)!=other['files'].get(k)]
        if mismatch:sys.exit('Files differ from release: '+str(mismatch))
        if data['packages']!=other['packages'] or data['python']!=other['python']:
            print('Version differences: review against reference.json',data['python'],data['packages'])
    subprocess.run(['git','-c',f'safe.directory={root.as_posix()}','rev-parse','HEAD'],check=True)
    print('Verified files:',len(data['files']))
