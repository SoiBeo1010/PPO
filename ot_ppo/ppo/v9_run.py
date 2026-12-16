"""Published training inputs, validation summaries and update-boundary state."""
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
from scipy.stats import t

from ot_ppo import config
from ot_ppo.inputs.loader import MultiBaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.ne_runtime import load_ne_runtime


def digest(path):
    h = hashlib.sha256()                     # hashlib.file_digest needs Python 3.11+
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_inputs():
    bank = config.SCENARIO_BANK_V9_DIR
    gp = config.MODELS_DIR / "gp_spot/gp_spot_tau_v9.joblib"
    meta = json.loads((bank/"bank_meta.json").read_text(encoding="utf8"))
    manifest = config.ROLLING_V9_MANIFEST
    if digest(manifest) != meta["manifest_sha256"]:
        raise ValueError("S3 rolling manifest differs from the published bank")
    schedules = json.loads(manifest.read_text(encoding="utf8"))["schedules"]
    paths = {}
    files = [manifest, gp, bank/"bank_meta.json", config.NE_V9_RUNTIME_FILE, config.NE_PARAMS_FILE, config.STATIC_PARAMS_FILE,
             config.ELECTIVE_DEADLINES_FILE]
    for record in schedules:
        split = record["input"]["split"]
        if split not in ("train", "val"):
            continue
        path = config.PROJECT_ROOT / record["path"]
        if digest(path) != meta["schedule_hashes"][record["path"]]:
            raise ValueError(f"Changed training input: {path}")
        paths[split,record["instance_id"],record["chain_id"]] = path
        files.append(path)
    files.extend(bank/name for name in meta["file_hashes"] if name.endswith(("_train.csv", "_val.csv")))
    hashes = {p.relative_to(config.PROJECT_ROOT).as_posix():digest(p) for p in files}
    signature = hashlib.sha256()
    for path in sorted((config.PROJECT_ROOT / "ot_ppo").rglob("*.py")):
        if "tests" not in path.parts:
            signature.update(path.relative_to(config.PROJECT_ROOT).as_posix().encode()+b"\0")
            signature.update(bytes.fromhex(digest(path)))
    repo = config.PROJECT_ROOT.as_posix()
    def git(*args):
        try:
            return subprocess.check_output(["git","-c",f"safe.directory={repo}",*args],
                                           cwd=repo,stderr=subprocess.DEVNULL,text=True).strip()
        except Exception:
            return ""
    git_commit = git("rev-parse", "HEAD") or "unknown"
    git_dirty = bool(git("status", "--porcelain")) if git_commit != "unknown" else False
    provenance = dict(files_sha256=hashes, code_hash=signature.hexdigest(), git_commit=git_commit,
                      git_dirty=git_dirty, numpy_version=np.__version__,
                      torch_version=str(torch.__version__), simulation_params_sha256=meta["simulation_params_sha256"],
                      breakdown_params_sha256=meta["breakdown_params_sha256"])
    specs = load_ne_runtime()["specialties"]
    rates = tuple(float(specs.get(str(i),{}).get("lam",0.)) for i in range(1,28))
    durations = {s: dict(sp,expected_hr=sp["expected"]) for s,sp in specs.items()}
    ne = replace(load_ne_params(config.NE_PARAMS_FILE), lambda_s_per_hr=rates, lambda_global_per_day=sum(rates)*24,
                 specialty_prob=tuple(x/sum(rates) for x in rates), dropped_specialties=(),
                 surgery_duration={"by_specialty":durations})
    return MultiBaselineLoader(paths), ne, gp, provenance


PLAN_COST_FIELDS = ("U", "OT", "move_penalty_min", "W")


def validation_summary(records, columns=("U", "OT", "CL", "W")):
    if not records:
        raise ValueError("Empty validation split")
    result = {}
    for column in columns:
        values = np.array([row[column] for row in records], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite validation {column}")
        result[column] = float(values.mean())
        result[column+"_ci_half"] = (float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/len(values)**.5)
                                      if len(values)>1 else float("inf"))
    return result


def write_rows(path, rows, fields):
    pending = path.with_suffix(".tmp")
    with pending.open("w",newline="",encoding="utf8") as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def save_state(agent, path, rng, provider, history):
    np_state = list(np.random.get_state())
    np_state[1] = np_state[1].tolist()
    state = dict(rng=rng.bit_generator.state, python_rng=random.getstate(), numpy_rng=np_state,
                 torch_rng=torch.get_rng_state(), queues=provider.instance_queues,
                 passes=provider.instance_passes, history=history,
                 actor_scheduler=agent.actor_scheduler.state_dict(), critic_scheduler=agent.critic_scheduler.state_dict())
    if agent.device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    pending = path.with_suffix(".tmp")
    agent.save(pending, extra={"training_state":state})
    pending.replace(path)


def restore_state(agent, path, rng, provider):
    agent.load(path)
    state = torch.load(path, map_location="cpu", weights_only=True)["training_state"]
    rng.bit_generator.state = state["rng"]
    random.setstate(state["python_rng"])
    np_state = state["numpy_rng"]
    np_state[1] = np.asarray(np_state[1], dtype=np.uint32)
    np.random.set_state(tuple(np_state))
    torch.set_rng_state(state["torch_rng"])
    if "cuda_rng" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    agent.actor_scheduler.load_state_dict(state["actor_scheduler"])
    agent.critic_scheduler.load_state_dict(state["critic_scheduler"])
    provider.instance_queues, provider.instance_passes = state["queues"], state["passes"]
    return state["history"]
