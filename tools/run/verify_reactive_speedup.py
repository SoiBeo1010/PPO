"""Golden-baseline recorder & bit-exact equivalence verifier for G12_Reactive optimizations.

Usage (from PPO_newest/PPO/PPO):
  # 1. BEFORE modifying G12_Reactive, record unmodified baseline:
  python -B tools/run/verify_reactive_speedup.py --record results/_verify_reactive_baseline.json

  # 2. AFTER modifying G12_Reactive, verify 100% bit-exact match + measure speedup:
  python -B tools/run/verify_reactive_speedup.py --verify results/_verify_reactive_baseline.json --workers 1 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
G12_DIR = ROOT / "G12_Reactive"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(G12_DIR) not in sys.path:
    sys.path.insert(0, str(G12_DIR))

import numpy as np
import torch


DECISION_EXACT_KEYS = (
    "at", "case", "decision", "action", "room", "surgeon", "G_plan", "chosen",
    "reward", "accepted", "G", "reason", "ppo", "V", "group", "x", "sig",
    "tau", "gate", "distance", "nearest", "sources", "duplicates", "invalid",
    "costs", "future_key", "q", "q_mean", "raw_best", "wins",
)

TIMING_KEYS = {
    "seconds", "select_mean_ms", "select_max_ms", "match_ms", "no_match_ms", "sparse_ms",
}


def _canonical_json(obj) -> str:
    import reactive
    return json.dumps(obj, sort_keys=True, default=reactive.native, allow_nan=False, separators=(",", ":"))


def _sha256_obj(obj) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _strip_timing_record(rec: dict) -> dict:
    stats = {k: v for k, v in rec["stats"].items() if k not in TIMING_KEYS}
    log = [{k: row[k] for k in DECISION_EXACT_KEYS if k in row} for row in rec["log"]]
    return {"stats": stats, "log": log}


def _select_weeks():
    import reactive
    cases_all = reactive.scenarios("cases")
    cal_all = reactive.scenarios("cal")
    dev_all = reactive.scenarios("dev")
    cases_sel, cal_sel, dev_sel = [], [], []
    for inst in ("I0", "I1", "I2", "I3"):
        cases_sel.extend([w for w in cases_all if w.instance_id == inst][:3])  # 12 weeks
        cal_sel.extend([w for w in cal_all if w.instance_id == inst][:2])      # 8 weeks
        dev_sel.extend([w for w in dev_all if w.instance_id == inst][:2])      # 8 weeks
    return cases_sel, cal_sel, dev_sel


def _run_suite(ckpt: Path, seed: int, workers: int) -> dict:
    import reactive
    from ot_ppo.inputs.static_params import StaticParams
    from ot_ppo.predict import Predictor
    from ot_ppo.ppo.v9_run import load_inputs

    torch.set_num_threads(4)
    loaders, ne, gp, prov = load_inputs()
    static = StaticParams(verbose=False).load()
    pred = Predictor(static, ne, mode="pwait", gp_path=gp, log=False)
    agent = reactive.load_agent(ckpt)

    cases_sel, cal_sel, dev_sel = _select_weeks()

    # Warm up Numba JIT on 1 week outside timed sections
    w_warm = cases_sel[0]
    e_warm = reactive.ReactiveEnv(loaders.for_scenario(w_warm), static, None, predictor=pred)
    reactive.play(e_warm, w_warm, "B", agent, None, seed)

    # 1. Smoke test (untrained or trained agent? Use reactive.smoke with trained agent in temp dir)
    with tempfile.TemporaryDirectory() as tmp_smoke:
        t_sm = time.perf_counter()
        reactive.smoke(agent, pred, static, loaders, Path(tmp_smoke))
        smoke_wall = time.perf_counter() - t_sm
        smoke_json = json.loads((Path(tmp_smoke) / "smoke.json").read_text(encoding="utf-8"))

    # Helper to run a list of (part, weeks, methods, bank) via collect() when possible
    # We temporarily patch reactive.scenarios to return our selected subset so collect() runs identically!
    orig_scenarios = reactive.scenarios
    subset_map = {"cases": cases_sel, "cal": cal_sel, "dev": dev_sel}
    reactive.scenarios = lambda part: subset_map[part] if part in subset_map else orig_scenarios(part)

    supports_workers = "workers" in reactive.collect.__code__.co_varnames
    if workers > 1 and not supports_workers:
        reactive.scenarios = orig_scenarios
        raise RuntimeError("reactive.collect() does not yet support workers > 1")

    try:
        with tempfile.TemporaryDirectory() as tmp_run:
            out = Path(tmp_run)
            kw = {"workers": workers} if supports_workers else {}
            if supports_workers and workers > 1:
                kw["checkpoint"] = ckpt

            t0 = time.perf_counter()
            if supports_workers:
                bank = reactive.prepare(agent, pred, static, loaders, out, seed, workers=workers, checkpoint=ckpt)
                bank_artifact = reactive.read(out / "bank.json")
            else:
                cases_recs = reactive.collect(agent, pred, static, loaders, "cases", out, None, "B", seed)
                cal_recs = reactive.collect(agent, pred, static, loaders, "cal", out, None, "B", seed)
                cases_rows = [
                    dict(group=r["group"], x=r["x"], sig=r["sig"], scenario=w["stats"]["scenario"], decision=r["decision"])
                    for w in cases_recs for r in w["log"] if r["accepted"]
                ]
                cal_rows = [
                    dict(group=r["group"], x=r["x"], sig=r["sig"], scenario=w["stats"]["scenario"], decision=r["decision"])
                    for w in cal_recs for r in w["log"] if r["accepted"]
                ]
                bank, bank_artifact = reactive.fit_index(cases_rows, cal_rows)
                reactive.write_json(out / "bank.json", bank_artifact)
            build_wall = time.perf_counter() - t0

            t1 = time.perf_counter()
            dev_recs = reactive.collect(agent, pred, static, loaders, "dev", out, bank, "ABFE", seed, **kw)
            dev_wall = time.perf_counter() - t1
    finally:
        reactive.scenarios = orig_scenarios

    # Summarize per-method timings and collect exact outputs
    by_method_sec: dict[str, list[float]] = {m: [] for m in "ABFE"}
    by_method_sel: dict[str, list[float]] = {m: [] for m in "ABFE"}
    dev_exact: dict[str, dict] = {}
    for rec in dev_recs:
        m = rec["stats"]["method"]
        sid = rec["stats"]["scenario"]
        by_method_sec[m].append(float(rec["stats"]["seconds"]))
        if "no_match_ms" in rec["stats"]:
            by_method_sel[m].append(float(rec["stats"]["no_match_ms"]))
        dev_exact[f"{sid}__{m}"] = _strip_timing_record(rec)

    return {
        "workers": workers,
        "code_hash": prov["code_hash"],
        "smoke": {
            "status": smoke_json["status"],
            "scenario": smoke_json["scenario"],
            "week_decisions": smoke_json["week_decisions"],
            "candidates": smoke_json["candidates"],
            "chosen": smoke_json["chosen"],
            "ppo": smoke_json["ppo"],
            "E_seconds": float(smoke_json["E_seconds"]),
            "wall_seconds": float(smoke_wall),
        },
        "bank": {
            "n_cases": len(bank_artifact["cases"]),
            "eligible": int(bank_artifact["eligible"]),
            "cal_total": int(bank_artifact["cal_total"]),
            "tau": float(bank_artifact["tau"]),
            "mean": list(bank_artifact["mean"]),
            "scale": list(bank_artifact["scale"]),
            "sha256": _sha256_obj(bank_artifact),
        },
        "timings": {
            "build_wall_sec": float(build_wall),
            "dev_wall_sec": float(dev_wall),
            "total_wall_sec": float(build_wall + dev_wall),
            "method_mean_sec": {m: float(np.mean(v)) for m, v in by_method_sec.items()},
            "E_no_match_mean_ms": float(np.mean(by_method_sel["E"])) if by_method_sel["E"] else 0.0,
        },
        "dev_exact_sha256": {k: _sha256_obj(v) for k, v in sorted(dev_exact.items())},
        "dev_exact": dev_exact,
    }


def _compare_results(base: dict, cand: dict) -> tuple[bool, list[str]]:
    errors: list[str] = []

    if cand["code_hash"] != base["code_hash"]:
        errors.append(f"ot_ppo code_hash changed! base={base['code_hash']} cand={cand['code_hash']}")

    # 1. Smoke exact fields
    for k in ("status", "scenario", "week_decisions", "candidates", "chosen", "ppo"):
        if cand["smoke"][k] != base["smoke"][k]:
            errors.append(f"smoke.{k} mismatch: base={base['smoke'][k]} cand={cand['smoke'][k]}")

    # 2. Bank exact fields
    for k in ("n_cases", "eligible", "cal_total", "tau", "mean", "scale", "sha256"):
        if cand["bank"][k] != base["bank"][k]:
            errors.append(f"bank.{k} mismatch: base={base['bank'][k]} cand={cand['bank'][k]}")

    # 3. Every dev week x method
    max_du = 0.0
    max_dq = 0.0
    max_ddist = 0.0
    exact_matches = 0
    total_weeks = len(base["dev_exact"])
    total_decisions = 0
    exact_decisions = 0

    if set(cand["dev_exact"]) != set(base["dev_exact"]):
        errors.append("dev_exact key sets differ")
        return False, errors

    for key in sorted(base["dev_exact"]):
        b_rec = base["dev_exact"][key]
        c_rec = cand["dev_exact"][key]
        if cand["dev_exact_sha256"][key] == base["dev_exact_sha256"][key]:
            exact_matches += 1
            total_decisions += len(b_rec["log"])
            exact_decisions += len(b_rec["log"])
            continue

        # Detailed diff if hash differed
        du = abs(float(c_rec["stats"]["U"]) - float(b_rec["stats"]["U"]))
        max_du = max(max_du, du)
        if len(c_rec["log"]) != len(b_rec["log"]):
            errors.append(f"{key}: decision count differs ({len(b_rec['log'])} vs {len(c_rec['log'])})")
            continue
        for idx, (br, cr) in enumerate(zip(b_rec["log"], c_rec["log"])):
            total_decisions += 1
            if _canonical_json(br) == _canonical_json(cr):
                exact_decisions += 1
                continue
            # Check specific numeric diffs
            if br.get("action") != cr.get("action"):
                errors.append(f"{key} step {idx}: action mismatch {br.get('action')} vs {cr.get('action')}")
            if br.get("gate") != cr.get("gate"):
                errors.append(f"{key} step {idx}: gate mismatch {br.get('gate')} vs {cr.get('gate')}")
            if "distance" in br and "distance" in cr:
                max_ddist = max(max_ddist, abs(float(br["distance"]) - float(cr["distance"])))
            if "q" in br and "q" in cr:
                for a_k in br["q"]:
                    for v1, v2 in zip(br["q"][a_k], cr["q"][a_k]):
                        max_dq = max(max_dq, abs(float(v1) - float(v2)))
            if du > 0 or max_dq > 0 or max_ddist > 0:
                errors.append(f"{key} step {idx}: non-exact diff (dU={du:.3e}, dQ={max_dq:.3e}, dDist={max_ddist:.3e})")
            else:
                errors.append(f"{key} step {idx}: field mismatch {set(br)^set(cr)}")

    print(
        f"  [workers={cand['workers']}] exact_week_hash={exact_matches}/{total_weeks} | "
        f"exact_decisions={exact_decisions}/{total_decisions} | "
        f"bank_sha256_match={cand['bank']['sha256']==base['bank']['sha256']} | "
        f"max|dU|={max_du:.2e} | max|dQ|={max_dq:.2e} | max|dDist|={max_ddist:.2e}",
        flush=True,
    )
    return len(errors) == 0, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", type=Path, help="Record golden baseline JSON (run BEFORE editing G12_Reactive)")
    ap.add_argument("--verify", type=Path, help="Verify against golden baseline JSON (run AFTER editing G12_Reactive)")
    ap.add_argument("--checkpoint", type=Path, default=Path("results/plan_v4_fast/P0/models/P0_best_val.pt"))
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 8])
    args = ap.parse_args()

    rec_path = args.record.resolve() if args.record else None
    ver_path = args.verify.resolve() if args.verify else None
    os.chdir(ROOT)
    ckpt = args.checkpoint.resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    if rec_path:
        print(f"Recording unmodified G12_Reactive golden baseline -> {rec_path} ...", flush=True)
        res = _run_suite(ckpt, args.seed, workers=1)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        t = res["timings"]
        print(
            f"Recorded! build={t['build_wall_sec']:.2f}s | dev={t['dev_wall_sec']:.2f}s | "
            f"total={t['total_wall_sec']:.2f}s | smoke E={res['smoke']['E_seconds']:.3f}s | "
            f"E_no_match={t['E_no_match_mean_ms']:.1f}ms | bank={res['bank']['n_cases']} tau={res['bank']['tau']:.6f}",
            flush=True,
        )
        return

    if ver_path:
        base = json.loads(ver_path.read_text(encoding="utf-8"))
        bt = base["timings"]
        print(
            f"Loaded baseline: build={bt['build_wall_sec']:.2f}s | dev={bt['dev_wall_sec']:.2f}s | "
            f"total={bt['total_wall_sec']:.2f}s | smoke E={base['smoke']['E_seconds']:.3f}s | "
            f"E_no_match={bt['E_no_match_mean_ms']:.1f}ms",
            flush=True,
        )
        all_ok = True
        for w in args.workers:
            print(f"\nRunning verification with workers={w} ...", flush=True)
            cand = _run_suite(ckpt, args.seed, workers=w)
            ok, errs = _compare_results(base, cand)
            ct = cand["timings"]
            sp_tot = bt["total_wall_sec"] / max(1e-9, ct["total_wall_sec"])
            sp_sm = base["smoke"]["E_seconds"] / max(1e-9, cand["smoke"]["E_seconds"])
            sp_nm = bt["E_no_match_mean_ms"] / max(1e-9, ct["E_no_match_mean_ms"]) if ct["E_no_match_mean_ms"] else 0.0
            print(
                f"  [workers={w}] build={ct['build_wall_sec']:.2f}s | dev={ct['dev_wall_sec']:.2f}s | "
                f"total={ct['total_wall_sec']:.2f}s ({sp_tot:.2f}x) | "
                f"smoke E={cand['smoke']['E_seconds']:.3f}s ({sp_sm:.2f}x) | "
                f"E_no_match={ct['E_no_match_mean_ms']:.1f}ms ({sp_nm:.2f}x) => {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
            if errs:
                all_ok = False
                for e in errs[:15]:
                    print("   ERROR:", e, flush=True)
        sys.exit(0 if all_ok else 1)

    ap.error("Pass either --record or --verify")


if __name__ == "__main__":
    main()
