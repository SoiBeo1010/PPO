"""Build the 18 remaining v9 schedules with isolated, resumable outputs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import pandas as pd

from run_rolling_pilot import ROOT, rr, run_one


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_load(path):
    frame = pd.read_csv(path)
    if frame.case_id.duplicated().any():
        raise ValueError(f"Duplicate case in {path}")
    loads = frame.groupby("week_id").duration_hr.sum().reindex(range(1, 11), fill_value=0.)
    mean = loads.mean()
    deviation = float((loads/mean-1).abs().max()) if mean > 0 else 1.
    return {"mean_hours_week1_10": float(mean), "max_abs_deviation_week1_10": deviation,
            "load_passed": bool(deviation <= .1 + 1e-12), "rows": len(frame)}


def save_worker_excel(file_path, save_fn, *, delays=(0.5, 1, 2, 4, 8)):
    """Write each attempt to its own file beside the private planner workbook."""
    target = Path(file_path)
    for attempt in range(len(delays) + 1):
        staged = target.with_name(f"{target.stem}.{uuid4().hex}.xlsx")
        try:
            save_fn(str(staged))
            staged.replace(target)
            return
        except OSError as exc:
            exc.add_note(f"S3 planner workbook: {target}; Excel save attempt {attempt + 1}")
            transient = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {32, 33}
            if not transient or attempt == len(delays):
                raise
            print(f"Excel save retry {attempt + 1}: {target}: {exc!r}", file=sys.stderr, flush=True)
            time.sleep(delays[attempt])
        finally:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                # Preserve the save error when a scanner still holds the scratch file.
                pass


def build_schedule(instance, chain, source, workbook, dest, identity):
    # Publish the CSV only after a complete export. A rerun can recover a
    # complete pair of staged files if it was interrupted while publishing.
    staged = dest.with_suffix(".pending.csv")
    record = dest.with_suffix(".json")
    if dest.exists() or record.exists():
        if not record.exists():
            raise RuntimeError(f"Missing provenance: {dest}")
        data = json.loads(record.read_text(encoding="utf8"))
        current = dest if dest.exists() else staged
        if not current.exists() or data["input"] != identity or data["sha256"] != sha(current):
            raise RuntimeError(f"Schedule provenance mismatch: {dest}")
        if not dest.exists():
            staged.rename(dest)
        return data
    if staged.exists():
        staged.rename(staged.with_name(f"{staged.stem}.{time.time_ns()}.interrupted.csv"))
    try:
        with patch.object(rr.baseline, "safe_save_excel", save_worker_excel):
            _, _, runtime = run_one(instance, source, workbook, staged, chain)
    except Exception as exc:
        exc.add_note(f"S3 schedule: {identity['split']}/{chain}")
        raise
    result = dict(runtime, input=identity, sha256=sha(staged), path=dest.relative_to(ROOT).as_posix())
    with record.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2)
    staged.rename(dest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--check-inputs", action="store_true", help="Verify inputs and exit before launching workers.")
    args = parser.parse_args()
    base = ROOT / "data_processed"
    output = base / "baselines"
    expected = (("train", 20), ("val", 8), ("test", 10))
    results, jobs = [], []
    for split, count in expected:
        chain_folder = base / "er_chains" / split
        meta_path = chain_folder / "er_chains_meta.json"
        entries = json.loads(meta_path.read_text(encoding="utf8"))["chains"]
        if len(entries) != count:
            raise RuntimeError(f"{split}: expected {count} chains")
        for entry in entries:
            instance, chain = entry["instance_id"], entry["chain_id"]
            source = chain_folder / entry["file"]
            workbook = ROOT / f"data_raw/instances_clean/Instance{instance[1:]}_clean.xlsx"
            if sha(source) != entry["sha256"]:
                raise RuntimeError(f"ER chain hash mismatch: {source}")
            folder = output / ("pilot" if split == "train" else split)
            dest = folder / f"{chain}_baseline_electives.csv"
            identity = dict(split=split, seed=entry["seed"], er_sha256=entry["sha256"],
                            workbook_sha256=sha(workbook), planner_sha256=sha(ROOT / "tools/baseline/rolling_replan.py"))
            if split == "train":
                if entry["seed"] != 10000 + 1000*int(instance[1:]) + entry["r"]:
                    raise RuntimeError(f"Pilot seed mismatch: {chain}")
                load = validate_load(dest)
                if not load["load_passed"]:
                    raise RuntimeError(f"Pilot load failed: {dest}")
                results.append(dict(load, input=identity, sha256=sha(dest), path=dest.relative_to(ROOT).as_posix(),
                                    instance_id=instance, chain_id=chain, reused_pilot=True))
            else:
                jobs.append((instance, chain, source, workbook, dest, identity))
    published = sum(dest.exists() and dest.with_suffix(".json").exists() for _, _, _, _, dest, _ in jobs)
    print(f"Verified {len(results)} pilot schedules; {published}/{len(jobs)} val/test CSVs already published", flush=True)
    if args.check_inputs:
        return 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(build_schedule, *job) for job in jobs]):
            result = future.result()
            print(json.dumps(result), flush=True)
            results.append(result)
    results.sort(key=lambda r: (r["input"]["split"], r["chain_id"]))
    failed = [r["path"] for r in results if not r["load_passed"]]
    manifest = output / "v9_rolling_manifest.json"
    summary = dict(passed=not failed, failed=failed, schedules=results)
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf8")) != summary:
            raise RuntimeError(f"Existing manifest differs: {manifest}")
    else:
        with manifest.open("x", encoding="utf8") as handle:
            json.dump(summary, handle, indent=2)
    if failed:
        print(f"STOP — load exceeds ±10%; D2 requires 30-week continuation for: {failed}", flush=True)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
