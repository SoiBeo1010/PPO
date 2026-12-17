"""Export a clean, minimal ZIP bundle containing ONLY active runtime code, data, and models for Kaggle.

Skips `.git`, `.venv`, `_docs_and_archive`, `results/`, `ot_ppo/tests/`, and `__pycache__`.
Includes `data_processed/open_u_train_v9k.json` automatically if already precomputed.

Usage (from PPO_newest/PPO/PPO):
    python tools/run/export_kaggle_bundle.py --output results/kaggle_bundle.zip
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INCLUDE_FILES = [
    "FOLDER_STATUS.md",
    "README.md",
    "requirements.txt",
    "requirements_lock.txt",
    "run_train.py",
    "tools/run/kaggle_run.py",
    "tools/run/precompute_open_train.py",
    "tools/run/verify_speedup.py",
    "tools/run/verify_reactive_speedup.py",
    "data_raw/StaticParameters.xlsx",
    "models/gp_spot/gp_spot_tau_v9.joblib",
    "results/plan_v4_fast/open_val.csv",
]

INCLUDE_DIRS = [
    ("ot_ppo", {"tests", "__pycache__"}),
    ("G12_Reactive", {"checks", "docs", "__pycache__"}),
    ("data_processed", {"__pycache__"}),
]

SKIP_SUFFIXES = {".pyc", ".pyo", ".nbc", ".nbi", ".tmp", ".lock"}


def export_bundle(output: Path) -> tuple[int, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    added: set[str] = set()
    total_bytes = 0

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in INCLUDE_FILES:
            src = ROOT / rel
            if src.is_file() and rel not in added:
                zf.write(src, arcname=rel)
                added.add(rel)
                total_bytes += src.stat().st_size

        for dir_rel, skip_names in INCLUDE_DIRS:
            base = ROOT / dir_rel
            if not base.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in sorted(dirnames) if d not in skip_names]
                for fn in sorted(filenames):
                    p = Path(dirpath) / fn
                    if p.suffix in SKIP_SUFFIXES:
                        continue
                    rel = p.relative_to(ROOT).as_posix()
                    if rel not in added:
                        zf.write(p, arcname=rel)
                        added.add(rel)
                        total_bytes += p.stat().st_size

    return len(added), total_bytes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/kaggle_bundle.zip"))
    args = p.parse_args()
    out = args.output if args.output.is_absolute() else (ROOT / args.output)
    n_files, raw_bytes = export_bundle(out)
    zip_mb = out.stat().st_size / (1024 * 1024)
    raw_mb = raw_bytes / (1024 * 1024)
    has_cache = (ROOT / "data_processed/open_u_train_v9k.json").is_file()
    print(
        f"Exported {n_files} files ({raw_mb:.1f} MiB raw -> {zip_mb:.1f} MiB zip) to {out}\n"
        f"  Includes open_u_train_v9k.json cache: {has_cache}",
        flush=True,
    )


if __name__ == "__main__":
    main()
