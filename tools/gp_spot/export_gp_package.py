"""Package the standalone Spot GP + P_wait deliverable zip (Prompt 08B Part H3) and verify isolated execution."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _should_skip_common(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if any(p in (".git", ".venv", "__pycache__", ".pytest_cache", "exports") for p in parts):
        return True
    if rel_posix.endswith((".pyc", ".pyo")):
        return True
    return False


def collect_package_files(root: Path) -> list[Path]:
    files: list[Path] = []

    def add_tree(sub: Path, pred=None):
        if not sub.exists():
            return
        for p in sorted(sub.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if _should_skip_common(rel):
                continue
            if pred is not None and not pred(rel, p):
                continue
            files.append(p)

    # ot_ppo/ EXCEPT ppo/ and tests/ (keep ONLY test_P08B_p_wait.py, test_P08A_after_hours.py, tests/__init__.py)
    keep_tests = {
        "ot_ppo/tests/__init__.py",
        "ot_ppo/tests/test_P08B_p_wait.py",
        "ot_ppo/tests/test_P08A_after_hours.py",
    }
    add_tree(
        root / "ot_ppo",
        lambda rel, _p: not rel.startswith("ot_ppo/ppo/")
        and (not rel.startswith("ot_ppo/tests/") or rel in keep_tests),
    )

    add_tree(root / "tools" / "gp_spot")
    add_tree(root / "data_processed" / "gp_spot", lambda _rel, p: not p.name.startswith("_pool_"))
    add_tree(root / "models" / "gp_spot")
    add_tree(root / "results" / "step5_gp_spot")
    add_tree(root / "docs" / "GP_P_cho")

    # Required scenario/static/baseline data (train + val ONLY, no test split!)
    for rel in (
        "data_processed/I0_baseline_electives.csv",
        "data_processed/ne_params.json",
        "data_raw/StaticParameters.xlsx",
        "requirements_lock.txt",
    ):
        p = root / rel
        if p.exists():
            files.append(p)

    add_tree(
        root / "data_processed" / "scenario_bank",
        lambda _rel, p: "_test" not in p.name and "test_" not in p.name,
    )
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    out_zip = ROOT / "exports" / f"GP_P_cho_{args.date}.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = collect_package_files(ROOT)

    total_raw_bytes = 0
    print(f"Packaging {len(files)} files into {out_zip}:")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            # Double guard against leaks
            assert not rel.startswith(("ot_ppo/ppo/", ".git/", ".venv/")), rel
            assert "_test" not in Path(rel).name and "_pool_" not in Path(rel).name, rel
            sz = p.stat().st_size
            total_raw_bytes += sz
            zf.write(p, rel)
            print(f"  {rel:<65s} {sz:>10,d} B")

    zip_bytes = out_zip.stat().st_size
    print(f"Total uncompressed: {total_raw_bytes / (1024 * 1024):.2f} MB | Zip size: {zip_bytes / (1024 * 1024):.2f} MB")

    if args.no_verify:
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(out_zip, "r") as zf:
            zf.extractall(tmp_path)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(tmp_path)

        print("Running standalone demo_p_wait.py in extracted folder...")
        r1 = subprocess.run([sys.executable, "tools/gp_spot/demo_p_wait.py"], cwd=tmp_path, env=env)
        if r1.returncode != 0:
            print("STOP: standalone demo_p_wait.py failed!", file=sys.stderr)
            return r1.returncode

        print("Running standalone pytest ot_ppo/tests/test_P08B_p_wait.py in extracted folder...")
        r2 = subprocess.run([sys.executable, "-m", "pytest", "ot_ppo/tests/test_P08B_p_wait.py", "-v"], cwd=tmp_path, env=env)
        if r2.returncode != 0:
            print("STOP: standalone pytest test_P08B_p_wait.py failed!", file=sys.stderr)
            return r2.returncode

    print("Standalone zip verification PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
