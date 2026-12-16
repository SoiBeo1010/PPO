"""Clean top-level training entry point for local multi-core PCs and Kaggle (CPU / T4 / 2x T4).

Thin wrapper over ``tools/run/kaggle_run.py``. Run ``python run_train.py --help`` for all options.

Quick examples (from PPO_newest/PPO/PPO):
  # Local PC (8 CPU workers, auto-resume):
  python run_train.py P0 --workers 8 --device cpu --auto-resume

  # Kaggle T4 (4 CPU workers + GPU, auto-resume, safe 11.2h cutoff):
  python run_train.py P0 --workers 4 --device auto --auto-resume --max-hours 11.2

  # Kaggle 2x T4 (2 independent seeds concurrently):
  python run_train.py P0 P1 --dual-gpu --workers 4 --auto-resume --max-hours 11.2
"""

from __future__ import annotations

from tools.run.kaggle_run import main

if __name__ == "__main__":
    main()
