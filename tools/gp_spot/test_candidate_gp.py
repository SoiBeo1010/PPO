"""Run the existing P08B suite against an explicit candidate without promotion."""
import argparse
from pathlib import Path

import pytest

import ot_ppo.predict.predictor as predictor
import ot_ppo.predict.pwait.gp_spot_model as model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--basetemp", required=True)
    args = parser.parse_args()
    candidate = args.candidate.resolve(strict=True)
    predictor.DEFAULT_GP_SPOT_PATH = candidate
    model.DEFAULT_GP_SPOT_PATH = candidate
    return pytest.main(["ot_ppo/tests/test_P08B_p_wait.py", "-q", "-p", "no:cacheprovider",
                        f"--basetemp={args.basetemp}"])


if __name__ == "__main__":
    raise SystemExit(main())
