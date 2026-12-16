"""
tests/test_P7.py – P7: Anti-leak Grep Test for PPO Module (Prompt 02 Section 5).

Verifies that:
- buffer and networks in ppo/ only receive environment observations.
- NO file in ot_ppo/ppo/ accesses forbidden tokens:
    _actual_block_hr, duration_actual_hr, elective_actual_hr
"""

from pathlib import Path
import pytest


def test_p7_ppo_anti_leak_grep():
    root = Path(__file__).parent.parent / "ppo"
    forbidden_tokens = ["_actual_block_hr", "duration_actual_hr", "elective_actual_hr"]

    violations = []
    for py_file in root.rglob("*.py"):
        with open(py_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                for token in forbidden_tokens:
                    if token in line:
                        violations.append(
                            f"{py_file.name}:{line_no}: contains '{token}': {line.strip()}"
                        )

    assert not violations, (
        f"Anti-leak violation in ppo/: forbidden token found:\n"
        + "\n".join(violations)
    )
