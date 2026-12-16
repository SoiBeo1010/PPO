"""
scenario/sampling.py – Shared sampling helpers for scenario data.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence
import numpy as np


def sample_elective_actuals(
    cases: Sequence[Any], rng: np.random.Generator
) -> Dict[str, float]:
    """
    Sample actual surgical durations for elective cases from Lognormal(mu, sigma).
    
    Parameters
    ----------
    cases : Sequence of ElectiveCase (or any object with case_id, mu, sigma)
    rng : np.random.Generator
        Random generator initialized from scenario seed.
        
    Returns
    -------
    dict mapping case_id -> actual_surgery_hr (excluding setup and cleanup).
    """
    return {
        c.case_id: float(rng.lognormal(mean=c.mu, sigma=c.sigma))
        for c in cases
    }
