"""Read-only loader for v8 Instance 0 non-elective parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class NEParams:
    lambda_s_per_hr: tuple[float, ...]
    lambda_global_per_day: float
    specialty_prob: tuple[float, ...]
    dropped_specialties: tuple[int, ...]
    surgery_duration: Mapping[str, Any]
    setup_hr: Mapping[str, Any]
    cleanup_hr: Mapping[str, Any]
    virtual_setup_hr: float
    virtual_cleanup_hr: float
    breakdown_rate_per_day: float
    breakable_or_ids: tuple[int, ...]
    breakdown_meta: Mapping[str, Any]
    meta: Mapping[str, Any]


def _proxy(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _proxy(child) for key, child in value.items()})
    if isinstance(value, list):
        return tuple(_proxy(child) for child in value)
    return value


def load_ne_params(path: Path | str) -> NEParams:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    required = {
        "lambda_s_per_hr", "lambda_global_per_day", "specialty_prob",
        "dropped_specialties", "surgery_duration", "setup_hr", "cleanup_hr",
        "virtual_setup_hr", "virtual_cleanup_hr", "breakdown_rate_per_day",
        "breakable_or_ids", "breakdown_meta", "meta",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Missing NE parameter keys: {sorted(missing)}")
    if len(data["lambda_s_per_hr"]) > 27 or len(data["specialty_prob"]) > 27:
        raise ValueError("lambda/specialty arrays must not exceed 27 entries")
    if abs(sum(data["specialty_prob"]) - 1.0) > 1e-9:
        raise ValueError("specialty_prob must sum to 1")

    return NEParams(
        lambda_s_per_hr=tuple(float(value) for value in data["lambda_s_per_hr"]),
        lambda_global_per_day=float(data["lambda_global_per_day"]),
        specialty_prob=tuple(float(value) for value in data["specialty_prob"]),
        dropped_specialties=tuple(int(value) for value in data["dropped_specialties"]),
        surgery_duration=_proxy(data["surgery_duration"]),
        setup_hr=_proxy(data["setup_hr"]),
        cleanup_hr=_proxy(data["cleanup_hr"]),
        virtual_setup_hr=float(data["virtual_setup_hr"]),
        virtual_cleanup_hr=float(data["virtual_cleanup_hr"]),
        breakdown_rate_per_day=float(data["breakdown_rate_per_day"]),
        breakable_or_ids=tuple(int(value) for value in data["breakable_or_ids"]),
        breakdown_meta=_proxy(data["breakdown_meta"]),
        meta=_proxy(data["meta"]),
    )
