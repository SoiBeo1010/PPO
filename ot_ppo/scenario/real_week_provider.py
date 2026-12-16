"""Read a held-out real week and its separate baseline."""
import json
import hashlib
from pathlib import Path
from types import MappingProxyType

from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.scenario.schema import NEEvent, WeekScenario


def load_real_week(folder: Path | str, instance: str) -> tuple[BaselineLoader, WeekScenario]:
    folder = Path(folder)
    data = json.loads((folder / f"{instance}_week1_scenario.json").read_text(encoding="utf-8"))
    if instance != data["instance_id"]:
        raise ValueError(f"Benchmark instance mismatch: {instance}")
    baseline = folder / f"{instance}_week1_baseline.csv"
    if hashlib.sha256(baseline.read_bytes()).hexdigest() != data["baseline_sha256"]:
        raise ValueError(f"Benchmark baseline hash mismatch: {instance}")
    scenario = WeekScenario(
        scenario_id=f"REAL_{instance}_W1", split="test", instance_id=instance, week_id=1,
        k=0, seed_entropy="real", ne_events=tuple(NEEvent(**event) for event in data["ne_events"]),
        breakdowns=tuple(map(tuple, data["breakdowns"])),
        elective_actual_block_hr=MappingProxyType(data["elective_actual_block_hr"]),
    )
    return BaselineLoader(baseline, verbose=False).load(), scenario


class _RealMultiweekLoader(BaselineLoader):
    def get_window_cases(self, t0_abs_hr: float, t1_abs_hr: float):
        # Replay each recorded week independently, matching the week-one benchmark.
        week_end = (int(t0_abs_hr // 168) + 1) * 168
        return super().get_window_cases(t0_abs_hr, min(t1_abs_hr, week_end))


def load_real_multiweek(
    folder: Path | str, instance: str, week: int,
) -> tuple[BaselineLoader, WeekScenario]:
    """Load one verified week of the five-week real-data test set."""
    if instance not in ("I4", "I5") or week not in range(1, 6):
        raise ValueError(f"Unsupported real benchmark week: {instance} W{week}")
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != 1 or manifest["split"] != "test":
        raise ValueError("Unsupported real multiweek manifest")
    name = f"{instance}_week{week}_scenario.json"
    paths = (folder / f"{instance}_weeks1_5_baseline.csv", folder / name)
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["output_sha256"][path.name]:
            raise ValueError(f"Real multiweek hash mismatch: {path.name}")

    baseline, scenario_file = paths
    data = json.loads(scenario_file.read_text(encoding="utf-8"))
    metadata = manifest["weeks"][instance][str(week)]
    counts = (len(data["ne_events"]), len(data["breakdowns"]), len(data["elective_actual_block_hr"]))
    if (data["instance_id"], data["week_id"], data["partial_week"]) != (
        instance, week, metadata["partial_week"]
    ) or counts != (metadata["ne_cases"], metadata["breakdowns"], metadata["elective_cases"]):
        raise ValueError(f"Real multiweek metadata mismatch: {name}")

    loader = _RealMultiweekLoader(baseline, verbose=False).load()
    start = (week - 1) * 168
    window = loader.get_window_cases(start, start + 168)
    actual = data["elective_actual_block_hr"]
    if len(window) != len(actual) or {case.case_id for case in window} != actual.keys():
        raise ValueError(f"Real multiweek elective durations do not match {instance} W{week}")
    events = tuple(NEEvent(**event) for event in data["ne_events"])
    if any(not start <= e.arrival_abs_hr < start + 168
           or e.day_index != int(e.arrival_abs_hr // 24) for e in events):
        raise ValueError(f"Real multiweek arrival outside {instance} W{week}")
    breakdowns = tuple(map(tuple, data["breakdowns"]))
    if any(day // 7 + 1 != week or not 1 <= room <= 21 for day, room in breakdowns):
        raise ValueError(f"Real multiweek breakdown outside {instance} W{week}")

    return loader, WeekScenario(
        scenario_id=f"REAL_{instance}_W{week}", split="test", instance_id=instance,
        week_id=week, k=0, seed_entropy="real", ne_events=events, breakdowns=breakdowns,
        elective_actual_block_hr=MappingProxyType(actual),
    )
