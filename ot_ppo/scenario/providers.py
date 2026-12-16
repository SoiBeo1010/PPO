"""Bank-only scenario provider for the v8 weekly environment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from ot_ppo import config
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.ne_runtime import load_ne_runtime
from ot_ppo.scenario.schema import NEEvent, WeekScenario


class FileScenarioProvider:
    def __init__(self, bank_dir: Path | str):
        self.bank_dir = Path(bank_dir)
        self._loaded_split: str | None = None
        self._bank_rows: dict[str, WeekScenario] = {}
        self._train_order: list[str] = []
        self._train_queue: list[str] = []
        self._bank_pass = 0
        self.instance_queues = {}
        self.instance_passes = {}

    def load_bank(self, bank_dir: Path | str, split: str) -> "FileScenarioProvider":
        bank_dir = Path(bank_dir)
        meta_path = bank_dir / "bank_meta.json"
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)

        names = (
            f"scenarios_{split}.csv",
            f"ne_cases_{split}.csv",
            f"breakdowns_{split}.csv",
            f"elective_actual_{split}.csv",
        )
        for name in names:
            path = bank_dir / name
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            expected_hash = meta["file_hashes"].get(name)
            if expected_hash is None or actual_hash != expected_hash:
                raise ValueError(f"Bank hash mismatch for {name}")

        scenarios = pd.read_csv(bank_dir / f"scenarios_{split}.csv")
        ne_cases = pd.read_csv(bank_dir / f"ne_cases_{split}.csv")
        breakdowns = pd.read_csv(bank_dir / f"breakdowns_{split}.csv")
        elective = pd.read_csv(bank_dir / f"elective_actual_{split}.csv")
        ne_params = load_ne_params(config.NE_PARAMS_FILE)
        is_v9 = meta.get("bank_version") == 9
        if is_v9:
            published = load_ne_runtime()
            if published["simulation_params_sha256"] != meta["simulation_params_sha256"]:
                raise ValueError("Bank simulation parameters hash mismatch")
            duration_params = published["specialties"]
        else:
            duration_params = ne_params.surgery_duration["by_specialty"]
        loaded_rows = {}

        ne_groups = dict(tuple(ne_cases.groupby("scenario_id", sort=False)))
        breakdown_groups = dict(tuple(breakdowns.groupby("scenario_id", sort=False)))
        elective_groups = dict(tuple(elective.groupby("scenario_id", sort=False)))

        for row in scenarios.itertuples(index=False):
            sid = str(row.scenario_id)
            events = []
            ne_group = ne_groups.get(sid, ne_cases.iloc[:0])
            for ne in ne_group.sort_values("arrival_abs_hr").itertuples(index=False):
                specialty = int(ne.specialty)
                params = duration_params[str(specialty)]
                events.append(NEEvent(
                    case_id=str(ne.case_id),
                    time_hr=float(ne.arrival_hr_of_day),
                    specialty=specialty,
                    mu=float(params["mu"]),
                    sigma=float(params["sigma"]),
                    duration_expected_hr=float(ne.dur_expected_hr),
                    setup_hr=float(ne.setup_hr),
                    cleanup_hr=float(ne.cleanup_hr),
                    duration_actual_hr=float(ne.actual_block_hr - ne.setup_hr - ne.cleanup_hr),
                    arrival_abs_hr=float(ne.arrival_abs_hr),
                    day_index=int(ne.day_index),
                    source=str(ne.source),
                ))
            broken = tuple(
                (int(b.day_index), int(b.or_id))
                for b in breakdown_groups.get(sid, pd.DataFrame()).itertuples(index=False)
            )
            actual_map = MappingProxyType({
                str(e.case_id): float(e.actual_block_hr)
                for e in elective_groups.get(sid, pd.DataFrame()).itertuples(index=False)
            })
            loaded_rows[sid] = WeekScenario(
                scenario_id=sid,
                split=str(row.split),
                instance_id=str(row.instance_id),
                week_id=int(row.week_id),
                k=int(row.k),
                seed_entropy=str(row.seed_entropy),
                ne_events=tuple(events),
                breakdowns=broken,
                elective_actual_block_hr=actual_map,
                chain_id=str(row.chain_id) if is_v9 else None,
                bank_version=9 if is_v9 else 8,
            )

        self._bank_rows = loaded_rows
        self.bank_dir = bank_dir
        self._loaded_split = split
        self.instance_queues = {}
        self.instance_passes = {}
        self._train_order = list(
            scenarios.sort_values(["instance_id", *(["chain_id"] if is_v9 else []), "week_id", "k"])["scenario_id"].astype(str)
        )
        self._train_queue = []
        self._bank_pass = 0
        return self

    def get(self, split: str, instance_id: str, week_id: int, k: int, *,
            chain_id: str | None = None) -> WeekScenario:
        if split != self._loaded_split:
            raise RuntimeError(f"Provider loaded split {self._loaded_split}, not {split}")
        matches = [
            s for s in self._bank_rows.values()
            if s.split == split and s.instance_id == instance_id and s.week_id == week_id and s.k == k
            and (chain_id is None or s.chain_id == chain_id)
        ]
        if len(matches) != 1:
            raise KeyError(f"No unique scenario for {split}/{instance_id}/week{week_id}/k{k}")
        return matches[0]

    def iter_split(self, split: str):
        if split != self._loaded_split:
            raise RuntimeError(f"Provider loaded split {self._loaded_split}, not {split}")
        for sid in self._train_order:
            yield self._bank_rows[sid]

    def sample_train(self, rng: np.random.Generator) -> WeekScenario:
        if self._loaded_split != "train":
            raise RuntimeError("sample_train requires train split")
        if not self._train_queue:
            self._train_queue = list(self._train_order)
            rng.shuffle(self._train_queue)
            self._bank_pass += 1
        return self._bank_rows[self._train_queue.pop()]

    @property
    def bank_pass(self) -> int:
        return self._bank_pass

    def sample_train_rollout(self, rng, per_instance=8):
        """Take a balanced rollout from independent without-replacement queues."""
        if self._loaded_split != "train" or per_instance < 1:
            raise ValueError("A balanced rollout requires a loaded train bank and a positive quota")
        selected = []
        for instance in ("I0", "I1", "I2", "I3"):
            queue = self.instance_queues.setdefault(instance, [])
            drawn = []
            while len(drawn) < per_instance:
                if not queue:
                    ids = [sid for sid in self._train_order if self._bank_rows[sid].instance_id == instance]
                    if len(ids) < per_instance:
                        raise ValueError(f"Too few train weeks for {instance}")
                    rng.shuffle(ids)
                    # At a pass boundary defer IDs already used in this rollout.
                    queue.extend([sid for sid in ids if sid in drawn] + [sid for sid in ids if sid not in drawn])
                    self.instance_passes[instance] = self.instance_passes.get(instance, 0) + 1
                drawn.append(queue.pop())
            selected.extend(drawn)
        rng.shuffle(selected)
        return [self._bank_rows[sid] for sid in selected]
