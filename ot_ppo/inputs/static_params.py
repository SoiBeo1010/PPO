"""
data/static_params.py – Load and expose static matrices from StaticParameters.xlsx.

Matrix orientations (confirmed by cross-check with baseline data):
  MemberOf  : shape (133, 27) surgeons × specialties  [0-based indices]
  Equipped  : shape (27, 21)  specialties × ORs        [0-based indices]
  Avail_Morn: shape (7, 133)  day-of-week × surgeons   [0-based indices]
  Avail_Aft : shape (7, 133)  day-of-week × surgeons   [0-based indices]

The raw Excel sheets have:
  MemberOf  raw shape (134, 28): row 0 = header, col 0 = surgeon index; data at [1:, 1:]
  Equipped  raw shape (27, 21) : no header; data = full matrix
  Avail_Morn/Aft raw shape (7, 133): no header; data = full matrix
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from ot_ppo import config


class StaticParams:
    """
    Container for all static boolean matrices.

    Attributes
    ----------
    member_of  : np.ndarray bool [N_SURGEON, N_SPECIALTY]
    equipped   : np.ndarray bool [N_SPECIALTY, N_OR]
    avail_morn : np.ndarray bool [7, N_SURGEON]
    avail_aft  : np.ndarray bool [7, N_SURGEON]
    n_surgeon  : int
    """

    def __init__(self, path: Path | str | None = None, verbose: bool = True):
        self._path = Path(path) if path is not None else config.STATIC_PARAMS_FILE
        self._verbose = verbose
        self.member_of: np.ndarray | None = None
        self.equipped: np.ndarray | None = None
        self.avail_morn: np.ndarray | None = None
        self.avail_aft: np.ndarray | None = None
        self.n_surgeon: int | None = None
        # Pure-Python O(1) lookup caches (populated in load())
        self._member_py: tuple[tuple[bool, ...], ...] | None = None
        self._equipped_py: tuple[tuple[bool, ...], ...] | None = None
        self._morn_py: tuple[tuple[bool, ...], ...] | None = None
        self._aft_py: tuple[tuple[bool, ...], ...] | None = None
        self._qual_surg_py: tuple[tuple[int, ...], ...] | None = None
        self._eq_ors_py: tuple[tuple[int, ...], ...] | None = None
        self._tuple_sets_py: dict[tuple[int, bool], tuple[tuple[int, int], ...]] = {}
        self._morn_arr: np.ndarray | None = None
        self._aft_arr: np.ndarray | None = None

    def load(self) -> "StaticParams":
        """Read all four sheets, print shapes, assert dimensions."""
        # ---- MemberOf ------------------------------------------------
        raw_mo = pd.read_excel(self._path, sheet_name="MemberOf", header=None)
        # row 0 = "Specialty 1 .. 27" header; col 0 = surgeon 1-index
        # data: rows 1..133, cols 1..27
        mo_data = raw_mo.iloc[1:, 1:].values.astype(float)
        member_of = (mo_data == 1).astype(bool)

        # ---- Equipped ------------------------------------------------
        raw_eq = pd.read_excel(self._path, sheet_name="Equipped", header=None)
        equipped = (raw_eq.values.astype(float) == 1).astype(bool)

        # ---- Avail_Morn ---------------------------------------------
        raw_am = pd.read_excel(self._path, sheet_name="Avail_Morn", header=None)
        avail_morn = (raw_am.values.astype(float) == 1).astype(bool)

        # ---- Avail_Aft -----------------------------------------------
        raw_af = pd.read_excel(self._path, sheet_name="Avail_Aft", header=None)
        avail_aft = (raw_af.values.astype(float) == 1).astype(bool)

        if self._verbose:
            print(f"[StaticParams] MemberOf  raw={raw_mo.shape}  → data={member_of.shape}")
            print(f"[StaticParams] Equipped  shape={equipped.shape}")
            print(f"[StaticParams] Avail_Morn shape={avail_morn.shape}")
            print(f"[StaticParams] Avail_Aft  shape={avail_aft.shape}")
            print(f"[StaticParams] MemberOf first 3 rows:\n{raw_mo.iloc[:3, :5].to_string()}")
            print(f"[StaticParams] Equipped first 3 rows:\n{raw_eq.iloc[:3, :5].to_string()}")

        # ---- Assert dimensions ----------------------------------------
        n_surg, n_spec = member_of.shape
        assert n_spec == config.N_SPECIALTY, \
            f"MemberOf: expected {config.N_SPECIALTY} specialties, got {n_spec}"
        assert equipped.shape == (config.N_SPECIALTY, config.N_OR), \
            f"Equipped: expected ({config.N_SPECIALTY}, {config.N_OR}), got {equipped.shape}"
        assert avail_morn.shape[0] == 7, \
            f"Avail_Morn: expected 7 DOW rows, got {avail_morn.shape[0]}"
        assert avail_aft.shape[0] == 7, \
            f"Avail_Aft: expected 7 DOW rows, got {avail_aft.shape[0]}"
        assert avail_morn.shape[1] == n_surg, \
            f"Avail_Morn surgeon dim {avail_morn.shape[1]} != MemberOf surgeon dim {n_surg}"
        assert avail_aft.shape[1] == n_surg, \
            f"Avail_Aft surgeon dim {avail_aft.shape[1]} != MemberOf surgeon dim {n_surg}"

        if self._verbose:
            print(f"[StaticParams] n_surgeon={n_surg} (config expects {config.EXPECTED_N_SURGEON})")
            if n_surg != config.EXPECTED_N_SURGEON:
                print(f"  WARNING: n_surgeon mismatch! Got {n_surg}, config says {config.EXPECTED_N_SURGEON}")

        self.member_of = member_of
        self.equipped = equipped
        self.avail_morn = avail_morn
        self.avail_aft = avail_aft
        self.n_surgeon = n_surg
        self._build_fast_caches()
        return self

    def _build_fast_caches(self) -> None:
        """Build 1-based pure-Python tuple tables + contiguous int8 Numba arrays."""
        n_surg = self.n_surgeon
        n_spec = config.N_SPECIALTY
        n_or = config.N_OR
        # [h][s] (1-based)
        self._member_py = (tuple([False] * (n_spec + 1)),) + tuple(
            (False,) + tuple(bool(self.member_of[h - 1, s - 1]) for s in range(1, n_spec + 1))
            for h in range(1, n_surg + 1)
        )
        # [s][r] (1-based)
        self._equipped_py = (tuple([False] * (n_or + 1)),) + tuple(
            (False,) + tuple(bool(self.equipped[s - 1, r - 1]) for r in range(1, n_or + 1))
            for s in range(1, n_spec + 1)
        )
        # [dow][h] (1-based)
        self._morn_py = tuple(
            (False,) + tuple(bool(self.avail_morn[dow, h - 1]) for h in range(1, n_surg + 1))
            for dow in range(7)
        )
        self._aft_py = tuple(
            (False,) + tuple(bool(self.avail_aft[dow, h - 1]) for h in range(1, n_surg + 1))
            for dow in range(7)
        )
        self._qual_surg_py = ((),) + tuple(
            tuple(int(i + 1) for i in np.where(self.member_of[:, s - 1])[0])
            for s in range(1, n_spec + 1)
        )
        self._eq_ors_py = ((),) + tuple(
            tuple(int(i + 1) for i in np.where(self.equipped[s - 1, :])[0])
            for s in range(1, n_spec + 1)
        )
        self._tuple_sets_py = {}
        # Contiguous 1-based int8 arrays for Numba JIT kernels: shape (7, n_surg + 1)
        morn_arr = np.zeros((7, n_surg + 1), dtype=np.int8)
        aft_arr = np.zeros((7, n_surg + 1), dtype=np.int8)
        morn_arr[:, 1:] = self.avail_morn.astype(np.int8)
        aft_arr[:, 1:] = self.avail_aft.astype(np.int8)
        self._morn_arr = np.ascontiguousarray(morn_arr)
        self._aft_arr = np.ascontiguousarray(aft_arr)

    # ------------------------------------------------------------------
    # Convenience accessors (all use 1-based IDs internally)
    # ------------------------------------------------------------------

    def surgeon_qualifies(self, surgeon_id: int, specialty_id: int) -> bool:
        """True if surgeon h (1-based) is qualified for specialty c (1-based)."""
        if self._member_py is not None:
            return self._member_py[surgeon_id][specialty_id]
        return bool(self.member_of[surgeon_id - 1, specialty_id - 1])

    def or_equipped(self, specialty_id: int, or_id: int) -> bool:
        """True if OR r (1-based) is equipped for specialty c (1-based)."""
        if self._equipped_py is not None:
            return self._equipped_py[specialty_id][or_id]
        return bool(self.equipped[specialty_id - 1, or_id - 1])

    def surgeon_avail_morn(self, dow: int, surgeon_id: int) -> bool:
        """True if surgeon h (1-based) has morning availability on day-of-week dow (0=Mon)."""
        if self._morn_py is not None:
            return self._morn_py[dow][surgeon_id]
        return bool(self.avail_morn[dow, surgeon_id - 1])

    def surgeon_avail_aft(self, dow: int, surgeon_id: int) -> bool:
        """True if surgeon h (1-based) has afternoon availability on day-of-week dow."""
        if self._aft_py is not None:
            return self._aft_py[dow][surgeon_id]
        return bool(self.avail_aft[dow, surgeon_id - 1])

    def qualified_surgeons(self, specialty_id: int) -> list[int]:
        """Return list of 1-based surgeon IDs qualified for specialty_id."""
        if self._qual_surg_py is not None:
            return list(self._qual_surg_py[specialty_id])
        idx = np.where(self.member_of[:, specialty_id - 1])[0]
        return (idx + 1).tolist()

    def equipped_ors(self, specialty_id: int) -> list[int]:
        """Return list of 1-based OR IDs equipped for specialty_id."""
        if self._eq_ors_py is not None:
            return list(self._eq_ors_py[specialty_id])
        idx = np.where(self.equipped[specialty_id - 1, :])[0]
        return (idx + 1).tolist()
