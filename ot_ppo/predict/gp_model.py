"""Frozen Gaussian Process wrapper for tau_s (spec section 5.2-5.3).

Trained offline by ``tools/gp/train_gp.py`` and stored as ``models/gp/gp_tau.joblib``.
The environment only loads it and calls ``predict``; it never trains it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Order matters: it must be identical in collect_gp_data.py, train_gp.py and here.
GP_FEATURES = ["tau_plan", "tau_surg", "hour", "sunday", "sigma_ahead"]
Z95 = 1.96


class GPTauModel:
    def __init__(self, gp, scaler, feats: list[str]):
        if list(feats) != GP_FEATURES:
            raise ValueError(f"GP was trained on {feats}, code expects {GP_FEATURES}")
        self.gp = gp
        self.scaler = scaler
        self.feats = list(feats)

    @classmethod
    def load(cls, path: Path | str) -> "GPTauModel":
        import joblib

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"GP file not found: {path}. Run tools/gp/collect_gp_data.py then tools/gp/train_gp.py, "
                "or use Predictor(mode='plan') / mode='off'."
            )
        blob = joblib.load(path)
        return cls(blob["gp"], blob["scaler"], blob["feats"])

    def predict_tau(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (sd_log, tau_low, tau_mid, tau_high) in hours for a [n, 5] feature matrix (columns in GP_FEATURES order)."""
        m, sd = self.gp.predict(self.scaler.transform(np.asarray(X, dtype=float)), return_std=True)
        tau_mid = np.expm1(m)
        tau_low = np.maximum(0.0, np.expm1(m - Z95 * sd))
        tau_high = np.expm1(m + Z95 * sd)
        return sd, tau_low, np.maximum(0.0, tau_mid), np.maximum(0.0, tau_high)
