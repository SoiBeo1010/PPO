"""Spot-level Gaussian Process wrapper for free-window start times (Prompt 08B + 08B2)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.linalg import eigh, solve_triangular

from ot_ppo import config
from ot_ppo.predict.pwait.spot_windows import Window

GP_SPOT_FEATURES = ["tau_plan", "n_ahead", "sigma_ahead", "overdue", "hour", "sunday"]
DEFAULT_GP_SPOT_PATH = config.MODELS_DIR / "gp_spot" / "gp_spot_tau.joblib"


def build_spot_feature_matrix(windows: Sequence[Window], t: float) -> np.ndarray:
    """Build [N, 6] matrix in ``GP_SPOT_FEATURES`` order for ``windows`` at time ``t``."""
    if not windows:
        return np.zeros((0, len(GP_SPOT_FEATURES)), dtype=float)
    day = int(math.floor(t / 24.0))
    hour = float(t - 24.0 * day)
    sunday = 1.0 if (day % 7 == 6) else 0.0
    rows = [
        [
            float(w.a_plan - t),
            float(w.n_ahead),
            float(w.sigma_ahead),
            float(w.overdue),
            hour,
            sunday,
        ]
        for w in windows
    ]
    return np.asarray(rows, dtype=float)


def build_spot_feature_matrix_arrays(
    a_plan: np.ndarray,
    n_ahead: np.ndarray,
    sigma_ahead: np.ndarray,
    overdue: np.ndarray,
    t: float,
) -> np.ndarray:
    """Array-native equivalent of ``build_spot_feature_matrix`` (zero Window objects)."""
    n = len(a_plan)
    if n == 0:
        return np.zeros((0, len(GP_SPOT_FEATURES)), dtype=np.float64)
    day = int(math.floor(t / 24.0))
    hour = float(t - 24.0 * day)
    sunday = 1.0 if (day % 7 == 6) else 0.0
    X = np.empty((n, 6), dtype=np.float64)
    X[:, 0] = a_plan - t
    X[:, 1] = n_ahead
    X[:, 2] = sigma_ahead
    X[:, 3] = overdue
    X[:, 4] = hour
    X[:, 5] = sunday
    return X


class GPSpotModel:
    def __init__(self, gp, scaler, feats: list[str], kappa: float):
        if list(feats) != GP_SPOT_FEATURES:
            raise ValueError(f"Spot GP was trained on {feats}, code expects {GP_SPOT_FEATURES}")
        self.gp = gp
        self.scaler = scaler
        self.feats = list(feats)
        self.kappa = float(kappa)

        # Cache numpy arrays for predict_fast (08B2 4b)
        self._sc_mean = np.asarray(scaler.mean_, dtype=np.float64)
        self._sc_scale = np.asarray(scaler.scale_, dtype=np.float64)
        self._L = np.asarray(gp.L_, dtype=np.float64)
        self._alpha = np.asarray(gp.alpha_, dtype=np.float64).reshape(-1)
        self._X_train = np.asarray(gp.X_train_, dtype=np.float64)
        self._y_mean = float(gp._y_train_mean)
        self._y_std = float(gp._y_train_std)
        # Check if kernel is ConstantKernel * RBF(ARD) + WhiteKernel so we can compute K via fast BLAS dgemm
        self._use_ard_fast = self._init_ard_params(gp.kernel_)
        self._variance_basis = self._build_variance_basis() if self._use_ard_fast else None

    def _build_variance_basis(self):
        """Cache the non-negligible correction to the inverse noise diagonal."""
        if np.ndim(self.gp.alpha) != 0 or self._noise <= 0:
            return None
        ridge = self._noise + float(self.gp.alpha)
        n = len(self._alpha)
        eps = np.finfo(np.float64).eps
        # Avoid cancellation in a nearly noiseless model.
        if ridge <= 0 or eps*n*self._c_val**2/ridge > 1e-10:
            return None
        # For signal Gram G and train/query covariance k, k'G^+k <= c.
        # Omitting inverse corrections for eigenvalues <= ridge*sqrt(eps)
        # thus changes the variance by at most c*eps (in normalized units).
        values, vectors = eigh(self.gp.kernel_.k1(self._X_train), check_finite=False)
        keep = values > ridge * np.sqrt(eps)
        if keep.sum() >= n // 4:
            return None
        self._ridge = ridge
        return np.ascontiguousarray(vectors[:, keep] * np.sqrt(values[keep] / (values[keep] + ridge)))

    def _init_ard_params(self, kernel) -> bool:
        try:
            k_prod = kernel.k1
            k_white = kernel.k2
            const_val = float(k_prod.k1.constant_value)
            ls = np.asarray(k_prod.k2.length_scale, dtype=np.float64)
            noise = float(k_white.noise_level)
            if ls.shape == (self._X_train.shape[1],) and np.all(ls > 0):
                self._c_val = const_val
                self._inv_ls = 1.0 / ls
                self._noise = noise
                self._X_tr_scaled = np.ascontiguousarray(self._X_train * self._inv_ls)
                self._X_tr_sq = np.sum(self._X_tr_scaled * self._X_tr_scaled, axis=1)
                self._inv_scale_ls = np.ascontiguousarray(self._inv_ls / self._sc_scale)
                return True
        except Exception:
            pass
        return False

    @classmethod
    def load(cls, path: Path | str | None = None) -> "GPSpotModel":
        import joblib

        p = Path(path) if path is not None else DEFAULT_GP_SPOT_PATH
        if not p.exists():
            raise FileNotFoundError(
                f"Spot GP file not found: {p}. Run tools/gp_spot/collect_gp_spot_data.py "
                "then tools/gp_spot/train_gp_spot.py."
            )
        blob = joblib.load(p)
        return cls(blob["gp"], blob["scaler"], blob["feats"], blob["kappa"])

    def predict_fast(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact GP mean and std in log1p(tau) space matching ``gp.predict(..., return_std=True)``."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.shape[0] == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z
        X_sc = (X_arr - self._sc_mean) / self._sc_scale
        if self._use_ard_fast:
            Xs = X_sc * self._inv_ls
            x_sq = np.sum(Xs * Xs, axis=1, keepdims=True)
            sqdist = Xs @ self._X_tr_scaled.T
            sqdist *= -2.0
            sqdist += self._X_tr_sq
            sqdist += x_sq
            np.maximum(sqdist, 0.0, out=sqdist)
            sqdist *= -0.5
            K_trans = np.exp(sqdist, out=sqdist)
            K_trans *= self._c_val
            diag_k = np.full(X_arr.shape[0], self._c_val + self._noise, dtype=np.float64)
        else:
            K_trans = self.gp.kernel_(X_sc, self._X_train)
            diag_k = self.gp.kernel_.diag(X_sc)

        y_mean = self._y_std * (K_trans @ self._alpha) + self._y_mean
        if self._variance_basis is None:
            V = solve_triangular(self._L, K_trans.T, lower=True, check_finite=False)
            y_var = diag_k - np.einsum("ij,ij->j", V, V)
        else:
            projected = K_trans @ self._variance_basis
            reduction = (np.einsum("ij,ij->i", K_trans, K_trans)
                         - np.einsum("ij,ij->i", projected, projected)) / self._ridge
            y_var = diag_k - reduction
        np.maximum(y_var, 0.0, out=y_var)
        sd = self._y_std * np.sqrt(y_var)
        return y_mean, sd

    def predict_spot(self, X: np.ndarray, deduplicate: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (m, sd, sd_prime) in log1p(tau) space, where sd_prime = kappa * sd.

        When ``deduplicate=True`` (default, 08B2 4a), identical feature vectors (rounded to 1e-6)
        are predicted only once.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z
        if deduplicate and n > 1:
            X_key = np.round(X_arr, 6)
            _, uniq_idx, inv_idx = np.unique(X_key, axis=0, return_index=True, return_inverse=True)
            m_u, sd_u = self.predict_fast(X_arr[uniq_idx])
            m = m_u[inv_idx]
            sd = sd_u[inv_idx]
        else:
            m, sd = self.predict_fast(X_arr)
        return m, sd, self.kappa * sd
