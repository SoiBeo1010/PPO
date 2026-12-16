"""Training & validation learning-curve visualization (`curves.png`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _moving_average(values: list[float], window: int = 10) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    out = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = arr[start : i + 1].mean()
    return out


def plot_curves(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    out_path: Path,
    seed: int,
    target_kl: float = 0.03,
    best_from: int = 0,
) -> None:
    """Save 8-panel training & validation learning curves to ``curves.png`` (x axis: weeks seen, P07b)."""
    fig, axes = plt.subplots(4, 2, figsize=(13, 14))
    u_tr = [r["weeks_seen"] for r in train_rows]

    # 1. Train return (raw + MA-10)
    ax = axes[0, 0]
    if u_tr:
        tr_ret = [r["return_mean"] for r in train_rows]
        ax.plot(u_tr, tr_ret, alpha=0.3, color="#1f77b4", label="train mean")
        ax.plot(u_tr, _moving_average(tr_ret, 10), color="#1f77b4", lw=2, label="MA(10)")
        ax.legend(fontsize=8)
    ax.set_title("Train Return")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    # 2. Val U / return
    ax = axes[0, 1]
    if val_rows:
        u_val = [r["weeks_seen"] for r in val_rows]
        use_u = "U" in val_rows[0]
        v_ret = np.asarray([r["U" if use_u else "return_mean"] for r in val_rows], dtype=float)
        v_sd = np.asarray([r["U_ci_half" if use_u else "return_std"] for r in val_rows], dtype=float)
        ax.plot(u_val, v_ret, "o-", color="#2ca02c", lw=2, label="val return")
        ax.fill_between(u_val, v_ret - v_sd, v_ret + v_sd, color="#2ca02c", alpha=0.12)
        score = np.where([r["update"] >= best_from for r in val_rows], -v_ret if use_u else v_ret, -np.inf)
        best_idx = int(np.argmax(score))
        ax.scatter([u_val[best_idx]], [v_ret[best_idx]], color="red", zorder=5, label=f"best u={val_rows[best_idx]['update']}")
        ax.legend(fontsize=8)
    ax.set_title("Val U (minutes, mean and 95% CI)" if val_rows and "U" in val_rows[0] else "Val Return (mean +/- sd)")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    # 3. Reward components on val (fallback train)
    ax = axes[1, 0]
    src = val_rows if val_rows else train_rows
    u_src = [r["weeks_seen"] for r in src]
    if u_src:
        ax.plot(u_src, [r["r_ot_mean"] for r in src], "o-", label="R_OT (hr)")
        if "r_move_penalty_mean" in src[0]:
            ax.plot(u_src, [r["r_move_penalty_mean"] for r in src], "s-", label="R_move_penalty (hr, weighted)")
        else:
            ax.plot(u_src, [r["r_cl_mean"] for r in src], "s-", label="R_CL (hr)")
        ax.plot(u_src, [r.get("r_w_mean", 0.0) for r in src], "^-", label="R_W (hr, weighted)")
        ax.legend(fontsize=8)
    ax.set_title("Val Reward Components" if val_rows else "Train Reward Components")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    # 4. Wait W on val
    ax = axes[1, 1]
    if val_rows:
        u_val = [r["weeks_seen"] for r in val_rows]
        ax.plot(u_val, [r["w_mean_min"] for r in val_rows], "o-", label="W mean (ep)")
        ax.plot(u_val, [r["w_ppo_p95_min"] for r in val_rows], "s--", label="W p95 (PPO)")
        ax.legend(fontsize=8)
    ax.set_title("Val Wait Time W (min)")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    # 5. Entropy
    ax = axes[2, 0]
    if u_tr:
        ax.plot(u_tr, [r["entropy"] for r in train_rows], color="#9467bd")
    ax.set_title("Policy Entropy")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    # 6. approx_kl
    ax = axes[2, 1]
    if u_tr:
        ax.plot(u_tr, [r["approx_kl"] for r in train_rows], color="#d62728")
        ax.axhline(target_kl, color="black", linestyle="--", lw=1, label=f"target_kl={target_kl}")
        ax.legend(fontsize=8)
    ax.set_title("Approx KL")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    # 7. Value loss
    ax = axes[3, 0]
    if u_tr:
        ax.plot(u_tr, [r["value_loss"] for r in train_rows], color="#ff7f0e")
    ax.set_title("Value Loss (MSE)")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    # 8. Explained variance
    ax = axes[3, 1]
    if u_tr:
        ax.plot(u_tr, [r["explained_variance"] for r in train_rows], color="#8c564b")
        ax.axhline(0.0, color="black", linestyle=":", lw=1)
    ax.set_title("Explained Variance")
    ax.set_xlabel("Weeks seen")
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"OR-PPO Training Curves (seed={seed})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
