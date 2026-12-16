"""
ppo/config_ppo.py – Hyperparameters and configuration for PPO training & evaluation (v8 6.2).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
LOGS_DIR = PROJECT_ROOT / "results" / "step6_ppo_training"
CHECKPOINTS_DIR = PROJECT_ROOT / "models" / "ppo"

# Provider and predict settings (v8 4.0, 6.2)
TRAIN_PROVIDER = "MC_BANK"
PREDICT_MODE = "pwait"  # Prompt 08B: P_wait state (F = 11, D = 202); legacy "gp" = F 13, D 337
RISK_PROFILE = False
PREDICT_LOG = False

# Hyperparameters matching v8 6.2
GAMMA = 1.0   # reward v3: undiscounted, finite weekly episode; sum of R_t = -[U(S_T) - U(S_0)]/60
LAMBDA = 0.95  # reward v3: GAE lambda
CLIP_EPS = 0.2
ENTROPY_COEF = 0.01
LR_ACTOR = 3e-4
LR_CRITIC = 1e-3
ADAM_EPS = 1e-5
K_EPOCHS = 4
MINIBATCH_SIZE = 256
EPISODES_PER_UPDATE = 32  # reward v3: ~62 decisions/week -> ~1.984 transitions per update
N_UPDATES = 150          # reward v3: 150 x 32 = 4.800 weeks
LR_END_FACTOR = 0.1      # reward v3: final LR = 10% of the initial LR (linear decay)
TARGET_KL = 0.03
GRAD_CLIP_NORM = 0.5
NORMALIZE_ADVANTAGE = True
EVAL_EVERY = 25          # evaluate every 25 updates; total 150 x 32 = 4.800 weeks, ~297.600 steps
SEEDS = [0, 1, 2]
KICKSTART_FULL_GAP = 0.05


@dataclass
class PPOConfig:
    """Container for PPO configuration matching v8 Section 6.2."""

    train_provider: str = TRAIN_PROVIDER
    deterministic_gp: bool = False
    predict_mode: str = PREDICT_MODE
    risk_profile: bool = RISK_PROFILE
    predict_log: bool = PREDICT_LOG
    gamma: float = GAMMA
    lam: float = LAMBDA
    clip_eps: float = CLIP_EPS
    entropy_coef: float = ENTROPY_COEF
    lr_actor: float = LR_ACTOR
    lr_critic: float = LR_CRITIC
    adam_eps: float = ADAM_EPS
    k_epochs: int = K_EPOCHS
    minibatch_size: int = MINIBATCH_SIZE
    episodes_per_update: int = EPISODES_PER_UPDATE
    n_updates: int = N_UPDATES
    target_kl: float = TARGET_KL
    grad_clip_norm: float = GRAD_CLIP_NORM
    normalize_advantage: bool = NORMALIZE_ADVANTAGE
    eval_every: int = EVAL_EVERY
    lr_end_factor: float = LR_END_FACTOR
    value_norm: bool = True          # PopArt-style critic target normalization
    value_norm_beta: float = 0.1     # EMA rate of (mu, sigma) per update
    # Kickstarting by the Open heuristic (ppo/kickstart.py); off = plain PPO
    kickstart: bool = False
    kickstart_hold: int = 75         # ceiling = 1 up to this update
    kickstart_end: int = 100         # ceiling reaches 0 at this update
    kickstart_keep: float = 0.8      # c_tb keeps 80% of its old value, takes 20% of the new c
    kickstart_full_gap: float = KICKSTART_FULL_GAP  # relative cost gap at which c reaches 1
    seeds: list[int] = field(default_factory=lambda: list(SEEDS))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
