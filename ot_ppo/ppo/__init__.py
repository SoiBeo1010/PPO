"""PPO reinforcement learning agent, parallel rollout pool, kickstarting, and live logging.

Module map:
  - config_ppo.py : Hyperparameters (PPOConfig)
  - networks.py   : Masked Actor & mean/max-pool Critic (~133K parameters)
  - agent.py      : PPOAgent (act, evaluate_actions, PopArt value norm, checkpointing)
  - buffer.py     : RolloutBuffer with GAE & cached device tensors
  - kickstart.py  : Adaptive OpenHeu guide loss & schedule (u=1..100)
  - parallel.py   : Persistent multi-process RolloutPool for rollouts & validation
  - evaluate.py   : Deterministic validation/test evaluator
  - train.py      : Main training loop (run_training, CLI)
  - v9_run.py     : V9 data provenance, atomic state save/restore, validation CI summaries
  - schemas.py    : CSV log column definitions
  - plotting.py   : 8-panel training curve plotter (curves.png)
  - progress.py   : Live ASCII progress bars, progress.log, and live_status.json writer
"""

from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.ppo.networks import Actor, Critic
from ot_ppo.ppo.buffer import RolloutBuffer, compute_gae
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.evaluate import evaluate

__all__ = [
    "PPOConfig",
    "Actor",
    "Critic",
    "RolloutBuffer",
    "compute_gae",
    "PPOAgent",
    "evaluate",
]
