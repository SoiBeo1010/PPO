"""
ppo/agent.py – PPO Agent wrapping Actor, Critic, optimization and checkpointing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.ppo.networks import Actor, Critic


class PPOAgent:
    """
    Agent encapsulating Actor, Critic, optimizers, and inference logic.
    """

    def __init__(
        self,
        f_dim: int,
        d_dim: int,
        config: PPOConfig | None = None,
        device: str | torch.device = "cpu",
        n_strategies: int = 3,
    ):
        """``n_strategies``: actions per row (3 for the V9 tuples, 1 when a row is a complete plan)."""
        self.cfg = config or PPOConfig()
        self.device = torch.device(device)
        self.f_dim = f_dim
        self.d_dim = d_dim

        # Networks
        self.actor = Actor(f_dim=f_dim, d_dim=d_dim, n_strategies=n_strategies).to(self.device)
        self.critic = Critic(f_dim=f_dim, d_dim=d_dim).to(self.device)

        # Optimizers (Adam with eps=1e-5 per spec)
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=self.cfg.lr_actor, eps=self.cfg.adam_eps
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=self.cfg.lr_critic, eps=self.cfg.adam_eps
        )

        # Value-normalization statistics (see update_value_norm)
        self.vn_mu = 0.0
        self.vn_sigma = 1.0
        self.vn_init = False

        # Linear learning rate decay schedulers
        self.actor_scheduler = optim.lr_scheduler.LinearLR(
            self.actor_optimizer,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=self.cfg.n_updates,
        )
        self.critic_scheduler = optim.lr_scheduler.LinearLR(
            self.critic_optimizer,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=self.cfg.n_updates,
        )

    # ------------------------------------------------------------------
    # PopArt-style value normalization: critic outputs a normalized value; real value =
    # out * sigma + mu.  Stats are an EMA over rollout returns; the last linear layer is
    # rescaled whenever (mu, sigma) change so the real-unit predictions stay unchanged.
    # ------------------------------------------------------------------
    def denorm(self, v):
        return v * self.vn_sigma + self.vn_mu if self.cfg.value_norm else v

    def norm_targets(self, returns: torch.Tensor) -> torch.Tensor:
        if not self.cfg.value_norm:
            return returns
        return (returns - self.vn_mu) / self.vn_sigma

    def update_value_norm(self, returns: np.ndarray) -> None:
        if not self.cfg.value_norm or len(returns) == 0:
            return
        new_mu = float(np.mean(returns))
        new_sigma = max(float(np.std(returns)), 1e-2)
        if not self.vn_init:
            self.vn_mu, self.vn_sigma, self.vn_init = new_mu, new_sigma, True
            # critic is untrained: shift its output so it starts at the data mean/scale
            return
        b = self.cfg.value_norm_beta
        old_mu, old_sigma = self.vn_mu, self.vn_sigma
        mu = (1 - b) * old_mu + b * new_mu
        sigma = max((1 - b) * old_sigma + b * new_sigma, 1e-2)
        last = self.critic.head[-1]
        with torch.no_grad():
            last.weight.mul_(old_sigma / sigma)
            last.bias.copy_((old_sigma * last.bias + old_mu - mu) / sigma)
        self.vn_mu, self.vn_sigma = mu, sigma

    def act(
        self,
        obs: Dict[str, np.ndarray],
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """
        Select action for a single step.

        Parameters
        ----------
        obs : Dict with keys "rows", "row_valid", "disruption"
        action_mask : 1D array [Omega_max * 3]
        deterministic : If True, selects argmax valid action.

        Returns
        -------
        action : int
        log_prob : float
        value : float
        """
        self.actor.eval()
        self.critic.eval()

        with torch.no_grad():
            rows_arr = np.ascontiguousarray(obs["rows"], dtype=np.float32)
            rv_arr = np.ascontiguousarray(obs["row_valid"], dtype=np.int8)
            disr_arr = np.ascontiguousarray(obs["disruption"], dtype=np.float32)
            mask_arr = np.ascontiguousarray(action_mask, dtype=np.int8)

            t_rows = torch.from_numpy(rows_arr).to(self.device, non_blocking=False).unsqueeze(0)
            t_row_valid = torch.from_numpy(rv_arr).to(self.device, non_blocking=False).unsqueeze(0)
            t_disruption = torch.from_numpy(disr_arr).to(self.device, non_blocking=False).unsqueeze(0)
            t_mask = torch.from_numpy(mask_arr).to(self.device, non_blocking=False).unsqueeze(0)

            # Masked distribution
            dist, masked_logits = self.actor(t_rows, t_disruption, t_mask)

            if deterministic:
                action_t = torch.argmax(masked_logits, dim=-1)
            else:
                action_t = dist.sample()

            log_prob_t = dist.log_prob(action_t)
            value_t = self.denorm(self.critic(t_rows, t_row_valid, t_disruption))
            action = int(action_t.item())
            log_prob = float(log_prob_t.item())
            value = float(value_t.item())

        return action, log_prob, value

    def evaluate_actions(
        self,
        rows: torch.Tensor,
        row_valid: torch.Tensor,
        disruption: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        *,
        return_logits: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Evaluate log-probabilities, values, and entropy for a batch of actions.
        """
        dist, masked_logits = self.actor(rows, disruption, action_mask)
        log_probs = dist.log_prob(actions)
        entropy = Actor.compute_valid_entropy(masked_logits, action_mask)
        values = self.critic(rows, row_valid, disruption)
        if return_logits:
            return log_probs, values, entropy, masked_logits
        return log_probs, values, entropy

    def step_schedulers(self) -> None:
        """Step learning rate decay schedulers."""
        self.actor_scheduler.step()
        self.critic_scheduler.step()

    def save(self, path: Path | str, *, extra=None) -> None:
        """Save agent checkpoint."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_opt_state_dict": self.actor_optimizer.state_dict(),
                "critic_opt_state_dict": self.critic_optimizer.state_dict(),
                "f_dim": self.f_dim,
                "d_dim": self.d_dim,
                "vn_mu": self.vn_mu,
                "vn_sigma": self.vn_sigma,
                "vn_init": self.vn_init,
                **(extra or {}),
            },
            p,
        )

    def load(self, path: Path | str) -> "PPOAgent":
        """Load agent checkpoint."""
        p = Path(path)
        data = torch.load(p, map_location=self.device)
        self.actor.load_state_dict(data["actor_state_dict"])
        self.critic.load_state_dict(data["critic_state_dict"])
        self.vn_mu = float(data.get("vn_mu", 0.0))
        self.vn_sigma = float(data.get("vn_sigma", 1.0))
        self.vn_init = bool(data.get("vn_init", False))
        if "actor_opt_state_dict" in data:
            self.actor_optimizer.load_state_dict(data["actor_opt_state_dict"])
        if "critic_opt_state_dict" in data:
            self.critic_optimizer.load_state_dict(data["critic_opt_state_dict"])
        return self
