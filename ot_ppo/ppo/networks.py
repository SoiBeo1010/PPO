"""
ppo/networks.py – PyTorch Actor and Critic networks for OR-PPO.

Actor:
  Row input: x_i = [row_i || disruption], dimension F + D.
  MLP shared across all rows: (F + D) -> 128 -> 128 -> 3 (tanh).
  Output concatenated across rows to length Omega_max * 3.
  Action masking: invalid logits set to -1e8 before softmax (Huang & Ontañón, 2022).
  Entropy computed over valid actions only.
  Orthogonal init: gain sqrt(2) on hidden layers, 0.01 on output layer.

Critic:
  Row encoder: (F + D) -> 128 (tanh).
  Pooling over valid rows (row_valid == 1): mean-pool (128) + max-pool (128) = 256.
  Concatenate with disruption: dimension 256 + D.
  MLP: (256 + D) -> 128 -> 1 (tanh on hidden).
  Orthogonal init: gain sqrt(2) on hidden layers, 1.0 on output layer.
"""

from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _init_layer(layer: nn.Linear, gain: float = math.sqrt(2)) -> nn.Linear:
    """Initialize layer with orthogonal weights and zero bias."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)
    return layer


class Actor(nn.Module):
    """
    Policy network pi_theta(a | s).
    Shared MLP over each candidate row: (F + D) -> 128 -> 128 -> 3.
    """

    def __init__(self, f_dim: int, d_dim: int, n_strategies: int = 3):
        super().__init__()
        self.f_dim = f_dim
        self.d_dim = d_dim
        self.in_dim = f_dim + d_dim
        self.n_strategies = n_strategies

        self.net = nn.Sequential(
            _init_layer(nn.Linear(self.in_dim, 128), gain=math.sqrt(2)),
            nn.Tanh(),
            _init_layer(nn.Linear(128, 128), gain=math.sqrt(2)),
            nn.Tanh(),
            _init_layer(nn.Linear(128, self.n_strategies), gain=0.01),
        )

    def forward(
        self,
        rows: torch.Tensor,
        disruption: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Tuple[Categorical, torch.Tensor]:
        """
        Parameters
        ----------
        rows : Tensor [B, Omega_max, F]
        disruption : Tensor [B, D]
        action_mask : Tensor [B, Omega_max * 3]

        Returns
        -------
        dist : Categorical distribution with masked logits
        masked_logits : Tensor [B, Omega_max * 3]
        """
        B, omega_max, F = rows.shape
        # Expand disruption to [B, Omega_max, D]
        d_expanded = disruption.unsqueeze(1).expand(-1, omega_max, -1)
        # Concat along feature dim: [B, Omega_max, F + D]
        x = torch.cat([rows, d_expanded], dim=-1)

        # Shared MLP: [B, Omega_max, 3]
        row_logits = self.net(x)

        # Flatten across rows: [B, Omega_max * 3]
        flat_logits = row_logits.reshape(B, omega_max * self.n_strategies)

        # Action masking: set invalid actions to -1e8
        masked_logits = torch.where(
            action_mask > 0.5,
            flat_logits,
            torch.full_like(flat_logits, -1e8),
        )

        dist = Categorical(logits=masked_logits)
        return dist, masked_logits

    @staticmethod
    def compute_valid_entropy(
        masked_logits: torch.Tensor, action_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Shannon entropy over valid actions only:
        H(pi) = - sum_{a in A_valid} pi(a) * ln(pi(a)).
        Avoids NaN and gradient bleed into masked actions.
        """
        probs = torch.softmax(masked_logits, dim=-1)
        valid_probs = probs * (action_mask > 0.5).float()
        # Normalize slightly if sum is slightly off due to float precision
        prob_sum = valid_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        valid_probs = valid_probs / prob_sum

        log_probs = torch.log(valid_probs.clamp(min=1e-12))
        entropy = -(valid_probs * log_probs).sum(dim=-1)
        return entropy


class Critic(nn.Module):
    """
    Value network V_phi(s).
    Encodes rows with (F + D) -> 128 (tanh).
    Pools valid rows using both mean-pool and max-pool.
    Concatenates with disruption, then evaluates (256 + D) -> 128 -> 1.
    """

    def __init__(self, f_dim: int, d_dim: int):
        super().__init__()
        self.f_dim = f_dim
        self.d_dim = d_dim
        self.in_dim = f_dim + d_dim

        self.row_encoder = nn.Sequential(
            _init_layer(nn.Linear(self.in_dim, 128), gain=math.sqrt(2)),
            nn.Tanh(),
        )

        pooled_dim = 128 * 2  # mean-pool + max-pool
        critic_in = pooled_dim + d_dim

        self.head = nn.Sequential(
            _init_layer(nn.Linear(critic_in, 128), gain=math.sqrt(2)),
            nn.Tanh(),
            _init_layer(nn.Linear(128, 1), gain=1.0),
        )

    def forward(
        self,
        rows: torch.Tensor,
        row_valid: torch.Tensor,
        disruption: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        rows : Tensor [B, Omega_max, F]
        row_valid : Tensor [B, Omega_max]
        disruption : Tensor [B, D]

        Returns
        -------
        values : Tensor [B]
        """
        B, omega_max, F = rows.shape
        d_expanded = disruption.unsqueeze(1).expand(-1, omega_max, -1)
        x = torch.cat([rows, d_expanded], dim=-1)

        # Row embeddings: [B, Omega_max, 128]
        embeddings = self.row_encoder(x)

        # Mask invalid rows: row_valid shape [B, Omega_max, 1]
        valid_mask = (row_valid > 0.5).unsqueeze(-1)  # [B, Omega_max, 1]

        # 1. Mean-pool
        sum_pooled = (embeddings * valid_mask.float()).sum(dim=1)  # [B, 128]
        counts = valid_mask.float().sum(dim=1).clamp(min=1.0)      # [B, 1]
        mean_pooled = sum_pooled / counts                           # [B, 128]

        # 2. Max-pool (replace invalid entries with -1e8 before max)
        masked_embeddings = torch.where(
            valid_mask,
            embeddings,
            torch.full_like(embeddings, -1e8),
        )
        max_pooled = masked_embeddings.max(dim=1)[0]                # [B, 128]

        # Combine pooled features: [B, 256]
        pooled = torch.cat([mean_pooled, max_pooled], dim=-1)

        # Combine with disruption: [B, 256 + D]
        critic_input = torch.cat([pooled, disruption], dim=-1)

        # Value output: [B, 1] -> squeeze to [B]
        values = self.head(critic_input).squeeze(-1)
        return values
