"""A shared residual scorer on the frozen audible and visible logits."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class OffscreenMLP(nn.Module):
    """Add a learned correction to logit(sigmoid(z_a) * (1 - sigmoid(z_v)))."""

    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, z_a: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        z_a, z_v = z_a.float(), z_v.float()
        log_p = F.logsigmoid(z_a) + F.logsigmoid(-z_v)
        log_p = log_p.clamp(max=-1e-7)
        base_logit = log_p - torch.log(-torch.expm1(log_p))
        delta = self.residual(torch.stack((z_a, z_v), dim=-1)).squeeze(-1)
        return base_logit + delta

    @torch.no_grad()
    def scores(self, z_a: np.ndarray, z_v: np.ndarray) -> np.ndarray:
        return self(torch.from_numpy(z_a), torch.from_numpy(z_v)).sigmoid().numpy()
