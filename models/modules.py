"""Reusable PyTorch neural network modules for recommendation architectures.

Includes:
- Dice activation function (Deep Interest Network)
- ActivationUnit (Attention mechanism for DIN/SIM/ETA)
- AIT (Adaptive Information Transfer for AITM)
- AUGRUCell & Auxiliary Network (Deep Interest Evolution Network)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class Dice(nn.Module):
    """Data-Adaptive Activation Function (Dice) proposed in the DIN paper.

    Adapts activation thresholds according to input feature distribution.
    Formula: f(x) = p(x) * x + (1 - p(x)) * alpha * x
    where p(x) = 1 / (1 + exp(-(x - E[x]) / sqrt(Var[x] + eps)))
    """

    def __init__(self, emb_size: int, dim: int = -1, eps: float = 1e-8):
        super(Dice, self).__init__()
        self.dim = dim
        self.eps = eps
        self.alpha = nn.Parameter(torch.zeros(emb_size))
        self.bn = nn.BatchNorm1d(emb_size, eps=self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x_p = self.bn(x)
        else:
            x_perm = x.permute(0, 2, 1)
            x_p = self.bn(x_perm).permute(0, 2, 1)

        p = torch.sigmoid(x_p)
        return p * x + (1.0 - p) * self.alpha * x


class ActivationUnit(nn.Module):
    """Attention Activation Unit for DIN / SIM / ETA.

    Computes soft attention weights between target items and user historical behavior items.
    """

    def __init__(self, embedding_dim: int):
        super(ActivationUnit, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim * 4, 80),
            Dice(80),
            nn.Linear(80, 40),
            Dice(40),
            nn.Linear(40, 1),
        )

    def forward(self, history_item: torch.Tensor, target_item: torch.Tensor) -> torch.Tensor:
        """Compute attention weights.

        Args:
            history_item: Tensor of shape (batch_size, embedding_dim) or (embedding_dim,)
            target_item: Tensor of shape (batch_size, embedding_dim) or (embedding_dim,)

        Returns:
            Attention weights tensor of shape (batch_size, 1) or scalar.
        """
        if history_item.dim() == 1:
            history_item = history_item.unsqueeze(0)
        if target_item.dim() == 1:
            target_item = target_item.unsqueeze(0)

        elementwise_sub = history_item - target_item
        elementwise_mul = history_item * target_item

        concat_feature = torch.cat(
            [history_item, target_item, elementwise_sub, elementwise_mul], dim=-1
        )
        attention_score = self.fc(concat_feature)
        return torch.sigmoid(attention_score)


class AIT(nn.Module):
    """Adaptive Information Transfer (AIT) Module for Multi-Task Learning (AITM).

    Transfers target representation dynamically between sequential conversion stages.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super(AIT, self).__init__()
        self.W_p = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_q = nn.Linear(input_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
        self.fc = nn.Linear(input_dim, input_dim)

    def forward(self, p: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for Adaptive Information Transfer.

        Args:
            p: Representation tensor from predecessor task.
            q: Representation tensor from current task.

        Returns:
            Tuple of (fused representation z, updated state tensor p).
        """
        # Attention score computation
        score = self.v(torch.tanh(self.W_p(p) + self.W_q(q)))
        alpha = torch.sigmoid(score)

        # Gated fusion
        p_next = alpha * p + (1.0 - alpha) * q
        z = F.relu(self.fc(p_next))
        return z, p_next


class AUGRUCell(nn.Module):
    """Attentive Update Gate Recurrent Unit (AUGRU) Cell for DIEN.

    Incorporates attention scores directly into the GRU update gate logic.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super(AUGRUCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_r = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_z = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_h = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(
        self, x: torch.Tensor, h_prev: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        """Forward step for AUGRUCell.

        Args:
            x: Input tensor at current timestep (batch_size, input_size).
            h_prev: Previous hidden state (batch_size, hidden_size).
            a: Attention score (batch_size, 1).

        Returns:
            Updated hidden state (batch_size, hidden_size).
        """
        concat = torch.cat([x, h_prev], dim=-1)

        r = torch.sigmoid(self.W_r(concat))
        z = torch.sigmoid(self.W_z(concat))

        concat_reset = torch.cat([x, r * h_prev], dim=-1)
        h_tilde = torch.tanh(self.W_h(concat_reset))

        # Modulate update gate with attention score 'a'
        z_hat = a * z
        h_new = (1.0 - z_hat) * h_prev + z_hat * h_tilde
        return h_new
