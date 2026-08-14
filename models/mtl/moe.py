"""Mixture-of-Experts (MoE) Multi-Task Learning Architecture.

Paper: "Modeling Task Relationships in Multi-Task Learning with Multi-gate Mixture-of-Experts" (KDD 2018)
Paper Link: https://dl.acm.org/doi/10.1145/3219819.3220007
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoE(nn.Module):
    """Single-Gate Mixture-of-Experts (MoE) Network.

    Args:
        expert_num: Number of shared expert networks.
        hidden_size: Hidden dimension of expert networks.
        input_size: Dimension size of input vector.
    """

    def __init__(self, expert_num: int, hidden_size: int, input_size: int):
        super(MoE, self).__init__()
        self.expert_num = expert_num
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_size, hidden_size),
                    nn.ReLU(),
                )
                for _ in range(expert_num)
            ]
        )

        self.gate = nn.Linear(input_size, expert_num)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for MoE model.

        Args:
            x: Input feature tensor of shape (batch_size, input_size).

        Returns:
            Output prediction tensor of shape (batch_size, 1).
        """
        # Shape: (batch_size, expert_num, hidden_size)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)

        # Gate probabilities shape: (batch_size, expert_num, 1)
        gate_weights = F.softmax(self.gate(x), dim=-1).unsqueeze(-1)

        # Weighted combination of experts: (batch_size, hidden_size)
        moe_output = torch.sum(gate_weights * expert_outputs, dim=1)

        logits = self.fc(moe_output)
        return torch.sigmoid(logits)
