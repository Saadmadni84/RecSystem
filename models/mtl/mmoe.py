"""Multi-gate Mixture-of-Experts (MMoE) Multi-Task Learning Architecture.

Paper: "Modeling Task Relationships in Multi-Task Learning with Multi-gate Mixture-of-Experts" (Google, KDD 2018)
Paper Link: https://dl.acm.org/doi/10.1145/3219819.3220007
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class MMoE(nn.Module):
    """Multi-gate Mixture-of-Experts (MMoE) Architecture.

    Uses task-specific gating networks over a shared pool of experts to allow
    different tasks to selectively leverage shared experts.

    Args:
        expert_num: Total number of shared expert networks.
        task_num: Number of task objectives.
        hidden_size: Hidden dimension size of experts and task towers.
        input_size: Input feature dimension size.
    """

    def __init__(
        self, expert_num: int, task_num: int, hidden_size: int, input_size: int
    ):
        super(MMoE, self).__init__()
        self.expert_num = expert_num
        self.task_num = task_num
        self.hidden_size = hidden_size
        self.input_size = input_size

        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_size, hidden_size),
                    nn.ReLU(),
                )
                for _ in range(expert_num)
            ]
        )

        # Task-specific gating networks
        self.gates = nn.ModuleList(
            [nn.Linear(input_size, expert_num) for _ in range(task_num)]
        )

        # Task-specific tower heads
        self.towers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, hidden_size // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_size // 2, 1),
                    nn.Sigmoid(),
                )
                for _ in range(task_num)
            ]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass for MMoE.

        Args:
            x: Input feature tensor of shape (batch_size, input_size).

        Returns:
            List of prediction tensors [task_1_pred, task_2_pred, ...], each of shape (batch_size, 1).
        """
        # Shape: (batch_size, expert_num, hidden_size)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)

        task_outputs = []
        for i in range(self.task_num):
            # Gate weights shape: (batch_size, expert_num, 1)
            gate_weights = F.softmax(self.gates[i](x), dim=-1).unsqueeze(-1)
            
            # Task representation shape: (batch_size, hidden_size)
            task_rep = torch.sum(gate_weights * expert_outputs, dim=1)
            
            # Task tower prediction shape: (batch_size, 1)
            task_pred = self.towers[i](task_rep)
            task_outputs.append(task_pred)

        return task_outputs
