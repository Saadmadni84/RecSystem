"""Customized Gate Control (CGC) Multi-Task Learning Architecture.

Paper: "Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations" (Tencent, RecSys 2020)
Paper Link: https://dl.acm.org/doi/10.1145/3383313.3412236
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class CGC(nn.Module):
    """Customized Gate Control (CGC).

    Separates shared experts and task-specific experts to mitigate negative transfer (seesaw phenomenon).

    Args:
        expert_list: List of task-specific expert counts per task, e.g. [2, 2].
        common_expert_num: Count of shared experts across all tasks.
        task_num: Number of task objectives.
        hidden_size: Hidden dimension size.
        input_size: Input feature vector dimension.
    """

    def __init__(
        self,
        expert_list: List[int],
        common_expert_num: int,
        task_num: int,
        hidden_size: int,
        input_size: int,
    ):
        super(CGC, self).__init__()
        self.expert_list = expert_list
        self.common_expert_num = common_expert_num
        self.task_num = task_num
        self.hidden_size = hidden_size
        self.input_size = input_size

        # Shared / Common Experts
        self.common_experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_size, hidden_size),
                    nn.ReLU(),
                )
                for _ in range(common_expert_num)
            ]
        )

        # Task-specific Experts
        self.specific_experts = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(input_size, hidden_size),
                            nn.ReLU(),
                        )
                        for _ in range(expert_list[i])
                    ]
                )
                for i in range(task_num)
            ]
        )

        # Task Gating Networks (selects from common + specific experts)
        self.gates = nn.ModuleList(
            [
                nn.Linear(input_size, common_expert_num + expert_list[i])
                for i in range(task_num)
            ]
        )

        # Task Towers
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
        """Forward pass for CGC.

        Args:
            x: Input feature tensor of shape (batch_size, input_size).

        Returns:
            List of prediction tensors per task.
        """
        # Shape: (batch_size, common_expert_num, hidden_size)
        common_out = torch.stack([exp(x) for exp in self.common_experts], dim=1)

        task_outputs = []
        for i in range(self.task_num):
            # Shape: (batch_size, specific_expert_num_i, hidden_size)
            specific_out = torch.stack(
                [exp(x) for exp in self.specific_experts[i]], dim=1
            )

            # Combined candidates for task i: (batch_size, total_task_i_experts, hidden_size)
            selected_experts = torch.cat([specific_out, common_out], dim=1)

            # Gate probabilities: (batch_size, total_task_i_experts, 1)
            gate_weights = F.softmax(self.gates[i](x), dim=-1).unsqueeze(-1)

            task_rep = torch.sum(gate_weights * selected_experts, dim=1)
            task_pred = self.towers[i](task_rep)
            task_outputs.append(task_pred)

        return task_outputs
