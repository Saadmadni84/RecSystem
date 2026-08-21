"""Progressive Layered Extraction (PLE) Multi-Task Learning Architecture.

Paper: "Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations" (Tencent, RecSys 2020)
Paper Link: https://dl.acm.org/doi/10.1145/3383313.3412236
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class PLELayer(nn.Module):
    """Single Extraction Layer of Progressive Layered Extraction (PLE)."""

    def __init__(
        self,
        expert_list: List[int],
        common_expert_num: int,
        task_num: int,
        hidden_size: int,
        input_size: int,
        is_last_layer: bool = False,
    ):
        super(PLELayer, self).__init__()
        self.expert_list = expert_list
        self.common_expert_num = common_expert_num
        self.task_num = task_num
        self.is_last_layer = is_last_layer

        # Shared Experts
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

        # Task Gates
        self.task_gates = nn.ModuleList(
            [
                nn.Linear(input_size, common_expert_num + expert_list[i])
                for i in range(task_num)
            ]
        )

        # Shared Gate (only present if not the last layer)
        if not is_last_layer:
            total_experts = common_expert_num + sum(expert_list)
            self.common_gate = nn.Linear(input_size, total_experts)

    def forward(
        self, task_inputs: List[torch.Tensor], common_input: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Forward pass through PLE extraction layer.

        Args:
            task_inputs: List of tensors for each task input.
            common_input: Shared common feature tensor.

        Returns:
            Tuple of (next_task_inputs, next_common_input).
        """
        # Shared expert outputs: (batch_size, common_expert_num, hidden_size)
        common_outs = torch.stack(
            [exp(common_input) for exp in self.common_experts], dim=1
        )

        specific_outs_list = []
        for i in range(self.task_num):
            outs = torch.stack(
                [exp(task_inputs[i]) for exp in self.specific_experts[i]], dim=1
            )
            specific_outs_list.append(outs)

        next_task_inputs = []
        for i in range(self.task_num):
            selected = torch.cat([specific_outs_list[i], common_outs], dim=1)
            gate_w = F.softmax(self.task_gates[i](task_inputs[i]), dim=-1).unsqueeze(-1)
            task_rep = torch.sum(gate_w * selected, dim=1)
            next_task_inputs.append(task_rep)

        if self.is_last_layer:
            return next_task_inputs, None

        # Calculate routing for shared representation
        all_specific = torch.cat(specific_outs_list, dim=1)
        all_candidates = torch.cat([all_specific, common_outs], dim=1)
        common_gate_w = F.softmax(self.common_gate(common_input), dim=-1).unsqueeze(-1)
        next_common_input = torch.sum(common_gate_w * all_candidates, dim=1)

        return next_task_inputs, next_common_input


class PLE(nn.Module):
    """Multi-Layer Progressive Layered Extraction (PLE).

    Args:
        expert_list: Task-specific expert counts per task.
        common_expert_num: Shared expert count per extraction layer.
        task_num: Number of task targets.
        hidden_size: Hidden dimension size.
        input_size: Input vector feature size.
        num_layers: Number of stacked extraction layers.
    """

    def __init__(
        self,
        expert_list: List[int],
        common_expert_num: int,
        task_num: int,
        hidden_size: int,
        input_size: int,
        num_layers: int = 2,
    ):
        super(PLE, self).__init__()
        self.task_num = task_num
        self.num_layers = num_layers

        self.layers = nn.ModuleList()
        in_dim = input_size
        for layer_idx in range(num_layers):
            is_last = layer_idx == num_layers - 1
            self.layers.append(
                PLELayer(
                    expert_list,
                    common_expert_num,
                    task_num,
                    hidden_size,
                    in_dim,
                    is_last_layer=is_last,
                )
            )
            in_dim = hidden_size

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
        """Forward pass for stacked PLE.

        Args:
            x: Input feature tensor of shape (batch_size, input_size).

        Returns:
            List of prediction tensors per task.
        """
        task_inputs = [x for _ in range(self.task_num)]
        common_input = x

        for layer in self.layers:
            task_inputs, common_input = layer(task_inputs, common_input)

        predictions = [self.towers[i](task_inputs[i]) for i in range(self.task_num)]
        return predictions
