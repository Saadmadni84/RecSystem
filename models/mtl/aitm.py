"""Adaptive Information Transfer Multi-Task Model (AITM).

Paper: "Modeling Sequential Information in Multi-Task Learning for CTR & CVR Estimation" (Meituan, KDD 2021)
Paper Link: https://arxiv.org/abs/2105.08489
"""

import torch
import torch.nn as nn
from typing import List
from models.modules import AIT


class AITM(nn.Module):
    """Adaptive Information Transfer Model (AITM).

    Models sequential conversions (e.g., Impressions -> Click -> Add-to-Cart -> Purchase)
    using adaptive information transfer between consecutive task towers.

    Args:
        user_num: Number of users.
        item_num: Number of items.
        hidden_size: Embedding and hidden dimension.
        task_num: Number of sequential tasks.
    """

    def __init__(
        self, user_num: int, item_num: int, hidden_size: int = 64, task_num: int = 2
    ):
        super(AITM, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.task_num = task_num
        self.hidden_size = hidden_size

        self.user_embedding = nn.Embedding(user_num, hidden_size)
        self.item_embedding = nn.Embedding(item_num, hidden_size)

        # Task representation towers
        self.towers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size * 2, hidden_size),
                    nn.ReLU(),
                )
                for _ in range(task_num)
            ]
        )

        # Adaptive Information Transfer module
        self.ait = AIT(hidden_size, hidden_size)

        # Predictor heads per task
        self.predictors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, 1),
                    nn.Sigmoid(),
                )
                for _ in range(task_num)
            ]
        )

    def forward(self, user: torch.Tensor, item: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass for AITM.

        Args:
            user: User ID tensor of shape (batch_size,).
            item: Item ID tensor of shape (batch_size,).

        Returns:
            List of task prediction tensors, each of shape (batch_size, 1).
        """
        u_emb = self.user_embedding(user)
        i_emb = self.item_embedding(item)

        feature = torch.cat([u_emb, i_emb], dim=-1)

        task_preds = []
        p = None

        for i in range(self.task_num):
            q = self.towers[i](feature)
            if i == 0:
                p = q
                z = q
            else:
                z, p = self.ait(p, q)

            pred = self.predictors[i](z)
            task_preds.append(pred)

        return task_preds
