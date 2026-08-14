"""Kuaishou Embedding-Based Retrieval (EBR) Multi-Task Model.

Paper: "Multi-Task Embedding-Based Retrieval for Personalization in Search" (Kuaishou, WWW 2023)
Paper Link: https://arxiv.org/abs/2302.02657
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KuaishouEBR(nn.Module):
    """Kuaishou Multi-Task Embedding-Based Retrieval (EBR).

    Uses dual-tower representations for user interest and candidate items with
    Task-Adaptive Layering (TAL).

    Args:
        num_clusters: Number of cluster buckets k.
        hidden_size: Hidden MLP size.
        input_size: Embedding dimension.
        task_num: Number of task targets.
        seq_len: User history sequence length.
        recall_num: Top-K recall items count.
    """

    def __init__(
        self,
        num_clusters: int = 4,
        hidden_size: int = 64,
        input_size: int = 32,
        task_num: int = 2,
        seq_len: int = 10,
        recall_num: int = 5,
    ):
        super(KuaishouEBR, self).__init__()
        self.k = num_clusters
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.task_num = task_num
        self.seq_len = seq_len
        self.recall_num = recall_num

        self.user_tower = nn.Sequential(
            nn.Linear(input_size * seq_len, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.item_tower = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Task Adaptive Layer (TAL) predictor
        self.tal_layer = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, task_num),
            nn.Sigmoid(),
        )

    def forward(
        self, user_seq: torch.Tensor, candidate_item: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass for Kuaishou EBR.

        Args:
            user_seq: Flattened/embedded user history sequence of shape (batch_size, seq_len, input_size).
            candidate_item: Target item feature embedding of shape (batch_size, input_size).

        Returns:
            Multi-task predictions tensor of shape (batch_size, task_num).
        """
        batch_size = user_seq.shape[0]
        user_seq_flat = user_seq.view(batch_size, -1)

        user_vector = self.user_tower(user_seq_flat)
        item_vector = self.item_tower(candidate_item)

        interaction_feature = torch.cat([user_vector, item_vector], dim=-1)
        task_predictions = self.tal_layer(interaction_feature)
        return task_predictions
