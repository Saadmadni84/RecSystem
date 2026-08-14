"""Entire Space Multi-Task Model (ESMM) for Post-Click Conversion Rate Prediction.

Paper: "Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate" (Alibaba Group, SIGIR 2018)
Paper Link: https://arxiv.org/abs/1804.07931
"""

import torch
import torch.nn as nn
from typing import Tuple


class ESMM(nn.Module):
    """Entire Space Multi-Task Model (ESMM).

    Addresses Sample Selection Bias (SSB) and Data Sparsity (DS) by modeling
    CTR (pCTR) and CTCVR (pCTCVR = pCTR * pCVR) over the entire space of impressions.

    Args:
        user_num: Number of unique users.
        item_num: Number of unique items.
        hidden_size_main: Hidden dimensions for main CVR network.
        hidden_size_auxiliary: Hidden dimensions for auxiliary CTR network.
        embedding_size: Embedding vector size.
    """

    def __init__(
        self,
        user_num: int,
        item_num: int,
        hidden_size_main: int = 64,
        hidden_size_auxiliary: int = 64,
        embedding_size: int = 32,
    ):
        super(ESMM, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.embedding_size = embedding_size

        self.user_embedding = nn.Embedding(user_num, embedding_size)
        self.item_embedding = nn.Embedding(item_num, embedding_size)

        input_dim = embedding_size * 2

        # CVR (Conversion Rate) Tower Network
        self.cvr_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_size_main),
            nn.ReLU(),
            nn.Linear(hidden_size_main, hidden_size_main // 2),
            nn.ReLU(),
            nn.Linear(hidden_size_main // 2, 1),
            nn.Sigmoid(),
        )

        # CTR (Click-Through Rate) Tower Network
        self.ctr_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_size_auxiliary),
            nn.ReLU(),
            nn.Linear(hidden_size_auxiliary, hidden_size_auxiliary // 2),
            nn.ReLU(),
            nn.Linear(hidden_size_auxiliary // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, user: torch.Tensor, item: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for ESMM.

        Args:
            user: User ID tensor of shape (batch_size,).
            item: Item ID tensor of shape (batch_size,).

        Returns:
            Tuple of (pctr, pctcvr) tensors, each of shape (batch_size, 1).
        """
        user_emb = self.user_embedding(user)
        item_emb = self.item_embedding(item)

        vector = torch.cat([user_emb, item_emb], dim=-1)

        pctr = self.ctr_tower(vector)
        pcvr = self.cvr_tower(vector)

        pctcvr = pctr * pcvr
        return pctr, pctcvr
