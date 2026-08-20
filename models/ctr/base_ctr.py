"""Base CTR Baseline Model.

Simple summation pooling of user historical behaviors for baseline evaluation.
Paper Reference: Deep Interest Network for Click-Through Rate Prediction (KDD 2018)
"""

import torch
import torch.nn as nn
from models.modules import Dice


class BaseCTR(nn.Module):
    """Base CTR Model with sum-pooling user interest representation.

    Args:
        user_num: Total number of unique user IDs.
        item_num: Total number of unique item IDs.
        cate_num: Total number of unique item categories.
        embedding_dim: Dimension size for embedding lookup vectors.
    """

    def __init__(
        self, user_num: int, item_num: int, cate_num: int, embedding_dim: int = 64
    ):
        super(BaseCTR, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.cate_num = cate_num

        self.u_emb = nn.Embedding(user_num, embedding_dim)
        self.i_emb = nn.Embedding(item_num, embedding_dim)
        self.c_emb = nn.Embedding(cate_num, embedding_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 4, 80),
            Dice(80),
            nn.Linear(80, 40),
            Dice(40),
            nn.Linear(40, 1),
        )

    def forward(
        self,
        user: torch.Tensor,
        hist_items: torch.Tensor,
        item: torch.Tensor,
        cate: torch.Tensor,
        hist_cates: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass for Base CTR model.

        Args:
            user: User tensor of shape (batch_size,)
            hist_items: History items tensor of shape (batch_size, seq_len)
            item: Candidate target item tensor of shape (batch_size,)
            cate: Candidate category tensor of shape (batch_size,)
            hist_cates: Optional history categories (batch_size, seq_len).

        Returns:
            Predicted CTR probability tensor of shape (batch_size, 1).
        """
        user_e = self.u_emb(user)
        item_e = self.i_emb(item)
        cate_e = self.c_emb(cate)

        hist_e = self.i_emb(hist_items)  # (batch_size, seq_len, emb_dim)
        if hist_cates is not None:
            hist_e = hist_e + self.c_emb(hist_cates)
        user_interest = torch.sum(hist_e, dim=1)  # Sum pooling (batch_size, emb_dim)

        concat_features = torch.cat(
            [user_e, item_e, cate_e, user_interest], dim=-1
        )
        logits = self.mlp(concat_features)
        return torch.sigmoid(logits)
