"""Deep Interest Network (DIN) implementation for CTR Prediction.

Paper: "Deep Interest Network for Click-Through Rate Prediction" (Alibaba Group, KDD 2018)
Paper Link: https://arxiv.org/abs/1706.06978
"""

import torch
import torch.nn as nn
from models.modules import Dice, ActivationUnit


class DIN(nn.Module):
    """Deep Interest Network (DIN).

    Uses an attention mechanism (ActivationUnit) to dynamically calculate user interest representations
    with respect to a given candidate target item.

    Args:
        user_num: Total number of unique user IDs.
        item_num: Total number of unique item IDs.
        cate_num: Total number of unique item categories.
        embedding_dim: Dimension size for embedding vectors. Defaults to 64.
    """

    def __init__(
        self, user_num: int, item_num: int, cate_num: int, embedding_dim: int = 64
    ):
        super(DIN, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.cate_num = cate_num

        self.u_emb = nn.Embedding(user_num, embedding_dim)
        self.i_emb = nn.Embedding(item_num, embedding_dim)
        self.c_emb = nn.Embedding(cate_num, embedding_dim)

        self.attention_unit = ActivationUnit(embedding_dim)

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
        mask: torch.Tensor = None,
        hist_cates: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass of DIN model.

        Args:
            user: User ID tensor of shape (batch_size,).
            hist_items: User behavior sequence tensor of shape (batch_size, seq_len).
            item: Candidate item ID tensor of shape (batch_size,).
            cate: Candidate category ID tensor of shape (batch_size,).
            mask: Optional sequence mask tensor of shape (batch_size, seq_len).
            hist_cates: Optional history categories (batch_size, seq_len).

        Returns:
            Predicted CTR probability tensor of shape (batch_size, 1).
        """
        user_e = self.u_emb(user)
        item_e = self.i_emb(item)
        cate_e = self.c_emb(cate)

        hist_e = self.i_emb(hist_items)  # (batch_size, seq_len, emb_dim)
        target_e = item_e
        if hist_cates is not None:
            hist_e = hist_e + self.c_emb(hist_cates)
            target_e = item_e + cate_e
        batch_size, seq_len, emb_dim = hist_e.shape

        # Expand target item for attention score computation across sequence length
        target_expanded = target_e.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Flatten for batch processing through Attention Unit
        hist_flat = hist_e.reshape(-1, emb_dim)
        target_flat = target_expanded.reshape(-1, emb_dim)

        attn_weights = self.attention_unit(hist_flat, target_flat)
        attn_weights = attn_weights.view(batch_size, seq_len, 1)

        if mask is not None:
            attn_weights = attn_weights * mask.unsqueeze(-1)

        # Weighted sum pooling of user historical interest
        user_interest = torch.sum(attn_weights * hist_e, dim=1)

        concat_features = torch.cat(
            [user_e, item_e, cate_e, user_interest], dim=-1
        )
        logits = self.mlp(concat_features)
        return torch.sigmoid(logits)
