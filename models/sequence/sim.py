"""Search-based Interest Model (SIM) for Long Sequence User Behavior Modeling.

Paper: "Search-based Interest Model: An Industry Practice for Supporting Ultra-Long Behavior Sequence in CTR Prediction" (Alibaba Group, KDD 2020)
Paper Link: https://arxiv.org/abs/2006.05639
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.modules import Dice, ActivationUnit


class SIM(nn.Module):
    """Search-based Interest Model (SIM).

    Handles ultra-long user behavior sequences via a 2-stage search & refine architecture:
    Stage 1: Hard or Soft search filter based on candidate category/similarity.
    Stage 2: Sub-sequence attention modeling.

    Args:
        user_num: Total number of unique user IDs.
        item_num: Total number of unique item IDs.
        cate_num: Total number of unique item categories.
        time_span: Total number of unique timestamp buckets.
        hidden_size: Embedding vector dimension.
        mode: Filtering strategy ('hard' or 'soft').
        threshold: Cosine similarity threshold for 'soft' mode filtering.
    """

    def __init__(
        self,
        user_num: int,
        item_num: int,
        cate_num: int,
        time_span: int = 24,
        hidden_size: int = 64,
        mode: str = "hard",
        threshold: float = 0.8,
    ):
        super(SIM, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.cate_num = cate_num
        self.time_span = time_span
        self.hidden_size = hidden_size
        self.mode = mode
        self.threshold = threshold

        self.user_embedding = nn.Embedding(user_num, hidden_size)
        self.item_embedding = nn.Embedding(item_num, hidden_size)
        self.cate_embedding = nn.Embedding(cate_num, hidden_size)
        self.time_embedding = nn.Embedding(time_span, hidden_size)

        self.attention_unit = ActivationUnit(hidden_size * 2)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size * 6, 80),
            Dice(80),
            nn.Linear(80, 40),
            Dice(40),
            nn.Linear(40, 1),
        )

    def forward(
        self,
        user: torch.Tensor,
        hist_items: torch.Tensor,
        hist_cates: torch.Tensor,
        hist_times: torch.Tensor,
        item: torch.Tensor,
        cate: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for SIM model.

        Args:
            user: User ID tensor (batch_size,).
            hist_items: History items (batch_size, seq_len).
            hist_cates: History categories (batch_size, seq_len).
            hist_times: History timestamp buckets (batch_size, seq_len).
            item: Target item (batch_size,).
            cate: Target category (batch_size,).
            time: Target timestamp (batch_size,).

        Returns:
            CTR prediction probabilities tensor (batch_size, 1).
        """
        user_e = self.user_embedding(user)
        item_e = self.item_embedding(item)
        cate_e = self.cate_embedding(cate)
        time_e = self.time_embedding(time)

        # Target item feature vector with time context (batch_size, hidden_size * 2)
        target_vec = torch.cat([item_e, time_e], dim=-1)

        hist_item_e = self.item_embedding(hist_items)
        hist_cate_e = self.cate_embedding(hist_cates)
        hist_time_e = self.time_embedding(hist_times)

        # Sequence vectors (batch_size, seq_len, hidden_size * 2)
        hist_vecs = torch.cat([hist_item_e, hist_time_e], dim=-1)

        batch_size, seq_len, feat_dim = hist_vecs.shape

        # Search Stage (Hard filtering by matching category)
        if self.mode == "hard":
            cate_match = (hist_cates == cate.unsqueeze(-1)).unsqueeze(-1).float()
            filtered_seq = hist_vecs * cate_match
        else:
            # Soft filtering: cosine similarity mask
            target_norm = F.normalize(target_vec, p=2, dim=-1).unsqueeze(1)
            hist_norm = F.normalize(hist_vecs, p=2, dim=-1)
            sim_scores = torch.sum(target_norm * hist_norm, dim=-1, keepdim=True)
            soft_mask = (sim_scores >= self.threshold).float()
            filtered_seq = hist_vecs * soft_mask

        # Refine Stage (Attention Unit over filtered sub-sequence)
        target_expanded = target_vec.unsqueeze(1).expand(-1, seq_len, -1)
        flat_filtered = filtered_seq.reshape(-1, feat_dim)
        flat_target = target_expanded.reshape(-1, feat_dim)

        attn_scores = self.attention_unit(flat_filtered, flat_target)
        attn_scores = attn_scores.view(batch_size, seq_len, 1)

        user_interest = torch.sum(attn_scores * filtered_seq, dim=1)

        concat_features = torch.cat(
            [user_e, item_e, cate_e, time_e, user_interest], dim=-1
        )
        logits = self.mlp(concat_features)
        return torch.sigmoid(logits)
