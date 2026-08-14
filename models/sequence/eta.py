"""End-to-End Target-Conditioned Long Behavior Sequence Modeling (ETA) with LSH.

Paper: "End-to-End Target-Conditioned Long Behavior Sequence Modeling for Click-Through Rate Prediction" (Alibaba Group, WWWW 2022 / arXiv 2021)
Paper Link: https://arxiv.org/abs/2108.04468
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.modules import Dice, ActivationUnit


class ETA(nn.Module):
    """End-to-End Target-Conditioned Long Behavior Sequence Modeling (ETA).

    Uses Locality Sensitive Hashing (LSH) projection for fast Hamming distance retrieval
    of top-K target relevant items from ultra-long sequences.

    Args:
        user_num: Number of users.
        item_num: Number of items.
        hash_size: Dimension size of binary hash code vector.
        hidden_size: Embedding vector dimension.
        top_k: Number of top-K relevant items retrieved.
    """

    def __init__(
        self,
        user_num: int,
        item_num: int,
        hash_size: int = 16,
        hidden_size: int = 64,
        top_k: int = 10,
    ):
        super(ETA, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.hidden_size = hidden_size
        self.hash_size = hash_size
        self.top_k = top_k

        self.user_embedding = nn.Embedding(user_num, hidden_size)
        self.item_embedding = nn.Embedding(item_num, hidden_size)

        # LSH Random Projection Matrix (frozen)
        self.lsh_proj = nn.Linear(hidden_size, hash_size, bias=False)
        nn.init.orthogonal_(self.lsh_proj.weight)
        self.lsh_proj.weight.requires_grad = False

        self.attention_unit = ActivationUnit(hidden_size)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size * 4, 80),
            Dice(80),
            nn.Linear(80, 40),
            Dice(40),
            nn.Linear(40, 1),
        )

    def _hash_code(self, tensor: torch.Tensor) -> torch.Tensor:
        """Convert continuous vector representation into binary LSH sign codes."""
        proj = self.lsh_proj(tensor)
        return torch.sign(proj)

    def forward(
        self,
        user: torch.Tensor,
        item: torch.Tensor,
        long_term_hist: torch.Tensor,
        short_term_hist: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for ETA.

        Args:
            user: User ID tensor (batch_size,).
            item: Candidate item tensor (batch_size,).
            long_term_hist: Long-term history items (batch_size, long_seq_len).
            short_term_hist: Short-term history items (batch_size, short_seq_len).

        Returns:
            Predicted CTR probability tensor of shape (batch_size, 1).
        """
        user_e = self.user_embedding(user)
        item_e = self.item_embedding(item)

        batch_size = user.shape[0]

        # 1. Short-term behavior representation via Attention
        short_e = self.item_embedding(short_term_hist)  # (batch_size, short_seq, hidden_size)
        short_seq_len = short_e.shape[1]

        target_expanded_short = item_e.unsqueeze(1).expand(-1, short_seq_len, -1)
        flat_short = short_e.reshape(-1, self.hidden_size)
        flat_target_short = target_expanded_short.reshape(-1, self.hidden_size)

        short_attn = self.attention_unit(flat_short, flat_target_short).view(
            batch_size, short_seq_len, 1
        )
        short_interest = torch.sum(short_attn * short_e, dim=1)

        # 2. Long-term behavior retrieval via SimHash Hamming Distance
        long_e = self.item_embedding(long_term_hist)  # (batch_size, long_seq, hidden_size)
        long_seq_len = long_e.shape[1]

        target_hash = self._hash_code(item_e).unsqueeze(1)  # (batch_size, 1, hash_size)
        long_hash = self._hash_code(long_e)  # (batch_size, long_seq, hash_size)

        # Hamming distance estimate: 0.5 * (hash_size - dot_product)
        dot_product = torch.sum(target_hash * long_hash, dim=-1)  # (batch_size, long_seq)
        sim_scores = dot_product  # Higher dot product = higher similarity

        # Select Top-K long-term behavior items per user
        k = min(self.top_k, long_seq_len)
        _, topk_indices = torch.topk(sim_scores, k=k, dim=-1)

        # Gather Top-K long-term item embeddings
        batch_indices = torch.arange(batch_size, device=user.device).unsqueeze(-1).expand(-1, k)
        topk_long_e = long_e[batch_indices, topk_indices]  # (batch_size, k, hidden_size)

        target_expanded_long = item_e.unsqueeze(1).expand(-1, k, -1)
        flat_topk_long = topk_long_e.reshape(-1, self.hidden_size)
        flat_target_long = target_expanded_long.reshape(-1, self.hidden_size)

        long_attn = self.attention_unit(flat_topk_long, flat_target_long).view(
            batch_size, k, 1
        )
        long_interest = torch.sum(long_attn * topk_long_e, dim=1)

        # Final prediction
        concat_features = torch.cat(
            [user_e, item_e, long_interest, short_interest], dim=-1
        )
        logits = self.mlp(concat_features)
        return torch.sigmoid(logits)
