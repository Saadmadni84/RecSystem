"""Deep Interest Evolution Network (DIEN) implementation for CTR Prediction.

Paper: "Deep Interest Evolution Network for Click-Through Rate Prediction" (Alibaba Group, AAAI 2019)
Paper Link: https://arxiv.org/abs/1809.03672
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.modules import Dice, ActivationUnit, AUGRUCell


class InterestExtractor(nn.Module):
    """Interest Extractor Layer utilizing Standard GRU."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super(InterestExtractor, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract hidden interest representations.

        Args:
            x: Embedded history sequence (batch_size, seq_len, input_dim).

        Returns:
            Extracted interest sequence (batch_size, seq_len, hidden_dim).
        """
        out, _ = self.gru(x)
        return out


class InterestEvolver(nn.Module):
    """Interest Evolution Layer utilizing AUGRU with Attention mechanism."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super(InterestEvolver, self).__init__()
        self.hidden_dim = hidden_dim
        self.augru_cell = AUGRUCell(input_dim, hidden_dim)
        self.attention_unit = ActivationUnit(input_dim)

    def forward(self, interest_seq: torch.Tensor, target_item: torch.Tensor) -> torch.Tensor:
        """Evolve user interests toward candidate item.

        Args:
            interest_seq: Interest tensor sequence (batch_size, seq_len, input_dim).
            target_item: Candidate item embedding (batch_size, input_dim).

        Returns:
            Final evolved interest vector (batch_size, hidden_dim).
        """
        batch_size, seq_len, input_dim = interest_seq.shape
        h = torch.zeros(batch_size, self.hidden_dim, device=interest_seq.device)

        target_expanded = target_item.unsqueeze(1).expand(-1, seq_len, -1)
        hist_flat = interest_seq.reshape(-1, input_dim)
        target_flat = target_expanded.reshape(-1, input_dim)

        scores = self.attention_unit(hist_flat, target_flat)
        scores = scores.view(batch_size, seq_len, 1)

        for t in range(seq_len):
            x_t = interest_seq[:, t, :]
            a_t = scores[:, t, :]
            h = self.augru_cell(x_t, h, a_t)

        return h


class DIEN(nn.Module):
    """Deep Interest Evolution Network (DIEN).

    Args:
        user_num: Number of users.
        item_num: Number of items.
        cate_num: Number of categories.
        embedding_dim: Embedding dimensions for items and categories.
        hidden_dim: Hidden dimension size for GRU and interest evolver.
    """

    def __init__(
        self,
        user_num: int,
        item_num: int,
        cate_num: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
    ):
        super(DIEN, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.cate_num = cate_num

        self.u_emb = nn.Embedding(user_num, embedding_dim)
        self.i_emb = nn.Embedding(item_num, embedding_dim)
        self.c_emb = nn.Embedding(cate_num, embedding_dim)

        # Feature size combined (item + category)
        self.feature_dim = embedding_dim * 2

        self.interest_extractor = InterestExtractor(self.feature_dim, hidden_dim)
        self.interest_evolver = InterestEvolver(hidden_dim, hidden_dim)

        # Target item+cate features are 2 * embedding_dim; AUGRU attention
        # operates in hidden_dim. Project when the two widths differ so
        # embedding_dim is a free hyperparameter (defaults still match:
        # embedding_dim=32 -> feature_dim=64 == hidden_dim).
        if self.feature_dim != hidden_dim:
            self.target_proj = nn.Linear(self.feature_dim, hidden_dim)
        else:
            self.target_proj = nn.Identity()

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim + self.feature_dim + hidden_dim, 80),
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
        item: torch.Tensor,
        cate: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for DIEN.

        Args:
            user: User ID tensor (batch_size,).
            hist_items: History items (batch_size, seq_len).
            hist_cates: History categories (batch_size, seq_len).
            item: Candidate item (batch_size,).
            cate: Candidate category (batch_size,).

        Returns:
            Predicted CTR probability (batch_size, 1).
        """
        user_e = self.u_emb(user)
        item_e = self.i_emb(item)
        cate_e = self.c_emb(cate)

        target_feature = torch.cat([item_e, cate_e], dim=-1)

        hist_item_e = self.i_emb(hist_items)
        hist_cate_e = self.c_emb(hist_cates)
        hist_feature = torch.cat([hist_item_e, hist_cate_e], dim=-1)

        # 1. Interest Extraction Layer
        interest_states = self.interest_extractor(hist_feature)

        # 2. Interest Evolution Layer
        evolved_interest = self.interest_evolver(interest_states, target_feature)

        # Final Classification
        concat_features = torch.cat(
            [user_e, target_feature, evolved_interest], dim=-1
        )
        logits = self.mlp(concat_features)
        return torch.sigmoid(logits)
