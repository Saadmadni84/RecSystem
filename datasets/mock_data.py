"""Synthetic recommendation data generators for CTR, Multi-Task, and Sequential models."""

import numpy as np
import torch
from typing import Dict


# Latent tables are seeded independently of the sampling RNG so train/val splits
# share the same user preferences and item-category map (IDs are meaningful).
_ITEM_CATE_SEED = 2024
_USER_PREF_SEED = 2025
_USER_BIAS_SEED = 2026


def _item_category_map(item_num: int, cate_num: int) -> np.ndarray:
    """Stable item -> category assignment shared across train/validation draws."""
    rng = np.random.RandomState(_ITEM_CATE_SEED)
    return rng.randint(0, cate_num, size=item_num)


def _user_preferences(user_num: int, cate_num: int, n_pref: int = 2) -> np.ndarray:
    """Stable per-user preferred categories, shape (user_num, n_pref)."""
    rng = np.random.RandomState(_USER_PREF_SEED)
    return rng.randint(0, cate_num, size=(user_num, n_pref))


def _user_bias(user_num: int) -> np.ndarray:
    rng = np.random.RandomState(_USER_BIAS_SEED)
    return rng.normal(0.0, 0.15, size=user_num).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


def generate_ctr_data(
    num_samples: int = 1000,
    user_num: int = 1000,
    item_num: int = 5000,
    cate_num: int = 100,
    seq_len: int = 20,
) -> Dict[str, np.ndarray]:
    """Generate synthetic Click-Through Rate (CTR) recommendation data.

    Labels follow a latent user-interest process rather than independent coin
    flips, so historical behavior is predictive of clicks:

    * Each item has a stable category; each user has a few preferred categories.
    * Sequences are mostly distractor items, with a few target-relevant items
      injected (often toward the end of the sequence).
    * P(click) increases with preference match, category overlap in history,
      and recency of that overlap.

    This lets BaseCTR (sum pooling), DIN (target attention), and DIEN
    (interest evolution) be compared on a signal they can actually learn.

    Args:
        num_samples: Number of dataset samples.
        user_num: Max user ID boundary.
        item_num: Max item ID boundary.
        cate_num: Max category ID boundary.
        seq_len: User history sequence length.

    Returns:
        Dictionary mapping feature names to NumPy arrays.
    """
    item_to_cate = _item_category_map(item_num, cate_num)
    user_pref = _user_preferences(user_num, cate_num)
    user_bias = _user_bias(user_num)

    # Restrict sampling to a dense subset of the catalog so item embeddings
    # receive enough gradient on a small synthetic set (IDs stay in-range).
    active_item_num = min(item_num, max(200, cate_num * 4))
    active_user_num = min(user_num, 400)

    users = np.random.randint(0, active_user_num, size=(num_samples,))
    items = np.random.randint(0, active_item_num, size=(num_samples,))
    cates = item_to_cate[items]
    hist_items = np.random.randint(0, active_item_num, size=(num_samples, seq_len))

    # ~half of impressions have target-aligned behavior in history; the rest
    # are distractor-only. Relevant items are placed toward the sequence end
    # so recency / interest evolution is informative.
    aligned = np.random.rand(num_samples) < 0.50
    position_weights = np.linspace(0.25, 2.0, seq_len)
    position_weights = position_weights / position_weights.sum()

    cate_pools = {
        c: np.where(item_to_cate[:active_item_num] == c)[0] for c in range(cate_num)
    }

    for i in range(num_samples):
        if not aligned[i]:
            continue
        pool = cate_pools[int(cates[i])]
        if len(pool) == 0:
            continue
        k = int(np.random.randint(5, min(10, seq_len + 1)))
        relevant = np.random.choice(pool, size=k, replace=True)
        positions = np.random.choice(seq_len, size=k, replace=False, p=position_weights)
        hist_items[i, positions] = relevant

    hist_cates = item_to_cate[hist_items]

    match = (hist_cates == cates[:, None]).astype(np.float32)
    overlap = match.mean(axis=1)

    recency_w = np.exp(np.linspace(-2.0, 1.0, seq_len)).astype(np.float32)
    recency_w = recency_w / recency_w.sum()
    recency = (match * recency_w[None, :]).sum(axis=1)

    pref_match = (user_pref[users] == cates[:, None]).any(axis=1).astype(np.float32)

    # Logits tuned for CTR ~0.15-0.25 with a strong, history-dependent signal.
    logits = (
        -2.55
        + user_bias[users]
        + 0.85 * pref_match
        + 4.80 * overlap
        + 3.40 * recency
    )
    probs = _sigmoid(logits)
    labels = np.random.binomial(1, probs).astype(np.float32).reshape(-1, 1)

    return {
        "user": users,
        "item": items,
        "cate": cates,
        "hist_items": hist_items,
        "hist_cates": hist_cates,
        "label": labels,
    }


def generate_mtl_data(
    num_samples: int = 1000,
    user_num: int = 1000,
    item_num: int = 5000,
    task_num: int = 2,
) -> Dict[str, np.ndarray]:
    """Generate synthetic Multi-Task Learning (CTR & CVR) data.

    Args:
        num_samples: Number of samples.
        user_num: User ID count boundary.
        item_num: Item ID count boundary.
        task_num: Number of task targets.

    Returns:
        Dictionary containing user, item, and multi-task binary labels.
    """
    users = np.random.randint(0, user_num, size=(num_samples,))
    items = np.random.randint(0, item_num, size=(num_samples,))

    # Task 1 (Click), Task 2 (Conversion)
    ctr_labels = np.random.binomial(1, p=0.2, size=(num_samples, 1)).astype(np.float32)
    cvr_labels = (ctr_labels * np.random.binomial(1, p=0.3, size=(num_samples, 1))).astype(np.float32)

    labels = np.hstack([ctr_labels, cvr_labels])

    return {
        "user": users,
        "item": items,
        "labels": labels,
    }


def generate_seq_data(
    num_samples: int = 1000,
    user_num: int = 1000,
    item_num: int = 5000,
    cate_num: int = 100,
    time_span: int = 24,
    long_seq_len: int = 50,
    short_seq_len: int = 10,
) -> Dict[str, np.ndarray]:
    """Generate synthetic sequential recommendation data with timestamps and long/short behavior.

    Returns:
        Dictionary containing sequential model features.
    """
    users = np.random.randint(0, user_num, size=(num_samples,))
    items = np.random.randint(0, item_num, size=(num_samples,))
    cates = np.random.randint(0, cate_num, size=(num_samples,))
    times = np.random.randint(0, time_span, size=(num_samples,))

    long_hist = np.random.randint(0, item_num, size=(num_samples, long_seq_len))
    short_hist = np.random.randint(0, item_num, size=(num_samples, short_seq_len))

    hist_cates = np.random.randint(0, cate_num, size=(num_samples, long_seq_len))
    hist_times = np.random.randint(0, time_span, size=(num_samples, long_seq_len))

    labels = np.random.binomial(1, p=0.1, size=(num_samples, 1)).astype(np.float32)

    return {
        "user": users,
        "item": items,
        "cate": cates,
        "time": times,
        "long_hist": long_hist,
        "short_hist": short_hist,
        "hist_cates": hist_cates,
        "hist_times": hist_times,
        "label": labels,
    }
