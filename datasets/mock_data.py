"""Synthetic recommendation data generators for CTR, Multi-Task, and Sequential models."""

import numpy as np
import torch
from typing import Dict, Tuple


def generate_ctr_data(
    num_samples: int = 1000,
    user_num: int = 1000,
    item_num: int = 5000,
    cate_num: int = 100,
    seq_len: int = 20,
) -> Dict[str, np.ndarray]:
    """Generate synthetic Click-Through Rate (CTR) recommendation data.

    Args:
        num_samples: Number of dataset samples.
        user_num: Max user ID boundary.
        item_num: Max item ID boundary.
        cate_num: Max category ID boundary.
        seq_len: User history sequence length.

    Returns:
        Dictionary mapping feature names to NumPy arrays.
    """
    users = np.random.randint(0, user_num, size=(num_samples,))
    items = np.random.randint(0, item_num, size=(num_samples,))
    cates = np.random.randint(0, cate_num, size=(num_samples,))
    hist_items = np.random.randint(0, item_num, size=(num_samples, seq_len))
    hist_cates = np.random.randint(0, cate_num, size=(num_samples, seq_len))

    # Binary CTR labels
    labels = np.random.binomial(1, p=0.15, size=(num_samples, 1)).astype(np.float32)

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
