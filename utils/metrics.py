"""Evaluation metrics for recommendation system CTR and Multi-Task learning models."""

import numpy as np
from sklearn.metrics import roc_auc_score, log_loss, mean_squared_error
from typing import Union, List


def compute_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Receiver Operating Characteristic Area Under Curve (ROC-AUC).

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Predicted probabilities.

    Returns:
        ROC-AUC score as a float.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_pred))


def compute_logloss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """Compute Binary Cross-Entropy Log Loss.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted probabilities.
        eps: Small epsilon for clipping probabilities.

    Returns:
        Log loss float value.
    """
    y_true = np.asarray(y_true)
    y_pred = np.clip(np.asarray(y_pred), eps, 1.0 - eps)
    return float(log_loss(y_true, y_pred))


def compute_gauc(
    user_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """Compute Group Area Under Curve (GAUC) grouped by user IDs.

    GAUC measures recommendation ranking performance per individual user,
    weighted by the number of impressions per user.

    Args:
        user_ids: Array of user identifiers.
        y_true: Ground truth binary labels.
        y_pred: Predicted probabilities.

    Returns:
        Weighted average GAUC across users.
    """
    user_ids = np.asarray(user_ids)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    total_impression = 0
    gauc_sum = 0.0

    unique_users = np.unique(user_ids)
    for u in unique_users:
        idx = user_ids == u
        u_true = y_true[idx]
        u_pred = y_pred[idx]

        if len(np.unique(u_true)) < 2:
            continue

        u_auc = roc_auc_score(u_true, u_pred)
        impression_count = len(u_true)
        gauc_sum += u_auc * impression_count
        total_impression += impression_count

    if total_impression == 0:
        return 0.5
    return float(gauc_sum / total_impression)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE) for regression tasks.

    Args:
        y_true: Ground truth targets.
        y_pred: Predicted targets.

    Returns:
        RMSE float value.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
