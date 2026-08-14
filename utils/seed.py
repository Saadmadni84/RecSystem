"""Seed configuration utility for full experiment reproducibility."""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set global random seeds for Python, NumPy, and PyTorch to guarantee reproducibility.

    Args:
        seed: Random seed value. Defaults to 42.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
