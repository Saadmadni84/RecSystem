"""PyTorch Dataset & DataLoader utilities for recommendation pipelines."""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Any


class RecommendationDataset(Dataset):
    """Generic PyTorch Dataset wrapper for recommendation dictionary inputs."""

    def __init__(self, data_dict: Dict[str, Any]):
        self.data_dict = {
            k: torch.tensor(v) if not isinstance(v, torch.Tensor) else v
            for k, v in data_dict.items()
        }
        self.length = len(next(iter(self.data_dict.values())))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.data_dict.items()}


def create_dataloader(
    data_dict: Dict[str, Any], batch_size: int = 64, shuffle: bool = True
) -> DataLoader:
    """Create a PyTorch DataLoader from feature dictionary.

    Args:
        data_dict: Dictionary mapping feature keys to arrays or tensors.
        batch_size: Batch size.
        shuffle: Whether to shuffle dataset samples.

    Returns:
        Configured PyTorch DataLoader.
    """
    dataset = RecommendationDataset(data_dict)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
