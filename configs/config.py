"""Dataclass configuration definitions for models and training pipelines."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """Hyperparameters for CTR, Multi-Task, and Sequential Recommendation models."""

    user_num: int = 1000
    item_num: int = 5000
    cate_num: int = 100
    embedding_dim: int = 32
    hidden_dim: int = 64
    time_span: int = 24
    
    # MTL Specifics
    expert_num: int = 4
    task_num: int = 2
    expert_list: List[int] = field(default_factory=lambda: [2, 2])
    
    # Sequential Specifics
    seq_len: int = 20
    hash_size: int = 16
    recall_num: int = 10
    mode: str = "hard"
    threshold: float = 0.8


@dataclass
class TrainConfig:
    """Training pipeline hyperparameters."""

    model_name: str = "DIN"
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 42
    device: str = "cpu"
    save_dir: str = "./checkpoints"
    log_dir: str = "./tb_logs"
