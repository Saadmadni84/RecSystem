"""Training script for Click-Through Rate (CTR) models (DIN, DIEN, BaseCTR).

Usage:
    python experiments/train_ctr.py --model DIN --epochs 5 --batch_size 64
    python experiments/train_ctr.py --model DIN --epochs 5 --embedding_dim 64
"""

import argparse
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from configs import ModelConfig, TrainConfig
from datasets import generate_ctr_data, create_dataloader
from models.ctr import BaseCTR, DIN, DIEN
from utils import set_seed, setup_logger, compute_auc, compute_logloss


def parse_args():
    parser = argparse.ArgumentParser(description="Train CTR Models (DIN, DIEN, BaseCTR)")
    parser.add_argument("--model", type=str, default="DIN", choices=["BaseCTR", "DIN", "DIEN"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--embedding_dim",
        type=int,
        default=None,
        help="Embedding dimension (default: ModelConfig.embedding_dim).",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=None,
        help="DIEN GRU hidden size (default: ModelConfig.hidden_dim).",
    )
    parser.add_argument(
        "--results_json",
        type=str,
        default=None,
        help="Optional path to write per-epoch metrics as JSON.",
    )
    return parser.parse_args()


def _forward(model, args, batch):
    user = batch["user"]
    item = batch["item"]
    cate = batch["cate"]
    hist_items = batch["hist_items"]
    hist_cates = batch["hist_cates"]

    if args.model == "DIEN":
        return model(user, hist_items, hist_cates, item, cate)
    return model(user, hist_items, item, cate, hist_cates=hist_cates)


def main():
    args = parse_args()
    set_seed(args.seed)
    logger = setup_logger(name=f"Train_{args.model}")

    logger.info(f"Starting CTR Model Training pipeline for [{args.model}]...")

    # Load Hyperparameters
    model_cfg = ModelConfig()
    if args.embedding_dim is not None:
        model_cfg.embedding_dim = args.embedding_dim
    if args.hidden_dim is not None:
        model_cfg.hidden_dim = args.hidden_dim

    train_cfg = TrainConfig(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )

    logger.info(
        f"Config | embedding_dim={model_cfg.embedding_dim} "
        f"hidden_dim={model_cfg.hidden_dim} batch_size={train_cfg.batch_size} "
        f"lr={train_cfg.learning_rate} seed={train_cfg.seed}"
    )

    # 1. Generate Synthetic CTR Dataset
    train_raw = generate_ctr_data(
        num_samples=2000,
        user_num=model_cfg.user_num,
        item_num=model_cfg.item_num,
        cate_num=model_cfg.cate_num,
    )
    val_raw = generate_ctr_data(
        num_samples=500,
        user_num=model_cfg.user_num,
        item_num=model_cfg.item_num,
        cate_num=model_cfg.cate_num,
    )

    train_loader = create_dataloader(train_raw, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = create_dataloader(val_raw, batch_size=train_cfg.batch_size, shuffle=False)

    # 2. Instantiate Model
    if args.model == "BaseCTR":
        model = BaseCTR(model_cfg.user_num, model_cfg.item_num, model_cfg.cate_num, model_cfg.embedding_dim)
    elif args.model == "DIN":
        model = DIN(model_cfg.user_num, model_cfg.item_num, model_cfg.cate_num, model_cfg.embedding_dim)
    elif args.model == "DIEN":
        model = DIEN(
            model_cfg.user_num,
            model_cfg.item_num,
            model_cfg.cate_num,
            model_cfg.embedding_dim,
            model_cfg.hidden_dim,
        )

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)

    history = []
    best_auc = -1.0
    best_logloss = None

    # 3. Training Loop
    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["label"]

            preds = _forward(model, args, batch)

            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # 4. Validation Loop
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch["label"]

                preds = _forward(model, args, batch)

                val_preds.extend(preds.numpy().flatten())
                val_targets.extend(labels.numpy().flatten())

        val_auc = compute_auc(val_targets, val_preds)
        val_loss = compute_logloss(val_targets, val_preds)

        if val_auc > best_auc:
            best_auc = val_auc
            best_logloss = val_loss

        record = {
            "epoch": epoch,
            "train_loss": float(avg_train_loss),
            "val_logloss": float(val_loss),
            "val_auc": float(val_auc),
        }
        history.append(record)

        logger.info(
            f"Epoch [{epoch}/{train_cfg.epochs}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val AUC: {val_auc:.4f}"
        )

    final = history[-1]
    logger.info(f"Model [{args.model}] training completed successfully!")
    logger.info("=== Final Metrics ===")
    logger.info(f"Model: {args.model}")
    logger.info(f"Embedding dim: {model_cfg.embedding_dim}")
    logger.info(f"Validation ROC-AUC: {final['val_auc']:.4f}")
    logger.info(f"Validation LogLoss: {final['val_logloss']:.4f}")
    logger.info(f"Best Val ROC-AUC: {best_auc:.4f}")
    logger.info(f"Val LogLoss @ best AUC: {best_logloss:.4f}")

    results_path = args.results_json
    if results_path is None:
        results_dir = ROOT / "experiments" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        results_path = str(
            results_dir / f"{args.model}_emb{model_cfg.embedding_dim}_seed{args.seed}.json"
        )
    else:
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": args.model,
        "embedding_dim": model_cfg.embedding_dim,
        "hidden_dim": model_cfg.hidden_dim,
        "epochs": train_cfg.epochs,
        "batch_size": train_cfg.batch_size,
        "learning_rate": train_cfg.learning_rate,
        "seed": train_cfg.seed,
        "final_val_auc": final["val_auc"],
        "final_val_logloss": final["val_logloss"],
        "best_val_auc": float(best_auc),
        "best_val_logloss": float(best_logloss),
        "history": history,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Wrote metrics to {results_path}")


if __name__ == "__main__":
    main()
