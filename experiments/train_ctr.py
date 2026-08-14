"""Training script for Click-Through Rate (CTR) models (DIN, DIEN, BaseCTR).

Usage:
    python experiments/train_ctr.py --model DIN --epochs 5 --batch_size 64
"""

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from configs import ModelConfig, TrainConfig
from datasets import generate_ctr_data, create_dataloader
from models import BaseCTR, DIN, DIEN
from utils import set_seed, setup_logger, compute_auc, compute_logloss


def parse_args():
    parser = argparse.ArgumentParser(description="Train CTR Models (DIN, DIEN, BaseCTR)")
    parser.add_argument("--model", type=str, default="DIN", choices=["BaseCTR", "DIN", "DIEN"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    logger = setup_logger(name=f"Train_{args.model}")

    logger.info(f"Starting CTR Model Training pipeline for [{args.model}]...")

    # Load Hyperparameters
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )

    # 1. Generate Synthetic CTR Dataset
    train_raw = generate_ctr_data(num_samples=2000, user_num=model_cfg.user_num, item_num=model_cfg.item_num, cate_num=model_cfg.cate_num)
    val_raw = generate_ctr_data(num_samples=500, user_num=model_cfg.user_num, item_num=model_cfg.item_num, cate_num=model_cfg.cate_num)

    train_loader = create_dataloader(train_raw, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = create_dataloader(val_raw, batch_size=train_cfg.batch_size, shuffle=False)

    # 2. Instantiate Model
    if args.model == "BaseCTR":
        model = BaseCTR(model_cfg.user_num, model_cfg.item_num, model_cfg.cate_num, model_cfg.embedding_dim)
    elif args.model == "DIN":
        model = DIN(model_cfg.user_num, model_cfg.item_num, model_cfg.cate_num, model_cfg.embedding_dim)
    elif args.model == "DIEN":
        model = DIEN(model_cfg.user_num, model_cfg.item_num, model_cfg.cate_num, model_cfg.embedding_dim, model_cfg.hidden_dim)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)

    # 3. Training Loop
    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            user = batch["user"]
            item = batch["item"]
            cate = batch["cate"]
            hist_items = batch["hist_items"]
            labels = batch["label"]

            if args.model == "DIEN":
                hist_cates = batch["hist_cates"]
                preds = model(user, hist_items, hist_cates, item, cate)
            else:
                preds = model(user, hist_items, item, cate)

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
                user = batch["user"]
                item = batch["item"]
                cate = batch["cate"]
                hist_items = batch["hist_items"]
                labels = batch["label"]

                if args.model == "DIEN":
                    hist_cates = batch["hist_cates"]
                    preds = model(user, hist_items, hist_cates, item, cate)
                else:
                    preds = model(user, hist_items, item, cate)

                val_preds.extend(preds.numpy().flatten())
                val_targets.extend(labels.numpy().flatten())

        val_auc = compute_auc(val_targets, val_preds)
        val_loss = compute_logloss(val_targets, val_preds)

        logger.info(
            f"Epoch [{epoch}/{train_cfg.epochs}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val AUC: {val_auc:.4f}"
        )

    logger.info(f"Model [{args.model}] training completed successfully!")


if __name__ == "__main__":
    main()
