"""Training script for Multi-Task Learning models (ESMM, MoE, MMoE, CGC, PLE, AITM, KuaishouEBR).

Usage:
    python experiments/train_mtl.py --model ESMM --epochs 5
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from configs import ModelConfig, TrainConfig
from datasets import generate_mtl_data, create_dataloader
from models import ESMM, MoE, MMoE, CGC, PLE, AITM, KuaishouEBR
from utils import set_seed, setup_logger, compute_auc


def parse_args():
    parser = argparse.ArgumentParser(description="Train MTL Recommendation Models")
    parser.add_argument(
        "--model",
        type=str,
        default="MMoE",
        choices=["ESMM", "MoE", "MMoE", "CGC", "PLE", "AITM", "KuaishouEBR"],
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    logger = setup_logger(name=f"Train_{args.model}")

    logger.info(f"Starting Multi-Task Training pipeline for [{args.model}]...")

    model_cfg = ModelConfig()
    train_cfg = TrainConfig(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )

    # 1. Generate Synthetic Multi-Task Data
    train_raw = generate_mtl_data(num_samples=2000, user_num=model_cfg.user_num, item_num=model_cfg.item_num)
    val_raw = generate_mtl_data(num_samples=500, user_num=model_cfg.user_num, item_num=model_cfg.item_num)

    train_loader = create_dataloader(train_raw, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = create_dataloader(val_raw, batch_size=train_cfg.batch_size, shuffle=False)

    input_dim = model_cfg.embedding_dim * 2

    # 2. Instantiate Model
    if args.model == "ESMM":
        model = ESMM(model_cfg.user_num, model_cfg.item_num, model_cfg.hidden_dim, model_cfg.hidden_dim, model_cfg.embedding_dim)
    elif args.model == "MoE":
        model = MoE(model_cfg.expert_num, model_cfg.hidden_dim, input_dim)
    elif args.model == "MMoE":
        model = MMoE(model_cfg.expert_num, model_cfg.task_num, model_cfg.hidden_dim, input_dim)
    elif args.model == "CGC":
        model = CGC(model_cfg.expert_list, model_cfg.expert_num, model_cfg.task_num, model_cfg.hidden_dim, input_dim)
    elif args.model == "PLE":
        model = PLE(model_cfg.expert_list, model_cfg.expert_num, model_cfg.task_num, model_cfg.hidden_dim, input_dim)
    elif args.model == "AITM":
        model = AITM(model_cfg.user_num, model_cfg.item_num, model_cfg.hidden_dim, model_cfg.task_num)
    elif args.model == "KuaishouEBR":
        model = KuaishouEBR(model_cfg.expert_num, model_cfg.hidden_dim, model_cfg.embedding_dim, model_cfg.task_num)

    user_emb = nn.Embedding(model_cfg.user_num, model_cfg.embedding_size)
    item_emb = nn.Embedding(model_cfg.item_num, model_cfg.embedding_size)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=train_cfg.learning_rate)

    # 3. Training Loop
    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            user = batch["user"]
            item = batch["item"]
            labels = batch["labels"]  # (batch_size, 2)

            if args.model in ["ESMM"]:
                pctr, pctcvr = model(user, item)
                loss = criterion(pctr, labels[:, 0:1]) + criterion(pctcvr, labels[:, 1:2])
            elif args.model in ["AITM"]:
                preds = model(user, item)  # List of tensors
                loss = criterion(preds[0], labels[:, 0:1]) + criterion(preds[1], labels[:, 1:2])
            elif args.model in ["KuaishouEBR"]:
                user_seq = user_emb(user).unsqueeze(1).repeat(1, 10, 1)
                item_feat = item_emb(item)
                preds = model(user_seq, item_feat)
                loss = criterion(preds, labels)
            else: # MoE, MMoE, CGC, PLE
                input_feat = torch.cat([user_emb(user), item_emb(item)], dim=-1)
                if args.model == "MoE":
                    preds = model(input_feat)
                    loss = criterion(preds, labels[:, 0:1])
                else:
                    preds = model(input_feat)  # List of task tensors
                    loss = criterion(preds[0], labels[:, 0:1]) + criterion(preds[1], labels[:, 1:2])

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        logger.info(f"Epoch [{epoch}/{train_cfg.epochs}] | MTL Train Loss: {avg_loss:.4f}")

    logger.info(f"MTL Model [{args.model}] training completed successfully!")


if __name__ == "__main__":
    main()
