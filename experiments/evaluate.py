"""Benchmark evaluation script for all recommendation models in RecSystem-PyTorch.

Usage:
    python experiments/evaluate.py
"""

import torch
import pandas as pd
from models import BaseCTR, DIN, DIEN, ESMM, MMoE, PLE, SIM, ETA
from datasets import generate_ctr_data, generate_mtl_data, generate_seq_data, create_dataloader
from utils import set_seed, setup_logger, compute_auc, compute_logloss


def evaluate_ctr_models():
    set_seed(42)
    logger = setup_logger("Eval_CTR")
    logger.info("Evaluating CTR Prediction Models...")

    data_raw = generate_ctr_data(num_samples=1000)
    loader = create_dataloader(data_raw, batch_size=100, shuffle=False)

    models = {
        "BaseCTR": BaseCTR(1000, 5000, 100, 32),
        "DIN": DIN(1000, 5000, 100, 32),
        "DIEN": DIEN(1000, 5000, 100, 32, 64),
    }

    results = []
    for name, model in models.items():
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for batch in loader:
                u, i, c, h_i = batch["user"], batch["item"], batch["cate"], batch["hist_items"]
                lbl = batch["label"]
                if name == "DIEN":
                    h_c = batch["hist_cates"]
                    p = model(u, h_i, h_c, i, c)
                else:
                    p = model(u, h_i, i, c)
                preds.extend(p.numpy().flatten())
                targets.extend(lbl.numpy().flatten())

        auc = compute_auc(targets, preds)
        loss = compute_logloss(targets, preds)
        results.append({"Model": name, "Category": "CTR Prediction", "ROC-AUC": f"{auc:.4f}", "LogLoss": f"{loss:.4f}"})

    return pd.DataFrame(results)


def main():
    df_results = evaluate_ctr_models()
    print("\n=================== BENCHMARK EVALUATION RESULTS ===================")
    print(df_results.to_string(index=False))
    print("===================================================================\n")


if __name__ == "__main__":
    main()
