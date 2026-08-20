# CTR Experiment Results

Reproducible Click-Through Rate (CTR) study on synthetic sequential user behavior.

**Protocol (all runs)**

| Setting | Value |
|---|---|
| Train / val samples | 2,000 / 500 |
| Batch size | 64 |
| Optimizer | Adam (`lr=1e-3`, `weight_decay=1e-5`) |
| Epochs | 5 |
| Seed | 42 |
| Default embedding dim | 32 |
| Metrics | Validation ROC-AUC (higher is better), LogLoss (lower is better) |

Labels are generated from a **latent category-interest process** (not independent coin flips): click probability rises when the target category matches the user’s preferred categories and when target-relevant items appear in recent history. That makes sum-pooling (BaseCTR), target attention (DIN), and interest evolution (DIEN) meaningfully different.

Raw per-run JSON: `experiments/results/`.

Re-run:

```bash
python experiments/train_ctr.py --model BaseCTR --epochs 5
python experiments/train_ctr.py --model DIN --epochs 5
python experiments/train_ctr.py --model DIEN --epochs 5

python experiments/train_ctr.py --model DIN --epochs 5 --embedding_dim 16
python experiments/train_ctr.py --model DIN --epochs 5 --embedding_dim 32
python experiments/train_ctr.py --model DIN --epochs 5 --embedding_dim 64
python experiments/train_ctr.py --model DIN --epochs 5 --embedding_dim 128
```

Reported numbers are **final-epoch** validation metrics unless noted.

---

## Experiment 1 — Architecture

**Hypothesis:** modeling historical user behavior with target-aware attention should improve CTR prediction over a sum-pooling neural baseline.

```
BaseCTR  (sum pooling)
   ↓
DIN      (target attention)
   ↓
DIEN     (GRU interest extractor + AUGRU evolution)
```

| Model | Val ROC-AUC | Val LogLoss |
|---|---|---|
| **BaseCTR** | 0.7678 | 0.5768 |
| **DIN** | **0.8052** | **0.5467** |
| **DIEN** | 0.6342 | 0.7078 |

**What held**

- DIN beat BaseCTR by **+0.0374 ROC-AUC** and **−0.0301 LogLoss**.
- Target-conditioned attention over history is the right inductive bias when only a subset of past behaviors is relevant to the candidate item.

**What did not**

- DIEN did **not** beat DIN or BaseCTR under this budget (2k samples, 5 epochs). AUGRU adds capacity and sequential state that this small synthetic set does not support; validation LogLoss rose after epoch 3.

**Resume line (architecture):** DIN improved validation ROC-AUC from 0.7678 (BaseCTR) to 0.8052 and reduced LogLoss from 0.5768 to 0.5467.

---

## Experiment 2 — Embedding dimension (DIN)

**Question:** how does embedding width affect CTR ranking quality vs. overfitting?

| Embedding dim | Val ROC-AUC | Val LogLoss | Best-epoch AUC |
|---|---|---|---|
| **16** | **0.8193** | **0.5103** | 0.8233 (epoch 4) |
| 32 | 0.8052 | 0.5467 | 0.8052 (epoch 5) |
| 64 | 0.8080 | 0.5724 | 0.8199 (epoch 4) |
| 128 | 0.7795 | 0.7104 | 0.7870 (epoch 3) |

Wider embeddings fit the training set faster and overfit sooner:

- dim=16: best generalization; val LogLoss still falling at epoch 5.
- dim=64: val AUC peaks at epoch 4, then drops; train loss keeps falling.
- dim=128: train loss 0.2220 vs. val LogLoss 0.7104 at epoch 5 — clear overfitting.

**Resume line (hyperparameter study):** on this dataset a 16-d embedding outperformed 32/64/128 (ROC-AUC 0.8193, LogLoss 0.5103); 128-d overfit (val LogLoss 0.7104).

---

## Experiment 3 — Training behavior

Per-epoch curves at the default setting (`embedding_dim=32`).

### BaseCTR

| Epoch | Train Loss | Val LogLoss | Val AUC |
|---|---|---|---|
| 1 | 0.6566 | 0.6273 | 0.6625 |
| 2 | 0.5611 | 0.5859 | 0.7289 |
| 3 | 0.4948 | 0.5765 | 0.7490 |
| 4 | 0.4543 | 0.5751 | 0.7625 |
| 5 | 0.4109 | 0.5768 | 0.7678 |

Train loss decreases every epoch. Val LogLoss bottoms at epoch 4 (0.5751) and ticks up at epoch 5 (0.5768) while AUC is still rising — mild overfitting on calibration, ranking still improving.

### DIN

| Epoch | Train Loss | Val LogLoss | Val AUC |
|---|---|---|---|
| 1 | 0.6733 | 0.6477 | 0.6465 |
| 2 | 0.5750 | 0.5830 | 0.7660 |
| 3 | 0.4718 | 0.5387 | 0.7972 |
| 4 | 0.4254 | 0.5426 | 0.8022 |
| 5 | 0.3834 | 0.5467 | 0.8052 |

Val LogLoss is best at epoch 3 (0.5387) and increases through epoch 5 even as AUC edges up. Early stopping on LogLoss would pick epoch 3.

### DIEN

| Epoch | Train Loss | Val LogLoss | Val AUC |
|---|---|---|---|
| 1 | 0.6741 | 0.6645 | 0.5151 |
| 2 | 0.6538 | 0.6627 | 0.5381 |
| 3 | 0.6173 | 0.6551 | 0.5957 |
| 4 | 0.5711 | 0.7020 | 0.6006 |
| 5 | 0.5149 | 0.7078 | 0.6342 |

Observed **increasing validation loss after epoch 3** despite decreasing training loss, indicating overfitting. AUC continues to climb slowly, but the model is poorly calibrated relative to BaseCTR/DIN.

---

## Takeaways

1. **Architecture:** target-aware history (DIN) > sum pooling (BaseCTR) for this interest-matching CTR task.
2. **Capacity:** DIEN’s extra sequential machinery did not help at 5 epochs / 2k samples.
3. **Embedding width:** 16 > 32 ≈ 64 > 128; extra dimensions mainly bought train-set memorization.
4. **Regularization / early stopping:** several runs show val LogLoss rising while train loss falls after epoch 3–4. A production training loop should checkpoint on validation LogLoss or AUC, not last epoch.

These are synthetic-data numbers. They demonstrate a controlled ablation, not production CTR on industrial logs.
