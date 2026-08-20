# IndiRec-PyTorch

> A Deep Learning Recommendation System Framework Built with PyTorch

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 🚀 Overview

**IndiRec-PyTorch** is a research-oriented deep learning recommendation system framework developed using **PyTorch**.

The project focuses on understanding and implementing modern recommendation algorithms used in large-scale personalized systems such as:

- E-commerce platforms
- Video streaming applications
- Social media feeds
- Online learning platforms
- Personalized search engines

This repository provides modular implementations of state-of-the-art architectures for:

- Click-Through Rate (CTR) Prediction
- Multi-Task Learning (MTL)
- Sequential Recommendation
- User Interest Modeling

The goal of this project is to bridge the gap between recommendation system research papers and practical machine learning engineering.

---

## ✨ Key Features

### 🔥 Modern Recommendation Architectures
Implemented deep learning recommendation models including:

- **DIN** (Deep Interest Network)
- **DIEN** (Deep Interest Evolution Network)
- **ESMM** (Entire Space Multi-Task Model)
- **MoE** (Mixture of Experts)
- **MMoE** (Multi-gate Mixture-of-Experts)
- **CGC** (Customized Gate Control)
- **PLE** (Progressive Layered Extraction)
- **AITM** (Adaptive Information Transfer Model)
- **SIM** (Search-based Interest Model)
- **ETA** (End-to-End Target-Conditioned Sequence Model)

### 🏗 Engineering Focus
The repository follows a production-style ML architecture:

- **Modular Model Design**: Decoupled component layers and task heads.
- **Config-driven Experiments**: Clean dataclass hyperparameter management.
- **Reproducible Pipeline**: Integrated `set_seed(42)` across NumPy, Python, and PyTorch.
- **Dataset Abstraction**: Data generators and PyTorch DataLoader integration.
- **Experiment Tracking**: Structured logging and TensorBoard integration.
- **Evaluation Framework**: Built-in benchmark suite for CTR and Multi-Task targets.
- **Unit Testing Support**: Automated test coverage for all model forward passes.

### 📊 Evaluation Metrics
Models are evaluated using:

- **ROC-AUC** (Area Under ROC Curve)
- **LogLoss** (Binary Cross-Entropy)
- **GAUC** (Grouped Area Under Curve per User)
- **Accuracy**
- **RMSE** (Root Mean Squared Error)

---

## 📚 Implemented Recommendation Architectures

| Model | Category | Main Idea | Research Reference |
|---|---|---|---|
| **BaseCTR** | CTR Prediction | Neural baseline for user-item interaction prediction | Deep Learning CTR Baseline |
| **Wide & Deep** | CTR Prediction | Combines memorization and generalization for recommendations | Google Research |
| **DeepFM** | CTR Prediction | Learns low and high-order feature interactions using FM + Deep Networks | IJCAI 2017 |
| **DCN** | CTR Prediction | Explicit feature crossing with deep neural learning | Google Research |
| **DIN** | CTR Prediction | Attention-based user interest extraction from historical behavior | KDD 2018 |
| **DIEN** | Sequential Recommendation | Models evolution of user interests over time | AAAI 2019 |
| **GRU4Rec** | Sequential Recommendation | RNN-based session recommendation model | ICLR 2016 |
| **SASRec** | Sequential Recommendation | Transformer-based sequential recommendation using self-attention | ICDM 2018 |
| **BERT4Rec** | Sequential Recommendation | Bidirectional Transformer architecture for recommendation | CIKM 2019 |
| **ESMM** | Multi-Task Learning | Joint CTR and conversion prediction framework | SIGIR 2018 |
| **MMoE** | Multi-Task Learning | Task-specific expert routing for multiple objectives | KDD 2018 |
| **PLE** | Multi-Task Learning | Progressive extraction of shared and task-specific knowledge | RecSys 2020 |
| **S3-Rec** | Self-Supervised Recommendation | Self-supervised learning for sequential user behavior modeling | CIKM 2020 |
| **SIM** | Long Sequence Recommendation | Efficient modeling of long user behavior history | KDD 2020 |
| **ETA** | Long Sequence Recommendation | Efficient retrieval from ultra-long behavior sequences | WWW 2022 |
---

## 📂 Project Structure

```
IndiRec-PyTorch/
│
├── models/
│   ├── ctr/
│   │   ├── din.py
│   │   ├── dien.py
│   │   └── base_ctr.py
│   │
│   ├── mtl/
│   │   ├── esmm.py
│   │   ├── moe.py
│   │   ├── mmoe.py
│   │   ├── cgc.py
│   │   ├── ple.py
│   │   ├── aitm.py
│   │   └── kuaishou_ebr.py
│   │
│   ├── sequence/
│   │   ├── sim.py
│   │   └── eta.py
│   │
│   └── modules.py
│
├── datasets/
│   ├── dataset.py
│   └── mock_data.py
│
├── configs/
│   └── config.py
│
├── utils/
│   ├── metrics.py
│   ├── logger.py
│   └── seed.py
│
├── experiments/
│   ├── train_ctr.py
│   ├── train_mtl.py
│   └── evaluate.py
│
├── tests/
│   └── test_models.py
│
├── requirements.txt
├── LICENSE
├── CONTRIBUTING.md
└── README.md
```

---

## ⚙️ Installation & Usage

### Clone Repository

```bash
git clone https://github.com/Saadmadni84/IndiRec-PyTorch.git
cd IndiRec-PyTorch
```

### Install Dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run Experiments & Evaluation

```bash
# Train CTR Model (DIN / DIEN / BaseCTR)
python experiments/train_ctr.py --model DIN --epochs 5

# Embedding-dimension ablation (DIN)
python experiments/train_ctr.py --model DIN --epochs 5 --embedding_dim 16

# Train Multi-Task Model (MMoE / PLE / ESMM)
python experiments/train_mtl.py --model MMoE --epochs 5

# Run Full Benchmark Evaluation
python experiments/evaluate.py

# Run Unit Tests
python -m unittest discover tests
```

Measured CTR results (seed 42, 5 epochs) are in [`experiments/RESULTS.md`](experiments/RESULTS.md):

| Model | Val ROC-AUC | Val LogLoss |
|---|---|---|
| BaseCTR | 0.7678 | 0.5768 |
| **DIN** | **0.8052** | **0.5467** |
| DIEN | 0.6342 | 0.7078 |

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
