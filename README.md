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

## 🧠 Implemented Models

| Model | Category | Main Idea | Reference / Paper |
|---|---|---|---|
| **BaseCTR** | CTR Prediction | Basic deep learning CTR baseline | Sum-pooling baseline |
| **DIN** | CTR Prediction | Attention-based user interest extraction | [Zhou et al., KDD 2018](https://arxiv.org/abs/1706.06978) |
| **DIEN** | Sequential Recommendation | Models evolution of user interests via AUGRU | [Zhou et al., AAAI 2019](https://arxiv.org/abs/1809.03672) |
| **ESMM** | Multi-Task Learning | Joint pCTR and pCVR conversion prediction | [Ma et al., SIGIR 2018](https://arxiv.org/abs/1804.07931) |
| **MoE** | Multi-Task Learning | Expert networks with gating | [Shazeer et al., ICLR 2017](https://arxiv.org/abs/1701.06538) |
| **MMoE** | Multi-Task Learning | Task-specific expert routing | [Ma et al., KDD 2018](https://dl.acm.org/doi/10.1145/3219819.3220007) |
| **CGC** | Multi-Task Learning | Shared and task-specific experts | [Tang et al., RecSys 2020](https://dl.acm.org/doi/10.1145/3383313.3412236) |
| **PLE** | Multi-Task Learning | Progressive multi-layer expert extraction | [Tang et al., RecSys 2020](https://dl.acm.org/doi/10.1145/3383313.3412236) |
| **AITM** | Multi-Task Learning | Sequential information transfer for conversion funnels | [Gao et al., KDD 2021](https://arxiv.org/abs/2105.08489) |
| **SIM** | Sequential Recommendation | Long user behavior modeling via Search & Refine | [Pi et al., KDD 2020](https://arxiv.org/abs/2006.05639) |
| **ETA** | Sequential Recommendation | Efficient long sequence retrieval via SimHash LSH | [Chen et al., WWW 2022](https://arxiv.org/abs/2108.04468) |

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

# Train Multi-Task Model (MMoE / PLE / ESMM)
python experiments/train_mtl.py --model MMoE --epochs 5

# Run Full Benchmark Evaluation
python experiments/evaluate.py

# Run Unit Tests
python -m unittest discover tests
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
