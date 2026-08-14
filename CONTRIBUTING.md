# Contributing to RecSystem-PyTorch

Thank you for your interest in contributing to **RecSystem-PyTorch**! We welcome bug reports, feature implementations, documentation improvements, and model additions.

## How to Contribute

### 1. Reporting Bugs & Feature Requests
- Open an issue describing the problem or proposed feature clearly.
- Provide step-by-step instructions to reproduce any bug, including Python and PyTorch versions.

### 2. Adding a New Model
When adding a new Recommendation System model:
1. Place the model under the appropriate subdirectory:
   - `models/ctr/` for Click-Through Rate prediction models.
   - `models/mtl/` for Multi-Task Learning architectures.
   - `models/sequence/` for Sequential / Session-based models.
2. Ensure the class inherits from `torch.nn.Module`.
3. Add Google-style docstrings, type hints, and complete paper references.
4. Add corresponding unit tests and update training scripts.

### 3. Code Style Guidelines
- Follow [PEP 8](https://peps.python.org/pep-0008/) naming conventions.
- Provide type hints for function signatures.
- Keep function and variable names descriptive (e.g., `user_embedding` instead of `u_emb`).
- Document key components with informative docstrings.

### 4. Pull Request Process
1. Fork the repository and create your feature branch:
   ```bash
   git checkout -b feature/awesome-model
   ```
2. Run test suites and verify synthetic dataset benchmarks pass:
   ```bash
   python -m unittest discover tests
   ```
3. Commit your changes with clean commit messages:
   ```bash
   git commit -m "feat(model): add ESMM multi-task learning architecture"
   ```
4. Push to your branch and submit a Pull Request.

Thank you for making recommendation system research reproducible and accessible!
