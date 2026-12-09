# Deep Learning Journey

![CI](https://github.com/MartinMNKG/deep-learning-journey/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A hands-on path through neural networks, **from a perceptron written in pure NumPy to
Transformers, GNNs, generative models and model serving**. Every exercise uses a real public
dataset, has a measurable success criterion and automated tests, and adds code to a small
library, `dlj`, that later exercises reuse.

## Roadmap & progress

| # | Exercise | Dataset | Status | Result |
|---|----------|---------|--------|--------|
| **Module 1: NumPy from scratch** | | | | |
| 01 | Perceptron | Iris (2 classes) | ⬜ todo | |
| 02 | Logistic regression + gradient check | Breast Cancer Wisconsin | ⬜ todo | |
| 03 | Mini autograd engine | Two moons, XOR | ⬜ todo | |
| 04 | NumPy MLP + SGD/Momentum/Adam | MNIST | ⬜ todo | |
| **Module 2: rigorous PyTorch, classification** | | | | |
| 05 | PyTorch port + training utilities | Fashion-MNIST | ⬜ todo | |
| 06 | Imbalanced tabular classification | Adult Income | ⬜ todo | |
| 07 | Regularization & optimization study | CIFAR-10 (subset) | ⬜ todo | |
| **Module 3: vision / CNN** | | | | |
| 08 | Convolution from scratch + CNN | CIFAR-10 | ⬜ todo | |
| 09 | ResNet, augmentation, transfer learning | Oxford-IIIT Pet | ⬜ todo | |
| **Module 4: sequences** | | | | |
| 10 | Char-level LSTM | Tiny Shakespeare | ⬜ todo | |
| 11 | Time-series forecasting | Jena Climate | ⬜ todo | |
| **Module 5: attention / Transformers** | | | | |
| 12 | Decoder-only Transformer from scratch | Tiny Shakespeare | ⬜ todo | |
| 13 | Text classification, own model vs fine-tuning | AG News | ⬜ todo | |
| **Module 6: advanced** | | | | |
| 14 | Graph convolutional network | Cora | ⬜ todo | |
| 15 | VAE, then DDPM | MNIST / Fashion-MNIST | ⬜ todo | |
| **Module 7: ML engineering** | | | | |
| 16 | Export, FastAPI inference, Docker | model from ex. 09 | ⬜ todo | |

## Repository layout

```
src/dlj/          library grown across exercises (data loaders, NumPy NN, PyTorch utils, …)
exercises/NN_*/   statement (README), skeleton to implement, tests, REPORT.md
docs/interview/   interview questions per module, answered in writing
tests/            tests of the library infrastructure
```

## How to run

```bash
uv sync --extra dev          # Python 3.12 environment with dev tools
uv run pytest -rs            # fast tests; unfinished exercises show as "not started"
uv run pytest -m slow        # full training runs and dataset downloads
```

## Workflow

One branch per exercise (`ex/NN-name`), Conventional Commits, pull requests with a template,
squash/rebase merges into a protected `main`, a tagged release per module (`v0.1.0` = Module 1, …).
See [`CHANGELOG.md`](CHANGELOG.md).

## How this repo is built

The exercise scaffolding (statements, function signatures, tests, CI) was generated with an AI
assistant. **All solutions, experiments and reports are written by the author.**

## License

[MIT](LICENSE)
