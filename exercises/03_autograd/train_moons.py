"""Exercise 03 (part 2): train a small MLP built only from your ``Tensor`` operations.

Binary classification, labels in {0, 1}. The network outputs one logit per sample.
"""

import numpy as np

from dlj.numpy_nn.autograd import Tensor


def build_mlp(sizes: list[int], seed: int = 0) -> list[Tensor]:
    """Create the parameters ``[W1, b1, W2, b2, ...]`` for layer sizes such as ``[2, 16, 16, 1]``.

    ``Wi`` has shape ``(sizes[i], sizes[i+1])``; choose a sensible random initialization.
    """
    raise NotImplementedError("ex03: build_mlp")


def forward(params: list[Tensor], X: Tensor) -> Tensor:
    """Logits of shape ``(n_samples, 1)``: hidden layers with a nonlinearity, last layer linear.

    Watch the shapes in your loss: logits are ``(n, 1)`` but ``y`` is ``(n,)``. Combining them
    directly broadcasts silently to ``(n, n)``; reshape ``y`` to ``(n, 1)`` first.
    """
    raise NotImplementedError("ex03: forward")


def train(
    X: np.ndarray,
    y: np.ndarray,
    sizes: list[int] | None = None,
    lr: float = 0.5,
    n_epochs: int = 1000,
    seed: int = 0,
) -> tuple[list[Tensor], list[float]]:
    """Full-batch gradient descent on the binary cross-entropy. ``sizes`` defaults to
    ``[2, 16, 16, 1]``. Returns ``(params, history)`` with the loss of each epoch.

    The tests call ``train(X, y)`` with the defaults: tune ``lr`` and ``n_epochs`` if your
    initialization or nonlinearity needs it, and say why in REPORT.md.
    """
    raise NotImplementedError("ex03: train")


def accuracy(params: list[Tensor], X: np.ndarray, y: np.ndarray) -> float:
    """Fraction of correctly classified samples (class 1 when the logit is >= 0)."""
    raise NotImplementedError("ex03: accuracy")
