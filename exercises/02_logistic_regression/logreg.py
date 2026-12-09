"""Exercise 02: logistic regression trained by batch gradient descent.

Fill in every function that raises ``NotImplementedError``. See README.md.
Labels are in {0, 1}. ``w`` has shape ``(n_features,)``, ``b`` is a float.
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Element-wise logistic function, numerically stable (no overflow warning for |z| = 1000)."""
    raise NotImplementedError("ex02: sigmoid")


def bce_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    """Mean binary cross-entropy between labels ``y`` and probabilities ``p``.

    Must stay finite when ``p`` is exactly 0 or 1.
    """
    raise NotImplementedError("ex02: bce_loss")


def bce_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    """Analytic gradient ``(dL/dw, dL/db)`` of the mean BCE of ``sigmoid(X @ w + b)``.

    Derive it on paper first (see README).
    """
    raise NotImplementedError("ex02: bce_grad")


class Standardizer:
    """Zero-mean, unit-variance scaling learned on the training set only."""

    def fit(self, X: np.ndarray) -> "Standardizer":
        """Store per-column mean and std (population std, ``ddof=0``, like scikit-learn's
        ``StandardScaler``). Returns ``self``."""
        raise NotImplementedError("ex02: Standardizer.fit")

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale ``X`` with the stored statistics. A constant column must not divide by zero."""
        raise NotImplementedError("ex02: Standardizer.transform")


def train(
    X: np.ndarray, y: np.ndarray, lr: float = 0.1, n_epochs: int = 500
) -> tuple[np.ndarray, float, list[float]]:
    """Full-batch gradient descent from ``w = 0, b = 0``.

    Returns ``(w, b, history)`` where ``history[i]`` is the training loss *before* the update of
    epoch ``i`` (so ``len(history) == n_epochs``).
    """
    raise NotImplementedError("ex02: train")


def predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Probability of class 1 for each sample."""
    raise NotImplementedError("ex02: predict_proba")


def predict(X: np.ndarray, w: np.ndarray, b: float, threshold: float = 0.5) -> np.ndarray:
    """Class in {0, 1} for each sample (1 when the probability is >= ``threshold``)."""
    raise NotImplementedError("ex02: predict")
