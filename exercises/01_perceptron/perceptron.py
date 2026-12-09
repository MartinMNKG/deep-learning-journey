"""Exercise 01: the perceptron (Rosenblatt, 1958).

Fill in every function that raises ``NotImplementedError``. See README.md.
"""

import matplotlib.pyplot as plt
import numpy as np


class Perceptron:
    """Binary linear classifier trained with the perceptron update rule.

    Labels are in {-1, +1}. After ``fit``:
      - ``w_``: weights, shape ``(n_features,)``
      - ``b_``: bias, a float
      - ``n_updates_``: list with the number of updates made at each epoch
    """

    def __init__(self, lr: float = 1.0, n_epochs: int = 100, seed: int = 0):
        self.lr = lr
        self.n_epochs = n_epochs
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Perceptron":
        """Learn ``w_`` and ``b_``.

        Visit the samples one by one (shuffled each epoch with ``self.seed``), update the
        parameters only on misclassified samples, and stop as soon as an epoch makes no update.
        Returns ``self``.
        """
        raise NotImplementedError("ex01: Perceptron.fit")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Signed score of each sample, shape ``(n_samples,)``."""
        raise NotImplementedError("ex01: Perceptron.decision_function")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted labels in {-1, +1}, shape ``(n_samples,)``. A score of exactly 0 maps to +1."""
        raise NotImplementedError("ex01: Perceptron.predict")


def plot_decision_boundary(model, X: np.ndarray, y: np.ndarray, ax=None, features=(0, 1)):
    """Plot two features of ``X`` and the model's decision boundary in that plane.

    Provided (not part of the exercise). The other features are fixed at their mean.
    """
    ax = ax or plt.gca()
    i, j = features
    pad = 0.5
    xs = np.linspace(X[:, i].min() - pad, X[:, i].max() + pad, 200)
    ys = np.linspace(X[:, j].min() - pad, X[:, j].max() + pad, 200)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.tile(X.mean(axis=0), (xx.size, 1))
    grid[:, i], grid[:, j] = xx.ravel(), yy.ravel()
    zz = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.2, levels=[-2, 0, 2], colors=["tab:red", "tab:blue"])
    ax.scatter(X[:, i], X[:, j], c=np.where(y > 0, "tab:blue", "tab:red"), edgecolors="k", s=25)
    ax.set_xlabel(f"feature {i}")
    ax.set_ylabel(f"feature {j}")
    return ax
