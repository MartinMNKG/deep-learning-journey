"""Synthetic 2-D classification problems."""

import numpy as np
from sklearn import datasets

from dlj.data.tabular import Split, _split


def make_moons_split(
    n_samples: int = 1000, noise: float = 0.2, seed: int = 0, test_size: float = 0.2
) -> Split:
    """Two interleaving half-circles (not linearly separable). Labels in {0, 1}."""
    X, y = datasets.make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    return _split(X, y, seed, test_size)


def make_xor(n_samples: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Four Gaussian blobs around (±1, ±1); label 1 iff the signs of x and y differ."""
    rng = np.random.default_rng(seed)
    centers = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], dtype=np.float64)
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    idx = rng.integers(0, 4, size=n_samples)
    X = centers[idx] + 0.25 * rng.standard_normal((n_samples, 2))
    return X, labels[idx]
