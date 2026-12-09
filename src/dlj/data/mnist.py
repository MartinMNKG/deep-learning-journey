"""MNIST handwritten digits (OpenML ``mnist_784``), cached locally as a compressed .npz."""

import numpy as np

from dlj.data._cache import data_dir

N_TRAIN = 60000


def _fetch_openml(**kwargs):
    from sklearn.datasets import fetch_openml

    return fetch_openml(
        "mnist_784", version=1, as_frame=False, return_X_y=True, parser="liac-arff", **kwargs
    )


def _download(path) -> None:
    X, y = _fetch_openml(data_home=str(path.parent / "openml"))
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, X=X.astype(np.uint8), y=y.astype(np.int64))
    tmp.replace(path)  # atomic: an interrupted download never leaves a valid-looking cache


def load_mnist(flatten: bool = True, normalize: bool = True):
    """Return ``X_train, X_test, y_train, y_test`` with the standard 60000/10000 split.

    ``X`` is float64, shape ``(n, 784)`` (or ``(n, 28, 28)`` if not ``flatten``),
    in [0, 1] if ``normalize`` else in [0, 255]. ``y`` is int64 in 0..9.
    The first call downloads about 15 MB from openml.org.
    """
    path = data_dir() / "mnist.npz"
    if not path.exists():
        _download(path)
    with np.load(path) as f:
        X, y = f["X"].astype(np.float64), f["y"].astype(np.int64)
    if normalize:
        X /= 255.0
    if not flatten:
        X = X.reshape(-1, 28, 28)
    return X[:N_TRAIN], X[N_TRAIN:], y[:N_TRAIN], y[N_TRAIN:]
