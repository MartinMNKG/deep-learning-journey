"""Small tabular datasets shipped with scikit-learn (originally from the UCI repository)."""

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split

Split = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _split(X, y, seed: int, test_size: float) -> Split:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return (
        X_train.astype(np.float64),
        X_test.astype(np.float64),
        y_train.astype(np.int64),
        y_test.astype(np.int64),
    )


def load_iris_binary(seed: int = 0, test_size: float = 0.3) -> Split:
    """Iris restricted to setosa vs versicolor (linearly separable). Labels in {-1, +1}.

    Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/53/iris
    """
    iris = datasets.load_iris()
    mask = iris.target < 2
    X = iris.data[mask]
    y = np.where(iris.target[mask] == 0, -1, 1)
    return _split(X, y, seed, test_size)


def load_breast_cancer(seed: int = 0, test_size: float = 0.2) -> Split:
    """Breast Cancer Wisconsin (Diagnostic), 569 samples, 30 features. Labels in {0, 1}.

    Not standardized on purpose. Source: https://archive.ics.uci.edu/dataset/17
    """
    bc = datasets.load_breast_cancer()
    return _split(bc.data, bc.target, seed, test_size)
