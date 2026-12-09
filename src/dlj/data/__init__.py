"""Dataset loaders. Every loader returns NumPy arrays: X float64, y int64."""

from dlj.data._cache import data_dir
from dlj.data.mnist import load_mnist
from dlj.data.synthetic import make_moons_split, make_xor
from dlj.data.tabular import load_breast_cancer, load_iris_binary

__all__ = [
    "data_dir",
    "load_breast_cancer",
    "load_iris_binary",
    "load_mnist",
    "make_moons_split",
    "make_xor",
]
