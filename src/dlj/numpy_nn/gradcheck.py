"""Numerical gradient checking (written in exercise 02, reused in 03 and 04)."""

from collections.abc import Callable

import numpy as np


def numerical_gradient(
    f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Gradient of the scalar function ``f`` at ``x`` by **central** finite differences.

    Returns an array with the same shape as ``x``. ``x`` must be left unchanged when the
    function returns (you may modify it temporarily).
    """
    raise NotImplementedError("ex02: numerical_gradient")


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum element-wise relative error between ``a`` and ``b``.

    Must return 0.0 when ``a == b`` (including all zeros) and never divide by zero.
    """
    raise NotImplementedError("ex02: relative_error")
