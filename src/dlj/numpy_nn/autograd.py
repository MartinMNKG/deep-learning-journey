"""A tiny reverse-mode automatic differentiation engine on NumPy arrays (exercise 03).

Each ``Tensor`` remembers the tensors it was computed from (``_parents``) and how to push its
gradient back to them. ``backward()`` visits the graph in reverse topological order.

Fill in every method that raises ``NotImplementedError``. See exercises/03_autograd/README.md.
"""

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Reduce ``grad`` (shape after broadcasting) back to ``shape`` (shape before broadcasting).

    Example: an input of shape ``(4,)`` added to a ``(3, 4)`` tensor receives a ``(3, 4)``
    gradient that must become ``(4,)``.
    """
    raise NotImplementedError("ex03: _unbroadcast")


class Tensor:
    """An n-dimensional float64 array that records operations for backpropagation.

    Attributes:
        data: the value, ``np.ndarray`` of dtype float64.
        grad: ``None`` until ``backward`` reaches this tensor, then an array of ``data.shape``.
        requires_grad: whether a gradient should be stored on this tensor.
    """

    def __init__(self, data, requires_grad: bool = False, _parents: tuple = (), _op: str = ""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad
        self._parents = _parents
        self._op = _op
        self._backward = lambda: None  # set by each operation: pushes self.grad to the parents

    def __repr__(self) -> str:
        return f"Tensor({self.data!r}, op={self._op!r})"

    @property
    def shape(self) -> tuple:
        return self.data.shape

    # ---- binary operations (the other operand may be a Tensor, an array or a number) ----
    def __add__(self, other) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__add__")

    def __radd__(self, other) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__radd__")

    def __sub__(self, other) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__sub__")

    def __rsub__(self, other) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__rsub__")

    def __mul__(self, other) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__mul__")

    def __rmul__(self, other) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__rmul__")

    def __truediv__(self, other) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__truediv__")

    def __matmul__(self, other) -> "Tensor":
        """Matrix product of 2-D tensors."""
        raise NotImplementedError("ex03: Tensor.__matmul__")

    # ---- unary operations ----
    def __neg__(self) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.__neg__")

    def __pow__(self, exponent: float) -> "Tensor":
        """Element-wise power by a constant (number) exponent."""
        raise NotImplementedError("ex03: Tensor.__pow__")

    def relu(self) -> "Tensor":
        """max(x, 0). Convention (same as PyTorch): the gradient at exactly 0 is 0."""
        raise NotImplementedError("ex03: Tensor.relu")

    def tanh(self) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.tanh")

    def exp(self) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.exp")

    def log(self) -> "Tensor":
        """Natural logarithm."""
        raise NotImplementedError("ex03: Tensor.log")

    def sigmoid(self) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.sigmoid")

    # ---- reductions and shape ----
    def sum(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.sum")

    def mean(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.mean")

    def reshape(self, *shape: int) -> "Tensor":
        raise NotImplementedError("ex03: Tensor.reshape")

    @property
    def T(self) -> "Tensor":
        """Transpose of a 2-D tensor."""
        raise NotImplementedError("ex03: Tensor.T")

    # ---- backpropagation ----
    def backward(self, grad: np.ndarray | None = None) -> None:
        """Backpropagate from this tensor through the whole graph.

        ``grad`` is the gradient of the final scalar w.r.t. this tensor. It may be omitted only
        when this tensor is a scalar (it then defaults to 1); otherwise raise ``ValueError``.
        Gradients **accumulate** into ``.grad`` (call ``zero_grad`` between steps).
        """
        raise NotImplementedError("ex03: Tensor.backward")

    def zero_grad(self) -> None:
        """Reset the stored gradient."""
        raise NotImplementedError("ex03: Tensor.zero_grad")
