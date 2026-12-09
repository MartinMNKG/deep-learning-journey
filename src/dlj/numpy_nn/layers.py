"""Neural-network layers with explicit forward and backward passes (exercise 04).

No autograd here, on purpose: every layer computes its own gradients. During ``forward`` a
layer stores what it needs (its input, a mask, ...) for ``backward``.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Parameter:
    """A trainable array and the gradient of the loss with respect to it (same shape)."""

    value: np.ndarray
    grad: np.ndarray


class Module:
    """Base class (provided). Subclasses implement ``forward`` and ``backward``."""

    training: bool = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{type(self).__name__}.forward is not overridden")

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """Given dL/d(output), fill the gradients of the parameters and return dL/d(input)."""
        raise NotImplementedError(f"{type(self).__name__}.backward is not overridden")

    def params(self) -> list[Parameter]:
        return []

    def train(self) -> "Module":
        self.training = True
        return self

    def eval(self) -> "Module":
        self.training = False
        return self


class Linear(Module):
    """``y = x @ W + b`` with ``W`` of shape ``(in_features, out_features)`` and ``b`` of
    shape ``(out_features,)``. ``backward`` **overwrites** (does not accumulate) the gradients.

    ``init``: ``"he"`` (for ReLU networks) or ``"xavier"`` (Glorot *normal*, for tanh), both
    drawn from a zero-mean normal distribution; the bias starts at zero.
    The initialization must be reproducible from ``seed``.

    Contract used by the tests and the optimizers:
      - attributes ``self.weight`` and ``self.bias``, both ``Parameter``;
      - ``params()`` returns ``[self.weight, self.bias]`` in that order.
    """

    def __init__(self, in_features: int, out_features: int, init: str = "he", seed: int = 0):
        raise NotImplementedError("ex04: Linear.__init__")

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ex04: Linear.forward")

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ex04: Linear.backward")

    def params(self) -> list[Parameter]:
        raise NotImplementedError("ex04: Linear.params")


class ReLU(Module):
    """Element-wise ``max(x, 0)``; the gradient at exactly 0 is 0."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ex04: ReLU.forward")

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ex04: ReLU.backward")


class Sequential(Module):
    """Chains modules: ``forward`` in order, ``backward`` in reverse order.

    ``params()`` concatenates the ``params()`` of the modules, in module order.
    """

    def __init__(self, *modules: Module):
        self.modules = list(modules)

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ex04: Sequential.forward")

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ex04: Sequential.backward")

    def params(self) -> list[Parameter]:
        raise NotImplementedError("ex04: Sequential.params")
