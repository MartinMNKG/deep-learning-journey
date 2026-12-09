"""Loss functions with explicit gradients (exercise 04)."""

import numpy as np


class SoftmaxCrossEntropy:
    """Softmax followed by the mean negative log-likelihood, fused for numerical stability.

    ``forward(logits, y)`` with ``logits`` of shape ``(n, k)`` and integer labels ``y`` of shape
    ``(n,)`` returns the mean loss (a float, same value as ``torch.nn.functional.cross_entropy``).
    ``backward()`` returns dL/d(logits), shape ``(n, k)``, for the last ``forward`` call.
    Must stay finite for logits around ±1000.
    """

    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        raise NotImplementedError("ex04: SoftmaxCrossEntropy.forward")

    def backward(self) -> np.ndarray:
        raise NotImplementedError("ex04: SoftmaxCrossEntropy.backward")
