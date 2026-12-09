"""Optimizers (exercise 04). They read ``p.grad`` and update ``p.value`` in place.

Both must reproduce the update rules of ``torch.optim.SGD`` (no dampening, no Nesterov, no
weight decay) and ``torch.optim.Adam`` (with bias correction, no weight decay) **exactly**:
the tests compare full trajectories. Read the PyTorch documentation pages of these optimizers.
"""

import numpy as np  # noqa: F401  (you will need it)

from dlj.numpy_nn.layers import Parameter


class SGD:
    def __init__(self, params: list[Parameter], lr: float, momentum: float = 0.0):
        raise NotImplementedError("ex04: SGD.__init__")

    def zero_grad(self) -> None:
        """Set every gradient to zero (in place)."""
        raise NotImplementedError("ex04: SGD.zero_grad")

    def step(self) -> None:
        raise NotImplementedError("ex04: SGD.step")


class Adam:
    def __init__(
        self,
        params: list[Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        raise NotImplementedError("ex04: Adam.__init__")

    def zero_grad(self) -> None:
        raise NotImplementedError("ex04: Adam.zero_grad")

    def step(self) -> None:
        raise NotImplementedError("ex04: Adam.step")
