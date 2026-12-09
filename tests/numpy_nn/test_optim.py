"""Your optimizers must follow exactly the same trajectory as PyTorch's on a fixed quadratic."""

import numpy as np
import pytest
import torch

from dlj.numpy_nn.layers import Parameter
from dlj.numpy_nn.optim import SGD, Adam

A = np.array([1.0, 10.0, 0.1])
C = np.array([3.0, -1.0, 2.0])
P0 = np.array([0.5, 0.5, 0.5])


def _quadratic_grad(p):
    return 2 * A * (p - C)  # gradient of sum(A * (p - C)**2): the problem, not the optimizer


def _mine(opt_cls, steps, **kw):
    p = Parameter(P0.copy(), np.zeros(3))
    opt = opt_cls([p], **kw)
    traj = []
    for _ in range(steps):
        opt.zero_grad()
        p.grad += _quadratic_grad(p.value)
        opt.step()
        traj.append(p.value.copy())
    return np.array(traj)


def _torch(opt_cls, steps, **kw):
    p = torch.tensor(P0.copy(), requires_grad=True)
    opt = opt_cls([p], **kw)
    a, c = torch.tensor(A), torch.tensor(C)
    traj = []
    for _ in range(steps):
        opt.zero_grad()
        (a * (p - c) ** 2).sum().backward()
        opt.step()
        traj.append(p.detach().numpy().copy())
    return np.array(traj)


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_sgd_matches_torch(momentum):
    mine = _mine(SGD, 5, lr=0.01, momentum=momentum)
    ref = _torch(torch.optim.SGD, 5, lr=0.01, momentum=momentum)
    np.testing.assert_allclose(mine, ref, atol=1e-8)


def test_adam_matches_torch():
    mine = _mine(Adam, 5, lr=0.1, betas=(0.9, 0.999), eps=1e-8)
    ref = _torch(torch.optim.Adam, 5, lr=0.1, betas=(0.9, 0.999), eps=1e-8)
    np.testing.assert_allclose(mine, ref, atol=1e-8)


def test_zero_grad():
    p = Parameter(np.ones(3), np.full(3, 5.0))
    SGD([p], lr=0.1).zero_grad()
    np.testing.assert_array_equal(p.grad, np.zeros(3))
