"""Your explicit forward/backward layers vs PyTorch (float64)."""

import numpy as np
import torch
import torch.nn.functional as F

from dlj.numpy_nn.layers import Linear, Parameter, ReLU, Sequential
from dlj.numpy_nn.losses import SoftmaxCrossEntropy

ATOL = 1e-6


def test_linear_forward_backward():
    rng = np.random.default_rng(0)
    layer = Linear(4, 3, seed=0)
    assert layer.weight.value.shape == (4, 3) and layer.bias.value.shape == (3,)
    x = rng.standard_normal((5, 4))
    g = rng.standard_normal((5, 3))
    out = layer.forward(x)
    grad_x = layer.backward(g)

    tx = torch.tensor(x, requires_grad=True)
    tw = torch.tensor(layer.weight.value, requires_grad=True)
    tb = torch.tensor(layer.bias.value, requires_grad=True)
    tout = F.linear(tx, tw.T, tb)
    tout.backward(torch.tensor(g))
    np.testing.assert_allclose(out, tout.detach().numpy(), atol=ATOL)
    np.testing.assert_allclose(grad_x, tx.grad.numpy(), atol=ATOL)
    np.testing.assert_allclose(layer.weight.grad, tw.grad.numpy(), atol=ATOL)
    np.testing.assert_allclose(layer.bias.grad, tb.grad.numpy(), atol=ATOL)
    assert all(isinstance(p, Parameter) for p in layer.params()) and len(layer.params()) == 2


def test_relu_forward_backward():
    x = np.array([[-1.0, 0.0, 2.0], [3.0, -4.0, 0.5]])
    g = np.arange(6.0).reshape(2, 3)
    relu = ReLU()
    np.testing.assert_array_equal(relu.forward(x), np.maximum(x, 0))
    tx = torch.tensor(x, requires_grad=True)
    torch.relu(tx).backward(torch.tensor(g))
    np.testing.assert_allclose(relu.backward(g), tx.grad.numpy(), atol=ATOL)
    assert relu.params() == []


def test_sequential_chains_backward():
    rng = np.random.default_rng(1)
    net = Sequential(Linear(4, 8, seed=1), ReLU(), Linear(8, 3, seed=2))
    assert len(net.params()) == 4
    x = rng.standard_normal((6, 4))
    g = rng.standard_normal((6, 3))
    out = net.forward(x)
    grad_x = net.backward(g)

    w1, b1, w2, b2 = (torch.tensor(p.value, requires_grad=True) for p in net.params())
    tx = torch.tensor(x, requires_grad=True)
    tout = F.linear(torch.relu(F.linear(tx, w1.T, b1)), w2.T, b2)
    tout.backward(torch.tensor(g))
    np.testing.assert_allclose(out, tout.detach().numpy(), atol=ATOL)
    np.testing.assert_allclose(grad_x, tx.grad.numpy(), atol=ATOL)
    for p, tp in zip(net.params(), (w1, b1, w2, b2), strict=True):
        np.testing.assert_allclose(p.grad, tp.grad.numpy(), atol=ATOL)


def test_softmax_cross_entropy_matches_torch():
    rng = np.random.default_rng(2)
    logits = rng.standard_normal((7, 5)) * 3
    y = rng.integers(0, 5, size=7)
    loss_fn = SoftmaxCrossEntropy()
    loss = loss_fn.forward(logits, y)
    grad = loss_fn.backward()
    tl = torch.tensor(logits, requires_grad=True)
    tloss = F.cross_entropy(tl, torch.tensor(y))
    tloss.backward()
    assert abs(loss - tloss.item()) < ATOL
    np.testing.assert_allclose(grad, tl.grad.numpy(), atol=ATOL)


def test_softmax_cross_entropy_large_logits():
    loss_fn = SoftmaxCrossEntropy()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        loss = loss_fn.forward(np.array([[1000.0, 0.0, -1000.0]]), np.array([1]))
        grad = loss_fn.backward()
    assert np.isfinite(loss) and abs(loss - 1000.0) < 1e-6
    assert np.all(np.isfinite(grad))


def test_he_init_std_uses_fan_in():
    # Non-square on purpose: fan_in = 1000, fan_out = 250.
    w = Linear(1000, 250, init="he", seed=0).weight.value
    expected = np.sqrt(2 / 1000)
    assert abs(w.std() - expected) / expected < 0.05, f"std {w.std():.4f}, expected {expected:.4f}"
    assert abs(w.mean()) < 0.01


def test_xavier_init_std():
    w = Linear(1000, 250, init="xavier", seed=0).weight.value
    expected = np.sqrt(2 / (1000 + 250))  # Glorot normal
    assert abs(w.std() - expected) / expected < 0.05, f"std {w.std():.4f}, expected {expected:.4f}"


def test_bias_starts_at_zero():
    np.testing.assert_array_equal(Linear(5, 3, seed=0).bias.value, np.zeros(3))


def test_init_is_seeded():
    a = Linear(10, 10, seed=3).weight.value
    b = Linear(10, 10, seed=3).weight.value
    c = Linear(10, 10, seed=4).weight.value
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c), "different seeds must give different weights"


def test_base_module_error_names_the_missing_method():
    """A typo like ``def foward`` must not hide behind an empty "not started" reason."""
    import pytest

    from dlj.numpy_nn.layers import Module

    class Typo(Module):
        def foward(self, x):  # deliberate typo
            return x

    with pytest.raises(NotImplementedError, match="Typo.forward"):
        Typo().forward(np.zeros(2))
