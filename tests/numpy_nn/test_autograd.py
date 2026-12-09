"""Your autograd engine vs PyTorch, op by op (float64, atol 1e-6)."""

import numpy as np
import pytest
import torch

from dlj.numpy_nn.autograd import Tensor

ATOL = 1e-6


def _pair(shape, rng, positive=False):
    x = rng.standard_normal(shape)
    if positive:
        x = np.abs(x) + 0.5
    return Tensor(x.copy(), requires_grad=True), torch.tensor(x.copy(), requires_grad=True)


# name -> (shapes, fn applied to both libraries, positive inputs)
BINARY = {
    "add": (((3, 4), (3, 4)), lambda a, b: a + b),
    "sub": (((3, 4), (3, 4)), lambda a, b: a - b),
    "mul": (((3, 4), (3, 4)), lambda a, b: a * b),
    "truediv": (((3, 4), (3, 4)), lambda a, b: a / (b * b + 1.0)),
    "matmul": (((3, 4), (4, 5)), lambda a, b: a @ b),
    "broadcast_add_row": (((3, 4), (4,)), lambda a, b: a + b),
    "broadcast_mul_col": (((3, 4), (3, 1)), lambda a, b: a * b),
    "broadcast_sub_row": (((3, 4), (4,)), lambda a, b: a - b),
    "broadcast_div_col": (((3, 4), (3, 1)), lambda a, b: a / (b * b + 1.0)),
    "broadcast_both_sides": (((3, 1), (1, 4)), lambda a, b: a * b + a),
    "broadcast_scalar_shape": (((3, 4), ()), lambda a, b: a * b - b),
}

UNARY = {
    "radd": (lambda a: 2.0 + a, False),
    "rsub": (lambda a: 2.0 - a, False),
    "rmul": (lambda a: 3.0 * a, False),
    "neg": (lambda a: -a, False),
    "pow": (lambda a: a**2.5, True),
    "relu": (lambda a: a.relu(), False),
    "tanh": (lambda a: a.tanh(), False),
    "exp": (lambda a: a.exp(), False),
    "log": (lambda a: a.log(), True),
    "sigmoid": (lambda a: a.sigmoid(), False),
}


@pytest.mark.parametrize("name", list(BINARY))
def test_binary_ops(name):
    (sa, sb), fn = BINARY[name]
    rng = np.random.default_rng(0)
    a, ta = _pair(sa, rng)
    b, tb = _pair(sb, rng)
    out, tout = fn(a, b), fn(ta, tb)
    np.testing.assert_allclose(out.data, tout.detach().numpy(), atol=ATOL)
    out.sum().backward()
    tout.sum().backward()
    assert a.grad.shape == a.data.shape and b.grad.shape == b.data.shape
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)
    np.testing.assert_allclose(b.grad, tb.grad.numpy(), atol=ATOL)


@pytest.mark.parametrize("name", list(UNARY))
def test_unary_ops(name):
    fn, positive = UNARY[name]
    a, ta = _pair((4, 3), np.random.default_rng(1), positive=positive)
    out, tout = fn(a), fn(ta)
    np.testing.assert_allclose(out.data, tout.detach().numpy(), atol=ATOL)
    out.sum().backward()
    tout.sum().backward()
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)


@pytest.mark.parametrize(
    ("axis", "keepdims"), [(None, False), (0, False), (1, False), (1, True), (0, True)]
)
@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_reductions(reduce, axis, keepdims):
    a, ta = _pair((3, 4), np.random.default_rng(2))
    weights = np.random.default_rng(3).standard_normal(
        np.sum(a.data, axis=axis, keepdims=keepdims).shape
    )
    out = getattr(a, reduce)(axis=axis, keepdims=keepdims) * weights
    t_reduce = getattr(ta, reduce)
    tout = (t_reduce() if axis is None else t_reduce(dim=axis, keepdim=keepdims)) * torch.tensor(
        weights
    )
    np.testing.assert_allclose(out.data, tout.detach().numpy(), atol=ATOL)
    out.sum().backward()
    tout.sum().backward()
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)


def test_reshape():
    a, ta = _pair((3, 4), np.random.default_rng(4))
    w = np.arange(12.0).reshape(2, 6)
    (a.reshape(2, 6) * w).sum().backward()
    (ta.reshape(2, 6) * torch.tensor(w)).sum().backward()
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)


def test_transpose():
    a, ta = _pair((4, 3), np.random.default_rng(10))
    w = np.arange(12.0).reshape(3, 4)
    (a.T * w).sum().backward()
    (ta.T * torch.tensor(w)).sum().backward()
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)


def test_node_reuse_accumulates():
    a, ta = _pair((5,), np.random.default_rng(5))
    (a * a + a).sum().backward()
    (ta * ta + ta).sum().backward()
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)


def test_diamond_graph():
    a, ta = _pair((4,), np.random.default_rng(6))

    def f(x):
        b = x * 2.0
        c = x.tanh()
        return (b * c + b).sum()

    f(a).backward()
    f(ta).backward()
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)


def test_mlp_layer_against_torch():
    rng = np.random.default_rng(7)
    x, tx = _pair((8, 3), rng)
    w, tw = _pair((3, 5), rng)
    b, tb = _pair((5,), rng)
    ((x @ w + b).relu().mean()).backward()
    ((tx @ tw + tb).relu().mean()).backward()
    for mine, ref in [(x, tx), (w, tw), (b, tb)]:
        np.testing.assert_allclose(mine.grad, ref.grad.numpy(), atol=ATOL)


def test_relu_grad_at_zero_is_zero():
    a = Tensor(np.array([-1.0, 0.0, 2.0]), requires_grad=True)
    a.relu().sum().backward()
    np.testing.assert_array_equal(a.grad, [0.0, 0.0, 1.0])


def test_backward_non_scalar_requires_grad_argument():
    a = Tensor(np.ones((2, 2)), requires_grad=True)
    with pytest.raises(ValueError):
        (a * 2.0).backward()


def test_backward_with_explicit_grad():
    a, ta = _pair((2, 3), np.random.default_rng(8))
    g = np.random.default_rng(9).standard_normal((2, 3))
    (a * a).backward(g)
    (ta * ta).backward(torch.tensor(g))
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), atol=ATOL)


def test_zero_grad():
    a = Tensor(np.ones(3), requires_grad=True)
    (a * 3.0).sum().backward()
    a.zero_grad()
    (a * 1.0).sum().backward()
    np.testing.assert_allclose(a.grad, np.ones(3))


def test_two_backward_calls_accumulate_on_leaves():
    a = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    (a * 2.0).sum().backward()
    (a * 2.0).sum().backward()
    np.testing.assert_allclose(a.grad, [4.0, 4.0])


def test_sigmoid_is_stable_for_large_inputs():
    a = Tensor(np.array([-1000.0, 0.0, 1000.0]), requires_grad=True)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        out = a.sigmoid()
        out.sum().backward()
    np.testing.assert_allclose(out.data, [0.0, 0.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(a.grad, [0.0, 0.25, 0.0], atol=1e-12)
