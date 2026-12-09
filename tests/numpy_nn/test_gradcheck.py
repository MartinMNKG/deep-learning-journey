"""Tests of the gradient-checking tool (written by you in exercise 02)."""

import numpy as np

from dlj.numpy_nn.gradcheck import numerical_gradient, relative_error


def test_numerical_gradient_cubic():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 4))
    g = numerical_gradient(lambda v: float(np.sum(v**3)), x)
    assert g.shape == x.shape
    np.testing.assert_allclose(g, 3 * x**2, rtol=1e-6, atol=1e-8)


def test_numerical_gradient_leaves_input_unchanged():
    x = np.array([1.0, -2.0, 3.0])
    before = x.copy()
    numerical_gradient(lambda v: float(np.sum(np.sin(v))), x)
    np.testing.assert_array_equal(x, before)


def test_relative_error_zero_and_identity():
    z = np.zeros(5)
    assert relative_error(z, z) == 0.0
    a = np.array([1.0, 2.0, 3.0])
    assert relative_error(a, a) == 0.0
    assert relative_error(a, a + 1e-3) > 1e-5
    assert np.isfinite(relative_error(z, np.full(5, 1e-20)))
