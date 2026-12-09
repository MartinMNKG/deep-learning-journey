import warnings

import numpy as np
import pytest
from logreg import (
    Standardizer,
    bce_grad,
    bce_loss,
    predict,
    predict_proba,
    sigmoid,
    train,
)

from dlj.data import load_breast_cancer


def _central_diff(f, x, eps=1e-6):
    """Finite differences written independently of your gradcheck tool."""
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        fp = f(x)
        x[i] = old - eps
        fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def test_sigmoid_values_and_stability():
    z = np.array([-1000.0, 0.0, 1000.0])
    with np.errstate(over="raise", invalid="raise", divide="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        s = sigmoid(z)
    assert np.all(np.isfinite(s))
    np.testing.assert_allclose(s, [0.0, 0.5, 1.0], atol=1e-12)


def test_bce_loss_finite_at_extremes():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.0, 1.0, 1.0, 0.0])
    loss = bce_loss(y, p)
    assert np.isfinite(loss) and loss > 0
    assert bce_loss(np.array([1, 0]), np.array([1.0, 0.0])) == pytest.approx(0.0, abs=1e-9)


def test_bce_grad_matches_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 5))
    y = rng.integers(0, 2, size=20)
    w = rng.standard_normal(5)
    b = 0.3

    def loss_w(w_):
        return bce_loss(y, sigmoid(X @ w_ + b))

    def loss_b(b_arr):
        return bce_loss(y, sigmoid(X @ w + b_arr[0]))

    dw, db = bce_grad(X, y, w, b)
    num_dw = _central_diff(loss_w, w.copy())
    num_db = _central_diff(loss_b, np.array([b]))[0]
    assert dw.shape == w.shape
    rel = np.max(np.abs(dw - num_dw) / np.maximum(1e-12, np.abs(dw) + np.abs(num_dw)))
    assert rel < 1e-6
    assert abs(db - num_db) / max(1e-12, abs(db) + abs(num_db)) < 1e-6


def test_standardizer():
    rng = np.random.default_rng(1)
    X = rng.normal(5.0, 3.0, size=(100, 3))
    X[:, 2] = 7.0  # constant column
    Z = Standardizer().fit(X).transform(X)
    assert np.all(np.isfinite(Z))
    np.testing.assert_allclose(Z[:, :2].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z[:, :2].std(axis=0), 1.0, atol=1e-12)


def test_loss_decreases():
    X_train, _, y_train, _ = load_breast_cancer()
    Z = Standardizer().fit(X_train).transform(X_train)
    _, _, history = train(Z, y_train, lr=0.1, n_epochs=50)
    assert len(history) == 50
    assert all(b <= a + 1e-12 for a, b in zip(history, history[1:], strict=False))


def test_breast_cancer_accuracy():
    X_train, X_test, y_train, y_test = load_breast_cancer()
    scaler = Standardizer().fit(X_train)
    w, b, _ = train(scaler.transform(X_train), y_train)
    proba = predict_proba(scaler.transform(X_test), w, b)
    assert np.all((proba >= 0) & (proba <= 1))
    accuracy = np.mean(predict(scaler.transform(X_test), w, b) == y_test)
    assert accuracy >= 0.95, f"test accuracy {accuracy:.3f} (target: >= 0.95)"
