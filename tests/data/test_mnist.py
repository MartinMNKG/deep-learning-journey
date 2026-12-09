import numpy as np
import pytest

import dlj.data.mnist as mnist_mod
from dlj.data import load_mnist


def _fake_fetch(n=70000):
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, size=(n, 784)).astype(np.float64)
    y = np.array([str(i % 10) for i in range(n)], dtype=object)
    return X, y


def test_part_file_not_used_as_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("DLJ_DATA_DIR", str(tmp_path))
    (tmp_path / "mnist.npz.part").write_bytes(b"garbage from an interrupted download")
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return _fake_fetch()

    monkeypatch.setattr(mnist_mod, "_fetch_openml", fake)
    X_train, X_test, y_train, y_test = load_mnist()
    assert calls, "loader should fetch instead of reading the .part file"
    assert (tmp_path / "mnist.npz").exists()
    assert X_train.shape == (60000, 784) and X_test.shape == (10000, 784)
    assert 0.0 <= X_train.min() and X_train.max() <= 1.0
    assert y_train.dtype == np.int64


def test_cache_hit_needs_no_network(tmp_path, monkeypatch):
    monkeypatch.setenv("DLJ_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(mnist_mod, "_fetch_openml", lambda **kw: _fake_fetch())
    load_mnist()

    def boom(**kwargs):
        raise RuntimeError("network used on a cache hit")

    monkeypatch.setattr(mnist_mod, "_fetch_openml", boom)
    X_train, *_ = load_mnist(flatten=False, normalize=False)
    assert X_train.shape == (60000, 28, 28)
    assert X_train.max() > 1.0


@pytest.mark.slow
def test_real_mnist_download():
    X_train, X_test, y_train, y_test = load_mnist()
    assert X_train.shape == (60000, 784) and X_test.shape == (10000, 784)
    assert set(np.unique(y_train)) == set(range(10))
    assert 0.0 <= X_train.min() and X_train.max() <= 1.0
