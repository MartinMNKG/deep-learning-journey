import numpy as np
import pytest
import train_mlp

from dlj.data import load_mnist


def test_smoke_small_subset(monkeypatch):
    """3 epochs on 2000 synthetic MNIST-shaped samples: runs fast and the loss goes down."""
    rng = np.random.default_rng(0)
    X = rng.random((2500, 784))
    y = (X[:, :10].argmax(axis=1)).astype(np.int64)  # a learnable synthetic rule
    monkeypatch.setattr(train_mlp, "load_mnist", lambda: (X[:2000], X[2000:], y[:2000], y[2000:]))
    result = train_mlp.train(n_epochs=3, batch_size=64)
    assert set(result) >= {"train_loss", "test_acc"}
    assert len(result["train_loss"]) == 3 and len(result["test_acc"]) == 3
    assert result["train_loss"][-1] < result["train_loss"][0]


@pytest.mark.slow
def test_mnist_accuracy():
    load_mnist()  # make sure the dataset is cached before timing anything
    result = train_mlp.train()
    acc = result["test_acc"][-1]
    assert acc >= 0.97, f"test accuracy {acc:.4f} (target: >= 0.97)"
