import time

from train_moons import accuracy, train

from dlj.data import make_moons_split, make_xor


def test_moons_accuracy():
    X_train, X_test, y_train, y_test = make_moons_split()
    start = time.perf_counter()
    params, history = train(X_train, y_train)
    elapsed = time.perf_counter() - start
    assert history[-1] < history[0], "training loss should go down"
    acc = accuracy(params, X_test, y_test)
    assert acc >= 0.97, f"test accuracy {acc:.3f} (target: >= 0.97)"
    assert elapsed < 30, f"training took {elapsed:.1f}s, keep it under 30 s (vectorize!)"


def test_xor_is_solved():
    X, y = make_xor()
    params, _ = train(X, y, sizes=[2, 8, 1])
    assert accuracy(params, X, y) == 1.0
