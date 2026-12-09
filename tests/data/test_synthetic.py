import numpy as np

from dlj.data import make_moons_split, make_xor


def test_moons_split_shapes_and_determinism():
    X_train, X_test, y_train, y_test = make_moons_split(n_samples=500, seed=3)
    assert X_train.shape == (400, 2) and X_test.shape == (100, 2)
    assert set(np.unique(y_train)) == {0, 1}
    again = make_moons_split(n_samples=500, seed=3)
    np.testing.assert_array_equal(X_train, again[0])


def test_xor_shapes_labels_determinism():
    X, y = make_xor(n_samples=400, seed=0)
    assert X.shape == (400, 2) and y.shape == (400,)
    assert set(np.unique(y)) == {0, 1}
    assert X.dtype == np.float64 and y.dtype == np.int64
    X2, y2 = make_xor(n_samples=400, seed=0)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(y, y2)
