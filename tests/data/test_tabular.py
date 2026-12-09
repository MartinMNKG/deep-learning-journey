import numpy as np

from dlj.data import load_breast_cancer, load_iris_binary


def test_iris_binary_shapes_and_labels():
    X_train, X_test, y_train, y_test = load_iris_binary()
    assert X_train.shape[0] + X_test.shape[0] == 100
    assert X_train.shape[1] == X_test.shape[1] == 4
    assert set(np.unique(np.concatenate([y_train, y_test]))) == {-1, 1}
    assert X_train.dtype == np.float64 and y_train.dtype == np.int64


def test_iris_binary_deterministic():
    a = load_iris_binary(seed=0)
    b = load_iris_binary(seed=0)
    c = load_iris_binary(seed=1)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(a[0], c[0])


def test_breast_cancer_shapes_and_labels():
    X_train, X_test, y_train, y_test = load_breast_cancer()
    assert X_train.shape[0] + X_test.shape[0] == 569
    assert X_train.shape[1] == 30
    assert set(np.unique(y_train)) == {0, 1}
    assert X_train.dtype == np.float64 and y_test.dtype == np.int64
