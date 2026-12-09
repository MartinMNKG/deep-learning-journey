import numpy as np
from perceptron import Perceptron

from dlj.data import load_iris_binary

X_TOY = np.array([[2.0, 2.0], [3.0, 3.0], [-2.0, -2.0], [-3.0, -1.0]])
Y_TOY = np.array([1, 1, -1, -1])


def test_separable_toy():
    model = Perceptron().fit(X_TOY, Y_TOY)
    np.testing.assert_array_equal(model.predict(X_TOY), Y_TOY)


def test_converges():
    model = Perceptron(n_epochs=1000).fit(X_TOY, Y_TOY)
    assert model.n_updates_[-1] == 0, "on separable data the last epoch must make 0 updates"
    assert len(model.n_updates_) < 1000, "training should stop early once converged"


def test_predict_values():
    model = Perceptron().fit(X_TOY, Y_TOY)
    rng = np.random.default_rng(0)
    preds = model.predict(rng.standard_normal((50, 2)))
    assert preds.shape == (50,)
    assert set(np.unique(preds)) <= {-1, 1}


def test_shapes():
    X_train, _, y_train, _ = load_iris_binary()
    model = Perceptron().fit(X_train, y_train)
    assert model.w_.shape == (4,)
    assert np.isscalar(model.b_) or np.ndim(model.b_) == 0
    assert model.decision_function(X_train).shape == (X_train.shape[0],)


def test_iris_setosa_vs_versicolor():
    X_train, X_test, y_train, y_test = load_iris_binary()
    model = Perceptron().fit(X_train, y_train)
    accuracy = np.mean(model.predict(X_test) == y_test)
    assert accuracy == 1.0, f"test accuracy {accuracy:.3f} (target: 1.0)"
