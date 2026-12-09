"""Exercise 04 (part 2): train an MLP on MNIST with your NumPy layers and optimizers.

Run it: ``uv run python exercises/04_mlp_mnist/train_mlp.py``
"""

# Keep this module-level import: the tests replace ``train_mlp.load_mnist``.
from dlj.data import load_mnist  # noqa: F401
from dlj.numpy_nn.layers import Linear, ReLU, Sequential  # noqa: F401
from dlj.numpy_nn.losses import SoftmaxCrossEntropy  # noqa: F401
from dlj.numpy_nn.optim import SGD, Adam  # noqa: F401


def train(
    hidden: tuple[int, ...] = (256, 128),
    optimizer: str = "adam",
    lr: float = 1e-3,
    batch_size: int = 128,
    n_epochs: int = 10,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train ``784 -> hidden... -> 10`` with mini-batches shuffled every epoch (from ``seed``).

    ``optimizer`` is ``"sgd"``, ``"momentum"`` (SGD with momentum 0.9) or ``"adam"``.
    Data comes from ``load_mnist()``. Returns ``{"train_loss": [...], "test_acc": [...]}``
    with one value per epoch (mean mini-batch loss, accuracy on the test set).
    """
    raise NotImplementedError("ex04: train")


if __name__ == "__main__":
    history = train()
    for epoch, (loss, acc) in enumerate(
        zip(history["train_loss"], history["test_acc"], strict=True), start=1
    ):
        print(f"epoch {epoch:2d}  loss {loss:.4f}  test acc {acc:.4f}")
