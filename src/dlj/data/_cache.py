"""Location of the local dataset cache."""

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    """Return the dataset cache directory (``$DLJ_DATA_DIR`` or ``<repo>/data``), creating it."""
    path = Path(os.environ.get("DLJ_DATA_DIR", _REPO_ROOT / "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path
