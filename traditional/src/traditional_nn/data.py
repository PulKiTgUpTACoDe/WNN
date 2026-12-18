"""Dataset loader for the traditional CNN baseline (shares `<repo>/data/mnist/`)."""

from __future__ import annotations

import gzip
import shutil
import struct
import urllib.request
from pathlib import Path

import numpy as np

_MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)
_MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _mnist_dir() -> Path:
    """Return `<repo_root>/data/mnist/`, creating it if needed."""
    repo_root = Path(__file__).resolve().parents[3]
    data_dir = repo_root / "data" / "mnist"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def _ensure_file(filename: str, folder: Path, timeout: int = 20) -> Path:
    """Return local path to `filename`, downloading it if missing."""
    path = folder / filename
    if path.exists() and path.stat().st_size > 0:
        return path

    last_err: Exception | None = None
    for base_url in _MNIST_MIRRORS:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        try:
            with urllib.request.urlopen(f"{base_url}{filename}", timeout=timeout) as resp:
                with tmp_path.open("wb") as out:
                    shutil.copyfileobj(resp, out)
            tmp_path.replace(path)
            return path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download {filename} from MNIST mirrors.") from last_err


def _read_images(gz_path: Path) -> np.ndarray:
    """Read an IDX3 .gz file into a float32 array of shape (N, 784) in [0.0, 1.0]."""
    with gzip.open(gz_path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected IDX3 magic {magic} in {gz_path}")
        pixels = np.frombuffer(f.read(), dtype=np.uint8)
    return (pixels.reshape(count, rows * cols).astype(np.float32)) / np.float32(255.0)


def _read_labels(gz_path: Path) -> np.ndarray:
    """Read an IDX1 .gz file into a 1D int64 array of class indices."""
    with gzip.open(gz_path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected IDX1 magic {magic} in {gz_path}")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    if labels.shape[0] != count:
        raise ValueError(f"Expected {count} labels in {gz_path}, got {labels.shape[0]}")
    return labels.astype(np.int64)


def load_dataset(
    name: str = "mnist",
    limit_train: int | None = None,
    limit_test: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load normalized train/test splits identically to `prototype/src/data.py`."""
    dataset = name.lower().strip()
    if dataset == "uci-har":
        raise NotImplementedError("UCI-HAR dataset loading is not implemented yet.")
    if dataset != "mnist":
        raise ValueError(f"Unsupported dataset: {name!r}")

    folder = _mnist_dir()
    files = {k: _ensure_file(fname, folder) for k, fname in _MNIST_FILES.items()}

    X_train = _read_images(files["train_images"])
    y_train = _read_labels(files["train_labels"])
    X_test = _read_images(files["test_images"])
    y_test = _read_labels(files["test_labels"])

    if limit_train is not None:
        if limit_train < 0:
            raise ValueError("limit_train must be non-negative")
        X_train, y_train = X_train[:limit_train], y_train[:limit_train]

    if limit_test is not None:
        if limit_test < 0:
            raise ValueError("limit_test must be non-negative")
        X_test, y_test = X_test[:limit_test], y_test[:limit_test]

    return X_train, y_train, X_test, y_test, 10
