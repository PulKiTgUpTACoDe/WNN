"""Dataset loading utilities for the WiSARD prototype."""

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

_DOWNLOAD_TIMEOUT_SECONDS = 20


def _cache_dir() -> Path:
    """Return the `prototype/.cache/` directory, creating it if needed."""
    cache_path = Path(__file__).resolve().parents[1] / ".cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


def _download_mnist_file(filename: str, dest_dir: Path) -> Path:
    """Download a gzipped MNIST IDX file with a timeout if not already cached."""
    dest_path = dest_dir / filename
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    last_err: Exception | None = None
    for base_url in _MNIST_MIRRORS:
        url = f"{base_url}{filename}"
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        try:
            with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as resp:
                with tmp_path.open("wb") as out_file:
                    shutil.copyfileobj(resp, out_file)
            tmp_path.replace(dest_path)
            return dest_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()

    raise RuntimeError(f"Failed to download {filename} from all MNIST mirrors") from last_err


def _read_idx_images(gz_path: Path) -> np.ndarray:
    """Parse an IDX3 gzipped image archive into a float32 array in [0.0, 1.0]."""
    with gzip.open(gz_path, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX3 image magic number {magic} in {gz_path}")
        buf = f.read()
    images = np.frombuffer(buf, dtype=np.uint8).reshape(num_images, rows * cols)
    return images.astype(np.float32) / np.float32(255.0)


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    """Parse an IDX1 gzipped label archive into an int64 array."""
    with gzip.open(gz_path, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX1 label magic number {magic} in {gz_path}")
        buf = f.read()
    labels = np.frombuffer(buf, dtype=np.uint8)
    if labels.shape[0] != num_labels:
        raise ValueError(f"Expected {num_labels} labels, got {labels.shape[0]}")
    return labels.astype(np.int64)


def load_dataset(
    name: str = "mnist",
    limit_train: int | None = None,
    limit_test: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load and normalize a dataset for the WiSARD prototype.

    Args:
        name: Dataset identifier. Currently supports ``"mnist"``.
        limit_train: Optional cap on the number of training samples.
        limit_test: Optional cap on the number of test samples.

    Returns:
        Tuple of ``(X_train, y_train, X_test, y_test, num_classes)``.
    """
    normalized_name = name.lower().strip()
    if normalized_name == "uci-har":
        raise NotImplementedError("UCI-HAR dataset loading is not implemented yet.")
    if normalized_name != "mnist":
        raise ValueError(f"Unsupported dataset: {name!r}")

    cache = _cache_dir() / "mnist"
    cache.mkdir(parents=True, exist_ok=True)

    paths = {
        key: _download_mnist_file(fname, cache)
        for key, fname in _MNIST_FILES.items()
    }

    X_train = _read_idx_images(paths["train_images"])
    y_train = _read_idx_labels(paths["train_labels"])
    X_test = _read_idx_images(paths["test_images"])
    y_test = _read_idx_labels(paths["test_labels"])

    if limit_train is not None:
        if limit_train < 0:
            raise ValueError("limit_train must be non-negative")
        X_train = X_train[:limit_train]
        y_train = y_train[:limit_train]

    if limit_test is not None:
        if limit_test < 0:
            raise ValueError("limit_test must be non-negative")
        X_test = X_test[:limit_test]
        y_test = y_test[:limit_test]

    return X_train, y_train, X_test, y_test, 10
