"""Binary input encoding (threshold and thermometer) for WiSARD."""

from __future__ import annotations

import numpy as np


def encode_binary(
    X: np.ndarray,
    method: str = "thermometer",
    threshold: float = 0.5,
    thermometer_bits: int = 8,
) -> np.ndarray:
    """Convert normalized [0.0, 1.0] features into a 2D uint8 array of 0s and 1s.

    Args:
        X: Input array of shape ``(num_samples, num_features)`` with values in ``[0.0, 1.0]``.
        method: ``"threshold"`` or ``"thermometer"``.
        threshold: Cutoff value used when ``method == "threshold"``.
        thermometer_bits: Number of bits per feature when ``method == "thermometer"``.

    Returns:
        ``np.uint8`` array of shape ``(num_samples, total_bits)`` containing only ``0`` and ``1``.
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input array, got shape {arr.shape}")

    normalized_method = method.lower().strip()
    if normalized_method == "threshold":
        return (arr >= threshold).astype(np.uint8)

    if normalized_method == "thermometer":
        if thermometer_bits < 1:
            raise ValueError(f"thermometer_bits must be >= 1, got {thermometer_bits}")
        clipped = np.clip(arr, 0.0, 1.0)
        filled = np.floor(clipped * thermometer_bits).astype(np.int32)
        levels = np.arange(thermometer_bits, dtype=np.int32)
        bits = (filled[..., None] > levels).astype(np.uint8)
        return bits.reshape(arr.shape[0], arr.shape[1] * thermometer_bits)

    raise ValueError(f"Unknown encoding method: {method!r}. Expected 'threshold' or 'thermometer'.")
