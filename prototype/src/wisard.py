"""Pure Python + NumPy implementation of the WiSARD Weightless Neural Network."""

from __future__ import annotations

import sys

import numpy as np


class WiSARD:
    """WiSARD classifier using RAM-node lookup tables and bleaching."""

    def __init__(
        self,
        num_classes: int,
        input_bits: int,
        tuple_size: int = 8,
        bleaching: bool = True,
        seed: int = 42,
    ) -> None:
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        if tuple_size < 1:
            raise ValueError(f"tuple_size must be >= 1, got {tuple_size}")
        if input_bits < tuple_size:
            raise ValueError(
                f"input_bits ({input_bits}) must be >= tuple_size ({tuple_size})"
            )

        self.num_classes = int(num_classes)
        self.input_bits = int(input_bits)
        self.tuple_size = int(tuple_size)
        self.bleaching = bool(bleaching)
        self.seed = int(seed)

        # Group shuffled bits into fixed-size tuples; drop remainder bits if not divisible.
        self.num_nodes = self.input_bits // self.tuple_size
        usable_bits = self.num_nodes * self.tuple_size
        perm = np.random.default_rng(self.seed).permutation(self.input_bits)
        self._mapping = perm[:usable_bits].reshape(self.num_nodes, self.tuple_size)
        self._node_indices = np.arange(self.num_nodes, dtype=np.int64)

        # Use a contiguous NumPy table for <= 12-bit tuples; switch to dicts above 12 bits.
        self._use_dense = self.tuple_size <= 12
        if self._use_dense:
            self._ram = np.zeros(
                (self.num_classes, self.num_nodes, 1 << self.tuple_size),
                dtype=np.uint16,
            )
            self._sparse_ram: list[list[dict[int, int]]] = []
        else:
            self._ram = np.empty((0,), dtype=np.uint16)
            self._sparse_ram = [
                [{} for _ in range(self.num_nodes)]
                for _ in range(self.num_classes)
            ]

    def _validate_X(self, X_bin: np.ndarray) -> np.ndarray:
        """Ensure binary input array has shape ``(N, input_bits)`` and uint8 dtype."""
        X_arr = np.asarray(X_bin, dtype=np.uint8)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.input_bits:
            raise ValueError(
                f"Expected X_bin of shape (N, {self.input_bits}), got {X_arr.shape}"
            )
        return X_arr

    def _compute_addresses_batch(self, X_bin: np.ndarray) -> np.ndarray:
        """Pack bit tuples into integer addresses with bit-shifts (``<< 1 | bit``)."""
        grouped = X_bin[:, self._mapping]
        if self.tuple_size <= 62:
            addrs = np.zeros(grouped.shape[:2], dtype=np.int64)
            for bit_col in range(self.tuple_size):
                addrs = np.bitwise_or(
                    np.left_shift(addrs, 1),
                    grouped[:, :, bit_col].astype(np.int64),
                )
            return addrs

        # Fallback for > 62-bit tuples using arbitrary-precision Python ints.
        batch_size = grouped.shape[0]
        addrs = np.empty((batch_size, self.num_nodes), dtype=object)
        for i in range(batch_size):
            for node_idx in range(self.num_nodes):
                val = 0
                for bit in grouped[i, node_idx].tolist():
                    val = (val << 1) | int(bit)
                addrs[i, node_idx] = val
        return addrs

    def _lookup_counts(self, addrs: np.ndarray) -> np.ndarray:
        """Fetch stored counts of shape ``(num_classes, num_nodes)`` for one sample."""
        if self._use_dense:
            return self._ram[:, self._node_indices, addrs]

        counts = np.zeros((self.num_classes, self.num_nodes), dtype=np.int32)
        addr_list = addrs.tolist()
        for c in range(self.num_classes):
            class_tables = self._sparse_ram[c]
            for node_idx, addr in enumerate(addr_list):
                counts[c, node_idx] = class_tables[node_idx].get(addr, 0)
        return counts

    def _score_with_bleaching(self, counts: np.ndarray) -> tuple[list[int], int]:
        """Count active nodes per class, raising threshold `b` to break ties."""
        b = 1
        prev_scores = (counts >= b).sum(axis=1)
        if not self.bleaching:
            return prev_scores.tolist(), b

        while True:
            max_score = int(prev_scores.max())
            if max_score == 0 or int((prev_scores == max_score).sum()) == 1:
                break

            next_b = b + 1
            next_scores = (counts >= next_b).sum(axis=1)
            # If raising b clears every class to 0, keep the previous non-zero scores.
            if int(next_scores.max()) == 0:
                break

            prev_scores = next_scores
            b = next_b

        return prev_scores.tolist(), b

    def fit(self, X_bin: np.ndarray, y: np.ndarray) -> "WiSARD":
        """Train the WiSARD model in a single pass over ``(X_bin, y)``."""
        X_arr = self._validate_X(X_bin)
        y_arr = np.asarray(y, dtype=np.int64)
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"Expected y of shape ({X_arr.shape[0]},), got {y_arr.shape}"
            )
        if y_arr.size > 0 and (int(y_arr.min()) < 0 or int(y_arr.max()) >= self.num_classes):
            raise ValueError(
                f"Labels in y must be in [0, {self.num_classes - 1}], "
                f"got range [{int(y_arr.min())}, {int(y_arr.max())}]"
            )

        batch_size = 1024
        n_samples = X_arr.shape[0]
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            addrs_batch = self._compute_addresses_batch(X_arr[start:end])
            y_batch = y_arr[start:end]

            if self._use_dense:
                for idx in range(end - start):
                    self._ram[int(y_batch[idx]), self._node_indices, addrs_batch[idx]] += 1
            else:
                for idx in range(end - start):
                    class_tables = self._sparse_ram[int(y_batch[idx])]
                    for node_idx, addr in enumerate(addrs_batch[idx].tolist()):
                        class_tables[node_idx][addr] = class_tables[node_idx].get(addr, 0) + 1

        return self

    def predict_scores(self, x_bin: np.ndarray) -> tuple[list[int], int]:
        """Return ``(scores, used_b)`` for a single 1D binary sample."""
        x_arr = np.asarray(x_bin, dtype=np.uint8)
        if x_arr.ndim != 1 or x_arr.shape[0] != self.input_bits:
            raise ValueError(
                f"Expected 1D sample of length {self.input_bits}, got shape {x_arr.shape}"
            )

        addrs = self._compute_addresses_batch(x_arr[None, :])[0]
        counts = self._lookup_counts(addrs)
        return self._score_with_bleaching(counts)

    def predict(self, X_bin: np.ndarray) -> np.ndarray:
        """Predict class indices for all samples in ``X_bin``."""
        X_arr = self._validate_X(X_bin)
        n_samples = X_arr.shape[0]
        preds = np.empty(n_samples, dtype=np.int64)
        batch_size = 1024

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            addrs_batch = self._compute_addresses_batch(X_arr[start:end])
            for idx in range(end - start):
                scores, _ = self._score_with_bleaching(self._lookup_counts(addrs_batch[idx]))
                preds[start + idx] = int(np.argmax(scores))

        return preds

    def memory_bytes(self) -> int:
        """Return total bytes used by the lookup tables."""
        if self._use_dense:
            return int(self._ram.nbytes)

        # Estimate Python dict container + ~72 bytes per (int key, int value) entry.
        return sum(
            sys.getsizeof(tbl) + len(tbl) * 72
            for class_tables in self._sparse_ram
            for tbl in class_tables
        )
