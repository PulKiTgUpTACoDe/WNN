# Python Prototype Guide (`prototype/`)

This document explains how to build the working Python prototype of our **Weightless Neural Network (WiSARD)** inside [`prototype/`](../../prototype/).

Everything here is written so any coding agent can build compatible pieces without guessing.

---

## 1. Goal & Scope

Build a working, from-scratch WiSARD model in **Python 3 + NumPy** inside `prototype/`, run via `prototype/main.py`.

### What to Build Now
1. Load a dataset (start with **MNIST** handwritten digits `0–9`).
2. Convert each input sample into a flat array of `0`s and `1`s.
3. Build the WiSARD model using only **Python and NumPy** (no PyTorch, TensorFlow, or Scikit-learn inside the model itself).
4. Train in a **single pass** over the training data and test on the test split.
5. Print clear results from `prototype/main.py`: accuracy, macro F1 score, training time, prediction time per sample, memory used by the lookup tables, and a breakdown of one sample's prediction.

### What NOT to Build Yet
* Do **not** build the web/desktop dashboard screens yet.
* Do **not** build the standard ANN/MLP comparison yet.
* Do **not** write C++, Rust, or Raspberry Pi deployment code yet.

---

## 2. Folder Structure to Create

```text
prototype/
├── main.py                  # Entry point: runs training, testing, and prints results
├── requirements.txt         # Minimal packages (e.g. numpy)
└── src/
    └── wnn_proto/
        ├── __init__.py
        ├── data.py          # Loads and normalizes the dataset
        ├── encoding.py      # Converts numbers into 0/1 bit arrays
        └── wisard.py        # The WiSARD model (training, prediction, memory size)
```

---

## 3. How WiSARD Works (Plain Explanation)

A standard neural network stores decimal weights and multiplies inputs by weights. **WiSARD does not use weights or multiplication.** It uses **lookup tables**:

1. **Turn inputs into bits (`0` and `1`):**
   * Example: each pixel in a `28×28` MNIST image (`784` pixels) becomes either `1` bit (threshold) or `k` bits (thermometer).
2. **Shuffle and group the bits:**
   * Shuffle all bit positions once using a fixed random seed so every run is repeatable.
   * Split the shuffled bits into small groups of size `n` (for example, `n = 8` bits per group). Each group feeds one lookup table.
3. **One set of lookup tables per class:**
   * For MNIST (`10` digits), create `10` sets of lookup tables—one set for each digit `0..9`.
   * Each lookup table has `2^n` slots (for `n = 8`, that is `256` slots), all starting at `0`.
4. **Training (Single Pass):**
   * Look at each training sample once.
   * For each group of `n` bits, convert those bits into an integer address (`0` to `2^n - 1`).
   * In the lookup tables belonging to the sample's true class, add `1` to the slot at that address.
   * No epochs, no backpropagation, no weight updates.
5. **Prediction (with Tie-Breaking / Bleaching):**
   * Given a test sample, compute the integer address for each bit group.
   * Start with a minimum count threshold `b = 1`.
   * For each class, count how many of its lookup tables have a stored count `>= b` at the sample's addresses. That count is the class's score.
   * Pick the class with the highest score.
   * **If two or more classes tie for the highest score:** increase `b` by `1` (`b = 2, 3, ...`) and recount until one class wins clearly (if increasing `b` causes all class scores to drop to `0`, stop and keep the previous scores).

---

## 4. Exact Code Contracts

Keep these function/class names and data formats exact so all files fit cleanly into `prototype/main.py`:

### 4.1 `src/wnn_proto/data.py`

```python
def load_dataset(
    name: str = "mnist",
    limit_train: int | None = None,
    limit_test: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
```

* **`name`:** Support `"mnist"` first (`"uci-har"` can raise `NotImplementedError` for now).
* **Return values `(X_train, y_train, X_test, y_test, num_classes)`:**
  * `X_train`, `X_test`: `np.float32` 2D arrays of shape `(num_samples, num_features)`, scaled to **`0.0 .. 1.0`** (for MNIST: `num_features = 784`, pixel values divided by `255.0`, `num_classes = 10`).
  * `y_train`, `y_test`: `np.int64` 1D arrays with labels `0 .. num_classes - 1`.
  * If `limit_train` or `limit_test` is set, take the first `limit_train` / `limit_test` samples.
* Store downloaded dataset files inside `prototype/.cache/` (never commit raw dataset files).

### 4.2 `src/wnn_proto/encoding.py`

```python
def encode_binary(
    X: np.ndarray,
    method: str = "thermometer",
    threshold: float = 0.5,
    thermometer_bits: int = 8,
) -> np.ndarray:
```

* **Input `X`:** `np.ndarray` of shape `(num_samples, num_features)` with values in `[0.0, 1.0]`.
* **Returns:** `np.uint8` 2D array of shape `(num_samples, total_bits)` containing only `0` and `1`:
  * **`method == "threshold"`:** `total_bits = num_features`. Value becomes `1` if `>= threshold`, else `0`.
  * **`method == "thermometer"`:** `total_bits = num_features * thermometer_bits`. For each value `v` clipped to `[0.0, 1.0]`, compute `filled = floor(v * thermometer_bits)`. Set the first `filled` bits to `1` and the rest to `0`. Flatten all features per sample into one row.

### 4.3 `src/wnn_proto/wisard.py`

```python
class WiSARD:
    def __init__(
        self,
        num_classes: int,
        input_bits: int,
        tuple_size: int = 8,
        bleaching: bool = True,
        seed: int = 42,
    ) -> None: ...

    def fit(self, X_bin: np.ndarray, y: np.ndarray) -> "WiSARD": ...

    def predict_scores(self, x_bin: np.ndarray) -> tuple[list[int], int]: ...

    def predict(self, X_bin: np.ndarray) -> np.ndarray: ...

    def memory_bytes(self) -> int: ...
```

* **Bit Grouping:** Shuffle `0 .. input_bits - 1` using `np.random.default_rng(seed).permutation(input_bits)`. Split into `num_nodes = input_bits // tuple_size` groups of `tuple_size` bits (drop leftover bits if `input_bits` is not divisible by `tuple_size`).
* **Table Storage:**
  * For `tuple_size <= 12`: store a NumPy array of shape `(num_classes, num_nodes, 2 ** tuple_size)` with dtype `np.uint16` (or `np.int32`).
  * For `tuple_size > 12`: store a Python `dict` per lookup table so we do not allocate mostly empty multi-megabyte tables.
* **`fit(X_bin, y)`:** Loop once over all training samples and add `1` to the addressed slots of class `y[i]`. Return `self`.
* **`predict_scores(x_bin)`:** For one 1D sample `x_bin`, return `(scores, used_b)` where `scores` is a `list[int]` of length `num_classes` (active table count per class) and `used_b` is the final threshold `b` used.
* **`predict(X_bin)`:** Return a 1D `np.int64` array of predicted class indices for all samples in `X_bin`.
* **`memory_bytes()`:** Return the total bytes used by the lookup tables (`ram.nbytes` for NumPy arrays, or estimated entry bytes for dicts).

### 4.4 `prototype/main.py`

Run experiments from the command line, supporting at least:
* Choosing encoding (`threshold` or `thermometer`) and `thermometer_bits`
* Choosing `tuple_size` (or sweeping several sizes like `4, 8, 12`)
* Toggling `bleaching` on/off
* Optional sample limits (`--limit-train`, `--limit-test`) for fast test runs
* Printing: accuracy, macro F1, training time, inference time per sample, lookup-table memory size, and optional single-sample active-table counts per class.

---

## 5. Next Phases (For Later Reference Only)

Once this Python prototype works and results are verified:
1. Add a standard **MLP** baseline on the same dataset split for comparison.
2. Rewrite the core lookup-table engine in **C++ or Rust** for speed and small memory, then test on **Raspberry Pi** (and check memory fit for smaller boards).
3. Build the comparison and hardware telemetry dashboard screens described in [`2. 26B03 - WNN Problem Ideation and Wireframes.pdf`](../academics/2.%2026B03%20-%20WNN%20Problem%20Ideation%20and%20Wireframes.pdf).
