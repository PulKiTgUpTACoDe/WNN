# Traditional Neural Network Specification (`traditional/`)

This document explains how to build the **traditional neural network baseline**—starting with a basic **Convolutional Neural Network (CNN)**—inside [`traditional/`](../../traditional/), trained on the **same MNIST dataset** and producing outputs in the **exact same format** as [`PROTOTYPE.md`](./PROTOTYPE.md).

Everything here is written in plain language so any coding agent can build compatible code across machines.

---

## 1. Goal & Scope

Build a clean, lightweight traditional CNN in **Python 3 + PyTorch** inside `traditional/`, run via `traditional/main.py`.

### What to Build Now
1. Load and normalize **MNIST** (`60,000` train / `10,000` test) identically to `prototype/` (`float32` in `0.0..1.0`, `int64` labels `0..9`).
2. Build a simple, standard 2D CNN (`SimpleCNN`) in PyTorch.
3. Train and evaluate on MNIST (on CPU by default so timings match `prototype/`).
4. Print results from `traditional/main.py` in the **same format** as `prototype/main.py`:
   * Accuracy (%)
   * Macro F1 score
   * Training time (`s`)
   * Inference time per sample (`ms/sample`)
   * Model parameter memory size (`KB` / `MB`)
   * Optional single-sample prediction breakdown (`--inspect-index`) showing per-class scores (`0..9`)

### What NOT to Build Yet
* Do **not** build the web/desktop dashboard screens yet.
* Do **not** bundle WiSARD comparison logic into `traditional/`—keep `traditional/` focused on the standalone traditional baseline with matching outputs.

---

## 2. Folder Structure to Create

```text
traditional/
├── main.py                  # Entry point: runs training, testing, and prints results
├── requirements.txt         # Runtime packages (torch, numpy)
└── src/
    └── traditional_nn/
        ├── __init__.py
        ├── data.py          # Loads and normalizes MNIST identically to prototype/
        └── cnn.py           # SimpleCNN definition, train, predict, memory_bytes
```

---

## 3. Basic CNN Model Design

Keep the network compact and standard:

* **Input:** `(batch, 1, 28, 28)` float32 tensor in `[0.0, 1.0]` (reshaped from `(N, 784)`).
* **Layers:**
  1. `Conv2d(1 -> 16, kernel_size=3, padding=1)` + `ReLU` + `MaxPool2d(2)` -> `(16, 14, 14)`
  2. `Conv2d(16 -> 32, kernel_size=3, padding=1)` + `ReLU` + `MaxPool2d(2)` -> `(32, 7, 7)`
  3. `Flatten` -> `1568`
  4. `Linear(1568 -> 64)` + `ReLU`
  5. `Linear(64 -> 10)` (class logits for digits `0..9`)
* **Training defaults:**
  * Loss: `CrossEntropyLoss`
  * Optimizer: `Adam(lr=1e-3)`
  * Defaults: `epochs=5`, `batch_size=64`, `seed=42`, `device="cpu"`

---

## 4. Exact Code Contracts

### 4.1 `src/traditional_nn/data.py`

Use the exact same contract as `prototype/src/wnn_proto/data.py`:

```python
def load_dataset(
    name: str = "mnist",
    limit_train: int | None = None,
    limit_test: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
```

* Returns `(X_train, y_train, X_test, y_test, num_classes)`:
  * `X_train`, `X_test`: `np.float32` of shape `(N, 784)`, scaled to `0.0..1.0`.
  * `y_train`, `y_test`: `np.int64` of shape `(N,)` with labels `0..9`.
  * Applies `limit_train` / `limit_test` deterministically from index `0`.
* Cache downloaded files under `traditional/.cache/` (or share `prototype/.cache/` if preferred; never commit raw dataset files or `__pycache__/`). Use a network timeout (e.g. `timeout=20`) when downloading.

### 4.2 `src/traditional_nn/cnn.py`

```python
class SimpleCNN(nn.Module):
    ...

class CNNClassifier:
    def __init__(
        self,
        num_classes: int = 10,
        epochs: int = 5,
        batch_size: int = 64,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None: ...

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "CNNClassifier": ...

    def predict(self, X_test: np.ndarray) -> np.ndarray: ...

    def predict_scores(self, x_single: np.ndarray) -> list[float]: ...

    def memory_bytes(self) -> int: ...
```

* **`fit(X_train, y_train)`:** Trains `SimpleCNN` for `self.epochs` using fixed `torch.manual_seed(seed)`. Returns `self`.
* **`predict(X_test)`:** Runs inference under `torch.no_grad()` and returns 1D `np.int64` array of predicted class indices (`0..num_classes - 1`).
* **`predict_scores(x_single)`:** Takes one 1D `(784,)` sample and returns `list[float]` of length `num_classes` (softmax probabilities).
* **`memory_bytes()`:** Returns total bytes used by model parameters:
  `sum(p.numel() * p.element_size() for p in model.parameters())`.

### 4.3 `traditional/main.py`

Import directly from `traditional_nn` by adding `traditional/src` to `sys.path` (avoid importing `src.traditional_nn`, which can collide with an installed `src` package):

```python
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from traditional_nn import CNNClassifier, load_dataset
```

Run experiments from the command line, supporting:
* `--dataset` (`mnist` default)
* `--epochs` (default `5`), `--batch-size` (default `64`), `--lr` (default `1e-3`), `--device` (default `cpu`)
* `--limit-train`, `--limit-test`, `--seed` (default `42`)
* `--sample-index` (default `0`, `-1` to skip; prints ground truth, predicted class, and per-class scores)
* `--output-json` (optional file path to save structured run results)

#### Standard Output Format (Matches `prototype/main.py`)
Print the exact same multi-line block structure, labels, and units as `prototype/main.py` (example values shown):

```text
Loading dataset 'mnist'...
Loaded 60,000 train samples, 10,000 test samples (784 features, 10 classes).

============================================================
Model                 : SimpleCNN (epochs=5, batch_size=64, params=105866, device=cpu, seed=42)
Accuracy              : 98.50%
Macro F1              : 0.9849
Training time         : 45.120s
Prediction time       : 1.234s (0.1234 ms/sample)
Model memory          : 413.54 KB (423,464 B)

Sample #0 breakdown (true=7, pred=7):
  Class 0: 0.0001
  ...
  Class 7: 0.9994 <--
```

#### Shared JSON Schema (`--output-json <path>`)
Write a JSON list containing the run object with the exact same top-level keys as `prototype/main.py`:

```json
[
  {
    "model": "SimpleCNN",
    "dataset": "mnist",
    "train_samples": 60000,
    "test_samples": 10000,
    "accuracy": 0.9850,
    "macro_f1": 0.9849,
    "train_seconds": 45.120,
    "predict_seconds": 1.234,
    "ms_per_sample": 0.1234,
    "memory_bytes": 423464,
    "config": {
      "epochs": 5,
      "batch_size": 64,
      "lr": 0.001,
      "device": "cpu",
      "params": 105866,
      "seed": 42
    }
  }
]
```

