# Comparative Study: Weightless Neural Networks (WiSARD) vs. Convolutional Neural Networks (SimpleCNN)

This study compares our pure-NumPy **WiSARD** (`prototype/`) against our PyTorch **SimpleCNN** baseline (`traditional/`) on the **exact same MNIST dataset** (`data/mnist/`, `seed=42`, CPU execution) across accuracy, macro F1, training speed, inference latency, memory footprint, and hardware suitability.

---

## 1. Benchmark Results (Measured on CPU)

### A. Full MNIST Dataset (`60,000` Train / `10,000` Test)

| Model | Configuration | Passes / Epochs | Accuracy | Macro F1 | Train Time | Inference / Sample | Model Memory |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WiSARD** | `thermometer=8`, `tuple=4`, `bleaching=True` | 1 pass | `76.78%` | `0.7730` | `8.589s` | `0.9481 ms` | `490.00 KB` (`501,760 B`) |
| **WiSARD** | `thermometer=8`, `tuple=8`, `bleaching=False` | 1 pass | `56.98%` | `0.5567` | `7.796s` | `0.1564 ms` | `3.83 MB` (`4,014,080 B`) |
| **WiSARD** | `thermometer=8`, `tuple=8`, `bleaching=True` | 1 pass | `82.69%` | `0.8308` | `7.469s` | `0.2655 ms` | `3.83 MB` (`4,014,080 B`) |
| **WiSARD** | `thermometer=8`, `tuple=12`, `bleaching=True` | 1 pass | `87.18%` | `0.8746` | `6.716s` | `0.2138 ms` | `40.78 MB` (`42,762,240 B`) |
| **WiSARD** | `threshold=0.5`, `tuple=8`, `bleaching=True` | 1 pass | `79.40%` | `0.7985` | **`0.768s`** | `0.2502 ms` | `490.00 KB` (`501,760 B`) |
| **SimpleCNN** | `batch_size=64`, `lr=1e-3`, `105,866` params | 1 epoch | `97.71%` | `0.9771` | `10.258s` | `0.0659 ms` | `413.54 KB` (`423,464 B`) |
| **SimpleCNN** | `batch_size=64`, `lr=1e-3`, `105,866` params | 5 epochs | **`98.81%`** | **`0.9880`** | `44.135s` | **`0.0654 ms`** | **`413.54 KB`** (`423,464 B`) |

*(Note: WiSARD timings exclude binary encoding time: `1.67–1.81s` for `thermometer=8` and `0.052s` for `threshold=0.5` across all `70,000` images.)*

### B. Low-Data Regime (`1,000` Train / `10,000` Test)

| Model | Configuration | Passes / Epochs | Accuracy | Macro F1 | Train Time | Inference / Sample |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WiSARD** | `thermometer=8`, `tuple=8`, `bleaching=True` | 1 pass | **`85.79%`** | **`0.8584`** | **`0.090s`** | `0.1713 ms` |
| **SimpleCNN** | `batch_size=64`, `lr=1e-3`, `105,866` params | 5 epochs | `85.44%` | `0.8530` | `2.463s` | `0.0616 ms` |

---

## 2. Key Technical Insights from Our Experiments

1. **WiSARD Outperforms in Low-Data, Rapid-Learning Regimes**
   - With only **`1,000` training samples**, single-pass WiSARD (`85.79%` in `0.090s`) achieved higher accuracy and macro F1 than a 5-epoch SimpleCNN (`85.44%` in `2.463s`) while training **27.4× faster**.
   - Even on the full `60,000`-sample set, WiSARD (`tuple_size=12`) trained **6.6× faster** (`6.716s` vs `44.135s`) than 5-epoch SimpleCNN—and `threshold` WiSARD (`tuple_size=8`) trained in **`0.768s` (57.5× faster)** with almost the same memory (`490.00 KB`) as the CNN (`413.54 KB`).

2. **Bleaching Is Essential at Scale (`+25.71%` Accuracy Gain)**
   - On `60,000` training images with `tuple_size=8`, turning bleaching off caused accuracy to collapse from **`82.69%` to `56.98%`**.
   - As thousands of samples populate small RAM tables ($2^8 = 256$ slots), common slots saturate across multiple classes. Bleaching (`count >= b`) acts as a frequency filter that isolates discriminative patterns.
   - Notice also that at `tuple_size=8`, `1,000` samples (`85.79%`) actually beat `60,000` samples (`82.69%`) because `256`-slot tables saturate when fed `~6,000` images per class—whereas expanding to `tuple_size=12` (`4,096` slots) restored scaling to `87.18%`.

3. **Algorithmic Operations vs. Runtime Implementation Speed**
   - **Per-sample inference operations:**
     - **SimpleCNN:** `1,117,056` floating-point multiply-accumulates (MACs) per image (`Conv1: 112,896` + `Conv2: 903,168` + `FC1: 100,352` + `FC2: 640`), plus bias additions, ReLUs, and `MaxPool2d` comparisons.
     - **WiSARD (`tuple=8, thermo=8`):** **`0` floating-point multiplications**—only `6,272` 1-bit shifts/ORs and `7,840` integer table lookups + comparisons.
   - Why was PyTorch SimpleCNN faster per sample in wall-clock CPU time (`0.0654 ms` vs `0.2138 ms`)? Because PyTorch runs compiled C++/AVX2 kernels over mini-batches, whereas our prototype WiSARD runs a Python `for` loop in `predict()`. Moving WiSARD's inner loop to C++ or Rust will unlock massive inference speedups.

4. **The Memory Scaling Trade-Off**
   - **SimpleCNN** keeps a constant, compact footprint (`413.54 KB` for `105,866` `float32` parameters) regardless of dataset size.
   - **Standard WiSARD** scales exponentially with `tuple_size` ($O(2^n)$): `490.00 KB` at `n=4`, `3.83 MB` at `n=8`, and `40.78 MB` at `n=12`. This directly motivates **Bloom WiSARD** (replacing $2^n$ tables with fixed-size Counting Bloom Filters) to achieve large-tuple accuracy in bounded RAM.

---

## 3. Where WNNs Are Better Than CNNs (Why & Where to Use Them)

| Dimension | Why WNN / WiSARD Wins | Concrete Advantage |
| :--- | :--- | :--- |
| **1. Training Speed & Online Learning** | Single-pass counter increment; no epochs, no loss gradients, no backpropagation. | New training samples or even **new classes** can be added incrementally on-device in milliseconds without retraining the whole network or suffering catastrophic forgetting of unrelated classes. |
| **2. Low-Data Scenarios** | No gradient optimization to overfit or under-converge on tiny datasets. | Beat 5-epoch CNN on `1,000` samples (`85.79%` vs `85.44%`) in `90 ms`. |
| **3. Multiply-Free Hardware Efficiency** | Uses only bit-shifts, SRAM lookups, and integer comparisons (`0` floating-point MACs). | Runs naturally on **microcontrollers without an FPU**, **FPGAs**, and **custom ASICs** with drastically lower silicon area and power draw than matrix-multiply accelerators. |
| **4. Deterministic & Bounded Latency** | Constant work per RAM node; no dynamic gradient graphs. | Predictable timing for real-time embedded control loops (sensor monitoring, anomaly detection). |
| **5. Explainability & Inspection** | Each discriminator outputs an exact count of matching nodes (`784 / 784`) and bleaching depth (`used_b`). | Easy to audit *why* a prediction won or detect out-of-distribution inputs (when all class scores drop near `0`). |

### Where CNNs Remain Superior
- **High-accuracy spatial computer vision:** CNNs (`98.81%` vs `87.18%`) exploit local 2D translation invariance and hierarchical edge/shape filters through shared convolutional kernels. Random bit permutations in raw pixel space lose 2D spatial structure.
- **Large-scale perceptual tasks:** Complex natural images (ImageNet, object detection, segmentation) require deep learned feature extractors where WNNs alone cannot match CNN/Transformer accuracy.

---

## 4. Practical Decision Matrix: Where to Deploy Which Model

- **Use WiSARD / WNN when:**
  - Target hardware is an **MCU, FPGA, or low-power edge node** (e.g., Raspberry Pi Pico, ESP32, STM32, wearable sensors) lacking GPU/NPU/FPU acceleration.
  - The application needs **on-device incremental/continual learning** (learning a new user's gesture, voice trigger, or local anomaly pattern immediately in one pass).
  - Inputs are **tabular, binary, or structured sensor vectors** (e.g., UCI-HAR accelerometer/gyroscope windows, industrial IoT telemetry, network intrusion signatures) rather than raw high-res camera images.
  - Ultra-low energy per inference and deterministic memory access matter more than squeezing out the last ~10% of vision benchmark accuracy.

- **Use CNNs when:**
  - Target inputs are **2D images / spatial grids** where translation invariance and high classification accuracy (`98%+`) are critical.
  - Training happens offline on a workstation/cloud CPU/GPU and the model weights remain static after deployment.

- **Hybrid Approach (Best of Both Worlds):**
  - Use a small frozen CNN/feature extractor for spatial representation and feed the extracted feature bits into a **WiSARD / Bloom WiSARD** head for instant, one-shot on-device personalization!

---

## 5. Recommended Next Steps (Phase 2 Roadmap)

1. **C++ or Rust WiSARD Engine:** Eliminate Python per-sample loop overhead to measure true native inference latency and power draw on Raspberry Pi.
2. **Bloom WiSARD (Counting Bloom Filter):** Replace $2^n$-slot arrays with fixed-size hashed counter arrays so `tuple_size = 16–24` runs in `< 2 MB` RAM without saturation.
3. **Sensor Benchmark (`uci-har`):** Evaluate both models on non-image tabular/sensor time-series data where CNN 2D spatial advantage shrinks and WNN strengths shine even more clearly.
