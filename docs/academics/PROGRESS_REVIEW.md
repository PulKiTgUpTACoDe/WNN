# 1st Project Review Report (Group 26B03)

**Project Title:** Design, Development, and Optimization of a Weightless Neural Network Architecture  
**Subtitle:** Research, Implementation, and Edge-Device Demonstration  
**Review Date:** 19th December 2026

---

## 1. Team & Academic Details

| Field                  | Details                                                                                                                                              |
| :--------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Program & Division** | FYMCA — Division B (Master of Computer Applications)                                                                                                 |
| **Group ID**           | `26B03`                                                                                                                                              |
| **Project Mentor**     | Dr. Ameya Parkar                                                                                                                                     |
| **Team Members**       | 1. **Mandeep Gupta** — FYMCA / B (Roll No: `13`)<br>2. **AP Abhishek** — FYMCA / B (Roll No: `1`)<br>3. **Divya Gerani** — FYMCA / B (Roll No: `11`) |

---

## 2. Project Synopsis & Problem Statement

### Project Synopsis

Conventional Artificial Neural Networks (ANNs) and Convolutional Neural Networks (CNNs) store knowledge in numerical floating-point weights and rely on dense weighted sums and matrix multiplications. As models scale, they demand significant compute, memory, and energy—limiting their deployment on low-power edge devices.

**Weightless Neural Networks (WNNs)** offer an alternative memory-based paradigm where learning and inference happen through **addressable lookup tables (RAM nodes)** rather than weighted connections and multiplications. This project designs and implements a **WiSARD** (_Wilkie, Stonham, and Aleksander's Recognition Device_) architecture from scratch, evaluates its predictive accuracy, memory footprint, training time, and inference latency against traditional neural baselines under identical data splits, and prepares the optimized engine for edge hardware (such as Raspberry Pi and microcontrollers).

### Problem Statement

Conventional neural networks rely heavily on floating-point Multiply-Accumulate (MAC) operations and multi-epoch gradient backpropagation:

- **Heavy Compute & Thermal Overhead:** Millions of floating-point multiplications increase latency, power draw, and heat on constrained hardware.
- **Slow Iterative Training:** Gradient descent requires repeated passes over the dataset and extra memory for gradients and optimizer states.
- **Edge Deployment Friction:** Running standard frameworks on low-spec IoT boards often requires expensive quantization, pruning, or dedicated accelerators.

**Our Research Objective:** Rather than assuming WNNs automatically outperform conventional neural networks, this project builds both from the ground up to **empirically measure real trade-offs** in accuracy, memory, speed, and computational cost—starting with **MNIST (`70,000` handwritten digit images, classes `0–9`)** before extending to **UCI-HAR sensor classification** and **Raspberry Pi** deployment.

---

## 3. Working of Our Implemented System

We have built two standalone, directly comparable pipelines sharing a unified dataset cache (`data/mnist/`) and standardized JSON/console evaluation metrics:

1. **WNN Prototype (`prototype/`):** Pure Python 3 + NumPy implementation of **WiSARD**.
2. **Traditional Baseline (`traditional/`):** PyTorch **SimpleCNN** baseline running on CPU.

### A. How WiSARD Works (Implemented Architecture)

```mermaid
flowchart LR
    A["Input Image (28x28 pixels, 0.0 to 1.0)"] --> B["Binary Encoding (Threshold or Thermometer)"]
    B --> C["Flat Bit Vector (784 or 6,272 bits)"]
    C --> D["Fixed-Seed Permutation (seed = 42)"]
    D --> E["Group into Tuples (tuple_size = n bits)"]
    E --> F["Bit-Shift Addressing (<< 1 | bit, 0 MACs)"]
    F --> G["10 Class Discriminators (RAM Tables for Digits 0..9)"]
    G --> H["Bleaching Tie-Breaker (Threshold b = 1, 2, ...)"]
    H --> I["Predicted Digit + Node Activation Breakdown"]
```

1. **Data Loading & Normalization (`prototype/src/data.py`):**
   - Loads compressed MNIST IDX files (`60,000` train / `10,000` test) into `float32` vectors of `784` pixels scaled to `[0.0, 1.0]`.
2. **Binary Input Encoding (`prototype/src/encoding.py`):**
   - **Threshold (`1 bit/pixel` → `784 bits`):** `1` if `pixel >= 0.5`, else `0`.
   - **Thermometer (`8 bits/pixel` → `6,272 bits`):** Fills `floor(pixel * 8)` leading bits with `1`s to preserve grayscale intensity.
3. **Bit Shuffling & Tuple Grouping (`prototype/src/wisard.py`):**
   - Shuffles all bit positions once using a fixed seed (`seed=42`) so each RAM node samples pixels across the entire image.
   - Splits bits into `num_nodes = input_bits // tuple_size` groups of `n` bits (e.g., `784` nodes for `tuple_size=8` with 8-bit thermometer encoding).
4. **Multiplication-Free Addressing & Storage:**
   - Each `n`-bit tuple is packed into an integer table address (`0 .. 2^n - 1`) using pure bitwise shifts (`<< 1 | bit`)—**zero multiplications**.
   - Each digit (`0..9`) owns one **Discriminator** (`num_nodes` lookup tables). Tables use contiguous `uint16` NumPy arrays for `tuple_size <= 12`, automatically switching to sparse Python `dict`s for `tuple_size > 12`.
5. **Single-Pass Training (`fit`):**
   - Every training sample is processed **once** (no epochs, no gradients, no backpropagation). For each node, the addressed counter in the true class's discriminator is incremented by `+1`.
6. **Prediction & Bleaching Tie-Breaker (`predict` / `predict_scores`):**
   - Starting at threshold `b = 1`, each class counts how many of its RAM nodes have `counter >= b`.
   - If two or more classes tie for the highest score, **bleaching** raises `b` (`2, 3, ...`) to filter out weakly seen noise until one class wins clearly (stopping before all scores drop to `0`).

### B. How Traditional `SimpleCNN` Works (`traditional/`)

```mermaid
flowchart LR
    A["Input Image (1 x 28 x 28)"] --> B["Conv2d (1 to 16, 3x3) + ReLU + MaxPool"]
    B --> C["Conv2d (16 to 32, 3x3) + ReLU + MaxPool"]
    C --> D["Flatten (1,568 features)"]
    D --> E["Linear (1568 to 64) + ReLU"]
    E --> F["Linear (64 to 10) + Softmax"]
```

- Uses `105,866` trainable `float32` parameters (`423,464 B` / `413.54 KB`), trained with `CrossEntropyLoss` and `Adam (lr=1e-3)` for `5` epochs (`batch_size=64`) on CPU so timings match `prototype/`.

---

## 4. Measured Comparison (WiSARD vs. SimpleCNN)

All runs were executed sequentially on the same machine (CPU, `seed=42`, unified `data/mnist/` dataset) and verified with unit tests (`7/7` passing for WiSARD, `3/3` passing for SimpleCNN).

### A. Full MNIST (`60,000` Train / `10,000` Test)

| Model         | Configuration                                 | Passes / Epochs |   Accuracy   |   Macro F1   |  Train Time  | Inference / Sample |         Model Memory          |
| :------------ | :-------------------------------------------- | :-------------: | :----------: | :----------: | :----------: | :----------------: | :---------------------------: |
| **WiSARD**    | `thermometer=8`, `tuple=4`, `bleaching=True`  |     1 pass      |   `76.78%`   |   `0.7730`   |   `8.589s`   |    `0.9481 ms`     |   `490.00 KB` (`501,760 B`)   |
| **WiSARD**    | `thermometer=8`, `tuple=8`, `bleaching=False` |     1 pass      |   `56.98%`   |   `0.5567`   |   `7.796s`   |    `0.1564 ms`     |   `3.83 MB` (`4,014,080 B`)   |
| **WiSARD**    | `thermometer=8`, `tuple=8`, `bleaching=True`  |     1 pass      |   `82.69%`   |   `0.8308`   |   `7.469s`   |    `0.2655 ms`     |   `3.83 MB` (`4,014,080 B`)   |
| **WiSARD**    | `thermometer=8`, `tuple=12`, `bleaching=True` |     1 pass      |   `87.18%`   |   `0.8746`   |   `6.716s`   |    `0.2138 ms`     |  `40.78 MB` (`42,762,240 B`)  |
| **WiSARD**    | `threshold=0.5`, `tuple=8`, `bleaching=True`  |     1 pass      |   `79.40%`   |   `0.7985`   | **`0.768s`** |    `0.2502 ms`     |   `490.00 KB` (`501,760 B`)   |
| **SimpleCNN** | `batch_size=64`, `105,866` params             |     1 epoch     |   `97.71%`   |   `0.9771`   |  `10.258s`   |    `0.0659 ms`     |   `413.54 KB` (`423,464 B`)   |
| **SimpleCNN** | `batch_size=64`, `105,866` params             |    5 epochs     | **`98.81%`** | **`0.9880`** |  `44.135s`   |  **`0.0654 ms`**   | **`413.54 KB`** (`423,464 B`) |

### B. Low-Data Regime (`1,000` Train / `10,000` Test)

| Model         | Configuration                                | Passes / Epochs |   Accuracy   |   Macro F1   |  Train Time  | Inference / Sample |
| :------------ | :------------------------------------------- | :-------------: | :----------: | :----------: | :----------: | :----------------: |
| **WiSARD**    | `thermometer=8`, `tuple=8`, `bleaching=True` |     1 pass      | **`85.79%`** | **`0.8584`** | **`0.090s`** |    `0.1713 ms`     |
| **SimpleCNN** | `batch_size=64`, `105,866` params            |    5 epochs     |   `85.44%`   |   `0.8530`   |   `2.463s`   |    `0.0616 ms`     |

### C. Key Analytical Findings

1. **Training Speed & Low-Data Advantage:** WiSARD trained **6.6× faster** (`6.716s` vs `44.135s`) on full MNIST (`57.5×` faster with threshold encoding at `0.768s`), and on **`1,000` samples**, single-pass WiSARD (`85.79%` in `0.090s`) outperformed 5-epoch `SimpleCNN` (`85.44%` in `2.463s`) by **27.4× in speed** and **+0.35% in accuracy**.
2. **Bleaching Is Critical:** On `60,000` samples (`tuple=8`), enabling bleaching jumped accuracy from **`56.98%` to `82.69%` (`+25.71%`)** by breaking lookup-table saturation ties.
3. **Operations per Inference:** `SimpleCNN` performs **`1,117,056` float32 MACs** per sample, whereas WiSARD (`tuple=8, thermo=8`) performs **`0` multiplications** (only `6,272` bit-shifts and `7,840` integer table reads/comparisons). _(PyTorch's CPU `0.0654 ms` latency comes from compiled C++/AVX2 SIMD batch kernels, whereas our prototype WiSARD still uses a Python per-sample loop—directly motivating a C++/Rust rewrite.)_
4. **Memory Trade-Off Identified:** `SimpleCNN` weight memory (`413.54 KB`) is smaller than unoptimized `uint16` dense WiSARD tables (`3.83 MB` at `n=8`, `40.78 MB` at `n=12`) because `uint16` uses 16 bits/slot and $2^n$ tables store many unused `0`s—highlighting why **Bloom WiSARD** and 1-bit packing are the exact next optimization targets.

---

## 5. Sustainability & Green AI Goals

Our WNN architecture aligns closely with **Sustainable Computing / Green AI** and **UN SDG 9 (Resilient Infrastructure)** & **SDG 12 (Responsible Consumption)** goals:

1. **Lower Energy Consumption (`0` Floating-Point Multiplications):**
   - Replacing `1.12M` floating-point MACs per image with integer bit-shifts and SRAM lookups removes expensive FPU/multiplier switching activity, targeting lower energy per inference on edge processors and FPGAs.
2. **Dramatically Lower Training Carbon Footprint:**
   - Single-pass learning eliminates multi-epoch backpropagation (`6.6× – 57.5×` faster training observed), reducing electricity usage when models must be trained or updated frequently on new data.
3. **Reduced E-Waste via Hardware Longevity:**
   - Because WNNs require no GPU, NPU, or hardware floating-point unit, intelligent classification and on-device learning can run on existing low-cost microcontrollers (`ESP32`, `STM32`) and older single-board computers (`Raspberry Pi Zero`), extending hardware lifetimes.
4. **Lower Thermal Output & Zero Runtime Bloat:**
   - Without large intermediate CNN activation buffers (`~49 KB+` per layer), gradient buffers, or heavy deep learning runtimes, devices stay cooler (reducing active cooling demand in fanless IoT deployments).
5. **Memory Sustainability Roadmap:**
   - Moving from prototype `uint16` tables (`3.83 MB`) to **1-bit Counting Bloom Filters** shrinks RAM requirements into the tens/hundreds of kilobytes, enabling ultra-compact edge deployment.

---

## 6. Conclusion (Progress So Far)

In Phase 1, we successfully built and validated the core foundation of the project:

- Implemented a **from-scratch, pure-NumPy WiSARD model** (`prototype/`) with threshold/thermometer encoding, fixed-seed tuple mapping, multiplication-free bit-shift addressing, dense/sparse RAM storage, and bleaching tie-breaking.
- Implemented a **reproducible PyTorch `SimpleCNN` baseline** (`traditional/`) sharing the exact same MNIST splits (`data/mnist/`) and standardized metrics/JSON schema.
- Empirically demonstrated **both sides of the trade-off** as targeted in our Synopsis:
  - **Where WNN excels:** Single-pass training speed, small-sample accuracy (`85.79%` in `90 ms` on 1k samples), `0` floating-point multiplications, and transparent node-level interpretability.
  - **Where optimization is needed:** Bridging the spatial accuracy gap (`87.18%` vs `98.81%`), eliminating Python inference loop overhead via C++/Rust, and eliminating $2^n$ empty-slot memory growth via Bloom filters.

---

## 7. Future Plans (Phase 2 & Phase 3 Roadmap)

| Phase                                        | Planned Milestone                                                        | Key Objective                                                                                                                        |
| :------------------------------------------- | :----------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------- |
| **Phase 2A: Memory & Accuracy Optimization** | **Bloom WiSARD (Counting Bloom Filters)** + 1-bit/4-bit Counter Packing  | Eliminate exponential $2^n$ table bloat so large tuples (`n = 16–24`) fit in `< 1–2 MB` RAM with higher accuracy.                    |
| **Phase 2B: Native Edge Engine**             | **C++ or Rust** Core Rewrite                                             | Remove Python loop overhead to achieve microsecond-level native CPU inference and benchmark against PyTorch C++ SIMD.                |
| **Phase 2C: Domain Expansion**               | **UCI-HAR Sensor Dataset** + **MLP Baseline**                            | Evaluate WiSARD on smartphone accelerometer/gyroscope time-series data (per Synopsis) where 2D CNN spatial advantage does not apply. |
| **Phase 3A: Edge Hardware Testing**          | **Raspberry Pi 4/5/Zero** & Microcontroller (`ESP32` / `STM32F4`) Export | Export compact binary / C-header tables and profile real on-device RAM, latency, CPU load, temperature, and power draw.              |
| **Phase 3B: Visualization Dashboard**        | **2-Screen Telemetry & Comparison UI**                                   | Build the Hardware Telemetry & Predictive Comparison dashboard designed in our Problem Ideation wireframes.                          |
