# WiSARD & Weightless Neural Network (WNN) Concepts

This guide explains every key term, parameter, and concept used in our WiSARD prototype (`prototype/`), along with diagrams showing how the system works end-to-end.

---

## 1. Big Picture: What Is a Weightless Neural Network?

In a traditional neural network (like an MLP or CNN), knowledge is stored as **decimal weights** and predictions require **millions of multiplications** and **iterative training (epochs + backpropagation)**.

A **Weightless Neural Network (WNN)**—specifically **WiSARD** (*Wilkie, Stonham, and Aleksander's Recognition Device*)—replaces weights and multiplications with **lookup tables (RAM nodes)**:
- **Training** happens in a **single pass**: each training image simply increments counters in the lookup tables of its true class.
- **Testing** checks how many lookup tables "recognize" the test image's bit patterns for each class.
- **Zero floating-point math** is needed inside the model itself—only bit indexing, integer counting, and comparisons.

### End-to-End Architecture Diagram

```mermaid
flowchart LR
    A["Input Image (28x28 pixels, 0.0 to 1.0)"] --> B["Binary Encoding (Threshold or Thermometer)"]
    B --> C["Flat Bit Array (0s and 1s)"]
    C --> D["Fixed Permutation (Shuffle with seed)"]
    D --> E["Split into Groups (tuple_size = n bits)"]
    E --> F["Class 0 Discriminator (RAM Nodes)"]
    E --> G["Class 1 Discriminator (RAM Nodes)"]
    E --> H["... Class 9 Discriminator (RAM Nodes)"]
    F --> I["Count Active Tables (count >= b)"]
    G --> I
    H --> I
    I --> J["Bleaching Tie-Breaker & Final Class"]
```

---

## 2. Core Terms Explained

### `classes` (`num_classes`)
- **What it is:** The distinct categories the model learns to recognize.
- **In MNIST:** `10` classes, representing handwritten digits `0` through `9`.
- **In WiSARD:** There is **one Discriminator per class**.

---

### `Discriminator`
- **What it is:** A dedicated set of lookup tables (RAM nodes) assigned to **one specific class** (e.g., one discriminator exclusively learns what digit `"3"` looks like; another learns `"7"`).
- **How it works:**
  - During **training**, only the discriminator belonging to the sample's true label is updated.
  - During **testing**, *all* discriminators receive the same test sample and each outputs a score (how many of its RAM nodes matched). The class whose discriminator gets the highest score wins.

---

### `RAM Node` (Lookup Table)
- **What it is:** The basic building block of WiSARD—a small lookup table that takes a group of `n` bits (`tuple_size`) as an **address** and stores an integer **counter** at each slot.
- **Why it is called "RAM":** Historically, WiSARD was built in hardware using real SRAM memory chips where the `n` input bits were wired directly to the chip's address pins. In our Python prototype, we simulate each RAM node in system memory using a NumPy array (or a Python `dict` for large `tuple_size`).
- **Size of one RAM node:** $2^{\text{tuple\_size}}$ slots.
  - If `tuple_size = 8`, each RAM node has $2^8 = 256$ slots (addresses `0` to `255`), all initialized to `0`.

```mermaid
flowchart TD
    B["n input bits e.g. 1 0 1 1 0 0 1 0"] --> ADDR["Convert to Integer Address = 178"]
    ADDR --> RAM["RAM Node Table (256 slots, indices 0..255)"]
    RAM --> SLOT["Slot 178: Counter value (e.g. 14)"]
    SLOT -->|Training| INC["Add +1 to Slot 178"]
    SLOT -->|Testing| CHK["Check if Counter >= b"]
```

---

### `Encoding` (`threshold` vs `thermometer`)
WiSARD only understands **bits (`0` and `1`)**, whereas image pixels are continuous numbers (`0.0` to `1.0`). Binary encoding converts each number into bits.

#### A. `threshold` Encoding
- **What it is:** Converts each pixel into **1 bit** using a cutoff (`threshold`, default `0.5`).
- **Rule:**
  - `1` if `pixel >= threshold`
  - `0` if `pixel < threshold`
- **Example (`threshold = 0.5`):**
  - Pixel `0.15` → `0`
  - Pixel `0.78` → `1`
- **Trade-off:** Very compact (`784` pixels → `784` bits), fast, and tiny memory, but loses grayscale intensity nuance.

#### B. `thermometer` Encoding
- **What it is:** Converts each pixel into **`k` bits (`thermometer_bits`)**, like mercury rising in a thermometer.
- **Rule:** For a pixel value `v` in `[0.0, 1.0]`:
  - $\text{filled} = \lfloor v \times k \rfloor$
  - Set the first `filled` bits to `1` and the remaining bits to `0`.
- **Example (`thermometer_bits = 4`):**
  - `v = 0.0` (`filled = 0`) → `0 0 0 0`
  - `v = 0.3` (`filled = 1`) → `1 0 0 0`
  - `v = 0.6` (`filled = 2`) → `1 1 0 0`
  - `v = 1.0` (`filled = 4`) → `1 1 1 1`
- **Trade-off:** Preserves grayscale intensity and usually gives much higher accuracy on MNIST, at the cost of `k` times more input bits (`784 * 8 = 6,272` bits when `k = 8`).

```mermaid
flowchart LR
    P["Pixel Value v = 0.6"] --> T1["Threshold (0.5): 1 bit -> [1]"]
    P --> T2["Thermometer (4 bits): floor(0.6 * 4) = 2 -> [1, 1, 0, 0]"]
```

---

### `seed` & Bit Shuffling (Random Mapping)
- **What it is:** Before grouping bits into RAM nodes, all bit positions `0 .. input_bits - 1` are **shuffled once** using a fixed random `seed` (e.g. `42`).
- **Why we shuffle:** Neighboring pixels in an image are strongly correlated (e.g., a patch of all black background). Shuffling spreads each RAM node's `n` input bits across the entire image so each node captures a diverse, global pattern.
- **Why `seed` matters:** Using a fixed `seed` guarantees the exact same bit-to-node wiring every time you run an experiment, making results reproducible.

---

### `tuple_size` (`n`) & `num_nodes`
- **What `tuple_size` is:** The number of bits (`n`) grouped together to address **one RAM node**.
- **What `num_nodes` is:** The total number of RAM nodes in each discriminator:
  $$\text{num\_nodes} = \left\lfloor \frac{\text{input\_bits}}{\text{tuple\_size}} \right\rfloor$$
  *(Any leftover bits when `input_bits` is not evenly divisible by `tuple_size` are dropped.)*
- **How `tuple_size` affects the model (the key trade-off):**
  - **Small `tuple_size` (e.g. `4`):** Each node has only $2^4 = 16$ slots. Easy to match (high generalization), tiny memory, but can over-saturate—too many slots get filled so multiple classes score high and tie.
  - **Medium `tuple_size` (e.g. `8`):** $2^8 = 256$ slots per node. Usually the sweet spot for MNIST.
  - **Large `tuple_size` (e.g. `12` or `16`):** $2^{12} = 4,096$ or $2^{16} = 65,536$ slots per node. Very specific pattern matching (memorization), much higher memory usage, and if too large, test samples rarely match exact training tuples (lower generalization).

---

### `bleaching` & `b` (Tie-Breaking Threshold)
- **The problem without bleaching:** If a model trains on thousands of images, many common RAM slots get incremented. At test time, two or more classes might both have almost all their RAM nodes active (`count >= 1`), resulting in a **tie**.
- **What `bleaching` does:**
  1. Start with threshold `b = 1`.
  2. For each class, count how many RAM nodes have `slot_count >= b`. That count is the class's **score**.
  3. If **one class** has the strictly highest score → return it as the prediction.
  4. If **two or more classes tie** for the highest score → increment `b` (`b = 2, 3, 4, ...`) and recount.
  5. Higher `b` filters out weakly seen / noisy patterns and keeps only strongly reinforced patterns.
  6. **Stop condition:** If increasing `b` causes *all* class scores to drop to `0`, stop and keep the scores from the previous `b`.

```mermaid
flowchart TD
    S["Start: b = 1"] --> C["Count RAM nodes with slot_count >= b per class"]
    C --> T{"Unique highest score?"}
    T -->|Yes| WIN["Return winning class"]
    T -->|No - Tie| INC["Increment b = b + 1"]
    INC --> C2["Recount scores with new b"]
    C2 --> Z{"All scores == 0?"}
    Z -->|Yes| PREV["Revert to previous scores & pick argmax"]
    Z -->|No| T
```

---

## 3. Evaluation Terms Explained

| Term | Meaning |
| :--- | :--- |
| **Single-Pass Training** | Every training sample is processed **once** (`1` epoch). No repeated passes or gradient updates. |
| **Accuracy** | Percentage of test samples predicted correctly: $\frac{\text{correct predictions}}{\text{total test samples}}$. |
| **Macro F1 Score** | Computes F1 ($2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$) separately for each class `0..9` and averages them equally—ensuring rare or harder digits count just as much as easy ones. |
| **Training Time** | Total wall-clock time spent in `fit()`. |
| **Inference Time / Sample** | Total `predict()` time divided by the number of test samples. |
| **Memory (`memory_bytes`)** | Exact RAM footprint of all lookup tables (`ram.nbytes` for NumPy arrays, or estimated bytes for sparse `dict`s when `tuple_size > 12`). |

---

## 4. Concrete MNIST Example (`thermometer=8`, `tuple_size=8`)

1. **Input:** `28 × 28 = 784` pixels (`float32` in `[0.0, 1.0]`).
2. **Encoding:** `784 × 8 = 6,272` bits per image.
3. **Grouping:** `6,272 // 8 = 784` RAM nodes per class.
4. **Memory (`uint16` counters):**
   $$\text{10 classes} \times \text{784 nodes} \times 2^8\text{ slots} \times \text{2 bytes} = 4,014,080\text{ bytes} \approx \mathbf{3.83\text{ MiB}}$$
5. **Training:** Loop once over `60,000` training images; for each image, compute its `784` addresses and add `+1` to those `784` slots in its true digit's discriminator.
6. **Testing:** For each of the `10,000` test images, compute its `784` addresses once, score all `10` discriminators using bleaching (`b = 1, 2, ...`), and pick the digit with the highest score.
