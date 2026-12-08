# Weightless Neural Network (WNN) Architecture

**Design, Development, and Optimization of a Weightless Neural Network Architecture**

---

## Contributors

* A. P. Abhishek
* Divya Gerani
* Mandeep Gupta

---

## What This Project Does

Standard neural networks store decimal weights and perform thousands or millions of multiplications for every prediction. That takes significant memory, CPU power, and heat—making them heavy for small edge devices.

This project builds a **Weightless Neural Network (WNN)**—specifically the **WiSARD** model—from scratch. Instead of decimal weights and multiplication, WiSARD converts inputs into binary bits (`0` and `1`) and uses **lookup tables** to learn in a single pass and make fast predictions.

We do not assume WNNs will automatically beat standard neural networks in accuracy. The goal is to build a clean implementation and measure the real trade-offs between **accuracy, memory size, training time, and prediction speed**.

---

## Project Roadmap

1. **Python Prototype ([`docs/implementations/PROTOTYPE.md`](./docs/implementations/PROTOTYPE.md)):**
   * Build and verify a working WiSARD model from scratch in Python + NumPy inside [`prototype/`](./prototype/).
2. **Standard ANN Comparison:**
   * Compare WiSARD against a standard Multi-Layer Perceptron (MLP) on the same dataset splits.
3. **Fast Edge Engine & Raspberry Pi Testing:**
   * Move the core lookup-table engine to **C++ or Rust**, export compact trained tables, and benchmark on **Raspberry Pi** (and check memory fit for smaller boards like ESP32 / STM32F4).
4. **Comparison Dashboard:**
   * Build the 2-screen UI (hardware resource monitor + model prediction comparison) once the core models and benchmarks are ready.

---

## Core Workflows

1. **Prepare & Binarize Data:** Load samples (starting with MNIST `28×28` digit images) and convert values into `0/1` bit arrays using thresholding or thermometer encoding.
2. **Single-Pass WiSARD Training:** Group shuffled bits into small tuples, map each tuple to a lookup-table address, and count occurrences in one pass over the training set (with tie-breaking via bleaching during prediction).
3. **Tune & Compare:** Test different tuple sizes (`4` to `16` bits) and compare accuracy, F1 score, memory usage, training time, and prediction speed against a standard MLP.
4. **Export & Check Edge Fit:** Save trained lookup tables in compact formats and verify whether they fit within small embedded memory limits.

---

## Planned Tech Stack

| Part | Tools |
| :--- | :--- |
| **Prototype** | Python 3, NumPy |
| **Fast Edge Engine** | C++ or Rust |
| **Standard Baseline** | PyTorch, Scikit-learn, Pandas |
| **Charts & UI** | Matplotlib, Seaborn, dashboard UI (later phase) |
| **Edge Targets** | Raspberry Pi OS (Raspberry Pi 4/5/Zero); C-headers for ESP32 / STM32F4 |

---

## Documentation

* [`docs/README.md`](./docs/README.md) — Overview of all project documents
* [`docs/implementations/PROTOTYPE.md`](./docs/implementations/PROTOTYPE.md) — Build specification for the Python prototype
