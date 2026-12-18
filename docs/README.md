# Project Documentation (`docs/`)

This folder holds the reference documents and build guides for the **Weightless Neural Network (WNN)** project.

---

## Folder Contents

| Path | Description |
| :--- | :--- |
| [`academics/`](./academics/) | Original project synopsis, problem ideation, and UI wireframes. |
| [`implementations/PROTOTYPE.md`](./implementations/PROTOTYPE.md) | Step-by-step build guide for the Python WiSARD prototype. |
| [`implementations/TRADITIONAL.md`](./implementations/TRADITIONAL.md) | Step-by-step build guide for the traditional CNN baseline. |

---

## Document Index

| File | Summary |
| :--- | :--- |
| [`academics/1. 26B03 - WNN Project Synopsis.pdf`](./academics/1.%2026B03%20-%20WNN%20Project%20Synopsis.pdf) | Defines the project goal: build a Weightless Neural Network (WiSARD) from scratch, compare it fairly against standard neural networks, and test on edge hardware (Raspberry Pi). |
| [`academics/2. 26B03 - WNN Problem Ideation and Wireframes.pdf`](./academics/2.%2026B03%20-%20WNN%20Problem%20Ideation%20and%20Wireframes.pdf) | Defines the MNIST digit classification setup, 4 core workflows, target device memory limits (ESP32, STM32F4, Raspberry Pi Zero), and wireframes for the 2-screen comparison dashboard. |
| [`implementations/PROTOTYPE.md`](./implementations/PROTOTYPE.md) | Plain, consistent specification for building the initial Python + NumPy prototype inside `prototype/`. |
| [`implementations/TRADITIONAL.md`](./implementations/TRADITIONAL.md) | Plain, consistent specification for building the traditional CNN baseline inside `traditional/` with outputs matching `prototype/`. |

---

## Notes on Differences Between the Two Reference PDFs

* **Dataset:** The first PDF mentions **UCI HAR** (smartphone motion sensors), while the second PDF uses **MNIST** (handwritten digits `0–9`). Start with **MNIST** for the prototype.
* **Edge Testing vs. Readiness Checks:** The first PDF plans real testing on a **Raspberry Pi**, while the second PDF focuses on exporting trained tables to compact files and checking if they fit inside small board memory limits. Both fit together: prototype in Python first, then build the fast C++/Rust version for Raspberry Pi.
* **Numbers in the Wireframes:** Any accuracy, speed, or memory numbers shown inside the wireframe drawings (such as `93.42%`, `0.11 ms/img`, or `31.36 KB`) are **example layout placeholders**, not real test results.
