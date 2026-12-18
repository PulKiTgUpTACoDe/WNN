"""Entry point for the Python WNN (WiSARD) prototype."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.data import load_dataset  
from src.encoding import encode_binary  
from src.wisard import WiSARD 


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Compute macro-averaged F1 score using pure NumPy."""
    f1_scores: list[float] = []
    for cls in range(num_classes):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = (2 * tp) + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1_scores))


def format_bytes(num_bytes: int) -> str:
    """Format byte count into a human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.2f} KB ({num_bytes:,} B)"
    return f"{num_bytes / (1024 * 1024):.2f} MB ({num_bytes:,} B)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a pure-NumPy WiSARD Weightless Neural Network."
    )
    parser.add_argument(
        "--dataset",
        default="mnist",
        choices=["mnist", "uci-har"],
        help="Dataset to load (default: mnist).",
    )
    parser.add_argument(
        "--encoding",
        default="thermometer",
        choices=["threshold", "thermometer"],
        help="Binary encoding method (default: thermometer).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Cutoff used for threshold encoding (default: 0.5).",
    )
    parser.add_argument(
        "--thermometer-bits",
        type=int,
        default=8,
        help="Bits per feature for thermometer encoding (default: 8).",
    )
    parser.add_argument(
        "--tuple-sizes",
        type=int,
        nargs="+",
        default=[8],
        help="One or more tuple sizes to evaluate (default: 8).",
    )
    parser.add_argument(
        "--bleaching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable bleaching tie-breaking (default: enabled).",
    )
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="Optional limit on number of training samples.",
    )
    parser.add_argument(
        "--limit-test",
        type=int,
        default=None,
        help="Optional limit on number of test samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bit permutation (default: 42).",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Test sample index to print per-class active-table breakdown (-1 to skip).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional file path to save structured run results as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading dataset '{args.dataset}'...")
    X_train, y_train, X_test, y_test, num_classes = load_dataset(
        name=args.dataset,
        limit_train=args.limit_train,
        limit_test=args.limit_test,
    )
    print(
        f"Loaded {len(X_train):,} train samples, {len(X_test):,} test samples "
        f"({X_train.shape[1]} features, {num_classes} classes)."
    )

    t_enc_start = time.perf_counter()
    X_train_bin = encode_binary(
        X_train,
        method=args.encoding,
        threshold=args.threshold,
        thermometer_bits=args.thermometer_bits,
    )
    X_test_bin = encode_binary(
        X_test,
        method=args.encoding,
        threshold=args.threshold,
        thermometer_bits=args.thermometer_bits,
    )
    enc_time = time.perf_counter() - t_enc_start
    input_bits = X_train_bin.shape[1]
    print(
        f"Encoded with '{args.encoding}' -> {input_bits:,} bits/sample "
        f"in {enc_time:.3f}s."
    )

    results: list[dict[str, object]] = []

    for tuple_size in args.tuple_sizes:
        model = WiSARD(
            num_classes=num_classes,
            input_bits=input_bits,
            tuple_size=tuple_size,
            bleaching=args.bleaching,
            seed=args.seed,
        )

        t_train_start = time.perf_counter()
        model.fit(X_train_bin, y_train)
        train_time = time.perf_counter() - t_train_start

        t_pred_start = time.perf_counter()
        y_pred = model.predict(X_test_bin)
        pred_time = time.perf_counter() - t_pred_start

        accuracy = float(np.mean(y_pred == y_test))
        macro_f1 = compute_macro_f1(y_test, y_pred, num_classes)
        ms_per_sample = (pred_time / len(X_test_bin)) * 1000.0 if len(X_test_bin) > 0 else 0.0
        mem_bytes = model.memory_bytes()

        print("\n" + "=" * 60)
        print(
            f"Model                 : WiSARD "
            f"(tuple_size={tuple_size}, nodes={model.num_nodes}, "
            f"bleaching={args.bleaching}, seed={args.seed})"
        )
        print(f"Accuracy              : {accuracy * 100:.2f}%")
        print(f"Macro F1              : {macro_f1:.4f}")
        print(f"Training time         : {train_time:.3f}s")
        print(f"Prediction time       : {pred_time:.3f}s ({ms_per_sample:.4f} ms/sample)")
        print(f"Model memory          : {format_bytes(mem_bytes)}")

        if args.sample_index >= 0 and len(X_test_bin) > 0:
            idx = min(args.sample_index, len(X_test_bin) - 1)
            scores, used_b = model.predict_scores(X_test_bin[idx])
            pred_cls = int(np.argmax(scores))
            print(
                f"\nSample #{idx} breakdown (true={y_test[idx]}, pred={pred_cls}, used_b={used_b}):"
            )
            for cls, score in enumerate(scores):
                marker = " <--" if cls == pred_cls else ""
                print(f"  Class {cls}: {score:>4d} / {model.num_nodes}{marker}")

        config: dict[str, object] = {
            "encoding": args.encoding,
            "thermometer_bits": args.thermometer_bits if args.encoding == "thermometer" else None,
            "tuple_size": tuple_size,
            "num_nodes": model.num_nodes,
            "bleaching": args.bleaching,
            "seed": args.seed,
        }
        if args.encoding == "threshold":
            config["threshold"] = args.threshold

        results.append(
            {
                "model": "WiSARD",
                "dataset": args.dataset,
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "accuracy": round(accuracy, 6),
                "macro_f1": round(macro_f1, 6),
                "train_seconds": round(train_time, 3),
                "predict_seconds": round(pred_time, 3),
                "ms_per_sample": round(ms_per_sample, 4),
                "memory_bytes": int(mem_bytes),
                "config": config,
            }
        )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
