#!/usr/bin/env python3
"""Evaluate the bit-exact integer golden model on the MNIST test set."""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from python.golden_model import GoldenModel, quantize_input_image
from python.mnist_io import load_mnist


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/mnist")
    p.add_argument("--weight-dir", default="weights")
    p.add_argument("--images", type=int, default=10000)
    p.add_argument("--results", default="results/golden_accuracy.txt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _, _, test_x, test_y = load_mnist(args.data_dir)
    n = min(args.images, test_x.shape[0])
    gm = GoldenModel(args.weight_dir)
    scale = gm.params["input_scale"]
    correct = 0
    t0 = time.perf_counter()
    for i in range(n):
        q = quantize_input_image(test_x[i], scale)
        pred, _, _ = gm.infer(q)
        if pred == int(test_y[i]):
            correct += 1
    elapsed = time.perf_counter() - t0
    lines = [
        f"command: python python/eval_golden.py --images {n}",
        f"images: {n}",
        f"correct: {correct}",
        f"accuracy: {correct / n:.6f}",
        f"seconds: {elapsed:.3f}",
    ]
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
