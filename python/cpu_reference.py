#!/usr/bin/env python3
"""Measure CPU inference latency for the same int8 golden model and FP32 net."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from python.golden_model import GoldenModel, quantize_input_image
from python.mnist_io import load_mnist
from python.model import MnistCNN


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/mnist")
    p.add_argument("--weight-dir", default="weights")
    p.add_argument("--images", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--results", default="results/cpu_reference.txt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _, _, test_x, test_y = load_mnist(args.data_dir)
    n = min(args.images, test_x.shape[0])
    gm = GoldenModel(args.weight_dir)
    input_scale = gm.params["input_scale"]

    q_imgs = [quantize_input_image(test_x[i], input_scale) for i in range(n)]

    for i in range(min(args.warmup, n)):
        gm.infer(q_imgs[i])

    t0 = time.perf_counter()
    correct = 0
    for i in range(n):
        pred, _, _ = gm.infer(q_imgs[i])
        if pred == int(test_y[i]):
            correct += 1
    t1 = time.perf_counter()
    int8_s = t1 - t0

    model = MnistCNN()
    state = torch.load(os.path.join(args.weight_dir, "mnist_cnn_fp32.pt"), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    xt = torch.from_numpy(test_x[:n]).float().unsqueeze(1) / 255.0
    with torch.no_grad():
        for i in range(min(args.warmup, n)):
            model(xt[i : i + 1])
        t2 = time.perf_counter()
        logits = []
        for i in range(n):
            logits.append(model(xt[i : i + 1]))
        t3 = time.perf_counter()
        pred = torch.cat(logits, dim=0).argmax(dim=1).numpy()
    fp32_s = t3 - t2
    fp32_correct = int((pred == test_y[:n]).sum())

    lines = [
        f"command: python python/cpu_reference.py --images {n} --warmup {args.warmup}",
        f"images: {n}",
        f"cpu_int8_golden_correct: {correct}",
        f"cpu_int8_golden_accuracy: {correct / n:.6f}",
        f"cpu_int8_golden_seconds: {int8_s:.6f}",
        f"cpu_int8_golden_ms_per_image: {1000.0 * int8_s / n:.6f}",
        f"cpu_int8_golden_images_per_second: {n / int8_s:.6f}",
        f"cpu_fp32_pytorch_correct: {fp32_correct}",
        f"cpu_fp32_pytorch_accuracy: {fp32_correct / n:.6f}",
        f"cpu_fp32_pytorch_seconds: {fp32_s:.6f}",
        f"cpu_fp32_pytorch_ms_per_image: {1000.0 * fp32_s / n:.6f}",
        f"cpu_fp32_pytorch_images_per_second: {n / fp32_s:.6f}",
        "note: CPU timings are wall-clock on this host for batch-1 inference.",
    ]
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
