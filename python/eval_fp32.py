#!/usr/bin/env python3
"""Evaluate the saved FP32 checkpoint on the MNIST test set."""

from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from python.mnist_io import load_mnist
from python.model import MnistCNN


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/mnist")
    p.add_argument("--weight-dir", default="weights")
    p.add_argument("--results", default="results/fp32_accuracy.txt")
    args = p.parse_args()

    _, _, test_x, test_y = load_mnist(args.data_dir)
    model = MnistCNN()
    state = torch.load(os.path.join(args.weight_dir, "mnist_cnn_fp32.pt"), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    xt = torch.from_numpy(test_x).float().unsqueeze(1) / 255.0
    yt = torch.from_numpy(test_y).long()
    loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb).argmax(dim=1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
    lines = [
        "command: python python/eval_fp32.py",
        f"images: {total}",
        f"correct: {correct}",
        f"fp32_test_accuracy: {correct / total:.6f}",
    ]
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
