#!/usr/bin/env python3
"""Export quantized test images and golden predictions for RTL simulation."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from python.golden_model import GoldenModel, quantize_input_image
from python.mnist_io import load_mnist
from python.quant import write_hex_bytes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/mnist")
    p.add_argument("--weight-dir", default="weights")
    p.add_argument("--out-dir", default="build/rtl_vectors")
    p.add_argument("--images", type=int, default=100)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    _, _, test_x, test_y = load_mnist(args.data_dir)
    n = min(args.images, test_x.shape[0])
    gm = GoldenModel(args.weight_dir)
    scale = gm.params["input_scale"]

    labels = []
    preds = []
    logits_all = []
    for i in range(n):
        q = quantize_input_image(test_x[i], scale)
        write_hex_bytes(os.path.join(args.out_dir, f"img_{i:04d}.hex"), q)
        pred, logits, _ = gm.infer(q)
        labels.append(int(test_y[i]))
        preds.append(int(pred))
        logits_all.append([int(v) for v in logits.tolist()])

    meta = {
        "images": n,
        "labels": labels,
        "golden_preds": preds,
        "golden_logits": logits_all,
        "input_scale": scale,
        "golden_correct": int(sum(int(p == y) for p, y in zip(preds, labels))),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
        f.write("\n")
    with open(os.path.join(args.out_dir, "golden_preds.txt"), "w", encoding="ascii") as f:
        for i in range(n):
            f.write(f"{i} {labels[i]} {preds[i]}\n")
    print(f"exported {n} images to {args.out_dir}")
    print(f"golden_correct {meta['golden_correct']}/{n}")


if __name__ == "__main__":
    main()
