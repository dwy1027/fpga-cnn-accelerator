#!/usr/bin/env python3
"""Run Verilator inference on a test subset and compare with the golden model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--sim", default="build/verilator/sim_accel")
    p.add_argument("--weights", default="weights")
    p.add_argument("--vectors", default="build/rtl_vectors")
    p.add_argument("--images", type=int, default=100)
    p.add_argument("--results", default="results/rtl_sim.txt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta_path = os.path.join(args.vectors, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    n = min(args.images, meta["images"])

    mismatches = 0
    logit_mismatches = 0
    correct = 0
    cycles = []
    t0 = time.perf_counter()
    lines_out = []
    for i in range(n):
        img = os.path.join(args.vectors, f"img_{i:04d}.hex")
        proc = subprocess.run(
            [args.sim, "--weights", args.weights, "--image", img],
            check=True,
            capture_output=True,
            text=True,
        )
        line = proc.stdout.strip().splitlines()[-1]
        parts = line.split()
        pred = int(parts[1])
        cyc = int(parts[3])
        logits = [int(x) for x in parts[5:]]
        cycles.append(cyc)
        gold_pred = meta["golden_preds"][i]
        gold_logits = meta["golden_logits"][i]
        label = meta["labels"][i]
        if pred != gold_pred or logits != gold_logits:
            mismatches += 1
            if logits != gold_logits:
                logit_mismatches += 1
            lines_out.append(
                f"MISMATCH i={i} label={label} rtl_pred={pred} gold_pred={gold_pred} "
                f"rtl_logits={logits} gold_logits={gold_logits}"
            )
        if pred == label:
            correct += 1
        if (i + 1) % 10 == 0 or i == 0:
            print(f"rtl {i+1}/{n} pred={pred} gold={gold_pred} cycles={cyc}", flush=True)
    elapsed = time.perf_counter() - t0

    summary = [
        f"command: python python/run_rtl_eval.py --images {n}",
        f"images: {n}",
        f"bit_exact_mismatches: {mismatches}",
        f"logit_mismatches: {logit_mismatches}",
        f"rtl_correct: {correct}",
        f"rtl_accuracy: {correct / n:.6f}",
        f"golden_correct: {meta['golden_correct'] if n == meta['images'] else 'subset'}",
        f"cycles_min: {min(cycles)}",
        f"cycles_max: {max(cycles)}",
        f"cycles_mean: {sum(cycles) / n:.3f}",
        f"host_wall_seconds: {elapsed:.3f}",
        "note: cycle counts are accelerator clock cycles from the RTL cycle counter.",
        "note: FPGA board frequency, timing closure, and power were not measured.",
    ]
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")
        if lines_out:
            f.write("\n".join(lines_out) + "\n")
    print("\n".join(summary))
    if mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
