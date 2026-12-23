#!/usr/bin/env python3
"""Train a small MNIST CNN, post-training quantize to int8, export hex."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from python.golden_model import GoldenModel, quantize_input_image
from python.mnist_io import load_mnist
from python.model import MnistCNN
from python.quant import (
    quantize_multiplier,
    quantize_symmetric_int8,
    tensor_scale,
    write_hex_bytes,
    write_hex_int32,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/mnist")
    p.add_argument("--weight-dir", default="weights")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--results", default="results/train_metrics.txt")
    return p.parse_args()


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb).argmax(dim=1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
    return correct / total


def collect_activation_scales(model: MnistCNN, images: torch.Tensor) -> dict:
    model.eval()
    max_in = 0.0
    max_r1 = 0.0
    max_p1 = 0.0
    max_r2 = 0.0
    max_p2 = 0.0
    with torch.no_grad():
        for i in range(0, images.shape[0], 256):
            xb = images[i : i + 256]
            feats = model.forward_features(xb)
            max_in = max(max_in, float(feats["input"].abs().max().item()))
            max_r1 = max(max_r1, float(feats["relu1"].abs().max().item()))
            max_p1 = max(max_p1, float(feats["pool1"].abs().max().item()))
            max_r2 = max(max_r2, float(feats["relu2"].abs().max().item()))
            max_p2 = max(max_p2, float(feats["pool2"].abs().max().item()))
    def sc(m):
        return max(m / 127.0, 1e-8)
    return {
        "input_scale": sc(max_in),
        "relu1_scale": sc(max_r1),
        "pool1_scale": sc(max_p1),
        "relu2_scale": sc(max_r2),
        "pool2_scale": sc(max_p2),
    }


def export_quantized(model: MnistCNN, scales: dict, weight_dir: str) -> dict:
    os.makedirs(weight_dir, exist_ok=True)
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    conv1_w_f = sd["conv1.weight"]
    conv1_b_f = sd["conv1.bias"]
    conv2_w_f = sd["conv2.weight"]
    conv2_b_f = sd["conv2.bias"]
    fc_w_f = sd["fc.weight"]
    fc_b_f = sd["fc.bias"]

    s_in = scales["input_scale"]
    s_r1 = scales["relu1_scale"]
    s_p1 = scales["pool1_scale"]
    s_r2 = scales["relu2_scale"]
    s_p2 = scales["pool2_scale"]

    conv1_w_scale = tensor_scale(conv1_w_f)
    conv2_w_scale = tensor_scale(conv2_w_f)
    fc_w_scale = tensor_scale(fc_w_f)

    conv1_w_q = quantize_symmetric_int8(conv1_w_f, conv1_w_scale)
    conv2_w_q = quantize_symmetric_int8(conv2_w_f, conv2_w_scale)
    fc_w_q = quantize_symmetric_int8(fc_w_f, fc_w_scale)

    def qbias(bias, s_act, s_w):
        scale = s_act * s_w
        q = np.round(bias / scale)
        return np.clip(q, -2**31, 2**31 - 1).astype(np.int32)

    conv1_b_q = qbias(conv1_b_f, s_in, conv1_w_scale)
    conv2_b_q = qbias(conv2_b_f, s_p1, conv2_w_scale)
    fc_b_q = qbias(fc_b_f, s_p2, fc_w_scale)

    conv1_mult, conv1_shift = quantize_multiplier((s_in * conv1_w_scale) / s_r1)
    conv2_mult, conv2_shift = quantize_multiplier((s_p1 * conv2_w_scale) / s_r2)
    # FC logits stay int32; still export a dummy requant of identity-ish for optional use.
    fc_mult, fc_shift = quantize_multiplier(1.0)

    write_hex_bytes(os.path.join(weight_dir, "conv1_w.hex"), conv1_w_q)
    write_hex_int32(os.path.join(weight_dir, "conv1_b.hex"), conv1_b_q)
    write_hex_bytes(os.path.join(weight_dir, "conv2_w.hex"), conv2_w_q)
    write_hex_int32(os.path.join(weight_dir, "conv2_b.hex"), conv2_b_q)
    write_hex_bytes(os.path.join(weight_dir, "fc_w.hex"), fc_w_q)
    write_hex_int32(os.path.join(weight_dir, "fc_b.hex"), fc_b_q)

    # Packed weight image in the order the accelerator loads: conv1, conv2, fc.
    packed_w = np.concatenate(
        [conv1_w_q.reshape(-1), conv2_w_q.reshape(-1), fc_w_q.reshape(-1)]
    )
    packed_b = np.concatenate([conv1_b_q, conv2_b_q, fc_b_q])
    write_hex_bytes(os.path.join(weight_dir, "weights.hex"), packed_w)
    write_hex_int32(os.path.join(weight_dir, "biases.hex"), packed_b)

    params = {
        "input_scale": s_in,
        "relu1_scale": s_r1,
        "pool1_scale": s_p1,
        "relu2_scale": s_r2,
        "pool2_scale": s_p2,
        "conv1_w_scale": conv1_w_scale,
        "conv2_w_scale": conv2_w_scale,
        "fc_w_scale": fc_w_scale,
        "conv1_mult": conv1_mult,
        "conv1_shift": conv1_shift,
        "conv2_mult": conv2_mult,
        "conv2_shift": conv2_shift,
        "fc_mult": fc_mult,
        "fc_shift": fc_shift,
        "weight_count": int(packed_w.size),
        "bias_count": int(packed_b.size),
    }
    with open(os.path.join(weight_dir, "quant_params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
        f.write("\n")
    with open(os.path.join(weight_dir, "requant.hex"), "w", encoding="ascii") as f:
        f.write(f"{conv1_mult & 0xFFFFFFFF:08x}\n")
        f.write(f"{conv1_shift & 0xFFFFFFFF:08x}\n")
        f.write(f"{conv2_mult & 0xFFFFFFFF:08x}\n")
        f.write(f"{conv2_shift & 0xFFFFFFFF:08x}\n")
    torch.save(model.state_dict(), os.path.join(weight_dir, "mnist_cnn_fp32.pt"))
    return params


def eval_golden(weight_dir: str, test_x: np.ndarray, test_y: np.ndarray, input_scale: float) -> float:
    gm = GoldenModel(weight_dir)
    correct = 0
    for i in range(test_x.shape[0]):
        q = quantize_input_image(test_x[i], input_scale)
        pred, _, _ = gm.infer(q)
        if pred == int(test_y[i]):
            correct += 1
    return correct / test_x.shape[0]


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    train_x, train_y, test_x, test_y = load_mnist(args.data_dir)
    train_xt = torch.from_numpy(train_x).float().unsqueeze(1) / 255.0
    test_xt = torch.from_numpy(test_x).float().unsqueeze(1) / 255.0
    train_yt = torch.from_numpy(train_y).long()
    test_yt = torch.from_numpy(test_y).long()

    train_loader = DataLoader(
        TensorDataset(train_xt, train_yt), batch_size=args.batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(test_xt, test_yt), batch_size=256, shuffle=False
    )

    model = MnistCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            running += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        train_acc = accuracy(model, train_loader, device)
        test_acc = accuracy(model, test_loader, device)
        print(
            f"epoch {epoch}/{args.epochs} loss={running / n:.4f} "
            f"train_acc={train_acc:.4f} test_acc={test_acc:.4f}"
        )
    train_s = time.time() - t0

    fp32_test_acc = accuracy(model, test_loader, device)
    scales = collect_activation_scales(model, train_xt)
    params = export_quantized(model, scales, args.weight_dir)

    print("Evaluating bit-exact integer golden model on the full MNIST test set...")
    t1 = time.time()
    int8_test_acc = eval_golden(args.weight_dir, test_x, test_y, params["input_scale"])
    golden_s = time.time() - t1

    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    lines = [
        f"command: python python/train_mnist.py --epochs {args.epochs} --seed {args.seed}",
        f"epochs: {args.epochs}",
        f"seed: {args.seed}",
        f"train_seconds: {train_s:.3f}",
        f"fp32_test_accuracy: {fp32_test_acc:.6f}",
        f"int8_golden_test_accuracy: {int8_test_acc:.6f}",
        f"int8_golden_full_test_seconds: {golden_s:.3f}",
        f"input_scale: {params['input_scale']:.10f}",
        f"conv1_mult: {params['conv1_mult']}",
        f"conv1_shift: {params['conv1_shift']}",
        f"conv2_mult: {params['conv2_mult']}",
        f"conv2_shift: {params['conv2_shift']}",
        f"weight_count: {params['weight_count']}",
        f"bias_count: {params['bias_count']}",
    ]
    with open(args.results, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
