"""Bit-exact integer golden model for the MNIST CNN accelerator.

All arithmetic is integer: int8 activations and weights, int32
accumulators, requantization with the same multiplier/shift pair
that the RTL uses, ReLU as max(q, 0), and 2x2 max-pool on int8.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import numpy as np

from python.quant import read_hex_bytes, read_hex_int32, requantize_array


def im2col_int8(act: np.ndarray, kh: int = 3, kw: int = 3, pad: int = 1) -> np.ndarray:
    """act [C,H,W] -> cols [H*W, C*kh*kw] in (C, kh, kw) order."""
    c, h, w = act.shape
    padded = np.pad(act.astype(np.int32), ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    cols = np.zeros((h * w, c * kh * kw), dtype=np.int32)
    idx = 0
    for oh in range(h):
        for ow in range(w):
            k = 0
            for ic in range(c):
                for kh_i in range(kh):
                    for kw_i in range(kw):
                        cols[idx, k] = padded[ic, oh + kh_i, ow + kw_i]
                        k += 1
            idx += 1
    return cols


def conv2d_int(
    act: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    pad: int = 1,
) -> np.ndarray:
    """act: [Cin,H,W] int8, weight: [Cout,Cin,Kh,Kw] int8, bias: [Cout] int32."""
    cin, h, w = act.shape
    cout, w_cin, kh, kw = weight.shape
    if cin != w_cin:
        raise ValueError("channel mismatch")
    cols = im2col_int8(act, kh, kw, pad)
    w_mat = weight.astype(np.int32).reshape(cout, -1)  # [Cout, K]
    acc = cols @ w_mat.T  # [H*W, Cout]
    acc = acc + bias.astype(np.int32).reshape(1, cout)
    return acc.T.reshape(cout, h, w).astype(np.int32)


def maxpool2x2_int8(act: np.ndarray) -> np.ndarray:
    c, h, w = act.shape
    reshaped = act.reshape(c, h // 2, 2, w // 2, 2)
    return reshaped.max(axis=(2, 4)).astype(np.int8)


def fc_int(act_flat: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    x = act_flat.astype(np.int32)
    w = weight.astype(np.int32)
    acc = bias.astype(np.int32) + w @ x
    return acc.astype(np.int32)


class GoldenModel:
    def __init__(self, weight_dir: str) -> None:
        self.weight_dir = weight_dir
        with open(os.path.join(weight_dir, "quant_params.json"), "r", encoding="utf-8") as f:
            self.params = json.load(f)
        self.conv1_w = read_hex_bytes(os.path.join(weight_dir, "conv1_w.hex")).reshape(8, 1, 3, 3)
        self.conv1_b = read_hex_int32(os.path.join(weight_dir, "conv1_b.hex"))
        self.conv2_w = read_hex_bytes(os.path.join(weight_dir, "conv2_w.hex")).reshape(16, 8, 3, 3)
        self.conv2_b = read_hex_int32(os.path.join(weight_dir, "conv2_b.hex"))
        self.fc_w = read_hex_bytes(os.path.join(weight_dir, "fc_w.hex")).reshape(10, 784)
        self.fc_b = read_hex_int32(os.path.join(weight_dir, "fc_b.hex"))

    def infer(self, img_int8: np.ndarray, trace: bool = False) -> Tuple[int, np.ndarray, Dict]:
        x = img_int8.reshape(1, 28, 28).astype(np.int8)
        p = self.params
        acc1 = conv2d_int(x, self.conv1_w, self.conv1_b, pad=1)
        r1 = requantize_array(acc1, p["conv1_mult"], p["conv1_shift"], relu=True)
        p1 = maxpool2x2_int8(r1)
        acc2 = conv2d_int(p1, self.conv2_w, self.conv2_b, pad=1)
        r2 = requantize_array(acc2, p["conv2_mult"], p["conv2_shift"], relu=True)
        p2 = maxpool2x2_int8(r2)
        logits = fc_int(p2.reshape(-1), self.fc_w, self.fc_b)
        pred = int(np.argmax(logits))
        extras = {}
        if trace:
            extras = {"relu1": r1, "pool1": p1, "relu2": r2, "pool2": p2, "logits": logits}
        return pred, logits, extras


def quantize_input_image(img_u8: np.ndarray, input_scale: float) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    q = np.round(x / input_scale)
    return np.clip(q, -128, 127).astype(np.int8)
