"""Integer quantization helpers matching the RTL requantizer.

Symmetric int8, zero-point 0, following the integer-arithmetic-only
scheme of Jacob et al., CVPR 2018. Multipliers are stored as a
positive int32 significand and a right-shift so that

    real_multiplier ~= multiplier * 2**(-31) * 2**(-shift)

and the hardware computes

    out = sat_int8(round_away((acc * multiplier) / 2**(shift+31))).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def saturate_int8(x: np.ndarray | int) -> np.ndarray | int:
    return np.clip(x, -128, 127)


def quantize_multiplier(real_multiplier: float) -> Tuple[int, int]:
    """Decompose a positive real multiplier into (int32, right_shift)."""
    if real_multiplier <= 0.0:
        return 0, 0
    significand, exponent = math.frexp(real_multiplier)
    q = int(round(significand * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        exponent += 1
    # real = q * 2^(exponent-31); right shift is -exponent when exponent < 0
    shift = -exponent
    if shift < 0:
        # Multiplier > 1: left shift by absorbing into q if possible.
        q = int(q << (-shift))
        shift = 0
        if q > 0x7FFFFFFF:
            q = 0x7FFFFFFF
    if shift > 62:
        return 0, 62
    return int(q), int(shift)


def rounding_right_shift_signed(prod: int, total_shift: int) -> int:
    """Arithmetic right shift with round-half-away-from-zero."""
    if total_shift <= 0:
        return int(prod << (-total_shift))
    offset = 1 << (total_shift - 1)
    if prod >= 0:
        return (prod + offset) >> total_shift
    return -(((-prod) + offset) >> total_shift)


def requantize_scalar(acc: int, multiplier: int, shift: int, relu: bool) -> int:
    prod = int(acc) * int(multiplier)
    rounded = rounding_right_shift_signed(prod, shift + 31)
    q = int(np.clip(rounded, -128, 127))
    if relu and q < 0:
        q = 0
    return q


def requantize_array(acc: np.ndarray, multiplier: int, shift: int, relu: bool) -> np.ndarray:
    acc64 = acc.astype(np.int64)
    prod = acc64 * np.int64(multiplier)
    total_shift = int(shift) + 31
    offset = np.int64(1 << (total_shift - 1))
    rounded = np.where(prod >= 0, (prod + offset) >> total_shift, -(((-prod) + offset) >> total_shift))
    q = np.clip(rounded, -128, 127).astype(np.int8)
    if relu:
        q = np.maximum(q, 0).astype(np.int8)
    return q


def quantize_symmetric_int8(tensor: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    q = np.round(tensor / scale)
    return np.clip(q, -128, 127).astype(np.int8)


def tensor_scale(tensor: np.ndarray, min_scale: float = 1e-8) -> float:
    max_abs = float(np.max(np.abs(tensor))) if tensor.size else 0.0
    return max(max_abs / 127.0, min_scale)


def write_hex_bytes(path: str, data: np.ndarray) -> None:
    flat = np.asarray(data).reshape(-1)
    with open(path, "w", encoding="ascii") as f:
        for v in flat:
            f.write(f"{int(v) & 0xFF:02x}\n")


def write_hex_int32(path: str, data: np.ndarray) -> None:
    flat = np.asarray(data).reshape(-1)
    with open(path, "w", encoding="ascii") as f:
        for v in flat:
            f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")


def read_hex_bytes(path: str) -> np.ndarray:
    vals = []
    with open(path, "r", encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if line:
                vals.append(int(line, 16))
    arr = np.array(vals, dtype=np.uint8)
    return arr.view(np.int8)


def read_hex_int32(path: str) -> np.ndarray:
    vals = []
    with open(path, "r", encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if line:
                v = int(line, 16)
                if v >= 0x80000000:
                    v -= 0x100000000
                vals.append(v)
    return np.array(vals, dtype=np.int32)
