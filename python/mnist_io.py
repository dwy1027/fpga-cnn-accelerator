"""Download and parse the MNIST IDX files without keeping a large copy in git."""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from typing import Tuple

import numpy as np

# Public mirrors of the original MNIST IDX archives.
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]

FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def download_mnist(root: str = "data/mnist") -> str:
    os.makedirs(root, exist_ok=True)
    for name in FILES:
        dest = os.path.join(root, name)
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            continue
        last_err = None
        for base in MIRRORS:
            url = base + name
            try:
                print(f"Downloading {url}")
                urllib.request.urlretrieve(url, dest)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Failed to download {name}: {last_err}") from last_err
    return root


def _read_idx_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Bad image magic {magic} in {path}")
        buf = f.read(n * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(n, rows, cols).copy()


def _read_idx_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Bad label magic {magic} in {path}")
        buf = f.read(n)
    return np.frombuffer(buf, dtype=np.uint8).copy()


def load_mnist(root: str = "data/mnist") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    download_mnist(root)
    train_x = _read_idx_images(os.path.join(root, "train-images-idx3-ubyte.gz"))
    train_y = _read_idx_labels(os.path.join(root, "train-labels-idx1-ubyte.gz"))
    test_x = _read_idx_images(os.path.join(root, "t10k-images-idx3-ubyte.gz"))
    test_y = _read_idx_labels(os.path.join(root, "t10k-labels-idx1-ubyte.gz"))
    return train_x, train_y, test_x, test_y
