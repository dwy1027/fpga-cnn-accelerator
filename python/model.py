"""Small MNIST CNN used by training and by the integer golden model."""

from __future__ import annotations

import torch
from torch import nn


class MnistCNN(nn.Module):
    """Conv-ReLU-Pool x2, then a 10-way linear classifier.

    Input  : 1 x 28 x 28
    Conv1  : 8 filters, 3x3, pad 1  ->  8 x 28 x 28
    Pool1  : 2x2 max               ->  8 x 14 x 14
    Conv2  : 16 filters, 3x3, pad 1 -> 16 x 14 x 14
    Pool2  : 2x2 max               -> 16 x  7 x  7
    FC     : 784 -> 10
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=True)
        self.fc = nn.Linear(16 * 7 * 7, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def forward_features(self, x: torch.Tensor):
        c1 = self.conv1(x)
        r1 = torch.relu(c1)
        p1 = torch.max_pool2d(r1, 2)
        c2 = self.conv2(p1)
        r2 = torch.relu(c2)
        p2 = torch.max_pool2d(r2, 2)
        logits = self.fc(torch.flatten(p2, 1))
        return {
            "input": x,
            "relu1": r1,
            "pool1": p1,
            "relu2": r2,
            "pool2": p2,
            "logits": logits,
        }
