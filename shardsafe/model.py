"""A small residual MLP and a synthetic dataset.

The model is intentionally tiny so the whole test-suite runs on a laptop CPU,
but it has the structure the distributed code cares about: repeated blocks
(the FSDP wrap unit), parameters outside the blocks (stem/head, owned by the
root unit), LayerNorm, and dropout (so resume must restore RNG state to be
exact).
"""

from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x)))))


class ResidualMLP(nn.Module):
    def __init__(self, in_dim=32, dim=64, hidden=256, depth=4, n_classes=10, dropout=0.1):
        super().__init__()
        self.stem = nn.Linear(in_dim, dim)
        self.blocks = nn.Sequential(*[Block(dim, hidden, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.blocks(self.stem(x))))


def make_dataset(n: int = 8192, in_dim: int = 32, n_classes: int = 10, seed: int = 1234):
    """Labels come from a fixed random 'teacher' network, so the task is
    learnable and the loss curve is meaningful. Generated identically on every
    rank from ``seed``; nothing is read from disk."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g)
    w1 = torch.randn(in_dim, 64, generator=g) / in_dim**0.5
    w2 = torch.randn(64, n_classes, generator=g) / 8.0
    y = (torch.tanh(x @ w1) @ w2).argmax(dim=1)
    return x, y
