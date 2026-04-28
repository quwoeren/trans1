"""Local map patch encoder for HGS-MARL policies."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class LocalMapEncoder(nn.Module):
    """Small feed-forward encoder for six-channel local grid patches."""

    def __init__(self, *, input_shape: tuple[int, int, int], hidden_dim: int = 64) -> None:
        super().__init__()
        if len(input_shape) != 3:
            raise ValueError("input_shape must be (channels, height, width)")
        if any(dimension <= 0 for dimension in input_shape):
            raise ValueError("all input_shape dimensions must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        self.input_shape = tuple(int(dimension) for dimension in input_shape)
        self.hidden_dim = int(hidden_dim)
        input_dim = int(np.prod(self.input_shape))
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

    def forward(self, local_patch: torch.Tensor) -> torch.Tensor:
        """Encode patches `[batch, channels, height, width]` as `[batch, hidden]`."""
        if local_patch.ndim != 4:
            raise ValueError("local_patch must have shape [batch, channels, height, width]")
        return self.network(local_patch)
