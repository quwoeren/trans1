"""Centralized MAPPO critic for flattened global environment state."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

STATE_KEYS = (
    "step_count",
    "uav_positions",
    "target_positions",
    "detected_target_map",
    "obstacle_map",
    "no_fly_map",
    "coverage_map",
    "age_map",
    "belief_map",
    "priority_map",
    "energy",
    "comm_adjacency",
    "comm_link_quality",
)


class MAPPOCritic(nn.Module):
    """Feed-forward centralized value function."""

    def __init__(self, *, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return scalar state values with shape `[batch]`."""
        return self.network(state).squeeze(-1)


def state_to_tensor(
    state: dict[str, Any],
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Flatten an environment state dictionary into one float tensor."""
    parts: list[np.ndarray] = []
    for key in STATE_KEYS:
        value = state[key]
        if np.isscalar(value):
            array = np.asarray([value], dtype=np.float32)
        else:
            array = np.asarray(value, dtype=np.float32).reshape(-1)
        parts.append(array)
    return torch.as_tensor(np.concatenate(parts), dtype=torch.float32, device=device)
