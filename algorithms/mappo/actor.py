"""Feed-forward shared MAPPO actor for discrete candidate subgoal actions."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class MAPPOActor(nn.Module):
    """Shared actor that scores each available candidate action."""

    def __init__(
        self,
        *,
        patch_shape: tuple[int, int, int],
        self_state_dim: int,
        candidate_feature_dim: int,
        neighbor_summary_dim: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        patch_dim = int(np.prod(patch_shape))
        context_dim = patch_dim + self_state_dim + neighbor_summary_dim
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_feature_dim, hidden_dim),
            nn.Tanh(),
        )
        self.action_head = nn.Linear(hidden_dim, 1)

    @classmethod
    def from_observation(
        cls,
        obs: dict[str, Any],
        *,
        hidden_dim: int = 64,
    ) -> "MAPPOActor":
        """Build an actor from one environment observation."""
        return cls(
            patch_shape=tuple(obs["local_patch"].shape),
            self_state_dim=int(obs["self_state"].shape[0]),
            candidate_feature_dim=int(obs["candidate_features"].shape[1]),
            neighbor_summary_dim=int(obs["neighbor_summary"].shape[0]),
            hidden_dim=hidden_dim,
        )

    def forward(
        self,
        local_patch: torch.Tensor,
        self_state: torch.Tensor,
        candidate_features: torch.Tensor,
        neighbor_summary: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return masked action logits with shape `[batch, num_actions]`."""
        batch_size, num_actions, _ = candidate_features.shape
        context_input = torch.cat(
            [
                local_patch.reshape(batch_size, -1),
                self_state,
                neighbor_summary,
            ],
            dim=-1,
        )
        context = self.context_encoder(context_input).unsqueeze(1)
        candidate_encoding = self.candidate_encoder(candidate_features)
        logits = self.action_head(torch.tanh(context + candidate_encoding)).squeeze(-1)
        safe_mask = _ensure_any_available(action_mask)
        return logits.masked_fill(~safe_mask, -1.0e9)

    def distribution(
        self,
        local_patch: torch.Tensor,
        self_state: torch.Tensor,
        candidate_features: torch.Tensor,
        neighbor_summary: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Categorical:
        """Return a categorical action distribution after action masking."""
        logits = self(
            local_patch,
            self_state,
            candidate_features,
            neighbor_summary,
            action_mask,
        )
        return Categorical(logits=logits)


def obs_batch_to_tensors(
    observations: list[dict[str, Any]],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Convert a list of environment observations to actor tensors."""
    return {
        "local_patch": torch.as_tensor(
            np.stack([obs["local_patch"] for obs in observations]), dtype=torch.float32, device=device
        ),
        "self_state": torch.as_tensor(
            np.stack([obs["self_state"] for obs in observations]), dtype=torch.float32, device=device
        ),
        "candidate_features": torch.as_tensor(
            np.stack([obs["candidate_features"] for obs in observations]),
            dtype=torch.float32,
            device=device,
        ),
        "neighbor_summary": torch.as_tensor(
            np.stack([obs["neighbor_summary"] for obs in observations]),
            dtype=torch.float32,
            device=device,
        ),
    }


def _ensure_any_available(action_mask: torch.Tensor) -> torch.Tensor:
    """Ensure every row has at least one valid action for categorical sampling."""
    mask = action_mask.to(dtype=torch.bool).clone()
    empty_rows = ~mask.any(dim=1)
    if empty_rows.any():
        mask[empty_rows, 0] = True
    return mask
