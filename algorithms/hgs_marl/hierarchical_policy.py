"""Graph-safe hierarchical policy for discrete candidate subgoal actions."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from algorithms.hgs_marl.graph_encoder import GraphCommunicationEncoder
from algorithms.hgs_marl.map_encoder import LocalMapEncoder


class HGSHierarchicalPolicy(nn.Module):
    """Shared HGS-MARL policy over local maps, candidates, and physical comms."""

    def __init__(
        self,
        *,
        patch_shape: tuple[int, int, int],
        self_state_dim: int,
        candidate_feature_dim: int,
        neighbor_summary_dim: int,
        hidden_dim: int = 64,
        graph_layers: int = 1,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if graph_layers <= 0:
            raise ValueError("graph_layers must be positive")

        self.patch_shape = tuple(int(value) for value in patch_shape)
        self.self_state_dim = int(self_state_dim)
        self.candidate_feature_dim = int(candidate_feature_dim)
        self.neighbor_summary_dim = int(neighbor_summary_dim)
        self.hidden_dim = int(hidden_dim)
        self.graph_layers = int(graph_layers)

        self.map_encoder = LocalMapEncoder(
            input_shape=self.patch_shape,
            hidden_dim=hidden_dim,
        )
        self.self_encoder = nn.Sequential(
            nn.Linear(self.self_state_dim + self.neighbor_summary_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.graph_encoder = GraphCommunicationEncoder(
            node_dim=2 * hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=graph_layers,
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(self.candidate_feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.action_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    @classmethod
    def from_observation(
        cls,
        obs: dict[str, Any],
        *,
        hidden_dim: int = 64,
        graph_layers: int = 1,
    ) -> "HGSHierarchicalPolicy":
        """Build a policy from one environment observation dictionary."""
        return cls(
            patch_shape=tuple(obs["local_patch"].shape),
            self_state_dim=int(obs["self_state"].shape[0]),
            candidate_feature_dim=int(obs["candidate_features"].shape[1]),
            neighbor_summary_dim=int(obs["neighbor_summary"].shape[0]),
            hidden_dim=hidden_dim,
            graph_layers=graph_layers,
        )

    def forward(
        self,
        local_patch: torch.Tensor,
        self_state: torch.Tensor,
        candidate_features: torch.Tensor,
        neighbor_summary: torch.Tensor,
        adjacency: torch.Tensor,
        action_mask: torch.Tensor,
        node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return masked action logits `[batch, num_agents, num_actions]`."""
        _validate_policy_inputs(
            local_patch,
            self_state,
            candidate_features,
            neighbor_summary,
            adjacency,
            action_mask,
            node_mask,
        )
        batch_size, num_agents, num_actions, _ = candidate_features.shape
        flat_patches = local_patch.reshape(batch_size * num_agents, *local_patch.shape[2:])
        map_embeddings = self.map_encoder(flat_patches).reshape(
            batch_size,
            num_agents,
            self.hidden_dim,
        )
        self_inputs = torch.cat([self_state, neighbor_summary], dim=-1)
        self_embeddings = self.self_encoder(self_inputs)
        node_features = torch.cat([map_embeddings, self_embeddings], dim=-1)
        graph_embeddings = self.graph_encoder(
            node_features,
            adjacency,
            node_mask=node_mask,
        )

        candidate_embeddings = self.candidate_encoder(candidate_features)
        graph_context = graph_embeddings.unsqueeze(2).expand(-1, -1, num_actions, -1)
        score_inputs = torch.cat([candidate_embeddings, graph_context], dim=-1)
        logits = self.action_head(score_inputs).squeeze(-1)
        safe_mask = _ensure_any_available(action_mask)
        return logits.masked_fill(~safe_mask, -1.0e9)

    def distribution(
        self,
        local_patch: torch.Tensor,
        self_state: torch.Tensor,
        candidate_features: torch.Tensor,
        neighbor_summary: torch.Tensor,
        adjacency: torch.Tensor,
        action_mask: torch.Tensor,
        node_mask: torch.Tensor | None = None,
    ) -> Categorical:
        """Return a categorical distribution over every agent action."""
        logits = self(
            local_patch,
            self_state,
            candidate_features,
            neighbor_summary,
            adjacency,
            action_mask,
            node_mask,
        )
        return Categorical(logits=logits.reshape(-1, logits.shape[-1]))

    def sample_actions(
        self,
        local_patch: torch.Tensor,
        self_state: torch.Tensor,
        candidate_features: torch.Tensor,
        neighbor_summary: torch.Tensor,
        adjacency: torch.Tensor,
        action_mask: torch.Tensor,
        node_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions and return `[batch, agents]` actions, log-probs, entropy."""
        batch_size, num_agents = local_patch.shape[:2]
        distribution = self.distribution(
            local_patch,
            self_state,
            candidate_features,
            neighbor_summary,
            adjacency,
            action_mask,
            node_mask,
        )
        flat_actions = distribution.sample()
        flat_log_probs = distribution.log_prob(flat_actions)
        flat_entropy = distribution.entropy()
        return (
            flat_actions.reshape(batch_size, num_agents),
            flat_log_probs.reshape(batch_size, num_agents),
            flat_entropy.reshape(batch_size, num_agents),
        )


def obs_batch_to_graph_tensors(
    observations: list[dict[str, Any]],
    adjacency: np.ndarray,
    *,
    action_masks: np.ndarray | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Convert environment observations and a comm graph into policy tensors."""
    if action_masks is None:
        action_mask = np.stack(
            [obs["candidate_features"][:, 7] > 0.5 for obs in observations]
        )
    else:
        action_mask = np.asarray(action_masks, dtype=np.bool_)
    return {
        "local_patch": torch.as_tensor(
            np.stack([obs["local_patch"] for obs in observations])[None, ...],
            dtype=torch.float32,
            device=device,
        ),
        "self_state": torch.as_tensor(
            np.stack([obs["self_state"] for obs in observations])[None, ...],
            dtype=torch.float32,
            device=device,
        ),
        "candidate_features": torch.as_tensor(
            np.stack([obs["candidate_features"] for obs in observations])[None, ...],
            dtype=torch.float32,
            device=device,
        ),
        "neighbor_summary": torch.as_tensor(
            np.stack([obs["neighbor_summary"] for obs in observations])[None, ...],
            dtype=torch.float32,
            device=device,
        ),
        "adjacency": torch.as_tensor(
            np.asarray(adjacency, dtype=np.float32)[None, ...],
            dtype=torch.float32,
            device=device,
        ),
        "action_mask": torch.as_tensor(
            action_mask[None, ...],
            dtype=torch.bool,
            device=device,
        ),
    }


def _ensure_any_available(action_mask: torch.Tensor) -> torch.Tensor:
    """Ensure each agent has at least one available action for sampling."""
    mask = action_mask.to(dtype=torch.bool).clone()
    flat_mask = mask.reshape(-1, mask.shape[-1])
    empty_rows = ~flat_mask.any(dim=1)
    if empty_rows.any():
        flat_mask[empty_rows, 0] = True
    return flat_mask.reshape_as(mask)


def _validate_policy_inputs(
    local_patch: torch.Tensor,
    self_state: torch.Tensor,
    candidate_features: torch.Tensor,
    neighbor_summary: torch.Tensor,
    adjacency: torch.Tensor,
    action_mask: torch.Tensor,
    node_mask: torch.Tensor | None,
) -> None:
    """Validate HGS policy tensor shapes."""
    if local_patch.ndim != 5:
        raise ValueError("local_patch must have shape [batch, agents, channels, height, width]")
    if self_state.ndim != 3:
        raise ValueError("self_state must have shape [batch, agents, self_state_dim]")
    if candidate_features.ndim != 4:
        raise ValueError(
            "candidate_features must have shape [batch, agents, actions, feature_dim]"
        )
    if neighbor_summary.ndim != 3:
        raise ValueError(
            "neighbor_summary must have shape [batch, agents, neighbor_summary_dim]"
        )
    batch_size, num_agents = local_patch.shape[:2]
    if self_state.shape[:2] != (batch_size, num_agents):
        raise ValueError("self_state batch and agent dims must match local_patch")
    if candidate_features.shape[:2] != (batch_size, num_agents):
        raise ValueError("candidate_features batch and agent dims must match local_patch")
    if neighbor_summary.shape[:2] != (batch_size, num_agents):
        raise ValueError("neighbor_summary batch and agent dims must match local_patch")
    if adjacency.shape != (batch_size, num_agents, num_agents):
        raise ValueError("adjacency must have shape [batch, agents, agents]")
    if action_mask.shape != candidate_features.shape[:3]:
        raise ValueError("action_mask must have shape [batch, agents, actions]")
    if node_mask is not None and node_mask.shape != (batch_size, num_agents):
        raise ValueError("node_mask must have shape [batch, agents]")
