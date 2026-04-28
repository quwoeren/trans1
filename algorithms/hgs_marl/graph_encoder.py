"""Physical communication-graph encoder for HGS-MARL policies."""

from __future__ import annotations

import math

import torch
from torch import nn


class GraphCommunicationEncoder(nn.Module):
    """Masked graph-attention encoder over the physical communication graph.

    The encoder aggregates only over edges present in `adjacency`, plus a
    self-loop for each valid agent so isolated UAVs keep meaningful embeddings.
    It does not infer latent groups or implement GACG-style modules.
    """

    def __init__(
        self,
        *,
        node_dim: int,
        hidden_dim: int,
        edge_dim: int | None = None,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        if node_dim <= 0:
            raise ValueError("node_dim must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if edge_dim is not None and edge_dim <= 0:
            raise ValueError("edge_dim must be positive when provided")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.input_projection = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                MaskedGraphAttentionLayer(
                    hidden_dim=hidden_dim,
                    edge_dim=edge_dim,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
        *,
        edge_features: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return updated node embeddings `[batch, num_agents, hidden_dim]`."""
        _validate_inputs(node_features, adjacency, edge_features, node_mask)
        valid_node_mask = _node_mask_or_default(node_features, node_mask)
        attention_mask = _physical_attention_mask(adjacency, valid_node_mask)

        embeddings = self.input_projection(node_features)
        embeddings = embeddings * valid_node_mask.unsqueeze(-1).to(embeddings.dtype)
        for layer in self.layers:
            embeddings = layer(
                embeddings,
                attention_mask,
                edge_features=edge_features,
                node_mask=valid_node_mask,
            )
        return embeddings * valid_node_mask.unsqueeze(-1).to(embeddings.dtype)


class MaskedGraphAttentionLayer(nn.Module):
    """Single-head graph attention layer with physical-edge masking."""

    def __init__(self, *, hidden_dim: int, edge_dim: int | None = None) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Linear(edge_dim, 1, bias=False) if edge_dim is not None else None
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        edge_features: torch.Tensor | None = None,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one masked graph attention update."""
        queries = self.query(node_embeddings)
        keys = self.key(node_embeddings)
        values = self.value(node_embeddings)
        logits = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(
            node_embeddings.shape[-1]
        )

        if edge_features is not None and self.edge_bias is not None:
            logits = logits + self.edge_bias(edge_features).squeeze(-1)

        logits = logits.masked_fill(~attention_mask, -1.0e9)
        attention = torch.softmax(logits, dim=-1)
        attention = attention * attention_mask.to(attention.dtype)
        normalizer = attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        attention = attention / normalizer

        aggregated = torch.matmul(attention, values)
        updated = self.norm(node_embeddings + self.output(aggregated))
        return updated * node_mask.unsqueeze(-1).to(updated.dtype)


def _physical_attention_mask(
    adjacency: torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Return `[batch, agents, agents]` mask for physical links plus self loops."""
    batch_size, num_agents, _ = adjacency.shape
    physical_edges = adjacency.to(dtype=torch.bool)
    eye = torch.eye(num_agents, dtype=torch.bool, device=adjacency.device).unsqueeze(0)
    physical_edges = physical_edges | eye.expand(batch_size, -1, -1)
    sender_receiver_valid = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
    return physical_edges & sender_receiver_valid


def _node_mask_or_default(
    node_features: torch.Tensor,
    node_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return a boolean node mask, defaulting to every agent valid."""
    if node_mask is None:
        return torch.ones(
            node_features.shape[:2],
            dtype=torch.bool,
            device=node_features.device,
        )
    return node_mask.to(dtype=torch.bool, device=node_features.device)


def _validate_inputs(
    node_features: torch.Tensor,
    adjacency: torch.Tensor,
    edge_features: torch.Tensor | None,
    node_mask: torch.Tensor | None,
) -> None:
    """Validate graph encoder tensor shapes."""
    if node_features.ndim != 3:
        raise ValueError("node_features must have shape [batch, num_agents, node_dim]")
    if adjacency.ndim != 3:
        raise ValueError("adjacency must have shape [batch, num_agents, num_agents]")
    batch_size, num_agents, _ = node_features.shape
    if adjacency.shape != (batch_size, num_agents, num_agents):
        raise ValueError("adjacency shape must match node_features batch and agent dims")
    if edge_features is not None:
        if edge_features.ndim != 4:
            raise ValueError(
                "edge_features must have shape [batch, num_agents, num_agents, edge_dim]"
            )
        if edge_features.shape[:3] != (batch_size, num_agents, num_agents):
            raise ValueError("edge_features shape must match adjacency leading dims")
    if node_mask is not None and node_mask.shape != (batch_size, num_agents):
        raise ValueError("node_mask must have shape [batch, num_agents]")
