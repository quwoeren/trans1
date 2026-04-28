"""Rollout buffer and GAE utilities for the minimal MAPPO baseline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class RolloutBuffer:
    """Simple tensorizable rollout storage."""

    local_patches: list[np.ndarray] = field(default_factory=list)
    self_states: list[np.ndarray] = field(default_factory=list)
    candidate_features: list[np.ndarray] = field(default_factory=list)
    neighbor_summaries: list[np.ndarray] = field(default_factory=list)
    action_masks: list[np.ndarray] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def add(
        self,
        *,
        local_patch: np.ndarray,
        self_state: np.ndarray,
        candidate_features: np.ndarray,
        neighbor_summary: np.ndarray,
        action_mask: np.ndarray,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        """Append one actor sample and centralized critic target data."""
        self.local_patches.append(local_patch.astype(np.float32, copy=True))
        self.self_states.append(self_state.astype(np.float32, copy=True))
        self.candidate_features.append(candidate_features.astype(np.float32, copy=True))
        self.neighbor_summaries.append(neighbor_summary.astype(np.float32, copy=True))
        self.action_masks.append(action_mask.astype(np.bool_, copy=True))
        self.states.append(state.astype(np.float32, copy=True))
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(float(value))

    def __len__(self) -> int:
        """Return number of stored samples."""
        return len(self.actions)

    def clear(self) -> None:
        """Remove all samples."""
        self.local_patches.clear()
        self.self_states.clear()
        self.candidate_features.clear()
        self.neighbor_summaries.clear()
        self.action_masks.clear()
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def as_tensors(self, *, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Return stored rollout as PyTorch tensors."""
        return {
            "local_patch": torch.as_tensor(np.stack(self.local_patches), dtype=torch.float32, device=device),
            "self_state": torch.as_tensor(np.stack(self.self_states), dtype=torch.float32, device=device),
            "candidate_features": torch.as_tensor(
                np.stack(self.candidate_features), dtype=torch.float32, device=device
            ),
            "neighbor_summary": torch.as_tensor(
                np.stack(self.neighbor_summaries), dtype=torch.float32, device=device
            ),
            "action_mask": torch.as_tensor(np.stack(self.action_masks), dtype=torch.bool, device=device),
            "state": torch.as_tensor(np.stack(self.states), dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions, dtype=torch.long, device=device),
            "old_log_probs": torch.as_tensor(self.log_probs, dtype=torch.float32, device=device),
            "rewards": torch.as_tensor(self.rewards, dtype=torch.float32, device=device),
            "dones": torch.as_tensor(self.dones, dtype=torch.float32, device=device),
            "values": torch.as_tensor(self.values, dtype=torch.float32, device=device),
        }


def compute_gae(
    *,
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    next_value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute generalized advantage estimates and returns."""
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    next_val = next_value.to(dtype=rewards.dtype, device=rewards.device)
    for step in reversed(range(rewards.shape[0])):
        nonterminal = 1.0 - dones[step]
        delta = rewards[step] + gamma * next_val * nonterminal - values[step]
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[step] = gae
        next_val = values[step]
    returns = advantages + values
    return advantages, returns
