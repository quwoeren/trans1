"""Minimal PPO-style trainer for the graph-safe HGS-MARL policy."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from algorithms.hgs_marl.hierarchical_policy import (
    HGSHierarchicalPolicy,
    obs_batch_to_graph_tensors,
)
from algorithms.mappo.buffer import compute_gae
from algorithms.mappo.critic import MAPPOCritic, state_to_tensor
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig


@dataclass(frozen=True)
class HGSMARLConfig:
    """Training hyperparameters for the first HGS-MARL policy."""

    total_episodes: int = 5
    rollout_steps: int = 32
    update_epochs: int = 2
    minibatch_size: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    actor_lr: float = 3.0e-4
    critic_lr: float = 1.0e-3
    hidden_dim: int = 64
    graph_layers: int = 1
    seed: int = 0
    metrics_path: str | Path = "results/hgs_marl/train_metrics.csv"
    checkpoint_path: str | Path | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        """Validate HGS-MARL training hyperparameters."""
        if self.total_episodes <= 0:
            raise ValueError("total_episodes must be positive")
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive")
        if self.update_epochs <= 0:
            raise ValueError("update_epochs must be positive")
        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")
        if self.graph_layers <= 0:
            raise ValueError("graph_layers must be positive")


@dataclass
class HGSRolloutBuffer:
    """Timestep-level rollout storage for graph-aware PPO updates."""

    local_patches: list[np.ndarray] = field(default_factory=list)
    self_states: list[np.ndarray] = field(default_factory=list)
    candidate_features: list[np.ndarray] = field(default_factory=list)
    neighbor_summaries: list[np.ndarray] = field(default_factory=list)
    action_masks: list[np.ndarray] = field(default_factory=list)
    adjacencies: list[np.ndarray] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    log_probs: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def add(
        self,
        *,
        policy_batch: dict[str, torch.Tensor],
        state: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        """Append one environment timestep."""
        self.local_patches.append(_to_numpy(policy_batch["local_patch"].squeeze(0)))
        self.self_states.append(_to_numpy(policy_batch["self_state"].squeeze(0)))
        self.candidate_features.append(
            _to_numpy(policy_batch["candidate_features"].squeeze(0))
        )
        self.neighbor_summaries.append(_to_numpy(policy_batch["neighbor_summary"].squeeze(0)))
        self.action_masks.append(
            policy_batch["action_mask"].squeeze(0).detach().cpu().numpy().astype(np.bool_)
        )
        self.adjacencies.append(_to_numpy(policy_batch["adjacency"].squeeze(0)))
        self.states.append(state.astype(np.float32, copy=True))
        self.actions.append(actions.astype(np.int64, copy=True))
        self.log_probs.append(log_probs.astype(np.float32, copy=True))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(float(value))

    def __len__(self) -> int:
        """Return number of stored timesteps."""
        return len(self.rewards)

    def clear(self) -> None:
        """Remove all stored rollout data."""
        self.local_patches.clear()
        self.self_states.clear()
        self.candidate_features.clear()
        self.neighbor_summaries.clear()
        self.action_masks.clear()
        self.adjacencies.clear()
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def as_tensors(self, *, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Return stored graph rollout as tensors."""
        return {
            "local_patch": torch.as_tensor(
                np.stack(self.local_patches), dtype=torch.float32, device=device
            ),
            "self_state": torch.as_tensor(
                np.stack(self.self_states), dtype=torch.float32, device=device
            ),
            "candidate_features": torch.as_tensor(
                np.stack(self.candidate_features), dtype=torch.float32, device=device
            ),
            "neighbor_summary": torch.as_tensor(
                np.stack(self.neighbor_summaries), dtype=torch.float32, device=device
            ),
            "action_mask": torch.as_tensor(
                np.stack(self.action_masks), dtype=torch.bool, device=device
            ),
            "adjacency": torch.as_tensor(
                np.stack(self.adjacencies), dtype=torch.float32, device=device
            ),
            "state": torch.as_tensor(np.stack(self.states), dtype=torch.float32, device=device),
            "actions": torch.as_tensor(np.stack(self.actions), dtype=torch.long, device=device),
            "old_log_probs": torch.as_tensor(
                np.stack(self.log_probs), dtype=torch.float32, device=device
            ),
            "rewards": torch.as_tensor(self.rewards, dtype=torch.float32, device=device),
            "dones": torch.as_tensor(self.dones, dtype=torch.float32, device=device),
            "values": torch.as_tensor(self.values, dtype=torch.float32, device=device),
        }


class HGSMARLTrainer:
    """PPO-style trainer for graph-aware HGS-MARL candidate policies."""

    def __init__(
        self,
        *,
        env_config: CoverageSearchEnvConfig,
        config: HGSMARLConfig,
    ) -> None:
        self.env_config = env_config
        self.config = config
        self.device = torch.device(config.device)
        self.env = CoverageSearchEnv(env_config)
        self.buffer = HGSRolloutBuffer()
        self.policy: HGSHierarchicalPolicy | None = None
        self.critic: MAPPOCritic | None = None
        self.policy_optimizer: torch.optim.Optimizer | None = None
        self.critic_optimizer: torch.optim.Optimizer | None = None
        self._seed_everything(config.seed)

    def train(self) -> list[dict[str, float | int]]:
        """Run HGS-MARL smoke training and write episode metrics to CSV."""
        rows: list[dict[str, float | int]] = []
        metrics_path = Path(self.config.metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

        for episode in range(self.config.total_episodes):
            obs, state, _ = self.env.reset(seed=self.config.seed + episode)
            self._ensure_models(obs, state)
            episode_reward = 0.0
            terminated = False
            truncated = False
            steps = 0

            while not terminated and not truncated and steps < self.config.rollout_steps:
                assert self.policy is not None
                assert self.critic is not None
                policy_batch = obs_batch_to_graph_tensors(
                    obs,
                    self.env.get_comm_graph().adjacency_matrix,
                    action_masks=np.stack(
                        [
                            self.env.get_avail_actions(agent_id)
                            for agent_id in range(self.env.num_agents)
                        ]
                    ),
                    device=self.device,
                )
                state_tensor = state_to_tensor(state, device=self.device)
                with torch.no_grad():
                    value = self.critic(state_tensor.unsqueeze(0)).squeeze(0)
                    actions, log_probs, _ = self.policy.sample_actions(
                        policy_batch["local_patch"],
                        policy_batch["self_state"],
                        policy_batch["candidate_features"],
                        policy_batch["neighbor_summary"],
                        policy_batch["adjacency"],
                        policy_batch["action_mask"],
                    )

                action_array = actions.squeeze(0).detach().cpu().numpy().astype(np.int64)
                next_obs, next_state, reward, terminated, truncated, _ = self.env.step(
                    action_array.tolist()
                )
                done = terminated or truncated
                self.buffer.add(
                    policy_batch=policy_batch,
                    state=state_tensor.detach().cpu().numpy(),
                    actions=action_array,
                    log_probs=log_probs.squeeze(0).detach().cpu().numpy(),
                    reward=float(reward),
                    done=done,
                    value=float(value.item()),
                )

                obs = next_obs
                state = next_state
                episode_reward += float(reward)
                steps += 1

            if len(self.buffer) > 0:
                update_stats = self._update()
                self.buffer.clear()
            else:
                update_stats = _empty_update_stats()

            metrics = self.env.get_metrics()
            rows.append(
                {
                    "episode": episode,
                    "reward": float(episode_reward),
                    **update_stats,
                    "coverage_ratio": float(metrics["coverage_ratio"]),
                    "weighted_aoi": float(metrics["weighted_aoi"]),
                    "detected_targets": int(metrics["detected_targets"]),
                    "safety_interventions": int(metrics["safety_interventions"]),
                    "connectivity_ratio": float(metrics["connectivity_ratio"]),
                }
            )

        self._write_metrics(metrics_path, rows)
        if self.config.checkpoint_path is not None:
            self._write_checkpoint(Path(self.config.checkpoint_path))
        return rows

    def _ensure_models(self, obs: list[dict[str, Any]], state: dict[str, Any]) -> None:
        """Initialize policy, critic, and optimizers once shapes are known."""
        if self.policy is not None and self.critic is not None:
            return
        self.policy = HGSHierarchicalPolicy.from_observation(
            obs[0],
            hidden_dim=self.config.hidden_dim,
            graph_layers=self.config.graph_layers,
        ).to(self.device)
        state_dim = int(state_to_tensor(state).numel())
        self.critic = MAPPOCritic(
            input_dim=state_dim,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.config.actor_lr,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.config.critic_lr,
        )

    def _update(self) -> dict[str, float]:
        """Run PPO updates over graph-aware rollout timesteps."""
        assert self.policy is not None
        assert self.critic is not None
        assert self.policy_optimizer is not None
        assert self.critic_optimizer is not None

        batch = self.buffer.as_tensors(device=self.device)
        with torch.no_grad():
            advantages, returns = compute_gae(
                rewards=batch["rewards"],
                values=batch["values"],
                dones=batch["dones"],
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
                next_value=torch.tensor(0.0, device=self.device),
            )
            if advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=False) + 1.0e-8
                )
            _assert_finite_tensor("advantages", advantages)
            _assert_finite_tensor("returns", returns)

        num_steps = batch["actions"].shape[0]
        actor_losses: list[float] = []
        critic_losses: list[float] = []
        entropies: list[float] = []
        actor_grad_norms: list[float] = []
        critic_grad_norms: list[float] = []
        for _ in range(self.config.update_epochs):
            indices = torch.randperm(num_steps, device=self.device)
            for start in range(0, num_steps, self.config.minibatch_size):
                mb_idx = indices[start : start + self.config.minibatch_size]
                logits = self.policy(
                    batch["local_patch"][mb_idx],
                    batch["self_state"][mb_idx],
                    batch["candidate_features"][mb_idx],
                    batch["neighbor_summary"][mb_idx],
                    batch["adjacency"][mb_idx],
                    batch["action_mask"][mb_idx],
                )
                _assert_finite_tensor("policy_logits", logits)
                distribution = torch.distributions.Categorical(
                    logits=logits.reshape(-1, logits.shape[-1])
                )
                flat_actions = batch["actions"][mb_idx].reshape(-1)
                flat_old_log_probs = batch["old_log_probs"][mb_idx].reshape(-1)
                flat_advantages = advantages[mb_idx].unsqueeze(1).expand_as(
                    batch["old_log_probs"][mb_idx]
                ).reshape(-1)

                new_log_probs = distribution.log_prob(flat_actions)
                entropy = distribution.entropy().mean()
                ratio = torch.exp(new_log_probs - flat_old_log_probs)
                unclipped = ratio * flat_advantages
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_coef,
                    1.0 + self.config.clip_coef,
                ) * flat_advantages
                actor_loss = -torch.min(unclipped, clipped).mean()

                values = self.critic(batch["state"][mb_idx])
                value_loss = nn.functional.mse_loss(values, returns[mb_idx])
                loss = (
                    actor_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )
                for name, tensor in (
                    ("new_log_probs", new_log_probs),
                    ("entropy", entropy),
                    ("ratio", ratio),
                    ("actor_loss", actor_loss),
                    ("critic_loss", value_loss),
                    ("loss", loss),
                    ("values", values),
                ):
                    _assert_finite_tensor(name, tensor)

                self.policy_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.max_grad_norm
                )
                critic_grad_norm = nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.config.max_grad_norm
                )
                _assert_finite_tensor("actor_grad_norm", actor_grad_norm)
                _assert_finite_tensor("critic_grad_norm", critic_grad_norm)
                self.policy_optimizer.step()
                self.critic_optimizer.step()
                actor_losses.append(float(actor_loss.detach().cpu().item()))
                critic_losses.append(float(value_loss.detach().cpu().item()))
                entropies.append(float(entropy.detach().cpu().item()))
                actor_grad_norms.append(float(actor_grad_norm.detach().cpu().item()))
                critic_grad_norms.append(float(critic_grad_norm.detach().cpu().item()))
        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "advantage_mean": float(advantages.detach().mean().cpu().item()),
            "return_mean": float(returns.detach().mean().cpu().item()),
            "actor_grad_norm": float(np.mean(actor_grad_norms)) if actor_grad_norms else 0.0,
            "critic_grad_norm": float(np.mean(critic_grad_norms)) if critic_grad_norms else 0.0,
        }

    def _write_metrics(
        self,
        metrics_path: Path,
        rows: list[dict[str, float | int]],
    ) -> None:
        """Write training metrics to CSV."""
        if not rows:
            return
        with metrics_path.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _write_checkpoint(self, checkpoint_path: Path) -> None:
        """Write a loadable HGS-MARL policy/critic checkpoint."""
        if self.policy is None or self.critic is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "hgs_marl",
                "policy_state_dict": self.policy.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "config": {
                    "hidden_dim": self.config.hidden_dim,
                    "graph_layers": self.config.graph_layers,
                    "seed": self.config.seed,
                },
            },
            checkpoint_path,
        )

    def _seed_everything(self, seed: int) -> None:
        """Seed Python, NumPy, and PyTorch randomness."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Detach a tensor and return a float32 NumPy copy."""
    return tensor.detach().cpu().numpy().astype(np.float32, copy=True)


def _empty_update_stats() -> dict[str, float]:
    """Return finite placeholder update diagnostics."""
    return {
        "actor_loss": 0.0,
        "critic_loss": 0.0,
        "entropy": 0.0,
        "advantage_mean": 0.0,
        "return_mean": 0.0,
        "actor_grad_norm": 0.0,
        "critic_grad_norm": 0.0,
    }


def _assert_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    """Raise when a training diagnostic tensor contains NaN or inf."""
    if not torch.all(torch.isfinite(tensor)):
        raise FloatingPointError(f"{name} contains NaN or inf")
