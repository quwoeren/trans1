"""Minimal feed-forward MAPPO trainer for the lightweight UAV environment."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from algorithms.mappo.actor import MAPPOActor, obs_batch_to_tensors
from algorithms.mappo.buffer import RolloutBuffer, compute_gae
from algorithms.mappo.critic import MAPPOCritic, state_to_tensor
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig


@dataclass(frozen=True)
class MAPPOConfig:
    """Training hyperparameters for the minimal MAPPO baseline."""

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
    seed: int = 0
    metrics_path: str | Path = "results/mappo/train_metrics.csv"
    checkpoint_path: str | Path | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        """Validate training hyperparameters."""
        if self.total_episodes <= 0:
            raise ValueError("total_episodes must be positive")
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive")
        if self.update_epochs <= 0:
            raise ValueError("update_epochs must be positive")
        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")


class MAPPOTrainer:
    """Small MAPPO trainer with shared actor and centralized critic."""

    def __init__(
        self,
        *,
        env_config: CoverageSearchEnvConfig,
        config: MAPPOConfig,
    ) -> None:
        self.env_config = env_config
        self.config = config
        self.device = torch.device(config.device)
        self.env = CoverageSearchEnv(env_config)
        self.buffer = RolloutBuffer()
        self.actor: MAPPOActor | None = None
        self.critic: MAPPOCritic | None = None
        self.actor_optimizer: torch.optim.Optimizer | None = None
        self.critic_optimizer: torch.optim.Optimizer | None = None
        self._seed_everything(config.seed)

    def train(self) -> list[dict[str, float | int]]:
        """Run MAPPO training and write episode metrics to CSV."""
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
                assert self.actor is not None
                assert self.critic is not None
                actor_batch = obs_batch_to_tensors(obs, device=self.device)
                action_mask = torch.as_tensor(
                    np.stack(
                        [
                            self.env.get_avail_actions(agent_id)
                            for agent_id in range(self.env.num_agents)
                        ]
                    ),
                    dtype=torch.bool,
                    device=self.device,
                )
                state_tensor = state_to_tensor(state, device=self.device)
                with torch.no_grad():
                    value = self.critic(state_tensor.unsqueeze(0)).squeeze(0)
                    dist = self.actor.distribution(
                        actor_batch["local_patch"],
                        actor_batch["self_state"],
                        actor_batch["candidate_features"],
                        actor_batch["neighbor_summary"],
                        action_mask,
                    )
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)

                next_obs, next_state, reward, terminated, truncated, _ = self.env.step(
                    actions.cpu().numpy().astype(int).tolist()
                )
                done = terminated or truncated
                state_np = state_tensor.detach().cpu().numpy()
                for agent_id in range(self.env.num_agents):
                    self.buffer.add(
                        local_patch=obs[agent_id]["local_patch"],
                        self_state=obs[agent_id]["self_state"],
                        candidate_features=obs[agent_id]["candidate_features"],
                        neighbor_summary=obs[agent_id]["neighbor_summary"],
                        action_mask=action_mask[agent_id].detach().cpu().numpy(),
                        state=state_np,
                        action=int(actions[agent_id].item()),
                        log_prob=float(log_probs[agent_id].item()),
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
            row = {
                "episode": episode,
                "reward": float(episode_reward),
                **update_stats,
                "coverage_ratio": float(metrics["coverage_ratio"]),
                "weighted_aoi": float(metrics["weighted_aoi"]),
                "detected_targets": int(metrics["detected_targets"]),
                "safety_interventions": int(metrics["safety_interventions"]),
                "connectivity_ratio": float(metrics["connectivity_ratio"]),
            }
            rows.append(row)

        self._write_metrics(metrics_path, rows)
        if self.config.checkpoint_path is not None:
            self._write_checkpoint(Path(self.config.checkpoint_path))
        return rows

    def _ensure_models(self, obs: list[dict[str, Any]], state: dict[str, Any]) -> None:
        """Initialize networks and optimizers once shapes are known."""
        if self.actor is not None and self.critic is not None:
            return
        self.actor = MAPPOActor.from_observation(
            obs[0], hidden_dim=self.config.hidden_dim
        ).to(self.device)
        state_dim = int(state_to_tensor(state).numel())
        self.critic = MAPPOCritic(
            input_dim=state_dim, hidden_dim=self.config.hidden_dim
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.config.critic_lr
        )

    def _update(self) -> dict[str, float]:
        """Run PPO updates over the current rollout buffer."""
        assert self.actor is not None
        assert self.critic is not None
        assert self.actor_optimizer is not None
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
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
            _assert_finite_tensor("advantages", advantages)
            _assert_finite_tensor("returns", returns)

        num_samples = batch["actions"].shape[0]
        actor_losses: list[float] = []
        critic_losses: list[float] = []
        entropies: list[float] = []
        actor_grad_norms: list[float] = []
        critic_grad_norms: list[float] = []
        for _ in range(self.config.update_epochs):
            indices = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, self.config.minibatch_size):
                mb_idx = indices[start : start + self.config.minibatch_size]
                dist = self.actor.distribution(
                    batch["local_patch"][mb_idx],
                    batch["self_state"][mb_idx],
                    batch["candidate_features"][mb_idx],
                    batch["neighbor_summary"][mb_idx],
                    batch["action_mask"][mb_idx],
                )
                new_log_probs = dist.log_prob(batch["actions"][mb_idx])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_log_probs - batch["old_log_probs"][mb_idx])
                unclipped = ratio * advantages[mb_idx]
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_coef,
                    1.0 + self.config.clip_coef,
                ) * advantages[mb_idx]
                actor_loss = -torch.min(unclipped, clipped).mean()

                values = self.critic(batch["state"][mb_idx])
                value_loss = nn.functional.mse_loss(values, returns[mb_idx])
                loss = actor_loss + self.config.value_coef * value_loss - self.config.entropy_coef * entropy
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

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.max_grad_norm
                )
                critic_grad_norm = nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.config.max_grad_norm
                )
                _assert_finite_tensor("actor_grad_norm", actor_grad_norm)
                _assert_finite_tensor("critic_grad_norm", critic_grad_norm)
                self.actor_optimizer.step()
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
        """Write a loadable MAPPO actor/critic checkpoint."""
        if self.actor is None or self.critic is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "mappo",
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "config": {
                    "hidden_dim": self.config.hidden_dim,
                    "seed": self.config.seed,
                },
            },
            checkpoint_path,
        )

    def _seed_everything(self, seed: int) -> None:
        """Seed NumPy, Python, and PyTorch randomness."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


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
