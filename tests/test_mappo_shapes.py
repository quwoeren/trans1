import csv

import numpy as np
import torch

from algorithms.mappo.actor import MAPPOActor, obs_batch_to_tensors
from algorithms.mappo.buffer import RolloutBuffer, compute_gae
from algorithms.mappo.critic import MAPPOCritic, state_to_tensor
from algorithms.mappo.trainer import MAPPOConfig, MAPPOTrainer
from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig


def _env_config(max_steps: int = 8) -> CoverageSearchEnvConfig:
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=8,
            width=8,
            obstacle_count=0,
            no_fly_zone_count=0,
            num_uavs=2,
            num_targets=1,
        ),
        candidate_config=CandidateGenerationConfig(
            k_candidates=4,
            sensing_radius=1.5,
            min_uav_distance=0.0,
        ),
        max_steps=max_steps,
        sensing_radius=1.5,
        local_patch_radius=1,
        comm_radius=8.0,
        packet_loss_prob=0.0,
        initial_energy=20.0,
        energy_cost_per_step=0.0,
    )


def test_actor_output_shape_and_invalid_action_masking():
    env = CoverageSearchEnv(_env_config())
    obs, _, _ = env.reset(seed=1)
    batch = obs_batch_to_tensors(obs)
    action_mask = torch.ones((env.num_agents, batch["candidate_features"].shape[1]), dtype=torch.bool)
    action_mask[:, 1] = False
    actor = MAPPOActor.from_observation(obs[0], hidden_dim=16)

    logits = actor(
        batch["local_patch"],
        batch["self_state"],
        batch["candidate_features"],
        batch["neighbor_summary"],
        action_mask,
    )
    dist = actor.distribution(
        batch["local_patch"],
        batch["self_state"],
        batch["candidate_features"],
        batch["neighbor_summary"],
        action_mask,
    )

    assert logits.shape == (env.num_agents, batch["candidate_features"].shape[1])
    assert torch.all(logits[:, 1] < -1.0e8)
    for _ in range(20):
        sampled = dist.sample()
        assert not torch.any(sampled == 1)


def test_critic_accepts_flattened_global_state():
    env = CoverageSearchEnv(_env_config())
    _, state, _ = env.reset(seed=2)
    state_tensor = state_to_tensor(state).unsqueeze(0)
    critic = MAPPOCritic(input_dim=state_tensor.shape[-1], hidden_dim=16)

    value = critic(state_tensor)

    assert value.shape == (1,)


def test_rollout_buffer_and_gae_shapes():
    buffer = RolloutBuffer()
    for step in range(3):
        buffer.add(
            local_patch=np.zeros((6, 3, 3), dtype=np.float32),
            self_state=np.zeros(5, dtype=np.float32),
            candidate_features=np.zeros((6, 10), dtype=np.float32),
            neighbor_summary=np.zeros(3, dtype=np.float32),
            action_mask=np.ones(6, dtype=np.bool_),
            state=np.zeros(12, dtype=np.float32),
            action=step % 2,
            log_prob=-0.5,
            reward=1.0,
            done=step == 2,
            value=0.1,
        )

    batch = buffer.as_tensors()
    advantages, returns = compute_gae(
        rewards=batch["rewards"],
        values=batch["values"],
        dones=batch["dones"],
        gamma=0.99,
        gae_lambda=0.95,
        next_value=torch.tensor(0.0),
    )

    assert batch["actions"].shape == (3,)
    assert advantages.shape == (3,)
    assert returns.shape == (3,)


def test_five_episode_smoke_training_logs_metrics(tmp_path):
    trainer = MAPPOTrainer(
        env_config=_env_config(max_steps=6),
        config=MAPPOConfig(
            total_episodes=5,
            rollout_steps=6,
            update_epochs=1,
            minibatch_size=8,
            hidden_dim=16,
            seed=4,
            metrics_path=tmp_path / "mappo_metrics.csv",
        ),
    )

    rows = trainer.train()

    assert len(rows) == 5
    assert (tmp_path / "mappo_metrics.csv").exists()
    with (tmp_path / "mappo_metrics.csv").open(newline="") as csv_file:
        saved_rows = list(csv.DictReader(csv_file))
    assert len(saved_rows) == 5
    for key in (
        "reward",
        "actor_loss",
        "critic_loss",
        "entropy",
        "advantage_mean",
        "return_mean",
        "actor_grad_norm",
        "critic_grad_norm",
        "coverage_ratio",
        "weighted_aoi",
        "detected_targets",
        "safety_interventions",
        "connectivity_ratio",
    ):
        assert key in saved_rows[0]
        assert np.isfinite(float(saved_rows[0][key]))


def test_smoke_training_saves_loadable_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "mappo_checkpoint.pt"
    trainer = MAPPOTrainer(
        env_config=_env_config(max_steps=4),
        config=MAPPOConfig(
            total_episodes=1,
            rollout_steps=4,
            update_epochs=1,
            minibatch_size=4,
            hidden_dim=16,
            seed=5,
            metrics_path=tmp_path / "mappo_metrics.csv",
            checkpoint_path=checkpoint_path,
        ),
    )

    trainer.train()

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert "actor_state_dict" in checkpoint
    assert "critic_state_dict" in checkpoint
    assert checkpoint["algorithm"] == "mappo"
