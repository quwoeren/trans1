import csv

import numpy as np
import torch

from algorithms.hgs_marl.hierarchical_policy import (
    HGSHierarchicalPolicy,
    obs_batch_to_graph_tensors,
)
from algorithms.hgs_marl.map_encoder import LocalMapEncoder
from algorithms.hgs_marl.trainer import HGSMARLConfig, HGSMARLTrainer
from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig
from scripts.evaluate import make_policy


def _env_config(max_steps: int = 6) -> CoverageSearchEnvConfig:
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=8,
            width=8,
            obstacle_count=0,
            no_fly_zone_count=0,
            num_uavs=3,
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


def test_local_map_encoder_shape():
    encoder = LocalMapEncoder(input_shape=(6, 3, 3), hidden_dim=16)
    patches = torch.randn(5, 6, 3, 3)

    encoded = encoder(patches)

    assert encoded.shape == (5, 16)


def test_hgs_policy_logits_shape_and_action_masking():
    torch.manual_seed(0)
    env = CoverageSearchEnv(_env_config())
    obs, _, _ = env.reset(seed=1)
    batch = obs_batch_to_graph_tensors(
        obs,
        env.get_comm_graph().adjacency_matrix,
    )
    batch["action_mask"][:, :, 1] = False
    policy = HGSHierarchicalPolicy.from_observation(
        obs[0],
        hidden_dim=16,
        graph_layers=1,
    )

    logits = policy(
        batch["local_patch"],
        batch["self_state"],
        batch["candidate_features"],
        batch["neighbor_summary"],
        batch["adjacency"],
        batch["action_mask"],
    )
    actions, log_probs, entropy = policy.sample_actions(
        batch["local_patch"],
        batch["self_state"],
        batch["candidate_features"],
        batch["neighbor_summary"],
        batch["adjacency"],
        batch["action_mask"],
    )

    assert logits.shape == (1, env.num_agents, batch["candidate_features"].shape[2])
    assert torch.all(logits[:, :, 1] < -1.0e8)
    assert actions.shape == (1, env.num_agents)
    assert log_probs.shape == (1, env.num_agents)
    assert entropy.shape == (1, env.num_agents)
    assert not torch.any(actions == 1)


def test_hgs_policy_uses_physical_adjacency():
    torch.manual_seed(2)
    env = CoverageSearchEnv(_env_config())
    obs, _, _ = env.reset(seed=2)
    batch = obs_batch_to_graph_tensors(obs, env.get_comm_graph().adjacency_matrix)
    policy = HGSHierarchicalPolicy.from_observation(
        obs[0],
        hidden_dim=16,
        graph_layers=1,
    )
    policy.eval()
    full_adj = torch.ones_like(batch["adjacency"])
    isolated_adj = torch.zeros_like(batch["adjacency"])

    full_logits = policy(
        batch["local_patch"],
        batch["self_state"],
        batch["candidate_features"],
        batch["neighbor_summary"],
        full_adj,
        batch["action_mask"],
    )
    isolated_logits = policy(
        batch["local_patch"],
        batch["self_state"],
        batch["candidate_features"],
        batch["neighbor_summary"],
        isolated_adj,
        batch["action_mask"],
    )

    assert not torch.allclose(full_logits, isolated_logits)


def test_hgs_marl_smoke_training_logs_metrics(tmp_path):
    trainer = HGSMARLTrainer(
        env_config=_env_config(max_steps=5),
        config=HGSMARLConfig(
            total_episodes=3,
            rollout_steps=5,
            update_epochs=1,
            minibatch_size=4,
            hidden_dim=16,
            graph_layers=1,
            seed=3,
            metrics_path=tmp_path / "hgs_metrics.csv",
        ),
    )

    rows = trainer.train()

    assert len(rows) == 3
    assert (tmp_path / "hgs_metrics.csv").exists()
    with (tmp_path / "hgs_metrics.csv").open(newline="") as csv_file:
        saved_rows = list(csv.DictReader(csv_file))
    assert len(saved_rows) == 3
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


def test_hgs_marl_smoke_training_saves_loadable_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "hgs_checkpoint.pt"
    trainer = HGSMARLTrainer(
        env_config=_env_config(max_steps=4),
        config=HGSMARLConfig(
            total_episodes=1,
            rollout_steps=4,
            update_epochs=1,
            minibatch_size=4,
            hidden_dim=16,
            graph_layers=1,
            seed=7,
            metrics_path=tmp_path / "hgs_metrics.csv",
            checkpoint_path=checkpoint_path,
        ),
    )

    trainer.train()

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert "policy_state_dict" in checkpoint
    assert "critic_state_dict" in checkpoint
    assert checkpoint["algorithm"] == "hgs_marl"


def test_evaluate_can_construct_hgs_policy():
    env = CoverageSearchEnv(_env_config())
    obs, _, _ = env.reset(seed=5)

    policy = make_policy("hgs_marl", obs[0])

    assert isinstance(policy, HGSHierarchicalPolicy)
