import numpy as np

from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig, PriorityZoneConfig


def _env_config(max_steps: int = 100) -> CoverageSearchEnvConfig:
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=12,
            width=12,
            obstacle_count=2,
            obstacle_size_range=(1, 2),
            no_fly_zone_count=1,
            no_fly_zone_size_range=(1, 2),
            priority_zones=(
                PriorityZoneConfig(name="high", weight=2.0, count=1, size_range=(2, 2)),
            ),
            num_uavs=3,
            num_targets=2,
        ),
        candidate_config=CandidateGenerationConfig(
            k_candidates=5,
            sensing_radius=1.5,
            min_uav_distance=1.0,
        ),
        max_steps=max_steps,
        sensing_radius=1.5,
        local_patch_radius=2,
        comm_radius=5.0,
        packet_loss_prob=0.0,
        initial_energy=50.0,
        energy_cost_per_step=0.25,
    )


def test_reset_returns_observations_state_and_info():
    env = CoverageSearchEnv(_env_config())

    obs, state, info = env.reset(seed=123)

    assert len(obs) == 3
    assert state["uav_positions"].shape == (3, 2)
    assert state["coverage_map"].shape == (12, 12)
    assert info["step_count"] == 0
    assert obs[0]["local_patch"].shape == (6, 5, 5)
    assert obs[0]["candidate_features"].shape[0] == 7
    assert env.get_avail_actions(0).shape == (7,)
    assert env.get_comm_graph().adjacency_matrix.shape == (3, 3)


def test_step_updates_state_reward_info_and_metrics():
    env = CoverageSearchEnv(_env_config())
    env.reset(seed=5)

    obs, state, reward, terminated, truncated, info = env.step([0, 0, 0])

    assert len(obs) == 3
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert state["step_count"] == 1
    assert "reward_components" in info
    for key in (
        "coverage_reward",
        "target_detection_reward",
        "belief_entropy_reward",
        "weighted_aoi_reward",
        "repeated_coverage_penalty",
        "energy_penalty",
        "safety_violation_penalty",
        "communication_isolation_penalty",
    ):
        assert key in info["reward_components"]

    metrics = env.get_metrics()
    for key in (
        "coverage_ratio",
        "weighted_aoi",
        "detected_targets",
        "collision_count",
        "safety_interventions",
        "connectivity_ratio",
    ):
        assert key in metrics


def test_invalid_action_is_shielded_and_records_intervention():
    env = CoverageSearchEnv(_env_config())
    env.reset(seed=8)

    _, _, _, _, _, info = env.step([999, 0, 0])

    assert info["safety_interventions"] >= 1
    assert env.get_metrics()["safety_interventions"] >= 1


def test_random_rollout_of_100_steps_runs_without_error():
    env = CoverageSearchEnv(_env_config(max_steps=100))
    env.reset(seed=21)
    rng = np.random.default_rng(21)

    for _ in range(100):
        actions = [
            int(rng.integers(0, len(env.get_avail_actions(agent_id))))
            for agent_id in range(env.num_agents)
        ]
        obs, state, reward, terminated, truncated, info = env.step(actions)
        assert len(obs) == env.num_agents
        assert np.isfinite(reward)
        assert "metrics" in info
        if terminated or truncated:
            break

    assert env.step_count <= 100
