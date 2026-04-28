import csv

import numpy as np

from baselines.frontier_search import FrontierSearchPolicy
from baselines.greedy_coverage import GreedyBeliefSearchPolicy, GreedyCoveragePolicy
from baselines.lawn_mower import LawnMowerPolicy
from baselines.random_policy import RandomPolicy
from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig
from scripts.run_baselines import run_baselines, run_policy_episode


def _fake_obs() -> dict[str, np.ndarray]:
    return {
        "candidate_features": np.array(
            [
                [0.1, 0.1, 0.0, 0.0, 0.1, 1.0, 0.0, 1.0, 1.0, 0.0],
                [0.2, 0.2, 5.0, 1.0, 0.2, 1.0, 1.0, 1.0, 8.0, 0.0],
                [0.3, 0.3, 1.0, 1.0, 0.9, 2.0, 1.0, 1.0, 7.0, 0.0],
                [0.4, 0.4, 3.0, 5.0, 0.3, 1.0, 2.0, 1.0, 6.0, 0.0],
            ],
            dtype=np.float64,
        ),
        "self_state": np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        "local_patch": np.zeros((6, 5, 5), dtype=np.float64),
        "neighbor_summary": np.zeros(3, dtype=np.float64),
    }


def _simple_config(max_steps: int = 20) -> CoverageSearchEnvConfig:
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=10,
            width=10,
            obstacle_count=0,
            no_fly_zone_count=0,
            num_uavs=2,
            num_targets=0,
        ),
        candidate_config=CandidateGenerationConfig(
            k_candidates=5,
            sensing_radius=1.5,
            min_uav_distance=0.0,
        ),
        max_steps=max_steps,
        sensing_radius=1.5,
        local_patch_radius=2,
        comm_radius=10.0,
        packet_loss_prob=0.0,
        initial_energy=100.0,
        energy_cost_per_step=0.0,
    )


def test_policies_select_available_actions_from_observation_features():
    obs = _fake_obs()
    avail_actions = np.array([True, True, True, False], dtype=np.bool_)

    assert GreedyCoveragePolicy().act(obs, avail_actions, agent_id=0) == 1
    assert GreedyBeliefSearchPolicy().act(obs, avail_actions, agent_id=0) == 2
    assert FrontierSearchPolicy().act(obs, avail_actions, agent_id=0) == 1
    assert LawnMowerPolicy().act(obs, avail_actions, agent_id=0) in {0, 1, 2}

    random_policy = RandomPolicy(seed=3)
    random_action = random_policy.act(obs, avail_actions, agent_id=0)
    assert avail_actions[random_action]


def test_all_baselines_run_one_episode():
    policies = (
        RandomPolicy(seed=1),
        GreedyCoveragePolicy(),
        GreedyBeliefSearchPolicy(),
        FrontierSearchPolicy(),
        LawnMowerPolicy(),
    )

    for policy in policies:
        metrics = run_policy_episode(policy, seed=1, env_config=_simple_config(max_steps=10))
        assert metrics["episode_length"] <= 10
        assert "coverage_ratio" in metrics
        assert metrics["baseline"] == policy.name


def test_greedy_coverage_beats_random_on_simple_map():
    seeds = list(range(5))
    random_scores = [
        run_policy_episode(
            RandomPolicy(seed=seed),
            seed=seed,
            env_config=_simple_config(max_steps=20),
        )["coverage_ratio"]
        for seed in seeds
    ]
    greedy_scores = [
        run_policy_episode(
            GreedyCoveragePolicy(),
            seed=seed,
            env_config=_simple_config(max_steps=20),
        )["coverage_ratio"]
        for seed in seeds
    ]

    assert float(np.mean(greedy_scores)) > float(np.mean(random_scores))


def test_run_baselines_saves_metrics_csv_files(tmp_path):
    results = run_baselines(
        seeds=[0, 1, 2, 3, 4],
        results_dir=tmp_path,
        env_config=_simple_config(max_steps=5),
    )

    assert set(results) == {
        "random",
        "greedy_coverage",
        "greedy_belief_search",
        "frontier_search",
        "lawn_mower",
    }
    for baseline_name in results:
        csv_path = tmp_path / f"{baseline_name}.csv"
        assert csv_path.exists()
        with csv_path.open(newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        assert len(rows) == 5
        assert "coverage_ratio" in rows[0]
