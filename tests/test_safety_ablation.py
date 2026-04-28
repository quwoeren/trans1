import csv

from envs.candidate_generator import CandidateGenerationConfig, CandidateSubgoal
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig
from scripts.evaluate import evaluate_variants


def _env_config(
    *,
    safety_shield_enabled: bool,
    max_steps: int = 4,
    min_uav_distance: float = 1.0,
) -> CoverageSearchEnvConfig:
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=6,
            width=6,
            obstacle_count=0,
            no_fly_zone_count=0,
            num_uavs=2,
            num_targets=1,
        ),
        candidate_config=CandidateGenerationConfig(
            k_candidates=3,
            sensing_radius=1.0,
            min_uav_distance=min_uav_distance,
        ),
        max_steps=max_steps,
        sensing_radius=1.0,
        local_patch_radius=1,
        comm_radius=6.0,
        packet_loss_prob=0.0,
        initial_energy=20.0,
        energy_cost_per_step=0.0,
        safety_shield_enabled=safety_shield_enabled,
    )


def _candidate(position: tuple[int, int], *, is_safe: bool) -> CandidateSubgoal:
    return CandidateSubgoal(
        position=position,
        expected_coverage_gain=0.0,
        expected_age_reduction=0.0,
        target_belief_score=0.0,
        priority_score=1.0,
        distance_cost=0.0,
        is_safe=is_safe,
        heuristic_score=0.0,
    )


def _inject_no_fly_candidate(env: CoverageSearchEnv) -> tuple[tuple[int, int], tuple[int, int]]:
    start = env.uav_positions[0]
    height, width = env._map.no_fly_map.shape
    occupied = set(env.uav_positions)
    neighbors = (
        (start[0], start[1] + 1),
        (start[0] + 1, start[1]),
        (start[0], start[1] - 1),
        (start[0] - 1, start[1]),
    )
    no_fly = next(
        position
        for position in neighbors
        if 0 <= position[0] < height
        and 0 <= position[1] < width
        and position not in occupied
    )
    env._map.no_fly_map[:] = False
    env._map.no_fly_map[no_fly] = True
    env.valid_map = ~(env._map.obstacle_map | env._map.no_fly_map)
    env._candidate_sets[0] = [
        _candidate(no_fly, is_safe=False),
        _candidate(start, is_safe=True),
    ]
    env._candidate_sets[1] = [_candidate(env.uav_positions[1], is_safe=True)]
    return start, no_fly


def test_safety_shield_replaces_no_fly_action_and_records_intervention():
    env = CoverageSearchEnv(_env_config(safety_shield_enabled=True))
    env.reset(seed=10)
    _, no_fly = _inject_no_fly_candidate(env)

    _, _, _, _, _, info = env.step([0, 0])

    assert env.uav_positions[0] != no_fly
    assert info["safety_interventions"] == 1
    metrics = env.get_metrics()
    assert metrics["safety_interventions"] == 1
    assert metrics["no_fly_violation_count"] == 0


def test_disabled_safety_shield_executes_no_fly_action_and_counts_violation():
    env = CoverageSearchEnv(_env_config(safety_shield_enabled=False))
    env.reset(seed=10)
    _, no_fly = _inject_no_fly_candidate(env)

    _, _, _, _, _, info = env.step([0, 0])

    assert env.uav_positions[0] == no_fly
    assert info["safety_interventions"] == 0
    assert info["reward_components"]["safety_violation_penalty"] < 0.0
    metrics = env.get_metrics()
    assert metrics["safety_interventions"] == 0
    assert metrics["no_fly_violation_count"] == 1


def test_disabled_safety_shield_counts_near_misses():
    env = CoverageSearchEnv(
        _env_config(safety_shield_enabled=False, min_uav_distance=2.0)
    )
    env.reset(seed=11)
    env.uav_positions = [(2, 2), (2, 4)]
    env.base_positions = list(env.uav_positions)
    env.current_subgoals = list(env.uav_positions)
    env._candidate_sets[0] = [
        _candidate((2, 4), is_safe=False),
        _candidate((2, 2), is_safe=True),
    ]
    env._candidate_sets[1] = [_candidate((2, 4), is_safe=True)]

    env.step([0, 0])

    metrics = env.get_metrics()
    assert env.uav_positions[0] == (2, 3)
    assert metrics["near_miss_count"] == 1
    assert metrics["collision_count"] == 0


def test_evaluate_variants_compare_mappo_and_hgs_safety_modes(tmp_path):
    rows = evaluate_variants(
        variants=("mappo", "mappo_safety", "hgs_marl", "hgs_marl_no_safety"),
        episodes=1,
        seed=0,
        metrics_path=tmp_path / "ablation.csv",
        hidden_dim=16,
    )

    assert {row["variant"] for row in rows} == {
        "mappo",
        "mappo_safety",
        "hgs_marl",
        "hgs_marl_no_safety",
    }
    with (tmp_path / "ablation.csv").open(newline="") as csv_file:
        saved_rows = list(csv.DictReader(csv_file))
    for key in (
        "collision_count",
        "no_fly_violation_count",
        "near_miss_count",
        "safety_interventions",
        "mission_success",
    ):
        assert key in saved_rows[0]
