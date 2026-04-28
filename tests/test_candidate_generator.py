import numpy as np

from envs.candidate_generator import (
    CandidateGenerationConfig,
    generate_candidate_subgoals,
)


def _maps() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shape = (6, 6)
    coverage_map = np.ones(shape, dtype=np.float64)
    coverage_map[4:, 4:] = 0.0
    age_map = np.ones(shape, dtype=np.int64)
    belief_map = np.full(shape, 0.1, dtype=np.float64)
    priority_map = np.ones(shape, dtype=np.float64)
    obstacle_map = np.zeros(shape, dtype=np.bool_)
    no_fly_map = np.zeros(shape, dtype=np.bool_)

    age_map[4, 4] = 20
    belief_map[4, 4] = 0.95
    priority_map[4, 4] = 3.0
    return coverage_map, age_map, belief_map, priority_map, obstacle_map, no_fly_map


def test_returns_exactly_k_candidates_plus_special_actions():
    coverage_map, age_map, belief_map, priority_map, obstacle_map, no_fly_map = _maps()

    candidates = generate_candidate_subgoals(
        uav_position=(1, 1),
        base_position=(0, 0),
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=CandidateGenerationConfig(k_candidates=4, sensing_radius=1.0),
        seed=123,
    )

    assert len(candidates) == 6
    assert sum(candidate.action_type == "candidate" for candidate in candidates) == 4
    assert candidates[-2].action_type == "hover"
    assert candidates[-1].action_type == "return_to_base"
    assert all(candidate.position is not None for candidate in candidates)


def test_unsafe_candidates_are_excluded_from_regular_candidates():
    coverage_map, age_map, belief_map, priority_map, obstacle_map, no_fly_map = _maps()
    obstacle_map[4, 4] = True
    no_fly_map[4, 5] = True

    candidates = generate_candidate_subgoals(
        uav_position=(1, 1),
        base_position=(0, 0),
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=CandidateGenerationConfig(k_candidates=5, sensing_radius=1.0),
        seed=7,
    )

    regular_positions = {
        candidate.position
        for candidate in candidates
        if candidate.action_type == "candidate" and candidate.is_safe
    }
    assert (4, 4) not in regular_positions
    assert (4, 5) not in regular_positions
    assert all(candidate.is_safe for candidate in candidates)


def test_high_priority_age_and_belief_cell_is_preferred_by_score():
    coverage_map, age_map, belief_map, priority_map, obstacle_map, no_fly_map = _maps()

    candidates = generate_candidate_subgoals(
        uav_position=(1, 1),
        base_position=(0, 0),
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=CandidateGenerationConfig(k_candidates=4, sensing_radius=0.0),
        seed=9,
    )

    regular = [candidate for candidate in candidates if candidate.action_type == "candidate"]
    best = max(regular, key=lambda candidate: candidate.heuristic_score)

    assert best.position == (4, 4)
    assert best.expected_age_reduction == 20.0
    assert best.target_belief_score == 0.95
    assert best.priority_score == 3.0


def test_frontier_like_uncovered_boundary_cells_are_included():
    coverage_map, age_map, belief_map, priority_map, obstacle_map, no_fly_map = _maps()

    candidates = generate_candidate_subgoals(
        uav_position=(1, 1),
        base_position=(0, 0),
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=CandidateGenerationConfig(k_candidates=4, sensing_radius=1.0),
        seed=5,
    )

    regular_positions = {
        candidate.position for candidate in candidates if candidate.action_type == "candidate"
    }
    assert regular_positions & {(4, 4), (4, 5), (5, 4)}


def test_regular_candidates_are_padded_when_fewer_than_k_safe_cells_exist():
    shape = (3, 3)
    coverage_map = np.zeros(shape, dtype=np.float64)
    age_map = np.ones(shape, dtype=np.int64)
    belief_map = np.full(shape, 0.1, dtype=np.float64)
    priority_map = np.ones(shape, dtype=np.float64)
    obstacle_map = np.ones(shape, dtype=np.bool_)
    no_fly_map = np.zeros(shape, dtype=np.bool_)
    obstacle_map[0, 0] = False

    candidates = generate_candidate_subgoals(
        uav_position=(0, 0),
        base_position=(0, 0),
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=CandidateGenerationConfig(k_candidates=3, sensing_radius=0.0),
        seed=17,
    )

    regular = [candidate for candidate in candidates if candidate.action_type == "candidate"]
    assert len(regular) == 3
    assert all(candidate.position == (0, 0) for candidate in regular)
    assert all(candidate.is_safe for candidate in regular)


def test_generation_is_deterministic_with_fixed_seed():
    coverage_map, age_map, belief_map, priority_map, obstacle_map, no_fly_map = _maps()
    config = CandidateGenerationConfig(k_candidates=6, sensing_radius=1.0)

    first = generate_candidate_subgoals(
        uav_position=(1, 1),
        base_position=(0, 0),
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=config,
        seed=42,
    )
    second = generate_candidate_subgoals(
        uav_position=(1, 1),
        base_position=(0, 0),
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=config,
        seed=42,
    )

    assert [candidate.position for candidate in first] == [
        candidate.position for candidate in second
    ]
    assert [candidate.heuristic_score for candidate in first] == [
        candidate.heuristic_score for candidate in second
    ]
