import numpy as np

from envs.safety_model import (
    compute_safe_action_mask,
    count_safety_violations,
    is_position_safe,
    project_to_nearest_safe_candidate,
)


def _safety_maps() -> tuple[np.ndarray, np.ndarray]:
    obstacle_map = np.zeros((5, 5), dtype=np.bool_)
    no_fly_map = np.zeros((5, 5), dtype=np.bool_)
    obstacle_map[1, 1] = True
    no_fly_map[2, 2] = True
    return obstacle_map, no_fly_map


def test_obstacle_no_fly_and_out_of_bound_actions_are_masked():
    obstacle_map, no_fly_map = _safety_maps()
    candidates = [(0, 0), (1, 1), (2, 2), (-1, 0), (5, 0)]

    mask = compute_safe_action_mask(candidates, obstacle_map, no_fly_map)

    np.testing.assert_array_equal(
        mask,
        np.array([True, False, False, False, False], dtype=np.bool_),
    )
    assert is_position_safe((0, 0), obstacle_map, no_fly_map)
    assert not is_position_safe((1, 1), obstacle_map, no_fly_map)
    assert not is_position_safe((2, 2), obstacle_map, no_fly_map)
    assert not is_position_safe((5, 0), obstacle_map, no_fly_map)


def test_uav_minimum_distance_is_enforced():
    obstacle_map, no_fly_map = _safety_maps()
    candidates = [(2, 3), (2, 4)]

    mask = compute_safe_action_mask(
        candidates,
        obstacle_map,
        no_fly_map,
        other_uav_positions=[(2, 2)],
        min_uav_distance=2.0,
    )

    np.testing.assert_array_equal(mask, np.array([False, True], dtype=np.bool_))


def test_low_energy_return_feasibility_masks_actions():
    obstacle_map, no_fly_map = _safety_maps()
    candidates = [(0, 2), (0, 3)]

    mask = compute_safe_action_mask(
        candidates,
        obstacle_map,
        no_fly_map,
        current_position=(0, 0),
        base_position=(0, 0),
        remaining_energy=5.0,
        energy_cost_per_cell=1.0,
        enforce_return_feasibility=True,
    )

    np.testing.assert_array_equal(mask, np.array([True, False], dtype=np.bool_))


def test_nearest_safe_fallback_candidate_is_returned_when_action_is_unsafe():
    obstacle_map, no_fly_map = _safety_maps()
    candidates = [(1, 1), (0, 0), (4, 4)]

    fallback = project_to_nearest_safe_candidate(
        selected_position=(1, 1),
        candidate_positions=candidates,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
    )

    assert fallback == (0, 0)


def test_count_safety_violations_reports_each_constraint():
    obstacle_map, no_fly_map = _safety_maps()

    counts = count_safety_violations(
        positions=[(-1, 0), (1, 1), (2, 2), (0, 0), (0, 1)],
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        min_uav_distance=2.0,
    )

    assert counts["out_of_bounds"] == 1
    assert counts["obstacle"] == 1
    assert counts["no_fly_zone"] == 1
    assert counts["uav_min_distance"] == 1
    assert counts["total"] == 4
