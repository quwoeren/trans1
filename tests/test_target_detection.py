import numpy as np

from envs.belief_map import (
    compute_belief_entropy,
    detect_targets,
    initialize_belief_map,
    make_circular_observation_mask,
    update_belief_map,
)


def test_target_detection_finds_target_inside_sensing_radius():
    detected = detect_targets(
        uav_positions=[(2, 2)],
        target_positions=[(3, 2), (6, 6)],
        sensing_radius=1.0,
        map_shape=(7, 7),
    )

    assert detected == [(3, 2)]


def test_observed_cells_without_target_decrease_belief():
    belief_map = initialize_belief_map((5, 5), prior=0.6)
    observed_mask = make_circular_observation_mask(
        shape=belief_map.shape,
        center=(2, 2),
        radius=1.0,
    )

    result = update_belief_map(
        belief_map,
        observed_mask,
        detected_target_positions=[],
        miss_decay=0.5,
    )

    assert np.all(result.belief_map[observed_mask] == 0.3)
    assert result.belief_map[0, 0] == 0.6
    assert not result.confirmed_target_map.any()


def test_detected_target_cell_is_confirmed_and_keeps_high_belief():
    belief_map = initialize_belief_map((5, 5), prior=0.2)
    observed_mask = make_circular_observation_mask(
        shape=belief_map.shape,
        center=(2, 2),
        radius=1.5,
    )

    result = update_belief_map(
        belief_map,
        observed_mask,
        detected_target_positions=[(2, 3)],
        miss_decay=0.25,
    )

    assert result.confirmed_target_map[2, 3]
    assert result.belief_map[2, 3] == 1.0
    assert result.belief_map[2, 2] == 0.05


def test_belief_entropy_is_higher_for_uncertain_cells():
    uncertain = np.full((2, 2), 0.5, dtype=np.float64)
    certain = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)

    assert compute_belief_entropy(uncertain) > compute_belief_entropy(certain)
