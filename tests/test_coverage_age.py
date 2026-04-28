import numpy as np

from envs.belief_map import (
    compute_weighted_aoi,
    make_circular_observation_mask,
    update_age_map,
    update_coverage_map,
)


def test_observed_cells_reset_age_to_zero():
    age_map = np.full((5, 5), 4, dtype=np.int64)
    obstacle_map = np.zeros((5, 5), dtype=np.bool_)
    obstacle_map[0, 0] = True
    valid_map = ~obstacle_map
    observed_mask = make_circular_observation_mask(
        shape=age_map.shape,
        center=(2, 2),
        radius=1.0,
        valid_mask=valid_map,
    )

    updated = update_age_map(age_map, observed_mask, valid_map)

    assert np.all(updated[observed_mask] == 0)
    assert updated[0, 0] == 0


def test_unobserved_valid_cells_age_increases():
    age_map = np.zeros((4, 4), dtype=np.int64)
    valid_map = np.ones((4, 4), dtype=np.bool_)
    observed_mask = make_circular_observation_mask(
        shape=age_map.shape,
        center=(0, 0),
        radius=0.0,
        valid_mask=valid_map,
    )

    updated = update_age_map(age_map, observed_mask, valid_map)

    assert updated[0, 0] == 0
    assert updated[3, 3] == 1
    assert np.all(updated[~observed_mask] == 1)


def test_coverage_increases_after_observation():
    coverage_map = np.zeros((5, 5), dtype=np.float64)
    valid_map = np.ones((5, 5), dtype=np.bool_)
    observed_mask = make_circular_observation_mask(
        shape=coverage_map.shape,
        center=(2, 2),
        radius=1.5,
        valid_mask=valid_map,
    )

    updated = update_coverage_map(coverage_map, observed_mask, valid_map)

    assert updated.sum() == observed_mask.sum()
    assert updated.sum() > coverage_map.sum()
    assert np.all(updated[observed_mask] == 1.0)


def test_weighted_aoi_decreases_after_observing_high_priority_cells():
    age_map = np.zeros((3, 3), dtype=np.int64)
    age_map[1, 1] = 10
    priority_map = np.ones((3, 3), dtype=np.float64)
    priority_map[1, 1] = 3.0
    valid_map = np.ones((3, 3), dtype=np.bool_)
    observed_mask = make_circular_observation_mask(
        shape=age_map.shape,
        center=(1, 1),
        radius=0.0,
        valid_mask=valid_map,
    )

    before = compute_weighted_aoi(age_map, priority_map, valid_map)
    updated_age = update_age_map(age_map, observed_mask, valid_map)
    after = compute_weighted_aoi(updated_age, priority_map, valid_map)

    assert before == 30.0
    assert after == 8.0
    assert after < before
