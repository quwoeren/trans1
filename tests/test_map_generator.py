import numpy as np

from envs.map_generator import (
    MapGenerationConfig,
    PriorityZoneConfig,
    generate_grid_map,
)


def _basic_config() -> MapGenerationConfig:
    return MapGenerationConfig(
        height=24,
        width=32,
        obstacle_count=5,
        obstacle_size_range=(2, 5),
        no_fly_zone_count=3,
        no_fly_zone_size_range=(2, 4),
        priority_zones=(
            PriorityZoneConfig(name="high", weight=2.0, count=2, size_range=(3, 5)),
            PriorityZoneConfig(
                name="critical", weight=3.0, count=1, size_range=(2, 3)
            ),
        ),
        num_uavs=4,
        num_targets=3,
    )


def test_generation_is_deterministic_for_fixed_seed():
    config = _basic_config()

    first = generate_grid_map(config, seed=123)
    second = generate_grid_map(config, seed=123)

    np.testing.assert_array_equal(first.obstacle_map, second.obstacle_map)
    np.testing.assert_array_equal(first.no_fly_map, second.no_fly_map)
    np.testing.assert_array_equal(first.priority_map, second.priority_map)
    assert first.uav_start_positions == second.uav_start_positions
    assert first.target_positions == second.target_positions


def test_uav_and_target_positions_avoid_obstacles_and_no_fly_zones():
    generated = generate_grid_map(_basic_config(), seed=7)
    occupied = generated.obstacle_map | generated.no_fly_map

    for row, col in generated.uav_start_positions + generated.target_positions:
        assert not occupied[row, col]

    all_positions = generated.uav_start_positions + generated.target_positions
    assert len(all_positions) == len(set(all_positions))


def test_priority_map_uses_expected_weights():
    config = MapGenerationConfig(
        height=20,
        width=20,
        obstacle_count=0,
        no_fly_zone_count=0,
        priority_zones=(
            PriorityZoneConfig(name="high", weight=2.0, count=1, size_range=(3, 3)),
            PriorityZoneConfig(
                name="critical", weight=3.0, count=1, size_range=(3, 3)
            ),
        ),
        num_uavs=1,
        num_targets=1,
    )

    generated = generate_grid_map(config, seed=11)

    assert generated.priority_map.shape == (20, 20)
    assert set(np.unique(generated.priority_map)) == {1.0, 2.0, 3.0}


def test_generated_maps_have_configured_shape_and_counts():
    config = _basic_config()

    generated = generate_grid_map(config, seed=19)

    assert generated.obstacle_map.shape == (config.height, config.width)
    assert generated.no_fly_map.shape == (config.height, config.width)
    assert generated.priority_map.shape == (config.height, config.width)
    assert len(generated.uav_start_positions) == config.num_uavs
    assert len(generated.target_positions) == config.num_targets
