"""Seeded 2D grid map generation for lightweight multi-UAV experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

GridPosition = tuple[int, int]
SizeRange = tuple[int, int]


@dataclass(frozen=True)
class PriorityZoneConfig:
    """Configuration for one class of rectangular priority zones."""

    name: str
    weight: float
    count: int
    size_range: SizeRange

    def __post_init__(self) -> None:
        """Validate priority zone parameters."""
        _validate_count(self.count, f"priority zone {self.name!r} count")
        _validate_size_range(self.size_range, f"priority zone {self.name!r} size_range")
        if self.weight <= 0:
            raise ValueError("priority zone weight must be positive")


@dataclass(frozen=True)
class MapGenerationConfig:
    """Configuration for seeded 2D grid map generation."""

    height: int
    width: int
    obstacle_count: int = 0
    obstacle_size_range: SizeRange = (2, 5)
    no_fly_zone_count: int = 0
    no_fly_zone_size_range: SizeRange = (2, 5)
    priority_zones: tuple[PriorityZoneConfig, ...] = field(default_factory=tuple)
    normal_priority: float = 1.0
    num_uavs: int = 1
    num_targets: int = 1
    max_placement_attempts: int = 1_000

    def __post_init__(self) -> None:
        """Validate map dimensions, entity counts, and rectangle settings."""
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive")
        _validate_count(self.obstacle_count, "obstacle_count")
        _validate_count(self.no_fly_zone_count, "no_fly_zone_count")
        _validate_count(self.num_uavs, "num_uavs")
        _validate_count(self.num_targets, "num_targets")
        _validate_size_range(self.obstacle_size_range, "obstacle_size_range")
        _validate_size_range(self.no_fly_zone_size_range, "no_fly_zone_size_range")
        if self.normal_priority <= 0:
            raise ValueError("normal_priority must be positive")
        if self.max_placement_attempts <= 0:
            raise ValueError("max_placement_attempts must be positive")

        priority_zones = tuple(self.priority_zones)
        object.__setattr__(self, "priority_zones", priority_zones)

        min_dimension = min(self.height, self.width)
        _validate_range_fits(self.obstacle_size_range, min_dimension, "obstacle_size_range")
        _validate_range_fits(
            self.no_fly_zone_size_range, min_dimension, "no_fly_zone_size_range"
        )
        for zone in priority_zones:
            _validate_range_fits(
                zone.size_range,
                min_dimension,
                f"priority zone {zone.name!r} size_range",
            )


@dataclass(frozen=True)
class GeneratedGridMap:
    """Generated map layers and initial entity positions."""

    obstacle_map: NDArray[np.bool_]
    no_fly_map: NDArray[np.bool_]
    priority_map: NDArray[np.float64]
    target_positions: list[GridPosition]
    uav_start_positions: list[GridPosition]

    def as_dict(self) -> dict[str, Any]:
        """Return the generated map in dictionary form."""
        return {
            "obstacle_map": self.obstacle_map,
            "no_fly_map": self.no_fly_map,
            "priority_map": self.priority_map,
            "target_positions": self.target_positions,
            "uav_start_positions": self.uav_start_positions,
        }


def generate_grid_map(
    config: MapGenerationConfig, seed: int | None = None
) -> GeneratedGridMap:
    """Generate a deterministic 2D grid map when `seed` is fixed.

    Obstacles, no-fly zones, and priority zones are rectangular regions. UAV
    and target positions are sampled from valid cells outside obstacles and
    no-fly zones.
    """
    rng = np.random.default_rng(seed)
    shape = (config.height, config.width)

    obstacle_map = np.zeros(shape, dtype=np.bool_)
    _place_binary_rectangles(
        layer=obstacle_map,
        count=config.obstacle_count,
        size_range=config.obstacle_size_range,
        rng=rng,
        blocked_map=None,
        max_attempts=config.max_placement_attempts,
        label="obstacle",
    )

    no_fly_map = np.zeros(shape, dtype=np.bool_)
    _place_binary_rectangles(
        layer=no_fly_map,
        count=config.no_fly_zone_count,
        size_range=config.no_fly_zone_size_range,
        rng=rng,
        blocked_map=obstacle_map,
        max_attempts=config.max_placement_attempts,
        label="no-fly zone",
    )

    priority_map = np.full(shape, config.normal_priority, dtype=np.float64)
    _place_priority_rectangles(
        priority_map=priority_map,
        priority_zones=config.priority_zones,
        rng=rng,
        blocked_map=obstacle_map | no_fly_map,
        max_attempts=config.max_placement_attempts,
    )

    uav_start_positions, target_positions = _sample_entity_positions(
        valid_map=~(obstacle_map | no_fly_map),
        num_uavs=config.num_uavs,
        num_targets=config.num_targets,
        rng=rng,
    )

    return GeneratedGridMap(
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        priority_map=priority_map,
        target_positions=target_positions,
        uav_start_positions=uav_start_positions,
    )


def _place_binary_rectangles(
    *,
    layer: NDArray[np.bool_],
    count: int,
    size_range: SizeRange,
    rng: np.random.Generator,
    blocked_map: NDArray[np.bool_] | None,
    max_attempts: int,
    label: str,
) -> None:
    """Place non-overlapping rectangles into a boolean layer."""
    for _ in range(count):
        row_slice, col_slice = _sample_free_rectangle(
            occupied_map=layer,
            size_range=size_range,
            rng=rng,
            blocked_map=blocked_map,
            max_attempts=max_attempts,
            label=label,
        )
        layer[row_slice, col_slice] = True


def _place_priority_rectangles(
    *,
    priority_map: NDArray[np.float64],
    priority_zones: tuple[PriorityZoneConfig, ...],
    rng: np.random.Generator,
    blocked_map: NDArray[np.bool_],
    max_attempts: int,
) -> None:
    """Place non-overlapping weighted priority rectangles on valid cells."""
    occupied_map = np.zeros(priority_map.shape, dtype=np.bool_)
    for zone in priority_zones:
        for _ in range(zone.count):
            row_slice, col_slice = _sample_free_rectangle(
                occupied_map=occupied_map,
                size_range=zone.size_range,
                rng=rng,
                blocked_map=blocked_map,
                max_attempts=max_attempts,
                label=f"priority zone {zone.name!r}",
            )
            priority_map[row_slice, col_slice] = zone.weight
            occupied_map[row_slice, col_slice] = True


def _sample_free_rectangle(
    *,
    occupied_map: NDArray[np.bool_],
    size_range: SizeRange,
    rng: np.random.Generator,
    blocked_map: NDArray[np.bool_] | None,
    max_attempts: int,
    label: str,
) -> tuple[slice, slice]:
    """Sample one rectangle that does not overlap occupied or blocked cells."""
    height, width = occupied_map.shape
    blocked = occupied_map if blocked_map is None else occupied_map | blocked_map

    for _ in range(max_attempts):
        rect_height = _sample_size(size_range, rng)
        rect_width = _sample_size(size_range, rng)
        top = int(rng.integers(0, height - rect_height + 1))
        left = int(rng.integers(0, width - rect_width + 1))
        row_slice = slice(top, top + rect_height)
        col_slice = slice(left, left + rect_width)

        if not blocked[row_slice, col_slice].any():
            return row_slice, col_slice

    raise ValueError(f"could not place {label} after {max_attempts} attempts")


def _sample_entity_positions(
    *,
    valid_map: NDArray[np.bool_],
    num_uavs: int,
    num_targets: int,
    rng: np.random.Generator,
) -> tuple[list[GridPosition], list[GridPosition]]:
    """Sample unique UAV and target positions from valid cells."""
    required_positions = num_uavs + num_targets
    valid_flat_indices = np.flatnonzero(valid_map.ravel())
    if valid_flat_indices.size < required_positions:
        raise ValueError("not enough valid cells for UAV and target positions")

    chosen = rng.choice(valid_flat_indices, size=required_positions, replace=False)
    width = valid_map.shape[1]
    positions = [(int(index // width), int(index % width)) for index in chosen]
    return positions[:num_uavs], positions[num_uavs:]


def _sample_size(size_range: SizeRange, rng: np.random.Generator) -> int:
    """Sample an inclusive integer size from a validated range."""
    minimum, maximum = size_range
    return int(rng.integers(minimum, maximum + 1))


def _validate_count(value: int, name: str) -> None:
    """Validate that a count is non-negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_size_range(size_range: SizeRange, name: str) -> None:
    """Validate an inclusive rectangle size range."""
    if len(size_range) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    minimum, maximum = size_range
    if minimum <= 0 or maximum <= 0:
        raise ValueError(f"{name} values must be positive")
    if minimum > maximum:
        raise ValueError(f"{name} minimum cannot exceed maximum")


def _validate_range_fits(size_range: SizeRange, limit: int, name: str) -> None:
    """Validate that a rectangle size range can fit inside the map."""
    if size_range[0] > limit:
        raise ValueError(f"{name} minimum must fit inside the map")

