"""Deterministic safety checks and action masks for grid UAV candidates."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

GridPosition = tuple[int, int]


def is_position_safe(
    position: GridPosition,
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    *,
    other_uav_positions: list[GridPosition] | tuple[GridPosition, ...] | None = None,
    min_uav_distance: float = 0.0,
    current_position: GridPosition | None = None,
    base_position: GridPosition | None = None,
    remaining_energy: float | None = None,
    energy_cost_per_cell: float = 1.0,
    enforce_return_feasibility: bool = False,
) -> bool:
    """Return whether one candidate grid position satisfies safety constraints."""
    _validate_maps(obstacle_map, no_fly_map)
    _validate_non_negative(min_uav_distance, "min_uav_distance")
    _validate_non_negative(energy_cost_per_cell, "energy_cost_per_cell")

    if not _is_in_bounds(position, obstacle_map.shape):
        return False
    if obstacle_map[position] or no_fly_map[position]:
        return False

    for other_position in other_uav_positions or ():
        if _grid_distance(position, other_position) < min_uav_distance:
            return False

    if enforce_return_feasibility and not _has_return_energy(
        position=position,
        current_position=current_position,
        base_position=base_position,
        remaining_energy=remaining_energy,
        energy_cost_per_cell=energy_cost_per_cell,
        shape=obstacle_map.shape,
    ):
        return False

    return True


def compute_safe_action_mask(
    candidate_positions: list[GridPosition] | tuple[GridPosition, ...],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    *,
    other_uav_positions: list[GridPosition] | tuple[GridPosition, ...] | None = None,
    min_uav_distance: float = 0.0,
    current_position: GridPosition | None = None,
    base_position: GridPosition | None = None,
    remaining_energy: float | None = None,
    energy_cost_per_cell: float = 1.0,
    enforce_return_feasibility: bool = False,
) -> NDArray[np.bool_]:
    """Return a boolean mask for safe candidate subgoal actions."""
    return np.array(
        [
            is_position_safe(
                position,
                obstacle_map,
                no_fly_map,
                other_uav_positions=other_uav_positions,
                min_uav_distance=min_uav_distance,
                current_position=current_position,
                base_position=base_position,
                remaining_energy=remaining_energy,
                energy_cost_per_cell=energy_cost_per_cell,
                enforce_return_feasibility=enforce_return_feasibility,
            )
            for position in candidate_positions
        ],
        dtype=np.bool_,
    )


def project_to_nearest_safe_candidate(
    *,
    selected_position: GridPosition,
    candidate_positions: list[GridPosition] | tuple[GridPosition, ...],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    other_uav_positions: list[GridPosition] | tuple[GridPosition, ...] | None = None,
    min_uav_distance: float = 0.0,
    current_position: GridPosition | None = None,
    base_position: GridPosition | None = None,
    remaining_energy: float | None = None,
    energy_cost_per_cell: float = 1.0,
    enforce_return_feasibility: bool = False,
) -> GridPosition | None:
    """Return `selected_position` if safe, otherwise nearest safe candidate."""
    if is_position_safe(
        selected_position,
        obstacle_map,
        no_fly_map,
        other_uav_positions=other_uav_positions,
        min_uav_distance=min_uav_distance,
        current_position=current_position,
        base_position=base_position,
        remaining_energy=remaining_energy,
        energy_cost_per_cell=energy_cost_per_cell,
        enforce_return_feasibility=enforce_return_feasibility,
    ):
        return selected_position

    mask = compute_safe_action_mask(
        candidate_positions,
        obstacle_map,
        no_fly_map,
        other_uav_positions=other_uav_positions,
        min_uav_distance=min_uav_distance,
        current_position=current_position,
        base_position=base_position,
        remaining_energy=remaining_energy,
        energy_cost_per_cell=energy_cost_per_cell,
        enforce_return_feasibility=enforce_return_feasibility,
    )
    safe_candidates = [
        candidate for candidate, is_safe in zip(candidate_positions, mask) if is_safe
    ]
    if not safe_candidates:
        return None

    selected = np.asarray(selected_position, dtype=np.float64)
    distances = [
        float(np.linalg.norm(np.asarray(candidate, dtype=np.float64) - selected))
        for candidate in safe_candidates
    ]
    return safe_candidates[int(np.argmin(distances))]


def count_safety_violations(
    *,
    positions: list[GridPosition] | tuple[GridPosition, ...],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    min_uav_distance: float = 0.0,
    current_positions: list[GridPosition] | tuple[GridPosition, ...] | None = None,
    base_position: GridPosition | None = None,
    remaining_energies: list[float] | tuple[float, ...] | None = None,
    energy_cost_per_cell: float = 1.0,
    enforce_return_feasibility: bool = False,
) -> dict[str, int]:
    """Count safety constraint violations for a set of candidate positions."""
    _validate_maps(obstacle_map, no_fly_map)
    _validate_non_negative(min_uav_distance, "min_uav_distance")
    _validate_non_negative(energy_cost_per_cell, "energy_cost_per_cell")

    counts = {
        "out_of_bounds": 0,
        "obstacle": 0,
        "no_fly_zone": 0,
        "uav_min_distance": 0,
        "return_infeasible": 0,
        "total": 0,
    }

    map_valid_positions: list[GridPosition] = []
    for index, position in enumerate(positions):
        if not _is_in_bounds(position, obstacle_map.shape):
            counts["out_of_bounds"] += 1
            continue

        has_map_violation = False
        if obstacle_map[position]:
            counts["obstacle"] += 1
            has_map_violation = True
        if no_fly_map[position]:
            counts["no_fly_zone"] += 1
            has_map_violation = True
        if has_map_violation:
            continue

        map_valid_positions.append(position)
        if enforce_return_feasibility and not _has_return_energy(
            position=position,
            current_position=_position_at(current_positions, index),
            base_position=base_position,
            remaining_energy=_energy_at(remaining_energies, index),
            energy_cost_per_cell=energy_cost_per_cell,
            shape=obstacle_map.shape,
        ):
            counts["return_infeasible"] += 1

    counts["uav_min_distance"] = _count_min_distance_violations(
        map_valid_positions, min_uav_distance
    )
    counts["total"] = (
        counts["out_of_bounds"]
        + counts["obstacle"]
        + counts["no_fly_zone"]
        + counts["uav_min_distance"]
        + counts["return_infeasible"]
    )
    return counts


def count_runtime_safety_events(
    *,
    positions: list[GridPosition] | tuple[GridPosition, ...],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    min_uav_distance: float = 0.0,
) -> dict[str, int]:
    """Count realized safety events after executing grid movement.

    Collisions are same-cell UAV overlaps. Near misses are distinct UAV pairs
    closer than `min_uav_distance`. Obstacle and no-fly events count each UAV
    currently occupying that class of cell.
    """
    _validate_maps(obstacle_map, no_fly_map)
    _validate_non_negative(min_uav_distance, "min_uav_distance")

    counts = {
        "collision": 0,
        "near_miss": 0,
        "no_fly_zone": 0,
        "obstacle": 0,
    }
    in_bounds_positions: list[GridPosition] = []
    for position in positions:
        if not _is_in_bounds(position, obstacle_map.shape):
            continue
        in_bounds_positions.append(position)
        if obstacle_map[position]:
            counts["obstacle"] += 1
        if no_fly_map[position]:
            counts["no_fly_zone"] += 1

    for first in range(len(in_bounds_positions)):
        for second in range(first + 1, len(in_bounds_positions)):
            distance = _grid_distance(in_bounds_positions[first], in_bounds_positions[second])
            if distance == 0.0:
                counts["collision"] += 1
            elif min_uav_distance > 0.0 and distance < min_uav_distance:
                counts["near_miss"] += 1
    return counts


def _count_min_distance_violations(
    positions: list[GridPosition],
    min_uav_distance: float,
) -> int:
    """Count unordered UAV pairs closer than the minimum distance."""
    if min_uav_distance <= 0.0:
        return 0
    violations = 0
    for first in range(len(positions)):
        for second in range(first + 1, len(positions)):
            if _grid_distance(positions[first], positions[second]) < min_uav_distance:
                violations += 1
    return violations


def _has_return_energy(
    *,
    position: GridPosition,
    current_position: GridPosition | None,
    base_position: GridPosition | None,
    remaining_energy: float | None,
    energy_cost_per_cell: float,
    shape: tuple[int, int],
) -> bool:
    """Return whether moving to `position` still leaves energy to return home."""
    if base_position is None or remaining_energy is None:
        return False
    if not _is_in_bounds(base_position, shape):
        return False
    if current_position is not None and not _is_in_bounds(current_position, shape):
        return False

    movement_distance = (
        0.0 if current_position is None else _grid_distance(current_position, position)
    )
    return_distance = _grid_distance(position, base_position)
    required_energy = (movement_distance + return_distance) * energy_cost_per_cell
    return remaining_energy >= required_energy


def _position_at(
    positions: list[GridPosition] | tuple[GridPosition, ...] | None,
    index: int,
) -> GridPosition | None:
    """Return a position by index from an optional sequence."""
    if positions is None:
        return None
    return positions[index]


def _energy_at(
    energies: list[float] | tuple[float, ...] | None,
    index: int,
) -> float | None:
    """Return an energy value by index from an optional sequence."""
    if energies is None:
        return None
    return energies[index]


def _grid_distance(first: GridPosition, second: GridPosition) -> float:
    """Return Euclidean distance between two grid positions."""
    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    return float(np.linalg.norm(first_array - second_array))


def _is_in_bounds(position: GridPosition, shape: tuple[int, int]) -> bool:
    """Return whether a grid position is inside a map shape."""
    row, col = position
    return 0 <= row < shape[0] and 0 <= col < shape[1]


def _validate_maps(
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
) -> None:
    """Validate safety maps share a 2D shape."""
    if obstacle_map.ndim != 2 or no_fly_map.ndim != 2:
        raise ValueError("obstacle_map and no_fly_map must be 2D")
    if obstacle_map.shape != no_fly_map.shape:
        raise ValueError("obstacle_map and no_fly_map must have matching shapes")


def _validate_non_negative(value: float, name: str) -> None:
    """Validate a scalar is non-negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
