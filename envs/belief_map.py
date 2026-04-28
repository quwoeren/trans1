"""Coverage, age, and target-belief map updates for Phase 1 simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

GridPosition = tuple[int, int]


@dataclass(frozen=True)
class BeliefUpdateResult:
    """Updated belief values and confirmed target cells."""

    belief_map: NDArray[np.float64]
    confirmed_target_map: NDArray[np.bool_]


def make_circular_observation_mask(
    *,
    shape: tuple[int, int],
    center: GridPosition,
    radius: float,
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Return cells within a circular sensing radius around `center`.

    Positions are grid coordinates in `(row, col)` order. When `valid_mask` is
    provided, invalid cells are excluded from the returned observation mask.
    """
    if radius < 0:
        raise ValueError("radius must be non-negative")
    _validate_shape(shape)
    if not _position_in_shape(center, shape):
        raise ValueError("center must be inside shape")

    rows, cols = np.indices(shape)
    row, col = center
    distance_squared = (rows - row) ** 2 + (cols - col) ** 2
    observed = distance_squared <= radius**2

    if valid_mask is not None:
        _validate_matching_shape(valid_mask, shape, "valid_mask")
        observed &= valid_mask.astype(np.bool_)

    return observed.astype(np.bool_)


def update_coverage_map(
    coverage_map: NDArray[np.floating] | NDArray[np.integer],
    observed_mask: NDArray[np.bool_],
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Return a coverage map where observed valid cells are marked as covered."""
    _validate_matching_shape(observed_mask, coverage_map.shape, "observed_mask")
    valid_observed = _valid_observed_mask(observed_mask, valid_mask, coverage_map.shape)

    updated = coverage_map.astype(np.float64, copy=True)
    updated[valid_observed] = 1.0
    return updated


def update_age_map(
    age_map: NDArray[np.integer] | NDArray[np.floating],
    observed_mask: NDArray[np.bool_],
    valid_mask: NDArray[np.bool_],
) -> NDArray[np.int64]:
    """Return an age map after one step of aging and observation reset.

    All valid cells age by one. Observed valid cells reset to zero. Invalid
    cells, such as obstacles or no-fly cells, are kept at zero.
    """
    _validate_matching_shape(observed_mask, age_map.shape, "observed_mask")
    _validate_matching_shape(valid_mask, age_map.shape, "valid_mask")

    valid = valid_mask.astype(np.bool_)
    valid_observed = observed_mask.astype(np.bool_) & valid
    updated = np.zeros(age_map.shape, dtype=np.int64)
    updated[valid] = age_map[valid].astype(np.int64) + 1
    updated[valid_observed] = 0
    return updated


def initialize_belief_map(
    shape: tuple[int, int],
    prior: float,
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Create a belief map initialized from a scalar target prior."""
    _validate_shape(shape)
    _validate_probability(prior, "prior")

    belief_map = np.full(shape, prior, dtype=np.float64)
    if valid_mask is not None:
        _validate_matching_shape(valid_mask, shape, "valid_mask")
        belief_map[~valid_mask.astype(np.bool_)] = 0.0
    return belief_map


def update_belief_map(
    belief_map: NDArray[np.floating],
    observed_mask: NDArray[np.bool_],
    detected_target_positions: list[GridPosition] | tuple[GridPosition, ...],
    *,
    valid_mask: NDArray[np.bool_] | None = None,
    confirmed_target_map: NDArray[np.bool_] | None = None,
    miss_decay: float = 0.5,
    confirmed_value: float = 1.0,
) -> BeliefUpdateResult:
    """Return target belief after deterministic observations.

    Observed cells without detections are multiplied by `miss_decay`. Detected
    target cells are marked confirmed and assigned `confirmed_value`.
    """
    shape = belief_map.shape
    _validate_matching_shape(observed_mask, shape, "observed_mask")
    _validate_probability(miss_decay, "miss_decay")
    _validate_probability(confirmed_value, "confirmed_value")

    valid = np.ones(shape, dtype=np.bool_)
    if valid_mask is not None:
        _validate_matching_shape(valid_mask, shape, "valid_mask")
        valid = valid_mask.astype(np.bool_)

    confirmed = np.zeros(shape, dtype=np.bool_)
    if confirmed_target_map is not None:
        _validate_matching_shape(confirmed_target_map, shape, "confirmed_target_map")
        confirmed = confirmed_target_map.astype(np.bool_, copy=True)

    detected_mask = np.zeros(shape, dtype=np.bool_)
    for position in detected_target_positions:
        if not _position_in_shape(position, shape):
            raise ValueError("detected target position must be inside belief_map")
        detected_mask[position] = True

    valid_observed = observed_mask.astype(np.bool_) & valid
    valid_detected = detected_mask & valid
    miss_mask = valid_observed & ~valid_detected & ~confirmed

    updated = belief_map.astype(np.float64, copy=True)
    updated[miss_mask] *= miss_decay
    confirmed |= valid_detected
    updated[confirmed] = confirmed_value
    updated[~valid] = 0.0
    return BeliefUpdateResult(belief_map=updated, confirmed_target_map=confirmed)


def detect_targets(
    *,
    uav_positions: list[GridPosition] | tuple[GridPosition, ...],
    target_positions: list[GridPosition] | tuple[GridPosition, ...],
    sensing_radius: float,
    map_shape: tuple[int, int],
    valid_mask: NDArray[np.bool_] | None = None,
) -> list[GridPosition]:
    """Return target positions detected by any UAV within sensing radius."""
    if sensing_radius < 0:
        raise ValueError("sensing_radius must be non-negative")
    _validate_shape(map_shape)

    valid = np.ones(map_shape, dtype=np.bool_)
    if valid_mask is not None:
        _validate_matching_shape(valid_mask, map_shape, "valid_mask")
        valid = valid_mask.astype(np.bool_)

    for position in uav_positions:
        if not _position_in_shape(position, map_shape):
            raise ValueError("uav position must be inside map_shape")

    detected: list[GridPosition] = []
    radius_squared = sensing_radius**2
    for target in target_positions:
        if not _position_in_shape(target, map_shape):
            raise ValueError("target position must be inside map_shape")
        if not valid[target]:
            continue
        if any(_squared_distance(uav, target) <= radius_squared for uav in uav_positions):
            detected.append(target)
    return detected


def compute_belief_entropy(
    belief_map: NDArray[np.floating],
    valid_mask: NDArray[np.bool_] | None = None,
) -> float:
    """Compute summed Bernoulli entropy over valid belief cells."""
    belief_values = belief_map.astype(np.float64, copy=False)
    if valid_mask is not None:
        _validate_matching_shape(valid_mask, belief_map.shape, "valid_mask")
        belief_values = belief_values[valid_mask.astype(np.bool_)]

    clipped = np.clip(belief_values, 1e-12, 1.0 - 1e-12)
    entropy = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
    return float(np.sum(entropy))


def compute_weighted_aoi(
    age_map: NDArray[np.integer] | NDArray[np.floating],
    priority_map: NDArray[np.floating],
    valid_mask: NDArray[np.bool_] | None = None,
) -> float:
    """Compute weighted age of information over valid cells."""
    _validate_matching_shape(priority_map, age_map.shape, "priority_map")
    weighted = priority_map.astype(np.float64, copy=False) * age_map.astype(
        np.float64, copy=False
    )
    if valid_mask is not None:
        _validate_matching_shape(valid_mask, age_map.shape, "valid_mask")
        weighted = weighted[valid_mask.astype(np.bool_)]
    return float(np.sum(weighted))


def _valid_observed_mask(
    observed_mask: NDArray[np.bool_],
    valid_mask: NDArray[np.bool_] | None,
    shape: tuple[int, int],
) -> NDArray[np.bool_]:
    """Return observed cells filtered by an optional valid mask."""
    observed = observed_mask.astype(np.bool_)
    if valid_mask is None:
        return observed
    _validate_matching_shape(valid_mask, shape, "valid_mask")
    return observed & valid_mask.astype(np.bool_)


def _squared_distance(first: GridPosition, second: GridPosition) -> int:
    """Return squared grid distance between two positions."""
    row_delta = first[0] - second[0]
    col_delta = first[1] - second[1]
    return row_delta * row_delta + col_delta * col_delta


def _position_in_shape(position: GridPosition, shape: tuple[int, int]) -> bool:
    """Return whether a grid position lies inside a 2D shape."""
    row, col = position
    return 0 <= row < shape[0] and 0 <= col < shape[1]


def _validate_matching_shape(
    array: NDArray[np.generic],
    shape: tuple[int, int],
    name: str,
) -> None:
    """Validate that an array has the expected 2D shape."""
    if array.shape != shape:
        raise ValueError(f"{name} shape must match {shape}")


def _validate_shape(shape: tuple[int, int]) -> None:
    """Validate a positive 2D map shape."""
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("shape must contain positive height and width")


def _validate_probability(value: float, name: str) -> None:
    """Validate a probability-like scalar in [0, 1]."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
