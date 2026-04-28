"""Heuristic candidate subgoal generation for Phase 1 multi-UAV policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from envs.belief_map import make_circular_observation_mask
from envs.safety_model import is_position_safe

GridPosition = tuple[int, int]


@dataclass(frozen=True)
class CandidateGenerationConfig:
    """Configuration for deterministic candidate subgoal generation."""

    k_candidates: int
    sensing_radius: float
    min_uav_distance: float = 0.0
    coverage_weight: float = 1.0
    age_weight: float = 1.0
    belief_weight: float = 1.0
    priority_weight: float = 1.0
    distance_weight: float = 0.1
    pool_multiplier: int = 4
    remaining_energy: float | None = None
    energy_cost_per_cell: float = 1.0
    enforce_return_feasibility: bool = False

    def __post_init__(self) -> None:
        """Validate candidate generation parameters."""
        if self.k_candidates <= 0:
            raise ValueError("k_candidates must be positive")
        if self.sensing_radius < 0:
            raise ValueError("sensing_radius must be non-negative")
        if self.min_uav_distance < 0:
            raise ValueError("min_uav_distance must be non-negative")
        if self.distance_weight < 0:
            raise ValueError("distance_weight must be non-negative")
        if self.pool_multiplier <= 0:
            raise ValueError("pool_multiplier must be positive")
        if self.energy_cost_per_cell < 0:
            raise ValueError("energy_cost_per_cell must be non-negative")


@dataclass(frozen=True)
class CandidateSubgoal:
    """Feature-rich high-level subgoal candidate for later policy networks."""

    position: GridPosition
    expected_coverage_gain: float
    expected_age_reduction: float
    target_belief_score: float
    priority_score: float
    distance_cost: float
    is_safe: bool
    heuristic_score: float
    action_type: str = "candidate"


def generate_candidate_subgoals(
    *,
    uav_position: GridPosition,
    base_position: GridPosition,
    coverage_map: NDArray[np.floating],
    age_map: NDArray[np.integer] | NDArray[np.floating],
    belief_map: NDArray[np.floating],
    priority_map: NDArray[np.floating],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    config: CandidateGenerationConfig,
    other_uav_positions: list[GridPosition] | tuple[GridPosition, ...] | None = None,
    seed: int | None = None,
) -> list[CandidateSubgoal]:
    """Generate `K` safe regular candidates plus hover and return actions."""
    _validate_shapes(
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
    )
    valid_map = ~(obstacle_map.astype(np.bool_) | no_fly_map.astype(np.bool_))
    if not _is_in_bounds(uav_position, coverage_map.shape):
        raise ValueError("uav_position must be inside map")
    if not _is_in_bounds(base_position, coverage_map.shape):
        raise ValueError("base_position must be inside map")

    pool = _build_candidate_pool(
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        valid_map=valid_map,
        k_candidates=config.k_candidates,
        pool_multiplier=config.pool_multiplier,
        seed=seed,
    )
    scored_candidates = [
        _score_candidate(
            position=position,
            uav_position=uav_position,
            coverage_map=coverage_map,
            age_map=age_map,
            belief_map=belief_map,
            priority_map=priority_map,
            valid_map=valid_map,
            config=config,
            action_type="candidate",
            is_safe=True,
        )
        for position in pool
        if is_position_safe(
            position,
            obstacle_map,
            no_fly_map,
            other_uav_positions=other_uav_positions,
            min_uav_distance=config.min_uav_distance,
            current_position=uav_position,
            base_position=base_position,
            remaining_energy=config.remaining_energy,
            energy_cost_per_cell=config.energy_cost_per_cell,
            enforce_return_feasibility=config.enforce_return_feasibility,
        )
    ]

    tie_breakers = _make_tie_breakers(scored_candidates, seed)
    regular_candidates = sorted(
        scored_candidates,
        key=lambda candidate: (
            -candidate.heuristic_score,
            tie_breakers[candidate.position],
            candidate.position[0],
            candidate.position[1],
        ),
    )[: config.k_candidates]
    regular_candidates = _pad_regular_candidates(
        regular_candidates=regular_candidates,
        uav_position=uav_position,
        base_position=base_position,
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        valid_map=valid_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=config,
        other_uav_positions=other_uav_positions,
    )

    hover = _make_special_candidate(
        position=uav_position,
        uav_position=uav_position,
        base_position=base_position,
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        valid_map=valid_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=config,
        other_uav_positions=other_uav_positions,
        action_type="hover",
    )
    return_to_base = _make_special_candidate(
        position=base_position,
        uav_position=uav_position,
        base_position=base_position,
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        valid_map=valid_map,
        obstacle_map=obstacle_map,
        no_fly_map=no_fly_map,
        config=config,
        other_uav_positions=other_uav_positions,
        action_type="return_to_base",
    )
    return regular_candidates + [hover, return_to_base]


def _build_candidate_pool(
    *,
    coverage_map: NDArray[np.floating],
    age_map: NDArray[np.integer] | NDArray[np.floating],
    belief_map: NDArray[np.floating],
    priority_map: NDArray[np.floating],
    valid_map: NDArray[np.bool_],
    k_candidates: int,
    pool_multiplier: int,
    seed: int | None,
) -> list[GridPosition]:
    """Build a deterministic candidate pool from coverage, age, belief, priority."""
    pool_size = max(k_candidates * pool_multiplier, k_candidates)
    pool: list[GridPosition] = []
    seen: set[GridPosition] = set()

    sources = (
        _frontier_positions(coverage_map, valid_map),
        _top_positions(age_map.astype(np.float64), valid_map, pool_size),
        _top_positions(belief_map.astype(np.float64), valid_map, pool_size),
        _top_positions(priority_map.astype(np.float64), valid_map, pool_size),
        _top_positions(_combined_raw_score(age_map, belief_map, priority_map), valid_map, pool_size),
    )

    for source in sources:
        for position in source:
            if position not in seen:
                seen.add(position)
                pool.append(position)

    if seed is None:
        return pool

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    return [pool[int(index)] for index in order]


def _frontier_positions(
    coverage_map: NDArray[np.floating],
    valid_map: NDArray[np.bool_],
) -> list[GridPosition]:
    """Return uncovered valid cells adjacent to covered valid cells."""
    uncovered = (coverage_map < 1.0) & valid_map
    covered = (coverage_map >= 1.0) & valid_map
    frontiers: list[GridPosition] = []
    for row, col in zip(*np.where(uncovered)):
        position = (int(row), int(col))
        if any(covered[neighbor] for neighbor in _neighbors4(position, coverage_map.shape)):
            frontiers.append(position)
    return frontiers


def _top_positions(
    score_map: NDArray[np.float64],
    valid_map: NDArray[np.bool_],
    limit: int,
) -> list[GridPosition]:
    """Return top scoring valid grid positions with stable row-major ties."""
    masked_scores = np.where(valid_map, score_map, -np.inf)
    flat_order = np.argsort(-masked_scores.ravel(), kind="stable")
    positions: list[GridPosition] = []
    for flat_index in flat_order:
        row, col = np.unravel_index(int(flat_index), score_map.shape)
        if not np.isfinite(masked_scores[row, col]):
            continue
        positions.append((int(row), int(col)))
        if len(positions) >= limit:
            break
    return positions


def _score_candidate(
    *,
    position: GridPosition,
    uav_position: GridPosition,
    coverage_map: NDArray[np.floating],
    age_map: NDArray[np.integer] | NDArray[np.floating],
    belief_map: NDArray[np.floating],
    priority_map: NDArray[np.floating],
    valid_map: NDArray[np.bool_],
    config: CandidateGenerationConfig,
    action_type: str,
    is_safe: bool,
) -> CandidateSubgoal:
    """Compute candidate features and weighted heuristic score."""
    observed = make_circular_observation_mask(
        shape=coverage_map.shape,
        center=position,
        radius=config.sensing_radius,
        valid_mask=valid_map,
    )
    expected_coverage_gain = float(np.sum((coverage_map < 1.0) & observed))
    expected_age_reduction = float(np.sum(age_map.astype(np.float64)[observed]))
    target_belief_score = float(np.sum(belief_map.astype(np.float64)[observed]))
    priority_score = float(np.sum(priority_map.astype(np.float64)[observed]))
    distance_cost = _grid_distance(uav_position, position)
    heuristic_score = (
        config.coverage_weight * expected_coverage_gain
        + config.age_weight * expected_age_reduction
        + config.belief_weight * target_belief_score
        + config.priority_weight * priority_score
        - config.distance_weight * distance_cost
    )
    return CandidateSubgoal(
        position=position,
        expected_coverage_gain=expected_coverage_gain,
        expected_age_reduction=expected_age_reduction,
        target_belief_score=target_belief_score,
        priority_score=priority_score,
        distance_cost=distance_cost,
        is_safe=is_safe,
        heuristic_score=float(heuristic_score),
        action_type=action_type,
    )


def _pad_regular_candidates(
    *,
    regular_candidates: list[CandidateSubgoal],
    uav_position: GridPosition,
    base_position: GridPosition,
    coverage_map: NDArray[np.floating],
    age_map: NDArray[np.integer] | NDArray[np.floating],
    belief_map: NDArray[np.floating],
    priority_map: NDArray[np.floating],
    valid_map: NDArray[np.bool_],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    config: CandidateGenerationConfig,
    other_uav_positions: list[GridPosition] | tuple[GridPosition, ...] | None,
) -> list[CandidateSubgoal]:
    """Pad regular candidates to exactly K using hover or base fallback cells."""
    if len(regular_candidates) >= config.k_candidates:
        return regular_candidates

    fallback_positions = [uav_position, base_position]
    fallback_positions.extend(_top_positions(valid_map.astype(np.float64), valid_map, valid_map.size))
    padded = list(regular_candidates)
    for position in fallback_positions:
        if len(padded) >= config.k_candidates:
            break
        safe = is_position_safe(
            position,
            obstacle_map,
            no_fly_map,
            other_uav_positions=other_uav_positions,
            min_uav_distance=config.min_uav_distance,
            current_position=uav_position,
            base_position=base_position,
            remaining_energy=config.remaining_energy,
            energy_cost_per_cell=config.energy_cost_per_cell,
            enforce_return_feasibility=config.enforce_return_feasibility,
        )
        if not safe:
            continue
        padded.append(
            _score_candidate(
                position=position,
                uav_position=uav_position,
                coverage_map=coverage_map,
                age_map=age_map,
                belief_map=belief_map,
                priority_map=priority_map,
                valid_map=valid_map,
                config=config,
                action_type="candidate",
                is_safe=True,
            )
        )
    return padded


def _make_special_candidate(
    *,
    position: GridPosition,
    uav_position: GridPosition,
    base_position: GridPosition,
    coverage_map: NDArray[np.floating],
    age_map: NDArray[np.integer] | NDArray[np.floating],
    belief_map: NDArray[np.floating],
    priority_map: NDArray[np.floating],
    valid_map: NDArray[np.bool_],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
    config: CandidateGenerationConfig,
    other_uav_positions: list[GridPosition] | tuple[GridPosition, ...] | None,
    action_type: str,
) -> CandidateSubgoal:
    """Create hover or return-to-base candidate with the same feature schema."""
    safe = is_position_safe(
        position,
        obstacle_map,
        no_fly_map,
        other_uav_positions=other_uav_positions,
        min_uav_distance=config.min_uav_distance,
        current_position=uav_position,
        base_position=base_position,
        remaining_energy=config.remaining_energy,
        energy_cost_per_cell=config.energy_cost_per_cell,
        enforce_return_feasibility=config.enforce_return_feasibility,
    )
    return _score_candidate(
        position=position,
        uav_position=uav_position,
        coverage_map=coverage_map,
        age_map=age_map,
        belief_map=belief_map,
        priority_map=priority_map,
        valid_map=valid_map,
        config=config,
        action_type=action_type,
        is_safe=safe,
    )


def _make_tie_breakers(
    candidates: list[CandidateSubgoal],
    seed: int | None,
) -> dict[GridPosition, int]:
    """Return deterministic tie-break order for candidate positions."""
    positions = [candidate.position for candidate in candidates]
    if seed is None:
        return {position: index for index, position in enumerate(positions)}

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(positions))
    tie_breakers: dict[GridPosition, int] = {}
    for rank, candidate_index in enumerate(order):
        tie_breakers[positions[int(candidate_index)]] = rank
    return tie_breakers


def _combined_raw_score(
    age_map: NDArray[np.integer] | NDArray[np.floating],
    belief_map: NDArray[np.floating],
    priority_map: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return an unweighted raw map score for fallback pool construction."""
    return (
        age_map.astype(np.float64)
        + belief_map.astype(np.float64)
        + priority_map.astype(np.float64)
    )


def _neighbors4(position: GridPosition, shape: tuple[int, int]) -> list[GridPosition]:
    """Return valid four-connected neighbors for a grid position."""
    row, col = position
    candidates = ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
    return [candidate for candidate in candidates if _is_in_bounds(candidate, shape)]


def _grid_distance(first: GridPosition, second: GridPosition) -> float:
    """Return Euclidean distance between two grid positions."""
    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    return float(np.linalg.norm(first_array - second_array))


def _is_in_bounds(position: GridPosition, shape: tuple[int, int]) -> bool:
    """Return whether a grid position is inside a map shape."""
    row, col = position
    return 0 <= row < shape[0] and 0 <= col < shape[1]


def _validate_shapes(
    *,
    coverage_map: NDArray[np.floating],
    age_map: NDArray[np.integer] | NDArray[np.floating],
    belief_map: NDArray[np.floating],
    priority_map: NDArray[np.floating],
    obstacle_map: NDArray[np.bool_],
    no_fly_map: NDArray[np.bool_],
) -> None:
    """Validate all map layers are 2D and share the same shape."""
    shape = coverage_map.shape
    if len(shape) != 2:
        raise ValueError("coverage_map must be 2D")
    for name, layer in (
        ("age_map", age_map),
        ("belief_map", belief_map),
        ("priority_map", priority_map),
        ("obstacle_map", obstacle_map),
        ("no_fly_map", no_fly_map),
    ):
        if layer.shape != shape:
            raise ValueError(f"{name} shape must match coverage_map")
