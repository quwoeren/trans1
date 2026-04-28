"""Communication graph utilities for range-limited multi-UAV links."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

GridPosition = tuple[int, int]


@dataclass(frozen=True)
class CommunicationGraph:
    """Communication graph matrices and summary metrics."""

    adjacency_matrix: NDArray[np.int8]
    link_quality_matrix: NDArray[np.float64]
    connectivity_ratio: float
    num_isolated_uavs: int


def compute_pairwise_distances(
    uav_positions: list[GridPosition] | tuple[GridPosition, ...],
) -> NDArray[np.float64]:
    """Compute Euclidean pairwise distances between UAV grid positions."""
    positions = _positions_to_array(uav_positions)
    deltas = positions[:, None, :] - positions[None, :, :]
    return np.sqrt(np.sum(deltas * deltas, axis=2)).astype(np.float64)


def compute_communication_graph(
    *,
    uav_positions: list[GridPosition] | tuple[GridPosition, ...],
    comm_radius: float,
    obstacle_map: NDArray[np.bool_] | None = None,
    block_obstacles: bool = False,
    obstacle_penalty: float = 0.5,
    packet_loss_prob: float = 0.0,
    seed: int | None = None,
) -> CommunicationGraph:
    """Build an undirected UAV communication graph.

    Candidate links are created when pairwise distance is at most
    `comm_radius`. When `block_obstacles` is true, a candidate link whose grid
    line crosses an obstacle is removed. Otherwise, obstacle crossings reduce
    link quality by `obstacle_penalty` when an obstacle map is supplied.
    Packet loss is applied once per undirected candidate edge using `seed`.
    """
    if comm_radius < 0:
        raise ValueError("comm_radius must be non-negative")
    _validate_probability(packet_loss_prob, "packet_loss_prob")
    _validate_probability(obstacle_penalty, "obstacle_penalty")

    positions = _positions_to_array(uav_positions)
    num_agents = positions.shape[0]
    if num_agents == 0:
        return CommunicationGraph(
            adjacency_matrix=np.zeros((0, 0), dtype=np.int8),
            link_quality_matrix=np.zeros((0, 0), dtype=np.float64),
            connectivity_ratio=0.0,
            num_isolated_uavs=0,
        )

    if obstacle_map is not None:
        obstacle_map = obstacle_map.astype(np.bool_, copy=False)
        _validate_positions_inside_map(positions, obstacle_map.shape)

    distances = compute_pairwise_distances(uav_positions)
    adjacency = np.zeros((num_agents, num_agents), dtype=np.int8)
    link_quality = np.zeros((num_agents, num_agents), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for first in range(num_agents):
        for second in range(first + 1, num_agents):
            if distances[first, second] > comm_radius:
                continue

            quality = 1.0
            if obstacle_map is not None and _line_crosses_obstacle(
                tuple(positions[first]), tuple(positions[second]), obstacle_map
            ):
                if block_obstacles:
                    quality = 0.0
                else:
                    quality *= 1.0 - obstacle_penalty

            if quality <= 0.0:
                continue

            if rng.random() < packet_loss_prob:
                continue

            adjacency[first, second] = 1
            adjacency[second, first] = 1
            link_quality[first, second] = quality
            link_quality[second, first] = quality

    np.fill_diagonal(adjacency, 0)
    np.fill_diagonal(link_quality, 0.0)

    return CommunicationGraph(
        adjacency_matrix=adjacency,
        link_quality_matrix=link_quality,
        connectivity_ratio=_compute_connectivity_ratio(adjacency),
        num_isolated_uavs=_count_isolated_uavs(adjacency),
    )


def _positions_to_array(
    positions: list[GridPosition] | tuple[GridPosition, ...],
) -> NDArray[np.int64]:
    """Convert grid positions to a validated integer array."""
    position_array = np.asarray(positions, dtype=np.int64)
    if position_array.ndim != 2 or position_array.shape[1] != 2:
        raise ValueError("uav_positions must have shape [num_agents, 2]")
    return position_array


def _line_crosses_obstacle(
    start: GridPosition,
    end: GridPosition,
    obstacle_map: NDArray[np.bool_],
) -> bool:
    """Return whether the grid line between two cells crosses an obstacle."""
    for row, col in _line_cells(start, end):
        if (row, col) == start or (row, col) == end:
            continue
        if obstacle_map[row, col]:
            return True
    return False


def _line_cells(start: GridPosition, end: GridPosition) -> list[GridPosition]:
    """Sample grid cells along the straight line between two positions."""
    row_start, col_start = start
    row_end, col_end = end
    steps = max(abs(row_end - row_start), abs(col_end - col_start))
    if steps == 0:
        return [start]

    rows = np.linspace(row_start, row_end, steps + 1)
    cols = np.linspace(col_start, col_end, steps + 1)
    cells = np.rint(np.column_stack((rows, cols))).astype(np.int64)

    unique_cells: list[GridPosition] = []
    seen: set[GridPosition] = set()
    for row, col in cells:
        position = (int(row), int(col))
        if position in seen:
            continue
        seen.add(position)
        unique_cells.append(position)
    return unique_cells


def _compute_connectivity_ratio(adjacency: NDArray[np.int8]) -> float:
    """Compute realized undirected edges divided by possible undirected edges."""
    num_agents = adjacency.shape[0]
    possible_edges = num_agents * (num_agents - 1) / 2
    if possible_edges == 0:
        return 0.0
    actual_edges = int(np.triu(adjacency, k=1).sum())
    return float(actual_edges / possible_edges)


def _count_isolated_uavs(adjacency: NDArray[np.int8]) -> int:
    """Count UAVs with no communication edges."""
    if adjacency.size == 0:
        return 0
    return int(np.sum(adjacency.sum(axis=1) == 0))


def _validate_positions_inside_map(
    positions: NDArray[np.int64],
    shape: tuple[int, int],
) -> None:
    """Validate all UAV positions are inside the obstacle map."""
    rows = positions[:, 0]
    cols = positions[:, 1]
    inside_rows = (0 <= rows) & (rows < shape[0])
    inside_cols = (0 <= cols) & (cols < shape[1])
    if not np.all(inside_rows & inside_cols):
        raise ValueError("all UAV positions must be inside obstacle_map")


def _validate_probability(value: float, name: str) -> None:
    """Validate a probability-like scalar in [0, 1]."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
