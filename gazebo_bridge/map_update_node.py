"""Map update bridge skeleton for Gazebo validation metrics.

The pure-Python bridge updates lightweight coverage, age, and belief maps from
UAV poses. ROS 2 imports are optional so simulator tests do not depend on a
running ROS 2 installation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from envs.belief_map import (
    initialize_belief_map,
    make_circular_observation_mask,
    update_age_map,
    update_belief_map,
    update_coverage_map,
)

try:  # pragma: no cover - exercised only on machines with ROS 2 installed.
    import rclpy  # type: ignore
    from rclpy.node import Node  # type: ignore

    ROS2_AVAILABLE = True
except ImportError:  # pragma: no cover - default path in lightweight tests.
    rclpy = None
    Node = object  # type: ignore[assignment]
    ROS2_AVAILABLE = False

GridPosition = tuple[int, int]
Pose3D = tuple[float, float, float]


@dataclass(frozen=True)
class MapUpdateConfig:
    """Configuration for validation map updates from UAV poses."""

    map_shape: tuple[int, int]
    resolution: float = 1.0
    sensing_radius: float = 2.0
    belief_prior: float = 0.5
    miss_decay: float = 0.5

    def __post_init__(self) -> None:
        """Validate map update parameters."""
        if len(self.map_shape) != 2 or self.map_shape[0] <= 0 or self.map_shape[1] <= 0:
            raise ValueError("map_shape must contain positive height and width")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        if self.sensing_radius < 0:
            raise ValueError("sensing_radius must be non-negative")
        if not 0.0 <= self.belief_prior <= 1.0:
            raise ValueError("belief_prior must be in [0, 1]")
        if not 0.0 <= self.miss_decay <= 1.0:
            raise ValueError("miss_decay must be in [0, 1]")


class MapUpdateBridge:
    """Maintain validation coverage, age, and belief maps from UAV poses."""

    def __init__(
        self,
        config: MapUpdateConfig,
        *,
        valid_mask: NDArray[np.bool_] | None = None,
    ) -> None:
        self.config = config
        if valid_mask is None:
            self.valid_mask = np.ones(config.map_shape, dtype=np.bool_)
        else:
            if valid_mask.shape != config.map_shape:
                raise ValueError("valid_mask shape must match map_shape")
            self.valid_mask = valid_mask.astype(np.bool_, copy=True)
        self.coverage_map = np.zeros(config.map_shape, dtype=np.float64)
        self.age_map = np.zeros(config.map_shape, dtype=np.int64)
        self.belief_map = initialize_belief_map(
            config.map_shape,
            config.belief_prior,
            valid_mask=self.valid_mask,
        )
        self.confirmed_target_map = np.zeros(config.map_shape, dtype=np.bool_)

    def update_from_uav_poses(
        self,
        poses: Sequence[Pose3D],
        detected_target_positions: Sequence[GridPosition] | None = None,
    ) -> dict[str, NDArray[np.generic]]:
        """Update maps from current UAV poses and optional detected targets."""
        observed_mask = np.zeros(self.config.map_shape, dtype=np.bool_)
        for pose in poses:
            grid_position = self.pose_to_grid(pose)
            if not self._in_bounds(grid_position):
                continue
            observed_mask |= make_circular_observation_mask(
                shape=self.config.map_shape,
                center=grid_position,
                radius=self.config.sensing_radius / self.config.resolution,
                valid_mask=self.valid_mask,
            )

        self.coverage_map = update_coverage_map(
            self.coverage_map,
            observed_mask,
            valid_mask=self.valid_mask,
        )
        self.age_map = update_age_map(self.age_map, observed_mask, self.valid_mask)
        belief_result = update_belief_map(
            self.belief_map,
            observed_mask,
            list(detected_target_positions or []),
            valid_mask=self.valid_mask,
            confirmed_target_map=self.confirmed_target_map,
            miss_decay=self.config.miss_decay,
        )
        self.belief_map = belief_result.belief_map
        self.confirmed_target_map = belief_result.confirmed_target_map
        return self.get_maps()

    def get_maps(self) -> dict[str, NDArray[np.generic]]:
        """Return copies of the maintained validation maps."""
        return {
            "coverage_map": self.coverage_map.copy(),
            "age_map": self.age_map.copy(),
            "belief_map": self.belief_map.copy(),
            "confirmed_target_map": self.confirmed_target_map.copy(),
        }

    def pose_to_grid(self, pose: Pose3D) -> GridPosition:
        """Convert a validation pose to `(row, col)` grid coordinates."""
        row = int(round(pose[0] / self.config.resolution))
        col = int(round(pose[1] / self.config.resolution))
        return row, col

    def _in_bounds(self, position: GridPosition) -> bool:
        row, col = position
        return 0 <= row < self.config.map_shape[0] and 0 <= col < self.config.map_shape[1]


class MapUpdateNode(Node):  # type: ignore[misc, valid-type]
    """Placeholder ROS 2 node for validation map updates."""

    def __init__(self, config: MapUpdateConfig) -> None:
        if not ROS2_AVAILABLE:
            raise RuntimeError("ROS 2 is not available; use MapUpdateBridge in tests")
        super().__init__("map_update_bridge")
        self.bridge = MapUpdateBridge(config)

    def update_from_uav_poses(
        self,
        poses: Sequence[Pose3D],
        detected_target_positions: Sequence[GridPosition] | None = None,
    ) -> dict[str, NDArray[np.generic]]:
        """Placeholder callback adapter for future ROS 2 pose messages."""
        return self.bridge.update_from_uav_poses(poses, detected_target_positions)


def main() -> None:
    """Entry point placeholder for future ROS 2 execution."""
    if not ROS2_AVAILABLE:
        raise RuntimeError("ROS 2 is required to run map_update_node.py")
    rclpy.init()
    try:
        node = MapUpdateNode(MapUpdateConfig(map_shape=(100, 100)))
        rclpy.spin(node)
    finally:
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover - manual ROS 2 entry point.
    main()
