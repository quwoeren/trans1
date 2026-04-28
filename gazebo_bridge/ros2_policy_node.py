"""ROS 2 policy bridge skeleton for Gazebo/PX4 validation.

This module defines the intended high-level interface without requiring ROS 2 at
import time. The pure-Python bridge can be exercised in unit tests, while the
ROS node class remains a placeholder for later validation work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

try:  # pragma: no cover - exercised only on machines with ROS 2 installed.
    import rclpy  # type: ignore
    from rclpy.node import Node  # type: ignore

    ROS2_AVAILABLE = True
except ImportError:  # pragma: no cover - default path in lightweight tests.
    rclpy = None
    Node = object  # type: ignore[assignment]
    ROS2_AVAILABLE = False

Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class UAVState:
    """Minimal UAV state consumed by the high-level validation policy."""

    agent_id: int
    position: Vector3
    velocity: Vector3 = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    battery: float = 1.0


@dataclass(frozen=True)
class WaypointCommand:
    """High-level waypoint or subgoal command emitted by the policy bridge."""

    agent_id: int
    position: Vector3
    yaw: float | None = None


@dataclass(frozen=True)
class PolicyBridgeConfig:
    """Configuration for the validation policy bridge."""

    num_agents: int
    update_rate_hz: float = 2.0
    policy_checkpoint: str | None = None
    default_altitude: float = 5.0

    def __post_init__(self) -> None:
        """Validate bridge configuration."""
        if self.num_agents <= 0:
            raise ValueError("num_agents must be positive")
        if self.update_rate_hz <= 0:
            raise ValueError("update_rate_hz must be positive")
        if self.default_altitude <= 0:
            raise ValueError("default_altitude must be positive")


class HighLevelPolicyBridge:
    """Pure-Python adapter between UAV states and high-level waypoint commands.

    Later Gazebo validation should replace the hover fallback in
    `compute_subgoals` with a trained MAPPO or HGS-MARL policy call. The class
    deliberately avoids ROS 2 message types so it can be tested without a
    running middleware installation.
    """

    def __init__(self, config: PolicyBridgeConfig) -> None:
        self.config = config
        self.policy: object | None = None
        self._latest_states: dict[int, UAVState] = {}
        if config.policy_checkpoint is not None:
            self.load_policy(config.policy_checkpoint)

    def load_policy(self, checkpoint_path: str) -> None:
        """Record the intended checkpoint path for a future trained policy load."""
        self.policy = {"checkpoint_path": checkpoint_path}

    def receive_uav_states(self, states: Iterable[UAVState]) -> None:
        """Store the latest UAV states received from odometry or state topics."""
        latest: dict[int, UAVState] = {}
        for state in states:
            if not 0 <= state.agent_id < self.config.num_agents:
                raise ValueError("agent_id outside configured range")
            latest[state.agent_id] = state
        self._latest_states.update(latest)

    def compute_subgoals(self) -> list[WaypointCommand]:
        """Return placeholder subgoals for all known UAVs.

        The skeleton emits hover commands at each current UAV position. Missing
        UAV states receive a deterministic default hold point at the configured
        altitude.
        """
        commands: list[WaypointCommand] = []
        for agent_id in range(self.config.num_agents):
            state = self._latest_states.get(agent_id)
            if state is None:
                position = (0.0, 0.0, self.config.default_altitude)
                yaw = None
            else:
                position = state.position
                yaw = state.yaw
            commands.append(WaypointCommand(agent_id=agent_id, position=position, yaw=yaw))
        return commands

    def build_waypoint_commands(
        self,
        subgoals: Iterable[WaypointCommand],
    ) -> list[dict[str, object]]:
        """Convert waypoint dataclasses into serializable command dictionaries."""
        return [
            {"agent_id": command.agent_id, "position": command.position, "yaw": command.yaw}
            for command in subgoals
        ]


class ROS2PolicyNode(Node):  # type: ignore[misc, valid-type]
    """Placeholder ROS 2 node for policy inference in validation runs."""

    def __init__(self, config: PolicyBridgeConfig) -> None:
        if not ROS2_AVAILABLE:
            raise RuntimeError("ROS 2 is not available; use HighLevelPolicyBridge in tests")
        super().__init__("hgs_marl_policy_bridge")
        self.bridge = HighLevelPolicyBridge(config)

    def receive_uav_states(self, states: Iterable[UAVState]) -> None:
        """Placeholder callback adapter for future ROS 2 UAV state messages."""
        self.bridge.receive_uav_states(states)

    def publish_waypoint_commands(self) -> list[dict[str, object]]:
        """Placeholder publisher adapter for future waypoint command topics."""
        return self.bridge.build_waypoint_commands(self.bridge.compute_subgoals())


def main() -> None:
    """Entry point placeholder for future ROS 2 execution."""
    if not ROS2_AVAILABLE:
        raise RuntimeError("ROS 2 is required to run ros2_policy_node.py")
    rclpy.init()
    try:
        node = ROS2PolicyNode(PolicyBridgeConfig(num_agents=1))
        rclpy.spin(node)
    finally:
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover - manual ROS 2 entry point.
    main()

