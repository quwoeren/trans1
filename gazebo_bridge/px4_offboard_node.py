"""PX4 offboard bridge skeleton for validation runs.

The placeholder bridge records intended setpoint commands without importing PX4
or ROS 2 message packages. Future validation work can replace these methods
with real publishers while keeping the same high-level interface.
"""

from __future__ import annotations

from dataclasses import dataclass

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
class PX4Setpoint:
    """Placeholder PX4 setpoint command."""

    agent_id: int
    position: Vector3
    yaw: float | None = None
    setpoint_type: str = "position"


@dataclass(frozen=True)
class OffboardCommandResult:
    """Result returned by placeholder offboard command methods."""

    agent_id: int
    command: str
    accepted: bool
    message: str


class PX4OffboardBridge:
    """Pure-Python placeholder for PX4 offboard setpoint output."""

    def __init__(self) -> None:
        self.sent_commands: list[PX4Setpoint] = []
        self.mode_commands: list[OffboardCommandResult] = []

    def send_position_setpoint(
        self,
        *,
        agent_id: int,
        position: Vector3,
        yaw: float | None = None,
    ) -> OffboardCommandResult:
        """Record an intended PX4 position setpoint."""
        self.sent_commands.append(
            PX4Setpoint(agent_id=agent_id, position=position, yaw=yaw, setpoint_type="position")
        )
        return self._accepted(agent_id, "position_setpoint")

    def send_trajectory_setpoint(
        self,
        *,
        agent_id: int,
        position: Vector3,
        yaw: float | None = None,
    ) -> OffboardCommandResult:
        """Record an intended PX4 trajectory setpoint."""
        self.sent_commands.append(
            PX4Setpoint(agent_id=agent_id, position=position, yaw=yaw, setpoint_type="trajectory")
        )
        return self._accepted(agent_id, "trajectory_setpoint")

    def set_offboard_mode(self, *, agent_id: int) -> OffboardCommandResult:
        """Record an intended PX4 offboard-mode command."""
        result = self._accepted(agent_id, "set_offboard_mode")
        self.mode_commands.append(result)
        return result

    def arm(self, *, agent_id: int) -> OffboardCommandResult:
        """Record an intended PX4 arm command."""
        result = self._accepted(agent_id, "arm")
        self.mode_commands.append(result)
        return result

    def disarm(self, *, agent_id: int) -> OffboardCommandResult:
        """Record an intended PX4 disarm command."""
        result = self._accepted(agent_id, "disarm")
        self.mode_commands.append(result)
        return result

    @staticmethod
    def _accepted(agent_id: int, command: str) -> OffboardCommandResult:
        """Build a deterministic placeholder success result."""
        return OffboardCommandResult(
            agent_id=agent_id,
            command=command,
            accepted=True,
            message="placeholder command recorded; no PX4 message was sent",
        )


class PX4OffboardNode(Node):  # type: ignore[misc, valid-type]
    """Placeholder ROS 2 node for PX4 offboard setpoint publishing."""

    def __init__(self) -> None:
        if not ROS2_AVAILABLE:
            raise RuntimeError("ROS 2 is not available; use PX4OffboardBridge in tests")
        super().__init__("px4_offboard_bridge")
        self.bridge = PX4OffboardBridge()

    def send_position_setpoint(
        self,
        *,
        agent_id: int,
        position: Vector3,
        yaw: float | None = None,
    ) -> OffboardCommandResult:
        """Placeholder publisher adapter for future PX4 position setpoints."""
        return self.bridge.send_position_setpoint(agent_id=agent_id, position=position, yaw=yaw)


def main() -> None:
    """Entry point placeholder for future ROS 2 execution."""
    if not ROS2_AVAILABLE:
        raise RuntimeError("ROS 2 is required to run px4_offboard_node.py")
    rclpy.init()
    try:
        node = PX4OffboardNode()
        rclpy.spin(node)
    finally:
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover - manual ROS 2 entry point.
    main()

