from pathlib import Path


def test_gazebo_bridge_modules_import_without_ros2():
    from gazebo_bridge import map_update_node, px4_offboard_node, ros2_policy_node

    assert isinstance(ros2_policy_node.ROS2_AVAILABLE, bool)
    assert isinstance(px4_offboard_node.ROS2_AVAILABLE, bool)
    assert isinstance(map_update_node.ROS2_AVAILABLE, bool)


def test_policy_bridge_defines_state_to_waypoint_interface():
    from gazebo_bridge.ros2_policy_node import HighLevelPolicyBridge, PolicyBridgeConfig, UAVState

    bridge = HighLevelPolicyBridge(PolicyBridgeConfig(num_agents=2, default_altitude=8.0))
    bridge.receive_uav_states(
        [
            UAVState(agent_id=0, position=(1.0, 2.0, 3.0)),
            UAVState(agent_id=1, position=(4.0, 5.0, 6.0)),
        ]
    )

    subgoals = bridge.compute_subgoals()
    commands = bridge.build_waypoint_commands(subgoals)

    assert [command["agent_id"] for command in commands] == [0, 1]
    assert commands[0]["position"] == (1.0, 2.0, 3.0)
    assert commands[1]["position"] == (4.0, 5.0, 6.0)


def test_px4_offboard_bridge_records_placeholder_setpoints():
    from gazebo_bridge.px4_offboard_node import PX4OffboardBridge

    bridge = PX4OffboardBridge()
    result = bridge.send_position_setpoint(agent_id=3, position=(1.0, 2.0, 5.0), yaw=0.2)

    assert result.accepted
    assert bridge.sent_commands[-1].agent_id == 3
    assert bridge.sent_commands[-1].position == (1.0, 2.0, 5.0)
    assert bridge.set_offboard_mode(agent_id=3).accepted
    assert bridge.arm(agent_id=3).accepted


def test_map_update_bridge_updates_maps_from_poses():
    from gazebo_bridge.map_update_node import MapUpdateBridge, MapUpdateConfig

    bridge = MapUpdateBridge(MapUpdateConfig(map_shape=(7, 7), sensing_radius=1.5, belief_prior=0.5))
    result = bridge.update_from_uav_poses([(3.0, 3.0, 4.0)])

    assert result["coverage_map"][3, 3] == 1.0
    assert result["age_map"][3, 3] == 0.0
    assert result["belief_map"][3, 3] < 0.5


def test_gazebo_bridge_readmes_state_validation_only_scope():
    bridge_readme = Path("gazebo_bridge/README.md")
    launch_readme = Path("gazebo_bridge/launch/README.md")

    assert bridge_readme.exists()
    assert launch_readme.exists()
    text = bridge_readme.read_text(encoding="utf-8").lower()
    assert "validation only" in text
    assert "not" in text and "training" in text
