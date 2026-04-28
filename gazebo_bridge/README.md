# Gazebo/PX4/ROS 2 Validation Bridge

This directory contains the skeleton for later Gazebo, PX4, and ROS 2 validation of selected trained policies.

Gazebo is for validation only, not MARL training. Phase 1 training and evaluation remain in the lightweight grid simulator so experiments can run many seeds, ablations, and robustness sweeps quickly. The bridge should only replay or validate trained high-level policies in a more realistic stack after simulator experiments are complete.

## Intended Integration

1. `ros2_policy_node.py` receives UAV state estimates from ROS 2 topics.
2. The node converts those states into the same high-level policy inputs used by the lightweight simulator.
3. A trained MAPPO or HGS-MARL policy selects candidate subgoals or waypoints.
4. `px4_offboard_node.py` sends placeholder PX4 offboard setpoints for later replacement with real message publishers.
5. `map_update_node.py` updates coverage, age, and belief maps from UAV poses for validation metrics.

## Scope

- In scope: message-interface placeholders, pure-Python bridge classes, guarded ROS 2 imports, and documentation of the planned data flow.
- Out of scope for Phase 1: Gazebo-based training, full PX4 offboard control, ROS 2 launch files, SITL experiment orchestration, visual perception, LLM modules, and GACG modules.

The skeleton should not be required by simulator tests. Machines without ROS 2 installed must still be able to import these modules.

