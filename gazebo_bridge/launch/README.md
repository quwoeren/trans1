# Launch Skeleton

This folder is reserved for future ROS 2 launch files that start the validation bridge nodes.

No launch files are implemented in Phase 1. When Gazebo validation begins, launch files should wire together:

- the Gazebo/PX4 simulation stack,
- UAV state and odometry topics,
- the high-level policy node,
- the PX4 offboard setpoint node,
- the map update node,
- metric logging for validation-only experiments.

Training must remain in the lightweight simulator; launch files should only support validation runs for trained checkpoints.

