#!/bin/bash

set -e

# Load ROS 2 environment
source /opt/ros/humble/setup.bash

# Load Franka workspace
source /opt/ros/humble/franka/setup.bash

# Load SpaceMouse workspace
source /workspace/install/setup.bash

echo "===== SpaceMouse Environment ====="
echo "ROS_DISTRO: ${ROS_DISTRO}"
echo "ROS_DOMAIN_ID: ${ROS_DOMAIN_ID:-0}"
echo "RMW_IMPLEMENTATION: ${RMW_IMPLEMENTATION:-default}"
echo "SpaceMouse workspace loaded"

# Build validation only.
# Robot and SpaceMouse nodes are not started automatically.
#exec sleep infinity
exec ros2 launch spacemouse_publisher spacemouse_publisher.launch.py \
    config_file:=example_fr3_config.yaml