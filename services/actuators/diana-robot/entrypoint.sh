#!/bin/bash

set -eo pipefail

if [[ "${ROS_DISTRO:-}" != humble ]]; then
    echo "BLOCKED: Diana3 requires the reviewed ROS 2 Humble image" >&2
    exit 78
fi

# Tuning DDS for large messages
sudo sysctl -w net.core.rmem_max=2147483647 || echo "DDS tuning unavailable; using existing kernel setting" >&2
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 || echo "DDS tuning unavailable; using existing kernel setting" >&2
sudo sysctl -w net.ipv4.ipfrag_time=3 || echo "DDS tuning unavailable; using existing kernel setting" >&2

# Print ROS environment variables in interactive shells
echo "echo ROS_DOMAIN_ID: \$ROS_DOMAIN_ID" >>~/.bashrc
echo "echo RMW_IMPLEMENTATION: \$RMW_IMPLEMENTATION" >>~/.bashrc
echo "echo CYCLONEDDS_URI: \$CYCLONEDDS_URI" >>~/.bashrc

source /opt/ros/humble/setup.bash
echo "source /opt/ros/humble/setup.bash" >>~/.bashrc

source /workspace/src/install/setup.bash
source /opt/diana-ros2-control/local_setup.bash
echo "source /workspace/src/install/setup.bash" >>~/.bashrc

# Copy config file to the appropriate location before running this script so that ros2 launch command can find it.
# Note that yml is also renamed to yaml
cp /workspace/config_diana3_robot.yml /workspace/src/install/diana_follower_controllers/share/diana_follower_controllers/config/config_diana3_robot.yaml

# For debugging
# sleep infinity

export LD_LIBRARY_PATH="/opt/diana-ros2-control/hardware_interface/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec ros2 launch diana_follower_controllers follower.launch.py config_file:=/workspace/src/install/diana_follower_controllers/share/diana_follower_controllers/config/config_diana3_robot.yaml
