#!/bin/bash

# set -euo pipefail

# Tuning DDS for large messages
sudo sysctl -w net.core.rmem_max=2147483647
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728
sudo sysctl -w net.ipv4.ipfrag_time=3

# source /opt/ros/jazzy/setup.bash
# echo "source /opt/ros/jazzy/setup.bash" >>~/.bashrc
#add
source "/opt/ros/${ROS_DISTRO}/setup.bash" || exit 1
echo "source /opt/ros/${ROS_DISTRO}/setup.bash" >>~/.bashrc
#add

# For debugging
# sleep infinity

# uv run --no-sync src/main.py --ros-args --log-level rmw_cyclonedds_cpp:=ERROR
#add
uv run --python /usr/bin/python3 --no-sync src/main.py --ros-args --log-level rmw_cyclonedds_cpp:=ERROR
#add
