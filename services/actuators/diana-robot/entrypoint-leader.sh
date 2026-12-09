#!/bin/bash

source /opt/ros/${ROS2_VERSION}/setup.bash && \
    source /workspace/src/install/setup.bash && \
    exec ros2 launch diana_leader_controllers leader.launch.py \
        config_file:=/workspace/config_diana_robot.yml
