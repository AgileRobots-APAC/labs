# Diana follower controllers

Adapted from Franka Robotics' follower controller for the Diana 3 driver in
`diana_ros2`. The service builds the driver from the local `diana_ros2`
checkout and applies its Diana 3 libfranka overlay. Configure the service with
`config_diana3_robot.yml`, using the same format as the Franka template and
`robot_type: diana3`. The controller gains and collision thresholds are
inherited from that template and must be verified for the robot before use.

The legacy standalone Docker and development files are retained from the
upstream Franka package; use the service-level Docker Compose configuration.
