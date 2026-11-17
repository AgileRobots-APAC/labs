// Copyright (c) 2026 Franka Robotics GmbH
// SPDX-License-Identifier: Apache-2.0

#include "controller_coordinator/franka_robot.hpp"

#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "controller_coordinator/controller_coordinator.hpp"

namespace controller_coordinator {

FrankaRobot::FrankaRobot(ControllerCoordinator& coordinator)
    : RobotBackend(coordinator) {}
std::string FrankaRobot::normalize_robot_type(
    const std::string& robot_type) {
  const std::string normalized =
      robot_type.empty() || robot_type == "franka_fr3"
          ? "fr3"
          : robot_type;

  if (normalized != "fr3") {
    throw std::invalid_argument(
        "Unsupported robot_type for franka: " + robot_type);
  }

  return normalized;
}

void FrankaRobot::initialize() {
  auto& c = coordinator_;

  const std::string recovery_action =
      "action_server/error_recovery";

  error_recovery_client_ =
      rclcpp_action::create_client<
          franka_msgs::action::ErrorRecovery>(
          &c,
          recovery_action,
          c.client_callback_group_);

  RCLCPP_INFO(
      c.get_logger(),
      "Error recovery action: %s",
      recovery_action.c_str());

  rclcpp::SubscriptionOptions options;
  options.callback_group = c.robot_state_callback_group_;

  const std::string state_topic =
      "franka_robot_state_broadcaster/robot_state";

  robot_state_subscriber_ =
      c.create_subscription<franka_msgs::msg::FrankaRobotState>(
          state_topic,
          rclcpp::SystemDefaultsQoS(),
          [this](const franka_msgs::msg::FrankaRobotState& msg) {
            coordinator_.on_robot_mode_received(
                msg.robot_mode ==
                franka_msgs::msg::FrankaRobotState::
                    ROBOT_MODE_REFLEX);
          },
          options);

  RCLCPP_INFO(
      c.get_logger(),
      "Subscribed to robot state topic: %s",
      state_topic.c_str());
}

bool FrankaRobot::matches_hardware_interface(
    const std::string& name) const {
  return ends_with(name, "FrankaHardwareInterface");
}

bool FrankaRobot::clear_robot_error() {
  return execute_recovery<
      franka_msgs::action::ErrorRecovery>(
      coordinator_,
      error_recovery_client_,
      coordinator_.service_timeout_);
}

void FrankaRobot::publish_diagnostics() {}

}  // namespace controller_coordinator
