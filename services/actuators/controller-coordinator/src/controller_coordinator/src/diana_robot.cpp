// Copyright (c) 2026 Franka Robotics GmbH
// SPDX-License-Identifier: Apache-2.0

#include "controller_coordinator/diana_robot.hpp"

#include <algorithm>
#include <array>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <controller_manager_msgs/srv/list_controllers.hpp>

#include "controller_coordinator/controller_coordinator.hpp"

namespace controller_coordinator {
//add
DianaRobot::DianaRobot(
    ControllerCoordinator& coordinator,
    const std::string&)
    : RobotBackend(coordinator) {}
//add

//add
std::string DianaRobot::normalize_robot_type(
    const std::string& robot_type) {
  const std::string normalized =
      robot_type.empty() ? "diana3" : robot_type;

  static const std::array<std::string, 3> supported_models{
      "diana3",
      "diana7",
      "diana7g2",
  };

  if (std::find(
          supported_models.begin(),
          supported_models.end(),
          normalized) == supported_models.end()) {
    throw std::invalid_argument(
        "Unsupported robot_type for diana: " + robot_type);
  }

  return normalized;
}
//add

void DianaRobot::initialize() {
  auto& c = coordinator_;

  const std::string recovery_action =
      "action_server/error_recovery";

  error_recovery_client_ =
      rclcpp_action::create_client<
          diana_msgs::action::ErrorRecovery>(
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
      "diana_robot_state_broadcaster/robot_state";

  robot_state_subscriber_ =
      c.create_subscription<diana_msgs::msg::DianaRobotState>(
          state_topic,
          rclcpp::SystemDefaultsQoS(),
          [this](const diana_msgs::msg::DianaRobotState& msg) {
            coordinator_.on_robot_mode_received(
                msg.robot_mode ==
                diana_msgs::msg::DianaRobotState::
                    ROBOT_MODE_REFLEX);
          },
          options);

  RCLCPP_INFO(
      c.get_logger(),
      "Subscribed to robot state topic: %s",
      state_topic.c_str());
}

bool DianaRobot::matches_hardware_interface(
    const std::string& name) const {
  return ends_with(name, "DianaHardwareInterface");
}

bool DianaRobot::clear_robot_error() {
  return execute_recovery<
      diana_msgs::action::ErrorRecovery>(
      coordinator_,
      error_recovery_client_,
      coordinator_.service_timeout_);
}

//add
void DianaRobot::publish_diagnostics() {}
//add

}  // namespace controller_coordinator
