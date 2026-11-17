// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <optional>
#include <string>

#include <franka_msgs/action/error_recovery.hpp>
#include <franka_msgs/msg/franka_robot_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "controller_coordinator/robot_backend.hpp"

namespace controller_coordinator {

class FrankaRobot final : public RobotBackend {
 public:
  explicit FrankaRobot(
      ControllerCoordinator& coordinator);

  static std::string normalize_robot_type(
      const std::string& robot_type);

  void initialize() override;


  bool matches_hardware_interface(
      const std::string& name) const override;

  bool clear_robot_error() override;
  void publish_diagnostics() override;


 private:

  rclcpp_action::Client<
      franka_msgs::action::ErrorRecovery>::SharedPtr
      error_recovery_client_;

  rclcpp::Subscription<
      franka_msgs::msg::FrankaRobotState>::SharedPtr
      robot_state_subscriber_;

};

}  // namespace controller_coordinator
