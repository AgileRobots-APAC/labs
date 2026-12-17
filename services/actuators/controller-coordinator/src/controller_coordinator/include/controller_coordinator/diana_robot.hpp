// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include <diana_msgs/action/error_recovery.hpp>
#include <diana_msgs/msg/diana_robot_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include "controller_coordinator/robot_backend.hpp"

namespace controller_coordinator {

class DianaRobot final : public RobotBackend {
 public:
  DianaRobot(
      ControllerCoordinator& coordinator,
      const std::string& robot_type);

  static std::string normalize_robot_type(
      const std::string& robot_type);

  void initialize() override;

  bool matches_hardware_interface(
      const std::string& name) const override;

  bool clear_robot_error() override;

 private:
  using RobotState = diana_msgs::msg::DianaRobotState;

  rclcpp_action::Client<
      diana_msgs::action::ErrorRecovery>::SharedPtr
      error_recovery_client_;

  rclcpp::Subscription<RobotState>::SharedPtr robot_state_subscriber_;

};

}  // namespace controller_coordinator
