// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mutex>
#include <string>

#include <controller_manager_msgs/srv/list_controllers.hpp>
#include <diana_msgs/action/error_recovery.hpp>
#include <diana_msgs/msg/diana_robot_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <chrono>
#include <optional>

#include <rclcpp/parameter_client.hpp>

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
  bool uses_local_ready_controller() const override;
  bool before_ready() override;
  bool after_ready() override;
  bool before_syncing() override;
  void after_syncing() override;
  bool handle_controller_state(const std_msgs::msg::String& msg) override;
  void monitor() override;
  bool stop() override;


  bool matches_hardware_interface(
      const std::string& name) const override;

  bool clear_robot_error() override;

 private:

  using Trigger = std_srvs::srv::Trigger;
  using TriggerClient = rclcpp::Client<Trigger>;
  using PendingTrigger = TriggerClient::FutureAndRequestId;
  using Clock = std::chrono::steady_clock;
  using RobotState = diana_msgs::msg::DianaRobotState;
  using JointState = decltype(RobotState::measured_joint_state);
  using ListControllers = controller_manager_msgs::srv::ListControllers;

  static void cancel_request(
      const TriggerClient::SharedPtr& client,
      std::optional<PendingTrigger>& request);

  bool is_fresh_joint_state(const JointState& state) const;
  bool follower_is_aligned();
  bool leader_motion_controllers_inactive();

  TriggerClient::SharedPtr leader_ready_client_;
  TriggerClient::SharedPtr leader_stop_client_;
  TriggerClient::SharedPtr leader_start_client_;
  rclcpp::AsyncParametersClient::SharedPtr leader_ready_parameters_;
  rclcpp::Client<ListControllers>::SharedPtr leader_list_controllers_client_;
  rclcpp::Subscription<JointState>::SharedPtr leader_joint_state_subscriber_;
  std::mutex joint_samples_mutex_;
  JointState::ConstSharedPtr leader_joint_state_;
  RobotState::ConstSharedPtr follower_robot_state_;
  std::optional<PendingTrigger> leader_ready_request_;
  std::optional<PendingTrigger> leader_start_request_;
  Clock::time_point leader_ready_deadline_{};
  std::optional<Clock::time_point> handover_deadline_;
  std::optional<Clock::time_point> aligned_since_;
  std::string follower_controller_state_;
  bool pair_ready_confirmed_{false};
  bool pair_stopping_{false};
  bool pair_stop_confirmed_{false};

  rclcpp_action::Client<
      diana_msgs::action::ErrorRecovery>::SharedPtr
      error_recovery_client_;

  rclcpp::Subscription<RobotState>::SharedPtr robot_state_subscriber_;

};

}  // namespace controller_coordinator
