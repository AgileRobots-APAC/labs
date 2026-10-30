// Copyright (c) 2026 Franka Robotics GmbH
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include "diana_follower_controllers/motion_generator.hpp"
#include <Eigen/Eigen>
#include <controller_interface/controller_interface.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#if __has_include(<realtime_tools/realtime_buffer.hpp>)
#include <realtime_tools/realtime_buffer.hpp>
#else
#include <realtime_tools/realtime_buffer.h>
#endif
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>

using CallbackReturn =
  rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace diana_follower_controllers
{

/**
 * Controller to move the robot to a desired joint position.
 */
class JointFollowerController
  : public controller_interface::ControllerInterface {
public:
  using Vector7d = Eigen::Matrix<double, 7, 1>;
  [[nodiscard]] controller_interface::InterfaceConfiguration
  command_interface_configuration() const override;
  [[nodiscard]] controller_interface::InterfaceConfiguration
  state_interface_configuration() const override;
  controller_interface::return_type
  update(const rclcpp::Time & time, const rclcpp::Duration & period) override;
  CallbackReturn on_init() override;
  CallbackReturn
  on_configure(const rclcpp_lifecycle::State & previous_state) override;
  CallbackReturn
  on_activate(const rclcpp_lifecycle::State & previous_state) override;
  CallbackReturn
  on_deactivate(const rclcpp_lifecycle::State & previous_state) override;

private:
  friend class JointFollowerControllerTest;
  std::string robot_type_;
  std::string namespace_prefix_;
  std::string robot_description_;
  std::string target_joint_states_topic_name_;
  const int num_joints = 7;
  Vector7d q_;
  Vector7d dq_;
  Vector7d dq_filtered_;
  Vector7d trajectory_position_ = Vector7d::Zero();
  Vector7d trajectory_velocity_ = Vector7d::Zero();
  Vector7d target_velocity_limits_ = Vector7d::Zero();
  Vector7d target_acceleration_limits_ = Vector7d::Zero();
  bool trajectory_limits_verified_{false};
  bool trajectory_valid_{false};
  Vector7d k_gains_;
  Vector7d d_gains_;
  double k_alpha_;
  bool sync_after_activation_{false};
  bool relative_gello_{false};
  bool reference_valid_{false};
  std::string expected_gello_frame_;
  Vector7d robot_reference_;
  std::array<double, 7> gello_reference_{};
  bool move_to_start_position_finished_{false};
  bool motion_generator_initialized_{false};
  rclcpp::Time start_time_;
  std::unique_ptr<MotionGenerator> motion_generator_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr
    target_joint_state_subscriber_ = nullptr;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_publisher_;
  std::string current_state_{"INACTIVE"}; // "INACTIVE", "SYNCING", "FOLLOWING"
  struct TargetSample {
    std::array<double, 7> position{};
    std::chrono::steady_clock::time_point received{};
    int64_t stamp_ns{0};
    bool valid{false};
  };
  realtime_tools::RealtimeBuffer<TargetSample> target_buffer_;
  std::mutex target_callback_mutex_;
  std::atomic<bool> target_fault_{false};
  bool accepting_targets_{false};  // Protected by target_callback_mutex_.
  int64_t last_accepted_stamp_ns_{0};
  std::array<double, 7> joint_lower_{};
  std::array<double, 7> joint_upper_{};
  std::array<double, 7> target_joint_state_{0, 0, 0, 0, 0, 0, 0};

  bool advanceTargetTrajectory_(const Vector7d & desired, double dt);
  Vector7d calculateTauDGains_(const Vector7d & q_goal);
  bool validateGains_(
    const std::vector<double> & gains,
    const std::string & gains_name);
  bool initializeMotionGenerator_();
  void updateJointStates_();
  bool targetFresh_(const TargetSample & sample) const;
  bool withinJointLimits_(const Vector7d & position) const;
  controller_interface::return_type rejectTarget_(const char * reason);
  void jointStateCallback_(const sensor_msgs::msg::JointState msg);
  void publishSyncState_(const std::string & state);
};

} // namespace diana_follower_controllers
