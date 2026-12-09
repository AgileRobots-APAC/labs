// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

namespace controller_coordinator {

class ControllerCoordinator;

// Abstract robot base class.
// The shared ROS node, state, state mutex, and controller management clients
// remain owned by ControllerCoordinator.
class RobotBackend {
 public:
  explicit RobotBackend(ControllerCoordinator& coordinator);
  virtual ~RobotBackend() = default;

  // Create robot-specific clients and state subscriptions.
  // Called after the shared callback groups and clients are initialized.
  virtual void initialize() = 0;

  virtual bool uses_local_ready_controller() const { return true; }

  // The shared coordinator calls these hooks while holding state_mutex_.
  // Implementations must not acquire the same mutex again.
  virtual bool before_ready();
  virtual bool after_ready();
  virtual bool before_syncing();
  virtual void after_syncing() {}

  // Called before shared controller state handling.
  // true: the message was handled; the shared coordinator returns immediately.
  // false: continue with shared state handling.
  virtual bool handle_controller_state(
      const std_msgs::msg::String& msg);

  // The shared coordinator updates the state message receive time first.
  // The caller does not hold state_mutex_.
  virtual void on_reflex();

  // Called after the shared coordinator confirms a stale message and unchanged state.
  // The caller already holds state_mutex_.
  virtual void on_state_stale();

  // Handle an automatic recovery request.
  // The caller does not hold state_mutex_.
  virtual void request_autorecovery(
      std_srvs::srv::Trigger::Response& response);

  // Stop and monitor the robot.
  // The caller does not hold state_mutex_.
  virtual bool stop();
  virtual void monitor();

  // Match hardware component names for this robot type.
  virtual bool matches_hardware_interface(
      const std::string& name) const = 0;

  // Execute the robot-specific error recovery action.
  virtual bool clear_robot_error() = 0;

  // Whether to stop before the ROS context and executor shut down.
  virtual bool requires_stop_before_shutdown() const;

 protected:
  ControllerCoordinator& coordinator_;

  bool deactivate_active_motion_controllers();

  // Implemented in robot_backend.cpp.
  static bool ends_with(
      const std::string& name,
      std::string_view suffix);

  // Defined in the header for instantiation with different action types.
  // Preserve the existing goal acceptance, waiting, and result checks.
  template <typename ActionT>
  static bool execute_recovery(
      rclcpp::Node& node,
      const typename rclcpp_action::Client<ActionT>::SharedPtr& client,
      std::chrono::milliseconds timeout) {
    if (!client || !client->wait_for_action_server(timeout)) {
      RCLCPP_ERROR(
          node.get_logger(),
          "clear_robot_error: action server not available");
      return false;
    }

    using Goal = typename ActionT::Goal;
    auto goal_future = client->async_send_goal(Goal{});

    if (goal_future.wait_for(timeout) !=
        std::future_status::ready) {
      RCLCPP_ERROR(
          node.get_logger(),
          "clear_robot_error: goal acceptance timeout");
      return false;
    }

    auto goal_handle = goal_future.get();

    if (!goal_handle) {
      RCLCPP_ERROR(
          node.get_logger(),
          "clear_robot_error: goal rejected");
      return false;
    }

    auto result_future =
        client->async_get_result(goal_handle);

    if (result_future.wait_for(timeout) !=
        std::future_status::ready) {
      RCLCPP_ERROR(
          node.get_logger(),
          "clear_robot_error: result timeout");
      return false;
    }

    const auto result = result_future.get();

    if (result.code !=
        rclcpp_action::ResultCode::SUCCEEDED) {
      RCLCPP_ERROR(
          node.get_logger(),
          "clear_robot_error: action failed");
      return false;
    }

    RCLCPP_INFO(
        node.get_logger(),
        "clear_robot_error: robot error cleared");
    return true;
  }
 private:
  // The caller already holds the shared coordinator's state_mutex_.
  void enter_autorecovery_locked(
      bool pending_hardware_deactivation);

  bool transition_autorecovery_to_ready();
  void monitor_autorecovery_cycle();

  std::optional<std::chrono::steady_clock::time_point>
      autorecovery_started_;

  std::chrono::steady_clock::time_point
      autorecovery_retry_not_before_{};

  bool autorecovery_pending_hardware_deactivation_{false};
};


struct RobotSelection {
  std::string family;
  std::string robot_type;
  std::unique_ptr<RobotBackend> backend;
};

// Select a robot from raw parameters and return its normalized family, model, and object.
// Create only the coordinator-side robot implementation; do not start the robot driver.
RobotSelection create_robot_backend(
    ControllerCoordinator& coordinator,
    const std::string& family,
    const std::string& robot_type);

}  // namespace controller_coordinator
