// Copyright (c) 2026 Franka Robotics GmbH
// SPDX-License-Identifier: Apache-2.0

#include "controller_coordinator/robot_backend.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#include "controller_coordinator/diana_robot.hpp"
#include "controller_coordinator/franka_robot.hpp"
#include "controller_coordinator/controller_coordinator.hpp"

namespace controller_coordinator {

RobotBackend::RobotBackend(ControllerCoordinator& coordinator)
    : coordinator_(coordinator) {}

bool RobotBackend::ends_with(
    const std::string& name,
    std::string_view suffix) {
  return name.size() >= suffix.size() &&
         name.compare(
             name.size() - suffix.size(),
             suffix.size(),
             suffix) == 0;
}

bool RobotBackend::before_ready() {
  return true;
}

bool RobotBackend::after_ready() {
  return true;
}

bool RobotBackend::before_syncing() {
  return true;
}

bool RobotBackend::handle_controller_state(
    const std_msgs::msg::String&) {
  return false;
}

void RobotBackend::on_reflex() {
  auto& c = coordinator_;
  std::lock_guard<std::mutex> lock(c.state_mutex_);

  if (c.current_state_ != CoordinatorState::READY &&
      c.current_state_ != CoordinatorState::SYNCING &&
      c.current_state_ != CoordinatorState::FOLLOWING) {
    return;
  }

  RCLCPP_WARN(
      c.get_logger(),
      "Reflex detected via robot state, entering "
      "AUTORECOVERY from %s",
      to_string(c.current_state_).c_str());

  enter_autorecovery_locked(false);
}

void RobotBackend::on_state_stale() {
  // The caller already holds the shared coordinator's state_mutex_.
  auto& c = coordinator_;

  RCLCPP_WARN(
      c.get_logger(),
      "No robot_state update for over %ld ms, assuming "
      "reflex (workaround for known libfranka/franka_ros2 "
      "read() blocking bug), entering AUTORECOVERY "
      "(from %s)",
      c.robot_state_stale_timeout_ms_.count(),
      to_string(c.current_state_).c_str());

  enter_autorecovery_locked(true);
}

void RobotBackend::request_autorecovery(
    std_srvs::srv::Trigger::Response& response) {
  auto& c = coordinator_;
  std::lock_guard<std::mutex> lock(c.state_mutex_);

  if (c.current_state_ == CoordinatorState::AUTORECOVERY ||
      c.current_state_ == CoordinatorState::READY) {
    response.success = true;
    response.message =
        "Already in " + to_string(c.current_state_) + " state";

    RCLCPP_DEBUG(
        c.get_logger(),
        "autorecover: %s",
        response.message.c_str());
    return;
  }

  if (c.current_state_ == CoordinatorState::IDLE) {
    response.success = false;
    response.message = "Cannot autorecover from IDLE state";

    RCLCPP_WARN(
        c.get_logger(),
        "%s",
        response.message.c_str());
    return;
  }

  RCLCPP_INFO(
      c.get_logger(),
      "autorecover requested from %s, entering AUTORECOVERY",
      to_string(c.current_state_).c_str());

  enter_autorecovery_locked(false);

  response.success = true;
  response.message = "Entered AUTORECOVERY state";
}

bool RobotBackend::stop() {
  auto& c = coordinator_;
  std::unique_lock<std::mutex> lock(c.state_mutex_);

  if (c.current_state_ == CoordinatorState::IDLE) {
    RCLCPP_DEBUG(c.get_logger(), "Already in IDLE state");
    return true;
  }

  RCLCPP_INFO(c.get_logger(), "Transitioning to IDLE");

  std::vector<std::string> deactivate_controllers;

  if (c.current_state_ == CoordinatorState::READY ||
      c.current_state_ == CoordinatorState::SYNCING ||
      c.current_state_ == CoordinatorState::FOLLOWING ||
      c.current_state_ == CoordinatorState::AUTORECOVERY) {
    deactivate_controllers.push_back(
        c.ready_controller_name_);
    deactivate_controllers.push_back(
        c.operating_controller_name_);
  }

  c.current_state_ = CoordinatorState::IDLE;
  c.last_robot_state_ns_.store(
      0, std::memory_order_relaxed);
  c.publish_state();
  lock.unlock();

  if (!deactivate_controllers.empty()) {
    if (c.is_controller_manager_available()) {
      if (!c.switch_controllers(
              {}, deactivate_controllers, false)) {
        RCLCPP_ERROR(
            c.get_logger(),
            "Failed to deactivate controllers");
        // Preserve the original Franka behavior: the state is already IDLE.
      }
    } else {
      RCLCPP_WARN(
          c.get_logger(),
          "Controller manager not available, transitioning "
          "to IDLE without deactivating controllers");
    }
  }

  return true;
}

bool RobotBackend::deactivate_active_motion_controllers() {
  auto& c = coordinator_;
  const std::vector<std::string> motion_controllers{
      c.ready_controller_name_, c.operating_controller_name_};
  std::vector<std::string> active_controllers;
  for (const auto& name : motion_controllers) {
    const auto active = c.is_controller_active(name);
    if (!active.has_value()) {
      return false;
    }
    if (*active && std::find(active_controllers.begin(), active_controllers.end(),
                             name) == active_controllers.end()) {
      active_controllers.push_back(name);
    }
  }

  if (active_controllers.empty()) {
    return true;
  }
  if (!c.switch_controllers({}, active_controllers, false)) {
    return false;
  }

  return std::none_of(motion_controllers.begin(), motion_controllers.end(),
                      [&c](const std::string& name) {
                        return c.is_controller_active(name).value_or(true);
                      });
}

void RobotBackend::monitor() {
  auto& c = coordinator_;

  CoordinatorState state;
  {
    std::unique_lock<std::mutex> lock(
        c.state_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      return;
    }
    state = c.current_state_;
  }

  if (state == CoordinatorState::IDLE) {
    return;
  }

  if (state == CoordinatorState::AUTORECOVERY) {
    monitor_autorecovery_cycle();
    return;
  }

  if (!c.is_controller_manager_available() ||
      !c.is_hardware_interface_active()) {
    std::lock_guard<std::mutex> lock(c.state_mutex_);

    if (c.current_state_ != state) {
      return;
    }

    RCLCPP_WARN(
        c.get_logger(),
        "Controller manager unavailable or hardware "
        "interface inactive, entering AUTORECOVERY "
        "(from %s)",
        to_string(state).c_str());

    enter_autorecovery_locked(false);
    return;
  }

  if (state == CoordinatorState::READY && !uses_local_ready_controller()) {
    return;
  }

  const std::string& controller_to_check =
      state == CoordinatorState::READY
          ? c.ready_controller_name_
          : c.operating_controller_name_;

  auto active =
      c.is_controller_active(controller_to_check);

  {
    std::lock_guard<std::mutex> lock(c.state_mutex_);
    if (c.current_state_ != state) {
      return;
    }
  }

  if (!active.has_value()) {
    return;
  }

  if (active.value()) {
    return;
  }

  {
    std::lock_guard<std::mutex> lock(c.state_mutex_);
    if (c.current_state_ != state) {
      return;
    }

    RCLCPP_WARN(
        c.get_logger(),
        "Controller '%s' is not active, entering "
        "AUTORECOVERY (from %s)",
        controller_to_check.c_str(),
        to_string(state).c_str());

    enter_autorecovery_locked(false);
  }

  if (!transition_autorecovery_to_ready()) {
    RCLCPP_ERROR(
        c.get_logger(),
        "Autorecovery failed, transitioning to IDLE");
    c.transition_to_idle();
  }
}

bool RobotBackend::requires_stop_before_shutdown() const {
  return false;
}

void RobotBackend::enter_autorecovery_locked(
    bool pending_hardware_deactivation) {
  // The caller already holds the shared coordinator's state_mutex_.
  auto& c = coordinator_;

  autorecovery_started_ =
      std::chrono::steady_clock::now();
  autorecovery_retry_not_before_ =
      std::chrono::steady_clock::time_point{};
  autorecovery_pending_hardware_deactivation_ =
      pending_hardware_deactivation;

  c.current_state_ = CoordinatorState::AUTORECOVERY;
  c.last_robot_state_ns_.store(
      0, std::memory_order_relaxed);
  c.publish_state();
}

bool RobotBackend::transition_autorecovery_to_ready() {
  if (!uses_local_ready_controller()) {
    return stop();
  }

  auto& c = coordinator_;

  RCLCPP_INFO(
      c.get_logger(),
      "Autorecovery: activating '%s', deactivating '%s'",
      c.ready_controller_name_.c_str(),
      c.operating_controller_name_.c_str());

  if (!c.wait_for_controller_loaded(
          c.ready_controller_name_,
          c.autorecovery_timeout_)) {
    RCLCPP_ERROR(
        c.get_logger(),
        "Autorecovery: ready controller '%s' was not "
        "loaded in time",
        c.ready_controller_name_.c_str());
    return false;
  }

  std::lock_guard<std::mutex> lock(c.state_mutex_);

  if (!c.switch_controllers(
          {c.ready_controller_name_},
          {c.operating_controller_name_},
          false)) {
    RCLCPP_ERROR(
        c.get_logger(),
        "Autorecovery failed: could not activate "
        "ready controller");
    return false;
  }

  c.current_state_ = CoordinatorState::READY;
  c.publish_state();

  RCLCPP_INFO(
      c.get_logger(),
      "Autorecovery succeeded: back in READY state");
  return true;
}

void RobotBackend::monitor_autorecovery_cycle() {
  auto& c = coordinator_;

  if (std::chrono::steady_clock::now() -
          *autorecovery_started_ >
      c.autorecovery_timeout_) {
    RCLCPP_ERROR(
        c.get_logger(),
        "Autorecovery timed out after %ld ms, "
        "transitioning to IDLE",
        c.autorecovery_timeout_.count());

    c.transition_to_idle();
    return;
  }

  if (std::chrono::steady_clock::now() <
      autorecovery_retry_not_before_) {
    return;
  }

  if (!c.is_controller_manager_available()) {
    RCLCPP_WARN_THROTTLE(
        c.get_logger(),
        *c.get_clock(),
        2000,
        "Autorecovery: waiting for controller manager "
        "to become available...");
    return;
  }

  RCLCPP_INFO(
      c.get_logger(),
      "Autorecovery: controller manager is available, "
      "attempting recovery");

  if (autorecovery_pending_hardware_deactivation_) {
    if (c.is_hardware_interface_active()) {
      RCLCPP_WARN_THROTTLE(
          c.get_logger(),
          *c.get_clock(),
          2000,
          "Autorecovery: waiting for hardware interface "
          "to report inactive before proceeding...");
      return;
    }

    autorecovery_pending_hardware_deactivation_ = false;
  }

  RCLCPP_INFO(
      c.get_logger(),
      "Autorecovery: Clearing robot error ...");

  if (!clear_robot_error()) {
    RCLCPP_WARN(
        c.get_logger(),
        "Autorecovery: failed to clear robot error, "
        "will retry on next monitor cycle");

    autorecovery_retry_not_before_ =
        std::chrono::steady_clock::now() +
        ControllerCoordinator::kAutorecoveryRetryBackoff;
    return;
  }

  RCLCPP_INFO(
      c.get_logger(),
      "Autorecovery: Reactivating hardware interface "
      "if not active ...");

  if (!c.reactivate_hardware_interface()) {
    RCLCPP_WARN(
        c.get_logger(),
        "Autorecovery: failed to reactivate hardware "
        "interface, will retry on next monitor cycle");

    autorecovery_retry_not_before_ =
        std::chrono::steady_clock::now() +
        ControllerCoordinator::kAutorecoveryRetryBackoff;
    return;
  }

  RCLCPP_INFO(
      c.get_logger(),
      "Autorecovery: hardware interface is active, "
      "attempting to recover");

  if (!transition_autorecovery_to_ready()) {
    RCLCPP_WARN(
        c.get_logger(),
        "Autorecovery: attempt failed, will retry "
        "on next monitor cycle");

    autorecovery_retry_not_before_ =
        std::chrono::steady_clock::now() +
        ControllerCoordinator::kAutorecoveryRetryBackoff;
  }
}

RobotSelection create_robot_backend(
    ControllerCoordinator& coordinator,
    const std::string& family,
    const std::string& robot_type) {
  std::string normalized_family = family;

  // Support legacy configurations that specify diana3 as robot_family.
  if (normalized_family == "diana3") {
    if (!robot_type.empty() && robot_type != "diana3") {
      throw std::invalid_argument(
          "Legacy robot_family=diana3 conflicts with robot_type: " +
          robot_type);
    }

    normalized_family = "diana";
  }

  if (normalized_family == "franka") {
    const std::string normalized_type =
        FrankaRobot::normalize_robot_type(robot_type);

    return {
        "franka",
        normalized_type,
        std::make_unique<FrankaRobot>(coordinator),
    };
  }

  if (normalized_family == "diana") {
    const std::string normalized_type =
        DianaRobot::normalize_robot_type(robot_type);

    return {
        "diana",
        normalized_type,
        std::make_unique<DianaRobot>(
            coordinator, normalized_type),
    };
  }

  throw std::invalid_argument(
      "Unsupported robot_family: " + family);
}

}  // namespace controller_coordinator
