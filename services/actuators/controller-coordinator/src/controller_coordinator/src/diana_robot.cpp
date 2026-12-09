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
#include <mutex>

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
      c.create_subscription<RobotState>(
          state_topic,
          rclcpp::SystemDefaultsQoS(),
          [this](RobotState::ConstSharedPtr msg) {
            coordinator_.on_robot_mode_received(msg->robot_mode == RobotState::ROBOT_MODE_REFLEX);
          },
          options);

  RCLCPP_INFO(
      c.get_logger(),
      "Subscribed to robot state topic: %s",
      state_topic.c_str());

  const auto paired_leader_namespace =
      c.declare_parameter("paired_leader_namespace", std::string{});
  if (paired_leader_namespace.empty()) {
    return;
  }

  const auto coordinator_path =
      "/" + paired_leader_namespace + "/controller_coordinator";

  const auto make_client = [&](const std::string& action) {
    return c.create_client<Trigger>(
        coordinator_path + "/" + action,
        rclcpp::ServicesQoS().get_rmw_qos_profile(),
        c.client_callback_group_);
  };

  leader_ready_client_ = make_client("get_ready");
  leader_stop_client_ = make_client("stop");
  leader_start_client_ = make_client("start_operating");

  leader_ready_parameters_ = std::make_shared<rclcpp::AsyncParametersClient>(
      &c, "/" + paired_leader_namespace + "/move_to_position_controller",
      rclcpp::ParametersQoS(), c.client_callback_group_);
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
void DianaRobot::cancel_request(
    const TriggerClient::SharedPtr& client,
    std::optional<PendingTrigger>& request) {
  if (request) {
    client->remove_pending_request(request->request_id);
    request.reset();
  }
}

bool reset_homing_flag(rclcpp::AsyncParametersClient& client) {
  if (!client.service_is_ready()) {
    return false;
  }

  auto result = client.set_parameters_atomically(
      {rclcpp::Parameter("process_finished", false)});
  return result.wait_for(std::chrono::seconds(1)) == std::future_status::ready &&
         result.get().successful;
}

bool homing_finished(rclcpp::AsyncParametersClient& client) {
  if (!client.service_is_ready()) {
    return false;
  }

  auto result = client.get_parameters({"process_finished"});
  if (result.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
    return false;
  }

  const auto& values = result.get();
  return values.size() == 1 &&
         values.front().get_type() == rclcpp::ParameterType::PARAMETER_BOOL &&
         values.front().as_bool();
}

bool DianaRobot::before_ready() {
  auto& c = coordinator_;
  if (!leader_ready_client_) {
    return true;
  }
  if (pair_stopping_) {
    return false;
  }
  if (c.current_state_ == CoordinatorState::READY ||
      c.current_state_ == CoordinatorState::AUTORECOVERY) {
    return true;
  }
  if (c.current_state_ != CoordinatorState::IDLE) {
    return false;
  }
  if (!leader_ready_client_->service_is_ready()) {
    RCLCPP_ERROR(c.get_logger(), "Leader get_ready service unavailable");
    return false;
  }
  pair_ready_confirmed_ = false;
  if (!reset_homing_flag(*leader_ready_parameters_)) {
    RCLCPP_ERROR(c.get_logger(), "Could not reset the leader homing flag");
    return false;
  }

  cancel_request(leader_ready_client_, leader_ready_request_);
  leader_ready_deadline_ = Clock::now() + c.service_timeout_;
  leader_ready_request_.emplace(
      leader_ready_client_->async_send_request(std::make_shared<Trigger::Request>()));
  return true;
}

bool DianaRobot::after_ready() {
  auto& c = coordinator_;
  if (!leader_ready_client_) {
    return true;
  }

  if (!leader_ready_request_ ||
      leader_ready_request_->wait_until(leader_ready_deadline_) !=
          std::future_status::ready) {
    cancel_request(leader_ready_client_, leader_ready_request_);
    RCLCPP_ERROR(c.get_logger(), "Leader did not confirm get_ready");
    return false;
  }

  const auto response = leader_ready_request_->get();
  leader_ready_request_.reset();
  if (!response->success) {
    RCLCPP_ERROR(c.get_logger(), "Leader get_ready failed: %s", response->message.c_str());
    return false;
  }

  // The leader is preparing. monitor() will start its operating
  // controller once homing has finished.
  pair_ready_confirmed_ = false;
  leader_start_deadline_.reset();
  return true;
}

bool DianaRobot::before_syncing() {
  auto& c = coordinator_;
  if (c.use_arm_leader_controller_) {
    return true;
  }
  if (pair_stopping_) {
    return false;
  }
  if (c.current_state_ != CoordinatorState::READY) {
    return true;
  }

  if (!pair_ready_confirmed_) {
    RCLCPP_WARN(
        c.get_logger(),
        "Leader must finish homing and start operating before sync");
    return false;
  }
  return true;
}

void DianaRobot::monitor() {
  auto& c = coordinator_;

  if (c.use_arm_leader_controller_) {
    RobotBackend::monitor();
    return;
  }

  const char* failure = nullptr;

  {
    std::unique_lock<std::mutex> lock(
        c.state_mutex_, std::try_to_lock);

    if (!lock.owns_lock() || pair_stopping_) {
      return;
    }

    if (leader_start_request_ &&
        c.current_state_ != CoordinatorState::READY) {
      failure = "Leader startup was interrupted";

    } else if (c.current_state_ == CoordinatorState::READY &&
               !pair_ready_confirmed_) {

      if (leader_start_request_ &&
          leader_start_request_->wait_for(std::chrono::seconds(0)) ==
              std::future_status::ready) {

        const auto response = leader_start_request_->get();
        leader_start_request_.reset();
        leader_start_deadline_.reset();

        if (!response->success) {
          RCLCPP_ERROR(
              c.get_logger(), "Leader start_operating failed: %s",
              response->message.c_str());
          failure = "Leader controller switch failed";
        } else {
          pair_ready_confirmed_ = true;
          RCLCPP_INFO(
              c.get_logger(),
              "Leader is operating; follower sync is available");
        }

      } else if (leader_start_deadline_ &&
                 Clock::now() >= *leader_start_deadline_) {
        failure = "Timed out waiting for leader startup";

      } else if (!leader_start_request_ &&
                 homing_finished(*leader_ready_parameters_) &&
                 leader_start_client_->service_is_ready()) {

        leader_start_request_.emplace(
            leader_start_client_->async_send_request(
                std::make_shared<Trigger::Request>()));

        const auto switch_timeout = std::max(
            c.service_timeout_,
            c.kSwitchControllerHardwareTimeout + c.kSwitchControllerResponseMargin);
        leader_start_deadline_ = Clock::now() + switch_timeout +
            2 * c.service_timeout_ + std::chrono::seconds(1);
      }
    }
  }

  if (failure) {
    RCLCPP_ERROR(c.get_logger(), "%s", failure);
    stop();
    return;
  }

  RobotBackend::monitor();
}

bool DianaRobot::stop() {
  if (!leader_stop_client_) {
    return RobotBackend::stop();
  }

  auto& c = coordinator_;
  {
    std::lock_guard<std::mutex> lock(c.state_mutex_);
    if (pair_stopping_) {
      return false;
    }
    pair_stopping_ = true;
    cancel_request(leader_ready_client_, leader_ready_request_);
    cancel_request(leader_start_client_, leader_start_request_);
    leader_start_deadline_.reset();
    pair_ready_confirmed_ = false;
  }

  std::optional<PendingTrigger> leader_stop;
  if (leader_stop_client_->service_is_ready()) {
    leader_stop.emplace(
        leader_stop_client_->async_send_request(std::make_shared<Trigger::Request>()));
  }

  const bool follower_stop_ok = RobotBackend::stop();
  bool leader_stop_ok = false;
  if (leader_stop &&
      leader_stop->wait_for(c.service_timeout_) == std::future_status::ready) {
    leader_stop_ok = leader_stop->get()->success;
    leader_stop.reset();
  } else {
    cancel_request(leader_stop_client_, leader_stop);
  }

  {
    std::lock_guard<std::mutex> lock(c.state_mutex_);
    pair_stopping_ = false;
  }

  if (!leader_stop_ok || !follower_stop_ok) {
    RCLCPP_ERROR(c.get_logger(), "Diana pair stop did not complete successfully");
  }
  return leader_stop_ok && follower_stop_ok;
}

}  // namespace controller_coordinator
