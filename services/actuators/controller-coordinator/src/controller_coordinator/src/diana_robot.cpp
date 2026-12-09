// Copyright (c) 2026 Franka Robotics GmbH
// SPDX-License-Identifier: Apache-2.0

#include "controller_coordinator/diana_robot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <mutex>

#include <controller_manager_msgs/srv/list_controllers.hpp>

#include "controller_coordinator/controller_coordinator.hpp"

namespace controller_coordinator {

namespace {
constexpr std::size_t kJointCount = 7;
constexpr double kJointStateMaxAgeSeconds = 0.1;
constexpr double kAlignmentPositionToleranceRad = 0.02;
constexpr double kAlignmentVelocityToleranceRadPerSec = 0.05;
constexpr std::chrono::milliseconds kAlignmentDwell{200};
}  // namespace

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
            if (!uses_local_ready_controller()) {
              std::lock_guard<std::mutex> lock(joint_samples_mutex_);
              follower_robot_state_ = msg;
            }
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

  leader_joint_state_subscriber_ = c.create_subscription<JointState>(
      "/" + paired_leader_namespace + "/diana/joint_states",
      rclcpp::SensorDataQoS(),
      [this](JointState::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(joint_samples_mutex_);
        leader_joint_state_ = msg;
      },
      options);

  leader_list_controllers_client_ = c.create_client<ListControllers>(
      "/" + paired_leader_namespace + "/controller_manager/list_controllers",
      rclcpp::ServicesQoS().get_rmw_qos_profile(), c.client_callback_group_);
}

bool DianaRobot::uses_local_ready_controller() const {
  return !leader_ready_client_;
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
  if (pair_stopping_ || handover_deadline_) {
    return false;
  }
  if (c.current_state_ == CoordinatorState::READY ||
      c.current_state_ == CoordinatorState::AUTORECOVERY) {
    return true;
  }
  if (c.current_state_ != CoordinatorState::IDLE ||
      !c.is_hardware_interface_active() ||
      c.is_controller_active(c.ready_controller_name_).value_or(true) ||
      c.is_controller_active(c.operating_controller_name_).value_or(true)) {
    RCLCPP_WARN(c.get_logger(), "Follower is not confirmed ready to wait");
    return false;
  }
  if (!leader_ready_client_->service_is_ready()) {
    RCLCPP_ERROR(c.get_logger(), "Leader get_ready service unavailable");
    return false;
  }
  pair_ready_confirmed_ = false;
  pair_stop_confirmed_ = false;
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
  }
  pair_ready_confirmed_ = response->success;
  return pair_ready_confirmed_;
}

bool DianaRobot::before_syncing() {
  auto& c = coordinator_;
  if (uses_local_ready_controller()) {
    return true;
  }
  if (pair_stopping_) {
    return false;
  }
  if (c.current_state_ != CoordinatorState::READY) {
    return true;
  }

  if (!pair_ready_confirmed_ || !homing_finished(*leader_ready_parameters_)) {
    RCLCPP_WARN(c.get_logger(), "Leader must finish homing before sync");
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(joint_samples_mutex_);
    if (!leader_joint_state_ || !is_fresh_joint_state(*leader_joint_state_)) {
      RCLCPP_WARN(c.get_logger(), "Waiting for fresh leader joint states");
      return false;
    }
  }
  if (!c.is_hardware_interface_active() ||
      c.is_controller_active(c.ready_controller_name_).value_or(true)) {
    RCLCPP_WARN(c.get_logger(), "Follower hardware is not ready to sync");
    return false;
  }

  const auto follower_active = c.is_controller_active(c.operating_controller_name_);
  if (follower_controller_state_ != "INACTIVE" ||
      !follower_active.has_value() || *follower_active) {
    RCLCPP_WARN(c.get_logger(), "Follower controller is not confirmed inactive");
    return false;
  }

  return true;
}

void DianaRobot::after_syncing() {
  if (uses_local_ready_controller()) {
    return;
  }

  pair_ready_confirmed_ = false;
  follower_controller_state_.clear();
  aligned_since_.reset();
  handover_deadline_ = Clock::now() + std::chrono::seconds(30);
}

bool DianaRobot::handle_controller_state(const std_msgs::msg::String& msg) {
  if (!leader_start_client_) {
    return false;
  }

  auto& c = coordinator_;
  std::lock_guard<std::mutex> lock(c.state_mutex_);
  follower_controller_state_ = msg.data;
  return true;
}

bool DianaRobot::is_fresh_joint_state(const JointState& state) const {
  if (state.position.size() != kJointCount) {
    return false;
  }

  const auto now = coordinator_.now();
  const rclcpp::Time stamp(state.header.stamp, now.get_clock_type());
  const double age_seconds = (now - stamp).seconds();
  return stamp.nanoseconds() != 0 && age_seconds >= 0.0 &&
         age_seconds <= kJointStateMaxAgeSeconds &&
         std::all_of(state.position.begin(), state.position.end(),
                     [](double position) { return std::isfinite(position); });
}

bool DianaRobot::follower_is_aligned() {
  std::lock_guard<std::mutex> lock(joint_samples_mutex_);
  if (follower_controller_state_ != "FOLLOWING" || !leader_joint_state_ ||
      !follower_robot_state_ || !is_fresh_joint_state(*leader_joint_state_)) {
    aligned_since_.reset();
    return false;
  }

  const auto& follower = follower_robot_state_->measured_joint_state;
  if (!is_fresh_joint_state(follower) || follower.velocity.size() != kJointCount) {
    aligned_since_.reset();
    return false;
  }

  for (std::size_t i = 0; i < kJointCount; ++i) {
    const double error = follower.position[i] - leader_joint_state_->position[i];
    const double velocity = follower.velocity[i];
    if (std::abs(error) > kAlignmentPositionToleranceRad || !std::isfinite(velocity) ||
        std::abs(velocity) > kAlignmentVelocityToleranceRadPerSec) {
      aligned_since_.reset();
      return false;
    }
  }

  const auto now = Clock::now();
  if (!aligned_since_) {
    aligned_since_ = now;
  }
  return now - *aligned_since_ >= kAlignmentDwell;
}

void DianaRobot::monitor() {
  auto& c = coordinator_;
  const char* failure = nullptr;

  {
    std::lock_guard<std::mutex> lock(c.state_mutex_);
    if (pair_stopping_) {
      return;
    }
    if (handover_deadline_) {
      if (c.current_state_ != CoordinatorState::SYNCING ||
          follower_controller_state_ == "INACTIVE") {
        failure = "Follower synchronization was interrupted";
      } else if (leader_start_request_ &&
                 leader_start_request_->wait_for(std::chrono::seconds(0)) ==
                     std::future_status::ready) {
        const auto response = leader_start_request_->get();
        leader_start_request_.reset();

        if (!response->success) {
          RCLCPP_ERROR(c.get_logger(), "Leader start_operating: %s",
                       response->message.c_str());
          failure = "Leader controller switch failed";
        } else if (follower_controller_state_ != "FOLLOWING" ||
                   !c.is_controller_active(c.operating_controller_name_).value_or(false)) {
          failure = "Follower stopped following during the leader switch";
        } else {
          handover_deadline_.reset();
          c.current_state_ = CoordinatorState::FOLLOWING;
          c.publish_state();
          RCLCPP_INFO(c.get_logger(), "Diana pair is following with force feedback");
        }
      } else if (Clock::now() >= *handover_deadline_) {
        failure = "Timed out waiting for the Diana force-feedback handover";
      } else if (!leader_start_request_ &&
                 follower_is_aligned() &&
                 leader_start_client_->service_is_ready()) {
        leader_start_request_.emplace(
            leader_start_client_->async_send_request(
                std::make_shared<Trigger::Request>()));

        const auto switch_timeout = std::max(
            c.service_timeout_,
            c.kSwitchControllerHardwareTimeout + c.kSwitchControllerResponseMargin);
        handover_deadline_ = Clock::now() + switch_timeout +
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

bool DianaRobot::leader_motion_controllers_inactive() {
  auto& c = coordinator_;
  if (!leader_list_controllers_client_->service_is_ready()) {
    return false;
  }

  auto request = std::make_shared<ListControllers::Request>();
  auto result = leader_list_controllers_client_->async_send_request(request);
  if (result.wait_for(c.service_timeout_) != std::future_status::ready) {
    leader_list_controllers_client_->remove_pending_request(result.request_id);
    return false;
  }

  const auto response = result.get();
  return std::none_of(response->controller.begin(), response->controller.end(),
                      [](const auto& controller) {
                        return controller.state == "active" &&
                               (!controller.claimed_interfaces.empty() ||
                                controller.name == "move_to_position_controller" ||
                                controller.name == "joint_leader_controller");
                      });
}

bool DianaRobot::stop() {
  if (!leader_stop_client_) {
    return RobotBackend::stop();
  }

  auto& c = coordinator_;
  {
    std::lock_guard<std::mutex> lock(c.state_mutex_);
    if (c.current_state_ == CoordinatorState::IDLE && pair_stop_confirmed_) {
      return true;
    }
    if (pair_stopping_) {
      return false;
    }
    pair_stopping_ = true;
    cancel_request(leader_ready_client_, leader_ready_request_);
    cancel_request(leader_start_client_, leader_start_request_);
    handover_deadline_.reset();
    aligned_since_.reset();
    pair_ready_confirmed_ = false;
  }

  std::optional<PendingTrigger> leader_stop;
  if (leader_stop_client_->service_is_ready()) {
    leader_stop.emplace(
        leader_stop_client_->async_send_request(std::make_shared<Trigger::Request>()));
  }

  const bool follower_stop_ok = deactivate_active_motion_controllers();
  bool leader_stop_ok = false;
  if (leader_stop &&
      leader_stop->wait_for(c.service_timeout_) == std::future_status::ready) {
    leader_stop_ok = leader_stop->get()->success && leader_motion_controllers_inactive();
    leader_stop.reset();
  } else {
    cancel_request(leader_stop_client_, leader_stop);
  }

  {
    std::lock_guard<std::mutex> lock(c.state_mutex_);
    pair_stopping_ = false;
    pair_stop_confirmed_ = leader_stop_ok && follower_stop_ok;
    if (pair_stop_confirmed_) {
      c.current_state_ = CoordinatorState::IDLE;
      c.last_robot_state_ns_.store(0, std::memory_order_relaxed);
      c.publish_state();
    }
  }

  if (!leader_stop_ok || !follower_stop_ok) {
    RCLCPP_ERROR(c.get_logger(), "Diana pair stop did not complete successfully");
  }
  return leader_stop_ok && follower_stop_ok;
}

}  // namespace controller_coordinator
