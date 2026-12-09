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

#include "controller_coordinator/controller_coordinator.hpp"

#include <chrono>
#include <limits>
#include <lifecycle_msgs/msg/state.hpp>
#include <thread>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace controller_coordinator {

std::string to_string(CoordinatorState state) {
  switch (state) {
    case CoordinatorState::IDLE:
      return "IDLE";
    case CoordinatorState::READY:
      return "READY";
    case CoordinatorState::SYNCING:
      return "SYNCING";
    case CoordinatorState::FOLLOWING:
      return "FOLLOWING";
    case CoordinatorState::AUTORECOVERY:
      return "AUTORECOVERY";
    default:
      return "UNKNOWN";
  }
}

ControllerCoordinator::ControllerCoordinator(
    const rclcpp::NodeOptions& options)
    : Node("controller_coordinator", options),
      current_state_(CoordinatorState::IDLE) {
  client_callback_group_ =
      this->create_callback_group(
          rclcpp::CallbackGroupType::MutuallyExclusive);

  service_callback_group_ =
      this->create_callback_group(
          rclcpp::CallbackGroupType::MutuallyExclusive);

  robot_state_callback_group_ =
      this->create_callback_group(
          rclcpp::CallbackGroupType::MutuallyExclusive);

  declare_parameters();

  auto selection = create_robot_backend(
      *this, robot_family_, robot_type_);

  robot_family_ = std::move(selection.family);
  robot_type_ = std::move(selection.robot_type);
  robot_ = std::move(selection.backend);

  initialize_service_clients();
  robot_->initialize();

  initialize_service_servers();
  initialize_controller_state_subscriber();

  auto qos =
      rclcpp::QoS(rclcpp::KeepLast(1)).transient_local();

  state_publisher_ =
      this->create_publisher<std_msgs::msg::String>(
          "~/state", qos);

  controller_monitor_timer_ =
      this->create_wall_timer(
          std::chrono::duration<double>(
              1.0 / monitor_rate_hz_),
          std::bind(
              &ControllerCoordinator::monitor_operating_controller,
              this));

  state_publish_timer_ =
      this->create_wall_timer(
          std::chrono::duration<double>(
              1.0 / monitor_rate_hz_),
          [this]() {
            publish_state();
          });

  auto robot_state_monitor_period =
      std::max(
          kMinRobotStateMonitorPeriod,
          robot_state_stale_timeout_ms_ / 2);

  robot_state_monitor_timer_ =
      this->create_wall_timer(
          robot_state_monitor_period,
          std::bind(
              &ControllerCoordinator::check_robot_state_staleness,
              this),
          robot_state_callback_group_);

  publish_state();

  RCLCPP_INFO(
      this->get_logger(),
      "Controller Coordinator initialized in IDLE state");
}

ControllerCoordinator::~ControllerCoordinator() {
  if (controller_monitor_timer_) {
    controller_monitor_timer_->cancel();
  }

  if (state_publish_timer_) {
    state_publish_timer_->cancel();
  }

  if (robot_state_monitor_timer_) {
    robot_state_monitor_timer_->cancel();
  }

  transition_to_idle();

  RCLCPP_INFO(
      this->get_logger(),
      "Controller Coordinator shutting down");
}

CoordinatorState ControllerCoordinator::get_state() const {
  return current_state_;
}

bool ControllerCoordinator::requires_stop_before_shutdown() const {
  return robot_->requires_stop_before_shutdown();
}

void ControllerCoordinator::declare_parameters() {
  this->declare_parameter("robot_family", "franka");
  this->declare_parameter("robot_type", "");
  this->declare_parameter("ready_controller", "ready_controller");
  this->declare_parameter("operating_controller", "operating_controller");
  this->declare_parameter("use_arm_leader_controller", true);
  this->declare_parameter("controller_manager_namespace", "/controller_manager");
  this->declare_parameter("monitor_rate_hz", 10.0);
  this->declare_parameter("service_timeout_ms",
                           static_cast<int>(kDefaultServiceTimeout.count()));
  this->declare_parameter("autorecovery_timeout_ms",
                           static_cast<int>(kDefaultAutorecoveryTimeout.count()));
  this->declare_parameter("robot_state_stale_timeout_ms",
                           static_cast<int>(kDefaultRobotStateStaleTimeout.count()));

  robot_family_ = this->get_parameter("robot_family").as_string();
  robot_type_ = this->get_parameter("robot_type").as_string();

  ready_controller_name_ = this->get_parameter("ready_controller").as_string();
  operating_controller_name_ = this->get_parameter("operating_controller").as_string();
  use_arm_leader_controller_ = this->get_parameter("use_arm_leader_controller").as_bool();
  controller_manager_namespace_ = this->get_parameter("controller_manager_namespace").as_string();
  monitor_rate_hz_ = this->get_parameter("monitor_rate_hz").as_double();
  service_timeout_ = std::chrono::milliseconds(this->get_parameter("service_timeout_ms").as_int());
  autorecovery_timeout_ =
      std::chrono::milliseconds(this->get_parameter("autorecovery_timeout_ms").as_int());
  robot_state_stale_timeout_ms_ =
      std::chrono::milliseconds(this->get_parameter("robot_state_stale_timeout_ms").as_int());

  RCLCPP_INFO(this->get_logger(), "Controller manager namespace: %s", controller_manager_namespace_.c_str());
  RCLCPP_INFO(this->get_logger(), "Ready controller: %s", ready_controller_name_.c_str());
  RCLCPP_INFO(this->get_logger(), "Operating controller: %s", operating_controller_name_.c_str());
  RCLCPP_INFO(this->get_logger(), "Autorecovery timeout: %ld ms", autorecovery_timeout_.count());
  RCLCPP_INFO(this->get_logger(), "Robot state stale timeout: %ld ms",
              robot_state_stale_timeout_ms_.count());
}

void ControllerCoordinator::initialize_service_clients() {
  const std::string switch_service =
      controller_manager_namespace_ + "/switch_controller";

  const std::string list_service =
      controller_manager_namespace_ + "/list_controllers";

  const std::string components_service =
      controller_manager_namespace_ +
      "/list_hardware_components";

  const std::string component_state_service =
      controller_manager_namespace_ +
      "/set_hardware_component_state";

  RCLCPP_INFO(
      this->get_logger(),
      "Waiting for switch controller service: %s",
      switch_service.c_str());

  RCLCPP_INFO(
      this->get_logger(),
      "Waiting for list controllers service: %s",
      list_service.c_str());

  switch_controller_client_ =
      this->create_client<
          controller_manager_msgs::srv::SwitchController>(
          switch_service,
          rclcpp::ServicesQoS().get_rmw_qos_profile(),
          client_callback_group_);

  list_controllers_client_ =
      this->create_client<
          controller_manager_msgs::srv::ListControllers>(
          list_service,
          rclcpp::ServicesQoS().get_rmw_qos_profile(),
          client_callback_group_);

  list_hardware_components_client_ =
      this->create_client<
          controller_manager_msgs::srv::ListHardwareComponents>(
          components_service,
          rclcpp::ServicesQoS().get_rmw_qos_profile(),
          client_callback_group_);

  set_hardware_component_state_client_ =
      this->create_client<
          controller_manager_msgs::srv::SetHardwareComponentState>(
          component_state_service,
          rclcpp::ServicesQoS().get_rmw_qos_profile(),
          client_callback_group_);

  if (!switch_controller_client_->wait_for_service(
          service_timeout_)) {
    RCLCPP_WARN(
        this->get_logger(),
        "Switch controller service not yet available: %s",
        switch_service.c_str());
  }

  if (!list_controllers_client_->wait_for_service(
          service_timeout_)) {
    RCLCPP_WARN(
        this->get_logger(),
        "List controllers service not yet available: %s",
        list_service.c_str());
  }
}

void ControllerCoordinator::initialize_service_servers() {
  get_ready_service_ = this->create_service<std_srvs::srv::Trigger>(
      "~/get_ready", std::bind(&ControllerCoordinator::handle_get_ready, this,
                               std::placeholders::_1, std::placeholders::_2),
      rclcpp::ServicesQoS().get_rmw_qos_profile(), service_callback_group_);

  start_operating_service_ = this->create_service<std_srvs::srv::Trigger>(
      "~/start_operating", std::bind(&ControllerCoordinator::handle_start_operating, this,
                                     std::placeholders::_1, std::placeholders::_2),
      rclcpp::ServicesQoS().get_rmw_qos_profile(), service_callback_group_);

  stop_service_ = this->create_service<std_srvs::srv::Trigger>(
      "~/stop", std::bind(&ControllerCoordinator::handle_stop, this, std::placeholders::_1,
                          std::placeholders::_2),
      rclcpp::ServicesQoS().get_rmw_qos_profile(), service_callback_group_);

  autorecover_service_ = this->create_service<std_srvs::srv::Trigger>(
      "~/start_autorecovery", std::bind(&ControllerCoordinator::handle_start_autorecovery, this,
                                 std::placeholders::_1, std::placeholders::_2),
      rclcpp::ServicesQoS().get_rmw_qos_profile(), service_callback_group_);
}

void ControllerCoordinator::initialize_controller_state_subscriber() {
  std::string controller_state_topic = operating_controller_name_ + "/state";

  auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local();
  controller_state_subscriber_ = this->create_subscription<std_msgs::msg::String>(
      controller_state_topic, qos,
      std::bind(&ControllerCoordinator::on_controller_state_received, this, std::placeholders::_1));

  RCLCPP_INFO(this->get_logger(), "Subscribed to sync state topic: %s", controller_state_topic.c_str());
}

void ControllerCoordinator::on_robot_mode_received(
    bool is_reflex) {
  last_robot_state_ns_.store(
      std::chrono::steady_clock::now()
          .time_since_epoch()
          .count(),
      std::memory_order_relaxed);

  if (!is_reflex) {
    return;
  }

  robot_->on_reflex();
}

void ControllerCoordinator::publish_state() {
  auto msg = std_msgs::msg::String();
  msg.data = to_string(current_state_);
  state_publisher_->publish(msg);
}

void ControllerCoordinator::handle_get_ready(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  response->success = transition_to_ready();
  response->message =
      response->success ? "Transitioned to READY state" : "Failed to transition to READY state";
  RCLCPP_INFO(this->get_logger(), "%s", response->message.c_str());
}

void ControllerCoordinator::handle_start_operating(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  response->success = transition_to_syncing();
  response->message = response->success ? "Transitioned to SYNCING state"
                                        : "Failed to transition to SYNCING state";
  RCLCPP_INFO(this->get_logger(), "%s", response->message.c_str());
}

void ControllerCoordinator::handle_stop(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  response->success = transition_to_idle();
  response->message =
      response->success ? "Transitioned to IDLE state" : "Failed to transition to IDLE state";
  RCLCPP_INFO(this->get_logger(), "%s", response->message.c_str());
}

void ControllerCoordinator::handle_start_autorecovery(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  robot_->request_autorecovery(*response);
}

bool ControllerCoordinator::transition_to_ready() {
  std::unique_lock<std::mutex> lock(state_mutex_);
  if (!robot_->before_ready()) {
    return false;
  }

  if (current_state_ == CoordinatorState::READY) {
    RCLCPP_DEBUG(this->get_logger(), "Already in READY state");
    return true;
  }

  if (current_state_ == CoordinatorState::AUTORECOVERY) {
    RCLCPP_INFO(this->get_logger(),
                "get_ready called during AUTORECOVERY — recovery is already in progress.");
    return false;
  }

  RCLCPP_INFO(this->get_logger(), "Transitioning %s -> READY", to_string(current_state_).c_str());

  if (!switch_controller_client_->wait_for_service(service_timeout_) ||
      !list_controllers_client_->wait_for_service(service_timeout_)) {
    RCLCPP_ERROR(this->get_logger(), "Controller manager service is not available");
    return false;
  }

  const bool use_local_ready = use_arm_leader_controller_;
  if (use_local_ready &&
      (current_state_ == CoordinatorState::FOLLOWING ||
       current_state_ == CoordinatorState::SYNCING)) {
    // Deactivate the operating controller and activate the ready controller.
    if (!switch_controllers({ready_controller_name_}, {operating_controller_name_}, false)) {
      RCLCPP_ERROR(this->get_logger(), "Failed to switch from operating to ready controller");
      return false;
    }
  } else if (use_local_ready) {
    if (!wait_for_controller_loaded(ready_controller_name_)) {
      return false;
    }

    auto already_active = is_controller_active(ready_controller_name_);
    if (already_active.has_value() && already_active.value()) {
      RCLCPP_DEBUG(this->get_logger(), "Ready controller '%s' is already active, skipping switch",
                  ready_controller_name_.c_str());
    } else {
      if (!switch_controllers({ready_controller_name_}, {})) {
        RCLCPP_ERROR(this->get_logger(), "Failed to activate ready controller");
        return false;
      }
    }
  }

  if (!robot_->after_ready()) {
    return false;
  }
  current_state_ = CoordinatorState::READY;
  publish_state();
  return true;
}

bool ControllerCoordinator::transition_to_syncing() {
  std::unique_lock<std::mutex> lock(state_mutex_);
  if (!robot_->before_syncing()) {
    return false;
  }

  if (current_state_ == CoordinatorState::SYNCING || current_state_ == CoordinatorState::FOLLOWING) {
    RCLCPP_DEBUG(this->get_logger(), "Already in %s state", to_string(current_state_).c_str());
    return true;
  }
  if (current_state_ != CoordinatorState::READY) {
    RCLCPP_WARN(this->get_logger(), "Can only start operating from READY state. Current state: %s",
                to_string(current_state_).c_str());
    return false;
  }

  RCLCPP_INFO(this->get_logger(), "Transitioning READY -> SYNCING");

  if (!switch_controller_client_->wait_for_service(service_timeout_) ||
      !list_controllers_client_->wait_for_service(service_timeout_)) {
    RCLCPP_ERROR(this->get_logger(), "Controller manager service is not available");
    return false;
  }

  const bool use_local_ready = use_arm_leader_controller_;
  std::vector<std::string> deactivate_controllers;
  if (use_local_ready) {
    deactivate_controllers.push_back(ready_controller_name_);
  }
  if (!switch_controllers({operating_controller_name_}, deactivate_controllers)) {
    RCLCPP_ERROR(this->get_logger(), "Failed to switch to operating controller");
    return false;
  }

  // If the controller already reported FOLLOWING (e.g. sync_after_activation is disabled),
  // transition directly to FOLLOWING without publishing the transient SYNCING state.
  if (last_controller_state_ == "FOLLOWING") {
    current_state_ = CoordinatorState::FOLLOWING;
  } else {
    current_state_ = CoordinatorState::SYNCING;
  }
  publish_state();
  return true;
}

void ControllerCoordinator::transition_to_following() {
  RCLCPP_INFO(this->get_logger(), "Transitioning SYNCING -> FOLLOWING");
  std::lock_guard<std::mutex> lock(state_mutex_);
  current_state_ = CoordinatorState::FOLLOWING;
  publish_state();
}

void ControllerCoordinator::on_controller_state_received(
    const std_msgs::msg::String& msg) {
  std::unique_lock<std::mutex> lock(state_mutex_);

  last_controller_state_ = msg.data;

  const bool should_follow =
      current_state_ == CoordinatorState::SYNCING &&
      msg.data == "FOLLOWING";

  lock.unlock();

  if (should_follow) {
    transition_to_following();
  }
}

bool ControllerCoordinator::transition_to_idle() {
  return robot_->stop();
}

bool ControllerCoordinator::switch_controllers(
    const std::vector<std::string>& activate_controllers,
    const std::vector<std::string>& deactivate_controllers,
    bool strict) {
  auto request = std::make_shared<controller_manager_msgs::srv::SwitchController::Request>();
  request->activate_controllers = activate_controllers;
  request->deactivate_controllers = deactivate_controllers;
  request->strictness = strict ? 2 : 1;
  request->activate_asap = true;
  request->timeout = rclcpp::Duration(kSwitchControllerHardwareTimeout);

  auto future = switch_controller_client_->async_send_request(request);

  // Wait at least as long as the server-side hardware timeout embedded above, plus a margin, so we
  // don't declare a timeout for a request the server is still legitimately working on.
  auto client_wait_timeout =
      std::max(service_timeout_, kSwitchControllerHardwareTimeout + kSwitchControllerResponseMargin);
  if (future.wait_for(client_wait_timeout) != std::future_status::ready) {
    RCLCPP_ERROR(this->get_logger(), "Switch controller service call timed out");
    return false;
  }

  auto result = future.get();
  if (!result->ok) {
    RCLCPP_ERROR(this->get_logger(), "Switch controller service call failed");
    return false;
  }

  return true;
}

std::optional<bool> ControllerCoordinator::is_controller_active(const std::string& controller_name) {
  auto request = std::make_shared<controller_manager_msgs::srv::ListControllers::Request>();
  auto future = list_controllers_client_->async_send_request(request);

  if (future.wait_for(service_timeout_) != std::future_status::ready) {
    RCLCPP_WARN(this->get_logger(), "List controllers service call timed out, skipping monitor cycle");
    return std::nullopt;  // Unknown — don't act on this
  }

  auto result = future.get();
  for (const auto& controller : result->controller) {
    if (controller.name == controller_name) {
      return controller.state == "active";
    }
  }

  return false;  // Confirmed not present / not active
}

bool ControllerCoordinator::is_controller_loaded(const std::string& controller_name,
                                                         std::chrono::milliseconds timeout) {
  auto request = std::make_shared<controller_manager_msgs::srv::ListControllers::Request>();
  auto future = list_controllers_client_->async_send_request(request);

  if (future.wait_for(timeout) != std::future_status::ready) {
    RCLCPP_WARN(this->get_logger(), "List controllers service call timed out");
    return false;
  }

  auto result = future.get();
  for (const auto& controller : result->controller) {
    if (controller.name == controller_name) {
      return true;
    }
  }
  return false;
}

bool ControllerCoordinator::wait_for_controller_loaded(
    const std::string& controller_name, std::chrono::milliseconds total_timeout) {
  RCLCPP_INFO(this->get_logger(), "Waiting for controller '%s' to be loaded...", controller_name.c_str());
  // Use a short per-call timeout so multiple retries fit within the total budget.
  auto deadline = std::chrono::steady_clock::now() + total_timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (is_controller_loaded(controller_name, kControllerLoadPerCallTimeout)) {
      RCLCPP_INFO(this->get_logger(), "Controller '%s' is loaded", controller_name.c_str());
      return true;
    }
    std::this_thread::sleep_for(kControllerLoadPollInterval);
  }
  RCLCPP_ERROR(this->get_logger(), "Timed out waiting for controller '%s' to be loaded", controller_name.c_str());
  return false;
}

bool ControllerCoordinator::is_controller_manager_available(
    std::chrono::milliseconds probe_timeout) {
  auto request = std::make_shared<controller_manager_msgs::srv::ListControllers::Request>();
  auto future = list_controllers_client_->async_send_request(request);
  return future.wait_for(probe_timeout) == std::future_status::ready;
}

//add
bool ControllerCoordinator::is_hardware_interface_active(std::chrono::milliseconds probe_timeout) {
//add
  auto request =
      std::make_shared<controller_manager_msgs::srv::ListHardwareComponents::Request>();
  auto future = list_hardware_components_client_->async_send_request(request);

  if (future.wait_for(probe_timeout) != std::future_status::ready) {
    RCLCPP_WARN(this->get_logger(),
                "list_hardware_components service call timed out, assuming interface inactive");
    return false;
  }

  auto result = future.get();
  bool matched = false;

  for (const auto& component : result->component) {
//add
    if (!robot_->matches_hardware_interface(component.name)) {
      continue;
    }
//add

    matched = true;

    if (component.state.id != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
      RCLCPP_DEBUG(this->get_logger(),
                   "Hardware component '%s' is not active (state id: %u)",
                   component.name.c_str(), component.state.id);
      return false;
    }
  }

  if (!matched) {
    RCLCPP_ERROR(this->get_logger(),
                 "No matching hardware interface found for '%s'",
                 robot_family_.c_str());
  }

  return matched;
}

bool ControllerCoordinator::reactivate_hardware_interface(std::chrono::milliseconds probe_timeout) {
  auto list_request =
      std::make_shared<controller_manager_msgs::srv::ListHardwareComponents::Request>();
  auto list_future = list_hardware_components_client_->async_send_request(list_request);

  if (list_future.wait_for(probe_timeout) != std::future_status::ready) {
    RCLCPP_ERROR(this->get_logger(),
                 "list_hardware_components service call timed out during reactivation");
    return false;
  }

  bool all_ok = true;
  bool matched = false;

  auto list_result = list_future.get();

  for (const auto& component : list_result->component) {
    if (!robot_->matches_hardware_interface(component.name)) {
      continue;
    }
    matched = true;

    if (component.state.id == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
      continue;
    }

    RCLCPP_INFO(this->get_logger(), "Reactivating hardware component '%s'",
                component.name.c_str());

    auto set_request =
        std::make_shared<controller_manager_msgs::srv::SetHardwareComponentState::Request>();
    set_request->name = component.name;
    set_request->target_state.id = lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE;
    set_request->target_state.label = "active";

    auto set_future = set_hardware_component_state_client_->async_send_request(set_request);

    if (set_future.wait_for(service_timeout_) != std::future_status::ready) {
      RCLCPP_ERROR(this->get_logger(),
                   "set_hardware_component_state service call timed out for '%s'",
                   component.name.c_str());
      all_ok = false;
      continue;
    }

    if (!set_future.get()->ok) {
      RCLCPP_ERROR(this->get_logger(),
                   "set_hardware_component_state failed for hardware component '%s'",
                   component.name.c_str());
      all_ok = false;
      continue;
    }

    RCLCPP_INFO(this->get_logger(), "Hardware component '%s' successfully reactivated",
                component.name.c_str());
  }
  if (!matched) {
    RCLCPP_ERROR(this->get_logger(),
                 "No matching hardware interface found for '%s'",
                 robot_family_.c_str());
    return false;
  }

  return all_ok;
}

void ControllerCoordinator::check_robot_state_staleness() {
  CoordinatorState state;

  {
    std::unique_lock<std::mutex> lock(
        state_mutex_, std::try_to_lock);

    if (!lock.owns_lock()) {
      return;
    }

    state = current_state_;
  }

  if (state != CoordinatorState::READY &&
      state != CoordinatorState::SYNCING &&
      state != CoordinatorState::FOLLOWING) {
    return;
  }

  const int64_t last_ns =
      last_robot_state_ns_.load(
          std::memory_order_relaxed);

  if (last_ns == 0) {
    return;
  }

  const int64_t now_ns =
      std::chrono::steady_clock::now()
          .time_since_epoch()
          .count();

  const auto elapsed =
      std::chrono::nanoseconds(now_ns - last_ns);

  if (elapsed <= robot_state_stale_timeout_ms_) {
    return;
  }

  std::lock_guard<std::mutex> lock(state_mutex_);

  if (current_state_ != state) {
    return;
  }

  robot_->on_state_stale();
}

void ControllerCoordinator::monitor_operating_controller() {
  robot_->monitor();
}

}  // namespace controller_coordinator
