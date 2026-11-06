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

#include <diana_follower_controllers/joint_follower_controller.hpp>

#include <Eigen/Eigen>
#include <hardware_interface/component_parser.hpp>
#include <urdf/model.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <exception>
#include <future>
#include <limits>
#include <string>
#include <type_traits>

namespace diana_follower_controllers
{
namespace
{
// Humble returns void; newer ros2_control releases report a failed write.
// Retain that check where available without changing the torque calculation.
template<typename Interface>
bool writeCommand(Interface & interface, double value)
{
  if constexpr (std::is_void_v<decltype(interface.set_value(value))>) {
    interface.set_value(value);
    return true;
  } else {
    return interface.set_value(value);
  }
}
}  // namespace

controller_interface::InterfaceConfiguration
JointFollowerController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(namespace_prefix_ + robot_type_ + "_joint" + std::to_string(i) + "/effort");
  }
  return config;
}

controller_interface::InterfaceConfiguration
JointFollowerController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(namespace_prefix_ + robot_type_ + "_joint" + std::to_string(i) +
                           "/position");
    config.names.push_back(namespace_prefix_ + robot_type_ + "_joint" + std::to_string(i) +
                           "/velocity");
  }
  return config;
}

controller_interface::return_type JointFollowerController::update(
  const rclcpp::Time & /*time*/,
  const rclcpp::Duration & period)
{
  updateJointStates_();
  Vector7d q_goal;
  Vector7d tau_d_calculated;

  const auto target = *target_buffer_.readFromRT();
  const bool target_joint_state_valid = target.valid;

  for (int i = 0; i < num_joints; ++i) {
    target_joint_state_[i] = target.position[i];
  }

  if (sync_after_activation_) {
    if (!motion_generator_initialized_) {
      // Diana 的初始化函数本身不检查目标有效性，
      // 因此在这里保持 Franka 等待有效目标的行为。
      motion_generator_initialized_ =
        target_joint_state_valid && initializeMotionGenerator_();

      if (!motion_generator_initialized_) {
        for (int i = 0; i < num_joints; ++i) {
          command_interfaces_[i].set_value(0.0);
        }

        return controller_interface::return_type::OK;
      }
    }

    if (!move_to_start_position_finished_) {
      auto trajectory_time = this->get_node()->now() - start_time_;
      auto motion_generator_output =
        motion_generator_->getDesiredJointPositions(trajectory_time);

      move_to_start_position_finished_ = motion_generator_output.second;
      q_goal = motion_generator_output.first;
    }
  }

  if (move_to_start_position_finished_ || !sync_after_activation_) {
    publishSyncState_("FOLLOWING");

    if (!target_joint_state_valid) {
      RCLCPP_FATAL(
        get_node()->get_logger(),
        "Timeout: No valid target joint states received!");
      rclcpp::shutdown();
    }

    for (int i = 0; i < num_joints; ++i) {
      q_goal(i) = target_joint_state_[i];
    }
  }

  const Vector7d q_input = q_goal;

  if (!advanceTargetTrajectory_(
        q_goal, period.seconds())) {
    return rejectTarget_("TARGET_TRAJECTORY_INVALID");
  }

  const Vector7d e1 = q_input - trajectory_position_;
  const Vector7d e2 = trajectory_position_ - q_;

  q_goal = trajectory_position_;

  tau_d_calculated = calculateTauDGains_(q_goal);

  for (int i = 0; i < num_joints; ++i) {
    command_interfaces_[i].set_value(tau_d_calculated(i));
  }

  return controller_interface::return_type::OK;
}

void JointFollowerController::jointStateCallback_(const sensor_msgs::msg::JointState msg)
{
  std::lock_guard<std::mutex> lock(target_callback_mutex_);

  TargetSample sample{};
  sample.received = std::chrono::steady_clock::now();

  sample.stamp_ns =
    static_cast<int64_t>(msg.header.stamp.sec) * 1000000000LL +
    msg.header.stamp.nanosec;

  // 1. 校验七轴数据、时间戳和输入来源
  sample.valid =
    msg.header.stamp.sec >= 0 &&
    msg.header.stamp.nanosec < 1000000000U &&
    msg.name.size() == 7 &&
    msg.position.size() == 7 &&
    sample.stamp_ns > last_accepted_stamp_ns_ &&
    msg.header.frame_id == expected_gello_frame_;

  if (sample.valid) {
    // 2. 与 Franka 相同：直接复制七轴目标位置
    // 不进行低通滤波、线性插值或速度平滑
    std::copy_n(
      msg.position.begin(),
      sample.position.size(),
      sample.position.begin());

    // 3. 保留 Diana3 的数据安全校验
    for (size_t i = 0; i < 7; ++i) {
      if (msg.name[i] !=
          robot_type_ + "_joint" + std::to_string(i + 1) ||
          !std::isfinite(sample.position[i]) ||
          (!relative_gello_ &&
           (sample.position[i] < joint_lower_[i] ||
            sample.position[i] > joint_upper_[i]))) {
        sample.valid = false;
        break;
      }
    }
  }

  sample.valid = sample.valid && targetFresh_(sample);

  if (sample.valid) {
    last_accepted_stamp_ns_ = sample.stamp_ns;
  } else if (accepting_targets_) {
    // 非法输入时维持原来的 Fail Closed 处理
    const bool first = !target_fault_.exchange(true);

    if (first) {
      const char * reason = "TARGET_STALE_OR_INVALID";

      if (msg.header.stamp.sec < 0 ||
          msg.header.stamp.nanosec >= 1000000000U) {
        reason = "TARGET_BAD_TIMESTAMP";
      } else if (msg.name.size() != 7 ||
                 msg.position.size() != 7) {
        reason = "TARGET_BAD_JOINT_COUNT";
      } else if (sample.stamp_ns <= last_accepted_stamp_ns_) {
        reason = "TARGET_NON_INCREASING_TIMESTAMP";
      } else if (msg.header.frame_id != expected_gello_frame_) {
        reason = "TARGET_FRAME_MISMATCH";
      } else {
        for (size_t i = 0; i < 7; ++i) {
          if (msg.name[i] !=
              robot_type_ + "_joint" + std::to_string(i + 1)) {
            reason = "TARGET_JOINT_NAME_MISMATCH";
            break;
          }
          if (!std::isfinite(msg.position[i])) {
            reason = "TARGET_NONFINITE";
            break;
          }
          if (!relative_gello_ &&
              (msg.position[i] < joint_lower_[i] ||
               msg.position[i] > joint_upper_[i])) {
            reason = "TARGET_JOINT_LIMIT";
            break;
          }
        }
      }

      RCLCPP_ERROR(
        get_node()->get_logger(),
        "FIRST_TARGET_FAULT reason=%s stamp_ns=%lld "
        "last_accepted_ns=%lld frame=%s names=%zu positions=%zu",
        reason,
        static_cast<long long>(sample.stamp_ns),
        static_cast<long long>(last_accepted_stamp_ns_),
        msg.header.frame_id.c_str(),
        msg.name.size(),
        msg.position.size());
    }
  }

  // 4. 将目标原样传递给实时控制线程
  target_buffer_.writeFromNonRT(sample);
}

CallbackReturn JointFollowerController::on_init()
{
  try {
    auto_declare<std::string>("robot_type", "");
    auto_declare<std::string>("target_joint_states_topic_name", "");
    auto_declare<bool>("sync_after_activation", false);
    auto_declare<bool>("relative_gello", false);
    auto_declare<std::string>("expected_gello_frame", "");
    auto_declare<double>("k_alpha", 0.99);
    // No physical operating limits are inferred from URDF maxima or Franka.
    auto_declare<std::vector<double>>("target_velocity_limits", {});
    auto_declare<std::vector<double>>("target_acceleration_limits", {});
    auto_declare<bool>("trajectory_limits_verified", false);
    auto_declare<std::vector<double>>("k_gains", {});
    auto_declare<std::vector<double>>("d_gains", {});
  } catch (const std::exception & e) {
    fprintf(stderr, "Exception thrown during init stage with message: %s \n", e.what());
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn JointFollowerController::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  robot_type_ = get_node()->get_parameter("robot_type").as_string();
  relative_gello_ = get_node()->get_parameter("relative_gello").as_bool();
  expected_gello_frame_ = get_node()->get_parameter("expected_gello_frame").as_string();
  if (expected_gello_frame_.empty()) {
    RCLCPP_ERROR(get_node()->get_logger(), "GELLO requires an explicit expected frame");
    return CallbackReturn::ERROR;
  }

  if (robot_type_ != "diana3") {
    RCLCPP_ERROR(get_node()->get_logger(), "This controller accepts only the Diana3 model");
    return CallbackReturn::ERROR;
  }
  namespace_prefix_ = get_node()->get_namespace();
  if (namespace_prefix_ == "/" || namespace_prefix_.empty()) {
    namespace_prefix_.clear();
  } else {
    // Remove leading slash and add trailing underscore
    namespace_prefix_ = namespace_prefix_.substr(1) + "_";
  }

  sync_after_activation_ = get_node()->get_parameter("sync_after_activation").as_bool();

  target_joint_states_topic_name_ =
    get_node()->get_parameter("target_joint_states_topic_name").as_string();

  auto k_gains = get_node()->get_parameter("k_gains").as_double_array();
  auto d_gains = get_node()->get_parameter("d_gains").as_double_array();
  auto k_alpha = get_node()->get_parameter("k_alpha").as_double();


  RCLCPP_INFO(get_node()->get_logger(),
              "Controller parameters: robot_type: %s, target_joint_states_topic_name: %s, sync_after_activation: "
              "%s, k_alpha: %f",
              robot_type_.c_str(), target_joint_states_topic_name_.c_str(),
              sync_after_activation_ ? "true" : "false", k_alpha);

  if (!validateGains_(k_gains, "k_gains") || !validateGains_(d_gains, "d_gains")) {
    return CallbackReturn::FAILURE;
  }

  for (int i = 0; i < num_joints; ++i) {
    d_gains_(i) = d_gains.at(i);
    k_gains_(i) = k_gains.at(i);
  }

  if (!std::isfinite(k_alpha) || k_alpha < 0.0 || k_alpha > 1.0) {
    RCLCPP_FATAL(get_node()->get_logger(),
                 "k_alpha should be in the range [0, 1]");
    return CallbackReturn::FAILURE;
  }

  k_alpha_ = k_alpha;
  trajectory_limits_verified_ = false;
  const auto velocity = get_node()->get_parameter("target_velocity_limits").as_double_array();
  const auto acceleration = get_node()->get_parameter("target_acceleration_limits").as_double_array();
  if (!velocity.empty() || !acceleration.empty()) {
    if (velocity.size() != 7 || acceleration.size() != 7) {
      RCLCPP_ERROR(get_node()->get_logger(), "Trajectory limits require seven velocities and accelerations");
      return CallbackReturn::ERROR;
    }
    for (size_t i = 0; i < 7; ++i) {
      // Target-trajectory bound; the Task's measured-speed stop guard is separate.
      if (!std::isfinite(velocity[i]) || velocity[i] <= 0.0 || velocity[i] > 80.00 ||
          !std::isfinite(acceleration[i]) || acceleration[i] <= 0.0) {
        RCLCPP_ERROR(get_node()->get_logger(), "Invalid trajectory limits; target velocity must be in (0, 80] rad/s");
        return CallbackReturn::ERROR;
      }
      target_velocity_limits_(i) = velocity[i];
      target_acceleration_limits_(i) = acceleration[i];
    }
    trajectory_limits_verified_ = get_node()->get_parameter("trajectory_limits_verified").as_bool();
  }
  if (!trajectory_limits_verified_) {
    RCLCPP_WARN(get_node()->get_logger(),
      "ACTIVATION_BLOCKED: Diana3 trajectory velocity/acceleration limits lack verification");
  }


  dq_filtered_.setZero();

  auto parameters_client =
    std::make_shared<rclcpp::AsyncParametersClient>(get_node(), "robot_state_publisher");
  if (!parameters_client->wait_for_service(std::chrono::seconds(5))) {
    RCLCPP_ERROR(get_node()->get_logger(), "robot_state_publisher parameter service unavailable");
    return CallbackReturn::ERROR;
  }

  auto future = parameters_client->get_parameters({"robot_description"});
  if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    RCLCPP_ERROR(get_node()->get_logger(), "Timed out reading robot_description");
    return CallbackReturn::ERROR;
  }
  auto result = future.get();
  if (!result.empty()) {
    robot_description_ = result[0].value_to_string();
  } else {
    RCLCPP_ERROR(get_node()->get_logger(), "Failed to get robot_description parameter.");
  }

  try {
    urdf::Model model;
    if (!model.initString(robot_description_) || model.getName() != robot_type_) {
      throw std::runtime_error("Missing or mismatched Diana3 URDF");
    }
    const auto hardware = hardware_interface::parse_control_resources_from_urdf(robot_description_);
    for (size_t i = 0; i < 7; ++i) {
      const auto name = namespace_prefix_ + robot_type_ + "_joint" + std::to_string(i + 1);
      const auto joint = model.getJoint(name);
      if (!joint || joint->type != urdf::Joint::REVOLUTE || !joint->limits ||
          !std::isfinite(joint->limits->lower) || !std::isfinite(joint->limits->upper) ||
          joint->limits->lower >= joint->limits->upper) {
        throw std::runtime_error("Missing or invalid URDF position limits for " + name);
      }
      joint_lower_[i] = joint->limits->lower;
      joint_upper_[i] = joint->limits->upper;
      bool found = false;
      for (const auto & component : hardware) {
        for (const auto & control_joint : component.joints) {
          if (control_joint.name != name) {continue;}
          bool effort = false, position = false, velocity = false;
          for (const auto & interface : control_joint.command_interfaces) {
            effort = effort || interface.name == "effort";
          }
          for (const auto & interface : control_joint.state_interfaces) {
            position = position || interface.name == "position";
            velocity = velocity || interface.name == "velocity";
          }
          if (found || !effort || !position || !velocity) {
            throw std::runtime_error("Invalid or duplicate control interfaces for " + name);
          }
          found = true;
        }
      }
      if (!found) {throw std::runtime_error("Missing control joint " + name);}
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_node()->get_logger(), "Joint limit configuration rejected: %s", e.what());
    return CallbackReturn::ERROR;
  }

  target_joint_state_subscriber_ = get_node()->create_subscription<sensor_msgs::msg::JointState>(
          target_joint_states_topic_name_, 1,
    [this](const sensor_msgs::msg::JointState & msg) {jointStateCallback_(msg);});

  auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local();
  state_publisher_ = get_node()->create_publisher<std_msgs::msg::String>("~/state", qos);

  // Publish initial state without using the publishSyncState_ function due to its dedup check
  auto msg = std_msgs::msg::String();
  msg.data = current_state_;
  state_publisher_->publish(msg);

  return CallbackReturn::SUCCESS;
}

CallbackReturn JointFollowerController::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  std::lock_guard<std::mutex> lock(target_callback_mutex_);
  const auto target = *target_buffer_.readFromNonRT();
  if (!trajectory_limits_verified_) {
    RCLCPP_ERROR(get_node()->get_logger(), "ACTIVATION_BLOCKED: unverified trajectory limits");
    return CallbackReturn::ERROR;
  }
  if (command_interfaces_.size() != 7 || state_interfaces_.size() != 14) {
    RCLCPP_ERROR(get_node()->get_logger(), "Activation requires seven effort and fourteen state interfaces");
    return CallbackReturn::ERROR;
  }
  for (size_t i = 0; i < 7; ++i) {
    const auto name = namespace_prefix_ + robot_type_ + "_joint" + std::to_string(i + 1);
    if (command_interfaces_[i].get_name() != name + "/effort" ||
        state_interfaces_[2 * i].get_name() != name + "/position" ||
        state_interfaces_[2 * i + 1].get_name() != name + "/velocity") {
      RCLCPP_ERROR(get_node()->get_logger(), "Activation rejected misordered hardware interfaces");
      return CallbackReturn::ERROR;
    }
  }
  updateJointStates_();
  if (!targetFresh_(target) || !withinJointLimits_(q_) || !dq_.allFinite()) {
    RCLCPP_ERROR(get_node()->get_logger(), "Activation requires fresh seven-axis input and valid state");
    return CallbackReturn::ERROR;
  }
  robot_reference_ = q_;
  gello_reference_ = target.position;
  reference_valid_ = true;
  target_fault_.store(false);
  accepting_targets_ = true;
  // Seed damping and the trajectory from actual state, not an assumed rest state.
  if ((dq_.cwiseAbs().array() > target_velocity_limits_.array()).any()) {
    accepting_targets_ = false;
    return CallbackReturn::ERROR;
  }
  dq_filtered_ = dq_;
  trajectory_position_ = q_;
  trajectory_velocity_ = dq_;
  trajectory_valid_ = true;
  move_to_start_position_finished_ = false;
  motion_generator_initialized_ = false;

  publishSyncState_(sync_after_activation_ ? "SYNCING" : "FOLLOWING");

  return CallbackReturn::SUCCESS;
}

CallbackReturn JointFollowerController::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  std::lock_guard<std::mutex> lock(target_callback_mutex_);
  accepting_targets_ = false;
  reference_valid_ = false;
  trajectory_valid_ = false;
  target_buffer_.writeFromNonRT(TargetSample{});
  // Keep the last stamp: reactivation cannot reuse an old or replayed target.
  publishSyncState_("INACTIVE");

  return CallbackReturn::SUCCESS;
}

bool JointFollowerController::advanceTargetTrajectory_(const Vector7d & desired, double dt)
{
  // The stale-input deadline also bounds a usable update interval. This is not a
  // certified scheduler watchdog or a guarantee about measured robot velocity.
  if (!trajectory_limits_verified_ || !trajectory_valid_ || !std::isfinite(dt) ||
      dt <= 0.0 || dt >= 0.5 || !withinJointLimits_(desired)) {
    return false;
  }
  Vector7d next_position, next_velocity;
  for (size_t i = 0; i < 7; ++i) {
    const double q = trajectory_position_(i), v = trajectory_velocity_(i);
    const double a = target_acceleration_limits_(i);
    const double vmax = target_velocity_limits_(i);
    if (!std::isfinite(q) || !std::isfinite(v) || !std::isfinite(a) || a <= 0.0 ||
        !std::isfinite(vmax) || vmax <= 0.0 || std::abs(v) > vmax) {
      return false;
    }
    const double error = desired(i) - q;
    const double distance = std::abs(error);
    const double roundoff = 32.0 * std::numeric_limits<double>::epsilon() *
      std::max(1.0, std::max(std::abs(q), std::abs(desired(i))));
    double vn, qn;
    if (distance <= roundoff && v * v / (2.0 * a) <= roundoff && std::abs(v) <= a * dt) {
      // Only floating-point resolution, never a physical position deadband.
      vn = 0.0;
      qn = desired(i);
    } else if (error * v > 0.0 && v * v / (2.0 * a) <= distance &&
               2.0 * distance / std::abs(v) <= dt) {
      // Reach the target at rest within this interval, then hold it. The required
      // constant deceleration v^2/(2*distance) is no greater than a.
      vn = 0.0;
      qn = desired(i);
    } 
    // else {
    //   // Reserve braking distance AFTER this interval, including its current
    //   // velocity. This avoids the one-cycle overshoot of sqrt(2*a*distance).
    //   const double oriented_velocity = std::copysign(1.0, error) * v;
    //   const double discriminant = a * a * dt * dt - 4.0 * a * dt * oriented_velocity +
    //     8.0 * a * distance;
    //   const double braking = std::max(0.0, .5 *
    //     (std::sqrt(std::max(0.0, discriminant)) - a * dt));
    //   const double desired_velocity = std::copysign(std::min(vmax, braking), error);
    //   //计算跟随的瞬时加速度
    //   const double dv = std::clamp(desired_velocity - v, -a * dt, a * dt);
    //   vn = std::clamp(v + dv, -vmax, vmax);
    //   const double ramp_time = std::min(dt, std::abs(vn - v) / a);
    //   // Accelerate at the bounded rate until vn, then coast. Integrate both
    //   // pieces exactly; q and v are continuous even when the target changes.
    //   qn = q + .5 * (v + vn) * ramp_time + vn * (dt - ramp_time);
    //   if (v * vn < 0.0) {
    //     const double extremum = q - v * v * ramp_time / (2.0 * (vn - v));
    //     if (!std::isfinite(extremum) || extremum < joint_lower_[i] || extremum > joint_upper_[i]) {
    //       return false;
    //     }
    //   }
    // }
 
    else {
      // 控制周期1ms
      const int steps = std::max(
        1, static_cast<int>(std::ceil(dt / 0.001)));

      const double h = dt / static_cast<double>(steps);

      double step_q = q;
      double step_v = v;

      for (int step = 0; step < steps; ++step) {
        // 单独计算误差
        const double step_error = desired(i) - step_q;
        const double step_distance = std::abs(step_error);

        const double step_roundoff =
          32.0 * std::numeric_limits<double>::epsilon() *
          std::max(
            1.0,
            std::max(std::abs(step_q), std::abs(desired(i)))
          );

        double step_vn;
        double step_qn;

        if (step_distance <= step_roundoff &&
            step_v * step_v / (2.0 * a) <= step_roundoff &&
            std::abs(step_v) <= a * h) {
          step_vn = 0.0;
          step_qn = desired(i);

        } else if (
            step_error * step_v > 0.0 &&
            step_v * step_v / (2.0 * a) <= step_distance &&
            2.0 * step_distance / std::abs(step_v) <= h) {
          step_vn = 0.0;
          step_qn = desired(i);

        } else {
          const double oriented_velocity =
            std::copysign(1.0, step_error) * step_v;

          const double discriminant =
            a * a * h * h
            - 4.0 * a * h * oriented_velocity
            + 8.0 * a * step_distance;

          const double braking = std::max(
            0.0,
            0.5 * (
              std::sqrt(std::max(0.0, discriminant))
              - a * h
            )
          );

          const double desired_velocity =
            std::copysign(
              std::min(vmax, braking),
              step_error
            );
            //a Limit
          const double dv = std::clamp(
            desired_velocity - step_v,
            -a * h,
            a * h
          );

          // v Limit
          step_vn = std::clamp(
            step_v + dv,
            -vmax,
            vmax
          );

          const double ramp_time = std::min(
            h,
            std::abs(step_vn - step_v) / a
          );

          step_qn =
            step_q
            + 0.5 * (step_v + step_vn) * ramp_time
            + step_vn * (h - ramp_time);

          if (step_v * step_vn < 0.0) {
            const double extremum =
              step_q
              - step_v * step_v * ramp_time /
                (2.0 * (step_vn - step_v));

            if (!std::isfinite(extremum) ||
                extremum < joint_lower_[i] ||
                extremum > joint_upper_[i]) {
              return false;
            }
          }
        }

        if (!std::isfinite(step_qn) ||
            !std::isfinite(step_vn) ||
            step_qn < joint_lower_[i] ||
            step_qn > joint_upper_[i]) {
          return false;
        }

        step_q = step_qn;
        step_v = step_vn;
      }

      // 当前关节全部子步骤成功后，写入临时结果。
      qn = step_q;
      vn = step_v;
    }

    if (!std::isfinite(qn) || !std::isfinite(vn) || qn < joint_lower_[i] || qn > joint_upper_[i]) {
      return false;
    }
    next_position(i) = qn;
    next_velocity(i) = vn;
  }
  // Commit all axes together; a failed axis never partially advances the state.
  trajectory_position_ = next_position;
  trajectory_velocity_ = next_velocity;
  return true;
}

auto JointFollowerController::calculateTauDGains_(const Vector7d & q_goal) -> Vector7d
{
  dq_filtered_ = (1 - k_alpha_) * dq_filtered_ + k_alpha_ * dq_;
  Vector7d tau_d_calculated;
  tau_d_calculated = k_gains_.cwiseProduct(q_goal - q_) + d_gains_.cwiseProduct(-dq_filtered_);

  return tau_d_calculated;
}

bool JointFollowerController::validateGains_(
  const std::vector<double> & gains,
  const std::string & gains_name)
{
  if (gains.empty()) {
    RCLCPP_FATAL(get_node()->get_logger(), "%s parameter not set", gains_name.c_str());
    return false;
  }

  if (gains.size() != static_cast<uint>(num_joints)) {
    RCLCPP_FATAL(get_node()->get_logger(), "%s should be of size %d but is of size %ld",
                 gains_name.c_str(), num_joints, gains.size());
    return false;
  }

  for (const auto gain : gains) {
    if (!std::isfinite(gain) || gain < 0.0) {
      RCLCPP_ERROR(get_node()->get_logger(), "%s requires finite nonnegative values", gains_name.c_str());
      return false;
    }
  }

  return true;
}

bool JointFollowerController::targetFresh_(const TargetSample & sample) const
{
  constexpr int64_t timeout_ns = 500000000;  // Preserve the existing 0.5 s limit.
  const auto received_age = std::chrono::steady_clock::now() - sample.received;
  const auto stamp_age = get_node()->now().nanoseconds() - sample.stamp_ns;
  return sample.valid && sample.stamp_ns > 0 &&
         received_age >= std::chrono::steady_clock::duration::zero() &&
         received_age < std::chrono::nanoseconds(timeout_ns) &&
         stamp_age >= 0 && stamp_age < timeout_ns;
}

bool JointFollowerController::withinJointLimits_(const Vector7d & position) const
{
  for (size_t i = 0; i < 7; ++i) {
    if (!std::isfinite(position(i)) || position(i) < joint_lower_[i] ||
        position(i) > joint_upper_[i]) {return false;}
  }
  return true;
}

controller_interface::return_type JointFollowerController::rejectTarget_(
  const char * reason)
{
  const bool first = !target_fault_.exchange(true);
  publishSyncState_("ERROR");
  if (first) {
    RCLCPP_ERROR(
      get_node()->get_logger(),
      "FIRST_CONTROLLER_FAULT reason=%s", reason);
  }
  // Stop calculating commands here. The manager/driver stop path must also be
  // validated on the deployed ROS version; ERROR alone is not a physical stop acknowledgement.
  return controller_interface::return_type::ERROR;
}

void JointFollowerController::updateJointStates_()
{
  for (auto i = 0; i < num_joints; ++i) {
    const auto & position_interface = state_interfaces_.at(2 * i);
    const auto & velocity_interface = state_interfaces_.at(2 * i + 1);

    assert(position_interface.get_interface_name() == "position");
    assert(velocity_interface.get_interface_name() == "velocity");

    q_(i) = position_interface.get_value();
    dq_(i) = velocity_interface.get_value();
  }
}

bool JointFollowerController::initializeMotionGenerator_()
{
  Vector7d q_goal;
  updateJointStates_();
  for (int i = 0; i < num_joints; ++i) {
    q_goal(i) = target_joint_state_[i];
  }
  RCLCPP_INFO(get_node()->get_logger(), "q_goal of motion generator: [%f, %f, %f, %f, %f, %f, %f]",
              q_goal(0), q_goal(1), q_goal(2), q_goal(3), q_goal(4), q_goal(5), q_goal(6));

  const double motion_generator_speed_factor = 0.2;
  motion_generator_ = std::make_unique<MotionGenerator>(motion_generator_speed_factor, q_, q_goal);
  start_time_ = this->get_node()->now();
  return true;
}

void JointFollowerController::publishSyncState_(const std::string & state)
{
  if (state == current_state_) {
    return;
  }
  current_state_ = state;
  auto msg = std_msgs::msg::String();
  msg.data = state;
  state_publisher_->publish(msg);
  RCLCPP_INFO(get_node()->get_logger(), "Sync state: %s", state.c_str());
}

}  // namespace diana_follower_controllers
#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(diana_follower_controllers::JointFollowerController,
                       controller_interface::ControllerInterface)
