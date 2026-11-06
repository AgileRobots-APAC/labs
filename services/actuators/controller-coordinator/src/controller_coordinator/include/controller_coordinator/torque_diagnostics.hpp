// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>

namespace controller_coordinator {

// Diagnostic observations only: never used to calculate or limit a command.
struct TorqueSample {
  double sdk_time{};
  unsigned int robot_mode{};
  std::array<double, 7> q{}, dq{}, measured{}, desired_feedback{}, external{};
};

class TorqueWindow {
public:
  static constexpr std::size_t kCapacity = 512;

  bool push(const TorqueSample &sample) {
    if (!std::isfinite(sample.sdk_time)) {
      return false;
    }
    for (const auto *values : {&sample.q, &sample.dq, &sample.measured,
                               &sample.desired_feedback, &sample.external}) {
      for (double value : *values) {
        if (!std::isfinite(value)) {
          return false;
        }
      }
    }
    if (size_ && sample.sdk_time == latest().sdk_time) {
      return false;
    }
    // A new SDK clock/session must not create a fictitious torque jump.
    if (size_ && sample.sdk_time < latest().sdk_time) {
      size_ = 0;
      next_ = 0;
    }
    samples_[next_] = sample;
    next_ = (next_ + 1) % kCapacity;
    if (size_ < kCapacity) {
      ++size_;
    }
    return true;
  }

  std::size_t size() const { return size_; }
  const TorqueSample &latest() const { return at(size_ - 1); }

  std::string live() const {
    if (!size_) {
      return "sample=NONE";
    }
    const auto &s = latest();
    std::ostringstream out;
    out << std::setprecision(9) << "sdk_time=" << s.sdk_time
        << " reported_mode=" << s.robot_mode << " units=Nm";
    append(out, " measured", s.measured);
    append(out, " desired_feedback_without_gravity", s.desired_feedback);
    append(out, " external_estimate", s.external);
    return out.str();
  }

  std::string fault() const {
    if (!size_) {
      return "TORQUE_FAULT sample=NONE causal_joint=UNKNOWN\n";
    }
    std::array<double, 7> peak_measured{}, peak_delta{}, peak_rate{},
        delta_time{};
    for (std::size_t i = 0; i < size_; ++i) {
      const auto &s = at(i);
      for (std::size_t j = 0; j < 7; ++j) {
        peak_measured[j] = std::max(peak_measured[j], std::abs(s.measured[j]));
        if (i) {
          const auto &previous = at(i - 1);
          const double dt = s.sdk_time - previous.sdk_time;
          const double delta =
              std::abs(s.desired_feedback[j] - previous.desired_feedback[j]);
          if (delta > peak_delta[j]) {
            peak_delta[j] = delta;
            delta_time[j] = s.sdk_time;
          }
          if (dt > 0) {
            peak_rate[j] = std::max(peak_rate[j], delta / dt);
          }
        }
      }
    }
    const auto &last = latest();
    std::ostringstream out;
    out << std::setprecision(9) << "TORQUE_FAULT causal_joint=UNKNOWN"
        << " peak_measured_joint=" << peak_label(peak_measured)
        << " peak_desired_feedback_delta_joint=" << peak_label(peak_delta)
        << " samples=" << size_
        << " window_s=" << last.sdk_time - at(0).sdk_time
        << " sdk_time=" << last.sdk_time
        << " note=observed_ROS_feedback_not_raw_SDK_write_packet\n";
    for (std::size_t j = 0; j < 7; ++j) {
      out << "TORQUE_AXIS joint=J" << j + 1 << " q_rad=" << last.q[j]
          << " dq_rad_s=" << last.dq[j] << " measured_Nm=" << last.measured[j]
          << " desired_feedback_Nm=" << last.desired_feedback[j]
          << " external_Nm=" << last.external[j]
          << " peak_abs_measured_Nm=" << peak_measured[j]
          << " peak_abs_desired_delta_Nm=" << peak_delta[j]
          << " peak_abs_desired_rate_Nm_s=" << peak_rate[j]
          << " delta_sdk_time=" << delta_time[j] << '\n';
    }
    // Bound log volume while retaining the final consecutive observations.
    const std::size_t first = size_ > 8 ? size_ - 8 : 0;
    for (std::size_t i = first; i < size_; ++i) {
      const auto &s = at(i);
      out << "TORQUE_TRACE sdk_time=" << s.sdk_time;
      append(out, " measured", s.measured);
      append(out, " desired_feedback", s.desired_feedback);
      out << '\n';
    }
    return out.str();
  }

private:
  static std::size_t peak_axis(const std::array<double, 7> &values) {
    std::size_t axis = 0;
    for (std::size_t j = 1; j < 7; ++j) {
      if (values[j] > values[axis]) {
        axis = j;
      }
    }
    return axis;
  }
  static std::string peak_label(const std::array<double, 7> &values) {
    const auto axis = peak_axis(values);
    return values[axis] > 0 ? "J" + std::to_string(axis + 1) : "NONE";
  }
  static void append(std::ostringstream &out, const char *name,
                     const std::array<double, 7> &values) {
    out << name << "=[";
    for (std::size_t j = 0; j < 7; ++j) {
      out << (j ? "," : "") << values[j];
    }
    out << ']';
  }
  const TorqueSample &at(std::size_t i) const {
    return samples_[(next_ + kCapacity - size_ + i) % kCapacity];
  }
  std::array<TorqueSample, kCapacity> samples_{};
  std::size_t size_{0}, next_{0};
};

} // namespace controller_coordinator
