// SPDX-License-Identifier: Apache-2.0
#include "controller_coordinator/torque_diagnostics.hpp"
#include <gtest/gtest.h>
#include <limits>

using controller_coordinator::TorqueSample;
using controller_coordinator::TorqueWindow;

TEST(TorqueDiagnostics, SeparatesMeasuredMagnitudeFromDesiredJump) {
  TorqueWindow window;
  TorqueSample s;
  s.sdk_time = 1.;
  s.measured[1] = -29.;
  ASSERT_TRUE(window.push(s));
  s.sdk_time = 1.001;
  s.desired_feedback[3] = 2.;
  ASSERT_TRUE(window.push(s));
  const auto log = window.fault();
  EXPECT_NE(log.find("peak_measured_joint=J2"), std::string::npos);
  EXPECT_NE(log.find("peak_desired_feedback_delta_joint=J4"),
            std::string::npos);
  EXPECT_NE(log.find("causal_joint=UNKNOWN"), std::string::npos);
  EXPECT_NE(log.find("observed_ROS_feedback_not_raw_SDK_write_packet"),
            std::string::npos);
  for (int j = 1; j <= 7; ++j) {
    EXPECT_NE(log.find("TORQUE_AXIS joint=J" + std::to_string(j)),
              std::string::npos);
  }
}

TEST(TorqueDiagnostics, DoesNotTreatRepeatedSdkPayloadAsFreshOrAsJump) {
  TorqueWindow window;
  TorqueSample s;
  s.sdk_time = 7.;
  ASSERT_TRUE(window.push(s));
  s.desired_feedback[0] = 100.;
  EXPECT_FALSE(window.push(s));
  EXPECT_EQ(window.size(), 1u);
  EXPECT_EQ(window.latest().desired_feedback[0], 0.);
  EXPECT_NE(window.fault().find("peak_desired_feedback_delta_joint=NONE"),
            std::string::npos);
}

TEST(TorqueDiagnostics, RejectsNonFiniteSamplesAndPreservesLastValidState) {
  TorqueWindow window;
  TorqueSample s;
  s.sdk_time = 1.;
  ASSERT_TRUE(window.push(s));
  s.sdk_time = 2.;
  s.measured[6] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(window.push(s));
  EXPECT_EQ(window.latest().sdk_time, 1.);
  s.measured[6] = 0.;
  s.sdk_time = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(window.push(s));
}

TEST(TorqueDiagnostics, SdkClockResetStartsNewWindowWithoutFictitiousJump) {
  TorqueWindow window;
  TorqueSample s;
  s.sdk_time = 100.;
  s.desired_feedback[0] = 50.;
  ASSERT_TRUE(window.push(s));
  s.sdk_time = 1.;
  s.desired_feedback[0] = -50.;
  ASSERT_TRUE(window.push(s));
  EXPECT_EQ(window.size(), 1u);
  EXPECT_NE(window.fault().find("peak_desired_feedback_delta_joint=NONE"),
            std::string::npos);
}

TEST(TorqueDiagnostics, RingIsBoundedAndKeepsLastConsecutiveTrace) {
  TorqueWindow window;
  TorqueSample s;
  for (int i = 0; i < 1200; ++i) {
    s.sdk_time = i * .001;
    s.measured[0] = i;
    ASSERT_TRUE(window.push(s));
  }
  EXPECT_EQ(window.size(), TorqueWindow::kCapacity);
  EXPECT_DOUBLE_EQ(window.latest().measured[0], 1199.);
  const auto log = window.fault();
  std::size_t count = 0, pos = 0;
  while ((pos = log.find("TORQUE_TRACE", pos)) != std::string::npos) {
    ++count;
    ++pos;
  }
  EXPECT_EQ(count, 8u);
}

TEST(TorqueDiagnostics, EmptyAndZeroDataNeverClaimsACausalAxis) {
  TorqueWindow window;
  EXPECT_EQ(window.live(), "sample=NONE");
  EXPECT_NE(window.fault().find("causal_joint=UNKNOWN"), std::string::npos);
  ASSERT_TRUE(window.push(TorqueSample{}));
  EXPECT_NE(window.fault().find("peak_measured_joint=NONE"), std::string::npos);
}
