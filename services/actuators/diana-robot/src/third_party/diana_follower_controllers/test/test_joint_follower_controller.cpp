// Copyright (c) 2026 LABS contributors
// SPDX-License-Identifier: Apache-2.0
// Memory-backed interfaces only. No hardware loader, SDK, or controller-manager client.
#include <gtest/gtest.h>
#include <diana_follower_controllers/joint_follower_controller.hpp>
#include <hardware_interface/handle.hpp>
#include <limits>
#include <thread>

namespace diana_follower_controllers
{
class JointFollowerControllerTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  std::string description(const std::string & model = "diana3")
  {
    std::string xml = "<robot name='" + model + "'><link name='base'/>";
    for (size_t i = 1; i <= 7; ++i) {
      const auto n = std::to_string(i);
      const auto parent = i == 1 ? "base" : "link" + std::to_string(i - 1);
      xml += "<link name='link" + n + "'/><joint name='arm_diana3_joint" + n +
        "' type='revolute'><parent link='" + parent + "'/><child link='link" + n +
        "'/><axis xyz='0 0 1'/><limit lower='-1' upper='1' velocity='1' effort='10'/></joint>";
    }
    xml += "<ros2_control name='memory_only' type='system'><hardware>"
      "<plugin>mock_components/GenericSystem</plugin></hardware>";
    for (size_t i = 1; i <= 7; ++i) {
      xml += "<joint name='arm_diana3_joint" + std::to_string(i) +
        "'><command_interface name='effort'/><state_interface name='position'/>"
        "<state_interface name='velocity'/></joint>";
    }
    return xml + "</ros2_control></robot>";
  }

  void SetUp() override
  {
    controller = std::make_unique<JointFollowerController>();
#ifdef DIANA_TEST_NEW_CONTROLLER_INIT
    ASSERT_EQ(controller->init("joint_follower_controller", description(), 1000, "/arm",
      rclcpp::NodeOptions()), controller_interface::return_type::OK);
#else
    ASSERT_EQ(controller->init("joint_follower_controller", "/arm", rclcpp::NodeOptions()),
      controller_interface::return_type::OK);
#endif
    controller->get_node()->set_parameters({
      rclcpp::Parameter("robot_type", "diana3"),
      rclcpp::Parameter("target_joint_states_topic_name", "follower/gello/joint_states"),
      rclcpp::Parameter("k_gains", std::vector<double>(7, 2.0)),
      rclcpp::Parameter("d_gains", std::vector<double>(7, 1.0)),
      rclcpp::Parameter("k_alpha", 0.5),
      rclcpp::Parameter("expected_gello_frame", "base"),
      // Synthetic memory-test values only; never deployed or claimed as Diana limits.
      rclcpp::Parameter("target_velocity_limits", std::vector<double>(7, 0.4)),
      rclcpp::Parameter("target_acceleration_limits", std::vector<double>(7, 0.8)),
      rclcpp::Parameter("trajectory_limits_verified", true)});
    server = std::make_shared<rclcpp::Node>("robot_state_publisher", "/arm");
    server->declare_parameter("robot_description", description());
    executor.add_node(server);
    executor.add_node(controller->get_node()->get_node_base_interface());
    spinner = std::thread([this] {executor.spin();});
    ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
    commands.reserve(7);
    states.reserve(14);
    efforts.fill(999.0);
    for (size_t i = 0; i < 7; ++i) {
      const auto name = "arm_diana3_joint" + std::to_string(i + 1);
      commands.emplace_back(name, "effort", &efforts[i]);
      states.emplace_back(name, "position", &positions[i]);
      states.emplace_back(name, "velocity", &velocities[i]);
    }
    assign();
  }

  void assign(bool reversed = false)
  {
    std::vector<hardware_interface::LoanedCommandInterface> command;
    std::vector<hardware_interface::LoanedStateInterface> state;
    for (size_t i = 0; i < 7; ++i) {command.emplace_back(commands[i]);}
    for (size_t i = 0; i < 14; ++i) {state.emplace_back(states[reversed ? 13 - i : i]);}
    controller->assign_interfaces(std::move(command), std::move(state));
  }

  void TearDown() override
  {
    executor.cancel();
    if (spinner.joinable()) {spinner.join();}
    executor.remove_node(server);
    executor.remove_node(controller->get_node()->get_node_base_interface());
    controller.reset();
  }

  sensor_msgs::msg::JointState target(double position = 0.1)
  {
    sensor_msgs::msg::JointState msg;
    msg.header.stamp = controller->get_node()->now();
    msg.header.frame_id = "base";
    for (size_t i = 1; i <= 7; ++i) {msg.name.push_back("diana3_joint" + std::to_string(i));}
    msg.position.assign(7, position);
    return msg;
  }
  void relativeMode()
  {
    controller->relative_gello_ = true;
    controller->expected_gello_frame_ = "gello/test-device";
  }
  sensor_msgs::msg::JointState relativeTarget(double value)
  {
    auto msg = target(value); msg.header.frame_id = "gello/test-device"; return msg;
  }
  void receive(const sensor_msgs::msg::JointState & msg) {controller->jointStateCallback_(msg);}
  CallbackReturn activate() {return controller->on_activate(rclcpp_lifecycle::State());}
  controller_interface::return_type update()
  {return controller->update(controller->get_node()->now(), rclcpp::Duration::from_seconds(0.001));}
  void expire()
  {
    auto sample = *controller->target_buffer_.readFromNonRT();
    sample.received -= std::chrono::seconds(1);
    controller->target_buffer_.writeFromNonRT(sample);
  }
  bool finiteGains(const std::vector<double> & gains) {return controller->validateGains_(gains, "test");}
  bool advance(double desired, double dt)
  {return controller->advanceTargetTrajectory_(JointFollowerController::Vector7d::Constant(desired), dt);}
  auto trajectoryPosition() {return controller->trajectory_position_;}
  auto trajectoryVelocity() {return controller->trajectory_velocity_;}
  void unverify() {controller->trajectory_limits_verified_ = false;}
  void syncing() {controller->sync_after_activation_ = true;}
  void finishSync() {controller->move_to_start_position_finished_ = true;}
  void expectNoWrite() {for (double effort : efforts) {EXPECT_EQ(effort, 999.0);}}

  std::unique_ptr<JointFollowerController> controller;
  std::shared_ptr<rclcpp::Node> server;
  rclcpp::executors::SingleThreadedExecutor executor;
  std::thread spinner;
  std::array<double, 7> positions{}, velocities{}, efforts{};
  std::vector<hardware_interface::CommandInterface> commands;
  std::vector<hardware_interface::StateInterface> states;
};

TEST_F(JointFollowerControllerTest, FreshInputPreservesPDAndVelocityFilter)
{
  velocities.fill(0.2);
  receive(target());
  ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  EXPECT_EQ(update(), controller_interface::return_type::OK);
  for (double effort : efforts) {EXPECT_NEAR(effort, -0.2 + 2.0 * 0.0002004, 1e-10);}
}

TEST_F(JointFollowerControllerTest, ActivationRequiresFreshInput)
{
  EXPECT_EQ(activate(), CallbackReturn::ERROR);
  receive(target()); expire();
  EXPECT_EQ(activate(), CallbackReturn::ERROR);
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, DropoutReturnsErrorWithoutWritingAnotherCommand)
{
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  expire();
  EXPECT_EQ(update(), controller_interface::return_type::ERROR);
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, InvalidSampleLatchesEvenAfterGoodInput)
{
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  auto msg = target(); msg.position[3] = std::numeric_limits<double>::quiet_NaN();
  receive(msg); receive(target());
  EXPECT_EQ(update(), controller_interface::return_type::ERROR);
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, RejectsLimitsNamesAxisCountAndTimestamps)
{
  for (size_t fault = 0; fault < 7; ++fault) {
    auto msg = target();
    if (fault == 0) {msg.position[0] = 1.1;}
    if (fault == 1) {std::swap(msg.name[0], msg.name[1]);}
    if (fault == 2) {msg.position.pop_back();}
    if (fault == 3) {msg.name[0] = "fr3_joint1";}
    if (fault == 4) {msg.header.stamp.sec += 1;}
    if (fault == 5) {msg.header.stamp.sec -= 1;}
    if (fault == 6) {msg.header.stamp.nanosec = 1000000000;}
    receive(msg);
    EXPECT_EQ(activate(), CallbackReturn::ERROR) << fault;
  }
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, DeactivateClearsTargetAndRejectsReplay)
{
  const auto msg = target(); receive(msg);
  ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  EXPECT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  EXPECT_EQ(activate(), CallbackReturn::ERROR);
  receive(msg);
  EXPECT_EQ(activate(), CallbackReturn::ERROR);
  receive(target()); EXPECT_EQ(activate(), CallbackReturn::SUCCESS);
}

TEST_F(JointFollowerControllerTest, RejectsMisorderedHardwareAndNonfiniteState)
{
  receive(target()); assign(true);
  EXPECT_EQ(activate(), CallbackReturn::ERROR);
  assign(); positions[0] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(activate(), CallbackReturn::ERROR);
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, RejectsInvalidGainsAndWrongModel)
{
  auto gains = std::vector<double>(7, 1.0);
  gains[0] = std::numeric_limits<double>::quiet_NaN(); EXPECT_FALSE(finiteGains(gains));
  gains[0] = -1; EXPECT_FALSE(finiteGains(gains));
  server->set_parameter(rclcpp::Parameter("robot_description", description("diana7")));
  EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::ERROR);
  controller->get_node()->set_parameter(rclcpp::Parameter("robot_type", "diana7"));
  EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::ERROR);
}

TEST_F(JointFollowerControllerTest, InvalidFeedbackDuringUpdateDoesNotWrite)
{
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  velocities[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(update(), controller_interface::return_type::ERROR);
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, MissingRequiredControlInterfaceIsRejected)
{
  auto xml = description();
  const std::string interface = "<state_interface name='velocity'/>";
  xml.erase(xml.find(interface), interface.size());
  server->set_parameter(rclcpp::Parameter("robot_description", xml));
  EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::ERROR);
  expectNoWrite();
}
TEST_F(JointFollowerControllerTest, RelativeReferenceUsesActualPositionAndCancelsOffsets)
{
  relativeMode(); positions.fill(0.3);
  receive(relativeTarget(10.0)); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  for (double effort : efforts) { EXPECT_NEAR(effort, 0.0, 1e-10); }
  receive(relativeTarget(10.1)); ASSERT_EQ(update(), controller_interface::return_type::OK);
  for (double effort : efforts) { EXPECT_GT(effort, 0.0); EXPECT_LE(effort, 2.0 * 0.8 * 0.001 * 0.001); }
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  positions.fill(-0.2); receive(relativeTarget(30.0));
  ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  for (double effort : efforts) { EXPECT_NEAR(effort, 0.0, 1e-10); }
}

TEST_F(JointFollowerControllerTest, RelativeTargetsUseDianaLimitsBeforeWritingCommands)
{
  relativeMode(); positions.fill(0.3);
  receive(relativeTarget(10.0)); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  receive(relativeTarget(11.0));
  EXPECT_EQ(update(), controller_interface::return_type::ERROR); expectNoWrite();
}

TEST_F(JointFollowerControllerTest, RelativeWrongDeviceAndNonfiniteInputCannotActivate)
{
  relativeMode(); auto msg = relativeTarget(10.0); msg.header.frame_id = "gello/wrong";
  receive(msg); EXPECT_EQ(activate(), CallbackReturn::ERROR);
  msg = relativeTarget(10.0); msg.position[0] = std::numeric_limits<double>::infinity();
  receive(msg); EXPECT_EQ(activate(), CallbackReturn::ERROR); expectNoWrite();
}

TEST_F(JointFollowerControllerTest, UnverifiedDynamicsCannotActivateOrWrite)
{
  receive(target()); unverify();
  EXPECT_EQ(activate(), CallbackReturn::ERROR); expectNoWrite();
}

TEST_F(JointFollowerControllerTest, InvalidAndHighSpeedLimitsCannotConfigure)
{
  for (double invalid : {0.0, -1.0, 80.01, std::numeric_limits<double>::infinity()}) {
    controller->get_node()->set_parameter(rclcpp::Parameter(
      "target_velocity_limits", std::vector<double>(7, invalid)));
    EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::ERROR);
  }
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, MissingDynamicsCannotBeApprovedByFlagAlone)
{
  controller->get_node()->set_parameters({
    rclcpp::Parameter("target_velocity_limits", std::vector<double>{}),
    rclcpp::Parameter("target_acceleration_limits", std::vector<double>{}),
    rclcpp::Parameter("trajectory_limits_verified", true)});
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  receive(target()); EXPECT_EQ(activate(), CallbackReturn::ERROR); expectNoWrite();
}

TEST_F(JointFollowerControllerTest, InvalidAccelerationAndAxisCountsAreRejected)
{
  for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
    controller->get_node()->set_parameter(rclcpp::Parameter(
      "target_acceleration_limits", std::vector<double>(7, invalid)));
    EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::ERROR);
  }
  controller->get_node()->set_parameter(rclcpp::Parameter(
    "target_acceleration_limits", std::vector<double>(6, .8)));
  EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::ERROR);
  expectNoWrite();
}

TEST_F(JointFollowerControllerTest, StepsReversalsAndVariablePeriodsRespectTrajectoryBounds)
{
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  for (int k = 0; k < 8000; ++k) {
    const double dt = k % 3 == 0 ? .002 : .001;
    const double desired = k < 2000 ? .8 : k < 4000 ? -.8 : .4;
    const auto q = trajectoryPosition();
    const auto v = trajectoryVelocity();
    ASSERT_TRUE(advance(desired, dt));
    for (int j = 0; j < 7; ++j) {
      EXPECT_LE(std::abs(trajectoryVelocity()(j)), .4 + 1e-12);
      EXPECT_LE(std::abs(trajectoryVelocity()(j)-v(j)), .8 * dt + 1e-12);
      EXPECT_LE(std::abs(trajectoryPosition()(j)-q(j)-v(j)*dt), .5*.8*dt*dt + 1e-12);
      EXPECT_GE(trajectoryPosition()(j), -1.0);
      EXPECT_LE(trajectoryPosition()(j), 1.0);
    }
  }
  EXPECT_NEAR(trajectoryPosition()(0), .4, 1e-5);
  EXPECT_NEAR(trajectoryVelocity()(0), 0.0, 1e-5);
}

TEST_F(JointFollowerControllerTest, FourRadTargetLimitsRespectBoundsAt25Hz)
{
  controller->get_node()->set_parameters({
    rclcpp::Parameter("target_velocity_limits", std::vector<double>(7, 4.0)),
    rclcpp::Parameter("target_acceleration_limits", std::vector<double>(7, 4.0))});
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  double desired = 0.0;
  for (int k = 0; k < 8000; ++k) {
    if (k % 40 == 0) {desired = k < 2000 ? .8 : k < 4000 ? -.8 : .4;}
    const auto q = trajectoryPosition();
    const auto v = trajectoryVelocity();
    const double dt = k % 3 == 0 ? .002 : .001;
    ASSERT_TRUE(advance(desired, dt));
    for (int j = 0; j < 7; ++j) {
      EXPECT_LE(std::abs(trajectoryVelocity()(j)), 4.0 + 1e-12);
      EXPECT_LE(std::abs(trajectoryVelocity()(j) - v(j)), 4.0 * dt + 1e-12);
      EXPECT_LE(std::abs(trajectoryPosition()(j) - q(j) - v(j) * dt),
        .5 * 4.0 * dt * dt + 1e-12);
      EXPECT_GE(trajectoryPosition()(j), -1.0);
      EXPECT_LE(trajectoryPosition()(j), 1.0);
    }
  }
  EXPECT_NEAR(trajectoryPosition()(0), .4, 1e-5);
  EXPECT_NEAR(trajectoryVelocity()(0), 0.0, 1e-5);
}

TEST_F(JointFollowerControllerTest, InvalidTrajectoryDoesNotPartiallyCommit)
{
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  const auto original = trajectoryPosition();
  for (double dt : {0.0, -.001, .5, std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_FALSE(advance(.5, dt));
    EXPECT_TRUE(trajectoryPosition().isApprox(original));
  }
  EXPECT_FALSE(advance(1.1, .001));
  EXPECT_TRUE(trajectoryPosition().isApprox(original)); expectNoWrite();
}

TEST_F(JointFollowerControllerTest, SyncBoundaryRetainsPositionVelocityAndBoundsPDEffortChange)
{
  syncing(); receive(target(.8)); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  const auto q = trajectoryPosition(); const auto v = trajectoryVelocity();
  const auto previous_efforts = efforts;
  finishSync();
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  for (int j = 0; j < 7; ++j) {
    EXPECT_LE(std::abs(trajectoryVelocity()(j)-v(j)), .0008 + 1e-12);
    EXPECT_LE(std::abs(trajectoryPosition()(j)-q(j)), .0004 + 1e-12);
    // Constant memory-backed robot state: PD changes only through bounded goal.
    EXPECT_NEAR(efforts[j]-previous_efforts[j],
      2.0 * (trajectoryPosition()(j)-q(j)), 1e-10);
  }
}

TEST_F(JointFollowerControllerTest, ZeroAndNearLimitTargetsSettleWithoutTargetOvershoot)
{
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  ASSERT_TRUE(advance(0.0, .001));
  EXPECT_EQ(trajectoryPosition()(0), 0.0);
  for (int i = 0; i < 12000; ++i) {ASSERT_TRUE(advance(i < 6000 ? 1.0 : -1.0, .001));}
  EXPECT_NEAR(trajectoryPosition()(0), -1.0, 1e-5);
}

TEST_F(JointFollowerControllerTest, UserRequestedLowSpeedDefaultsRespectBoundsAt25Hz)
{
  controller->get_node()->set_parameters({
    rclcpp::Parameter("target_velocity_limits", std::vector<double>(7, .10)),
    rclcpp::Parameter("target_acceleration_limits", std::vector<double>(7, .20))});
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  receive(target()); ASSERT_EQ(activate(), CallbackReturn::SUCCESS);
  // Seven absolute targets sampled at 25 Hz, trajectory updated at 1000 Hz.
  double desired = 0.0;
  for (int k = 0; k < 24000; ++k) {
    if (k % 40 == 0) {desired = k < 8000 ? .5 : k < 16000 ? -.5 : .25;}
    const auto q = trajectoryPosition(); const auto v = trajectoryVelocity();
    ASSERT_TRUE(advance(desired, .001));
    for (int j = 0; j < 7; ++j) {
      EXPECT_LE(std::abs(trajectoryVelocity()(j)), .10 + 1e-12);
      EXPECT_LE(std::abs(trajectoryVelocity()(j)-v(j)), .20*.001 + 1e-12);
      EXPECT_LE(std::abs(trajectoryPosition()(j)-q(j)-v(j)*.001), .5*.20*.001*.001 + 1e-12);
    }
  }
  EXPECT_NEAR(trajectoryPosition()(0), .25, 1e-5);
  EXPECT_NEAR(trajectoryPosition()(6), .25, 1e-5);
}

}  // namespace diana_follower_controllers
