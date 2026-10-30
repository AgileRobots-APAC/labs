// The only SDK connection in this test is to its own loopback MockServer, inside --network none.
#include <cstdlib>
#include <gmock/gmock.h>
#include <diana_hardware/robot.hpp>
#include "mock_server.h"
#include "mock_robot.h"
#include "mock_robot_impl.h"
TEST(SdkCancellation, ActualDianaStopCallsActualSdkDestructorCancellation) {
  ASSERT_STREQ(std::getenv("DIANA_ISOLATED_TEST"),"1");
  RobotMockServer server;
  auto impl=std::make_shared<RobotImplMock>(
      std::make_unique<franka::Network>("127.0.0.1",research_interface::robot::kCommandPort),
      0,franka::RealtimeConfig::kIgnore);
  EXPECT_CALL(*impl,startMotion(testing::_,testing::_,testing::_,testing::_,testing::_,testing::_))
      .WillOnce(testing::Return(42));
  EXPECT_CALL(*impl,cancelMotion(42)).Times(1);
  diana_hardware::Robot robot(std::make_unique<RobotMock>(impl),nullptr);
  robot.initializeTorqueInterface();
  robot.stopRobot();  // actual Robot::stopRobot -> actual ActiveControl::~ActiveControl -> mock cancelMotion
  robot.stopRobot();  // idempotent; no second cancel
  EXPECT_THROW(robot.writeOnce(std::vector<double>(7,0.)),std::runtime_error);
}
