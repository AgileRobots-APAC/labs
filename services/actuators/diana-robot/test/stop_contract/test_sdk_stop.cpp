#include "injected_sdk.hpp"
#include <future>
class StopContract : public testing::Test {
 protected:
  std::shared_ptr<Events> events=std::make_shared<Events>();
  MockDianaRobot* sdk;
  Session* session;
  std::shared_ptr<InjectedRobot> robot;
  std::unique_ptr<diana_hardware::DianaHardwareInterface> hardware;
  std::vector<std::string> effort;
  void SetUp() override {
    auto mock=std::make_unique<testing::NiceMock<MockDianaRobot>>();sdk=mock.get();
    ON_CALL(*sdk,readOnce()).WillByDefault(testing::Return(franka::RobotState{}));
    robot=std::make_shared<InjectedRobot>(std::move(mock),events);
    hardware=std::make_unique<diana_hardware::DianaHardwareInterface>(robot,"diana3");
    std::ifstream f(TEST_URDF);std::stringstream text;text<<f.rdbuf();
    auto info=hardware_interface::parse_control_resources_from_urdf(text.str()).at(0);
    ASSERT_EQ(hardware->on_init(info),Callback::SUCCESS);
    for(const auto& j:info.joints)effort.push_back(j.name+"/effort");
    ASSERT_EQ(effort.size(),7u);
    auto active=std::make_unique<Session>(events);session=active.get();
    ON_CALL(*session,readOnce()).WillByDefault(testing::Return(std::make_pair(franka::RobotState{},franka::Duration(1))));
    ON_CALL(*session,writeOnce(testing::An<const franka::Torques&>())).WillByDefault([this](const auto&){++events->writes;});
    EXPECT_CALL(*sdk,startTorqueControl()).WillOnce(testing::Return(testing::ByMove(std::move(active))));
    ASSERT_EQ(hardware->prepare_command_mode_switch(effort,{}),Return::OK);
    ASSERT_EQ(hardware->perform_command_mode_switch(effort,{}),Return::OK);
    ASSERT_EQ(events->session_released,0);
    events->stop_requests=0;
  }
  void assert_stopped() {
    EXPECT_GE(events->stop_requests,1);EXPECT_EQ(events->session_released,1);
    const auto writes=events->writes;
    EXPECT_EQ(hardware->write(rclcpp::Time(0),rclcpp::Duration(0,0)),Return::OK);
    EXPECT_EQ(events->writes,writes);
    EXPECT_THROW(robot->writeOnce(std::vector<double>(7,0.)),std::runtime_error);
    robot->stopRobot();EXPECT_EQ(events->session_released,1);
  }
};
TEST_F(StopContract, LastEffortInterfaceReleaseStopsHardwareAndReleasesSdkSession) {
  ASSERT_EQ(hardware->prepare_command_mode_switch({},effort),Return::OK);
  ASSERT_EQ(hardware->perform_command_mode_switch({},effort),Return::OK);assert_stopped();
}
TEST_F(StopContract, HardwareDeactivateStopsAndReleasesSession) {
  ASSERT_EQ(hardware->on_deactivate(rclcpp_lifecycle::State()),Callback::SUCCESS);assert_stopped();
}
TEST_F(StopContract, SdkReadExceptionStopsAndReleasesSession) {
  EXPECT_CALL(*session,readOnce()).WillOnce(testing::Throw(std::runtime_error("mock SDK read")));
  EXPECT_EQ(hardware->read(rclcpp::Time(0),rclcpp::Duration(0,0)),Return::ERROR);assert_stopped();
}
TEST_F(StopContract, SdkWriteExceptionStopsAndReleasesSession) {
  EXPECT_CALL(*session,writeOnce(testing::An<const franka::Torques&>())).WillOnce(testing::Throw(std::runtime_error("mock SDK write")));
  EXPECT_EQ(hardware->write(rclcpp::Time(0),rclcpp::Duration(0,0)),Return::ERROR);assert_stopped();
}
TEST_F(StopContract, NanCommandStopsAndReleasesSession) {
  auto command=hardware->export_command_interfaces();
  for(auto& c:command)if(c.get_interface_name()=="effort"){c.set_value(std::numeric_limits<double>::quiet_NaN());break;}
  EXPECT_EQ(hardware->write(rclcpp::Time(0),rclcpp::Duration(0,0)),Return::ERROR);
  EXPECT_GE(events->stop_requests,1);EXPECT_EQ(events->session_released,1);
}
TEST_F(StopContract, RobotDestructionReleasesSession) {
  hardware.reset();robot.reset();EXPECT_EQ(events->session_released,1);
}
TEST_F(StopContract, StopSerializesWithInflightSdkReadThenReleasesSession) {
  std::promise<void> entered, release;
  auto released=release.get_future().share();
  EXPECT_CALL(*session,readOnce()).WillOnce([&]() {
    entered.set_value(); released.wait();
    return std::make_pair(franka::RobotState{},franka::Duration(1));
  });
  auto read=std::async(std::launch::async,[&]() { return robot->readOnce(); });
  entered.get_future().wait();
  auto stop=std::async(std::launch::async,[&]() { robot->stopRobot(); });
  EXPECT_EQ(stop.wait_for(std::chrono::milliseconds(20)),std::future_status::timeout);
  release.set_value(); read.get();
  ASSERT_EQ(stop.wait_for(std::chrono::seconds(1)),std::future_status::ready); stop.get();
  EXPECT_EQ(events->session_released,1);
}
int main(int argc,char** argv){
  testing::InitGoogleMock(&argc,argv);rclcpp::init(argc,argv);
  const int code=RUN_ALL_TESTS();rclcpp::shutdown();return code;
}
