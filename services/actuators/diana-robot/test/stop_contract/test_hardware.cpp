// Test-only hardware plugin: explicit mock SDK injection; never connects a network socket.
#include "injected_sdk.hpp"
#include <pluginlib/class_list_macros.hpp>
namespace diana_stop_test {
std::shared_ptr<InjectedRobot> injected() {
  auto events = std::make_shared<Events>();
  auto sdk = std::make_unique<testing::NiceMock<MockDianaRobot>>();
  ON_CALL(*sdk, readOnce()).WillByDefault([]() {
    if (fault() == "read") { throw std::runtime_error("injected SDK read error"); }
    return franka::RobotState{};
  });
  ON_CALL(*sdk, startTorqueControl()).WillByDefault([events]() -> std::unique_ptr<franka::ActiveControlBase> {
    auto s = std::make_unique<Session>(events);
    ON_CALL(*s, readOnce()).WillByDefault([]() {
      if (fault() == "read") { throw std::runtime_error("injected SDK active read error"); }
      return std::make_pair(franka::RobotState{},franka::Duration(4));
    });
    ON_CALL(*s, writeOnce(testing::An<const franka::Torques&>())).WillByDefault([events](const auto&) {
      if (fault() == "write") { throw std::runtime_error("injected SDK write error"); }
      ++events->writes;
    });
    record("SDK_MOCK_SESSION_STARTED"); return s;
  });
  return std::make_shared<InjectedRobot>(std::move(sdk), events);
}
class InjectedDiana : public diana_hardware::DianaHardwareInterface {
 public:
  InjectedDiana() : DianaHardwareInterface(injected(),"diana3") {}
};
}
PLUGINLIB_EXPORT_CLASS(diana_stop_test::InjectedDiana, hardware_interface::SystemInterface)
