// Test-only injection: never constructs franka::Robot with an IP or a hardware plugin loader.
#pragma once
#include <fstream>
#include <sstream>
#include <gmock/gmock.h>
#include <rclcpp/rclcpp.hpp>
#include <hardware_interface/component_parser.hpp>
#include <diana_hardware/diana_hardware_interface.hpp>
#include <diana_hardware_mocks/diana_robot_mock.hpp>
#include <diana_hardware_mocks/diana_active_control_mock.hpp>
#include <diana_hardware_mocks/diana_model_mock.hpp>
using testing::_;
using Return = hardware_interface::return_type;
using Callback = hardware_interface::CallbackReturn;
inline void record(const std::string& event) {
  if (const char* path = std::getenv("DIANA_TEST_EVENTS")) {
    std::ofstream(path, std::ios::app) << event << "\n";
  }
}
inline std::string fault() {
  const char* path = std::getenv("DIANA_TEST_FAULT");
  std::string mode;
  if (path) { std::ifstream f(path); f >> mode; }
  return mode;
}
struct Events { int stop_requests=0; int session_released=0; int writes=0; };
class Session : public testing::NiceMock<MockActiveControl> {
 public:
  explicit Session(std::shared_ptr<Events> e) : events(std::move(e)) {}
  ~Session() override { ++events->session_released; record("SDK_MOCK_SESSION_RELEASED"); }
  std::shared_ptr<Events> events;
};
class InjectedRobot : public diana_hardware::Robot {
 public:
  InjectedRobot(std::unique_ptr<franka::Robot> sdk, std::shared_ptr<Events> e)
    : Robot(std::move(sdk),std::make_unique<MockModel>()), events(std::move(e)) {}
  bool checkRobotType(const std::string& type) override { return type == "diana3"; }
  void stopRobot() override {
    ++events->stop_requests; record("HARDWARE_STOP_REQUESTED"); Robot::stopRobot();
  }
  std::shared_ptr<Events> events;
};
