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

#include <memory>
#include <csignal>
#include <thread>
#include <rclcpp/rclcpp.hpp>

#include "controller_coordinator/controller_coordinator.hpp"

namespace {
volatile std::sig_atomic_t stop_requested = 0;
void request_stop(int) { stop_requested = 1; }
}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);

  auto node =
      std::make_shared<
          controller_coordinator::ControllerCoordinator>();

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  if (node->requires_stop_before_shutdown()) {
    // Keep the ROS context/executor alive until STOP can receive manager replies.
    // A signal handler only sets a flag; it never calls ROS or a blocking service.
    rclcpp::uninstall_signal_handlers();
    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    std::thread spinner([&executor]() { executor.spin(); });
    while (!stop_requested && rclcpp::ok()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    const bool stopped = node->stop_before_shutdown();
    if (!stopped) {
      RCLCPP_ERROR(node->get_logger(), "Shutdown STOP unverified; real hardware must remain blocked");
    }
    executor.cancel();
    spinner.join();
    executor.remove_node(node);
    node.reset();
    rclcpp::shutdown();
    return stopped ? 0 : 1;
  }
  executor.spin();

  rclcpp::shutdown();
  return 0;
}
