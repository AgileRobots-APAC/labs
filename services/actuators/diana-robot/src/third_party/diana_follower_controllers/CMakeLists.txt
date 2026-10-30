cmake_minimum_required(VERSION 3.8)
project(diana_follower_controllers)

if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(THIS_PACKAGE_INCLUDE_DEPENDS
  controller_interface
  hardware_interface
  sensor_msgs
  std_msgs
  Eigen3
  pluginlib
  rclcpp
  rclcpp_lifecycle
  realtime_tools
  urdf
)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
foreach(Dependency IN ITEMS ${THIS_PACKAGE_INCLUDE_DEPENDS})
  find_package(${Dependency} REQUIRED)
endforeach()

add_library(
        ${PROJECT_NAME}
        SHARED
        src/joint_follower_controller.cpp
        src/motion_generator.cpp
)

target_include_directories(
        ${PROJECT_NAME}
        PUBLIC
        include
        ${EIGEN3_INCLUDE_DIRS}
)

ament_target_dependencies(
        ${PROJECT_NAME}
        PUBLIC
        ${THIS_PACKAGE_INCLUDE_DEPENDS}
)

pluginlib_export_plugin_description_file(
        controller_interface diana_follower_controllers.xml
)

install(
        TARGETS
        ${PROJECT_NAME}
        RUNTIME DESTINATION bin
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
)

install(
        DIRECTORY include/
        DESTINATION include
)

install(
  DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_gtest(test_joint_follower_controller test/test_joint_follower_controller.cpp TIMEOUT 45)
  ament_add_pytest_test(test_follower_launch test/test_follower_launch.py TIMEOUT 30)
  target_link_libraries(test_joint_follower_controller ${PROJECT_NAME})
  ament_target_dependencies(test_joint_follower_controller ${THIS_PACKAGE_INCLUDE_DEPENDS})
  if(controller_interface_VERSION VERSION_GREATER_EQUAL "4.0.0")
    target_compile_definitions(test_joint_follower_controller PRIVATE DIANA_TEST_NEW_CONTROLLER_INIT)
  endif()
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_export_include_directories(
        include
)
ament_export_libraries(
        ${PROJECT_NAME}
)
ament_export_dependencies(
        controller_interface
        pluginlib
        rclcpp
        rclcpp_lifecycle
)

ament_package()
