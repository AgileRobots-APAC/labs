####################################################################################################
# Stage: deps
FROM ros:jazzy-ros-base AS deps

# Set Python environment variable to flush logs
ENV PYTHONUNBUFFERED=1

# Install cyclone dds for ros2 and tuning performance
# https://www.stereolabs.com/docs/ros2/150_dds_and_network_tuning
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ros-jazzy-rmw-cyclonedds-cpp \
    ros-jazzy-cyclonedds \
    python3-rosdep \
    git \
    python3-vcstool \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    (rosdep init || true)

WORKDIR /workspace

ENV PYTHONPATH="/opt/ros/jazzy/lib/python3.12/site-packages:${PYTHONPATH}:/workspace/src"

SHELL ["/bin/bash", "-c"]

# Import and build diana_ros2 and its dependencies 
COPY --from=diana_ros2 . /workspace/src/third_party/diana_ros2
COPY --from=diana_description / /workspace/src/third_party/diana_description/
COPY --from=diana_libfranka_overlay /patches/diana3.patch /workspace/src/third_party/diana_libfranka_overlay/patches/diana3.patch
COPY --from=libfranka_pinned / /workspace/src/third_party/diana_libfranka_overlay/libfranka/
RUN cd /workspace/src/third_party/diana_libfranka_overlay/libfranka && \
    git apply --check --whitespace=nowarn ../patches/diana3.patch && \
    git apply --whitespace=nowarn ../patches/diana3.patch && \
    test "$(sed -n 's/^constexpr double kMaxTranslationalJerk = \([0-9.]*\).*/\1/p' include/franka/rate_limiting.h)" = '2500'

# Install dependencies separately so successful downloads remain cached if compilation fails.
RUN apt-get update && \
    rosdep update && \
    rosdep install --from-paths /workspace/src/third_party --ignore-src -r -y --skip-keys="gz_sim_vendor parallel_gripper_controller gz_plugin_vendor" && \
    rm -rf /var/lib/apt/lists/*

COPY --from=common_pinned / /workspace/src/third_party/diana_libfranka_overlay/libfranka/common/
COPY --from=diana_libfranka_overlay /VERSION /workspace/src/third_party/diana_libfranka_overlay/VERSION
# Diana's unused Humble-only header was removed in Jazzy. Patch only the image copy.
# DIANA3_GRAVITY_DOUBLE_FIX: use double for Jazzy effort command.
RUN set -eu; \
    FILE="$(find /workspace/src -type f -path '*/diana_example_controllers/src/gravity_compensation_example_controller.cpp' -print -quit)"; \
    test -n "$FILE"; \
    test "$(grep -Fc 'command_interface.set_value(0);' "$FILE")" -eq 1; \
    sed -i 's/command_interface\.set_value(0);/command_interface.set_value(0.0);/' "$FILE"; \
    grep -Fq 'command_interface.set_value(0.0);' "$FILE"

RUN sed -i '/^#include <hardware_interface\/visibility_control.h>$/d' \
    /workspace/src/third_party/diana_ros2/diana_hardware/include/diana_hardware/diana_hardware_interface.hpp && \
    sed -i '/^#include <rclcpp\/qos_event.hpp>$/d' \
    /workspace/src/third_party/diana_ros2/diana_robot_state_broadcaster/src/diana_robot_state_broadcaster.cpp && \
    sed -i 's/getRobotNameFromDescription() const/getRobotNameFromDescription()/g' \
    /workspace/src/third_party/diana_ros2/diana_example_controllers/{src/model_example_controller.cpp,include/diana_example_controllers/model_example_controller.hpp} && \
    sed -i '/<test_depend>diana_gazebo_bringup<\/test_depend>/d' \
    /workspace/src/third_party/diana_ros2/diana_bringup/package.xml && \
    source /opt/ros/jazzy/setup.bash && \
    cd /workspace/src && \
    colcon build --symlink-install --packages-up-to diana_bringup diana_example_controllers diana_robot_state_broadcaster diana_gripper --packages-skip diana_gazebo_hardware diana_gazebo_bringup --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_TESTS=OFF

####################################################################################################
# Stage: dev
FROM deps AS dev

# Add development and debugging tools
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    curl \
    iputils-ping \
    vim-tiny \
    wget \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY src/third_party/diana_follower_controllers /workspace/src/third_party/diana_follower_controllers

RUN source /opt/ros/jazzy/setup.bash && \
    source /workspace/src/install/setup.bash && \
    cd /workspace/src && \
    colcon build --symlink-install --packages-select diana_follower_controllers --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="Diana 3 Robot Follower" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="diana3-robot"
ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]

####################################################################################################
# Stage: prod
FROM deps AS prod

COPY src/third_party/diana_follower_controllers /workspace/src/third_party/diana_follower_controllers

RUN source /opt/ros/jazzy/setup.bash && \
    source /workspace/src/install/setup.bash && \
    cd /workspace/src && \
    colcon build --packages-select diana_follower_controllers --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="Diana 3 Robot Follower" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="diana3-robot"
ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]
