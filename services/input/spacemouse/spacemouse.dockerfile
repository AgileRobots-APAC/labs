####################################################################################################
# Stage: deps
####################################################################################################

FROM ros:humble-ros-base AS deps

ENV PYTHONUNBUFFERED=1

SHELL ["/bin/bash", "-c"]

WORKDIR /workspace

# Install system and ROS 2 dependencies
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        libeigen3-dev \
        libfmt-dev \
        libpoco-dev \
        libhidapi-dev \
        python3-pip \
        python3-rosdep \
        python3-vcstool \
        python3-colcon-common-extensions \
        ros-humble-pinocchio \
        ros-humble-geometry-msgs \
        ros-humble-rmw-cyclonedds-cpp \
        ros-humble-cyclonedds && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Initialize rosdep if necessary
RUN if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then \
        rosdep init; \
    fi

# Install libfranka
ARG LIBFRANKA_VERSION=0.15.0

RUN git clone --recursive \
        --branch "${LIBFRANKA_VERSION}" \
        https://github.com/frankarobotics/libfranka.git \
        /tmp/libfranka && \
    source /opt/ros/humble/setup.bash && \
    cd /tmp/libfranka && \
    mkdir build && \
    cd build && \
    cmake \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTS=OFF \
        .. && \
    cmake --build . -j "$(nproc)" && \
    cpack -G DEB && \
    dpkg -i libfranka*.deb && \
    cd /workspace && \
    rm -rf /tmp/libfranka

# Install franka_ros2 and robot description
ARG FRANKA_ROS2_VERSION=v2.0.1
ARG FRANKA_DESCRIPTION_VERSION=1.0.0

RUN mkdir -p /tmp/franka_ros2 && \
    cd /tmp/franka_ros2 && \
    git clone --recursive \
        --branch "${FRANKA_ROS2_VERSION}" \
        https://github.com/frankarobotics/franka_ros2.git && \
    git clone --recursive \
        --branch "${FRANKA_DESCRIPTION_VERSION}" \
        https://github.com/frankarobotics/franka_description.git && \
    sed -i '/^    urdf)$/i\    controller_interface' \
        franka_ros2/franka_semantic_components/CMakeLists.txt && \
    sed -i '/<depend>hardware_interface<\/depend>/a\  <depend>controller_interface</depend>' \
        franka_ros2/franka_semantic_components/package.xml && \
    source /opt/ros/humble/setup.bash && \
    apt-get update && \
    rosdep update && \
    rosdep install \
        --from-paths . \
        --ignore-src \
        --rosdistro humble \
        -y && \
    colcon build \
        --install-base /opt/ros/humble/franka \
        --cmake-args \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTING=OFF && \
    cd /workspace && \
    rm -rf /tmp/franka_ros2 && \
    rm -rf /var/lib/apt/lists/*

# Install SpaceMouse Python dependencies
COPY src/third_party/franka_spacemouse/requirements.txt \
    /workspace/requirements.txt

RUN pip3 install --no-cache-dir \
    -r /workspace/requirements.txt

# Copy SpaceMouse ROS 2 packages
COPY src/third_party/franka_spacemouse/src/ \
    /workspace/src/

# Install SpaceMouse ROS 2 dependencies
RUN source /opt/ros/humble/setup.bash && \
    source /opt/ros/humble/franka/setup.bash && \
    apt-get update && \
    sed -i 's|<depend>sensor-msgs</depend>|<depend>sensor_msgs</depend>|' \
        /workspace/src/gripper_manager/package.xml && \
    rosdep install \
        --from-paths /workspace/src \
        --ignore-src \
        --rosdistro humble \
        -y && \
    rm -rf /var/lib/apt/lists/*

####################################################################################################
# Stage: dev
####################################################################################################

FROM deps AS dev

# Install development and debugging tools
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        curl \
        iputils-ping \
        vim-tiny \
        wget && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Build SpaceMouse ROS 2 packages
RUN source /opt/ros/humble/setup.bash && \
    source /opt/ros/humble/franka/setup.bash && \
    colcon build \
        --symlink-install \
        --cmake-args \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTING=OFF

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT

LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="SpaceMouse" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="spacemouse"

ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]

####################################################################################################
# Stage: prod
####################################################################################################

FROM deps AS prod

# Build SpaceMouse ROS 2 packages
RUN source /opt/ros/humble/setup.bash && \
    source /opt/ros/humble/franka/setup.bash && \
    colcon build \
        --cmake-args \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTING=OFF

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT

LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="SpaceMouse" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="spacemouse"

ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]
