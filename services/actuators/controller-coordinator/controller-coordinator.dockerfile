####################################################################################################
# Stage: base
ARG ROS_DISTRO=jazzy
FROM ros:${ROS_DISTRO}-ros-base AS base
ARG ROS_DISTRO
ARG ROS_PYTHON_VERSION=3.12
ENV ROS_PYTHON_VERSION=${ROS_PYTHON_VERSION}

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    ros-${ROS_DISTRO}-cyclonedds \
    python3-rosdep \
    git \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    rosdep init || true

WORKDIR /workspace

SHELL ["/bin/bash", "-c"]

# RUN mkdir -p \
RUN --mount=type=secret,id=gitlab_netrc,target=/root/.netrc,required=true \
    mkdir -p \
        /workspace/src/third_party/franka_ros2 \
        /workspace/src/third_party/diana_ros2 && \
    git clone --depth 1 --branch v3.6.1 \
        https://github.com/frankarobotics/franka_ros2.git \
        /tmp/coordinator-franka-source && \
    # git clone --depth 1 --branch 0.1.0 \
    #     https://github.com/AgileRobots-APAC/diana_ros2.git \
    #     /tmp/coordinator-diana-source && \
    git clone --depth 1 --branch jazzy \
        http://10.11.0.11/agileapac/dianaros2/diana_ros2.git \
        /tmp/coordinator-diana-source && \
    cp -a /tmp/coordinator-franka-source/franka_msgs \
        /workspace/src/third_party/franka_ros2/franka_msgs && \
    cp -a /tmp/coordinator-diana-source/diana_msgs \
        /workspace/src/third_party/diana_ros2/diana_msgs && \
    rm -rf /tmp/coordinator-franka-source \
        /tmp/coordinator-diana-source

RUN source /opt/ros/${ROS_DISTRO}/setup.bash && \
    cd /workspace/src && \
    colcon build \
        --packages-up-to franka_msgs diana_msgs \
        --cmake-args -DCMAKE_BUILD_TYPE=Release

####################################################################################################
# Stage: dev
FROM base AS dev

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    curl \
    iputils-ping \
    vim-tiny \
    wget \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

ENV PYTHONPATH="/opt/ros/${ROS_DISTRO}/lib/python${ROS_PYTHON_VERSION}/site-packages:${PYTHONPATH}:/workspace/src"

SHELL ["/bin/bash", "-c"]
COPY src/controller_coordinator/package.xml src/controller_coordinator/package.xml

# Install dependencies and build
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-ament-cmake \
        ros-${ROS_DISTRO}-rclcpp \
        ros-${ROS_DISTRO}-rclcpp-action \
        ros-${ROS_DISTRO}-controller-manager-msgs \
        ros-${ROS_DISTRO}-lifecycle-msgs \
        ros-${ROS_DISTRO}-std-srvs \
        ros-${ROS_DISTRO}-std-msgs && \
    rm -rf /var/lib/apt/lists/* 

COPY src src

RUN cd /workspace/src && \
    source /opt/ros/${ROS_DISTRO}/setup.bash && \
    source /workspace/src/install/setup.bash && \
    colcon build --packages-select controller_coordinator --cmake-args -DBUILD_TESTING=OFF

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="Controller Coordinator" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="controller-coordinator"
ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]

####################################################################################################
# Stage: prod
FROM base AS prod

ENV PYTHONPATH="/opt/ros/${ROS_DISTRO}/lib/python${ROS_PYTHON_VERSION}/site-packages:${PYTHONPATH}:/workspace/src"

SHELL ["/bin/bash", "-c"]
COPY src src

# Install dependencies and build
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-ament-cmake \
        ros-${ROS_DISTRO}-rclcpp \
        ros-${ROS_DISTRO}-rclcpp-action \
        ros-${ROS_DISTRO}-controller-manager-msgs \
        ros-${ROS_DISTRO}-lifecycle-msgs \
        ros-${ROS_DISTRO}-std-srvs \
        ros-${ROS_DISTRO}-std-msgs && \
    rm -rf /var/lib/apt/lists/* && \
    cd /workspace/src && \
    source /opt/ros/${ROS_DISTRO}/setup.bash && \
    source /workspace/src/install/setup.bash && \
    colcon build --packages-select controller_coordinator --cmake-args -DBUILD_TESTING=OFF

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="Controller Coordinator" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="controller-coordinator"
ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]
