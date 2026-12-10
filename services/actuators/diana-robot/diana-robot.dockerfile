####################################################################################################
# Stage: deps
ARG UV_VERSION=0.8.22
ARG ROS2_VERSION=jazzy
FROM ghcr.io/astral-sh/uv:${UV_VERSION} as uv

FROM ros:${ROS2_VERSION}-ros-base AS deps
ARG ROS2_VERSION
ENV ROS2_VERSION=${ROS2_VERSION}

COPY --from=uv /uv /usr/local/bin/uv

# Set Python environment variable to flush logs
ENV PYTHONUNBUFFERED=1

# Install cyclone dds for ros2 and tuning performance
# https://www.stereolabs.com/docs/ros2/150_dds_and_network_tuning
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ros-${ROS2_VERSION}-rmw-cyclonedds-cpp \
    ros-${ROS2_VERSION}-cyclonedds \
    python3-rosdep \
    git \
    python3-vcstool \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    rosdep init || true

WORKDIR /workspace

ENV PYTHONPATH="/opt/ros/${ROS2_VERSION}/lib/python3.12/site-packages:${PYTHONPATH}:/workspace/src"

SHELL ["/bin/bash", "-c"]
ARG ROBOT_TYPE=diana3
ENV ROBOT_TYPE=${ROBOT_TYPE}
# Clone and build diana_ros2 and its dependencies 
# RUN mkdir -p /workspace/src/third_party && \
#     cd /workspace/src/third_party && \
    #git clone https://github.com/AgileRobots-APAC/diana_ros2.git -b 0.1.0 && \
RUN --mount=type=secret,id=gitlab_netrc,target=/root/.netrc,required=true \
    mkdir -p /workspace/src/third_party && \
    cd /workspace/src/third_party && \
    git clone https://github.com/AgileRobots-APAC/diana_ros2.git -b 0.2.0 && \
    vcs import diana_ros2 < diana_ros2/dependency.repos && \
    diana_ros2/scripts/select_diana_arm.sh ${ROBOT_TYPE} && \
    find . -name ".git" -type d -execdir git submodule update --init --recursive \;

# Install dependencies and build third-party packages 
RUN apt-get update && \
    rosdep update && \
    rosdep install --from-paths /workspace/src/third_party --ignore-src -r -y && \
    rm -rf /var/lib/apt/lists/* && \
    source /opt/ros/${ROS2_VERSION}/setup.bash && \
    cd /workspace/src && \
    colcon build --symlink-install --packages-skip diana_follower_controllers --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF

####################################################################################################
# Stage: dev
FROM deps AS dev-base

# Add development and debugging tools
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    curl \
    iputils-ping \
    vim-tiny \
    wget \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.agile.image.build-target=$BUILD_TARGET \
    de.agile.image.created=$BUILD_CREATED \
    de.agile.image.git-commit=$GIT_COMMIT \
    de.agile.image.title="Diana Robot Follower" \
    de.agile.image.version=$BUILD_VERSION \
    de.agile.service.name="diana-robot"
ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]

FROM dev-base AS dev

COPY src/third_party/diana_follower_controllers /workspace/src/third_party/diana_follower_controllers

RUN source /opt/ros/${ROS2_VERSION}/setup.bash && \
    source /workspace/src/install/setup.bash && \
    cd /workspace/src && \
    colcon build --symlink-install --packages-select diana_follower_controllers --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF

FROM dev-base AS leader-dev

COPY --from=diana_leader_src /src/third_party/diana_leader_controllers/src/ /workspace/src/third_party/diana_leader_controllers/src/

RUN source /opt/ros/${ROS2_VERSION}/setup.bash && \
    source /workspace/src/install/setup.bash && \
    cd /workspace/src && \
    colcon build --symlink-install \
        --packages-select diana_leader_controllers \
        --cmake-args -DCMAKE_BUILD_TYPE=Release

COPY --from=diana_leader_src --chmod=755 /entrypoint-leader.sh entrypoint.sh

LABEL de.agile.image.title="Diana Robot Leader"

####################################################################################################
# Stage: prod
FROM deps AS prod-base

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.agile.image.build-target=$BUILD_TARGET \
    de.agile.image.created=$BUILD_CREATED \
    de.agile.image.git-commit=$GIT_COMMIT \
    de.agile.image.title="Diana Robot Follower" \
    de.agile.image.version=$BUILD_VERSION \
    de.agile.service.name="diana-robot"
ENV BUILD_CREATED=$BUILD_CREATED \
    BUILD_TARGET=$BUILD_TARGET \
    BUILD_VERSION=$BUILD_VERSION \
    GIT_COMMIT=$GIT_COMMIT

CMD ["./entrypoint.sh"]

FROM prod-base AS leader-prod

COPY --from=diana_leader_src /src/third_party/diana_leader_controllers/src/ /workspace/src/third_party/diana_leader_controllers/src/

RUN source /opt/ros/${ROS2_VERSION}/setup.bash && \
    source /workspace/src/install/setup.bash && \
    cd /workspace/src && \
    colcon build --packages-select diana_leader_controllers \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF

COPY --from=diana_leader_src --chmod=755 /entrypoint-leader.sh entrypoint.sh

LABEL de.agile.image.title="Diana Robot Leader"

FROM prod-base AS prod

COPY src/third_party/diana_follower_controllers /workspace/src/third_party/diana_follower_controllers

RUN source /opt/ros/${ROS2_VERSION}/setup.bash && \
    source /workspace/src/install/setup.bash && \
    cd /workspace/src && \
    colcon build --packages-select diana_follower_controllers --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF
