# Reuse the already locked SDK runtime dependencies; never resolve Pinocchio 4.x.
ARG DIANA_SDK_DEPS_IMAGE=diana-lab-sdk:20261010
FROM ${DIANA_SDK_DEPS_IMAGE} AS sdk_deps

####################################################################################################
# Stage: deps
FROM ros:humble-ros-base AS deps

# Set Python environment variable to flush logs
ENV PYTHONUNBUFFERED=1
ENV MAKEFLAGS="-j2 -l2" CMAKE_BUILD_PARALLEL_LEVEL=2

# Install cyclone dds for ros2 and tuning performance
# https://www.stereolabs.com/docs/ros2/150_dds_and_network_tuning
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ros-humble-rmw-cyclonedds-cpp \
    ros-humble-cyclonedds \
    python3-rosdep \
    python3-colcon-common-extensions \
    build-essential \
    cmake \
    ros-humble-urdf \
    libfmt-dev \
    git \
    python3-vcstool \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    (test -f /etc/ros/rosdep/sources.list.d/20-default.list || rosdep init)

WORKDIR /workspace

COPY --from=sdk_deps /opt/fci-python/lib/python3.10/site-packages/cmeel.prefix /opt/fci-python/lib/python3.10/site-packages/cmeel.prefix
COPY --from=sdk_deps /opt/fci-python-requirements.lock /workspace/sdk-python-requirements.lock
RUN grep -Fxq 'pin==3.4.0' /workspace/sdk-python-requirements.lock && \
    grep -Fxq 'cmeel-boost==1.87.0.1' /workspace/sdk-python-requirements.lock && \
    test -f /opt/fci-python/lib/python3.10/site-packages/cmeel.prefix/lib/libpinocchio_default.so.3.4.0
ENV CMAKE_PREFIX_PATH="/opt/fci-python/lib/python3.10/site-packages/cmeel.prefix"

ENV PYTHONPATH="/workspace/src"

SHELL ["/bin/bash", "-c"]

# Local repositories are supplied explicitly by Compose. Never fetch or reset them here.
COPY --from=diana_ros2 / /workspace/src/third_party/diana_ros2/
COPY --from=diana_description / /workspace/src/third_party/diana_description/
COPY --from=diana_libfranka_overlay / /workspace/src/third_party/diana_libfranka_overlay/

# Pin the exact existing driver candidate, including uncommitted stop protections.
# This is source provenance, not a claim of Humble or physical safety validation.
COPY diana-source.sha256 /workspace/diana-source.sha256
RUN set -euo pipefail; \
    check_source() { \
        local source_status; \
        test "$(git -C "$1" rev-parse --show-toplevel)" = "$1" && \
        test "$(git -C "$1" rev-parse HEAD)" = "$2" && \
        source_status="$(git -C "$1" status --porcelain --untracked-files=all --ignore-submodules=all)" && \
        test -z "$source_status"; \
    }; \
    DRIVER=/workspace/src/third_party/diana_ros2; \
    test "$(git -C "$DRIVER" rev-parse --show-toplevel)" = "$DRIVER"; \
    test "$(git -C "$DRIVER" rev-parse HEAD)" = 0e065bdb7953df7b8facdebabf8568b494c99710; \
    DRIVER_UNTRACKED="$(git -C "$DRIVER" ls-files --others --exclude-standard)"; \
    test -z "$DRIVER_UNTRACKED"; \
    git -C "$DRIVER" diff --no-renames --name-only HEAD -- | while IFS= read -r file; do \
        case "$file" in \
            diana_hardware/include/diana_hardware/diana_hardware_interface.hpp|diana_hardware/src/diana_hardware_interface.cpp|diana_hardware/src/robot.cpp|diana_robot_state_broadcaster/src/diana_robot_state_broadcaster.cpp) ;; \
            *) echo "BLOCKED: unreviewed driver file: $file" >&2; exit 1 ;; \
        esac; \
    done; \
    sha256sum --check /workspace/diana-source.sha256; \
    grep -Fq 'DianaHardwareInterface::on_error' "$DRIVER/diana_hardware/src/diana_hardware_interface.cpp" && \
    grep -Fq 'DianaHardwareInterface::stopAfterError_' "$DRIVER/diana_hardware/src/diana_hardware_interface.cpp" || \
        { echo 'BLOCKED: existing driver stop protections must be retained' >&2; exit 1; }; \
    grep -Fq 'this_node->get_parameter("robot_description", robot_description)' "$DRIVER/diana_robot_state_broadcaster/src/diana_robot_state_broadcaster.cpp" || \
        { echo 'BLOCKED: native Humble broadcaster API restoration requires vendor authorization' >&2; exit 1; }; \
    DESCRIPTION=/workspace/src/third_party/diana_description; \
    test "$(git -C "$DESCRIPTION" rev-parse --show-toplevel)" = "$DESCRIPTION"; \
    test "$(git -C "$DESCRIPTION" rev-parse HEAD)" = 92786660df762ff4cb803ab508d28a935ae87e96; \
    test -z "$(git -C "$DESCRIPTION" ls-files --others --exclude-standard)"; \
    git -C "$DESCRIPTION" diff --no-renames --name-only HEAD -- | while IFS= read -r file; do \
        case "$file" in \
            robots/diana3/joint_limits.yaml) ;; \
            *) echo "BLOCKED: unreviewed description file: $file" >&2; exit 1 ;; \
        esac; \
    done; \
    printf '%s  %s\n' 15dcaa4e45d83c480a3f5ae031cdc3e0713561780bd3e73630c316e35a94b789 \
        "$DESCRIPTION/robots/diana3/joint_limits.yaml" | sha256sum --check -; \
    check_source /workspace/src/third_party/diana_libfranka_overlay 294a7c022ddac2802edcdbff272be1857964572a; \
    test "$(cat /workspace/src/third_party/diana_libfranka_overlay/VERSION)" = '0.18.2'

# Populate missing pinned submodules only inside the image copy. This does not
# run select_diana_arm.sh (which resets/checks out sources) or alter host SDKs.
RUN set -euo pipefail; \
    if ! test -e /workspace/src/third_party/diana_libfranka_overlay/libfranka/.git; then \
        git -C /workspace/src/third_party/diana_libfranka_overlay submodule update --init --recursive; \
    fi; \
    test "$(git -C /workspace/src/third_party/diana_libfranka_overlay/libfranka rev-parse --show-toplevel)" = /workspace/src/third_party/diana_libfranka_overlay/libfranka; \
    test "$(git -C /workspace/src/third_party/diana_libfranka_overlay/libfranka rev-parse HEAD)" = b9091305cbfa9bb3d106c6dbfa58f1aa880d9e4d; \
    if ! test -e /workspace/src/third_party/diana_libfranka_overlay/libfranka/common/.git; then \
        git -C /workspace/src/third_party/diana_libfranka_overlay/libfranka submodule update --init --recursive; \
    fi; \
    test "$(git -C /workspace/src/third_party/diana_libfranka_overlay/libfranka/common rev-parse --show-toplevel)" = /workspace/src/third_party/diana_libfranka_overlay/libfranka/common; \
    test "$(git -C /workspace/src/third_party/diana_libfranka_overlay/libfranka/common rev-parse HEAD)" = d96c221a32c343384cbe2f77c61116ed58b84231

# Require a pristine pinned SDK. Already-patched or dirty host SDK input is
# rejected, never reset/reversed/repatched. Apply the vendor patch once to the image copy.
RUN set -euo pipefail; \
    SDK=/workspace/src/third_party/diana_libfranka_overlay/libfranka; \
    PATCH=/workspace/src/third_party/diana_libfranka_overlay/patches/diana3.patch; \
    SDK_STATUS="$(git -C "$SDK" status --porcelain --untracked-files=all --ignore-submodules=all)"; \
    COMMON_STATUS="$(git -C "$SDK/common" status --porcelain --untracked-files=all)"; \
    test -z "$SDK_STATUS$COMMON_STATUS" || \
        { echo 'BLOCKED: SDK input is already patched or dirty; a pristine pinned source is required' >&2; exit 1; }; \
    cd "$SDK"; \
    git apply --check --whitespace=nowarn "$PATCH"; \
    git apply --whitespace=nowarn "$PATCH"; \
    test "$(sed -n 's/^constexpr double kMaxTranslationalJerk = \([0-9.]*\).*/\1/p' /workspace/src/third_party/diana_libfranka_overlay/libfranka/include/franka/rate_limiting.h)" = '2500'

# Cache metadata separately from dependency installation.
RUN apt-get update && rosdep update --rosdistro humble

# Exclude simulation packages and test-only dependencies without editing vendor XML.
RUN source /opt/ros/humble/setup.bash && \
    colcon list --base-paths /workspace/src/third_party \
        --packages-ignore diana_gazebo_hardware diana_gazebo_bringup \
        --packages-up-to diana_bringup diana_example_controllers diana_robot_state_broadcaster diana_gripper \
        --paths-only > /workspace/dependency-paths.txt && \
    test -s /workspace/dependency-paths.txt && \
    xargs rosdep install --ignore-src --rosdistro humble -y --skip-keys pinocchio \
        --dependency-types build --dependency-types buildtool \
        --dependency-types build_export --dependency-types buildtool_export --dependency-types exec \
        --from-paths < /workspace/dependency-paths.txt && \
    rm -rf /var/lib/apt/lists/*

# These example-controller CMake requirements are missing from the vendor manifest.
# Supply packages in the image; keep vendor CMake/XML unchanged.
RUN apt-get update && \
    apt-get --simulate install ros-humble-moveit-core ros-humble-moveit-msgs > /workspace/moveit-install-plan.txt && \
    ! grep -q '^Inst ros-humble-pinocchio ' /workspace/moveit-install-plan.txt && \
    apt-get install -y --no-install-recommends ros-humble-moveit-core ros-humble-moveit-msgs && \
    rm -rf /var/lib/apt/lists/*

RUN source /opt/ros/humble/setup.bash && \
    cd /workspace/src && \
    colcon build --symlink-install --executor sequential --packages-up-to diana_bringup diana_example_controllers diana_robot_state_broadcaster diana_gripper \
        --packages-ignore diana_gazebo_hardware diana_gazebo_bringup \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_TESTS=OFF \
        -DCMAKE_BUILD_RPATH=/opt/fci-python/lib/python3.10/site-packages/cmeel.prefix/lib \
        -DCMAKE_INSTALL_RPATH=/opt/fci-python/lib/python3.10/site-packages/cmeel.prefix/lib

# Authorized, Diana-only stop correction on the same Humble ros2_control release.
# No activation is allowed on unavailable interfaces; only existing stop claims can be released.
COPY patches/humble-resource-manager-stop-only.patch /workspace/patches/humble-resource-manager-stop-only.patch
RUN git clone --depth 1 --branch 2.54.3 https://github.com/ros-controls/ros2_control.git /workspace/ros2-control-src && \
    test "$(git -C /workspace/ros2-control-src rev-parse HEAD)" = 65d389596953cb4656c4216a3f0bc08a73230739 && \
    cd /workspace/ros2-control-src && \
    git apply --check /workspace/patches/humble-resource-manager-stop-only.patch && \
    git apply /workspace/patches/humble-resource-manager-stop-only.patch && \
    unset CMAKE_PREFIX_PATH && \
    source /opt/ros/humble/setup.bash && \
    colcon build --base-paths /workspace/ros2-control-src/hardware_interface \
        --build-base /workspace/ros2-control-build --install-base /opt/diana-ros2-control \
        --executor sequential --packages-select hardware_interface \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF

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
    ros-humble-ament-cmake-gtest \
    ros-humble-ament-cmake-pytest \
    ros-humble-ament-lint-auto \
    ros-humble-ament-lint-common \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY src/third_party/diana_follower_controllers /workspace/src/third_party/diana_follower_controllers

RUN source /opt/ros/humble/setup.bash && \
    source /workspace/src/install/setup.bash && \
    source /opt/diana-ros2-control/local_setup.bash && \
    cd /workspace/src && \
    colcon build --symlink-install --packages-select diana_follower_controllers --packages-ignore diana_gazebo_hardware diana_gazebo_bringup --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF

COPY entrypoint.sh /workspace/entrypoint.sh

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

CMD ["/workspace/entrypoint.sh"]

####################################################################################################
# Stage: prod
FROM deps AS prod

COPY src/third_party/diana_follower_controllers /workspace/src/third_party/diana_follower_controllers

RUN source /opt/ros/humble/setup.bash && \
    source /workspace/src/install/setup.bash && \
    source /opt/diana-ros2-control/local_setup.bash && \
    cd /workspace/src && \
    colcon build --packages-select diana_follower_controllers --packages-ignore diana_gazebo_hardware diana_gazebo_bringup --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DBUILD_TESTING=OFF

COPY entrypoint.sh /workspace/entrypoint.sh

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

CMD ["/workspace/entrypoint.sh"]
