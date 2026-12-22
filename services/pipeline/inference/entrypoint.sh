#!/bin/bash

set -euo pipefail

# Large DDS messages; only a privileged host-network container (the deployment's) can write these host-wide keys
tune_dds() {
    local key=$1 value=$2
    # Read back: sysctl exits 0 on a read-only key
    sysctl -q -w "$key=$value" 2>/dev/null || true
    local actual
    # Key absent outside the init netns on older kernels
    actual=$(sysctl -n "$key" 2>/dev/null) || actual=unreadable
    if [[ "$actual" != "$value" ]]; then
        echo "entrypoint: $key is $actual, not $value; large DDS messages may drop" >&2
    fi
}
tune_dds net.core.rmem_max 2147483647
tune_dds net.ipv4.ipfrag_high_thresh 134217728
tune_dds net.ipv4.ipfrag_time 3

# ROS setup scripts read unset variables
set +u
source /opt/ros/jazzy/setup.bash
set -u

# exec so the stop signal reaches the app and its lifespan shutdown runs; the image build already synced the env
exec uv run --no-sync src/main.py --ros-args --log-level rmw_cyclonedds_cpp:=ERROR
