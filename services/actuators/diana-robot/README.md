# Diana3 / Humble migration status

This service preserves the LABS Franka follower design, PD law, velocity filter,
MotionGenerator, ROS topics and controller lifecycle callbacks. The P0/P1 software
contract passed isolated Humble controller-manager + injected SDK tests. It is
**not approved for real hardware**: the LABS launch still rejects real mode before
constructing bringup actions. Mock evidence does not certify physical stopping.

The native Humble 2.54.3 manager only logs controller update `ERROR`. The existing
Coordinator now handles Diana faults outside the realtime update: it requests
controller deactivation, verifies inactive state and seven unclaimed effort
interfaces, and only then acknowledges IDLE. Diana faults do not automatically
recover. Normal STOP and process SIGINT/SIGTERM use the same verified path while
the ROS executor remains alive. Failed STOP is not reported as IDLE.

SDK read/write errors also make hardware interfaces unavailable. An explicitly
authorized, single-file ResourceManager patch permits releasing **existing claims
in stop-only requests**; activation and mixed switches remain rejected. It is
built at ros2_control `2.54.3`, commit
`65d389596953cb4656c4216a3f0bc08a73230739`, only in the Diana image under
`/opt/diana-ros2-control`. Host ROS and Franka images are unchanged. The ROS library
build deliberately excludes the SDK dependency prefix from CMake resolution.

## Source ownership and blocked prerequisites

The Diana follower is an ordinary, locally maintained LABS package (not a Git
submodule), derived from `franka_follower_controllers` 0.3.1. Preserve the existing
watchdog, timestamp/name/finite/limit validation, fault latch, target invalidation
on deactivation and disabled automatic collision configuration.

The upstream GELLO submodule remains unchanged. The existing
Diana driver edits included a Jazzy broadcaster API change alongside important
hardware stop/mutex/error-handling protections. With explicit user approval, only
the broadcaster parameter lookup and hardware visibility include were restored
to the native Humble versions; the stop/mutex/error protections remain unchanged. A clean upstream checkout loses those
protections. Do **not** reset the vendor workspace to make the build pass.
The Docker source gate pins the existing four-file driver candidate in
`diana-source.sha256`, including its uncommitted protections. It refuses other
changes, missing stop protections, and a reintroduction of the Jazzy broadcaster
API. The manifest was updated after the two explicitly authorized vendor edits. No commit or discard of user work is required. Source hashes/signature
checks prevent accidental substitution; they do not validate hardware safety.

Pinned source baseline (driver content also bound by the four-file manifest):

| Repository | Revision |
| --- | --- |
| diana_ros2, native Humble branch | `0e065bdb7953df7b8facdebabf8568b494c99710` |
| diana_description, 0.1.0 | `92786660df762ff4cb803ab508d28a935ae87e96` |
| diana_libfranka_overlay, Diana3 | `294a7c022ddac2802edcdbff272be1857964572a` |
| libfranka, 0.18.2 | `b9091305cbfa9bb3d106c6dbfa58f1aa880d9e4d` |
| libfranka/common | `d96c221a32c343384cbe2f77c61116ed58b84231` |

The overlay context must be a self-contained clone. Missing pinned nested
submodules may be fetched only inside the image copy when network dependency
preparation is authorized. Host sources are never initialized/reset/repaired.
An entirely disconnected build needs those submodules already in its input/cache. The manufacturer patch is applied only to the image copy, only to pristine pinned SDK input. Already-patched or dirty SDK input is
rejected without resetting, reversing or applying another patch.
No upstream libfranka 0.20.5 fallback or `/tmp` SDK contexts are used.
SDK release/controller firmware compatibility remains a separate validation.

The SDK dependency image is configurable through `DIANA_SDK_DEPS_IMAGE`
(default `diana-lab-sdk:20261010`). The input used here has image ID
`sha256:d7fa72ba6453350c764f106e019d14c4555d181b3fecabbcef5e7d3b424f8503`,
Ubuntu 22.04, Pinocchio 3.4.0 and Boost 1.87. Its existing locked C++ dependency
prefix is copied without exposing its Python modules through PYTHONPATH. Runtime
RPATH resolves the real versioned libraries. `rosdep` skips only its Pinocchio
key; it must not install the current repository's Pinocchio 4.x. Ubuntu's fmt 8
is installed explicitly so the SDK does not fetch fmt 11 as a fallback. MoveIt
Core/Msgs are supplied by Docker because the vendor example-controller CMake
requires them but its manifest omits them. Vendor CMake/XML are unchanged.


## Configuration and offline checks

From the LABS root, supply stable absolute paths in your shell or deployment
`.env`. Adapt the parent directory to your installation; do not point to temporary
SDK exports:

```bash
export DIANA_ROS2_SOURCE="$(realpath ../diana_ros2)"
export DIANA_DESCRIPTION_SOURCE="$(realpath ../diana_description)"
export DIANA_OVERLAY_SOURCE="$(realpath ../diana_libfranka_overlay)"
export FRANKA_MSGS_SOURCE="$(realpath ../franka_ros2_ws/src/franka_msgs)"

BUILD_TARGET=dev docker compose -f services/actuators/diana-robot/docker-compose.yml config --quiet
BUILD_TARGET=prod docker compose -f services/actuators/diana-robot/docker-compose.yml config --quiet

docker image inspect ros:humble-ros-base
```

With explicit permission to download images and container-local dependencies,
build the candidate without starting services:

```bash
BUILD_TARGET=dev docker compose -f services/actuators/diana-robot/docker-compose.yml build
```

For an entirely disconnected build, after the required dependency layers have
been cached, use:

```bash
DIANA_BUILD_NETWORK=none BUILD_TARGET=dev \
  docker compose -f services/actuators/diana-robot/docker-compose.yml build
```

`network=none` restricts build RUN steps. BuildKit can still attempt registry
metadata resolution; an entirely disconnected build also requires locally
available base images/build cache and registry access disabled externally.
APT/rosdep layers need an existing cache or a prepared dependency image. An empty
cache cannot support a fresh offline build. No host system dependencies are installed. Docker images and image-local
dependencies may be downloaded with explicit user authorization.

Unset source variables resolve to deliberately nonexistent absolute
`/configuration-required/...` paths. A build needs explicit valid paths, while
`stop`/`down` can still parse the Compose file without build inputs. This keeps
stopping independent of source checkout availability.

The existing Task commands are unchanged. With source variables exported,
`BUILD_TARGET=prod task build SERVICE=diana-robot BUILD_TARGET=prod` uses the prod
stage. Exporting `BUILD_TARGET` is necessary because the existing Taskfile passes
its task variable as a build argument, not as Compose interpolation environment.

## Integration blockers

- Standard Humble uses Python 3.10. LABS Data Collection and pipeline-configs
  declare Python >=3.12. Their Python dependency lock/API compatibility must be
  checked before approving a Humble build; do not just change their base image or
  use Jazzy rclpy with a Humble Python environment.
- The Diana example now expects verified Humble Coordinator and Data Collection
  images (`DIANA_COORDINATOR_IMAGE`, `DIANA_DATA_COLLECTION_IMAGE`). Its entrypoint
  guards reject Jazzy. The Coordinator Humble image was built and its existing
  source also compiled on Jazzy after an equivalent service-QoS API conversion.
  Data Collection still needs the separately reviewed Python compatibility changes.
- The original `franka-gello` serial acquisition, Publisher and Mapper are reused.
  Its default `robot_type=fr3` keeps the original absolute normalization, signs,
  offsets, FR3 clipping, topic and gripper behavior. Four upstream files were
  modified only after explicit authorization (three implementation files and two
  parameter-forwarding lines in the launch file).
- Opt-in `robot_type=diana3` requires seven axes, no gripper, and an explicit
  `expected_gello_name` matching `gello_name` and the stable serial path. Acquisition
  time is recorded on successful polling; missing/stale or duplicate cached
  samples are not published. JointState timestamps retain acquisition age.
  This validates configured identity, not physical calibration or authenticity.
- The Diana mapper outputs continuous coordinates with direction/offset already
  applied, without FR3 clipping. Set `relative_gello: true` and
  `expected_gello_frame: "gello/<expected_gello_name>"` at the existing follower
  boundary. On **every activation**, it captures actual seven-axis hardware
  positions and a fresh GELLO reference, then computes
  `q_target = q_robot_start + (q_gello - q_gello_start)`.
  No second sign/offset transform is applied. The resulting target must satisfy
  the Diana URDF limits; invalid input latches ERROR before new PD output.
  Stop invalidates the reference and clears the target buffer.
- The ignored Diana example enables relative mode but deliberately contains
  `CONFIGURE_STABLE_DEVICE_ID`; replace it only with independently verified Diana
  GELLO identity/calibration. No FR3 calibration was copied. The standalone Diana
  preview remains unchanged; no duplicate node/framework was added.

The existing `run_sim_task.sh` is retained because it contains stop/fault/feedback
checks without a validated Humble equivalent. It is a legacy Jazzy workflow and
must not be used as evidence that this Humble deployment is complete. Its stop
paths were not removed or exercised. The example directory is currently ignored
by the root `.gitignore`; its Compose edit needs explicit review when preparing
any future commit. This change does not alter `.gitignore` or stage files.

## Offline follower tests

Use a supported, already provisioned ROS environment. With `/opt/ros/humble`
absent these commands cannot certify Humble. CMake compiles only this package,
not the vendor driver or the full LABS workspace:

```bash
source /opt/ros/humble/setup.bash
cmake -S services/actuators/diana-robot/src/third_party/diana_follower_controllers \
  -B /tmp/diana3-follower-test -DBUILD_TESTING=ON \
  -DCMAKE_INSTALL_PREFIX=/tmp/diana3-follower-test-install
cmake --build /tmp/diana3-follower-test -j2
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=231 \
  ctest --test-dir /tmp/diana3-follower-test \
    -R '^(test_joint_follower_controller|test_follower_launch)$' --output-on-failure
```

The C++ tests use memory-backed command/state interfaces and local parameter
services, never the Diana hardware loader or SDK. They test callbacks and command
rejection, **not** a controller_manager/driver physical stop. The Python tests
construct launch actions without executing them. Isolated lifecycle integration now covers normal STOP, dropout, stale target
stamp, NaN, Inf, misordered names, follower update rejection, SDK read exception,
SDK write exception and SIGTERM shutdown. All four observations are required:
controller inactive, seven effort claims released, actual Diana hardware stop
requested, and injected SDK session released. Tests also exercise the underlying
ResourceManager claim map after ERROR; its public `is_claimed()` alone hides
unavailable claims and is insufficient evidence.

The test-only plugin and SDK fixtures in `test/stop_contract` are **not installed
in product images**. Build/run them only in a separate `--network none --ipc
private --read-only --cap-drop ALL --security-opt no-new-privileges` container,
with no devices, host network or host IPC. Use ROS domain 232, localhost only,
`DIANA_ISOLATED_TEST=1`, a writable audit mount and explicit SDK injection.
`integration_lifecycle.py` refuses a URDF containing any plugin except
`diana_stop_test/InjectedDiana`. A separate cancellation test runs the actual
SDK destructor against its own loopback MockServer and verifies `cancelMotion`;
that is not communication with a robot. See the stage report for exact commands
and results. SDK cancellation failures, permanently blocked SDK I/O, firmware
compatibility and physical stopping remain outside the demonstrated evidence.
