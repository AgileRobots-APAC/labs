These tests never use a production hardware plugin or a serial device. They are
not copied or installed by the product Dockerfile. `InjectedDiana` executes the
actual DianaHardwareInterface with an explicitly injected mock SDK. The original
vendor stop/mutex/error code is read-only. `test_sdk_cancel` executes the actual
SDK cancellation destructor against its own loopback server in a network-none
container; its mock `cancelMotion` expectation is distinct from a physical ack.

Use the stage report at
`/tmp/diana3-humble-p0-p1-20261030/DIANA3-HUMBLE-P0-P1-EXECUTION.txt`
for the recorded images, full isolation/build commands and test evidence.

CMake inputs: `DIANA_DRIVER_SOURCE` is the driver directory inside the test image;
`DIANA_SDK_SOURCE` is its pinned libfranka0.18.2 source. Build in a writable test
mount with `/opt/ros/humble`, the Diana workspace and `/opt/diana-ros2-control`
sourced. Use CMake's install prefix for this test fixture only. It exports a
test-only plugin XML. Never mount this test install into a real deployment.

`integration_lifecycle.py` requires `/audit/mock.urdf` containing only the injected
test plugin; `/audit` holds all evidence. It runs an actual Humble manager and
Coordinator with simulated targets. Its ready controller is deliberately the
follower itself, to avoid pretending an injected empty dynamics model can test
the real gravity-compensation controller. Production ready/follower switching
is not certified by this harness.

`integration_coordinator.py` runs the actual Coordinator against ROS service
stubs and verifies Diana stop failure acknowledgement and original Franka default
behavior. These scripts must run only in the documented isolated container with
`DIANA_ISOLATED_TEST=1`, `ROS_DOMAIN_ID=232`, localhost only and no device mounts.
