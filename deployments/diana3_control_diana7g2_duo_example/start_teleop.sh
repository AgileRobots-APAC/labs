#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/jazzy/setup.bash
source /workspace/src/install/setup.bash

exec 9>/tmp/diana-teleop-start.lock
flock -n 9 || { echo 'A teleoperation startup is already running.' >&2; exit 1; }

ready=move_to_position_controller
leader=joint_leader_controller
follower=joint_follower_controller
case "${TELEOP_PAIR:-LEFT}" in
  LEFT)
    sides=(left)
    ;;
  RIGHT)
    sides=(right)
    ;;
  BOTH)
    sides=(left right)
    ;;
  *)
    echo "Invalid TELEOP_PAIR: $TELEOP_PAIR" >&2
    exit 2
    ;;
esac
leaders=() followers=()
declare -A started=()

ros() {
  timeout 8s ros2 "$@"
}

list_controllers() {
  ros control list_controllers -c "/$1/controller_manager"
}

controller_state() {
  awk -v name="$1" '$1 == name { print $NF }'
}

switch_controllers() {
  local arm=$1
  shift
  ros control switch_controllers -c "/$arm/controller_manager" --strict "$@"
}

has_boolean_parameter() {
  local value
  value=$(ros param get "$1" "$2") && [[ $value == "Boolean value is: $3" ]]
}

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

stop_after_failure() {
  local result=$? arm controllers controller
  if (( result == 0 )); then
    return
  fi
  wait || true
  # Stop leader feedback first if it was activated during this startup.
  for arm in "${leaders[@]}" "${followers[@]}"; do
    [[ ${started[$arm]:-0} == 1 ]] || continue
    if ! controllers=$(list_controllers "$arm"); then
      printf 'Could not check %s after startup failure. Check the robot locally.\n' "$arm" >&2
      continue
    fi
    controller=$(awk -v ready="$ready" -v leader="$leader" -v follower="$follower" '
      $NF == "active" && ($1 == ready || $1 == leader || $1 == follower) {print $1}
    ' <<< "$controllers")
    if [[ -n $controller ]] && ! switch_controllers "$arm" --deactivate "$controller"; then
      printf 'Could not stop %s after startup failure. Check the robot locally.\n' "$arm" >&2
    fi
  done
}

trap stop_after_failure EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_controllers() {
  local arm=$1 operating=$2 controllers hardware ready_state
  local deadline=$((SECONDS + 40))
  until (( SECONDS >= deadline )); do
    if controllers=$(list_controllers "$arm" 2>/dev/null); then
      if awk '$NF == "active" && $2 !~ /Broadcaster$/ { found=1 } END { exit !found }' <<< "$controllers"; then
        fail "$arm already has an active motion controller. Stop the session before starting again."
      fi
      ready_state=$(controller_state "$ready" <<< "$controllers")
      if [[ $ready_state == inactive && $(controller_state "$operating" <<< "$controllers") == inactive &&
            $(controller_state joint_state_broadcaster <<< "$controllers") == active ]]; then
        hardware=$(ros control list_hardware_components -c "/$arm/controller_manager")
        if ! awk -v name="${arm}_DianaHardwareInterface" '
          $1 == "name:" { match_arm = ($2 == name) }
          match_arm && $1 == "state:" && $NF == "label=active" { active=1 }
          END { exit !active }
        ' <<< "$hardware"; then
          fail "$arm hardware is not active. Check the driver and robot status."
        fi
        return
      fi
    fi
    sleep 0.5
  done
  fail "$arm did not load the required controllers. Check $operating (and $ready on the leader) in its YAML and logs."
}

printf 'Waiting for the selected robots and controllers\n'
for side in "${sides[@]}"; do
  leaders+=("leader_$side")
  followers+=("follower_$side")
  wait_for_controllers "leader_$side" "$leader"
  wait_for_controllers "follower_$side" "$follower"
  has_boolean_parameter "/follower_$side/$follower" sync_after_activation True ||
    fail "follower_$side requires sync_after_activation: true."
  has_boolean_parameter "/leader_$side/$leader" use_input_topic True ||
    fail "leader_$side requires use_input_topic: true."
done

homing_arms=("${leaders[@]}" "${followers[@]}")
for arm in "${homing_arms[@]}"; do
  ros param set "/$arm/$ready" process_finished false
  has_boolean_parameter "/$arm/$ready" process_finished False ||
    fail "Could not reset the homing completion flag for $arm."
done

homing_pids=()
for arm in "${homing_arms[@]}"; do
  printf 'Moving %s to its configured starting position\n' "$arm"
  started[$arm]=1
  switch_controllers "$arm" --activate "$ready" &
  homing_pids+=("$!")
done

homing_failed=false
for i in "${!homing_pids[@]}"; do
  if ! wait "${homing_pids[i]}"; then
    printf 'Could not start homing for %s\n' "${homing_arms[i]}" >&2
    homing_failed=true
  fi
done

if [[ $homing_failed == true ]]; then
  fail "Could not start homing on all selected robots."
fi

deadline=$((SECONDS + 60))
for arm in "${homing_arms[@]}"; do
  until has_boolean_parameter "/$arm/$ready" process_finished True; do
    states=$(list_controllers "$arm")
    [[ $(controller_state "$ready" <<< "$states") == active ]] || fail "$arm stopped during homing."
    (( SECONDS < deadline )) || fail "Timed out waiting for $arm to finish homing."
    sleep 0.5
  done
done

for arm in "${followers[@]}"; do
  # Both robots have completed homing and alignment checks.
  printf 'Handing over %s to %s\n' "$arm" "$follower"
  started[$arm]=1
  switch_controllers "$arm" --deactivate "$ready" --activate "$follower"
done
for arm in "${followers[@]}"; do
  # ros2 topic echo filters the extracted string when --field data is set.
  state=$(timeout 30s ros2 topic echo --once --qos-reliability reliable \
    --qos-durability transient_local --field data \
    --filter 'm in ("FOLLOWING", "INACTIVE")' "/$arm/$follower/state" std_msgs/msg/String) ||
    fail "$arm did not report FOLLOWING. Check its robot status and logs."
  grep -Fxq FOLLOWING <<< "$state" || fail "$arm became inactive during synchronization. Check its robot status and logs."
done

for arm in "${followers[@]}"; do
  states=$(list_controllers "$arm")
  [[ $(controller_state "$follower" <<< "$states") == active ]] || fail "$arm stopped after synchronization."
done
for arm in "${leaders[@]}"; do
  printf 'Handing over %s to %s\n' "$arm" "$leader"
  switch_controllers "$arm" --deactivate "$ready" --activate "$leader"
done

printf 'Teleoperation started with force feedback\n'
