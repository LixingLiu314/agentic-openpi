#!/usr/bin/env bash
# Validate or transactionally start the repository-owned supervised Piper
# puppet drivers.  Default invocation is read-only; --execute is the sole CAN
# mutation/robot-control boundary.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_root="$(cd -- "${script_dir}/.." && pwd -P)"
driver_file="${repo_root}/examples/aloha_real/piper_bridge/puppet_driver.py"
resolver="${repo_root}/scripts/resolve_tailrl_piper_can.py"
stack_lock_helper="${repo_root}/scripts/hold_tailrl_piper_stack_lock.py"

usage() {
  cat <<'EOF'
Usage:
  PIPER_DEPLOY_PYTHON=/path/to/ros-python \
    PIPER_ROS_WORKSPACE=/path/to/Piper_ros_tailrl-ros-noetic \
    bash scripts/start_tailrl_puppet_stack.sh [--execute]

Without --execute this performs read-only dependency, process-topology, ROS
overlay, driver, and immutable USB-serial mapping checks.  With --execute it
first invokes can_config_tailrl_four_arm.sh --apply --up, then starts exactly
two repository-owned supervised MoveJ position/velocity (MIT=0x00) drivers.

Each driver waits for genuinely advancing SDK feedback, latches the measured
joint pose and gripper opening, and only then enables.  It never uses an
implicit zero target.  Command loss enters a measured-pose hold; hardware
fault, stale CAN feedback, or partial enable stops all further SDK writes.

Forbidden concurrently: start_ms_piper.launch / piper_start_ms_node.py,
start_tailrl_four_arm_readonly.launch / piper_tailrl_readonly_node.py, the
legacy start_slave_aloha.launch, piper_start_slave_node.py, or another
puppet_driver.py.  The standalone TailRL bridge owns master CAN; this launcher
starts no master reader or master ROS node.
EOF
}

die() {
  echo "TailRL puppet stack: $*" >&2
  exit 2
}

execute=false
while (($#)); do
  case "$1" in
    --execute)
      execute=true
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      die "unknown argument: $1"
      ;;
  esac
  shift
done

[[ -n "${PIPER_ROS_WORKSPACE:-}" ]] || die "PIPER_ROS_WORKSPACE is required"
[[ -d "${PIPER_ROS_WORKSPACE}" ]] || die "PIPER_ROS_WORKSPACE is not a directory: ${PIPER_ROS_WORKSPACE}"
piper_ros_workspace="$(cd -- "${PIPER_ROS_WORKSPACE}" && pwd -P)"
can_config="${piper_ros_workspace}/can_config_tailrl_four_arm.sh"
piper_setup="${piper_ros_workspace}/devel/setup.bash"
ros_setup="${ROS_NOETIC_SETUP:-/opt/ros/noetic/setup.bash}"
resolver_python="${PIPER_DEPLOY_PYTHON:-python3}"

[[ -f "${driver_file}" ]] || die "repository puppet driver is missing: ${driver_file}"
[[ -f "${resolver}" ]] || die "CAN mapping helper is missing: ${resolver}"
[[ -f "${stack_lock_helper}" ]] || die "stack lock helper is missing: ${stack_lock_helper}"
[[ -f "${can_config}" ]] || die "CAN configuration helper is missing: ${can_config}"
[[ -f "${ros_setup}" ]] || die "ROS Noetic setup is missing: ${ros_setup}"
[[ -f "${piper_setup}" ]] || die "Piper workspace is not built (missing ${piper_setup})"
deploy_python="$(command -v "${resolver_python}")" || die "Python interpreter not found: ${resolver_python}"
[[ "${deploy_python}" != *[[:space:]]* ]] \
  || die "PIPER_DEPLOY_PYTHON path cannot contain whitespace: ${deploy_python}"
command -v ps >/dev/null 2>&1 || die "required command not found: ps"

# shellcheck disable=SC1090
source "${ros_setup}"
# shellcheck disable=SC1090
source "${piper_setup}"

# Validate the exact interpreter before any CAN mutation.  The repository
# driver imports these lazily, but all are required once --execute is crossed.
"${deploy_python}" -c 'import piper_sdk, rospy; from sensor_msgs.msg import JointState; from std_msgs.msg import String, UInt64' \
  >/dev/null 2>&1 \
  || die "PIPER_DEPLOY_PYTHON must import piper_sdk, rospy, sensor_msgs, and std_msgs: ${deploy_python}"

check_conflicting_processes() {
  local pid args reason
  local -a conflicts=()
  while read -r pid args; do
    [[ -n "${pid}" ]] || continue
    [[ "${pid}" == "$$" ]] && continue
    reason=""
    case "${args}" in
      *start_ms_piper.launch* | *piper_start_ms_node.py*)
        reason="MIT-mode Piper stack (0xAD)"
        ;;
      *start_tailrl_four_arm_readonly.launch* | *piper_tailrl_readonly_node.py*)
        reason="four-arm read-only stack (duplicates master/puppet CAN ownership)"
        ;;
      *start_slave_aloha.launch*)
        reason="legacy slave launch (hard-coded can_left/can_right)"
        ;;
      *piper_start_slave_node.py*)
        reason="legacy slave node (cached feedback and no watchdog)"
        ;;
      *piper_bridge/puppet_driver.py*)
        reason="existing supervised puppet driver (duplicate CAN/topic ownership)"
        ;;
    esac
    if [[ -n "${reason}" ]]; then
      conflicts+=("pid=${pid} ${reason}: ${args}")
    fi
  done < <(ps -eo pid=,args=)

  if ((${#conflicts[@]})); then
    echo "Refusing to coexist with an incompatible Piper process:" >&2
    printf '  %s\n' "${conflicts[@]}" >&2
    return 1
  fi
}

master_left_can=""
master_right_can=""
puppet_left_can=""
puppet_right_can=""

load_can_mapping() {
  local mapping_output role interface serial expected_serial
  mapping_output="$("${deploy_python}" "${resolver}" --format tsv)" \
    || die "immutable USB-serial CAN mapping check failed"

  master_left_can=""
  master_right_can=""
  puppet_left_can=""
  puppet_right_can=""
  while IFS=$'\t' read -r role interface serial; do
    [[ "${interface}" =~ ^[[:alnum:]_.:-]{1,15}$ ]] \
      || die "resolver returned unsafe interface name for ${role}: ${interface}"
    case "${role}" in
      master_left)
        expected_serial="0038002A5631511920313857"
        master_left_can="${interface}"
        ;;
      master_right)
        expected_serial="0022002F5443571620393433"
        master_right_can="${interface}"
        ;;
      puppet_left)
        expected_serial="001A00245631511920313857"
        puppet_left_can="${interface}"
        ;;
      puppet_right)
        expected_serial="002200325443571620393433"
        puppet_right_can="${interface}"
        ;;
      *) die "resolver returned unknown Piper role: ${role}" ;;
    esac
    [[ "${serial}" == "${expected_serial}" ]] \
      || die "resolver serial contract mismatch for ${role}: ${serial}"
  done <<<"${mapping_output}"

  [[ -n "${master_left_can}" ]] || die "resolver omitted master_left"
  [[ -n "${master_right_can}" ]] || die "resolver omitted master_right"
  [[ -n "${puppet_left_can}" ]] || die "resolver omitted puppet_left"
  [[ -n "${puppet_right_can}" ]] || die "resolver omitted puppet_right"
}

check_conflicting_processes || exit 4
load_can_mapping

cat <<EOF
TailRL supervised puppet stack configuration:
  repository:          ${repo_root}
  Piper ROS workspace: ${piper_ros_workspace}
  Piper deploy Python: ${deploy_python}
  driver:              ${driver_file}
  master_left:         ${master_left_can} (owned directly by TailRL bridge; no ROS node started)
  master_right:        ${master_right_can} (owned directly by TailRL bridge; no ROS node started)
  puppet_left:         ${puppet_left_can} -> /puppet/joint_left, command /master/joint_left
  puppet_right:        ${puppet_right_can} -> /puppet/joint_right, command /master/joint_right
  implementation:      supervised MoveJ, MIT=0x00, real-CAN freshness, watchdog, SDK-write ACK
EOF

if ! ${execute}; then
  echo "Read-only validation complete; CAN and robots were not changed. Re-run with --execute to start."
  exit 0
fi

child_pids=()
stack_lock_pid=""
stack_lock_input_fd=""
stack_lock_output_fd=""

terminate_children() {
  local pid attempt
  for pid in "${child_pids[@]:-}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  # Give the Python signal handler time to write one fresh measured-pose hold
  # and disconnect.  SIGKILL is only the bounded last resort.
  for pid in "${child_pids[@]:-}"; do
    [[ -n "${pid}" ]] || continue
    for ((attempt = 0; attempt < 100; attempt++)); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 0.02
    done
    if kill -0 "${pid}" 2>/dev/null; then
      kill -KILL "${pid}" 2>/dev/null || true
    fi
    wait "${pid}" 2>/dev/null || true
  done
}

cleanup_all() {
  trap - EXIT INT TERM HUP
  terminate_children
  if [[ -n "${stack_lock_input_fd}" ]]; then
    exec {stack_lock_input_fd}>&-
  fi
  if [[ -n "${stack_lock_output_fd}" ]]; then
    exec {stack_lock_output_fd}<&-
  fi
  if [[ -n "${stack_lock_pid}" ]]; then
    if kill -0 "${stack_lock_pid}" 2>/dev/null; then
      kill -TERM "${stack_lock_pid}" 2>/dev/null || true
    fi
    wait "${stack_lock_pid}" 2>/dev/null || true
  fi
}
trap cleanup_all EXIT
trap 'exit 130' INT TERM HUP

# Acquire one whole-stack flock before CAN configuration or either child can
# open a puppet SDK.  Per-side driver locks remain a second line of defence.
# The helper uses O_NOFOLLOW and retains the FD until this launcher's stdin
# pipe closes, avoiding shell-redirection symlink races in /tmp.
stack_lock_path="/tmp/openpi-tailrl-piper-puppet-stack-001A00245631511920313857-002200325443571620393433.lock"
coproc STACK_LOCK_PROCESS {
  "${deploy_python}" "${stack_lock_helper}" --lock-path "${stack_lock_path}"
}
stack_lock_pid="${STACK_LOCK_PROCESS_PID}"
stack_lock_output_fd="${STACK_LOCK_PROCESS[0]}"
stack_lock_input_fd="${STACK_LOCK_PROCESS[1]}"
stack_lock_status=""
if ! IFS= read -r stack_lock_status <&"${stack_lock_output_fd}"; then
  wait "${stack_lock_pid}" 2>/dev/null || true
  die "whole-stack role lock helper exited before acquiring the lock"
fi
if [[ "${stack_lock_status}" != "LOCKED" ]]; then
  die "whole-stack role lock refused startup: ${stack_lock_status}"
fi

# This is the sole host/CAN mutation in the launcher.  The checked helper uses
# the same immutable USB serial contract as the read-only resolver above.
bash "${can_config}" --apply --up

load_can_mapping
check_conflicting_processes || exit 4

start_driver() {
  local side="$1"
  local can_name="$2"
  "${deploy_python}" "${driver_file}" \
    --execute \
    --side "${side}" \
    --can-name "${can_name}" \
    --node-name "tailrl_puppet_${side}" \
    --command-topic "/master/joint_${side}" \
    --feedback-topic "/puppet/joint_${side}" \
    --health-topic "/tailrl/puppet_health_${side}" \
    --ack-topic "/tailrl/puppet_ack_${side}" \
    --speed-percent 100 &
  child_pids+=("$!")
}

echo "Starting two supervised TailRL puppet drivers; master CAN remains bridge-owned."
start_driver left "${puppet_left_can}"
start_driver right "${puppet_right_can}"

# The stack is one transaction: either child exiting tears down its peer.  The
# drivers' own close path stops writes and disconnects CAN without DisableArm.
set +e
wait -n "${child_pids[@]}"
child_status=$?
set -e
if ((child_status == 0)); then
  echo "TailRL puppet stack: a required puppet driver exited unexpectedly" >&2
  exit 5
fi
exit "${child_status}"
