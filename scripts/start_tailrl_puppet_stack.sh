#!/usr/bin/env bash
# Validate or start the ordinary Piper puppet drivers used by TailRL.
#
# Default invocation is read-only.  Robot/CAN changes require --execute.
# PIPER_ROS_WORKSPACE must name the Piper ROS catkin workspace; no checkout
# path is compiled into this script.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_root="$(cd -- "${script_dir}/.." && pwd -P)"
launch_file="${repo_root}/examples/aloha_real/piper_bridge/launch/tailrl_puppet_slaves.launch"
resolver="${repo_root}/scripts/resolve_tailrl_piper_can.py"

usage() {
  cat <<'EOF'
Usage:
  PIPER_DEPLOY_PYTHON=/path/to/ros-python \
    PIPER_ROS_WORKSPACE=/path/to/Piper_ros_tailrl-ros-noetic \
    bash scripts/start_tailrl_puppet_stack.sh

  PIPER_DEPLOY_PYTHON=/path/to/ros-python \
    PIPER_ROS_WORKSPACE=/path/to/Piper_ros_tailrl-ros-noetic \
    bash scripts/start_tailrl_puppet_stack.sh --execute

Without --execute this performs read-only dependency, process-topology, ROS
overlay, launch, and immutable USB-serial mapping checks.  With --execute it
also invokes can_config_tailrl_four_arm.sh --apply --up, then starts only the
two ordinary piper_start_slave_node.py MoveJ (0x00) puppet nodes.

Forbidden concurrently: start_ms_piper.launch / piper_start_ms_node.py,
start_tailrl_four_arm_readonly.launch / piper_tailrl_readonly_node.py, the
legacy start_slave_aloha.launch, or any existing piper_start_slave_node.py.
The standalone TailRL bridge owns master CAN; this launcher starts no master
reader or master ROS node.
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

[[ -f "${launch_file}" ]] || die "repository launch file is missing: ${launch_file}"
[[ -f "${resolver}" ]] || die "CAN mapping helper is missing: ${resolver}"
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

for command_name in rospack roslaunch; do
  command -v "${command_name}" >/dev/null 2>&1 || die "required ROS command not found after sourcing overlay: ${command_name}"
done

# piper_start_slave_node.py uses an env-python shebang in the upstream ROS
# workspace.  Do not let roslaunch accidentally select /usr/bin/python3,
# which may have rospy but not piper_sdk.  Validate one explicit interpreter
# before any CAN mutation and pass it into the repository launch as an exact
# launch-prefix below.
"${deploy_python}" -c 'import piper_sdk, rospy' >/dev/null 2>&1 \
  || die "PIPER_DEPLOY_PYTHON must import both piper_sdk and rospy: ${deploy_python}"

piper_package="$(rospack find piper 2>/dev/null)" || die "ROS package 'piper' is not visible in the selected overlay"
piper_package="$(cd -- "${piper_package}" && pwd -P)"
case "${piper_package}/" in
  "${piper_ros_workspace}/"*) ;;
  *) die "ROS package 'piper' resolved outside PIPER_ROS_WORKSPACE: ${piper_package}" ;;
esac
[[ -f "${piper_package}/scripts/piper_start_slave_node.py" ]] \
  || die "ordinary slave node is missing from selected Piper package"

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
        reason="existing ordinary slave node (duplicate puppet CAN/topic ownership)"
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
  mapping_output="$("${resolver_python}" "${resolver}" --format tsv)" \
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
TailRL puppet stack configuration:
  repository:          ${repo_root}
  Piper ROS workspace: ${piper_ros_workspace}
  Piper deploy Python: ${deploy_python}
  launch:              ${launch_file}
  master_left:         ${master_left_can} (owned directly by TailRL bridge; no ROS node started)
  master_right:        ${master_right_can} (owned directly by TailRL bridge; no ROS node started)
  puppet_left:         ${puppet_left_can} -> /puppet/joint_left, command /master/joint_left
  puppet_right:        ${puppet_right_can} -> /puppet/joint_right, command /master/joint_right
  slave implementation: ordinary piper_start_slave_node.py, mode=1, auto_enable=true, MoveJ 0x00
EOF

if ! ${execute}; then
  echo "Read-only validation complete; CAN and robots were not changed. Re-run with --execute to start."
  exit 0
fi

# This is the sole mutating boundary in this launcher.  The checked Piper
# workspace helper resolves all four adapters by the same immutable serials.
bash "${can_config}" --apply --up

# Re-read sysfs after configuration and pass the actual current puppet names
# into the repository-owned launch file.
load_can_mapping
check_conflicting_processes || exit 4

echo "Starting ordinary TailRL puppet drivers; master CAN remains bridge-owned."
exec roslaunch "${launch_file}" \
  piper_python:="${deploy_python}" \
  puppet_left_can:="${puppet_left_can}" \
  puppet_right_can:="${puppet_right_can}"
