#!/usr/bin/env bash
# One-command foreground supervisor for a complete Piper TailRL evaluation.
#
# Default invocation is validation-only.  --execute is the explicit boundary
# that may configure CAN, enable arms, and move robots.  The GUI stays in the
# foreground logically; when it exits, every process started here is stopped
# in a fail-closed order.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_root="$(cd -- "${script_dir}/.." && pwd -P)"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/start_aloha_eval_gui.sh --tailrl-piper-stack [--execute]
      [--active-sides right|left|left,right]
      [--task TEXT] [--mode basic|traj|subtask|subgoal]
      [--policy-port PORT] [--bridge-port PORT] [-- GUI_OPTIONS...]

Without --execute this performs only dependency and robot-launcher dry-runs.
With --execute it supervises roscore, both puppet drivers, three cameras, the
TailRL policy server, the standalone bridge, and the GUI.  Closing the GUI
stops only processes started by this supervisor.

Required or auto-detected environment:
  PIPER_ROS_WORKSPACE   Piper ROS Noetic catkin workspace
  CAMERA_ROS_WORKSPACE  catkin workspace containing astra_camera (optional
                        when it is already in the Piper overlay)
  PIPER_BRIDGE_PYTHON   Python 3.8 with piper_sdk and rospy
  OPENPI_PYTHON         Python >=3.11 with the openpi GUI dependencies
  SFT_CHECKPOINT        complete TailRL SFT checkpoint
EOF
}

die() {
    echo "TailRL Piper stack: $*" >&2
    exit 2
}

execute=false
active_sides="right"
task="Place the building block into the corresponding block"
mode="basic"
policy_port=8000
bridge_port=8765
gui_extra=()
while (($#)); do
    case "$1" in
        --execute)
            execute=true
            shift
            ;;
        --active-sides)
            (($# >= 2)) || die "--active-sides requires a value"
            active_sides="$2"
            shift 2
            ;;
        --task)
            (($# >= 2)) || die "--task requires a value"
            task="$2"
            shift 2
            ;;
        --mode)
            (($# >= 2)) || die "--mode requires a value"
            mode="$2"
            shift 2
            ;;
        --policy-port)
            (($# >= 2)) || die "--policy-port requires a value"
            policy_port="$2"
            shift 2
            ;;
        --bridge-port)
            (($# >= 2)) || die "--bridge-port requires a value"
            bridge_port="$2"
            shift 2
            ;;
        --)
            shift
            gui_extra=("$@")
            break
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            die "unknown stack option $1; pass extra GUI arguments after --"
            ;;
    esac
done

case "${active_sides}" in
    right | left | left,right) ;;
    *) die "--active-sides must be right, left, or left,right" ;;
esac
case "${mode}" in
    basic | traj | subtask | subgoal) ;;
    *) die "unsupported GUI mode: ${mode}" ;;
esac
[[ "${policy_port}" =~ ^[0-9]+$ ]] && ((policy_port > 0 && policy_port <= 65535)) \
    || die "--policy-port must be in [1, 65535]"
[[ "${bridge_port}" =~ ^[0-9]+$ ]] && ((bridge_port > 0 && bridge_port <= 65535)) \
    || die "--bridge-port must be in [1, 65535]"

default_piper_workspace="${HOME}/cobot_magic/Piper_ros_tailrl-ros-noetic"
piper_workspace="${PIPER_ROS_WORKSPACE:-${default_piper_workspace}}"
camera_workspace="${CAMERA_ROS_WORKSPACE:-${piper_workspace}}"
ros_setup="${ROS_NOETIC_SETUP:-/opt/ros/noetic/setup.bash}"

if [[ -n "${OPENPI_PYTHON:-}" ]]; then
    openpi_python="${OPENPI_PYTHON}"
elif [[ -x "${repo_root}/.venv/bin/python" ]]; then
    openpi_python="${repo_root}/.venv/bin/python"
elif [[ -x "${repo_root}/../agentic-openpi/.venv/bin/python" ]]; then
    openpi_python="${repo_root}/../agentic-openpi/.venv/bin/python"
else
    openpi_python="python3"
fi

if [[ -n "${PIPER_BRIDGE_PYTHON:-}" ]]; then
    bridge_python="${PIPER_BRIDGE_PYTHON}"
elif [[ -x "${HOME}/miniconda3/envs/aloha/bin/python" ]]; then
    bridge_python="${HOME}/miniconda3/envs/aloha/bin/python"
else
    bridge_python="python3"
fi
deploy_python="${PIPER_DEPLOY_PYTHON:-${bridge_python}}"
checkpoint="${SFT_CHECKPOINT:-${repo_root}/checkpoints/pi05_aloha_building_block_baseline/building_block_baseline_2500/2500}"

[[ -f "${ros_setup}" ]] || die "ROS setup not found: ${ros_setup}"
[[ -f "${piper_workspace}/devel/setup.bash" ]] \
    || die "Piper overlay not found: ${piper_workspace}/devel/setup.bash"
if [[ -n "${CAMERA_ROS_WORKSPACE:-}" ]]; then
    [[ -f "${camera_workspace}/devel/setup.bash" ]] \
        || die "camera overlay not found: ${camera_workspace}/devel/setup.bash"
fi
[[ -x "$(command -v "${openpi_python}" 2>/dev/null || true)" ]] \
    || [[ -x "${openpi_python}" ]] || die "OPENPI_PYTHON is not executable: ${openpi_python}"
[[ -x "$(command -v "${bridge_python}" 2>/dev/null || true)" ]] \
    || [[ -x "${bridge_python}" ]] || die "PIPER_BRIDGE_PYTHON is not executable: ${bridge_python}"

# shellcheck disable=SC1090
source "${ros_setup}"
# shellcheck disable=SC1090
source "${piper_workspace}/devel/setup.bash"
if [[ -n "${CAMERA_ROS_WORKSPACE:-}" ]]; then
    # shellcheck disable=SC1090
    source "${camera_workspace}/devel/setup.bash"
fi

export PYTHONPATH="${repo_root}/src:${repo_root}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://127.0.0.1:11311}"
export ROS_HOSTNAME="${ROS_HOSTNAME:-127.0.0.1}"

"${bridge_python}" -c 'import piper_sdk, rospy' \
    || die "bridge Python must import piper_sdk and rospy: ${bridge_python}"
"${deploy_python}" -c 'import piper_sdk, rospy' \
    || die "deploy Python must import piper_sdk and rospy: ${deploy_python}"
"${openpi_python}" -c 'import PyQt5, rospkg, cv_bridge, rospy' \
    || die "GUI Python must import PyQt5, rospkg, cv_bridge, and rospy: ${openpi_python}"
[[ -f "${checkpoint}/model.safetensors" ]] || die "checkpoint model is missing: ${checkpoint}"
[[ -f "${checkpoint}/assets/trossen/norm_stats.json" ]] \
    || die "checkpoint norm stats are missing: ${checkpoint}"
rospack find astra_camera >/dev/null 2>&1 || die "astra_camera is not visible after sourcing camera overlays"

echo "TailRL Piper one-command configuration:"
echo "  repository:       ${repo_root}"
echo "  active masters:   ${active_sides}"
echo "  Piper workspace:  ${piper_workspace}"
echo "  camera workspace: ${camera_workspace}"
echo "  bridge Python:    ${bridge_python}"
echo "  openpi Python:    ${openpi_python}"
echo "  checkpoint:       ${checkpoint}"

PIPER_ROS_WORKSPACE="${piper_workspace}" \
PIPER_DEPLOY_PYTHON="${deploy_python}" \
ROS_NOETIC_SETUP="${ros_setup}" \
    bash "${script_dir}/start_tailrl_puppet_stack.sh"
PIPER_BRIDGE_PYTHON="${bridge_python}" \
    bash "${script_dir}/start_tailrl_piper_bridge.sh" --active-sides "${active_sides}"

if ! ${execute}; then
    echo "Validation complete; no process was started and no robot command was sent."
    echo "Re-run with --execute to start the complete stack."
    exit 0
fi

command -v setsid >/dev/null 2>&1 || die "setsid is required for supervised cleanup"
log_dir="${TAILRL_STACK_LOG_DIR:-${repo_root}/logs/tailrl_piper_stack/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${log_dir}"

service_names=()
service_pids=()
start_service() {
    local name="$1"
    shift
    local log_file="${log_dir}/${name}.log"
    setsid "$@" >"${log_file}" 2>&1 &
    local pid=$!
    service_names+=("${name}")
    service_pids+=("${pid}")
    echo "Started ${name} (pid=${pid}, log=${log_file})"
}

stop_started_services() {
    local index pid name attempt
    set +e
    for ((index = ${#service_pids[@]} - 1; index >= 0; index--)); do
        pid="${service_pids[index]}"
        name="${service_names[index]}"
        if kill -0 "${pid}" 2>/dev/null; then
            echo "Stopping ${name}..."
            kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
            for ((attempt = 0; attempt < 100; attempt++)); do
                kill -0 "${pid}" 2>/dev/null || break
                sleep 0.05
            done
            if kill -0 "${pid}" 2>/dev/null; then
                kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
            fi
        fi
        wait "${pid}" 2>/dev/null || true
    done
}
trap stop_started_services EXIT
trap 'exit 130' INT TERM HUP

wait_for_process() {
    local name="$1" pid="$2" seconds="$3" attempt
    for ((attempt = 0; attempt < seconds * 10; attempt++)); do
        kill -0 "${pid}" 2>/dev/null || die "${name} exited; inspect ${log_dir}/${name}.log"
        sleep 0.1
    done
}

wait_for_topic() {
    local topic="$1" timeout_seconds="$2" deadline=$((SECONDS + timeout_seconds))
    while ((SECONDS < deadline)); do
        timeout 2 rostopic echo -n 1 "${topic}" >/dev/null 2>&1 && return 0
        sleep 0.2
    done
    die "timed out waiting for ${topic}; inspect logs in ${log_dir}"
}

wait_for_port() {
    local host="$1" port="$2" timeout_seconds="$3" deadline=$((SECONDS + timeout_seconds))
    while ((SECONDS < deadline)); do
        (exec 3<>"/dev/tcp/${host}/${port}") >/dev/null 2>&1 && return 0
        sleep 1
    done
    die "timed out waiting for ${host}:${port}; inspect logs in ${log_dir}"
}

port_is_open() {
    local host="$1" port="$2"
    (exec 3<>"/dev/tcp/${host}/${port}") >/dev/null 2>&1
}

port_is_open 127.0.0.1 "${policy_port}" \
    && die "policy port ${policy_port} is already in use; stop the old server or use GUI-only mode"
port_is_open 127.0.0.1 "${bridge_port}" \
    && die "bridge port ${bridge_port} is already in use; stop the old bridge or use GUI-only mode"

if rosparam get /rosversion >/dev/null 2>&1; then
    echo "Using existing ROS master ${ROS_MASTER_URI}; it will not be stopped."
else
    start_service roscore roscore
    roscore_pid="${service_pids[${#service_pids[@]} - 1]}"
    for _attempt in {1..100}; do
        rosparam get /rosversion >/dev/null 2>&1 && break
        kill -0 "${roscore_pid}" 2>/dev/null || die "roscore exited; inspect ${log_dir}/roscore.log"
        sleep 0.1
    done
    rosparam get /rosversion >/dev/null 2>&1 || die "roscore did not become ready"
fi

start_service puppet_stack env \
    PIPER_ROS_WORKSPACE="${piper_workspace}" \
    PIPER_DEPLOY_PYTHON="${deploy_python}" \
    ROS_NOETIC_SETUP="${ros_setup}" \
    bash "${script_dir}/start_tailrl_puppet_stack.sh" --execute
for topic in /puppet/joint_left /puppet/joint_right /tailrl/puppet_health_left /tailrl/puppet_health_right; do
    wait_for_topic "${topic}" 30
done

start_service cameras roslaunch astra_camera multi_camera.launch
for topic in /camera_f/color/image_raw /camera_l/color/image_raw /camera_r/color/image_raw; do
    wait_for_topic "${topic}" 45
done

start_service policy_server "${openpi_python}" "${script_dir}/serve_tailrl_policy.py" \
    --checkpoint-dir "${checkpoint}" \
    --policy-version building-block-sft50-step2500 \
    --default-prompt "${task}" \
    --pytorch-device cuda \
    --port "${policy_port}"
wait_for_port 127.0.0.1 "${policy_port}" "${TAILRL_POLICY_START_TIMEOUT_SECONDS:-600}"

start_service bridge env PIPER_BRIDGE_PYTHON="${bridge_python}" \
    bash "${script_dir}/start_tailrl_piper_bridge.sh" \
    --execute \
    --active-sides "${active_sides}" \
    --host 127.0.0.1 \
    --port "${bridge_port}" \
    --accept-timeout-seconds 300 \
    --policy-timeout-seconds 5 \
    --minimum-feedback-hz 60 \
    --speed-percent 100
bridge_pid="${service_pids[${#service_pids[@]} - 1]}"
wait_for_process bridge "${bridge_pid}" 1

read -r -a gui_sides <<<"${active_sides//,/ }"
start_service gui env \
    PIPER_ROS_SETUP="${piper_workspace}/devel/setup.bash" \
    OPENPI_PYTHON="${openpi_python}" \
    bash "${script_dir}/start_aloha_eval_gui.sh" \
    --mode "${mode}" \
    --task "${task}" \
    --host 127.0.0.1 \
    --port "${policy_port}" \
    --action_horizon 25 \
    --tailrl-collection \
    --tailrl-controller-backend piper_bridge \
    --tailrl-piper-bridge-host 127.0.0.1 \
    --tailrl-piper-bridge-port "${bridge_port}" \
    --tailrl-piper-active-sides "${gui_sides[@]}" \
    "${gui_extra[@]}"
gui_pid="${service_pids[${#service_pids[@]} - 1]}"
echo "The complete stack is running. Closing the GUI will stop this supervised stack."
echo "Logs: ${log_dir}"

set +e
wait "${gui_pid}"
gui_status=$?
set -e
exit "${gui_status}"
