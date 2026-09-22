#!/usr/bin/env bash
# Launch the Aloha eval GUI.
#
# Usage:
#   bash scripts/start_aloha_eval_gui.sh [--mode basic|traj|subtask|subgoal] [--host HOST] [--port PORT] [--task "TASK"]
#
# Building-block baseline example:
#   bash scripts/start_aloha_eval_gui.sh --mode basic --task "Place the building block into the corresponding block"
#
# Pre-reqs:
#   1.  Robot stack (Piper ROS) — usually already running on this host.
#   2.  ForeAct server (subgoal mode only) :
#         on 10.1.119.68 ->  python server_foreact.py
#   3.  Policy server is started by the GUI when "start local server" is checked.
#
# Keyboard:  1/2/3/4 = subtask key (mode 3), Space = pause, H = 回零, Q = quit.

set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# The normal path below remains GUI-only.  This explicit profile delegates to
# the foreground supervisor that owns a complete Piper TailRL cold start.
stack_launch=false
stack_args=()
for argument in "$@"; do
    if [[ "${argument}" == "--tailrl-piper-stack" ]]; then
        stack_launch=true
    else
        stack_args+=("${argument}")
    fi
done
if ${stack_launch}; then
    exec bash "${SCRIPT_DIR}/start_tailrl_piper_eval.sh" "${stack_args[@]}"
fi

cd "${REPO_ROOT}"

# ROS env.  PIPER_ROS_SETUP may point at a checkout-specific overlay.
[ -f /opt/ros/noetic/setup.bash ] && source /opt/ros/noetic/setup.bash || true
if [[ -n "${PIPER_ROS_SETUP:-}" ]]; then
    if [[ ! -f "${PIPER_ROS_SETUP}" ]]; then
        echo "PIPER_ROS_SETUP does not exist: ${PIPER_ROS_SETUP}" >&2
        exit 2
    fi
    source "${PIPER_ROS_SETUP}"
fi

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"

OPENPI_PYTHON="${OPENPI_PYTHON:-python}"
exec "${OPENPI_PYTHON}" -m examples.aloha_real.eval_gui.eval_gui "$@"
