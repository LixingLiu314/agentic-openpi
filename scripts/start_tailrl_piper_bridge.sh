#!/usr/bin/env bash
# Start the standalone TailRL Piper bridge from any checkout location.
#
# Source ROS Noetic and the ordinary Piper slave workspace before invoking
# this script.  PIPER_BRIDGE_PYTHON may point at the Python 3.8 interpreter
# containing piper_sdk; otherwise python3 from the active environment is used.
# Without --execute the node only validates and prints its configuration.
#
# The /master/joint_* topics must each have exactly one ordinary
# piper_start_slave_node.py MoveJ position/velocity (0x00) subscriber.  Never
# run start_ms_piper.launch / MIT mode (0xAD) with this bridge.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
bridge_python="${PIPER_BRIDGE_PYTHON:-python3}"

export PYTHONPATH="${repo_root}/src:${repo_root}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
cd -- "${repo_root}"

exec "${bridge_python}" -m examples.aloha_real.piper_bridge.node "$@"
