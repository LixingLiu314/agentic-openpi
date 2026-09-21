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
resolver="${repo_root}/scripts/resolve_tailrl_piper_can.py"

# Kernel CAN names may change after a USB reconnect.  Resolve the immutable
# adapter serials only for an explicitly executing launch; the default
# validation-only command remains usable on a machine with no robot attached.
execute_requested=false
for argument in "$@"; do
    if [[ "${argument}" == "--execute" ]]; then
        execute_requested=true
        break
    fi
done
if ${execute_requested}; then
    [[ -f "${resolver}" ]] || {
        echo "Missing immutable CAN resolver: ${resolver}" >&2
        exit 2
    }
    mapping="$("${bridge_python}" "${resolver}" --format tsv)" || exit $?
    resolved_master_left="$(awk -F '\t' '$1 == "master_left" {print $2}' <<<"${mapping}")"
    resolved_master_right="$(awk -F '\t' '$1 == "master_right" {print $2}' <<<"${mapping}")"
    [[ -n "${resolved_master_left}" && -n "${resolved_master_right}" ]] || {
        echo "Immutable CAN resolver omitted a master interface" >&2
        exit 2
    }
    export PIPER_MASTER_LEFT_CAN="${PIPER_MASTER_LEFT_CAN:-${resolved_master_left}}"
    export PIPER_MASTER_RIGHT_CAN="${PIPER_MASTER_RIGHT_CAN:-${resolved_master_right}}"
fi

export PYTHONPATH="${repo_root}/src:${repo_root}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
cd -- "${repo_root}"

exec "${bridge_python}" -m examples.aloha_real.piper_bridge.node "$@"
