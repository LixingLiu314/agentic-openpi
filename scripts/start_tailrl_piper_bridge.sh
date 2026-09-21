#!/usr/bin/env bash
# Start the standalone TailRL Piper bridge from any checkout location.
#
# Source ROS Noetic and the supervised Piper driver workspace before invoking
# this script.  PIPER_BRIDGE_PYTHON may point at the Python 3.8 interpreter
# containing piper_sdk; otherwise python3 from the active environment is used.
# Without --execute the node only validates and prints its configuration.
#
# The /master/joint_* topics must each have exactly one repository-owned
# tailrl_puppet_* MoveJ position/velocity (0x00) subscriber.  Never
# run start_ms_piper.launch / MIT mode (0xAD) with this bridge.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
bridge_python="${PIPER_BRIDGE_PYTHON:-python3}"
resolver="${repo_root}/scripts/resolve_tailrl_piper_can.py"

check_conflicting_processes() {
    local pid args reason
    local -a conflicts=()
    while read -r pid args; do
        [[ -n "${pid}" ]] || continue
        [[ "${pid}" == "$$" ]] && continue
        reason=""
        case "${args}" in
            *"-m examples.aloha_real.piper_bridge.node"*"--execute"* | *piper_bridge/node.py*"--execute"*)
                reason="another standalone TailRL bridge may own the immutable master role"
                ;;
            *piper_tailrl_right_pair_takeover_test.py*)
                reason="interactive takeover test owns master and puppet CAN"
                ;;
            *start_tailrl_four_arm_readonly.launch* | *piper_tailrl_readonly_node.py*)
                reason="four-arm readonly stack owns the same CAN adapters"
                ;;
            *piper_start_master_node.py* | *piper_read_master_node.py*)
                reason="legacy master ROS node owns master CAN"
                ;;
            *start_ms_piper.launch* | *piper_start_ms_node.py*)
                reason="MIT puppet stack conflicts with the TailRL topology"
                ;;
            *start_slave_aloha.launch*)
                reason="legacy puppet stack conflicts with the TailRL topology"
                ;;
        esac
        if [[ -n "${reason}" ]]; then
            conflicts+=("pid=${pid} ${reason}: ${args}")
        fi
    done < <(ps -eo pid=,args=)

    if ((${#conflicts[@]})); then
        echo "Refusing to open Piper CAN while an incompatible process is running:" >&2
        printf '  %s\n' "${conflicts[@]}" >&2
        return 1
    fi
}

# Kernel CAN names may change after a USB reconnect.  Resolve the immutable
# adapter serials only for an explicitly executing launch; the default
# validation-only command remains usable on a machine with no robot attached.
execute_requested=false
manual_master_can_override=false
for argument in "$@"; do
    case "${argument}" in
        --execute)
            execute_requested=true
            ;;
        --master-left-can | --master-right-can | --master-left-can=* | --master-right-can=*)
            manual_master_can_override=true
            ;;
    esac
done
if ${execute_requested}; then
    if ${manual_master_can_override}; then
        echo "--execute forbids manual --master-*-can overrides; immutable USB serial mapping is authoritative" >&2
        exit 2
    fi
    [[ -f "${resolver}" ]] || {
        echo "Missing immutable CAN resolver: ${resolver}" >&2
        exit 2
    }
    command -v ps >/dev/null 2>&1 || {
        echo "Required process-inspection command is missing: ps" >&2
        exit 2
    }
    check_conflicting_processes || exit 4
    mapping="$("${bridge_python}" "${resolver}" --format tsv)" || exit $?
    resolved_master_left="$(awk -F '\t' '$1 == "master_left" {print $2}' <<<"${mapping}")"
    resolved_master_right="$(awk -F '\t' '$1 == "master_right" {print $2}' <<<"${mapping}")"
    [[ -n "${resolved_master_left}" && -n "${resolved_master_right}" ]] || {
        echo "Immutable CAN resolver omitted a master interface" >&2
        exit 2
    }
    # Never let a stale shell variable redirect control frames to another
    # adapter (especially a puppet CAN already owned by its driver).
    export PIPER_MASTER_LEFT_CAN="${resolved_master_left}"
    export PIPER_MASTER_RIGHT_CAN="${resolved_master_right}"
fi

export PYTHONPATH="${repo_root}/src:${repo_root}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
cd -- "${repo_root}"

exec "${bridge_python}" -m examples.aloha_real.piper_bridge.node "$@"
