#!/usr/bin/env bash
# Native RPent owns planning; the connected evaluation GUI owns robot I/O.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model_root=${EAI_MODEL_ROOT:-/home/agilex/agentic-openpi}
environment=${EAI_RPENT_VENV:-$root/.venv-rpent-eai}
export PYTHONPATH="$root:$model_root/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$root"
exec "$environment/bin/python" -m examples.aloha_real.eai_harness.rpent_native.entry \
    --robot agilex_eai --memory-profile local --planner "${EAI_RPENT_PLANNER:-codex}" \
    --model "${EAI_RPENT_MODEL:-gpt-6.2-astra}" --codex-sandbox read-only "$@"
