#!/usr/bin/env bash
# Isolate RPent from the existing model and ROS environments.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bootstrap=${EAI_RPENT_BOOTSTRAP_PYTHON:-/home/agilex/agentic-openpi/.venv/bin/python}
environment=${EAI_RPENT_VENV:-$root/.venv-rpent-eai}
"$bootstrap" -c 'import sys; assert (3,10) <= sys.version_info[:2] < (3,13), "RPent needs Python 3.10-3.12"'
"$bootstrap" -m venv "$environment"
"$environment/bin/python" -m pip install --index-url "${EAI_RPENT_INDEX_URL:-https://pypi.org/simple}" \
    -r "$root/examples/aloha_real/eai_harness/rpent_native/requirements.txt"
