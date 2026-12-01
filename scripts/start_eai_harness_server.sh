#!/usr/bin/env bash
# Model server only. The existing evaluation GUI owns all robot I/O.
set -euo pipefail
harness_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model_root=${EAI_MODEL_ROOT:-/home/agilex/agentic-openpi}
cd "$model_root"
export PYTHONPATH="$harness_root:$model_root/src:$model_root/scripts:$model_root/packages/openpi-client/src"
export JAX_PLATFORMS=cpu
python=.venv/bin/python
device=${EAI_INFERENCE_DEVICE:-cuda:0}
case "$device" in
    cuda:0) lease=("$python" -B scripts/gpu_reservation.py run-concurrent --device 0 --) ;;
    cpu) export CUDA_VISIBLE_DEVICES=""; lease=() ;;
    *) echo "Unsupported EAI_INFERENCE_DEVICE: $device" >&2; exit 2 ;;
esac
exec "$python" -B scripts/inference_cache.py -- "${lease[@]}" \
    "$python" -Bm examples.aloha_real.eai_harness.rpent_service --model-root "$model_root" \
    --memory "${EAI_MEMORY_DIR:-$harness_root/logs/eai_harness_memory}" "$@" --device "$device"
