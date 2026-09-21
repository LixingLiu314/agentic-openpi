#!/usr/bin/env bash
# Launch the 50-episode building-block baseline fine-tuning run.
#
# Usage:
#   bash scripts/train_building_block_baseline.sh
#   bash scripts/train_building_block_baseline.sh --resume
#
# Optional environment overrides:
#   EXP_NAME=my_run CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
#     bash scripts/train_building_block_baseline.sh

set -Eeuo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENPI_VENV="${OPENPI_VENV:-${REPO_ROOT}/.venv}"
DATASET_DIR="${REPO_ROOT}/Datasets/building_block-2_lerobot"
WEIGHT_DIR="${REPO_ROOT}/checkpoints/pi05_base_pytorch"

CONFIG_NAME="pi05_aloha_building_block_baseline"
EXP_NAME="${EXP_NAME:-building_block_baseline_2500}"

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
CACHE_ROOT="${XDG_CACHE_HOME:-${REPO_ROOT}/.cache}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${CACHE_ROOT}/openpi}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
# The training implementation is PyTorch. Keep JAX, which is only used by
# shared data utilities, on CPU so that it does not reserve GPU memory.
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

IFS=',' read -r -a visible_gpus <<< "${CUDA_VISIBLE_DEVICES}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${#visible_gpus[@]}}"

if [[ ! -x "${OPENPI_VENV}/bin/torchrun" ]]; then
    echo "Error: torchrun not found at ${OPENPI_VENV}/bin/torchrun" >&2
    exit 1
fi
if [[ ! -d "${DATASET_DIR}" ]]; then
    echo "Error: dataset not found at ${DATASET_DIR}" >&2
    exit 1
fi
if [[ ! -f "${WEIGHT_DIR}/model.safetensors" ]]; then
    echo "Error: π0.5 PyTorch weights not found at ${WEIGHT_DIR}/model.safetensors" >&2
    exit 1
fi
if ! [[ "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: NPROC_PER_NODE must be a positive integer; got ${NPROC_PER_NODE}" >&2
    exit 1
fi

mkdir -p "${OPENPI_DATA_HOME}" "${HF_HOME}"
cd "${REPO_ROOT}"

echo "Repository : ${REPO_ROOT}"
echo "Config     : ${CONFIG_NAME}"
echo "Experiment : ${EXP_NAME}"
echo "GPUs       : ${CUDA_VISIBLE_DEVICES} (${NPROC_PER_NODE} processes)"
echo "Dataset    : ${DATASET_DIR}"
echo "Weights    : $(readlink -f "${WEIGHT_DIR}")"

exec "${OPENPI_VENV}/bin/torchrun" \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NPROC_PER_NODE}" \
    scripts/train_pytorch.py \
    "${CONFIG_NAME}" \
    --exp_name "${EXP_NAME}" \
    "$@"
