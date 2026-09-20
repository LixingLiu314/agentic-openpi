#!/usr/bin/env bash
# Wait five hours, then launch the building-block baseline training job.
# Run this script under nohup or inside tmux so the timer survives SSH logout.
#
# Usage:
#   nohup bash scripts/train_building_block_baseline_after_5h.sh \
#     > building_block_after_5h.log 2>&1 &
#
# Training arguments are forwarded, for example:
#   bash scripts/train_building_block_baseline_after_5h.sh --resume

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
START_DELAY="${START_DELAY:-5h}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting ${START_DELAY} before training."
sleep "${START_DELAY}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting building-block baseline training."

exec bash "${SCRIPT_DIR}/train_building_block_baseline.sh" "$@"
