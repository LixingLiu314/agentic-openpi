#!/usr/bin/env bash
# Open the existing evaluation window in EAI harness mode.
set -e
cd "$(dirname "$0")/.."
source /home/agilex/miniconda3/etc/profile.d/conda.sh
conda activate aloha
[ ! -f /opt/ros/noetic/setup.bash ] || source /opt/ros/noetic/setup.bash
[ ! -f /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash ] || \
    source /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/packages/openpi-client/src:$PYTHONPATH"
exec python -B -m examples.aloha_real.eval_gui.eval_gui \
    --mode eai_harness --port 8004 --task 'Construct the letters "EAI" using sticks' "$@"
