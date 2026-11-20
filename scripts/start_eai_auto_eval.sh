#!/usr/bin/env bash
# Open the existing evaluation window in automatic EAI mode.
set -e
cd /home/agilex/workspace/xiahongyu/agentic-openpi
source /home/agilex/miniconda3/etc/profile.d/conda.sh
conda activate aloha
[ ! -f /opt/ros/noetic/setup.bash ] || source /opt/ros/noetic/setup.bash
[ ! -f /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash ] || \
    source /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/packages/openpi-client/src:$PYTHONPATH"
exec python -B -m examples.aloha_real.eval_gui.eval_gui \
    --mode eai_auto --connect --port 8003 --task 'Construct the letters "EAI" using sticks' "$@"
