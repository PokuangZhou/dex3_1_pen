#!/usr/bin/env bash
# Run a part of this project in the r1d conda environment:  ./run.sh sim --view | ./run.sh teleop | ./run.sh test
# ROS 2 puts its own Python 3.12 packages and DDS libraries on these paths; they do not belong in this environment.
unset PYTHONPATH LD_LIBRARY_PATH CYCLONEDDS_URI
cd "$(dirname "$0")" || exit 1
PY="${R1D_PYTHON:-$(conda info --base 2>/dev/null || echo "$HOME/miniforge3")/envs/r1d/bin/python}"
what="$1"; shift
case "$what" in
  camera)     exec "$PY" -m r1d_teleop.sources.camera "$@" ;;
  sim|teleop|check) exec "$PY" -m "r1d_teleop.$what" "$@" ;;
  test)       exec "$PY" -m pytest -q "$@" ;;
  python)     exec "$PY" "$@" ;;
  *) echo "usage: ./run.sh sim|teleop|check|camera|test|python [arguments]"; exit 2 ;;
esac
