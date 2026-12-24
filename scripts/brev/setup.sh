#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Prepare a fresh Ubuntu 22.04+ NVIDIA machine, such as a Brev instance: system
# libraries, pixi, the locked environment, the tests and a short GPU training run.
# Safe to run again.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
glibc=$(ldd --version | head -n1 | grep -oE '[0-9]+\.[0-9]+$')
if [ "$(printf '%s\n2.34\n' "$glibc" | sort -V | head -n1)" != "2.34" ]; then
  echo "glibc $glibc is too old; this environment needs 2.34 (Ubuntu 22.04 or later)." >&2
  exit 1
fi

# EGL renders videos without a display; tmux keeps training alive after logout.
sudo apt-get update -qq
sudo apt-get install -y -qq libegl1 libgl1 tmux curl

export PATH="$HOME/.pixi/bin:$PATH"
command -v pixi >/dev/null || curl -fsSL https://pixi.sh/install.sh | bash
pixi install --locked

pixi run --locked python -m pytest -q

# Three iterations of the randomized task at full size. "Steps per second" gives the
# length of a run: iterations x 32 x 16384 environments / steps per second.
pixi run --locked train --task UnitreeDex3_PenSpin \
  --agent.max-iterations 3 agent.run_name=smoke

echo "Ready. Next: section Train in README.md."
