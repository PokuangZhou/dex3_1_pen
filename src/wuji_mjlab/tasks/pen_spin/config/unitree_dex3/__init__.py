# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Unitree Dex3-1 pen-spin task registration."""

from mjlab.tasks.registry import register_mjlab_task

from wuji_mjlab.rl.runner import WujiOnPolicyRunner

from .env_cfgs import unitree_dex3_pen_spin_env_cfg
from .ppo import unitree_dex3_pen_spin_ppo_runner_cfg

for _task_id, _randomize in (
  ("UnitreeDex3_PenSpin_Nominal", False),
  ("UnitreeDex3_PenSpin", True),
):
  register_mjlab_task(
    task_id=_task_id,
    env_cfg=unitree_dex3_pen_spin_env_cfg(randomize=_randomize),
    play_env_cfg=unitree_dex3_pen_spin_env_cfg(play=True),
    rl_cfg=unitree_dex3_pen_spin_ppo_runner_cfg(),
    runner_cls=WujiOnPolicyRunner,
  )
