# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.nan_guard import NanGuard


def numerical_instability(
  env,
  object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
  max_pos: float = 3.0,
  max_vel: float = 80.0,
) -> torch.Tensor:
  """Terminate invalid physics or explosive motion before another control step."""
  robot = env.scene["robot"]
  object_entity = env.scene[object_cfg.name]
  pos = object_entity.data.root_link_pos_w
  local_pos = pos - env.scene.env_origins
  lin_vel = object_entity.data.root_link_lin_vel_w
  joint_vel = robot.data.joint_vel
  return (
    NanGuard.detect_nans(env.sim.data)
    | (local_pos.abs() > max_pos).any(-1)
    | (lin_vel.abs() > max_vel).any(-1)
    | (joint_vel.abs() > max_vel).any(-1)
  )
