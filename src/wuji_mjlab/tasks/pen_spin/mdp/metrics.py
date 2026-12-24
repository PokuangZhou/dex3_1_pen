# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Tracking-error and smoothness metrics."""

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

_ROBOT = SceneEntityCfg("robot")


def joint_vel_rms(env, joint_cfg: SceneEntityCfg) -> torch.Tensor:
  """RMS joint velocity over the selected joints (rad/s).

  RMS rather than the sum of squares so the number reads in physical units and
  does not scale with how many joints the selector happens to cover.
  """
  vel = env.scene[joint_cfg.name].data.joint_vel[:, joint_cfg.joint_ids]
  return vel.square().mean(dim=-1).sqrt()


def actuator_saturation_share(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Share of finger actuators at their torque limit this step.

  The simulated counterpart of the firmware's ``current_limit_active`` flag that
  deploy/pen_spin records per tick, so the two can be read against each other.
  """
  asset = env.scene[asset_cfg.name]
  ids = asset.indexing.ctrl_ids[asset_cfg.actuator_ids]
  limits = env.sim.model.actuator_forcerange[:, ids, 1]
  return (
    (asset.data.actuator_force[:, asset_cfg.actuator_ids].abs() >= 0.98 * limits)
    .float()
    .mean(dim=-1)
  )
