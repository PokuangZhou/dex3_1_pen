# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

_ROBOT = SceneEntityCfg("robot")
_OBJECT = SceneEntityCfg("object")


def action_rate_combined(env) -> torch.Tensor:
  """Squared first/second differences of action-manager inputs, summed over joints.

  These are dimensionless action differences, before residual scaling and EMA.
  Residual clipping inside the action term does not bound these histories;
  a configured wrapper action clip does, because it runs before the manager.
  The reward manager applies this term's weight and control-step dt separately.
  """
  action = env.action_manager.action
  previous = env.action_manager.prev_action
  previous_previous = env.action_manager.prev_prev_action
  velocity = action - previous
  acceleration = action - 2.0 * previous + previous_previous
  return torch.sum(velocity.square() + acceleration.square(), dim=-1)


class normalized_joint_torques_l2:
  """Sum squared actual actuator torques / nominal XML torque limits.

  WUJI Hand 2 has one gear-1 joint actuator per finger joint, so actuator_force is
  torque in N.m. The limits are the compiled model's nominal ones, so the penalty
  stays relative to the nominal under robot_effort_limits. Samples the last
  physics substep.
  """

  def __init__(self, cfg, env):
    asset_cfg = cfg.params["asset_cfg"]
    self._asset = env.scene[asset_cfg.name]
    self._ids = asset_cfg.actuator_ids
    global_ids = self._asset.indexing.ctrl_ids[self._ids].cpu().numpy()
    model = env.sim.mj_model
    ranges = model.actuator_forcerange[global_ids]
    gears = model.actuator_gear[global_ids]
    import mujoco

    if (
      len(global_ids) == 0
      or not np.all(model.actuator_trntype[global_ids] == mujoco.mjtTrn.mjTRN_JOINT)
      or not np.allclose(gears[:, 0], 1.0)
      or not np.allclose(gears[:, 1:], 0.0)
    ):
      raise ValueError("torque normalization requires nonempty gear-1 joint actuators")
    limits = ranges[:, 1]
    if (
      not np.all(model.actuator_forcelimited[global_ids])
      or not np.isfinite(ranges).all()
      or np.any(limits <= 0)
      or not np.allclose(ranges[:, 0], -limits)
    ):
      raise ValueError(
        "torque normalization requires finite positive symmetric force limits"
      )
    self._limits = torch.tensor(limits.copy(), dtype=torch.float32, device=env.device)

  def __call__(self, env, asset_cfg):
    torque = self._asset.data.actuator_force[:, self._ids]
    return torch.sum(torch.square(torque / self._limits), dim=-1)


class sustained_overcurrent(normalized_joint_torques_l2):
  """Penalize a joint that stays near its torque limit, not one that touches it.

  Each joint carries a leaky integrator of its load ratio
  rho = |torque| / (this world's torque limit):

      x <- clip(x + dt * (rho / charge_s - x / leak_s), 0, 1)

  A sustained rho settles at rho * leak_s / charge_s. The penalty is the summed
  excess over ``threshold``, scaled to 1 per fully charged joint.
  """

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._global_ids = self._asset.indexing.ctrl_ids[self._ids]
    self._charge = torch.zeros(env.num_envs, self._limits.numel(), device=env.device)

  def reset(self, env_ids=None):
    self._charge[env_ids if env_ids is not None else slice(None)] = 0.0

  def __call__(self, env, asset_cfg, charge_s: float, leak_s: float, threshold: float):
    # The per-world limit, because robot_effort_limits randomizes it.
    limits = env.sim.model.actuator_forcerange[:, self._global_ids, 1]
    load = (self._asset.data.actuator_force[:, self._ids].abs() / limits).clamp(max=1.0)
    self._charge += env.step_dt * (load / charge_s - self._charge / leak_s)
    self._charge.clamp_(0.0, 1.0)
    return torch.sum((self._charge - threshold).clamp(min=0.0), dim=-1) / (
      1.0 - threshold
    )
