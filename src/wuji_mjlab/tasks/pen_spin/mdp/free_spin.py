# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reference-free pen spinning: turn the pen about the palm normal from stable grasps.

wuji-mjlab's own task follows recorded motions. This one has no reference: an episode
starts from a stored stable grasp and the reward is net rotation of the pen.
All pen quantities are in the palm frame, with the spin axis along palm +y.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  combine_frame_transforms,
  quat_apply,
  quat_apply_inverse,
  quat_from_angle_axis,
  quat_mul,
  quat_unique,
)

from wuji_mjlab.tasks.pen_spin.tooling.grasp_bank import load_grasp_bank

from .observations import (
  PEN_SHAFT_AXIS,
  _reference_frame_pose,
  make_axis_points,
  object_pose_wrist_local,
)

_ROBOT = SceneEntityCfg("robot")
_OBJECT = SceneEntityCfg("object")
_COMMAND = "spin"


def shaft_direction(quat: torch.Tensor) -> torch.Tensor:
  axis = torch.zeros_like(quat[..., :3])
  axis[..., PEN_SHAFT_AXIS] = 1.0
  return quat_apply(quat, axis)


def spin_angle(direction: torch.Tensor) -> torch.Tensor:
  """Heading of the shaft about palm +y: 0 along the fingers (+x), 90 deg along -z."""
  return torch.atan2(-direction[..., 2], direction[..., 0])


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
  return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


# ---------------------------------------------------------------- command


@dataclass(kw_only=True)
class PenSpinCommandCfg(CommandTermCfg):
  """Turn the pen at a rate drawn per episode, starting from a stored grasp."""

  grasp_bank: str = ""
  joint_names: tuple[str, ...] = ()
  palm_body: str = ""
  # +1 turns the pen counterclockwise seen from in front of the palm.
  directions: tuple[int, ...] = (1,)
  rate_range_rad_s: tuple[float, float] = (0.8, 1.6)
  # Where the pen centre belongs, in the palm frame.
  center_m: tuple[float, float, float] = (0.085, 0.068, 0.0)
  # The credited angle stays within this distance of the pen's actual angle: a
  # flick earns nothing beyond it, a slip costs what was credited beyond it.
  max_lead_rad: float = 0.6
  yaw_bins: int = 12
  axis_point_radius_m: float = 0.08
  object_position_tanh_scale_m: float = 0.15
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

  def build(self, env) -> PenSpinCommand:
    return PenSpinCommand(self, env)


class PenSpinCommand(CommandTerm):
  cfg: PenSpinCommandCfg

  def __init__(self, cfg: PenSpinCommandCfg, env):
    super().__init__(cfg, env)
    if not cfg.directions or any(d not in (-1, 1) for d in cfg.directions):
      raise ValueError(f"directions must hold +1 and/or -1, got {cfg.directions}")
    low, high = cfg.rate_range_rad_s
    if not 0.0 < low <= high:
      raise ValueError(f"rate_range_rad_s must be 0 < min <= max, got {(low, high)}")

    self.bank = load_grasp_bank(
      cfg.grasp_bank,
      joint_names=cfg.joint_names,
      model=env.sim.mj_model,
      device=self.device,
    )
    self.palm_cfg = SceneEntityCfg("robot", body_names=(cfg.palm_body,))
    self.palm_cfg.resolve(env.scene)
    # Grasps are far commoner at some pen headings than others; draw headings evenly.
    yaw = spin_angle(shaft_direction(self.bank.pen_pose[:, 3:]))
    bins = (torch.remainder(yaw, math.pi) / math.pi * cfg.yaw_bins).long()
    bins.clamp_(max=cfg.yaw_bins - 1)
    self._grasp_weight = 1.0 / torch.bincount(bins, minlength=cfg.yaw_bins)[bins]

    n = self.num_envs
    self.center = torch.tensor(cfg.center_m, device=self.device)
    self.axis_points = make_axis_points(cfg.axis_point_radius_m, device=self.device)
    self.grasp_ids = torch.zeros(n, dtype=torch.long, device=self.device)
    self.direction = torch.ones(n, device=self.device)
    self.rate = torch.full((n,), float(low), device=self.device)
    self._yaw = torch.zeros(n, device=self.device)
    self.turned = torch.zeros(n, device=self.device)
    self.credited = torch.zeros(n, device=self.device)
    self.credit_step = torch.zeros(n, device=self.device)
    self._last_step = -1
    # Read and cleared by the base class when an episode ends.
    for name in ("turns", "full_turn", "rpm"):
      self.metrics[name] = torch.zeros(n, device=self.device)
    self._elapsed_s = torch.zeros(n, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return torch.stack((self.direction, self.rate), dim=-1)

  @property
  def initial_joint_target(self) -> torch.Tensor:
    return self.bank.joint_target[self.grasp_ids]

  @property
  def credit_lead(self) -> torch.Tensor:
    """How far the pen is ahead of (+) or behind (-) the angle already rewarded."""
    return self.turned - self.credited

  def begin_episode(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Draw a grasp for each env, clear its progress and return the grasp indices."""
    ids = torch.multinomial(self._grasp_weight, len(env_ids), replacement=True)
    self.grasp_ids[env_ids] = ids
    self._yaw[env_ids] = spin_angle(shaft_direction(self.bank.pen_pose[ids, 3:]))
    for buffer in (self.turned, self.credited, self.credit_step, self._elapsed_s):
      buffer[env_ids] = 0.0
    return ids

  def advance(self) -> None:
    """Update the turned and credited angle once per control step.

    Terminations and rewards run before the command manager, so the first of them
    to need the progress of this step triggers the update.
    """
    step = self._env.common_step_counter
    if step == self._last_step:
      return
    self._last_step = step
    dt = self._env.step_dt
    pose = object_pose_wrist_local(self._env, self.palm_cfg, _OBJECT)
    yaw = spin_angle(shaft_direction(pose[:, 3:]))
    self.turned += self.direction * wrap_angle(yaw - self._yaw)
    self._yaw = yaw

    lead = self.cfg.max_lead_rad
    # Credit rises at most at the commanded rate, and falls with the pen if it slips.
    credited = self.credited + (self.turned - self.credited).clamp(min=0.0).minimum(
      self.rate * dt
    )
    credited = credited.minimum(self.turned + lead)
    self.credit_step = credited - self.credited
    # Angle beyond the allowed lead is skipped without being rewarded.
    self.credited = credited.maximum(self.turned - lead)

    self._elapsed_s += dt
    self.metrics["turns"] = self.turned / (2 * math.pi)
    self.metrics["full_turn"] = (self.turned >= 2 * math.pi).float()
    self.metrics["rpm"] = self.metrics["turns"] / self._elapsed_s * 60.0

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    choices = torch.tensor(
      self.cfg.directions, device=self.device, dtype=self.direction.dtype
    )
    pick = torch.randint(len(choices), (len(env_ids),), device=self.device)
    self.direction[env_ids] = choices[pick]
    self.rate[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(
      *self.cfg.rate_range_rad_s
    )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids

  def _update_metrics(self) -> None:
    pass  # advance() writes them


def reset_to_grasp(
  env,
  env_ids,
  command_name: str = _COMMAND,
  palm_tilt_rad: float = 0.0,
):
  """Put hand and pen into a stored grasp, with the palm tilted by up to ``palm_tilt_rad``.

  The tilt stands for the arm not being locked exactly palm-up. Hand and pen tilt
  together, so the grasp is unchanged and only the direction of gravity moves.
  """
  command = env.command_manager.get_term(command_name)
  ids = command.begin_episode(env_ids)
  bank = command.bank
  robot, pen = env.scene["robot"], env.scene["object"]

  palm = robot.data.default_root_state[env_ids, :7].clone()
  palm[:, :3] += env.scene.env_origins[env_ids]
  if palm_tilt_rad > 0.0:
    angle = torch.empty(len(env_ids), device=env.device).uniform_(0.0, palm_tilt_rad)
    heading = torch.empty_like(angle).uniform_(0.0, 2 * math.pi)
    axis = torch.stack((heading.cos(), heading.sin(), torch.zeros_like(angle)), dim=-1)
    palm[:, 3:] = quat_mul(quat_from_angle_axis(angle, axis), palm[:, 3:])
  robot.write_mocap_pose_to_sim(palm, env_ids=env_ids)
  robot.write_joint_state_to_sim(
    bank.joint_pos[ids],
    torch.zeros_like(bank.joint_pos[ids]),
    joint_ids=bank.joint_ids(robot),
    env_ids=env_ids,
  )
  pos, quat = combine_frame_transforms(
    palm[:, :3], palm[:, 3:], bank.pen_pose[ids, :3], bank.pen_pose[ids, 3:]
  )
  state = torch.cat(
    (pos, quat_unique(quat), torch.zeros(len(ids), 6, device=env.device)), -1
  )
  pen.write_root_state_to_sim(state, env_ids=env_ids)


# ---------------------------------------------------------------- action


class IncrementalJointTargetAction(BaseAction):
  """Each action moves the joint targets by at most ``scale`` radians.

  The target is also kept within ``max_target_error`` of the measured joint
  position. With a position servo that caps the squeeze torque at
  ``kp * max_target_error`` whatever the policy does, in simulation and on the hand.
  """

  cfg: IncrementalJointTargetActionCfg

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    if cfg.max_target_error <= 0:
      raise ValueError("max_target_error must be positive")
    command = env.command_manager.get_term(cfg.command_name)
    if tuple(self._target_names) != tuple(command.cfg.joint_names):
      raise ValueError(
        f"action joints {self._target_names} must match the command's order"
      )
    limits = self._entity.data.joint_pos_limits[:, self._target_ids]
    self._low, self._high = limits[..., 0], limits[..., 1]
    self._targets = torch.zeros_like(self._raw_actions)

  @property
  def joint_targets(self) -> torch.Tensor:
    """Targets in measured (encoder) coordinates, as sent to the hand."""
    return self._targets

  def process_actions(self, actions):
    self._raw_actions[:] = actions
    self._processed_actions[:] = actions.clamp(-1.0, 1.0) * self._scale
    measured = self._entity.data.joint_pos_biased[:, self._target_ids]
    error = self.cfg.max_target_error
    target = self._targets + self._processed_actions
    target = target.maximum(measured - error).minimum(measured + error)
    self._targets[:] = target.maximum(self._low).minimum(self._high)

  def apply_actions(self):
    bias = self._entity.data.encoder_bias[:, self._target_ids]
    self._entity.set_joint_position_target(
      self._targets - bias, joint_ids=self._target_ids
    )

  def reset(self, env_ids=None):
    env_ids = slice(None) if env_ids is None else env_ids
    self._raw_actions[env_ids] = 0.0
    self._processed_actions[env_ids] = 0.0
    command = self._env.command_manager.get_term(self.cfg.command_name)
    # Same servo error as in the stored grasp, so the grip force is unchanged.
    bias = self._entity.data.encoder_bias[:, self._target_ids]
    self._targets[env_ids] = (command.initial_joint_target + bias)[env_ids]


@dataclass(kw_only=True)
class IncrementalJointTargetActionCfg(BaseActionCfg):
  command_name: str = _COMMAND
  max_target_error: float = 0.5

  def build(self, env):
    return IncrementalJointTargetAction(self, env)


# ---------------------------------------------------------------- observations


def joint_target_rel(env, action_name: str = "joint_pos") -> torch.Tensor:
  """Servo error the policy has asked for: target minus measured position."""
  term = env.action_manager.get_term(action_name)
  measured = term._entity.data.joint_pos_biased[:, term._target_ids]
  return term.joint_targets - measured


def pen_velocity_palm(env, palm_cfg=_ROBOT, object_cfg=_OBJECT) -> torch.Tensor:
  """True pen linear (m/s) and angular (rad/s, x0.1) velocity in the palm frame."""
  _, quat = _reference_frame_pose(env.scene[palm_cfg.name], palm_cfg)
  data = env.scene[object_cfg.name].data
  return torch.cat(
    (
      quat_apply_inverse(quat, data.root_link_lin_vel_w),
      0.1 * quat_apply_inverse(quat, data.root_link_ang_vel_w),
    ),
    dim=-1,
  )


def spin_progress_state(env, command_name: str = _COMMAND) -> torch.Tensor:
  """Lead over the credited angle and the sine and cosine of the pen heading."""
  command = env.command_manager.get_term(command_name)
  return torch.stack(
    (command.credit_lead, command._yaw.sin(), command._yaw.cos()), dim=-1
  )


def contact_forces(env, sensor_name: str) -> torch.Tensor:
  """Net contact force magnitude (x0.1 N) per element of a contact sensor."""
  return 0.1 * _force_magnitude(env, sensor_name)


def _force_magnitude(env, sensor_name: str) -> torch.Tensor:
  return torch.linalg.norm(env.scene[sensor_name].data.force, dim=-1)


# ---------------------------------------------------------------- rewards


def spin_progress(env, command_name: str = _COMMAND) -> torch.Tensor:
  """Newly credited rotation over the commanded rotation: 1 when turning on pace.

  Credit is net angle, so rocking the pen back and forth earns nothing.
  """
  command = env.command_manager.get_term(command_name)
  command.advance()
  return command.credit_step / (command.rate * env.step_dt)


def _pen_offset(env, command) -> torch.Tensor:
  pose = object_pose_wrist_local(env, command.palm_cfg, _OBJECT)
  return torch.linalg.norm(pose[:, :3] - command.center, dim=-1)


def _pen_elevation(env, command) -> torch.Tensor:
  """Angle (rad) between the shaft and the plane it should turn in."""
  pose = object_pose_wrist_local(env, command.palm_cfg, _OBJECT)
  return torch.asin(shaft_direction(pose[:, 3:])[:, 1].abs().clamp(max=1.0))


def pen_centered(
  env, free_m: float, sigma_m: float, command_name: str = _COMMAND
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  excess = (_pen_offset(env, command) - free_m).clamp(min=0.0)
  return torch.exp(-torch.square(excess / sigma_m))


def pen_level(
  env, free_rad: float, sigma_rad: float, command_name: str = _COMMAND
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  excess = (_pen_elevation(env, command) - free_rad).clamp(min=0.0)
  return torch.exp(-torch.square(excess / sigma_rad))


def digit_support(env, sensor_name: str) -> torch.Tensor:
  """+1 with two or more digits on the pen, 0 with one, -1 with none.

  Without it the easiest way to turn the pen is to bat it through the air.
  """
  count = (env.scene[sensor_name].data.found > 0).sum(dim=-1)
  return (count.clamp(max=2) - 1).float()


def excess_contact_force(env, sensor_name: str, limit_n: float) -> torch.Tensor:
  force = _force_magnitude(env, sensor_name)
  return ((force - limit_n).clamp(min=0.0) / limit_n).clamp(max=5.0).sum(dim=-1)


def any_contact(env, sensor_name: str) -> torch.Tensor:
  return (env.scene[sensor_name].data.found > 0).any(dim=-1).float()


def pen_linear_speed(env, scale_m_s: float, object_cfg=_OBJECT) -> torch.Tensor:
  velocity = env.scene[object_cfg.name].data.root_link_lin_vel_w
  speed = torch.linalg.norm(velocity, dim=-1) / scale_m_s
  return speed.square().clamp(max=10.0)


# ---------------------------------------------------------------- terminations


def pen_dropped(
  env, max_offset_m: float, min_height_m: float, command_name: str = _COMMAND
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  height = object_pose_wrist_local(env, command.palm_cfg, _OBJECT)[:, 1]
  return (_pen_offset(env, command) > max_offset_m) | (height < min_height_m)


def pen_tilted(
  env, max_elevation_rad: float, command_name: str = _COMMAND
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  return _pen_elevation(env, command) > max_elevation_rad


# ---------------------------------------------------------------- metrics


def supported_share(env, sensor_name: str) -> torch.Tensor:
  """1 while at least two digits touch the pen."""
  return ((env.scene[sensor_name].data.found > 0).sum(dim=-1) >= 2).float()


def peak_contact_force(env, sensor_name: str) -> torch.Tensor:
  return _force_magnitude(env, sensor_name).max(dim=-1).values
