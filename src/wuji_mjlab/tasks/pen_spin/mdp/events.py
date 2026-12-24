# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
import math

import torch
from mjlab.entity import Entity
from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_mul,
  sample_uniform,
)

from wuji_mjlab.utils.curriculum import get_curriculum_value

from .observations import PEN_SHAFT_AXIS

_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


def _gravity_magnitude(env) -> float:
  return float(torch.as_tensor(env.sim.model.opt.gravity).reshape(-1)[:3].norm())


@requires_model_fields(
  "geom_size",
  "geom_pos",
  "geom_rbound",
  "geom_aabb",
  "body_inertia",
  "body_iquat",
  recompute=RecomputeLevel.set_const_0,
)
def randomize_pen_dimensions(
  env,
  env_ids,
  diameter_range_m=(0.012, 0.018),
  total_length_range_m=(0.200, 0.240),
  asset_cfg=SceneEntityCfg(
    "object",
    geom_names=("cube", "A_bottom", "A_top"),
    body_names=("cube",),
    preserve_order=True,
  ),
):
  """Independent uniform dimensions per world; keep the two marker boxes fixed.

  Run after mass DR. Recompute inertia for the current total mass using a uniform
  volume distribution across the shaft and two boxes. Keep the independent COM
  offset DR. No mass changes and no accumulation on repeated calls.
  """
  for name, bounds, minimum in (
    ("diameter", diameter_range_m, 0.0),
    ("total length", total_length_range_m, 0.072),
  ):
    if (
      len(bounds) != 2
      or not all(math.isfinite(v) for v in bounds)
      or not minimum < bounds[0] <= bounds[1]
    ):
      raise ValueError(f"invalid {name} range: {bounds}")
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  gids = asset.indexing.geom_ids[asset_cfg.geom_ids].long()
  bids = asset.indexing.body_ids[asset_cfg.body_ids].long()
  if len(gids) != 3 or len(bids) != 1:
    raise ValueError("pen DR requires shaft, bottom box, top box and one body")
  model = env.sim.model
  radius = torch.empty(len(env_ids), device=env.device).uniform_(*diameter_range_m) / 2
  length = torch.empty_like(radius).uniform_(*total_length_range_m)
  shaft_length = length - 0.072
  half_shaft = shaft_length / 2
  end_center = length / 2 - 0.018
  shaft, bottom, top = gids.unbind()
  model.geom_size[env_ids, shaft, 0] = radius
  model.geom_size[env_ids, shaft, 1] = half_shaft
  # Boxes are rotated with the canonical asset; their local sizes stay 9/9/18 mm.
  model.geom_pos[env_ids, bottom, PEN_SHAFT_AXIS] = -end_center
  model.geom_pos[env_ids, top, PEN_SHAFT_AXIS] = end_center
  _recompute_geom_bounds(env, env_ids, asset_cfg)

  body = bids[0]
  mass = model.body_mass[env_ids % model.body_mass.shape[0], body]
  shaft_volume = torch.pi * radius.square() * shaft_length
  box_volume = 0.018 * 0.018 * 0.036
  density = mass / (shaft_volume + 2 * box_volume)
  shaft_mass, box_mass = density * shaft_volume, density * box_volume
  axial = shaft_mass * radius.square() / 2 + 2 * box_mass * (0.018**2 + 0.018**2) / 12
  transverse = shaft_mass * (3 * radius.square() + shaft_length.square()) / 12
  transverse += 2 * box_mass * ((0.018**2 + 0.036**2) / 12 + end_center.square())
  model.body_inertia[env_ids, body] = torch.stack(
    (axial, transverse, transverse), dim=-1
  )
  model.body_iquat[env_ids, body] = torch.tensor(
    [1.0, 0.0, 0.0, 0.0], device=env.device
  )


@requires_model_fields("geom_solref", "geom_solimp")
def randomize_contact_params_independent_damping(
  env,
  env_ids,
  robot_cfg,
  solref_timeconst_range,
  solref_dampratio_range,
  solimp_width_range,
  solimp_dmin_range,
):
  """Scale solref timeconst, solref dampratio, solimp width and dmin independently.

  MuJoCo's reference spring is k = d(r) / (dmax^2 timeconst^2 dampratio^2), so scaling
  the damping ratio alone also scales the stiffness by 1 / dampratio^2. The timeconst
  range here is the scale at the nominal damping ratio: the written timeconst is
  divided by the damping-ratio scale, which leaves k = k_nominal / timeconst_scale^2
  whatever the damping ratio.
  """
  if solref_dampratio_range[0] <= 0.0:
    raise ValueError(f"damping-ratio scale must be positive: {solref_dampratio_range}")
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  asset = env.scene[robot_cfg.name]
  geom_ids = asset.indexing.geom_ids[robot_cfg.geom_ids].long()
  default_solref = env.sim.get_default_field("geom_solref")[geom_ids]
  default_solimp = env.sim.get_default_field("geom_solimp")[geom_ids]
  env_grid, geom_grid = torch.meshgrid(env_ids.long(), geom_ids, indexing="ij")

  def draw(bounds):
    return torch.empty(env_ids.numel(), 1, device=env.device).uniform_(*bounds)

  timeconst_scale = draw(solref_timeconst_range)
  dampratio_scale = draw(solref_dampratio_range)
  width_scale = draw(solimp_width_range)
  dmin_scale = draw(solimp_dmin_range)

  solref = env.sim.model.geom_solref
  solref[env_grid, geom_grid, 0] = (
    default_solref[:, 0].unsqueeze(0) * timeconst_scale / dampratio_scale
  )
  solref[env_grid, geom_grid, 1] = default_solref[:, 1].unsqueeze(0) * dampratio_scale
  solimp = env.sim.model.geom_solimp
  solimp[env_grid, geom_grid, 0] = default_solimp[:, 0].unsqueeze(0) * dmin_scale
  solimp[env_grid, geom_grid, 2] = default_solimp[:, 2].unsqueeze(0) * width_scale


class apply_object_disturbance_wrench:
  """Apply a curriculum-scaled intermittent 6D wrench to the object."""

  def __init__(self, cfg, env) -> None:
    asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_OBJECT_CFG)
    asset: Entity = env.scene[asset_cfg.name]
    self._body_ids = asset_cfg.body_ids
    self._global_body_ids = asset.indexing.body_ids[self._body_ids].long()
    self._num_bodies = (
      len(self._body_ids)
      if isinstance(self._body_ids, (list, tuple))
      else asset.num_bodies
    )
    self._num_envs = env.num_envs
    self._device = env.device
    shape = (self._num_envs, self._num_bodies, 3)
    self._force = torch.zeros(shape, device=self._device)
    self._torque = torch.zeros(shape, device=self._device)
    self._phase_active = torch.zeros(
      self._num_envs, device=self._device, dtype=torch.bool
    )
    self._phase_time_left = torch.zeros(self._num_envs, device=self._device)
    self._decay_rate = torch.ones(self._num_envs, device=self._device)
    self._gravity_mag = _gravity_magnitude(env)
    self._all_env_ids = torch.arange(self._num_envs, device=self._device)
    self._shaft_unit = torch.zeros(shape, device=self._device)
    self._shaft_unit[..., PEN_SHAFT_AXIS] = 1.0

  def __call__(
    self,
    env,
    env_ids,
    *,
    grav_mult_range: tuple[float, float],
    angular_accel: float,
    active_s_range: tuple[float, float],
    silence_s_range: tuple[float, float],
    decay_to_frac: float,
    warmup_time_s: float,
    curriculum_term: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  ) -> None:
    """``grav_mult_range`` draws the linear acceleration per pulse in multiples
    of g; the angular channel follows the same draw with ``angular_accel`` as
    the peak, keeping the force/torque ratio constant.

    The pulse state machine runs continuously after the episode warmup."""
    del env_ids
    device = self._device
    asset: Entity = env.scene[asset_cfg.name]
    step_dt = float(env.step_dt)
    scale = get_curriculum_value(env, curriculum_term, 0.0)
    angular_accel = float(angular_accel) * scale

    episode_time = env.episode_length_buf.float() * step_dt
    warmup_mask = episode_time < float(warmup_time_s)
    disturb_mask = ~warmup_mask
    self._phase_time_left[disturb_mask] -= step_dt
    expired = disturb_mask & (self._phase_time_left <= 0.0)
    was_active = self._phase_active.clone()

    continuing = was_active & disturb_mask
    if continuing.any():
      rate = self._decay_rate[continuing].view(-1, 1, 1)
      self._force[continuing] *= rate
      self._torque[continuing] *= rate

    to_active = expired & (~was_active)
    if to_active.any():
      ids = to_active.nonzero(as_tuple=False).squeeze(-1)
      body_mass = self._selected_body_field(env, ids, "body_mass")
      force_dir = self._random_unit_dirs(ids.numel(), device)
      lo, hi = float(grav_mult_range[0]), float(grav_mult_range[1])
      mult = torch.rand((ids.numel(), 1, 1), device=device) * (hi - lo) + lo
      pulse_linear_accel = mult * (self._gravity_mag * scale)
      pulse_angular_accel = (mult / max(hi, 1e-6)) * angular_accel
      self._force[ids] = force_dir * (pulse_linear_accel * body_mass.unsqueeze(-1))

      body_inertia = self._selected_body_field(env, ids, "body_inertia")
      body_iquat = self._selected_body_field(env, ids, "body_iquat")
      world_quat = asset.data.body_link_quat_w[ids][:, self._body_ids]
      principal_to_world = quat_mul(world_quat, body_iquat)
      target_world = self._random_unit_dirs(ids.numel(), device) * pulse_angular_accel
      torque_principal = body_inertia * quat_apply_inverse(
        principal_to_world, target_world
      )
      self._torque[ids] = quat_apply(principal_to_world, torque_principal)
      self._phase_active[ids] = True
      active_duration = sample_uniform(*map(float, active_s_range), ids.numel(), device)
      self._phase_time_left[ids] = active_duration
      self._decay_rate[ids] = float(decay_to_frac) ** (
        step_dt / active_duration.clamp_min(step_dt)
      )
    to_silence = expired & was_active
    if to_silence.any():
      ids = to_silence.nonzero(as_tuple=False).squeeze(-1)
      self._force[ids] = 0.0
      self._torque[ids] = 0.0
      self._phase_active[ids] = False
      self._phase_time_left[ids] = sample_uniform(
        *map(float, silence_s_range), ids.numel(), device
      )

    force_out = self._force.clone()
    torque_out = self._clamp_shaft_torque(env, asset, angular_accel)
    if warmup_mask.any():
      ids = warmup_mask.nonzero(as_tuple=False).squeeze(-1)
      force_out[ids] = 0.0
      torque_out[ids] = 0.0

    asset.write_external_wrench_to_sim(
      force_out,
      torque_out,
      env_ids=None,
      body_ids=asset_cfg.body_ids,
    )

  def reset(self, env_ids=None) -> None:
    idx = slice(None) if env_ids is None else env_ids
    self._force[idx] = 0.0
    self._torque[idx] = 0.0
    self._phase_active[idx] = False
    self._phase_time_left[idx] = 0.0
    self._decay_rate[idx] = 1.0

  def _clamp_shaft_torque(self, env, asset, angular_accel: float) -> torch.Tensor:
    """Torque to write, its shaft component limited to ``I_shaft * angular_accel``.

    A pulse torque is a world-frame vector fixed at pulse start while the pen turns
    under it. A torque that was transverse then (I ~1e-4 kg m^2) projects onto the
    shaft once the pen tilts, where I is ~1e-6, so the intended angular acceleration
    grows 10-70x and spins the pen up until the integrator diverges. The shaft is
    principal axis ``PEN_SHAFT_AXIS`` (the inertia DR writes the axial moment there);
    the transverse part is untouched.
    """
    ids = self._all_env_ids
    inertia = self._selected_body_field(env, ids, "body_inertia")
    iquat = self._selected_body_field(env, ids, "body_iquat")
    world_quat = asset.data.body_link_quat_w[:, self._body_ids]
    shaft = quat_apply(quat_mul(world_quat, iquat), self._shaft_unit)
    along = (self._torque * shaft).sum(-1, keepdim=True)
    limit = inertia[..., PEN_SHAFT_AXIS : PEN_SHAFT_AXIS + 1] * angular_accel
    clamped = torch.minimum(torch.maximum(along, -limit), limit)
    return self._torque + (clamped - along) * shaft

  def _random_unit_dirs(self, count: int, device) -> torch.Tensor:
    direction = torch.randn((count, self._num_bodies, 3), device=device)
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)

  def _selected_body_field(self, env, ids, field):
    env_grid, body_grid = torch.meshgrid(ids, self._global_body_ids, indexing="ij")
    return getattr(env.sim.model, field)[env_grid, body_grid]
