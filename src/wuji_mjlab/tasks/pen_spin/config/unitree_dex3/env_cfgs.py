# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reference-free pen spinning on a fixed, palm-up Unitree Dex3-1."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, time_out
from mjlab.managers import (
  CurriculumTermCfg,
  EventTermCfg,
  MetricsTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from wuji_mjlab.assets.objects.aruco_pen250 import get_sized_pen_cfg
from wuji_mjlab.assets.robots.unitree_dex3.dex3_cfg import get_dex3_right_cfg
from wuji_mjlab.tasks.pen_spin import mdp

from .dex3_constants import (
  ACTION_SCALE_RAD,
  DIGIT_GEOMS,
  DIGIT_LINKS,
  DIGIT_ROOTS,
  GRASP_BANK_PATH,
  HAND_GEOMS,
  JOINT_NAMES,
  MAX_TARGET_ERROR_RAD,
  PALM_BODY,
  PALM_POS_W,
  PALM_QUAT_W,
  PEN_DIAMETER_M,
  PEN_LENGTH_M,
  PEN_MASS_KG,
  WRIST_GEOMS,
)

_DISTURBANCE = "disturbance"


def _palm() -> SceneEntityCfg:
  return SceneEntityCfg("robot", body_names=(PALM_BODY,))


def _joints() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)


def _actuators() -> SceneEntityCfg:
  return SceneEntityCfg("robot", actuator_names=(".*",))


def _pen_body() -> SceneEntityCfg:
  return SceneEntityCfg("object", body_names=("cube",))


def _contact_sensors() -> tuple[ContactSensorCfg, ...]:
  def with_pen(name, mode, pattern):
    return ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode=mode, pattern=pattern, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="cube", entity="object"),
      fields=("found", "force"),
      reduce="netforce",
    )

  return (
    with_pen("digit_pen_contact", "subtree", DIGIT_ROOTS),
    with_pen("wrist_pen_contact", "geom", WRIST_GEOMS),
    ContactSensorCfg(
      name="thumb_finger_contact",
      primary=ContactMatch(mode="subtree", pattern=DIGIT_ROOTS[1:], entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern=DIGIT_ROOTS[0], entity="robot"),
      fields=("found",),
      reduce="none",
    ),
  )


def _observations(*, clean: bool) -> dict[str, ObservationGroupCfg]:
  """``clean`` removes sensor noise and shows the pen exactly where it is."""
  true_pen = ObservationTermCfg(
    func=mdp.object_axis_points_wrist_local_bounded,
    params={"command_name": "spin", "robot_cfg": _palm()},
  )
  camera_pen = ObservationTermCfg(
    func=mdp.ObjectPoseCameraModel,
    # wuji-mjlab's camera model for its WUJI Hand 2 rig; remeasure it for another camera.
    params={
      "command_name": "spin",
      "robot_cfg": _palm(),
      "object_cfg": SceneEntityCfg("object"),
      "bias_position_m": (-0.008, 0.008),
      "bias_orientation_rad": (-0.05, 0.05),
      "noise_position_m": (-0.002, 0.002),
      "noise_orientation_rad": (-0.015, 0.015),
      "lag_ticks": (1, 1),
      "dropout_enter_prob": 0.03,
      "dropout_continue_prob": 0.78,
      "dropout_max_ticks": 40,
    },
  )
  policy = {
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "spin"}
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"asset_cfg": _joints(), "biased": True},
      noise=UniformNoiseCfg(n_min=-0.015, n_max=0.015),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.JointVelFiniteDifference,
      params={"asset_cfg": _joints(), "lowpass_cutoff_hz": 100.0},
      scale=0.25,
      noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
    ),
    "joint_target": ObservationTermCfg(func=mdp.joint_target_rel),
    "object_pose": true_pen if clean else camera_pen,
    "last_action": ObservationTermCfg(
      func=mdp.last_action, params={"action_name": "joint_pos"}
    ),
  }
  critic = {
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "spin"}
    ),
    "progress": ObservationTermCfg(func=mdp.spin_progress_state),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel, params={"asset_cfg": _joints()}
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, params={"asset_cfg": _joints()}, scale=0.25
    ),
    "joint_target": ObservationTermCfg(func=mdp.joint_target_rel),
    "object_pose": true_pen,
    "object_velocity": ObservationTermCfg(
      func=mdp.pen_velocity_palm, params={"palm_cfg": _palm()}
    ),
    "link_pos": ObservationTermCfg(
      func=mdp.link_pos_wrist_local,
      params={
        "link_cfg": SceneEntityCfg(
          "robot", body_names=DIGIT_LINKS, preserve_order=True
        ),
        "robot_cfg": _palm(),
      },
    ),
    "contact_forces": ObservationTermCfg(
      func=mdp.contact_forces, params={"sensor_name": "digit_pen_contact"}
    ),
    "last_action": ObservationTermCfg(
      func=mdp.last_action, params={"action_name": "joint_pos"}
    ),
  }
  return {
    # Five steps (0.1 s) let the policy see the pen move; one frame has no velocity.
    "policy": ObservationGroupCfg(
      policy, enable_corruption=not clean, history_length=5
    ),
    "critic": ObservationGroupCfg(critic, enable_corruption=False),
  }


def _rewards() -> dict[str, RewardTermCfg]:
  digits = {"sensor_name": "digit_pen_contact"}
  return {
    "spin": RewardTermCfg(func=mdp.spin_progress, weight=5.0),
    "centered": RewardTermCfg(
      func=mdp.pen_centered, weight=1.0, params={"free_m": 0.02, "sigma_m": 0.02}
    ),
    "level": RewardTermCfg(
      func=mdp.pen_level,
      weight=0.5,
      params={"free_rad": math.radians(10), "sigma_rad": math.radians(15)},
    ),
    "support": RewardTermCfg(func=mdp.digit_support, weight=1.0, params=digits),
    "contact_force": RewardTermCfg(
      func=mdp.excess_contact_force, weight=-0.5, params={**digits, "limit_n": 8.0}
    ),
    "pen_speed": RewardTermCfg(
      func=mdp.pen_linear_speed, weight=-0.1, params={"scale_m_s": 0.2}
    ),
    "wrist_contact": RewardTermCfg(
      func=mdp.any_contact, weight=-2.0, params={"sensor_name": "wrist_pen_contact"}
    ),
    "finger_collision": RewardTermCfg(
      func=mdp.any_contact, weight=-0.5, params={"sensor_name": "thumb_finger_contact"}
    ),
    "action_rate": RewardTermCfg(func=mdp.action_rate_combined, weight=-0.02),
    "torque": RewardTermCfg(
      func=mdp.normalized_joint_torques_l2,
      weight=-0.5,
      params={"asset_cfg": _actuators()},
    ),
    "overcurrent": RewardTermCfg(
      func=mdp.sustained_overcurrent,
      weight=-2.0,
      params={
        "asset_cfg": _actuators(),
        "charge_s": 1.0,
        "leak_s": 2.0,
        "threshold": 0.8,
      },
    ),
    # Once per drop: the reward manager multiplies by the 0.02 s step.
    "dropped": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
  }


def _randomization() -> dict[str, EventTermCfg]:
  """Wider than for the WUJI Hand 2, whose actuators were identified on hardware."""
  joints = SceneEntityCfg("robot", joint_names=".*")

  def startup(func, **params):
    return EventTermCfg(func=func, mode="startup", params=params)

  def friction(ranges, operation, axis):
    return startup(
      dr.geom_friction,
      asset_cfg=SceneEntityCfg("robot", geom_names=HAND_GEOMS),
      operation=operation,
      distribution="log_uniform",
      ranges=ranges,
      axes=[axis],
    )

  return {
    "object_com_axial": startup(
      dr.body_com_offset,
      asset_cfg=_pen_body(),
      operation="add",
      ranges=(-0.015, 0.015),
      axes=(0,),
    ),
    "object_com_radial": startup(
      dr.body_com_offset,
      asset_cfg=_pen_body(),
      operation="add",
      ranges=(-0.0005, 0.0005),
      axes=(1, 2),
    ),
    "robot_friction": friction((0.4, 1.3), "abs", 0),
    "robot_torsional_friction": friction((0.5, 2.0), "scale", 1),
    "contact_params": startup(
      mdp.randomize_contact_params_independent_damping,
      robot_cfg=SceneEntityCfg("robot", geom_names=DIGIT_GEOMS),
      solref_timeconst_range=(1.0, 2.0),
      solref_dampratio_range=(0.7, 1.0),
      solimp_width_range=(1.0, 3.0),
      solimp_dmin_range=(0.6, 1.0),
    ),
    # 0.5-1.6x the mass. pen_dimensions follows it and spreads the drawn mass.
    "object_mass": startup(
      dr.pseudo_inertia,
      asset_cfg=_pen_body(),
      alpha_range=(0.5 * math.log(0.5), 0.5 * math.log(1.6)),
    ),
    "pen_dimensions": startup(
      mdp.randomize_pen_dimensions,
      diameter_range_m=(0.014, 0.016),
      total_length_range_m=(0.152, 0.172),
      asset_cfg=SceneEntityCfg(
        "object",
        geom_names=("cube", "A_bottom", "A_top"),
        body_names=("cube",),
        preserve_order=True,
      ),
    ),
    "pd_gains": startup(
      dr.pd_gains,
      asset_cfg=SceneEntityCfg("robot"),
      kp_range=(0.7, 1.3),
      kd_range=(0.6, 1.5),
      distribution="log_uniform",
      operation="scale",
    ),
    "encoder_bias": startup(
      dr.encoder_bias, asset_cfg=joints, bias_range=(-0.02, 0.02)
    ),
    "robot_link_inertial": startup(
      dr.pseudo_inertia,
      asset_cfg=SceneEntityCfg("robot", body_names=DIGIT_LINKS),
      alpha_range=(-0.1, 0.1),
      d_range=(-0.1, 0.1),
    ),
    # Armature and friction loss are guesses, hence the wide bands.
    "robot_dof_armature": startup(
      dr.dof_armature,
      asset_cfg=joints,
      operation="scale",
      ranges=(0.2, 2.0),
      distribution="log_uniform",
    ),
    "robot_joint_friction": startup(
      dr.joint_friction, asset_cfg=joints, operation="scale", ranges=(0.25, 3.0)
    ),
    "robot_effort_limits": startup(
      dr.effort_limits,
      asset_cfg=SceneEntityCfg("robot"),
      effort_limit_range=(0.6, 1.0),
      operation="scale",
    ),
    "object_disturbance": EventTermCfg(
      func=mdp.apply_object_disturbance_wrench,
      mode="step",
      params={
        "asset_cfg": _pen_body(),
        "grav_mult_range": (0.3, 1.0),
        "angular_accel": 100.0,
        "active_s_range": (0.2, 0.4),
        "silence_s_range": (0.5, 1.2),
        "decay_to_frac": 0.02,
        "warmup_time_s": 1.0,
        "curriculum_term": _DISTURBANCE,
      },
    ),
  }


def unitree_dex3_pen_spin_env_cfg(
  *, play: bool = False, randomize: bool = True
) -> ManagerBasedRlEnvCfg:
  """``randomize=False`` trains on the nominal hand and pen with clean observations.

  Both variants have the same observations and actions, so a policy trained without
  randomization can be continued with it.
  """
  randomize = randomize and not play
  events = {
    "reset_to_grasp": EventTermCfg(
      func=mdp.reset_to_grasp,
      mode="reset",
      params={
        "command_name": "spin",
        "palm_tilt_rad": math.radians(5.0) if randomize else 0.0,
      },
    )
  }
  curriculum = {}
  if randomize:
    events |= _randomization()
    # Pushes on the pen start at 40% of training and reach full strength at 80%, so
    # that they begin just after 3000 of 8000 iterations without randomization.
    curriculum[_DISTURBANCE] = CurriculumTermCfg(
      func=mdp.linear_step_curriculum, params={"warmup_frac": 0.4, "full_frac": 0.8}
    )

  digits = {"sensor_name": "digit_pen_contact"}
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": get_dex3_right_cfg(PALM_POS_W, PALM_QUAT_W),
        "object": get_sized_pen_cfg(
          length=PEN_LENGTH_M, diameter=PEN_DIAMETER_M, mass=PEN_MASS_KG
        ),
      },
      sensors=_contact_sensors(),
      num_envs=1 if play else 16384,
      env_spacing=0.0,
    ),
    commands={
      "spin": mdp.PenSpinCommandCfg(
        grasp_bank=str(GRASP_BANK_PATH),
        joint_names=JOINT_NAMES,
        palm_body=PALM_BODY,
        rate_range_rad_s=(1.2, 1.2) if play else (0.8, 1.6),
      )
    },
    actions={
      "joint_pos": mdp.IncrementalJointTargetActionCfg(
        entity_name="robot",
        actuator_names=JOINT_NAMES,
        preserve_order=True,
        scale=ACTION_SCALE_RAD,
        max_target_error=MAX_TARGET_ERROR_RAD,
      )
    },
    observations=_observations(clean=not randomize),
    rewards=_rewards(),
    events=events,
    curriculum=curriculum,
    metrics={
      "supported_share": MetricsTermCfg(func=mdp.supported_share, params=digits),
      "peak_contact_force_n": MetricsTermCfg(
        func=mdp.peak_contact_force, params=digits
      ),
      "actuator_saturation_share": MetricsTermCfg(
        func=mdp.actuator_saturation_share, params={"asset_cfg": _actuators()}
      ),
      "joint_vel_rms_rad_s": MetricsTermCfg(
        func=mdp.joint_vel_rms, params={"joint_cfg": _joints()}
      ),
    },
    terminations={
      "time_out": TerminationTermCfg(func=time_out, time_out=True),
      "unstable": TerminationTermCfg(
        func=mdp.numerical_instability,
        params={"object_cfg": SceneEntityCfg("object")},
      ),
      "pen_dropped": TerminationTermCfg(
        func=mdp.pen_dropped, params={"max_offset_m": 0.07, "min_height_m": 0.01}
      ),
      "pen_tilted": TerminationTermCfg(
        func=mdp.pen_tilted, params={"max_elevation_rad": math.radians(50)}
      ),
    },
    viewer=ViewerConfig(
      lookat=(0.085, 0.0, 0.55),
      distance=0.45,
      elevation=-35.0,
      azimuth=135.0,
      origin_type=ViewerConfig.OriginType.WORLD,
    ),
    sim=SimulationCfg(
      nconmax=64,
      njmax=384,
      mujoco=MujocoCfg(
        timestep=0.005,
        integrator="implicitfast",
        iterations=10,
        ls_iterations=20,
        impratio=2.0,
      ),
    ),
    decimation=4,
    episode_length_s=20.0,
  )
