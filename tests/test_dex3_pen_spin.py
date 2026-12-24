# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Dex3-1 pen spin: stored grasps hold, only net rotation pays, targets are limited."""

import math

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul
from wuji_mjlab.tasks.pen_spin.config.unitree_dex3.dex3_constants import (
  ACTION_SCALE_RAD,
  MAX_TARGET_ERROR_RAD,
)
from wuji_mjlab.tasks.pen_spin.config.unitree_dex3.env_cfgs import (
  unitree_dex3_pen_spin_env_cfg,
)

NUM_ENVS = 64


def make_env(randomize: bool) -> ManagerBasedRlEnv:
  cfg = unitree_dex3_pen_spin_env_cfg(randomize=randomize)
  cfg.scene.num_envs = NUM_ENVS
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg, device="cpu")
  env.max_common_steps = 1000  # set by the training runner; read by the curriculum
  return env


@pytest.fixture(scope="module")
def nominal():
  env = make_env(randomize=False)
  yield env
  env.close()


def turn_pen(env, angle: float) -> None:
  """Rotate the pen in place about the palm normal, which is world +z."""
  pen = env.scene["object"]
  state = torch.cat((pen.data.root_link_pose_w, torch.zeros(NUM_ENVS, 6)), dim=-1)
  axis = torch.tensor([[0.0, 0.0, 1.0]]).expand(NUM_ENVS, 3)
  state[:, 3:7] = quat_mul(
    quat_from_angle_axis(torch.full((NUM_ENVS,), angle), axis), state[:, 3:7]
  )
  pen.write_root_state_to_sim(state)
  env.sim.forward()


def credit(env, angles) -> torch.Tensor:
  """Turn the pen by ``angles`` in successive control steps; return the credit in rad."""
  command = env.command_manager.get_term("spin")
  total = torch.zeros(NUM_ENVS)
  for angle in angles:
    turn_pen(env, angle)
    env.common_step_counter += 1
    command.advance()
    total += command.credit_step
  return total


@pytest.mark.parametrize("randomize", [False, True])
def test_start_grasps_hold(randomize, request):
  env = request.getfixturevalue("nominal") if not randomize else make_env(True)
  obs, _ = env.reset()
  assert obs["policy"].shape == (NUM_ENVS, 180)
  dropped = torch.zeros(NUM_ENVS, dtype=torch.bool)
  for _ in range(50):
    obs, reward, terminated, _, _ = env.step(torch.zeros(NUM_ENVS, 7))
    dropped |= terminated
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
    assert torch.isfinite(reward).all()
  # One second untouched; left alone longer, some grasps creep and slip. A lighter grip
  # and lower friction cost more of them.
  assert dropped.float().mean() <= (0.5 if randomize else 0.05)


def test_only_net_rotation_pays(nominal):
  nominal.reset()
  command = nominal.command_manager.get_term("spin")
  pace = float(command.rate.min()) * nominal.step_dt
  assert torch.allclose(
    credit(nominal, [pace] * 20), torch.tensor(20 * pace), atol=1e-3
  )
  assert float(command.turned.mean()) == pytest.approx(20 * pace, abs=1e-3)

  nominal.reset()
  rocking = [pace] * 10 + ([-pace] * 10 + [pace] * 10) * 5
  assert (credit(nominal, rocking) <= 10 * pace + 1e-3).all()

  nominal.reset()  # backwards: nothing at first, then the lead is paid back
  assert (credit(nominal, [-0.05] * 20) <= 0).all()

  nominal.reset()  # a flick far beyond the pace earns at most the pace and the lead
  flick = credit(nominal, [1.0, 1.0] + [0.0] * 100)
  assert (
    flick <= command.rate * nominal.step_dt * 2 + command.cfg.max_lead_rad + 1e-3
  ).all()


def test_targets_are_limited(nominal):
  nominal.reset()
  term = nominal.action_manager.get_term("joint_pos")
  scale = [ACTION_SCALE_RAD["right_hand_thumb_0_joint"]] + [0.12] * 6
  for sign in (1.0, -1.0):
    before = term.joint_targets.clone()
    measured = nominal.scene["robot"].data.joint_pos_biased[:, term._target_ids].clone()
    nominal.action_manager.process_action(torch.full((NUM_ENVS, 7), 50.0 * sign))
    after = term.joint_targets
    assert ((after - measured).abs() <= MAX_TARGET_ERROR_RAD + 1e-6).all()
    assert ((after - before).abs() <= torch.tensor(scale) + 1e-6).all()


def test_heading_covers_the_circle(nominal):
  nominal.reset()
  bank = nominal.command_manager.get_term("spin").bank
  from wuji_mjlab.tasks.pen_spin.mdp import shaft_direction, spin_angle

  heading = torch.remainder(spin_angle(shaft_direction(bank.pen_pose[:, 3:])), math.pi)
  assert torch.histc(heading, 12, 0.0, math.pi).min() >= 64
