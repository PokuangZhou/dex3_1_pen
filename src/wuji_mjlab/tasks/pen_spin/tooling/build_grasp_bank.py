# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Find stable in-air grasps of the pen for the Dex3-1 (CPU MuJoCo).

Random digit postures are placed against a random pen pose and pushed toward it,
then simulated in the training model. A grasp is kept if the pen comes to rest near
the middle of the hand, held by at least two digits and clear of palm and wrist.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from wuji_mjlab.tasks.pen_spin.tooling.grasp_bank import (
  model_fingerprint,
  save_grasp_bank,
)

_SETTLE_S = 1.2
_DIGITS = ("thumb", "index", "middle")
_DISTAL = {
  "thumb": ("right_hand_thumb_2_link", 1),
  "index": ("right_hand_index_1_link", 0),
  "middle": ("right_hand_middle_1_link", 0),
}
_FINGER_RADIUS_M = 0.0088
_TABLE_SIZE = 3000
_BATCH = 256
_ROUND_BATCHES = 96


class _Hand:
  """The training scene on the CPU, with name lookups and per-digit posture tables."""

  def __init__(self, cfg, rng):
    from mjlab.scene import Scene

    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    robot = cfg.scene.entities["robot"]
    base = model.body("robot/mocap_base").id
    model.body_pos[base] = robot.init_state.pos
    model.body_quat[base] = robot.init_state.rot
    self.fingerprint_model = Scene(cfg.scene, device="cpu").compile()
    self.model, self.data = model, mujoco.MjData(model)
    mujoco.mj_forward(model, self.data)

    self.joints = cfg.commands["spin"].joint_names
    joint = [model.joint(f"robot/{name}") for name in self.joints]
    self.q_adr = np.array([j.qposadr[0] for j in joint])
    self.v_adr = np.array([j.dofadr[0] for j in joint])
    self.low, self.high = np.array([j.range for j in joint]).T
    order = [int(model.actuator_trnid[a, 0]) for a in range(model.nu)]
    if order != [j.id for j in joint]:
      raise ValueError("actuators must follow the task's joint order")
    self.kp = model.actuator_gainprm[:, 0]
    pen = model.body("object/cube")
    self.pen_q = int(model.jnt_qposadr[pen.jntadr[0]])
    self.pen_v = int(model.jnt_dofadr[pen.jntadr[0]])
    self.pen_body = pen.id
    palm = self.data.body("robot/" + cfg.commands["spin"].palm_body)
    self.palm_pos = palm.xpos.copy()
    self.palm_rot = palm.xmat.reshape(3, 3).copy()
    self.center = np.array(cfg.commands["spin"].center_m)
    self.pen_radius = float(model.geom("object/cube").size[0])
    self.tables = {digit: self._table(digit, rng) for digit in _DIGITS}

  def _table(self, digit, rng):
    """Random postures of one digit with a point on its last link and its Jacobian."""
    model, data = self.model, self.data
    columns = [i for i, name in enumerate(self.joints) if f"_{digit}_" in name]
    body_name, axis = _DISTAL[digit]
    body = model.body("robot/" + body_name).id
    postures = rng.uniform(
      self.low[columns], self.high[columns], (_TABLE_SIZE, len(columns))
    )
    points = np.empty((_TABLE_SIZE, 3))
    jacobians = np.empty((_TABLE_SIZE, 3, len(columns)))
    jac = np.zeros((3, model.nv))
    for i, q in enumerate(postures):
      data.qpos[self.q_adr[columns]] = q
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)
      local = np.zeros(3)
      local[axis] = rng.uniform(0.012, 0.043)
      point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
      mujoco.mj_jac(model, data, jac, None, point, body)
      points[i] = (point - self.palm_pos) @ self.palm_rot
      jacobians[i] = self.palm_rot.T @ jac[:, self.v_adr[columns]]
    return columns, postures, points, jacobians


def _propose(hand: _Hand, rng, count: int, headings: tuple[float, float]):
  """Pen poses with each digit's last link against the shaft, pushed onto it."""
  angle = rng.uniform(*headings, count)
  # Heading 0 is along the fingers (+x), 90 deg along -z; see mdp.free_spin.spin_angle.
  direction = np.stack((np.cos(angle), rng.normal(0, 0.12, count), -np.sin(angle)), 1)
  direction /= np.linalg.norm(direction, axis=1, keepdims=True)
  position = hand.center + rng.uniform(-1, 1, (count, 3)) * (0.035, 0.03, 0.025)
  joint_pos = np.zeros((count, len(hand.joints)))
  target = np.zeros_like(joint_pos)
  valid = np.ones(count, dtype=bool)
  idle = rng.integers(0, 6, count)  # 0-2: that digit stays away; otherwise all three
  gap = hand.pen_radius + _FINGER_RADIUS_M
  for k, digit in enumerate(_DIGITS):
    columns, postures, points, jacobians = hand.tables[digit]
    # Distance of every table point from every shaft, without (n, table, 3) arrays.
    along = direction @ points.T - (direction * position).sum(1, keepdims=True)
    square = (points**2).sum(1) - 2 * position @ points.T
    square += (position**2).sum(1, keepdims=True) - along**2
    distance = np.sqrt(np.maximum(square, 1e-12))
    near = (np.abs(distance - gap - 0.00125) < 0.00175) & (np.abs(along) < 0.06)
    pick = np.where(near, rng.random(near.shape), -1.0).argmax(1)
    row = np.arange(count)
    touching = near[row, pick]
    unused = idle == k
    valid &= touching | unused
    pick = np.where(unused, rng.integers(0, _TABLE_SIZE, count), pick)
    radial = points[pick] - position - along[row, pick, None] * direction
    push = -radial / distance[row, pick, None]
    force = rng.uniform(0.5, 5.0, count) * ~unused
    joint_pos[:, columns] = postures[pick]
    torque = np.einsum("nij,ni->nj", jacobians[pick], push) * force[:, None]
    target[:, columns] = postures[pick] + torque / hand.kp[columns]
  target = np.clip(target, hand.low, hand.high)
  return position[valid], direction[valid], joint_pos[valid], target[valid]


def _shaft_quaternion(direction, rng):
  """Orientation with +x along ``direction`` and a random roll about it."""
  helper = np.where(np.abs(direction[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]])
  y = np.cross(helper, direction)
  y /= np.linalg.norm(y, axis=1, keepdims=True)
  z = np.cross(direction, y)
  roll = rng.uniform(-np.pi, np.pi, (len(direction), 1))
  y, z = np.cos(roll) * y + np.sin(roll) * z, np.cos(roll) * z - np.sin(roll) * y
  quat = np.empty((len(direction), 4))
  for i, axes in enumerate(np.stack((direction, y, z), axis=2)):
    mujoco.mju_mat2Quat(quat[i], axes.ravel())
  return quat


def _settle(hand: _Hand, position, direction, joint_pos, target, rng, pool, datas):
  model = hand.model
  size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
  state = np.zeros((len(position), size))
  q0 = 1  # FULLPHYSICS state: time, qpos, qvel, act
  state[:, q0 + hand.q_adr] = joint_pos
  world = position @ hand.palm_rot.T + hand.palm_pos
  palm_quat = np.empty(4)
  mujoco.mju_mat2Quat(palm_quat, hand.palm_rot.ravel())
  local = _shaft_quaternion(direction, rng)
  quat = np.empty_like(local)
  for i in range(len(local)):
    mujoco.mju_mulQuat(quat[i], palm_quat, local[i])
  pen = q0 + hand.pen_q
  state[:, pen : pen + 3], state[:, pen + 3 : pen + 7] = world, quat
  steps = round(_SETTLE_S / model.opt.timestep)
  control = np.repeat(target[:, None], steps, axis=1)
  history, _ = pool.rollout(model, datas, state, control, nstep=steps)
  return history[:, steps // 3], history[:, -1]


def _keep(hand: _Hand, early, final, target, args):
  """Indices and records of the settled states that are usable grasps."""
  model, data = hand.model, hand.data
  q0, v0 = 1, 1 + model.nq
  pen = q0 + hand.pen_q
  pos = (final[:, pen : pen + 3] - hand.palm_pos) @ hand.palm_rot
  moved = np.linalg.norm(final[:, pen : pen + 3] - early[:, pen : pen + 3], axis=1)
  spin = v0 + hand.pen_v
  slow = (np.linalg.norm(final[:, spin : spin + 3], axis=1) < 0.02) & (
    np.linalg.norm(final[:, spin + 3 : spin + 6], axis=1) < 0.2
  )
  error = np.abs(target - final[:, q0 + hand.q_adr]).max(axis=1)
  near = np.linalg.norm(pos - hand.center, axis=1) < args.max_offset
  candidates = np.flatnonzero(slow & near & (moved < 0.006) & (error < args.max_error))
  records = []
  for i in candidates:
    data.qpos[:] = final[i, q0 : q0 + model.nq]
    data.qvel[:] = final[i, v0 : v0 + model.nv]
    data.ctrl[:] = target[i]
    mujoco.mj_forward(model, data)
    rotation = hand.palm_rot.T @ data.xmat[hand.pen_body].reshape(3, 3)
    if abs(rotation[1, 0]) > np.sin(np.radians(args.max_elevation_deg)):
      continue
    digits, blocked = set(), False
    for contact in data.contact[: data.ncon]:
      bodies = model.geom_bodyid[contact.geom]
      if hand.pen_body not in bodies or contact.dist > 0:
        continue
      other = model.geom(int(contact.geom[int(bodies[0] == hand.pen_body)])).name
      digit = next((d for d in _DIGITS if f"/{d}_" in other), None)
      blocked |= digit is None or contact.dist < -0.001
      digits.add(digit)
    if blocked or len(digits) < 2:
      continue
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    records.append((data.qpos[hand.q_adr].copy(), target[i], np.r_[pos[i], quat]))
  return records


def build(args) -> None:
  from wuji_mjlab.tasks.pen_spin.config.unitree_dex3.env_cfgs import (
    unitree_dex3_pen_spin_env_cfg,
  )

  # Some proposals start in deep overlap and blow up; they are rejected below.
  mujoco.set_mju_user_warning(lambda message: None)
  cfg = unitree_dex3_pen_spin_env_cfg(play=True)
  rng = np.random.default_rng(args.seed)
  hand = _Hand(cfg, rng)
  bins: list[list] = [[] for _ in range(args.bins)]
  proposed = np.zeros(args.bins, dtype=int)
  datas = [mujoco.MjData(hand.model) for _ in range(args.threads)]
  start = time.time()

  def propose(job):
    b, child = job
    edges = (b * np.pi / args.bins, (b + 1) * np.pi / args.bins)
    return _propose(hand, child, _BATCH, edges)

  with (
    rollout.Rollout(nthread=args.threads) as pool,
    ThreadPoolExecutor(args.threads) as workers,
  ):
    for _ in range(args.max_rounds):
      found = np.array([len(records) for records in bins])
      missing = (args.per_bin - found).clip(min=0)
      if not missing.any():
        break
      # Headings along the fingers yield far fewer grasps, so they get more trials.
      wanted = missing * (proposed + _BATCH) / (found + 1) / _BATCH
      batches = np.ceil(wanted * min(1.0, _ROUND_BATCHES / wanted.sum())).astype(int)
      proposed += batches * _BATCH
      jobs = np.repeat(np.arange(args.bins), batches)
      results = workers.map(propose, zip(jobs, rng.spawn(len(jobs)), strict=True))
      position, direction, joint_pos, target = map(
        np.concatenate, zip(*results, strict=True)
      )
      early, final = _settle(
        hand, position, direction, joint_pos, target, rng, pool, datas
      )
      for record in _keep(hand, early, final, target, args):
        axis = np.empty(3)
        mujoco.mju_rotVecQuat(axis, np.array([1.0, 0, 0]), record[2][3:])
        b = int((np.arctan2(-axis[2], axis[0]) % np.pi) / np.pi * args.bins)
        bins[min(b, args.bins - 1)].append(record)
      print(
        f"{time.time() - start:4.0f} s: {len(position)} trials,",
        "grasps per heading",
        [len(records) for records in bins],
        flush=True,
      )
  counts = [len(found) for found in bins]
  print(
    f"{sum(counts)} grasps from {proposed.sum()} trials in {time.time() - start:.0f} s"
  )
  for b, (count, tried) in enumerate(zip(counts, proposed, strict=True)):
    low = b * 180 / args.bins
    print(
      f"  heading {low:5.0f}-{low + 180 / args.bins:3.0f} deg: {count:5d} of {tried}"
    )
  if min(counts) < args.min_per_bin:
    raise SystemExit(
      f"some headings have fewer than {args.min_per_bin} grasps; a full turn needs all "
      "of them. Nothing was written."
    )
  records = [record for found in bins for record in found[: args.per_bin]]
  joint_pos, target, pen_pose = (np.stack(part) for part in zip(*records, strict=True))
  save_grasp_bank(
    args.output,
    joint_names=hand.joints,
    fingerprint=model_fingerprint(hand.fingerprint_model),
    joint_pos=joint_pos,
    joint_target=target,
    pen_pose=pen_pose,
  )
  print(f"wrote {len(records)} grasps to {args.output}")


def main() -> None:
  from wuji_mjlab.tasks.pen_spin.config.unitree_dex3.dex3_constants import (
    GRASP_BANK_PATH,
    MAX_TARGET_ERROR_RAD,
  )

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=GRASP_BANK_PATH)
  parser.add_argument("--per-bin", type=int, default=320, help="grasps per heading bin")
  parser.add_argument("--min-per-bin", type=int, default=64)
  parser.add_argument("--bins", type=int, default=12)
  parser.add_argument("--max-rounds", type=int, default=60)
  parser.add_argument("--max-offset", type=float, default=0.035, help="m from centre")
  parser.add_argument("--max-elevation-deg", type=float, default=20.0)
  parser.add_argument("--max-error", type=float, default=0.9 * MAX_TARGET_ERROR_RAD)
  parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
  parser.add_argument("--seed", type=int, default=0)
  build(parser.parse_args())


if __name__ == "__main__":
  main()
