# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Stored stable grasps: the start states of the reference-free pen-spin task."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

BUILD_COMMAND = "python -m wuji_mjlab.tasks.pen_spin.tooling.build_grasp_bank"
_WIDTHS = {"joint_pos": None, "joint_target": None, "pen_pose": 7}


def model_fingerprint(model) -> str:
  """Digest of the model properties a stored grasp depends on.

  Rounded so that builds on another machine agree.
  """
  digest = hashlib.sha256()
  for name in (
    "body_pos",
    "body_quat",
    "geom_type",
    "geom_size",
    "geom_pos",
    "geom_solref",
    "geom_solimp",
    "geom_friction",
    "jnt_range",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_forcerange",
  ):
    value = np.asarray(getattr(model, name), dtype=np.float64)
    digest.update(name.encode() + str(value.shape).encode())
    digest.update((np.round(value * 1e4).astype(np.int64)).tobytes())
  return digest.hexdigest()


@dataclass(frozen=True)
class GraspBank:
  """Settled grasps; ``pen_pose`` is position and quaternion in the palm frame."""

  joint_names: tuple[str, ...]
  joint_pos: torch.Tensor
  joint_target: torch.Tensor
  pen_pose: torch.Tensor

  def joint_ids(self, robot) -> torch.Tensor:
    ids, names = robot.find_joints(self.joint_names, preserve_order=True)
    if tuple(names) != self.joint_names:
      raise ValueError(f"robot joints {names} do not match the bank {self.joint_names}")
    return torch.tensor(ids, device=self.joint_pos.device, dtype=torch.long)


def save_grasp_bank(path: Path, *, joint_names, fingerprint: str, **arrays) -> None:
  if arrays.keys() != _WIDTHS.keys():
    raise ValueError(f"expected arrays {sorted(_WIDTHS)}, got {sorted(arrays)}")
  np.savez_compressed(
    path,
    joint_names=np.array(joint_names),
    fingerprint=np.array(fingerprint),
    **{name: np.asarray(value, dtype=np.float32) for name, value in arrays.items()},
  )


def load_grasp_bank(path, *, joint_names, model, device) -> GraspBank:
  path = Path(path)
  if not path.is_file():
    raise FileNotFoundError(f"no grasp bank at {path}; build it with `{BUILD_COMMAND}`")
  with np.load(path, allow_pickle=False) as data:
    stored = tuple(str(name) for name in data["joint_names"])
    fingerprint = str(data["fingerprint"])
    arrays = {name: data[name] for name in _WIDTHS}
  if stored != tuple(joint_names):
    raise ValueError(f"{path}: joints {stored} differ from the task's {joint_names}")
  count = len(arrays["pen_pose"])
  for name, width in _WIDTHS.items():
    expected = (count, len(stored) if width is None else width)
    if (
      count == 0
      or arrays[name].shape != expected
      or not np.isfinite(arrays[name]).all()
    ):
      raise ValueError(f"{path}: {name} must be finite with shape {expected}")
  if fingerprint != model_fingerprint(model):
    warnings.warn(
      f"{path} was built with another hand, pen or contact model; its grasps may not "
      f"hold. Rebuild it with `{BUILD_COMMAND}`.",
      stacklevel=2,
    )
  return GraspBank(
    stored, **{k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
  )
