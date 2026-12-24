# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Unitree Dex3-1 right-hand robot config."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

DEX3_RIGHT_XML = Path(__file__).resolve().parent / "xmls" / "dex3_right.xml"


def load_dex3_right_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(DEX3_RIGHT_XML))
  mesh_root = DEX3_RIGHT_XML.parent / spec.meshdir
  # Embed the meshes: the spec is attached to a scene with another model directory.
  spec.assets = {
    f"{spec.meshdir}/{path.name}": path.read_bytes() for path in mesh_root.glob("*.STL")
  }
  return spec


def get_dex3_right_cfg(
  pos: tuple[float, float, float], rot: tuple[float, float, float, float]
) -> EntityCfg:
  """The hand on a fixed palm at ``pos`` / ``rot`` (w, x, y, z)."""
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=pos, rot=rot, joint_pos={".*": 0.0}, joint_vel={".*": 0.0}
    ),
    spec_fn=load_dex3_right_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=("right_hand_.*_joint",)),),
    ),
  )
