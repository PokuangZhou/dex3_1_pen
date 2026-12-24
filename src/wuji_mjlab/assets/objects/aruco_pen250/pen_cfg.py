# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""250 mm pen in the +X tracking frame."""

import math
from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

PEN_XML = Path(__file__).resolve().parent / "xmls" / "pen_tracking.xml"


def get_tracking_pen_spec(*, mass: float = 0.030) -> mujoco.MjSpec:
  """Load the tracking-frame pen and scale its inertia to ``mass``."""
  if not math.isfinite(mass) or mass <= 0:
    raise ValueError(f"Invalid pen mass: {mass}")

  spec = mujoco.MjSpec.from_file(str(PEN_XML))
  source = spec.compile().body("cube")
  body = spec.body("cube")
  body.explicitinertial = 1
  body.mass = mass
  body.ipos = source.ipos.copy()
  body.iquat = source.iquat.copy()
  body.inertia = source.inertia.copy() * (mass / float(source.mass[0]))
  return spec


def get_pen_cfg(mass: float = 0.030) -> EntityCfg:
  return EntityCfg(spec_fn=partial(get_tracking_pen_spec, mass=mass))


def get_sized_pen_spec(*, length: float, diameter: float, mass: float) -> mujoco.MjSpec:
  """The tagged pen with another shaft: same end blocks, uniform density.

  Uses the same geometry and inertia as ``mdp.randomize_pen_dimensions``.
  """
  block = 0.036  # end-block length; its cross-section is 18 x 18 mm
  radius, shaft = diameter / 2, length - 2 * block
  if radius <= 0 or shaft <= 0:
    raise ValueError(f"Invalid pen size: length={length}, diameter={diameter}")
  spec = get_tracking_pen_spec(mass=mass)
  spec.geom("cube").fromto = (-shaft / 2, 0, 0, shaft / 2, 0, 0)
  spec.geom("cube").size = (radius, 0, 0)
  center = (length - block) / 2
  spec.geom("A_bottom").pos = (-center, 0, 0)
  spec.geom("A_top").pos = (center, 0, 0)

  shaft_volume = math.pi * radius**2 * shaft
  block_volume = 0.018**2 * block
  density = mass / (shaft_volume + 2 * block_volume)
  m_shaft, m_block = density * shaft_volume, density * block_volume
  axial = m_shaft * radius**2 / 2 + 2 * m_block * 0.018**2 / 6
  transverse = m_shaft * (3 * radius**2 + shaft**2) / 12
  transverse += 2 * m_block * ((0.018**2 + block**2) / 12 + center**2)
  body = spec.body("cube")
  body.ipos = (0, 0, 0)
  body.iquat = (1, 0, 0, 0)
  body.inertia = (axial, transverse, transverse)
  return spec


def get_sized_pen_cfg(*, length: float, diameter: float, mass: float) -> EntityCfg:
  return EntityCfg(
    spec_fn=partial(get_sized_pen_spec, length=length, diameter=diameter, mass=mass)
  )
