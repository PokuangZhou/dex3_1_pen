# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Names, sizes and mounting pose of the Dex3-1 pen-spin setup."""

import math
from pathlib import Path

GRASP_BANK_PATH = Path(__file__).resolve().parent / "grasp_bank.npz"

PALM_BODY = "right_hand_palm_link"
# Motor order of Unitree's right-hand DDS messages.
JOINT_NAMES = (
  "right_hand_thumb_0_joint",
  "right_hand_thumb_1_joint",
  "right_hand_thumb_2_joint",
  "right_hand_index_0_joint",
  "right_hand_index_1_joint",
  "right_hand_middle_0_joint",
  "right_hand_middle_1_joint",
)
DIGIT_LINKS = tuple(name.replace("_joint", "_link") for name in JOINT_NAMES)
DIGIT_ROOTS = (
  "right_hand_thumb_0_link",
  "right_hand_index_0_link",
  "right_hand_middle_0_link",
)
DIGIT_GEOMS = (r"^(thumb|index|middle)_(\d|pad)_col$",)
HAND_GEOMS = (*DIGIT_GEOMS, r"^palm_col$")
WRIST_GEOMS = (r"^wrist_col_\d$",)

# Arm locked with the palm facing up: palm +y (its normal) along world +z.
PALM_POS_W = (0.0, 0.0, 0.5)
PALM_QUAT_W = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)

# The repository's tagged pen with a shorter shaft. At 250 mm its end meets the R1D
# wrist once the pen tilts 10 deg toward it; at 160 mm it stays clear. 160 mm leaves
# 88 mm of bare shaft for index and middle, which span 83 mm.
PEN_LENGTH_M = 0.160
PEN_DIAMETER_M = 0.0149
PEN_MASS_KG = 0.021  # the 30 g, 250 mm pen scaled by volume

# Largest target change per 20 ms step. The URDF limits thumb_0 to 3.14 rad/s and the
# other joints to 12 rad/s; they stay at half of that.
ACTION_SCALE_RAD = {
  "right_hand_thumb_0_joint": 0.06,
  r"right_hand_(thumb_[12]|index_\d|middle_\d)_joint": 0.12,
}
MAX_TARGET_ERROR_RAD = 0.5
