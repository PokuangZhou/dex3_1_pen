"""What an input device says. Every device (headset, keyboard, SpaceMouse, script) produces these and nothing else.

To add a device, write a Source and add it in teleop.py.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class BaseCommand:
    vx: float = 0.0    # m/s, + forward
    wz: float = 0.0    # rad/s, + left
    lift: float = 0.0  # m/s, + up


@dataclass
class Command:
    """None means "no opinion": that part of the robot holds still."""
    left_wrist: Optional[np.ndarray] = None   # 4x4 pose in the pelvis frame (x forward, y left, z up)
    right_wrist: Optional[np.ndarray] = None
    left_hand: Optional[np.ndarray] = None    # 7 Dex3-1 joint angles, in constants.HAND_JOINTS order
    right_hand: Optional[np.ndarray] = None
    base: BaseCommand = field(default_factory=BaseCommand)
    arms: Optional[np.ndarray] = None         # or, instead of wrist poses, the 14 joint angles themselves
    within: float = 0.0                       # s to spread the way to `arms` over; 0: as fast as allowed
    pause: Optional[str] = None               # a reason to switch the arms off, e.g. the operator is gone


class Source:
    """An input device. The main loop calls read() while the arms are on and idle() while they are paused."""

    def start(self):
        """The operator has switched the arms on."""

    def idle(self):
        pass

    def read(self) -> Command:
        raise NotImplementedError

    def close(self):
        pass
