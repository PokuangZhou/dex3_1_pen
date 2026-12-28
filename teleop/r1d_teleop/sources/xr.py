"""Headset hand tracking (Quest, Pico, Vision Pro) through xr_teleoperate's televuer and Dex3-1 finger retargeting."""
import contextlib
import os
import sys
import tempfile

import numpy as np

from ..command import Command, Source
from ..constants import XR_TELEOPERATE


@contextlib.contextmanager
def _working_dir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class FingerRetargeting:
    """25 tracked points of a human hand (25x3, wrist frame) -> 7 Dex3-1 joint angles."""

    def __init__(self):
        if XR_TELEOPERATE not in sys.path:
            sys.path.append(XR_TELEOPERATE)
        from teleop.robot_control.hand_retargeting import HandRetargeting, HandType
        with _working_dir(os.path.join(XR_TELEOPERATE, "teleop")):  # it opens its files relative to here
            r = HandRetargeting(HandType.UNITREE_DEX3)
        self._parts = {"left": (r.left_retargeting, r.left_indices, r.left_dex_retargeting_to_hardware),
                       "right": (r.right_retargeting, r.right_indices, r.right_dex_retargeting_to_hardware)}

    def __call__(self, side, points):
        if points is None or not np.any(points):  # this hand is not tracked
            return None
        retargeting, idx, order = self._parts[side]
        return np.asarray(retargeting.retarget(points[idx[1, :]] - points[idx[0, :]]))[order]


class XRHands(Source):
    def __init__(self):
        from televuer import TeleVuerWrapper
        self.fingers = FingerRetargeting()
        # pass-through: the operator sees the real room. The robot's camera picture is not wired up yet.
        # Its web server publishes the working directory to the whole network, so give it an empty one.
        self._empty = tempfile.TemporaryDirectory(prefix="r1d_xr_")
        with _working_dir(self._empty.name):
            self.xr = TeleVuerWrapper(use_hand_tracking=True, binocular=False, img_shape=(480, 640),
                                      display_mode="pass-through", zmq=False, webrtc=False)

    def read(self) -> Command:
        d = self.xr.get_tele_data()
        if not d.motion_data_ready:
            return Command()
        return Command(d.left_wrist_pose, d.right_wrist_pose, self.fingers("left", d.left_hand_pos),
                       self.fingers("right", d.right_hand_pos))

    def close(self):
        self.xr.close()
        self._empty.cleanup()
