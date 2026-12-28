"""Finger retargeting from a made-up tracked hand. Needs no headset."""
import numpy as np

from r1d_teleop.hands import joint_limits
from r1d_teleop.sources.xr import FingerRetargeting


def human_hand(curl):
    """25 points in xr_teleoperate's hand frame; only wrist 0, thumb tip 4, index tip 9 and middle tip 14 are used.
    curl 0: flat hand. curl 1: the three tips meet."""
    pts = np.zeros((25, 3))
    tips = {4: [0.06, 0.09, 0.05], 9: [0.02, 0.18, 0.0], 14: [0.0, 0.19, 0.0]}
    meet = np.array([0.03, 0.09, 0.04])
    for i, p in tips.items():
        pts[i] = (1 - curl) * np.array(p) + curl * meet
    pts[1:] += 1e-6
    return pts


def test_fingers_move_and_stay_in_limits():
    f = FingerRetargeting()
    for side in ("left", "right"):
        lower, upper = joint_limits()[side]
        out = {}
        for curl in (0.0, 1.0):
            for _ in range(60):  # the retargeting is low-pass filtered
                q = f(side, human_hand(curl))
            assert q.shape == (7,) and np.all(q >= lower - 0.02) and np.all(q <= upper + 0.02), (side, q)
            out[curl] = q
        assert np.abs(out[1.0] - out[0.0]).max() > 0.3
        assert f(side, np.zeros((25, 3))) is None and f(side, None) is None
