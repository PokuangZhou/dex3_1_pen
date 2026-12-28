"""A synthetic operator for the vision tests: arm directions in, camera landmarks out."""
import numpy as np
import pinocchio as pin

# torso axes (forward, left, up) of somebody facing the camera, in camera axes (right, down, away)
FACING_CAMERA = np.array([[0.0, 1, 0], [0, 0, -1], [-1, 0, 0]])


def direction(azimuth, elevation):
    """Degrees; azimuth 0 forward, 90 to the left; elevation -90 down."""
    a, e = np.radians([azimuth, elevation])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


DOWN = direction(0, -90)
HANGING = {"left": (DOWN, DOWN), "right": (DOWN, DOWN)}
FORWARD = {"left": (DOWN, direction(0, 0)), "right": (DOWN, direction(0, 0))}  # elbows at 90 degrees
SIDEWAYS = {"left": (direction(90, 0), direction(90, 0)), "right": (direction(-90, 0), direction(-90, 0))}


def landmarks(arms, camera=np.eye(3), upper=0.29, fore=0.25, noise=0.0, rng=None, hidden=()):
    """8x6 rows as from the camera process. camera: how the camera is turned; hidden: names that are not visible."""
    from r1d_teleop.retarget import NAMES
    p = {"left_shoulder": [0, 0.18, 0.5], "right_shoulder": [0, -0.18, 0.5], "left_hip": [0, 0.1, 0], "right_hip": [0, -0.1, 0]}
    p = {k: np.array(v, float) for k, v in p.items()}
    for side, (u, f) in arms.items():
        p[f"{side}_elbow"] = p[f"{side}_shoulder"] + upper * np.asarray(u)
        p[f"{side}_wrist"] = p[f"{side}_elbow"] + fore * np.asarray(f)
    xyz = np.array([camera @ FACING_CAMERA @ p[n] for n in NAMES])
    if noise:
        xyz = xyz + rng.normal(0, noise, xyz.shape) * [1, 1, 2]  # depth is worse
    seen = np.array([0.0 if n in hidden else 1.0 for n in NAMES])
    return np.column_stack([xyz, seen, np.full((8, 2), 0.5)])


def tilted(yaw=0.0, pitch=0.0, roll=0.0):
    return pin.rpy.rpyToMatrix(*np.radians([pitch, yaw, roll]))
