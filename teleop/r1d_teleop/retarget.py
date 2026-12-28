"""Human arm pose from a camera -> hand targets for the robot. Pure geometry, no camera and no robot.

Only directions are taken over: where the upper arm and the forearm point, seen from the operator's own torso. The
position and angle of the camera therefore do not matter. The robot's own arm lengths turn the directions into a hand
target, so a tall and a small operator give the same result, and a stretched human arm is a stretched robot arm.
"""
from dataclasses import dataclass

import numpy as np

# rows of the landmark array: x right, y down, z away from the camera, in m
NAMES = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip")
ROW = {n: i for i, n in enumerate(NAMES)}
SIDES = ("left", "right")

VISIBLE = 0.5            # MediaPipe's visibility, 0 to 1
FACING = 0.5             # cosine of the largest angle between the chest and the camera
UPPER_M, FORE_M = (0.12, 0.45), (0.10, 0.45)  # believable lengths of upper arm and forearm
MAX_TURN = 15.0          # rad/s, a faster arm is a mistake of the tracker ...
JUMP_S = 0.12            # ... unless it stays there for this long
STRAIGHT = 0.3           # below this sine of the elbow angle, the plane of the arm is increasingly a guess
SIDE_MIN = 0.16          # m, each hand stays this far on its own side of the robot; the hands need 0.3 m between them


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def turn_between(a, b):
    """Smallest rotation matrix that turns unit vector a into unit vector b."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999:
        return np.eye(3)  # opposite: no unique answer, and never needed in small steps
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


class OneEuro:
    """One Euro filter (Casiez et al. 2012): smooth while something is still, quick while it moves."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None

    def reset(self):
        self.x = None

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        alpha = lambda cutoff: 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))
        self.dx = self.dx + alpha(self.d_cutoff) * ((x - self.x) / dt - self.dx)
        self.x = self.x + alpha(self.min_cutoff + self.beta * np.linalg.norm(self.dx)) * (x - self.x)
        self.t = t
        return self.x


def torso_axes(left, up):
    """Columns: the operator's forward, left and up, from two roughly perpendicular directions."""
    left = unit(left)
    forward = unit(np.cross(left, up))
    return np.column_stack([forward, left, np.cross(forward, left)])


@dataclass
class ArmPose:
    upper: np.ndarray  # unit vector shoulder -> elbow in the torso frame (forward, left, up)
    fore: np.ndarray   # unit vector elbow -> wrist
    hinge: np.ndarray  # unit vector of the elbow axis, perpendicular to both


class HumanArms:
    """Landmarks of one frame -> {side: ArmPose}, smoothed. A side is missing while it cannot be trusted."""

    def __init__(self):
        # The torso moves slowly, but its depth is noisy: smooth it a lot. Arms: little smoothing while they move.
        self._left, self._up = OneEuro(0.5, 0.5), OneEuro(0.5, 0.5)
        self._filters = {s: OneEuro(1.5, 1.5) for s in SIDES}
        self._last = {s: None for s in SIDES}     # (directions, time) of the last believed frame, unfiltered
        self._hinge = {s: np.array([0.0, 1.0, 0.0]) for s in SIDES}
        self.problem = {s: "not seen" for s in SIDES}
        self.body = False

    def __call__(self, points, visible, t):
        """points: 8x3, visible: 8, in the order of NAMES; t: time of the picture in s."""
        out, p = {}, np.asarray(points, float)
        seen = np.asarray(visible) > VISIBLE
        left = p[ROW["left_shoulder"]] - p[ROW["right_shoulder"]]
        chest = 0.5 * (p[ROW["left_shoulder"]] + p[ROW["right_shoulder"]])
        up = np.array([0.0, -1.0, 0.0])  # hips hidden, e.g. behind a table: trust the camera to be level
        if seen[ROW["left_hip"]] and seen[ROW["right_hip"]]:
            up = chest - 0.5 * (p[ROW["left_hip"]] + p[ROW["right_hip"]])
        self.body = bool(seen[ROW["left_shoulder"]] and seen[ROW["right_shoulder"]] and np.isfinite(p).all()
                         and -torso_axes(left, unit(up))[2, 0] > FACING)
        if not self.body:
            for s in SIDES:
                self._lose(s, "turn your chest to the camera" if seen[:2].all() else "shoulders not visible")
            return out
        axes = torso_axes(self._left(unit(left), t), self._up(unit(up), t))
        for s in SIDES:
            shoulder, elbow, wrist = (p[ROW[f"{s}_{n}"]] for n in ("shoulder", "elbow", "wrist"))
            upper, fore = elbow - shoulder, wrist - elbow
            if not (seen[ROW[f"{s}_elbow"]] and seen[ROW[f"{s}_wrist"]]):
                self._lose(s, "elbow or wrist not visible")
                continue
            if not (UPPER_M[0] < np.linalg.norm(upper) < UPPER_M[1] and FORE_M[0] < np.linalg.norm(fore) < FORE_M[1]):
                self.problem[s] = "arm length not believable"
                continue
            directions = np.concatenate([axes.T @ unit(upper), axes.T @ unit(fore)])
            if self._last[s] is not None:
                before, since = self._last[s]
                angle = max(np.arccos(np.clip(directions[k] @ before[k], -1, 1)) for k in (slice(0, 3), slice(3, 6)))
                if angle > 0.2 + MAX_TURN * (t - since) and t - since < JUMP_S:
                    self.problem[s] = "jump"
                    continue
                if t - since > JUMP_S:
                    self._filters[s].reset()
            self._last[s] = directions, t
            self.problem[s] = None
            out[s] = self._arm(s, self._filters[s](directions, t))
        return out

    def _lose(self, side, why):
        self.problem[side] = why
        self._last[side] = None
        self._filters[side].reset()

    def _arm(self, side, directions):
        upper, fore = unit(directions[:3]), unit(directions[3:])
        # The elbow axis is perpendicular to the plane of the arm. A nearly straight arm has no clear plane; it then
        # keeps the axis it had, carried along with the forearm.
        hinge = np.cross(fore, upper)
        clear = min(1.0, np.linalg.norm(hinge) / STRAIGHT)
        hinge = clear * unit(hinge) + (1 - clear) * self._hinge[side]
        hinge = hinge - (hinge @ fore) * fore
        if np.linalg.norm(hinge) < 0.1:
            hinge = np.cross([0.0, 0.0, 1.0] if abs(fore[2]) < 0.9 else [1.0, 0.0, 0.0], fore)
        hinge = unit(hinge)
        self._hinge[side] = hinge
        return ArmPose(upper, fore, hinge)


class RobotArms:
    """ArmPose -> hand target (4x4, pelvis frame), with the lengths of the robot's own arms."""

    def __init__(self, model):
        shoulder, elbow, hand = np.moveaxis(model.points(np.zeros(14)), 1, 0)  # upper arm down, forearm forward
        self.shoulder = shoulder.copy()
        self.shoulder[:, 0] = 0.0  # where the shoulder axes nearly meet
        self.to_elbow, self.to_hand = elbow - self.shoulder, hand - elbow

    def points(self, side, arm):
        """Shoulder, elbow and hand target, 3x3, and the direction of the hand."""
        k = SIDES.index(side)
        upper = np.column_stack([np.cross(arm.hinge, -arm.upper), arm.hinge, -arm.upper])
        fore = np.column_stack([arm.fore, arm.hinge, np.cross(arm.fore, arm.hinge)])
        elbow = self.shoulder[k] + upper @ self.to_elbow[k]
        return np.array([self.shoulder[k], elbow, elbow + fore @ self.to_hand[k]]), fore

    def target(self, side, arm):
        points, fore = self.points(side, arm)
        sign = 1 if side == "left" else -1
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = fore, points[2]
        pose[1, 3] = sign * max(SIDE_MIN, sign * pose[1, 3])
        return pose
