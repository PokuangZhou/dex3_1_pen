"""Keeps the forearms and hands off the robot itself (base, lift column, torso, head, the other arm) and the floor.

With the lift low, hanging arms reach the base: the arms must not be lowered then, and the lift must not go down while
they hang. Forearm and hand are covered with spheres (fingers stretched out); everything else is boxes. It does NOT
know about the upper arms, the table, people or anything else in the room.
"""
import numpy as np
import pinocchio as pin

PELVIS = np.array([0.0592, 0.0, 0.315])  # above the floor with the lift at 0; the base centre is the origin
BOXES = np.array([[[-0.305, -0.245, 0.0], [0.23, 0.245, 0.172]],   # base with its wheels
                  [[-0.165, -0.077, 0.0], [-0.055, 0.077, 1.75]]])  # lift column
# in the pelvis frame, waist and head at zero
BODY = np.array([[[-0.15, -0.075, -0.065], [0.067, 0.075, 0.05]],    # lift bracket and waist
                 [[-0.1, -0.1, 0.05], [0.072, 0.1, 0.26]],           # torso
                 [[-0.07, -0.065, 0.225], [0.087, 0.065, 0.44]]])    # neck and head
# (joint, point in that joint's frame for the left arm, radius); y is mirrored for the right arm
SPHERES = [("elbow", (0.0, -0.03, -0.005), 0.055), ("elbow", (0.06, -0.03, -0.01), 0.05),
           ("wrist_roll", (0.0, 0.0, 0.0), 0.045), ("wrist_roll", (0.055, 0.0, 0.0), 0.045),
           ("wrist_yaw", (0.0, 0.0, 0.015), 0.05), ("wrist_yaw", (0.05, 0.0, 0.02), 0.05),
           ("wrist_yaw", (0.10, 0.0, 0.02), 0.05), ("wrist_yaw", (0.15, 0.0, 0.02), 0.05),
           ("wrist_yaw", (0.20, 0.0, 0.02), 0.05), ("wrist_yaw", (0.07, -0.06, 0.02), 0.03),
           ("wrist_yaw", (0.07, -0.11, 0.02), 0.03)]
N = len(SPHERES)
ELBOW_SIDE = 0.012  # m, how much thinner the elbow is towards the torso than its spheres
MARGIN = 0.03       # m, to the base, column, floor and other arm
BODY_MARGIN = 0.015  # m, to the torso and head; the elbows hang close to them
MARGINS = np.array([MARGIN, MARGIN, BODY_MARGIN, BODY_MARGIN, MARGIN])


def _to_boxes(p, boxes):
    """Signed distance of each point to the nearest box."""
    out = np.maximum(boxes[:, None, 0] - p, p - boxes[:, None, 1])  # boxes x points x 3
    return (np.linalg.norm(np.maximum(out, 0), axis=2) + np.minimum(out.max(axis=2), 0)).min(axis=0)


class Clearance:
    def __init__(self, arm_model):
        self.model, self.data = arm_model.model, arm_model.model.createData()
        joints, points, radii, thinner = [], [], [], []
        for side, s in (("left", 1), ("right", -1)):
            for joint, (x, y, z), r in SPHERES:
                joints.append(self.model.getJointId(f"{side}_{joint}_joint"))
                points.append((x, s * y, z))
                radii.append(r)
                thinner.append(ELBOW_SIDE if joint == "elbow" else 0.0)
        self.joints, self.points, self.radii = joints, np.array(points), np.array(radii)
        self.body_radii = self.radii - thinner

    def gaps(self, q, lift):
        """Gaps in m: left and right arm to base, column or floor; left and right arm to torso or head; arm to arm."""
        pin.forwardKinematics(self.model, self.data, np.asarray(q, float))
        p = np.array([self.data.oMi[j].act(v) for j, v in zip(self.joints, self.points)])
        room = p + PELVIS + (0, 0, lift)
        low = np.minimum(_to_boxes(room, BOXES), room[:, 2]) - self.radii
        body = _to_boxes(p, BODY) - self.body_radii
        between = np.linalg.norm(p[:N, None] - p[None, N:], axis=2) - self.radii[:N, None] - self.radii[None, N:]
        return np.array([low[:N].min(), low[N:].min(), body[:N].min(), body[N:].min(), between.min()])

    def distance(self, q, lift):
        """Smallest gap in m between forearms or hands and the base, column or floor. Negative: overlapping."""
        return float(self.gaps(q, lift)[:2].min())

    def allows(self, q_old, lift_old, q_new, lift_new):
        """A move is fine if every gap keeps its margin, or, where one is already too small, does not shrink."""
        new = self.gaps(q_new, lift_new)
        return bool(np.all(new >= MARGINS) or
                    np.all((new >= MARGINS) | (new >= self.gaps(q_old, lift_old) - 1e-9)))

    def clear_path(self, q_from, q_to, lift, step=0.02):
        """Whether the arms can go straight (in joint space) from one pose to the other."""
        q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
        path = np.linspace(q_from, q_to, int(np.ceil(np.abs(q_to - q_from).max() / step)) + 1)
        return all(self.allows(a, lift, b, lift) for a, b in zip(path, path[1:]))

    def lowest_lift(self, q, top=0.84):
        """Lowest lift height at which arms at q have the full margin, and keep it all the way up. None if there is none."""
        best = None
        for lift in np.arange(top, -0.005, -0.01):
            if self.distance(q, lift) < MARGIN:
                break
            best = float(max(lift, 0.0))
        return best
