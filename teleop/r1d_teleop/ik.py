"""Inverse kinematics and gravity torques for the two arms of the R1-A7-D.

Same cost as xr_teleoperate's R1_A7_ArmIK (Apache-2.0, Unitree), but on the R1-A7-D model: the forearm and wrist
lengths differ from r1_a7.urdf and the wrist pitch range is +-0.52 rad instead of +-1.61.
"""
import casadi
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin
from scipy.optimize import lsq_linear

from .constants import ARM_JOINTS, GRAVITY_TORQUE_MAX, UPPER_URDF

EE_OFFSET = np.array([0.05, 0.0, 0.0])  # target point in the wrist yaw link, as in xr_teleoperate
LIMIT_MARGIN = 0.02  # rad
ANGLE_WEIGHT = 0.1   # step_towards: 1 rad of direction error counts as much as this many m
DAMPING = 0.01       # step_towards: joint motion penalty
ELBOW_WEIGHT = 0.3   # step_towards: a wrong elbow counts this much, compared with the hand


class ArmModel:
    """The 14 arm joints (left 7, right 7) with waist, head and fingers fixed at zero."""

    def __init__(self, urdf=UPPER_URDF):
        full = pin.buildModelFromUrdf(urdf)
        lock = [i for i, n in enumerate(full.names) if i > 0 and n not in ARM_JOINTS]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        assert list(self.model.names)[1:] == ARM_JOINTS, list(self.model.names)
        for side, name in (("left", "L_ee"), ("right", "R_ee")):
            joint = self.model.getJointId(f"{side}_wrist_yaw_joint")
            self.model.addFrame(pin.Frame(name, joint, pin.SE3(np.eye(3), EE_OFFSET), pin.FrameType.OP_FRAME))
        self.ee = [self.model.getFrameId("L_ee"), self.model.getFrameId("R_ee")]
        self.elbow = [self.model.getFrameId("left_elbow_joint"), self.model.getFrameId("right_elbow_joint")]
        self.lower = self.model.lowerPositionLimit + LIMIT_MARGIN
        self.upper = self.model.upperPositionLimit - LIMIT_MARGIN
        self.tau_max = np.array(GRAVITY_TORQUE_MAX * 2)
        self._data = self.model.createData()

    def forward(self, q):
        """4x4 poses of the left and right wrist targets at joint angles q."""
        data = self.model.createData()
        pin.framesForwardKinematics(self.model, data, np.asarray(q, float))
        return [data.oMf[i].homogeneous.copy() for i in self.ee]

    def points(self, q):
        """Shoulder, elbow and wrist target of the left and right arm, 2x3x3."""
        data = self.model.createData()
        pin.framesForwardKinematics(self.model, data, np.asarray(q, float))
        joint = lambda name: data.oMi[self.model.getJointId(name)].translation
        return np.array([[joint(f"{s}_shoulder_roll_joint"), joint(f"{s}_elbow_joint"), data.oMf[ee].translation]
                         for s, ee in zip(("left", "right"), self.ee)])

    def jacobian(self, q, side, elbow=False):
        """6x7: velocity of the hand (or elbow; moving, then turning, robot axes) per joint velocity of that arm."""
        i = 0 if side == "left" else 1
        full = pin.computeFrameJacobian(self.model, self.model.createData(), np.asarray(q, float),
                                        (self.elbow if elbow else self.ee)[i],
                                        pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return full[:, 7 * i:7 * i + 7]

    def gravity(self, q):
        """Torque that holds the arms still at q, capped."""
        tau = pin.computeGeneralizedGravity(self.model, self._data, np.asarray(q, float))
        return np.clip(tau, -self.tau_max, self.tau_max)


def pose_error(target, pose):
    """What is missing from pose to target: 3 m along and 3 rad about the robot's axes."""
    return np.concatenate([target[:3, 3] - pose[:3, 3], pin.log3(target[:3, :3] @ pose[:3, :3].T)])


def step_towards(arm, q, side, error, most, pull, elbow_error=None):
    """New angles of one arm: the smallest joint step that removes the pose error of its hand.

    Stays within the joint limits, and no joint moves more than `most` rad. pull: 7 small joint steps that the free elbow
    should make as far as the hand does not mind. elbow_error: 3 m from the elbow to where it should be, if that matters.
    """
    i = slice(0, 7) if side == "left" else slice(7, 14)
    weight = np.array([1.0] * 3 + [ANGLE_WEIGHT] * 3)
    a = np.vstack([weight[:, None] * arm.jacobian(q, side), DAMPING * np.eye(7)])
    b = np.concatenate([weight * error, DAMPING * pull])
    if elbow_error is not None:
        a = np.vstack([a, ELBOW_WEIGHT * arm.jacobian(q, side, elbow=True)[:3]])
        b = np.concatenate([b, ELBOW_WEIGHT * np.asarray(elbow_error)])
    low = np.clip(arm.lower[i] - q[i], -most, 0) - 1e-9
    high = np.clip(arm.upper[i] - q[i], 0, most) + 1e-9
    return q[i] + lsq_linear(a, b, (low, high)).x


class ArmIK:
    def __init__(self, arm: ArmModel):
        self.arm = arm
        cmodel = cpin.Model(arm.model)
        cdata = cmodel.createData()
        q = casadi.SX.sym("q", cmodel.nq, 1)
        tf = [casadi.SX.sym("tl", 4, 4), casadi.SX.sym("tr", 4, 4)]
        cpin.framesForwardKinematics(cmodel, cdata, q)
        pos = casadi.vertcat(*[cdata.oMf[f].translation - t[:3, 3] for f, t in zip(arm.ee, tf)])
        rot = casadi.vertcat(*[cpin.log3(cdata.oMf[f].rotation @ t[:3, :3].T) for f, t in zip(arm.ee, tf)])
        error = casadi.Function("error", [q, *tf], [pos, rot])

        self.opti = casadi.Opti()
        self.q = self.opti.variable(cmodel.nq)
        self.q_last = self.opti.parameter(cmodel.nq)
        self.tf = [self.opti.parameter(4, 4), self.opti.parameter(4, 4)]
        p, r = error(self.q, *self.tf)
        self.opti.subject_to(self.opti.bounded(arm.lower, self.q, arm.upper))
        self.opti.minimize(50 * casadi.sumsqr(p) + casadi.sumsqr(r) + 0.02 * casadi.sumsqr(self.q)
                           + 0.1 * casadi.sumsqr(self.q - self.q_last))
        self.opti.solver("ipopt", {
            "expand": True, "detect_simple_bounds": True, "calc_lam_p": False, "print_time": False,
            "ipopt.sb": "yes", "ipopt.print_level": 0, "ipopt.max_iter": 30, "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 5e-4, "ipopt.acceptable_iter": 5, "ipopt.warm_start_init_point": "yes"})

    def solve(self, left_wrist, right_wrist, q_last):
        """Joint angles for both wrist poses, or None if the solver failed (then keep the last target)."""
        q_last = np.clip(q_last, self.arm.lower, self.arm.upper)
        self.opti.set_initial(self.q, q_last)
        self.opti.set_value(self.q_last, q_last)
        self.opti.set_value(self.tf[0], left_wrist)
        self.opti.set_value(self.tf[1], right_wrist)
        try:
            q = np.asarray(self.opti.solve().value(self.q), float)
        except RuntimeError:
            return None
        return np.clip(q, self.arm.lower, self.arm.upper) if np.all(np.isfinite(q)) else None
