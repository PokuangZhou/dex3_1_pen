"""Moves one hand at a time, at the speed the keyboard or SpaceMouse asks for: along and about the robot's own axes.

x is forward, y left, z up. Turning keeps the hand where it is. Moving keeps its direction until the wrist runs out of
range, then the hand tilts. At the end of its reach the hand stops instead of sliding sideways.
"""
import time

import numpy as np
import pinocchio as pin

from ..command import Command, Source
from ..constants import READY_ARM
from ..ik import pose_error, step_towards

ACCEL = np.array([0.5] * 3 + [2.5] * 3)  # m/s2, rad/s2; braking is 3 times as fast
MAX_SPEED, MAX_TURN = 0.25, 1.0          # m/s, rad/s: hard caps
READY_SPEED = 0.5                        # rad/s, joint speed towards the ready pose
LEAD = 0.1                               # rad the joints may be ahead of what the arm controller has reached
LEASH, LEASH_TURN = 0.01, 0.1            # m, rad the wanted hand pose may be ahead of what the joints can do
SETTLED, SETTLED_TURN = 0.002, 0.02      # m, rad: a larger rest at the end of a motion is given up, not made up later
POSTURE = 0.5                            # 1/s, pull of the free elbow towards the ready pose


class Jog(Source):
    def __init__(self, arm, model, keys, mouse=None, speed=0.1, turn=0.4, clock=time.monotonic, log=print):
        """keys.jog() -> (side, 6 numbers in [-1, 1], ready pose wanted); mouse.twist() -> 6 numbers in [-1, 1]."""
        self.arm, self.model, self.keys, self.mouse, self.clock, self.log = arm, model, keys, mouse, clock, log
        self.scale = np.array([min(speed, MAX_SPEED)] * 3 + [min(turn, MAX_TURN)] * 3)
        self.ready = np.array(READY_ARM["left"] + READY_ARM["right"])
        self.side = "left"
        self.start()

    def start(self):
        """Forget everything planned; go on from where the arms are."""
        self.q = self.arm.setpoint() if self.arm.engaged else None
        self.v, self.target, self._t = np.zeros(6), None, self.clock()
        self.released = False  # a SpaceMouse that is pushed while the arms are switched on must be let go first

    def read(self) -> Command:
        now = self.clock()
        dt, self._t = min(now - self._t, 0.05), now
        side, twist, to_ready = self.keys.jog()
        if self.mouse:
            twist = np.clip(twist + self.mouse.twist(), -1, 1)
        self.released = self.released or not np.any(twist)
        if not self.released:
            twist = np.zeros(6)
        if side != self.side:
            self.side, self.v, self.target = side, np.zeros(6), None
            self.log(f"moving the {side.upper()} hand")
        if dt <= 0:
            return Command(arms=self.q.copy())

        reached = self.arm.setpoint()
        self.q = reached + np.clip(self.q - reached, -LEAD, LEAD)
        goal = twist * self.scale
        braking = (np.abs(goal) < np.abs(self.v)) | (goal * self.v < 0)
        self.v = self.v + np.clip(goal - self.v, -ACCEL * dt * (1 + 2 * braking), ACCEL * dt * (1 + 2 * braking))
        i = slice(0, 7) if side == "left" else slice(7, 14)
        if to_ready:
            self.v, self.target = np.zeros(6), None
            way = self.ready[i] - self.q[i]
            self.q[i] += way * min(1.0, min(READY_SPEED, self.arm.max_speed) * dt / max(np.abs(way).max(), 1e-9))
        elif np.any(self.v):
            self._move(i, dt)
        elif self.arm.blocked:  # let go in front of an obstacle: stop leaning towards it
            self.q, self.target = reached, None
        elif self.target is not None:
            _, error = self._error(i)
            if np.linalg.norm(error[:3]) > SETTLED or np.linalg.norm(error[3:]) > SETTLED_TURN:
                self.target = None
        return Command(arms=self.q.copy())

    def _error(self, i):
        pose = self.model.forward(self.q)[0 if i.start == 0 else 1]
        if self.target is None:
            self.target = pose.copy()
        return pose, pose_error(self.target, pose)

    def _move(self, i, dt):
        self._error(i)
        self.target[:3, 3] += self.v[:3] * dt
        self.target[:3, :3] = pin.exp3(self.v[3:] * dt) @ self.target[:3, :3]
        _, error = self._error(i)
        self.q[i] = step_towards(self.model, self.q, "left" if i.start == 0 else "right", error,
                                 self.arm.max_speed * dt, POSTURE * dt * (self.ready[i] - self.q[i]))

        # Do not let the target run away when the arm cannot follow. It is pulled back only along the wanted motion: off
        # that line the target stays put, which keeps the hand from sliding away sideways.
        pose, error = self._error(i)
        turned, speed = np.linalg.norm(error[3:]), np.linalg.norm(self.v[:3])
        if speed > 0:
            way = self.v[:3] / speed
            self.target[:3, 3] -= way * max(0.0, error[:3] @ way - LEASH)
        self.target[:3, :3] = pin.exp3(error[3:] * min(1.0, LEASH_TURN / max(turned, 1e-9))) @ pose[:3, :3]

    def close(self):
        if self.mouse:
            self.mouse.close()
