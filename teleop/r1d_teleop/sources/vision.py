"""The operator's arms, seen by a camera, move the robot's arms: left moves left, right moves right.

Stand 1.5 to 3 m in front of the camera, chest towards it, visible from head to hips. After ENTER there are three seconds
to take up a pose; the robot then moves slowly to it before it follows at full speed. The fingers and wrists are not
followed: the hand stays in line with the forearm.
"""
import time

import numpy as np

from ..command import Command, Source
from ..constants import READY_ARM
from ..ik import pose_error, step_towards
from ..retarget import SIDES, HumanArms, RobotArms

START_S = 3.0          # both arms have to be seen without a break for this long before the robot moves
FRESH_S = 0.2          # an arm not seen for this long stops
GONE_S = 1.0           # nobody seen for this long: arms off, until ENTER
CATCH_UP_SPEED = 0.4   # rad/s, joint speed until the robot has reached the operator's pose, also after a stop
CAUGHT_UP_M = 0.06
RESPONSE_S = 0.07      # time constant with which the joints follow; removes the steps between pictures
ACCEL = 10.0           # rad/s2
SPREAD_S = 0.03        # s over which the arm controller spreads each step; the main loop makes one every 0.025 s
LEAD = 0.1             # rad the joints may be ahead of what the arm controller has reached
POSTURE = 0.5          # 1/s, pull of the free elbow towards the ready pose


class Vision(Source):
    def __init__(self, arm, model, tracker, sides=SIDES, clock=time.monotonic, log=print):
        """tracker: .poses() -> [(time, 8x6 or None)], .error, .show(view), .close(); sides: the arms that may move."""
        self.arm, self.model, self.tracker, self.sides, self.clock, self.log = arm, model, tracker, sides, clock, log
        self.human, self.robot = HumanArms(), RobotArms(model)
        self.ready = np.array(READY_ARM["left"] + READY_ARM["right"])
        self.poses, self.seen = {}, {s: -np.inf for s in SIDES}  # last believed pose of each arm, and its time
        self.body_seen = -np.inf
        self.delay = 0.0  # s from picture to use, for display
        self.start()

    def start(self):
        self.q = self.arm.setpoint() if self.arm.engaged else None
        self.v, self.following, self._t = np.zeros(14), False, self.clock()
        self._steady_since, self._said = None, None
        self.caught_up = {s: False for s in SIDES}

    # what the camera says ---------------------------------------------------------------------------------------------
    def _look(self, now):
        for t, rows in self.tracker.poses():
            self.delay += 0.1 * (now - t - self.delay)
            if rows is None:
                self.human.body, self.human.problem = False, {s: "nobody in the picture" for s in SIDES}
                continue
            found = self.human(rows[:, :3], rows[:, 3], t)
            if self.human.body:
                self.body_seen = t
            for side, pose in found.items():
                self.poses[side], self.seen[side] = pose, t

    def _fresh(self, side, now):
        return now - self.seen[side] < FRESH_S

    # motion -----------------------------------------------------------------------------------------------------------
    def read(self) -> Command:
        now = self.clock()
        dt, self._t = min(now - self._t, 0.05), now
        self._look(now)
        if self.tracker.error:
            self._show("off", f"CAMERA FAILED: {self.tracker.error}")
            return Command(pause=f"camera: {self.tracker.error}")
        fresh = {s: self._fresh(s, now) for s in self.sides}
        if not self.following:
            return self._count_down(all(fresh.values()), now)
        if now - self.body_seen > GONE_S:
            self._show("off", "OFF: nobody in view")
            return Command(pause="the camera does not see the operator any more, ENTER to go on")
        if dt > 0:
            reached = self.arm.setpoint()
            self.q = reached + np.clip(self.q - reached, -LEAD, LEAD)
            wanted = np.zeros(14)
            for side in self.sides:
                i = slice(0, 7) if side == "left" else slice(7, 14)
                if fresh[side]:
                    wanted[i] = self._velocity(side, i, dt)
                else:
                    self.caught_up[side] = False  # stopped: come back slowly
            self.v = self.v + np.clip(wanted - self.v, -ACCEL * dt, ACCEL * dt)
            self.q = np.clip(self.q + self.v * dt, np.minimum(self.model.lower, self.q),
                             np.maximum(self.model.upper, self.q))
        slow = [s for s in self.sides if fresh[s] and not self.caught_up[s]]
        lost = [s for s in self.sides if not fresh[s]]
        self._show("on", "ON" + (f": {' and '.join(lost)} arm holds" if lost else ": catching up slowly" if slow else ""))
        return Command(arms=self.q.copy(), within=SPREAD_S)

    def _velocity(self, side, i, dt):
        """Joint velocity of one arm towards the operator's pose."""
        k, part = SIDES.index(side), min(1.0, dt / RESPONSE_S)
        error = pose_error(self.robot.target(side, self.poses[side]), self.model.forward(self.q)[k])
        elbow_error = self.robot.points(side, self.poses[side])[0][1] - self.model.points(self.q)[k, 1]
        if np.linalg.norm(error[:3]) < CAUGHT_UP_M:
            self.caught_up[side] = True
        speed = self.arm.max_speed if self.caught_up[side] else min(CATCH_UP_SPEED, self.arm.max_speed)
        step = step_towards(self.model, self.q, side, part * error, speed * dt,
                            POSTURE * dt * (self.ready[i] - self.q[i]), part * elbow_error)
        return (step - self.q[i]) / dt

    def _count_down(self, seen, now):
        if not seen:
            self._steady_since = None
        elif self._steady_since is None:
            self._steady_since = now
        left = START_S if self._steady_since is None else START_S - (now - self._steady_since)
        if left <= 0:
            self.following = True
            self.log("following the operator")
        status = f"STARTS IN {left:.0f} s, hold a pose" if seen else "WAITING to see you"
        if seen != self._said:
            self._said = seen
            self.log("operator seen, starting in 3 s" if seen else "waiting for the camera to see both arms and the chest"
                     if len(self.sides) == 2 else f"waiting for the camera to see the {self.sides[0]} arm and the chest")
        self._show("wait", status)
        return Command(arms=self.q.copy())

    def idle(self):
        self._look(self.clock())
        self._show("off", f"CAMERA FAILED: {self.tracker.error}" if self.tracker.error else "OFF: ENTER switches the arms on")

    # window -----------------------------------------------------------------------------------------------------------
    def _show(self, mode, status):
        now = self.clock()
        q = self.arm.setpoint() if self.arm.engaged else self.arm.measured()
        target = [self.robot.points(s, self.poses[s])[0] if self._fresh(s, now) else None for s in SIDES]
        lines = [f"{s} arm: {self.human.problem[s]}" for s in self.sides if self.human.problem[s]]
        if self.arm.blocked:
            lines.append("held back: too close to the robot itself")
        self.tracker.show({"mode": mode, "status": status, "lines": lines, "robot": list(self.model.points(q)),
                           "target": target, "delay": self.delay})

    def close(self):
        self.tracker.close()
