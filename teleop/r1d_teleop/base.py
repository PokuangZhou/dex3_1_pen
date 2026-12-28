"""Wheels and lift of the R1-A7-D over rt/cmd_vel.

Follows Unitree's R1DRobot (unitree_robotskills, Apache-2.0): normalized commands, a feedback guard that latches, and
a command timeout. The lift is added here, with its limit switches respected.
"""
import math
import threading
import time

from .command import BaseCommand
from .constants import (ALARM_LOWER, ALARM_NOT_HOMED, ALARM_SOURCE, ALARM_STALL, ALARM_UPPER, BASE_MPS_FULL,
                        BASE_RPS_FULL, LIFT_MPS_FULL, TURN_SIGN)

HZ = 50.0
FEEDBACK_TIMEOUT_S = 0.3
COMMAND_TIMEOUT_S = 0.25
MAX_VX, MAX_WZ, MAX_LIFT = 0.3, 0.5, 0.04  # m/s, rad/s, m/s: hard caps whatever the input device asks
ACCEL_X, ACCEL_W = 0.35, 1.2               # speeding up; braking is 3 times as fast


def _clamp(v, limit):
    return max(-limit, min(limit, v))


def _ramp(now, goal, accel, dt):
    braking = abs(goal) < abs(now) or goal * now < 0
    return now + _clamp(goal - now, accel * dt * (3.0 if braking else 1.0))


class BaseController:
    def __init__(self, write, turn_sign=TURN_SIGN, clock=time.monotonic, may_lower=None):
        """write(forward, lift, turn), each normalized to [-1, 1]. may_lower(height): whether the lift may go down."""
        self.write, self.turn_sign, self.clock = write, turn_sign, clock
        self.lock = threading.Lock()
        self.may_lower = may_lower or (lambda height: True)
        self.fault = None
        self.lift_blocked = False  # lowering was asked for and refused by may_lower
        self._feedback, self._stamps = {}, {}
        self._command, self._command_stamp = BaseCommand(), -math.inf
        self._vx = self._wz = 0.0
        self._thread, self._stop = None, threading.Event()

    # feedback --------------------------------------------------------------------------------------------------------
    def _put(self, key, value):
        with self.lock:
            self._feedback[key], self._stamps[key] = value, self.clock()

    def on_velocity(self, x, lift, turn):
        self._put("velocity", (x, lift, turn))

    def on_height(self, mm):
        self._put("height", mm / 1000.0)

    def on_alarm(self, source, bits):
        self._put("alarm", (int(source), int(bits)))

    def problem(self):
        """Why the base must not move, or None."""
        now = self.clock()
        with self.lock:
            stale = [k for k in ("velocity", "height", "alarm")
                     if now - self._stamps.get(k, -math.inf) > FEEDBACK_TIMEOUT_S]
            if stale:
                return "no feedback: " + ", ".join(stale)
            source, bits = self._feedback["alarm"]
        if source != ALARM_SOURCE:
            return f"unexpected alarm source {source}"
        return "motor stall" if bits & ALARM_STALL else None

    def height(self):
        """Lift height in m, or None if unknown (no feedback, or the lift has not been homed)."""
        with self.lock:
            if "height" not in self._feedback or self._feedback.get("alarm", (0, ALARM_NOT_HOMED))[1] & ALARM_NOT_HOMED:
                return None
            return self._feedback["height"]

    # commands --------------------------------------------------------------------------------------------------------
    def command(self, cmd: BaseCommand):
        if not all(math.isfinite(v) for v in (cmd.vx, cmd.wz, cmd.lift)):
            raise ValueError("non-finite base command")
        with self.lock:
            self._command = BaseCommand(_clamp(cmd.vx, MAX_VX), _clamp(cmd.wz, MAX_WZ), _clamp(cmd.lift, MAX_LIFT))
            self._command_stamp = self.clock()

    def step(self, dt):
        """One control step: normalized (forward, lift, turn)."""
        problem = self.problem()
        with self.lock:
            cmd = self._command
            if self.clock() - self._command_stamp > COMMAND_TIMEOUT_S:
                cmd = BaseCommand()
            moving = cmd != BaseCommand()
            if problem and (moving or self._vx or self._wz):
                self.fault = problem
            elif self.fault and not problem and not moving:
                self.fault = None  # healthy again and the operator let go: motion may resume
            if problem or self.fault:
                self._vx = self._wz = 0.0
                return 0.0, 0.0, 0.0
            self._vx = _ramp(self._vx, cmd.vx, ACCEL_X, dt)
            self._wz = _ramp(self._wz, cmd.wz, ACCEL_W, dt)
            bits = self._feedback["alarm"][1]
            lift = cmd.lift
            if bits & ALARM_NOT_HOMED or (lift < 0 and bits & ALARM_LOWER) or (lift > 0 and bits & ALARM_UPPER):
                lift = 0.0
            self.lift_blocked = lift < 0 and not self.may_lower(self._feedback["height"])
            if self.lift_blocked:
                lift = 0.0
            return (_clamp(self._vx / BASE_MPS_FULL, 1.0), _clamp(lift / LIFT_MPS_FULL, 1.0),
                    _clamp(self.turn_sign * self._wz / BASE_RPS_FULL, 1.0))

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="cmd_vel")
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            self.write(*self.step(1.0 / HZ))
            time.sleep(1.0 / HZ)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        for _ in range(5):
            self.write(0.0, 0.0, 0.0)
            time.sleep(0.01)
