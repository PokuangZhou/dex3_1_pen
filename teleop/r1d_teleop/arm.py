"""Streams rt/lowcmd for the arms, waist and head of the R1-A7-D.

Differences from xr_teleoperate's R1_A7_ArmController, all for safety on this robot:
  * only slots 13 and 15-30 are ever enabled. Slot 12 is the lift column here, and xr_teleoperate drives it to zero.
  * nothing moves until start(); the stream begins by holding the measured pose.
  * speed limit, limited lead over the measured pose, and a hold when targets or feedback stop arriving.
  * a move that would bring a hand or forearm to the robot's own body or the floor is slowed down, then refused
    (see clearance.py).
  * motor faults and overheating freeze the arms like lost feedback does.
  * an arm can be locked: it holds the pose it was found in.
  * park() lowers the arms before the stream ends, because raised arms fall when it does.
"""
import threading
import time

import numpy as np

from .constants import ARM_SLOTS, COMMANDED_SLOTS, HEAD_SLOTS, WAIST_SLOT

HZ = 200.0
STALE_S = 0.2           # lowstate older than this: freeze and latch a fault
TARGET_TIMEOUT_S = 0.3  # no new target for this long: hold where we are
MAX_LEAD = 0.3          # rad the command may be ahead of the measured joint; limits the push on contact
WAIST_SPEED, HEAD_SPEED = 0.2, 0.4  # rad/s
PARK_SPEED = 0.4        # rad/s
BRAKE_S = 0.15          # at its present speed, an arm must be this far from where `allows` stops it; else it slows down
BRAKE_PARTS = (0.5, 0.25, 0.1)  # of the wanted speed
RAISED_NM = 2.5         # an arm that needs more torque than this at any joint is not hanging; it would fall

_ARM = np.array([COMMANDED_SLOTS.index(s) for s in ARM_SLOTS])
_OTHER = np.array([COMMANDED_SLOTS.index(s) for s in [WAIST_SLOT, *HEAD_SLOTS]])
_OTHER_SPEED = np.array([WAIST_SPEED, HEAD_SPEED, HEAD_SPEED])


class ArmController:
    def __init__(self, arm_model, write, rest_pose, max_speed=1.0, clock=time.monotonic, allows=None):
        """write(q, tau, mode_machine): send positions and torques, arrays in COMMANDED_SLOTS order.
        allows(q_old, q_new): whether the arms may make this small step; default: always."""
        self.model, self.write, self.clock = arm_model, write, clock
        self.rest_pose = np.asarray(rest_pose, float)
        self.max_speed = float(max_speed)
        self.lock = threading.Lock()
        self.allows = allows or (lambda q_old, q_new: True)
        self.fault = None
        self.blocked = False  # the last step was refused by `allows`, at least for one arm
        self._moving = False
        self.locked = np.zeros(14, bool)  # arm joints that must not move
        self._lower_locked = False
        self.max_gap = 0.0  # longest pause between two commands, for diagnostics
        self._q = self._stamp = self._mode_machine = self._motor_problem = None
        self._setpoint = self._target = self._target_stamp = None
        self._speed, self._pace = self.max_speed, np.inf
        self._expires = True
        self._thread, self._stop = None, threading.Event()

    # feedback --------------------------------------------------------------------------------------------------------
    def on_state(self, q_slots, mode_machine, motor_problem=None):
        q = np.asarray(q_slots, float)[COMMANDED_SLOTS]
        with self.lock:
            self._q, self._mode_machine, self._stamp = q, int(mode_machine), self.clock()
            self._motor_problem = motor_problem

    @property
    def engaged(self):
        return self._setpoint is not None

    @property
    def ready(self):
        with self.lock:
            return self._stamp is not None and self.clock() - self._stamp < STALE_S

    def measured(self):
        with self.lock:
            return self._q[_ARM].copy()

    def raised(self):
        """(left, right): whether the arm would fall without power. Only before engage()."""
        load = np.abs(self.model.gravity(self.measured()))
        return bool(load[:7].max() > RAISED_NM), bool(load[7:].max() > RAISED_NM)

    def off_centre(self):
        """Largest angle in rad of the waist and head joints, which start() brings to zero."""
        with self.lock:
            return float(np.abs(self._setpoint[_OTHER]).max())

    def setpoint(self):
        with self.lock:
            return self._setpoint[_ARM].copy()

    # commands --------------------------------------------------------------------------------------------------------
    def engage(self):
        """Begin streaming, holding the measured pose."""
        if not self.ready:
            raise RuntimeError("no fresh rt/lowstate")
        if self._motor_problem:
            raise RuntimeError(self._motor_problem)
        raised = np.repeat(self.raised(), 7)
        with self.lock:
            self._lower_locked = bool(np.any(self.locked & raised))
            self._setpoint = self._q.copy()
            self._target = self._setpoint.copy()
            self._engaged_mode = self._mode_machine
            self.fault = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="lowcmd")
        self._thread.start()

    def start(self):
        """Allow motion (again). Waist and head go slowly to zero, which the IK assumes. False if feedback is stale."""
        if not self.ready or self._motor_problem or (self.fault or "").startswith("mode_machine"):
            return False
        with self.lock:
            self.fault = None
            self._speed, self._pace, self._expires = self.max_speed, np.inf, True
            self._target = self._setpoint.copy()
            self._target[_OTHER] = 0.0
            self._target_stamp = self.clock()
        return True

    def set_target(self, q_arms, within=0.0):
        """within: s to spread the way over, for an even motion between targets; 0: as fast as allowed."""
        q = np.asarray(q_arms, float)
        if q.shape != (14,) or not np.all(np.isfinite(q)):
            raise ValueError("need 14 finite joint angles")
        with self.lock:
            if self.fault is None and self._expires:
                self._target[_ARM] = np.clip(q, self.model.lower, self.model.upper)
                self._target_stamp = self.clock()
                way = np.where(self.locked, 0.0, self._target[_ARM] - self._setpoint[_ARM])
                self._pace = np.abs(way).max() / within if within > 0 else np.inf

    def hold(self):
        with self.lock:
            self._target = self._setpoint.copy()

    def parked(self, pose):
        """The pose to go to while lowering the arms: a locked arm stays where it is, unless it is raised."""
        return np.where(self.locked & (not self._lower_locked), self.setpoint(), np.asarray(pose, float))

    def park(self, via=(), timeout=20.0):
        """Lower the arms to the hanging rest pose, through the poses `via` if given. True if they got there; gives up
        after 1 s if they are blocked. A locked arm is lowered too if it is raised."""
        if self._lower_locked:
            self.locked = np.zeros(14, bool)
        return all(self._park_at(np.asarray(q, float), timeout) for q in (*via, self.rest_pose))

    def _park_at(self, pose, timeout):
        if self._thread is None or not self._thread.is_alive():
            return False
        pose, fresh = self.parked(pose), self.ready
        with self.lock:
            if fresh:
                self.fault = None  # e.g. a hot motor: still better to lower the arms than to let them drop
            self._speed, self._pace, self._expires = min(PARK_SPEED, self.max_speed), np.inf, False
            self._target = self._setpoint.copy()
            self._target[_ARM] = pose
        end = time.monotonic() + timeout
        free = time.monotonic()
        while time.monotonic() < end and time.monotonic() - free < 1.0 and self._thread.is_alive():
            free = free if self.blocked and not self._moving else time.monotonic()
            if self.ready and np.all(np.abs(self.measured() - pose) < 0.12):
                return True
            time.sleep(0.05)
        return False

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    # stream ----------------------------------------------------------------------------------------------------------
    def step(self, dt):
        """One control step: (positions, torques, mode_machine), or None when streaming has to end."""
        now = self.clock()
        with self.lock:
            if self._mode_machine != self._engaged_mode:
                self.fault = f"mode_machine changed from {self._engaged_mode} to {self._mode_machine}"
                return None
            if now - self._stamp > STALE_S:
                self.fault = "rt/lowstate stopped"
                self._target = self._setpoint.copy()  # frozen; the motors hold the last command
            elif self._motor_problem and self._expires:  # not while lowering the arms
                self.fault = self._motor_problem
                self._target = self._setpoint.copy()
            elif self._expires and self._target_stamp is not None and now - self._target_stamp > TARGET_TIMEOUT_S:
                self._target[_ARM] = self._setpoint[_ARM]
            step = self._target - self._setpoint
            step[_ARM] = np.where(self.locked, 0.0, step[_ARM])
            biggest, most = np.max(np.abs(step[_ARM])), min(self._speed, self._pace) * dt
            if biggest > most:  # scale all arm joints together to keep the path straight
                step[_ARM] *= most / biggest
            step[_OTHER] = np.clip(step[_OTHER], -_OTHER_SPEED * dt, _OTHER_SPEED * dt)
            sp = self._setpoint + step
            if self.fault is None:
                sp = np.clip(sp, self._q - MAX_LEAD, self._q + MAX_LEAD)
            sp[_ARM] = self._braked(self._setpoint[_ARM], sp[_ARM], self._target[_ARM], dt)
            self._moving = not np.array_equal(sp, self._setpoint)
            self._setpoint = sp
            tau = np.zeros(len(COMMANDED_SLOTS))
            tau[_ARM] = self.model.gravity(sp[_ARM])
            return sp.copy(), tau, self._engaged_mode

    def _braked(self, old, new, target, dt):
        """As much of the step as leaves room to stop: an arm that is stopped suddenly swings on for a few cm.

        Slows only the arm that is in the way, if that is enough. Sets `blocked` if an arm cannot move at all."""
        step = new - old
        size = np.abs(step).max()
        self.blocked = False
        if size == 0:
            return new
        ahead = step * max(1.0, min(BRAKE_S / max(dt, 1e-3), np.abs(target - old).max() / size))  # not past the target
        for left, right in ((1, 1), *((a, b) for p in BRAKE_PARTS for a, b in ((p, 1), (1, p), (p, p)))):
            part = np.repeat([left, right], 7)
            if self.allows(old, old + part * step) and self.allows(old, old + part * ahead):
                return old + part * step
        self.blocked = True
        for part in (np.repeat(p, 7) for p in ((0, 1), (1, 0), (0, BRAKE_PARTS[-1]), (BRAKE_PARTS[-1], 0))):
            if self.allows(old, old + part * step) and self.allows(old, old + part * ahead):
                return old + part * step
        return old

    def _loop(self):
        period, last = 1.0 / HZ, time.monotonic()
        next_t = last
        while not self._stop.is_set():
            now = time.monotonic()
            self.max_gap = max(self.max_gap, now - last)
            out = self.step(min(now - last, 0.02))
            last = now
            if out is None:
                return
            self.write(*out)
            next_t = max(next_t + period, time.monotonic() - period)
            time.sleep(max(0.0, next_t - time.monotonic()))
