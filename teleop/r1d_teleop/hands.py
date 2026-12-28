"""Dex3-1 hands over rt/dex3/{left,right}/cmd. Takes joint angles, so any input device can drive the fingers."""
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

from .constants import FULL_URDF, HAND_JOINTS

HZ = 100.0
STALE_S = 0.3
MAX_SPEED = 5.0  # rad/s


def joint_limits(urdf=FULL_URDF):
    limits = {j.get("name"): j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    return {s: np.array([[float(limits[n].get("lower")), float(limits[n].get("upper"))] for n in names]).T
            for s, names in HAND_JOINTS.items()}


class HandController:
    """One hand. Says nothing until the hand reports its state, then starts from the measured pose."""

    def __init__(self, side, write, clock=time.monotonic):
        self.side, self.write, self.clock = side, write, clock
        self.lower, self.upper = joint_limits()[side]
        self.lock = threading.Lock()
        self._q = self._target = self._setpoint = None
        self._stamp = -np.inf
        self._thread, self._stop = None, threading.Event()

    def on_state(self, q):
        with self.lock:
            self._q, self._stamp = np.asarray(q, float), self.clock()

    @property
    def ready(self):
        return self.clock() - self._stamp < STALE_S

    def measured(self):
        with self.lock:
            return None if self._q is None else self._q.copy()

    def set_target(self, q):
        q = np.asarray(q, float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("need 7 finite joint angles")
        with self.lock:
            self._target = np.clip(q, self.lower, self.upper)

    def hold(self):
        with self.lock:
            self._target = None if self._setpoint is None else self._setpoint.copy()

    def step(self, dt):
        """Next joint command, or None while there is nothing to say."""
        with self.lock:
            if self.clock() - self._stamp > STALE_S:
                self._setpoint = self._target = None  # start again from the measured pose when it comes back
                return None
            if self._target is None:
                return self._setpoint
            if self._setpoint is None:
                self._setpoint = self._q.copy()
            self._setpoint = self._setpoint + np.clip(self._target - self._setpoint, -MAX_SPEED * dt, MAX_SPEED * dt)
            return self._setpoint.copy()

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"dex3_{self.side}")
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            q = self.step(1.0 / HZ)
            if q is not None:
                self.write(q)
            time.sleep(1.0 / HZ)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
