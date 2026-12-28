"""A slow scripted motion, to try the whole chain in the simulator without a headset. Refused on the real robot."""
import time

import numpy as np

from ..command import Command, Source
from ..constants import READY_ARM

CLOSED = {"left": np.array([0, 0.4, 0.9, -1.0, -1.1, -1.0, -1.1]), "right": np.array([0, -0.4, -0.9, 1.0, 1.1, 1.0, 1.1])}


class Demo(Source):
    def __init__(self, arm_model, period=6.0, radius=0.06, clock=time.monotonic):
        self.start_poses = arm_model.forward(READY_ARM["left"] + READY_ARM["right"])
        self.period, self.radius, self.clock = period, radius, clock
        self.start()

    def start(self):
        self.t0 = None

    def read(self) -> Command:
        self.t0 = self.t0 if self.t0 is not None else self.clock()
        a = 2 * np.pi * (self.clock() - self.t0) / self.period
        offset = self.radius * np.array([0.0, np.sin(a), 1 - np.cos(a)])
        poses = [p.copy() for p in self.start_poses]
        for p in poses:
            p[:3, 3] += offset
        grip = 0.5 - 0.5 * np.cos(a)
        return Command(poses[0], poses[1], CLOSED["left"] * grip, CLOSED["right"] * grip)
