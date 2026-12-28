"""3Dconnexion SpaceMouse, read directly from Linux (/dev/hidraw*), without a driver.

Push, lift or turn the cap and the hand follows, all axes at once. The first two buttons select the left / right hand.
"""
import glob
import os
import select
import struct
import threading
import time

import numpy as np

FULL = 350.0       # reading at full deflection
DEADZONE = 0.08    # part of full deflection that is ignored
TIMEOUT_S = 0.3    # a deflected cap reports all the time; silence means that something is wrong
MULTI_AXIS = b"\x05\x01\x09\x08"  # HID "generic desktop, multi-axis controller"

HELP = """no access to the SpaceMouse. Allow it once, then plug it in again:
    sudo cp tools/70-spacemouse.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules"""


def find():
    """Path of the first SpaceMouse, or None."""
    for path in sorted(glob.glob("/sys/class/hidraw/hidraw*")):
        try:
            with open(f"{path}/device/report_descriptor", "rb") as f:
                if MULTI_AXIS in f.read():
                    return "/dev/" + os.path.basename(path)
        except OSError:
            pass
    return None


def to_robot(raw):
    """Device axes (right, towards the operator, down) -> robot axes (forward, left, up); the same for turning."""
    x, y, z = raw
    return [-y, -x, -z]


class SpaceMouse:
    def __init__(self, select_hand, fd=None, clock=time.monotonic):
        """select_hand("1" or "2") is called when a button is pressed."""
        if fd is None:
            path = find()
            if path is None:
                raise RuntimeError("no SpaceMouse found: is it plugged in?")
            try:
                fd = os.open(path, os.O_RDONLY)
            except PermissionError:
                raise RuntimeError(HELP) from None
        self.fd, self.select_hand, self.clock = fd, select_hand, clock
        self._axes, self._stamp, self._buttons = np.zeros(6), -np.inf, 0
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="spacemouse")
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            if select.select([self.fd], [], [], 0.1)[0]:
                try:
                    data = os.read(self.fd, 64)
                except OSError:
                    data = b""
                if not data:
                    print("SpaceMouse disconnected\r")
                    with self._lock:
                        self._axes[:] = 0
                    return
                self.report(data)

    def report(self, data):
        """Report 1: moving, on some models followed by turning; report 2: turning; report 3: buttons."""
        if data[0] in (1, 2) and len(data) >= 7:
            values = struct.unpack_from("<6h" if data[0] == 1 and len(data) >= 13 else "<3h", data, 1)
            with self._lock:
                first = 3 * (data[0] - 1)
                for k in range(0, len(values), 3):
                    self._axes[first + k:first + k + 3] = to_robot(values[k:k + 3])
                self._stamp = self.clock()
        elif data[0] == 3 and len(data) >= 2:
            pressed, self._buttons = data[1] & ~self._buttons, data[1]
            for bit, key in ((1, "1"), (2, "2")):
                if pressed & bit:
                    self.select_hand(key)

    def twist(self):
        with self._lock:
            if self.clock() - self._stamp > TIMEOUT_S:
                return np.zeros(6)
            v = np.clip(self._axes / FULL, -1, 1)
        return np.sign(v) * np.maximum(np.abs(v) - DEADZONE, 0) / (1 - DEADZONE)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=0.5)
        os.close(self.fd)
