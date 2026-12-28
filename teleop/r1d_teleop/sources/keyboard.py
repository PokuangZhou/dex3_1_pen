"""Hold a key to move, let go to stop; a short tap is a small nudge.

    ENTER   arms on / pause           SPACE   stop everything and hold
    1 / 2   use the left / right hand Q       pause; Q again lowers the arms and quits

    W / S   hand forward / back       I / K   tip the fingers up / down
    A / D   hand left / right         J / L   turn the hand left / right
    R / F   hand up / down            U / O   roll the hand left / right
    H       (hold) go to the ready pose, forearm forward

    With --base:   arrow keys drive and turn,   PAGE UP / PAGE DOWN move the lift

Only this terminal is listened to, so typing in another window never moves the robot. A terminal repeats only the last
key held, so one motion at a time; holding a key gives a nudge first and continues after the keyboard's repeat delay.
"""
import os
import re
import select
import sys
import termios
import threading
import time
import tty

import numpy as np

from ..command import BaseCommand, Command

HOLD_S = 0.12  # a key counts as held this long after its last (repeated) character
EVENTS = {"\n": "toggle", "\r": "toggle", " ": "stop", "q": "quit", "\x03": "quit"}
SIDES = {"1": "left", "2": "right"}
# key -> axis (forward, left, up, then turning about each of them) and sign
HAND = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "r": (2, 1), "f": (2, -1),
        "o": (3, 1), "u": (3, -1), "k": (4, 1), "i": (4, -1), "j": (5, 1), "l": (5, -1)}
READY = "h"
# One key press: a plain character, or an escape sequence such as an arrow key. Sequences must never be taken apart,
# or the "A" that ends "arrow up" would move the hand.
KEY = re.compile(r"\x1b\[[0-9;]*[^0-9;]|\x1bO.|\x1b[^\[O]|[^\x1b]", re.S)
NAMED = {"\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left", "\x1bOA": "up", "\x1bOB": "down",
         "\x1bOC": "right", "\x1bOD": "left", "\x1b[5~": "pgup", "\x1b[6~": "pgdn"}


def split_keys(text):
    """(complete key presses, rest that is still incomplete)"""
    keys, at = [], 0
    while (m := KEY.match(text, at)):
        key, at = m.group(), m.end()
        if len(key) == 1:
            keys.append(key.lower())
        elif key in NAMED:
            keys.append(NAMED[key])
        elif key[-1] in " \n\r\x03":  # typed after a lone ESC; stopping must always work
            keys.append(key[-1])
    return keys, text[at:]


class Keyboard:
    def __init__(self, drive=0.15, turn=0.3, lift=0.03, fd=None, clock=time.monotonic, only=None):
        """only: "left" or "right" if just that hand may be selected."""
        self.base = {"up": BaseCommand(vx=drive), "down": BaseCommand(vx=-drive), "left": BaseCommand(wz=turn),
                     "right": BaseCommand(wz=-turn), "pgup": BaseCommand(lift=lift), "pgdn": BaseCommand(lift=-lift)}
        self.clock = clock
        self.only, self.side = only, only or "left"
        self._events, self._key, self._stamp = [], None, 0.0
        self._lock, self._stop = threading.Lock(), threading.Event()
        self.fd = sys.stdin.fileno() if fd is None else fd
        self._saved = None
        if os.isatty(self.fd):
            self._saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="keyboard")
        self._thread.start()

    def _loop(self):
        text = ""
        while not self._stop.is_set():
            if select.select([self.fd], [], [], 0.1)[0]:
                try:
                    data = os.read(self.fd, 64).decode(errors="ignore")
                except OSError:
                    data = ""
                if not data:  # input closed
                    self.press("closed")
                    return
                keys, text = split_keys(text + data)
                for key in keys:
                    self.press(key)

    def press(self, key):
        with self._lock:
            if key in EVENTS or key == "closed":
                self._events.append(EVENTS.get(key, "closed"))
                self._key = None
            elif key in SIDES:
                self.side, self._key = self.only or SIDES[key], None
            elif key in HAND or key in self.base or key == READY:
                self._key, self._stamp = key, self.clock()

    def events(self):
        with self._lock:
            out, self._events = self._events, []
        return out

    def _held(self):
        return self._key if self.clock() - self._stamp < HOLD_S else None

    def jog(self):
        """(selected hand, 6 numbers in [-1, 1], whether to go to the ready pose)"""
        with self._lock:
            key, twist = self._held(), np.zeros(6)
            if key in HAND:
                axis, sign = HAND[key]
                twist[axis] = sign
            return self.side, twist, key == READY

    def read(self) -> Command:
        with self._lock:
            return Command(base=self.base.get(self._held(), BaseCommand()))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=0.5)
        if self._saved is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved)
            except termios.error:  # the terminal has been closed
                pass
