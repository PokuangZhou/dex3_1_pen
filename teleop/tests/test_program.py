"""The real program in a (pseudo) terminal, against the simulator. About a minute."""
import os
import pty
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from r1d_teleop.constants import ROOT


class Program:
    def __init__(self, lift, *options):
        run = lambda *a, **k: subprocess.Popen([sys.executable, "-m", *a], cwd=ROOT, **k)
        self.sim = run("r1d_teleop.sim", "--lift", str(lift), stdout=subprocess.PIPE, text=True)
        assert "running" in self.sim.stdout.readline()
        self.start(["-m", "r1d_teleop.teleop", *options])

    def start(self, command):
        self.fd, slave = pty.openpty()
        self.app = subprocess.Popen([sys.executable, *command], cwd=ROOT, stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        self.text = ""
        threading.Thread(target=self._read, daemon=True).start()

    def __enter__(self):
        return self

    def ready(self):
        self.expect("The arms hold still")
        time.sleep(0.5)

    def __exit__(self, *_):
        for p in (self.app, self.sim):
            if p.poll() is None:
                p.kill()
            p.wait()

    def _read(self):
        try:
            while True:
                self.text += os.read(self.fd, 4096).decode(errors="ignore")
        except OSError:
            pass

    def expect(self, words, timeout=20):
        end = time.monotonic() + timeout
        while words not in self.text:
            assert time.monotonic() < end and self.app.poll() is None, f"no {words!r} in: {self.text}"
            time.sleep(0.05)

    def type(self, key, seconds=0.0):
        """One key press, or holding it down like a terminal's auto-repeat."""
        end = time.monotonic() + seconds
        os.write(self.fd, key.encode())
        while time.monotonic() < end:
            time.sleep(0.04)
            os.write(self.fd, key.encode())


def assert_clean(p):
    for bad in ("WARNING", "FAULT", "Traceback", "blocked", "not quitting"):
        assert bad not in p.text, p.text


def test_keyboard_session():
    with Program(0.45) as p:  # no options: keyboard, arms only
        p.ready()
        p.type("\n")
        p.expect("arms on")
        p.type("h", 4.0)
        p.type("r", 1.0)
        p.type("2")
        p.expect("RIGHT hand")
        p.type("h", 4.0)
        p.type("w", 1.0)
        p.type("\x1b[A", 0.3)
        p.expect("wheels and lift are off")
        p.type("q")
        p.expect("Q again lowers the arms")
        time.sleep(0.5)
        assert p.app.poll() is None
        p.type("q")
        assert p.app.wait(30) == 0
        assert "lowering the arms" in p.text
        assert_clean(p)


def test_demo_with_hands_and_base():
    with Program(0.45, "--input", "demo", "--hands", "--base") as p:
        p.ready()
        p.type("\n")
        p.expect("arms on")
        p.type("\x1b[A", 1.0)
        time.sleep(1.0)
        p.type("q")
        p.type("q")
        assert p.app.wait(30) == 0
        assert_clean(p)


def test_lift_too_low():
    with Program(0.30) as p:  # cannot raise the lift by itself: does not take over at all
        assert p.app.wait(20) == 1
        assert "not starting" in p.text and "0.30 m" in p.text and "lowering" not in p.text, p.text
    with Program(0.30, "--base") as p:
        p.ready()
        p.type("\n")
        p.expect("arms on")
        p.type("h", 4.0)
        p.type("q")
        p.type("q")
        p.expect("not quitting yet")
        p.type("\x1b[5~", 4.0)  # 3 cm/s
        p.type("q")
        assert p.app.wait(30) == 0
        assert "WARNING" not in p.text and "Traceback" not in p.text, p.text


def test_missing_spacemouse_is_explained():
    from r1d_teleop.sources import spacemouse
    if spacemouse.find():
        import pytest
        pytest.skip("a SpaceMouse is plugged in")
    with Program(0.45, "--input", "spacemouse") as p:
        assert p.app.wait(20) == 1
        time.sleep(0.2)
        assert "no SpaceMouse found" in p.text and "Traceback" not in p.text and "WARNING" not in p.text, p.text


def test_one_arm_only():
    with Program(0.45, "--arm", "right") as p:
        p.ready()
        p.expect("RIGHT hand")
        assert robot_check() == (1, "another program")  # it notices that somebody is in control
        p.type("\n")
        p.expect("arms on")
        before = arm_angles()
        p.type("1")  # not allowed
        p.type("h", 4.0)
        after = arm_angles()
        assert abs(after - before)[7:].max() > 0.8 and abs(after - before)[:7].max() < 0.02, (before, after)
        p.type("q")
        p.type("q")
        assert p.app.wait(30) == 0
        assert abs(arm_angles() - before)[:7].max() < 0.05
        assert_clean(p)


def test_closing_the_terminal_lowers_the_arms():
    with Program(0.45, "--arm", "right") as p:
        p.ready()
        p.type("\n")
        p.type("h", 4.0)
        assert abs(arm_angles()[10]) < 0.3  # right elbow: forearm forward
        p.app.send_signal(signal.SIGHUP)
        os.close(p.fd)
        time.sleep(0.5)
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGINT):  # and impatience does not stop it
            p.app.send_signal(s)
            time.sleep(0.1)
        p.app.wait(30)
        assert arm_angles()[10] > 1.2  # hanging again


def test_second_program_is_refused():
    with Program(0.45) as p:
        p.ready()
        out = subprocess.run([sys.executable, "-m", "r1d_teleop.teleop"], cwd=ROOT, stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=30)
        assert out.returncode == 1 and "another program" in out.stdout and "lowering" not in out.stdout, out.stdout
        p.type("q")
        assert p.app.wait(30) == 0


def test_robot_check():
    with Program(0.45, "--input", "spacemouse", "--help") as p:  # only for its simulator
        assert robot_check() == (0, "")
        p.app.wait(20)
    with Program(0.20, "--help") as p:
        assert robot_check() == (1, "too low")
        p.app.wait(20)


def robot_check():
    """(exit code, which known problem was found)"""
    out = subprocess.run([sys.executable, "-m", "r1d_teleop.check", "--sim"], cwd=ROOT, capture_output=True, text=True,
                         timeout=30)
    assert "Traceback" not in out.stderr and "elbow" in out.stdout, out
    found = [words for words in ("another program", "too low") if words in out.stdout]
    assert len(found) == out.stdout.count("PROBLEM"), out.stdout
    return out.returncode, "".join(found)


def arm_angles():
    """Measured by yet another process, so that DDS is not set up inside the test itself."""
    code = ("from r1d_teleop.robot import Robot; r = Robot(); r.wait(); print('angles', *r.arm.measured()); r.shutdown()")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30)
    line = [x for x in out.stdout.splitlines() if x.startswith("angles")]  # Unitree's library prints there, too
    return np.array(line[0].split()[1:], float)
