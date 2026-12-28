"""Rehearsal of --real: the real program takes over from, and hands back to, a stand-in robot (see fake_robot.py).

Everything stays on this computer: a private DDS domain on the loopback interface, never domain 0.
"""
import os
import subprocess
import sys
import time

from r1d_teleop.constants import REAL_DOMAIN, ROOT, SIM_DOMAIN
from test_program import Program, assert_clean

PATCHED = """
import sys
import r1d_teleop.robot, r1d_teleop.teleop, r1d_teleop.check
from r1d_teleop.constants import SIM_DOMAIN
r1d_teleop.robot.REAL_DOMAIN = SIM_DOMAIN
r1d_teleop.teleop.interface_problem = r1d_teleop.check.interface_problem = lambda name: None
sys.exit(r1d_teleop.{module}.main(sys.argv[1:]))
"""


class Rehearsal(Program):
    def __init__(self, *options):
        assert SIM_DOMAIN != REAL_DOMAIN
        self.robot = subprocess.Popen([sys.executable, "tests/fake_robot.py"], cwd=ROOT, stdout=subprocess.PIPE, text=True,
                                      env={**os.environ, "PYTHONPATH": ROOT})
        while "running" not in self.robot.stdout.readline():
            assert self.robot.poll() is None
        self.start(["-c", PATCHED.format(module="teleop"), "--real", "--interface", "lo", *options])
        self.sim = self.robot

    def events(self):
        """What the motion service was told, in order. Ends the robot."""
        self.robot.terminate()
        return [line.strip() for line in self.robot.stdout if "ed" in line and "server" not in line.lower()]


def test_take_over_move_one_arm_and_hand_back():
    with Rehearsal("--arm", "right", "--arm-speed", "0.3", "--hand-speed", "0.03") as p:
        p.expect("Type 'yes'")
        assert "motion mode      ai" in p.text and "right hanging" in p.text and "PROBLEM" not in p.text, p.text
        p.type("yes\n")
        p.ready()
        p.type("\n")
        p.expect("arms on")
        p.type("h", 2.0)
        p.type("q")
        p.type("q")
        assert p.app.wait(40) == 0, p.text
        time.sleep(0.3)
        assert_clean(p)
        assert p.events() == ["released", "selected ai"]


def test_answering_no_changes_nothing():
    with Rehearsal() as p:
        p.expect("Type 'yes'")
        p.type("n\n")
        assert p.app.wait(20) == 1
        assert p.events() == []


def test_check_changes_nothing():
    with Rehearsal() as p:
        out = subprocess.run([sys.executable, "-c", PATCHED.format(module="check"), "--interface", "lo"], cwd=ROOT,
                             capture_output=True, text=True, timeout=30)
        assert out.returncode == 0 and "Ready." in out.stdout and "motion mode      ai" in out.stdout, out
        assert p.events() == []
