"""The whole chain over real DDS (domain 1, loopback) against the simulator in its own process. About 30 s."""
import signal
import subprocess
import sys

import numpy as np
import pytest

from r1d_teleop.constants import HAND_JOINTS, ROOT
from r1d_teleop.robot import REST_ARM

REST = np.array(REST_ARM["left"] + REST_ARM["right"])


def start_sim():
    p = subprocess.Popen([sys.executable, "-m", "r1d_teleop.sim"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    assert "running" in p.stdout.readline()
    return p


@pytest.fixture(scope="module")
def sim():
    p = start_sim()
    yield p
    p.send_signal(signal.SIGCONT)
    p.terminate()
    p.wait(5)


class Keys:
    """Stands in for the keyboard."""

    def __init__(self):
        from r1d_teleop.command import Command
        self.command, self.queue = Command(), []

    def read(self):
        return self.command

    def events(self):
        out, self.queue = self.queue, []
        return out


def test_full_chain(sim):
    from r1d_teleop.command import BaseCommand, Command
    from r1d_teleop.robot import Robot
    from r1d_teleop.sources.demo import Demo
    from r1d_teleop.teleop import Teleop

    robot, keys, log = Robot(hands=True, base=True), Keys(), []
    source = Demo(robot.arm_model)
    speeds, last = [], {}

    def velocity(x, lift, turn, original=robot.base.on_velocity):
        speeds.append((x, lift, turn))
        original(x, lift, turn)
    robot.base.on_velocity = velocity

    assert robot.wait() == []
    before, height = robot.arm.measured(), robot.base.height()
    robot.engage()
    app = Teleop(robot, source, keys, log.append)
    run = lambda s: app.run(s)

    # 1. taking over moves neither the arms nor the lift
    run(1.0)
    assert np.abs(robot.arm.measured() - before).max() < 0.05
    assert robot.base.height() == pytest.approx(height, abs=1e-6)

    # 2. arms follow the scripted wrists, fingers close, and the lift stays where it is
    robot.arm.max_gap = 0.0
    keys.queue.append("toggle")
    run(3.0)
    grip = []
    for _ in range(16):
        run(0.25)
        goal = source.read()
        now = robot.arm_model.forward(robot.arm.measured())
        last.setdefault("error", []).append(max(np.linalg.norm(a[:3, 3] - b[:3, 3])
                                                for a, b in zip(now, (goal.left_wrist, goal.right_wrist))))
        grip.append(robot.hands["left"].measured())
    print(f"\nwrist error while moving: median {np.median(last['error']) * 1000:.0f} mm, "
          f"max {np.max(last['error']) * 1000:.0f} mm; longest pause between arm commands "
          f"{robot.arm.max_gap * 1000:.0f} ms")
    assert np.max(last["error"]) < 0.04
    assert robot.arm.max_gap < 0.05
    assert np.ptp(grip, axis=0)[HAND_JOINTS["left"].index("left_hand_index_0_joint")] > 0.5
    assert robot.base.height() == pytest.approx(height, abs=1e-6)

    # 3. wheels and lift, while the arms keep moving
    def drive(cmd, seconds):
        speeds.clear()
        keys.command = Command(base=cmd)
        run(seconds)
        out = np.array(speeds[-1])
        keys.command = Command()
        run(0.8)
        assert np.allclose(speeds[-1], 0, atol=1e-3), "did not stop after the key was released"
        return out
    assert drive(BaseCommand(vx=0.15), 1.2)[0] == pytest.approx(0.15, abs=0.01)
    assert drive(BaseCommand(vx=-0.15), 1.2)[0] == pytest.approx(-0.15, abs=0.01)
    assert drive(BaseCommand(wz=0.3), 1.0)[2] == pytest.approx(-0.25, abs=0.01)  # left is negative on the wire
    drive(BaseCommand(lift=0.03), 1.0)
    assert robot.base.height() - height == pytest.approx(0.03, abs=0.006)
    assert log == ["arms on; waist and head turn slowly to the front"], log  # the simulated waist starts a little off

    # 4. the robot goes silent in mid-motion: pause, and do not go on by itself
    keys.command = Command(base=BaseCommand(vx=0.1))
    run(0.3)
    sim.send_signal(signal.SIGSTOP)
    run(1.0)
    assert not app.following and robot.arm.fault and robot.base.fault
    sim.send_signal(signal.SIGCONT)
    run(0.6)
    still = robot.arm.setpoint()
    run(0.6)
    assert np.allclose(robot.arm.setpoint(), still) and not app.following
    keys.command = Command()
    run(0.3)
    keys.queue.append("toggle")
    run(1.0)
    assert app.following and robot.arm.fault is None and robot.base.fault is None

    # 5. space bar
    keys.queue.append("stop")
    run(0.3)
    still = robot.arm.measured()
    run(0.7)
    assert np.abs(robot.arm.measured() - still).max() < 0.02

    # 6. quitting lowers the arms
    assert robot.shutdown()
    assert np.abs(robot.arm.measured() - REST).max() < 0.13


def test_only_the_arms_by_default(sim):
    """Without hands and base, nothing is sent to them: a listener on those topics hears nothing."""
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Twist_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, LowCmd_

    from r1d_teleop.command import BaseCommand, Command
    from r1d_teleop.robot import Robot
    from r1d_teleop.sources.jog import Jog
    from r1d_teleop.teleop import Teleop

    class Hand(Keys):
        held = ("left", np.zeros(6), False)

        def jog(self):
            return self.held

    robot, keys, log, heard = Robot(), Hand(), [], []
    ears = []
    for topic, kind in (("rt/cmd_vel", Twist_), ("rt/dex3/left/cmd", HandCmd_), ("rt/dex3/right/cmd", HandCmd_),
                        ("rt/lowcmd", LowCmd_)):
        ears.append(ChannelSubscriber(topic, kind))
        ears[-1].Init(lambda _, topic=topic: heard.append(topic), 1)
    assert robot.wait() == []
    height = robot.base.height()
    robot.engage()
    app = Teleop(robot, Jog(robot.arm, robot.arm_model, keys, log=log.append), keys, log.append)
    hand = lambda side: robot.arm_model.forward(robot.arm.measured())[side][:3, 3]

    keys.held = ("left", np.eye(6)[2], False)
    before = robot.arm.measured()
    app.run(0.5)
    assert np.abs(robot.arm.measured() - before).max() < 0.05  # keys do nothing before ENTER
    keys.queue.append("toggle")
    keys.held = ("right", np.zeros(6), True)
    app.run(4.0)
    keys.held = ("right", np.zeros(6), False)
    app.run(0.5)
    left, right = hand(0), hand(1)
    keys.held = ("right", np.eye(6)[2], False)
    robot.arm.max_gap = 0.0
    app.run(1.5)
    pause = robot.arm.max_gap
    keys.held = ("right", np.zeros(6), False)
    app.run(0.7)
    moved = hand(1) - right
    print(f"\nasked for about 140 mm up, moved {np.round(moved * 1000)} mm; "
          f"longest pause between arm commands {pause * 1000:.0f} ms")
    assert 0.12 < moved[2] < 0.15 and np.abs(moved[:2]).max() < 0.01
    assert np.abs(hand(0) - left).max() < 0.005
    assert pause < 0.05

    keys.command = Command(base=BaseCommand(vx=0.1, lift=0.03))  # arrow keys without --base
    app.run(0.5)
    keys.command = Command()
    assert robot.base.height() == pytest.approx(height, abs=1e-6)
    assert robot.shutdown()
    for ear in ears:
        ear.Close()
    assert set(heard) == {"rt/lowcmd"}, set(heard)
    hint = "wheels and lift are off; start with --base to use them"
    assert log[-1] == hint and len(log) == 3 and log[0].startswith("arms on") and log[1] == "moving the RIGHT hand", log
