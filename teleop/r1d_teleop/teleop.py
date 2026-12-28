"""Teleoperate the R1-A7-D. Talks to the simulator unless --real is given.

    ./run.sh sim --view                      # terminal 1: simulator
    ./run.sh teleop                          # terminal 2: move the arms with the keyboard
    ./run.sh teleop --input spacemouse       # ... or with a SpaceMouse
    ./run.sh teleop --input vision           # ... or with your own arms, seen by a RealSense camera

Only the arms move by default. --base adds the wheels and the lift, --hands the Dex3-1 hands.
"""
import argparse
import signal
import sys
import time

import numpy as np

from . import check
from .command import BaseCommand
from .robot import Robot, interface_problem
from .ik import ArmIK
from .retarget import SIDES
from .sources import keyboard

RATE_HZ = 40.0
SMOOTHING = 0.5  # weight of the newest IK solution
VISION_MAX_SPEED = 1.5  # rad/s; own arms are fast, and above this the robot's arms overshoot where the guard stops them


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", choices=["keys", "spacemouse", "vision", "xr", "demo"], default="keys",
                   help="what moves the arms: the keyboard (default), a SpaceMouse together with the keyboard, your own "
                        "arms in front of a camera, headset hand tracking, or a scripted motion (simulator only)")
    p.add_argument("--camera", default="realsense",
                   help="vision: realsense (default), a webcam number, or a video file (simulator only)")
    p.add_argument("--pose-model", choices=["lite", "full"], default="full", help="vision: MediaPipe model (default full)")
    p.add_argument("--no-window", action="store_true", help="vision: do not show the camera window")
    p.add_argument("--real", action="store_true", help="control the REAL robot")
    p.add_argument("--interface", help="network interface to the robot, e.g. enp3s0 (required with --real)")
    p.add_argument("--arm", choices=["left", "right", "both"], default="both",
                   help="which arm may move; the other one holds the pose it is found in (default both)")
    p.add_argument("--base", action="store_true", help="also control the wheels and the lift (default: never)")
    p.add_argument("--hands", action="store_true",
                   help="also control the Dex3-1 hands (default: never); only xr and demo move fingers")
    p.add_argument("--hand-speed", type=float, default=0.1,
                   help="keyboard and SpaceMouse: speed of the hand, m/s (default 0.1, at most 0.25)")
    p.add_argument("--hand-turn", type=float, default=0.4,
                   help="keyboard and SpaceMouse: turning speed of the hand, rad/s (default 0.4, at most 1; 0: never turn)")
    p.add_argument("--arm-speed", type=float, default=1.0, help="arm joint speed limit, rad/s (default 1.0)")
    p.add_argument("--drive", type=float, default=0.15, help="driving speed, m/s (default 0.15, at most 0.3)")
    p.add_argument("--turn", type=float, default=0.3, help="turning speed, rad/s (default 0.3, at most 0.5)")
    p.add_argument("--lift", type=float, default=0.03, help="lift speed, m/s (default 0.03, at most 0.04)")
    args = p.parse_args(argv)
    if args.real and not args.interface:
        p.error("--real needs --interface")
    if args.real and args.input == "demo":
        p.error("--input demo is for the simulator only")
    if args.real and args.input == "vision" and args.camera != "realsense" and not args.camera.isdigit():
        p.error("a video file is for the simulator only")
    if not 0 < args.arm_speed <= 3.0:
        p.error("--arm-speed must be between 0 and 3 rad/s")
    if args.input == "vision" and args.arm_speed > VISION_MAX_SPEED:
        p.error(f"--arm-speed must be at most {VISION_MAX_SPEED} rad/s with --input vision")
    if args.hand_speed <= 0 or args.hand_turn < 0:
        p.error("--hand-speed must be positive and --hand-turn not negative")
    return args


def say(text):
    """print, but survive a terminal that has been closed: the arms still have to be lowered then."""
    try:
        print(text, flush=True)
    except OSError:
        pass


def vision_help():
    from .sources import vision
    return vision.__doc__ + """
    ENTER   arms on / off       SPACE   stop and hold       Q   off; Q again lowers the arms and quits

The keys work in this terminal and in the camera window. Leaving the picture stops the arms, too.
The arms hold still. ENTER switches them on."""


def on_signals(handler):
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, handler)


def confirm_real():
    print("\nREAL ROBOT. Someone must be at the emergency stop, the area must be clear, and nothing else may be\n"
          "controlling the arms. The program knows the robot's own body, but not tables, walls or people.")
    return input("Type 'yes' to take control: ").strip() == "yes"


class Teleop:
    """The control loop, separate from argument parsing so that tests can run it."""

    def __init__(self, robot, source, keys, log=say):
        self.robot, self.source, self.keys, self.log = robot, source, keys, log
        self.ik = ArmIK(robot.arm_model)
        self.following = False
        self._q = None
        self._fault = None
        self._blocked = -float("inf")  # when it last was
        self._quit_anyway = self._base_hint = False

    def _pause(self, why):
        self.following = False
        self.robot.hold()
        self.log(f"paused: {why}")

    def handle(self, event):
        if event == "stop" or (event == "toggle" and self.following):
            self._pause("arms hold still, ENTER to go on")
        elif event == "toggle":
            if self.robot.arm.start():
                self._q, self.following = self.robot.arm.setpoint(), True
                if self.source:
                    self.source.start()
                self.log("arms on" + ("; waist and head turn slowly to the front"
                                      if self.robot.arm.off_centre() > 0.05 else ""))
            else:
                self.log(f"cannot start: {self.robot.arm.fault or 'no feedback from the arms'}")

    def may_quit(self):
        """The first Q pauses. The next one quits, which lowers the arms; if they cannot get down, it takes another."""
        if self.following:
            self._pause("Q again lowers the arms and quits, ENTER goes on")
            self._quit_anyway = False
            return False
        lift = self.robot.parking_lift()
        if lift is not None:
            why = (f"with the lift this low they would hit the base. Raise it to {lift:.2f} m "
                   f"({'hold PAGE UP' if self.robot.base_enabled else 'for example with the remote control'}), then press Q")
        elif self.robot.parking_path() is None:
            why = "the robot's own body is in the way. ENTER, move the hands apart and to the front (or hold H), then Q"
        else:
            return True
        if self._quit_anyway:
            return True
        self._quit_anyway = True
        self.log(f"not quitting yet, the arms cannot be lowered: {why}. Another Q now quits anyway, and they may DROP.")
        return False

    def tick(self):
        base = self.keys.read().base
        if self.robot.base_enabled:
            self.robot.base.command(base)
        elif base != BaseCommand() and not self._base_hint:
            self._base_hint = True
            self.log("wheels and lift are off; start with --base to use them")
        fault = self.robot.arm.fault or self.robot.base.fault
        if fault != self._fault:
            self.log(f"FAULT: {fault}" if fault else "fault cleared")
            self._fault = fault
        blocked = ("lift: the arms are too close to the base to go lower" if self.robot.base.lift_blocked else
                   "arms: that would hit the robot itself or the floor" if self.robot.arm.blocked else None)
        if blocked and time.monotonic() - self._blocked > 3.0:  # say it once, not again and again
            self.log(f"blocked, {blocked}")
        if blocked:
            self._blocked = time.monotonic()
        if self.robot.arm.fault and self.following:
            self._pause("arm fault")
        if not self.source:
            return
        if not self.following:
            self.source.idle()
            return
        cmd = self.source.read()
        if cmd.pause:
            self._pause(cmd.pause)
            return
        if cmd.arms is not None:
            self.robot.arm.set_target(cmd.arms, cmd.within)
        elif cmd.left_wrist is not None and cmd.right_wrist is not None:
            q = self.ik.solve(cmd.left_wrist, cmd.right_wrist, self._q)
            if q is not None:
                self._q = self._q + SMOOTHING * (q - self._q)
                self.robot.arm.set_target(self._q)
        for side, q in (("left", cmd.left_hand), ("right", cmd.right_hand)):
            if q is not None and side in self.robot.hands:
                self.robot.hands[side].set_target(q)

    def run(self, duration=None):
        end = time.monotonic() + (duration or float("inf"))
        while time.monotonic() < end:
            t = time.monotonic()
            for event in self.keys.events():
                if event == "closed":  # nobody can type any more
                    return
                if event == "quit":
                    if self.may_quit():
                        return
                else:
                    self.handle(event)
            self.tick()
            time.sleep(max(0.0, 1.0 / RATE_HZ - (time.monotonic() - t)))


def main(argv=None):
    args = parse_args(argv)
    problem = interface_problem(args.interface) if args.real else None
    if problem:
        print(f"error: {problem}")
        return 1
    only = None if args.arm == "both" else args.arm
    source = keys = None
    on_signals(signal.default_int_handler)  # also when the terminal is closed or the program is told to end
    robot = Robot(args.real, args.interface or "lo", args.arm_speed, hands=args.hands, base=args.base,
                  only_arm=only)
    try:
        for part in robot.wait():
            print(f"warning: no feedback from {part}; it will not move")
        height, needed = robot.base.height(), robot.parking_lift()
        if height is None:
            print("warning: lift height unknown; the arms are kept as high as if the lift was at the bottom")
        if needed is not None and not args.base:
            print(f"not starting: below a lift height of {needed:.2f} m the arms could not be lowered at the end, and it "
                  "is " + ("unknown (has the lift been homed?)." if height is None else
                           f"{height:.2f} m.\nRaise it first, for example with the robot's own remote control, or start "
                           "with --base and hold PAGE UP."))
            return 1
        if args.real:
            check.show(robot)
            if not confirm_real():
                return 1
        keys = keyboard.Keyboard(args.drive, args.turn, args.lift, only=only)
        if args.input in ("keys", "spacemouse"):
            from .sources.jog import Jog
            mouse = None
            if args.input == "spacemouse":
                from .sources.spacemouse import SpaceMouse
                mouse = SpaceMouse(keys.press)
            source = Jog(robot.arm, robot.arm_model, keys, mouse, args.hand_speed, args.hand_turn, log=say)
        elif args.input == "vision":
            from .sources.camera import Tracker
            from .sources.vision import Vision
            tracker = Tracker(args.camera, args.pose_model, not args.no_window, on_key=keys.press)
            source = Vision(robot.arm, robot.arm_model, tracker, (only,) if only else SIDES, log=say)
            print("starting the camera...")
            tracker.wait()
            print(tracker.name)
        elif args.input == "xr":
            from .sources.xr import XRHands
            source = XRHands()
        elif args.input == "demo":
            from .sources.demo import Demo
            source = Demo(robot.arm_model)
        robot.engage()
        if args.input == "vision":
            print(vision_help())
        else:
            print(keyboard.__doc__)
            print(f"The arms hold still. ENTER switches them on; you then move the {keys.side.upper()} hand.")
        Teleop(robot, source, keys).run()
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        if robot.arm.engaged:
            raise
        print(f"error: {e}")
        return 1
    finally:
        on_signals(signal.SIG_IGN)  # an impatient second Ctrl+C must not drop the arms
        if robot.arm.engaged:
            say("lowering the arms...")
        if not robot.shutdown():
            say("WARNING: the arms did not reach their rest pose. Support them: they may drop.")
        for part in (source, keys):
            if part:
                part.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
