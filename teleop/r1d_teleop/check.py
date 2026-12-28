"""Looks at the robot without sending it any command, and says whether it is ready for teleoperation.

    ./run.sh check --interface <port>        # the real robot
    ./run.sh check --sim                     # the simulator
"""
import argparse
import sys
import time

import numpy as np

from .constants import ARM_JOINTS, ARM_SLOTS, WAIST_SLOT
from .robot import Robot, interface_problem, motor_problem


def report(robot):
    """(lines describing the robot, list of problems). Sends nothing but a question about the motion mode."""
    before, start = robot.states, time.monotonic()
    time.sleep(0.5)
    rate = (robot.states - before) / (time.monotonic() - start)
    state, q, problems = robot.lowstate, robot.arm.measured(), []
    height, needed, raised = robot.base.height(), robot.parking_lift(), robot.arm.raised()
    mode = robot.motion_mode() if robot.real else "(simulator)"
    lines = [f"arm feedback     {rate:.0f} messages/s",
             f"motion mode      {'no answer' if mode is None else mode or 'none active'}",
             f"lift height      {'unknown' if height is None else f'{height:.2f} m'}",
             "waist, head      " + ", ".join(f"{state.motor_state[s].q:+.2f}" for s in (WAIST_SLOT, 29, 30)) + " rad "
             "(waist, head pitch, head yaw)",
             f"arms             left {'RAISED' if raised[0] else 'hanging'}, right {'RAISED' if raised[1] else 'hanging'}",
             "                 joint angle in rad      left   right    hottest motor"]
    for i in range(7):
        heat = max(max(state.motor_state[ARM_SLOTS[k]].temperature) for k in (i, i + 7))
        name = ARM_JOINTS[i][len("left_"):-len("_joint")].replace("_", " ")
        lines.append(f"                 {name:20s} {q[i]:+7.2f} {q[i + 7]:+7.2f}    {heat} C")

    if rate < 50:
        problems.append("arm feedback is slow: bad cable or network?")
    if mode is None:
        problems.append("the robot does not say which motion mode is active, so control cannot be taken over")
    if height is None:
        problems.append("the lift height is unknown: the lift has to be homed first")
    elif needed is not None:
        problems.append(f"the lift is too low to lower the arms at the end; raise it to at least {needed:.2f} m")
    if any(raised):
        problems.append("a raised arm drops for a moment while control changes hands: let the arms hang, or support them")
    outside = np.maximum(robot.arm_model.lower - q, q - robot.arm_model.upper) > 0.1
    if outside.any():
        problems.append("outside the range of the arm model, so the model may not fit this robot: "
                        + ", ".join(np.array(ARM_JOINTS)[outside]))
    if motor_problem(state):
        problems.append(motor_problem(state))
    if robot.commanded_by_others() and (not robot.real or mode == ""):
        problems.append("another program is sending arm commands (rt/lowcmd); stop it first")
    return lines, problems


def show(robot):
    lines, problems = report(robot)
    print("\n".join(lines))
    for p in problems:
        print(f"PROBLEM: {p}")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--interface", help="network interface to the robot")
    where.add_argument("--sim", action="store_true", help="check the simulator")
    args = p.parse_args(argv)
    problem = None if args.sim else interface_problem(args.interface)
    if problem:
        print(f"PROBLEM: {problem}")
        return 1
    robot = Robot(real=not args.sim, interface=args.interface or "lo")
    try:
        robot.wait()
        problems = show(robot)
        print("Nothing was sent to the motors." + ("" if problems else " Ready."))
        return 1 if problems else 0
    except RuntimeError as e:
        print(f"PROBLEM: {e}")
        return 1
    finally:
        robot.shutdown()


if __name__ == "__main__":
    sys.exit(main())
