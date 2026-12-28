"""Checks without DDS: limits, watchdogs, the lift slot, keyboard, IK. A fake clock makes them quick and exact."""
import os
import struct

import numpy as np
import pytest
from scipy.spatial import cKDTree
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC

from r1d_teleop.arm import MAX_LEAD, ArmController
from r1d_teleop.base import MAX_LIFT, MAX_VX, MAX_WZ, BaseController
from r1d_teleop.clearance import BODY_MARGIN, BOXES, MARGIN, MARGINS, Clearance
from r1d_teleop.command import BaseCommand
from r1d_teleop.constants import (ALARM_LOWER, ALARM_NOT_HOMED, ALARM_STALL, ALARM_UPPER, ARM_JOINTS, ARM_SLOTS,
                                  COMMANDED_SLOTS, FULL_URDF, LIFT_SLOT, NUM_SLOTS, READY_ARM)
from r1d_teleop.hands import HandController
from r1d_teleop.ik import ArmIK, ArmModel
from r1d_teleop.robot import REST_ARM, hand_message, interface_problem, lowcmd_message, motor_problem
from r1d_teleop.sources.keyboard import Keyboard, split_keys
from r1d_teleop.sources.spacemouse import SpaceMouse
from r1d_teleop.teleop import parse_args

REST = np.array(REST_ARM["left"] + REST_ARM["right"])
READY = np.array(READY_ARM["left"] + READY_ARM["right"])


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture(scope="module")
def model():
    return ArmModel()


@pytest.fixture
def clock():
    return Clock()


# arms ---------------------------------------------------------------------------------------------------------------
class ArmRig:
    """ArmController stepped by hand, with joints that follow perfectly unless `stuck`."""

    def __init__(self, model, clock):
        self.clock, self.q, self.stuck, self.mode = clock, np.zeros(NUM_SLOTS), False, 5
        self.q[ARM_SLOTS] = REST
        self.q[13], self.q[LIFT_SLOT] = 0.3, 80.0
        self.c = ArmController(model, None, REST, max_speed=1.0, clock=clock)
        self.state()
        self.c._loop = lambda: None  # stepped here instead of in a thread
        self.c.engage()

    def state(self):
        self.c.on_state(self.q, self.mode)

    def run(self, seconds, target=None, feedback=True, within=0.0):
        out = []
        for _ in range(int(round(seconds / 0.005))):
            self.clock.t += 0.005
            if feedback:
                self.state()
            if target is not None:
                self.c.set_target(target, within)
                target = target if within == 0 else None  # as in the main loop, once
            r = self.c.step(0.005)
            if r is None:
                return None
            if not self.stuck:
                self.q[COMMANDED_SLOTS] = r[0]
            out.append(r[0][[COMMANDED_SLOTS.index(s) for s in ARM_SLOTS]])
        return np.array(out)


def test_nothing_moves_before_start(model, clock):
    rig = ArmRig(model, clock)
    q0 = rig.q.copy()
    rig.run(2.0)
    assert np.allclose(rig.q, q0)


def test_speed_limit_and_arrival(model, clock):
    rig = ArmRig(model, clock)
    assert rig.c.start()
    path = rig.run(3.0, target=np.zeros(14))
    assert np.abs(np.diff(path, axis=0)).max() <= 1.0 * 0.005 + 1e-9
    assert np.allclose(path[-1], 0, atol=1e-6)
    assert abs(rig.q[13]) < 1e-6  # the waist went to zero too
    assert rig.q[LIFT_SLOT] == 80.0


def test_targets_are_clipped_to_joint_limits(model, clock):
    rig = ArmRig(model, clock)
    rig.c.start()
    path = rig.run(6.0, target=np.full(14, 3.0))
    assert np.all(path[-1] <= model.upper + 1e-9)
    assert path[-1][5] <= 0.5236  # wrist pitch: this robot's range, not the +-1.61 of r1_a7.urdf
    with pytest.raises(ValueError):
        rig.c.set_target(np.full(14, np.nan))


def test_blocked_arm_is_not_pushed_hard(model, clock):
    rig = ArmRig(model, clock)
    rig.c.start()
    rig.stuck = True
    path = rig.run(3.0, target=np.zeros(14))
    assert np.abs(path - REST).max() <= MAX_LEAD + 1e-9


def test_hold_when_targets_stop(model, clock):
    rig = ArmRig(model, clock)
    rig.c.start()
    rig.run(0.3, target=np.zeros(14))
    path = rig.run(2.0)  # the control loop hangs
    assert np.abs(path[-1] - path[80]).max() < 1e-9 and np.abs(path[-1]).max() > 0.5


def test_lost_feedback_latches_until_restart(model, clock):
    rig = ArmRig(model, clock)
    rig.c.start()
    rig.run(0.3, target=np.zeros(14))
    path = rig.run(1.0, target=np.zeros(14), feedback=False)
    assert rig.c.fault == "rt/lowstate stopped" and np.allclose(path[-1], path[60])
    assert not rig.c.start()
    path = rig.run(1.0, target=np.zeros(14))  # feedback is back, but nobody pressed start
    assert np.allclose(path[0], path[-1])
    assert rig.c.start()
    assert np.allclose(rig.run(3.0, target=np.zeros(14))[-1], 0, atol=1e-6)


def test_mode_machine_change_ends_stream(model, clock):
    rig = ArmRig(model, clock)
    rig.c.start()
    rig.mode = 6
    assert rig.run(0.1) is None and "mode_machine" in rig.c.fault and not rig.c.start()


def test_locked_arm_never_moves(model, clock):
    rig = ArmRig(model, clock)
    rig.c.locked[7:] = True
    rig.c.start()
    right = rig.q[ARM_SLOTS][7:].copy()
    path = rig.run(3.0, target=READY)
    assert np.allclose(path[-1][:7], READY[:7], atol=1e-3) and np.allclose(path[:, 7:], right)
    # lowering the arms afterwards leaves it alone too, because it hangs
    assert np.allclose(rig.c.parked(REST), np.r_[REST[:7], right])


def test_raised_locked_arm_is_lowered_at_the_end(model, clock):
    rig = ArmRig(model, clock)
    rig.q[ARM_SLOTS] = np.r_[REST[:7], READY[7:]]
    rig.state()
    assert rig.c.raised() == (False, True)
    rig.c.locked[7:] = True
    rig.c.engage()
    assert np.allclose(rig.c.parked(REST), REST)


def test_motor_fault_freezes_until_restart(model, clock):
    rig = ArmRig(model, clock)
    rig.c.start()
    rig.run(0.2, target=READY)
    state, rig.state = rig.state, lambda: rig.c.on_state(rig.q, rig.mode, "motor fault")
    rig.run(0.01, target=READY)
    still = rig.q.copy()
    rig.run(0.5, target=READY)
    assert np.allclose(rig.q, still) and rig.c.fault == "motor fault" and not rig.c.start()
    rig.state = state
    rig.run(0.5, target=READY)
    assert np.allclose(rig.q, still)  # does not go on by itself
    assert rig.c.start()
    rig.run(0.5, target=READY)
    assert not np.allclose(rig.q, still)


def test_motor_problems_are_recognised():
    state = unitree_hg_msg_dds__LowState_()
    assert motor_problem(state) is None
    state.motor_state[LIFT_SLOT].motorstate = 1  # not ours
    assert motor_problem(state) is None
    state.motor_state[ARM_SLOTS[3]].temperature[1] = 90
    assert "left_elbow" in motor_problem(state) and "90" in motor_problem(state)
    state.motor_state[13].motorstate = 4
    assert "waist" in motor_problem(state)


def test_network_interface_is_checked():
    assert "no network interface" in interface_problem("nothere") and "lo" in interface_problem("nothere")
    assert "192.168.123" in interface_problem("lo")


def test_rest_pose_is_nearly_weightless(model):
    assert np.abs(model.gravity(REST)).max() < 1.5 < np.abs(model.gravity(np.zeros(14))).max()


# messages -----------------------------------------------------------------------------------------------------------
def test_lowcmd_never_enables_the_lift():
    n = len(COMMANDED_SLOTS)
    msg = lowcmd_message(np.arange(n) * 0.1 + 0.1, np.ones(n), 5, CRC())
    assert LIFT_SLOT not in COMMANDED_SLOTS
    assert [i for i, m in enumerate(msg.motor_cmd) if m.mode] == COMMANDED_SLOTS == [13, *range(15, 31)]
    lift = msg.motor_cmd[LIFT_SLOT]
    assert (lift.mode, lift.q, lift.dq, lift.tau, lift.kp, lift.kd) == (0, 0, 0, 0, 0, 0)
    assert msg.mode_machine == 5 and msg.crc == CRC().Crc(msg) != 0


def test_hand_message_mode_byte():
    assert [m.mode for m in hand_message(np.zeros(7)).motor_cmd][:7] == [0x10 + i for i in range(7)]


# base and lift ------------------------------------------------------------------------------------------------------
def base(clock, bits=0, source=200):
    b = BaseController(None, clock=clock)

    def run(cmd, seconds=2.0, feedback=True):
        out = None
        for _ in range(int(seconds * 50)):
            clock.t += 0.02
            if feedback:
                b.on_velocity(0, 0, 0), b.on_height(300), b.on_alarm(source, bits)
            if cmd is not None:
                b.command(cmd)
            out = b.step(0.02)
        return out
    return b, run


def test_base_caps_ramp_and_turn_sign(clock):
    b, run = base(clock)
    first = run(BaseCommand(vx=9, wz=9, lift=9), 0.02)
    assert 0 < first[0] < 0.01  # ramps up instead of jumping
    fwd, lift, turn = run(BaseCommand(vx=9, wz=9, lift=9))
    assert fwd == pytest.approx(MAX_VX) and lift == pytest.approx(MAX_LIFT / 0.08)
    assert turn == pytest.approx(-MAX_WZ / 1.2)  # left is negative on the real robot


def test_base_stops_when_commands_stop(clock):
    b, run = base(clock)
    assert run(BaseCommand(vx=0.3))[0] > 0
    assert run(None, 0.25 + 0.3 / (3 * 0.35) + 0.1) == (0, 0, 0)


@pytest.mark.parametrize("bits,down,up", [(ALARM_LOWER, 0, 1), (ALARM_UPPER, -1, 0), (ALARM_NOT_HOMED, 0, 0)])
def test_lift_respects_its_limits(clock, bits, down, up):
    b, run = base(clock, bits)
    assert np.sign(run(BaseCommand(lift=-0.03))[1]) == down and np.sign(run(BaseCommand(lift=0.03))[1]) == up
    assert run(BaseCommand(vx=0.1))[0] > 0  # the wheels still work
    assert (b.height() is None) == bool(bits & ALARM_NOT_HOMED)


def test_base_fault_latches_until_released(clock):
    b, run = base(clock)
    run(BaseCommand(vx=0.2))
    assert run(BaseCommand(vx=0.2), 1.0, feedback=False) == (0, 0, 0) and "no feedback" in b.fault
    assert run(BaseCommand(vx=0.2)) == (0, 0, 0)  # healthy again, key still held: stay stopped
    run(BaseCommand())
    assert b.fault is None and run(BaseCommand(vx=0.2))[0] > 0


@pytest.mark.parametrize("bits,source", [(ALARM_STALL, 200), (0, 7)])
def test_base_refuses_bad_alarm(clock, bits, source):
    assert base(clock, bits, source)[1](BaseCommand(vx=0.2, lift=0.03)) == (0, 0, 0)


# hands --------------------------------------------------------------------------------------------------------------
def test_hand_is_silent_then_smooth_then_clipped(clock):
    h = HandController("left", None, clock=clock)
    h.set_target(np.full(7, 9.0))
    assert h.step(0.01) is None  # no feedback yet
    h.on_state(np.zeros(7))
    assert h.step(0.01) is None  # a target from before the feedback is forgotten
    h.set_target(np.full(7, 9.0))
    first = h.step(0.01)
    assert np.abs(first).max() <= 0.05 + 1e-9
    for _ in range(200):
        h.on_state(np.zeros(7))
        last = h.step(0.01)
    assert np.allclose(last, h.upper)
    clock.t += 1.0
    assert h.step(0.01) is None  # feedback lost


# keyboard -----------------------------------------------------------------------------------------------------------
def test_keyboard_hold_release_and_events(clock):
    r, w = os.pipe()
    k = Keyboard(drive=0.1, fd=r, clock=clock)
    try:
        k.press("up")
        assert k.read().base == BaseCommand(vx=0.1) and not k.jog()[1].any()
        clock.t += 0.2
        assert k.read().base == BaseCommand()
        k.press("a")
        assert k.jog()[1].tolist() == [0, 1, 0, 0, 0, 0] and k.read().base == BaseCommand()
        k.press(" ")
        assert not k.jog()[1].any() and k.events() == ["stop"] and k.events() == []
        k.only = "left"
        k.press("2")
        assert k.jog()[0] == "left"  # locked to one arm
        k.only = None
        k.press("2")
        k.press("h")
        side, twist, ready = k.jog()
        assert side == "right" and ready and not twist.any()
        os.close(w)  # terminal closed
        k._thread.join(1.0)
        assert k.events() == ["closed"]
    finally:
        k.close()
        os.close(r)


def test_escape_sequences_never_leak_letters():
    assert split_keys("w\x1b[A\x1bOD\x1b[5~W") == (["w", "up", "left", "pgup", "w"], "")
    assert split_keys("\x1b[1;5A\x1b[H\x1b[15~\x1bw") == ([], "")  # ctrl+up, home, F5, alt+w: ignored
    keys, rest = [], ""
    for ch in "\x1b[A\x1b[6~":  # arriving one byte at a time
        new, rest = split_keys(rest + ch)
        keys += new
    assert keys == ["up", "pgdn"] and rest == ""
    for before in ("\x1b", "\x1b[", "\x1b[1"):  # the stop key works after anything
        assert split_keys(before + " ") == ([" "], "")


# SpaceMouse ---------------------------------------------------------------------------------------------------------
def test_spacemouse_reports(clock):
    r, w = os.pipe()
    pressed = []
    m = SpaceMouse(pressed.append, fd=r, clock=clock)
    try:
        def sent(*reports):
            for report in reports:
                m.report(report)
            return np.round(m.twist(), 2).tolist()
        # cap pushed away from the operator (device y negative): forward; the same for the other axes
        assert sent(struct.pack("<B3h", 1, 0, -350, 0)) == [1, 0, 0, 0, 0, 0]
        assert sent(struct.pack("<B3h", 1, 350, 0, 0)) == [0, -1, 0, 0, 0, 0]
        assert sent(struct.pack("<B3h", 1, 0, 0, -350)) == [0, 0, 1, 0, 0, 0]
        # turned clockwise seen from above: right, which is negative about the upward axis
        assert sent(struct.pack("<B3h", 1, 0, 0, 0), struct.pack("<B3h", 2, 0, 0, 350)) == [0, 0, 0, 0, 0, -1]
        # newer models: both in one report
        assert sent(struct.pack("<B6h", 1, 0, -500, 0, 0, -350, 0)) == [1, 0, 0, 1, 0, 0]
        assert sent(struct.pack("<B6h", 1, 20, -20, 20, 0, 0, 0)) == [0] * 6  # resting hand
        sent(struct.pack("<B3h", 1, 0, -350, 0))
        clock.t += 0.5
        assert not m.twist().any()  # silence stops the hand
        for state in (1, 1, 0, 2, 3, 0):
            m.report(bytes([3, state, 0]))
        assert pressed == ["1", "2", "1"]
    finally:
        os.close(w)
        m.close()


# IK and command line ------------------------------------------------------------------------------------------------
def test_ik_reaches_reachable_poses(model):
    ik, rng = ArmIK(model), np.random.default_rng(1)
    for _ in range(50):
        q = 0.6 * rng.uniform(model.lower, model.upper)
        goal = model.forward(q)
        sol = ik.solve(*goal, q + rng.normal(0, 0.1, 14))
        assert sol is not None and np.all(sol >= model.lower) and np.all(sol <= model.upper)
        assert max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(model.forward(sol), goal)) < 0.015


def test_real_robot_needs_explicit_arguments():
    args = parse_args([])
    assert not (args.real or args.base or args.hands) and args.input == "keys"
    for bad in (["--real"], ["--real", "--interface", "x", "--input", "demo"], ["--arm-speed", "10"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


# clearance ----------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def gap(model):
    return Clearance(model)


def test_clearance_is_never_optimistic(model, gap):
    """Against the real meshes: no arm or hand vertex is closer to base, column or floor than the spheres claim."""
    import mujoco
    m = mujoco.MjSpec.from_file(FULL_URDF).compile()
    d = mujoco.MjData(m)
    adr = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    arm, lift_adr = [adr(n) for n in ARM_JOINTS], [adr("lift_stage1_joint"), adr("lift_stage2_joint")]
    parts = []
    for g in range(m.ngeom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        if any(s in body for s in ("elbow", "wrist", "_hand_")) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            verts = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            parts.append((g, verts[::max(1, len(verts) // 150)]))
    rng, worst = np.random.default_rng(0), 1.0
    for _ in range(300):
        q, lift = rng.uniform(model.lower, model.upper), rng.uniform(0, 0.4)
        d.qpos[arm], d.qpos[lift_adr] = q, lift / 2
        mujoco.mj_kinematics(m, d)
        v = np.vstack([p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, p in parts])
        out = np.maximum(BOXES[:, None, 0] - v, v - BOXES[:, None, 1])
        box = np.linalg.norm(np.maximum(out, 0), axis=2) + np.minimum(out.max(axis=2), 0)
        true = min(box.min(), v[:, 2].min())
        if true > 0:
            worst = min(worst, true - gap.distance(q, lift))
    assert worst > -0.02, worst  # any optimism has to stay inside the 3 cm margin


def test_arms_stop_above_the_base_when_the_lift_is_low(model, gap, clock):
    for lift, arrives in ((0.0, False), (gap.lowest_lift(REST), True)):
        rig = ArmRig(model, clock)
        rig.q[ARM_SLOTS] = READY
        rig.state(), rig.c.engage()
        rig.c.allows = lambda a, b: gap.allows(a, lift, b, lift)
        rig.c.start()
        rig.c.rest_pose = REST
        path = rig.run(4.0, target=REST)
        assert np.allclose(path[-1], REST, atol=1e-3) == arrives and rig.c.blocked != arrives
        assert min(gap.distance(q, lift) for q in path[::20]) >= min(MARGIN, gap.distance(READY, lift)) - 1e-6
        if not arrives:  # and it can move away again
            assert np.allclose(rig.run(4.0, target=READY)[-1], READY, atol=1e-3)


def test_lift_stops_before_hanging_arms_reach_the_base(clock, gap):
    b, _ = base(clock)
    b.may_lower = lambda h: gap.allows(REST, h, REST, h - 0.01)
    h = 0.4
    for _ in range(2000):
        clock.t += 0.02
        b.on_velocity(0, 0, 0), b.on_height(h * 1000), b.on_alarm(200, 0), b.command(BaseCommand(lift=-0.04))
        h += b.step(0.02)[1] * 0.08 * 0.02
    assert b.lift_blocked and gap.lowest_lift(REST) - 0.011 <= h <= gap.lowest_lift(REST) + 0.02
    b.command(BaseCommand(lift=0.04))
    assert b.step(0.02)[1] > 0


def test_body_and_arm_gaps_are_never_optimistic(model, gap):
    """Against the real meshes, like above: torso, head and lift bracket, and the arms against each other."""
    import mujoco
    m = mujoco.MjSpec.from_file(FULL_URDF).compile()
    d = mujoco.MjData(m)
    arm = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
    parts = {"left": [], "right": [], "body": []}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        k = m.geom_dataid[g]
        verts = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        if any(s in body for s in ("elbow", "wrist", "_hand_")):
            parts[body.split("_")[0]].append((g, verts[::max(1, len(verts) // 500)]))
        elif body in ("waist_yaw_link", "lift_stage2_link", "head_pitch_Link", "head_yaw_Link"):
            parts["body"].append((g, verts[::max(1, len(verts) // 6000)]))
    points = lambda name: np.vstack([p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, p in parts[name]])
    mujoco.mj_kinematics(m, d)
    body = cKDTree(points("body"))  # does not move: waist and head stay at zero
    rng, worst = np.random.default_rng(0), np.ones(3)
    for i in range(400):
        q = rng.uniform(model.lower, model.upper)
        if i % 2:  # elbows at the body, where it is tight
            q[[1, 8]] = rng.uniform(-0.2, 0.15, 2) * (1, -1)
        d.qpos[arm] = q
        mujoco.mj_kinematics(m, d)
        left, right = points("left"), points("right")
        near = lambda tree, p: tree.query(p, distance_upper_bound=0.1)[0].min()  # farther away does not matter
        true = np.array([near(body, left), near(body, right), near(cKDTree(left), right)])
        worst = np.minimum(worst, true - np.maximum(gap.gaps(q, 0.45)[2:], 0))
    print("\nworst optimism, left-body, right-body, arm-arm:", worst.round(3))
    assert worst[:2].min() > -BODY_MARGIN and worst[2] > -MARGIN, worst


def test_way_down_avoids_the_body(model, gap):
    over_the_chest = np.array([-0.9, 0.0, -1.2, -0.3, 0, 0, 0, *READY[7:]])
    assert gap.clear_path(READY, REST, 0.45) and gap.clear_path(REST, READY, 0.45)
    assert not gap.clear_path(READY, over_the_chest * 1.3, 0.45)
