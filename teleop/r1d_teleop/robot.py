"""The R1-A7-D as one object: DDS topics on one side, ArmController, HandController and BaseController on the other."""
import json
import subprocess
import time

import numpy as np
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import (geometry_msgs_msg_dds__Twist_, unitree_hg_msg_dds__HandCmd_,
                                        unitree_hg_msg_dds__LowCmd_)
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Point32_, Twist_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import Error_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_, LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

from .arm import ArmController
from .base import BaseController
from .clearance import MARGIN, Clearance
from .constants import (COMMANDED_SLOTS, GAINS, HAND_GAINS, NUM_SLOTS, READY_ARM, REAL_DOMAIN, SIM_DOMAIN,
                        SLOT_JOINT)
from .hands import HandController
from .ik import ArmModel

# Hanging pose where gravity hardly loads the arms (see tests/test_offline.py), hands slightly away from the body.
TOO_HOT = 85  # deg C, motor temperature limit, as in Unitree's R1-D code
REST_ARM = {"left": [0.06, 0.1, 0.0, 1.43, 0.0, 0.0, 0.0], "right": [0.06, -0.1, 0.0, 1.43, 0.0, 0.0, 0.0]}


def interface_problem(name):
    """Why this network interface cannot be connected to the robot, or None."""
    out = subprocess.run(["ip", "-j", "addr"], capture_output=True, text=True, check=True).stdout
    interfaces = {i["ifname"]: i for i in json.loads(out)}
    if name not in interfaces:
        return f"there is no network interface {name!r}; this computer has: {', '.join(interfaces)}"
    if "LOWER_UP" not in interfaces[name]["flags"]:
        return f"{name} has no link: is the cable plugged in at both ends, and the robot switched on?"
    if not any(a["local"].startswith("192.168.123.") for a in interfaces[name]["addr_info"]):
        return f"{name} has no address 192.168.123.x, so it cannot reach the robot"
    return None


def motor_problem(state):
    """The first faulty or overheated motor among those we command, or None."""
    for slot in COMMANDED_SLOTS:
        m = state.motor_state[slot]
        if m.motorstate:
            return f"motor fault: {SLOT_JOINT[slot]} reports code {m.motorstate}"
        if max(m.temperature) >= TOO_HOT:
            return f"motor too hot: {SLOT_JOINT[slot]} at {max(m.temperature)} C"
    return None


def lowcmd_message(q, tau, mode_machine, crc):
    """LowCmd with only COMMANDED_SLOTS enabled; every other slot, the lift included, stays disabled and all zero."""
    msg = unitree_hg_msg_dds__LowCmd_()
    msg.mode_pr, msg.mode_machine = 0, mode_machine
    for i, slot in enumerate(COMMANDED_SLOTS):
        m = msg.motor_cmd[slot]
        m.mode, m.q, m.dq, m.tau = 1, float(q[i]), 0.0, float(tau[i])
        m.kp, m.kd = GAINS[slot]
    msg.crc = crc.Crc(msg)
    return msg


def hand_message(q):
    msg = unitree_hg_msg_dds__HandCmd_()
    for i, angle in enumerate(q):
        m = msg.motor_cmd[i]
        m.mode = (i & 0x0F) | (0x01 << 4)  # motor id, status "enabled", as in xr_teleoperate
        m.q, m.dq, m.tau = float(angle), 0.0, 0.0
        m.kp, m.kd = HAND_GAINS
    return msg


class Robot:
    def __init__(self, real=False, interface="lo", max_arm_speed=1.0, hands=False, base=False, only_arm=None):
        """Without `hands` or `base` (wheels and lift), nothing is ever sent to those parts. only_arm: "left" or "right";
        the other arm then holds the pose it is found in."""
        self.real, self.base_enabled = real, base
        ChannelFactoryInitialize(REAL_DOMAIN if real else SIM_DOMAIN, interface)
        self._channels, self._vendor_mode, self._crc = [], None, CRC()
        self._switcher = self.lowstate = None
        self.states = 0  # messages received
        self._foreign_stamp = -float("inf")  # last arm command sent by anybody; watched until we send our own
        self._foreign = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self._foreign.Init(self._on_foreign, 1)
        self.arm_model = ArmModel()
        # one per thread: they reuse their buffers
        self._arm_gap, self._lift_gap, self._gap = (Clearance(self.arm_model) for _ in range(3))

        lowcmd = self._pub("rt/lowcmd", LowCmd_)
        twist = self._pub("rt/cmd_vel", Twist_) if base else None
        self.arm = ArmController(self.arm_model, lambda q, tau, mm: lowcmd.Write(lowcmd_message(q, tau, mm, self._crc)),
                                 REST_ARM["left"] + REST_ARM["right"], max_arm_speed, allows=self._arms_may_move)
        if only_arm:
            self.arm.locked = np.repeat([only_arm != "left", only_arm != "right"], 7)
        # always there, because it also reports the lift height; it sends only after start()
        self.base = BaseController(lambda f, l, t: self._write_twist(twist, f, l, t), may_lower=self._lift_may_lower)
        self._sub("rt/lowstate", LowState_, self._on_lowstate)
        self._sub("rt/state_vel", Twist_, lambda m: self.base.on_velocity(m.linear.x, m.linear.z, m.angular.z))
        self._sub("rt/height_state", Point32_, lambda m: self.base.on_height(m.z))
        self._sub("rt/height_alarm", Error_, lambda m: self.base.on_alarm(m.source, m.state))
        self.hands = {}
        for side in ("left", "right") if hands else ():
            pub = self._pub(f"rt/dex3/{side}/cmd", HandCmd_)
            hand = self.hands[side] = HandController(side, lambda q, p=pub: p.Write(hand_message(q)))
            self._sub(f"rt/dex3/{side}/state", HandState_,
                      lambda m, h=hand: h.on_state([m.motor_state[i].q for i in range(7)]))

    def _on_lowstate(self, m):
        self.lowstate, self.states = m, self.states + 1
        self.arm.on_state([m.motor_state[i].q for i in range(NUM_SLOTS)], m.mode_machine, motor_problem(m))

    def _on_foreign(self, _):
        self._foreign_stamp = time.monotonic()

    def commanded_by_others(self, within=0.15):
        """Whether another program has sent arm commands in the last moments."""
        return time.monotonic() - self._foreign_stamp < within

    def _arms_may_move(self, q_old, q_new):
        lift = self.base.height() or 0.0  # unknown height: assume the lift is at the bottom, the worst case
        return self._arm_gap.allows(q_old, lift, q_new, lift)

    def _lift_may_lower(self, height):
        q = self.arm.setpoint()
        return self._lift_gap.allows(q, height, q, height - 0.01)

    def parking_path(self):
        """Poses to pass on the way down to the rest pose ([]: straight down), or None if the way is blocked."""
        q, rest, lift = self.arm.setpoint(), self.arm.parked(self.arm.rest_pose), self.base.height() or 0.0
        ready = self.arm.parked(READY_ARM["left"] + READY_ARM["right"])
        if self._gap.clear_path(q, rest, lift):
            return []
        if self._gap.clear_path(q, ready, lift) and self._gap.clear_path(ready, rest, lift):
            return [ready]
        return None

    def parking_lift(self):
        """None if the lift is high enough to lower the arms; otherwise the lift height (m) needed first."""
        rest = self.arm.rest_pose
        if self._gap.distance(rest, self.base.height() or 0.0) >= MARGIN:
            return None
        return self._gap.lowest_lift(rest)

    def _pub(self, topic, kind):
        ch = ChannelPublisher(topic, kind)
        ch.Init()
        self._channels.append(ch)
        return ch

    def _sub(self, topic, kind, handler):
        ch = ChannelSubscriber(topic, kind)
        ch.Init(handler, 1)
        self._channels.append(ch)

    @staticmethod
    def _write_twist(pub, forward, lift, turn):
        msg = geometry_msgs_msg_dds__Twist_()
        msg.linear.x, msg.linear.z, msg.angular.z = forward, lift, turn
        pub.Write(msg)

    def wait(self, timeout=5.0):
        """Wait for feedback. Arms are required; returns the names of other parts that are silent."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            missing = [f"{s} hand" for s, h in self.hands.items() if not h.ready]
            if self.base_enabled and self.base.problem():
                missing.append(f"base ({self.base.problem()})")
            if self.arm.ready and not missing and self.base.height() is not None:
                return []
            time.sleep(0.05)
        if not self.arm.ready:
            raise RuntimeError("no rt/lowstate: is the robot (or the simulator) running, and is the interface right?")
        return missing

    def engage(self):
        """Take over from Unitree's own controller. The arms hold the pose they are in."""
        if motor_problem(self.lowstate):
            raise RuntimeError(motor_problem(self.lowstate))
        if self.real:
            self._release_vendor_mode()
        time.sleep(0.3)
        if self.commanded_by_others():
            raise RuntimeError("another program is still sending arm commands (rt/lowcmd); stop it first")
        self._foreign.Close()
        self._foreign = None
        self.arm.engage()
        if self.base_enabled:
            self.base.start()
        for hand in self.hands.values():
            hand.start()

    def motion_mode(self):
        """Name of the robot's own motion mode, "" if none is active, None if it does not answer. Changes nothing."""
        if self._switcher is None:
            self._switcher = MotionSwitcherClient()
            self._switcher.SetTimeout(1.0)
            self._switcher.Init()
        code, mode = self._switcher.CheckMode()
        return (mode or {}).get("name", "") if code == 0 else None

    def _release_vendor_mode(self):
        end = time.monotonic() + 10.0
        while True:
            mode = self.motion_mode()
            if mode == "":
                return
            if mode:
                self._vendor_mode = mode
                self._switcher.ReleaseMode()
            if time.monotonic() > end:
                raise RuntimeError(f"could not release the robot's own motion mode ({mode or 'no answer'})")
            time.sleep(0.05)

    def hold(self):
        self.arm.hold()
        for hand in self.hands.values():
            hand.hold()

    def shutdown(self):
        """Stop the base, lower the arms, hand control back. Returns False if the arms did not reach the rest pose."""
        if self.base_enabled:
            self.base.close()
        for hand in self.hands.values():
            hand.close()
        parked = not self.arm.engaged or self.arm.park(self.parking_path() or ())
        self.arm.close()
        if self._vendor_mode:
            self._switcher.SelectMode(self._vendor_mode)
        if self._foreign:
            self._foreign.Close()
        for ch in self._channels:
            ch.Close()
        return parked
