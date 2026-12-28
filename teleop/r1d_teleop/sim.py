"""MuJoCo simulator of the R1-A7-D with Dex3-1 hands, speaking the robot's DDS topics on domain 1.

    python -m r1d_teleop.sim [--view]

It is for testing the control software, not contact physics: nothing collides, wheels and lift follow their speed
commands directly, and masses and gains are approximate. Topic behaviour follows Unitree's R1-D code. If anyone
enables slot 12 of rt/lowcmd, the lift moves to that position: whether the real robot does this is unknown, so the
simulator assumes the worst.
"""
import argparse
import signal
import threading
import time

import mujoco
import numpy as np

from .constants import (ALARM_LOWER, ALARM_SOURCE, ALARM_UPPER, BASE_MPS_FULL, BASE_RPS_FULL, FULL_URDF, HAND_JOINTS,
                        LIFT_MAX_M, LIFT_MPS_FULL, LIFT_RAD_TO_M, LIFT_SLOT, NUM_SLOTS, SIM_DOMAIN, SLOT_JOINT,
                        TURN_SIGN)

DT = 0.001
MODE_MACHINE = 5         # arbitrary; the controller must echo it
CMD_VEL_TIMEOUT_S = 0.6  # the robot stops the wheels by itself after this
FINGERS = ("thumb", "middle", "index")
GUIDED = ("base_x", "base_y", "base_yaw", "lift_stage1_joint", "lift_stage2_joint")
GUIDED_KP = np.array([2e4, 2e4, 2e3, 5e4, 5e4])
GUIDED_KD = np.array([4e3, 4e3, 4e2, 4e3, 4e3])


class Sim:
    """Physics only; SimBridge below adds DDS."""

    def __init__(self, lift=0.45):
        spec = mujoco.MjSpec.from_file(FULL_URDF)
        spec.option.timestep = DT
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        for g in spec.geoms:
            g.contype = g.conaffinity = 0
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], rgba=[0.75, 0.78, 0.8, 1],
                                contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[1, 1, 3], dir=[-0.3, -0.3, -1])
        for j in spec.joints:
            hand = "_hand_" in j.name
            j.armature = 0.001 if hand else 0.02
            j.damping = [0.01 if hand else 0.2, 0, 0]
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        qadr = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
        vadr = lambda n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
        effort = lambda n: 60.0 if "shoulder_pitch" in n or "shoulder_roll" in n or "waist" in n else (
            10.0 if "wrist_pitch" in n or "wrist_yaw" in n else 33.0)
        self.slots = np.array(sorted(SLOT_JOINT))
        names = [SLOT_JOINT[s] for s in self.slots]
        hand_names = HAND_JOINTS["left"] + HAND_JOINTS["right"]
        self.q_guided, self.v_guided = np.array([qadr(n) for n in GUIDED]), np.array([vadr(n) for n in GUIDED])
        self.q_body, self.v_body = np.array([qadr(n) for n in names]), np.array([vadr(n) for n in names])
        self.q_hand, self.v_hand = np.array([qadr(n) for n in hand_names]), np.array([vadr(n) for n in hand_names])
        self.effort = np.array([effort(n) for n in names])
        self.lock = threading.Lock()
        n = len(self.slots)
        self.body_cmd = {k: np.zeros(n) for k in ("q", "dq", "tau", "kp", "kd")}
        self.body_cmd["kd"][:] = 2.0  # limp but damped until someone takes control
        self.hand_cmd = {"q": np.zeros(14), "kp": np.zeros(14), "kd": np.full(14, 0.05)}
        self.lift_slot_target = None  # set when somebody enables slot 12
        self.vel_cmd, self.vel_stamp = np.zeros(3), -np.inf
        self.pose = np.zeros(3)  # x, y, yaw the wheels have driven to
        self.lift = float(lift)
        self.velocity = np.zeros(3)  # forward, lift, turn (physical, turn + = left)
        # start with the arms hanging, like a robot that has just been switched on
        for side, s in (("left", 1), ("right", -1)):
            self.data.qpos[qadr(f"{side}_elbow_joint")] = 1.35
            self.data.qpos[qadr(f"{side}_shoulder_roll_joint")] = 0.12 * s
        self.data.qpos[qadr("waist_yaw_joint")] = 0.05
        self.data.qpos[qadr("lift_stage1_joint")] = self.data.qpos[qadr("lift_stage2_joint")] = self.lift / 2
        mujoco.mj_forward(m, self.data)

    def step(self, now):
        """Advance by DT."""
        d = self.data
        with self.lock:
            fwd, lift, turn = self.vel_cmd if now - self.vel_stamp < CMD_VEL_TIMEOUT_S else (0.0, 0.0, 0.0)
            v = np.array([fwd * BASE_MPS_FULL, lift * LIFT_MPS_FULL, TURN_SIGN * turn * BASE_RPS_FULL])
            if self.lift_slot_target is not None:
                v[1] = np.clip((self.lift_slot_target - self.lift) * 5, -LIFT_MPS_FULL, LIFT_MPS_FULL)
            new_lift = np.clip(self.lift + v[1] * DT, 0.0, LIFT_MAX_M)
            v[1] = (new_lift - self.lift) / DT
            self.lift, self.velocity = new_lift, v
            self.pose += np.array([v[0] * np.cos(self.pose[2]), v[0] * np.sin(self.pose[2]), v[2]]) * DT
            b, h = self.body_cmd, self.hand_cmd
            body = b["tau"] + b["kp"] * (b["q"] - d.qpos[self.q_body]) + b["kd"] * (b["dq"] - d.qvel[self.v_body])
            hand = h["kp"] * (h["q"] - d.qpos[self.q_hand]) - h["kd"] * d.qvel[self.v_hand]
        goal = np.array([*self.pose, self.lift / 2, self.lift / 2])
        goal_v = np.array([v[0] * np.cos(self.pose[2]), v[0] * np.sin(self.pose[2]), v[2], v[1] / 2, v[1] / 2])
        f = d.qfrc_applied
        f[:] = 0
        f[self.v_guided] = (d.qfrc_bias[self.v_guided] + GUIDED_KP * (goal - d.qpos[self.q_guided])
                            + GUIDED_KD * (goal_v - d.qvel[self.v_guided]))
        f[self.v_body] = np.clip(body, -self.effort, self.effort)
        f[self.v_hand] = np.clip(hand, -1.4, 1.4)
        mujoco.mj_step(self.model, d)

    def alarm_bits(self):
        return ALARM_LOWER if self.lift <= 0.001 else (ALARM_UPPER if self.lift >= LIFT_MAX_M - 0.001 else 0)

    def on_lowcmd(self, msg):
        if msg.mode_machine != MODE_MACHINE:
            return
        with self.lock:
            for i, slot in enumerate(self.slots):
                m = msg.motor_cmd[slot]
                on = m.mode == 1
                for key in self.body_cmd:
                    self.body_cmd[key][i] = getattr(m, key) if on else 0.0
            m = msg.motor_cmd[LIFT_SLOT]
            self.lift_slot_target = m.q * LIFT_RAD_TO_M if m.mode == 1 and m.kp > 0 else None

    def on_cmd_vel(self, msg):
        with self.lock:
            self.vel_cmd = np.clip([msg.linear.x, msg.linear.z, msg.angular.z], -1, 1)
            self.vel_stamp = time.monotonic()

    def on_hand(self, side, msg):
        o = 0 if side == "left" else 7
        with self.lock:
            for i in range(7):
                m = msg.motor_cmd[i]
                self.hand_cmd["q"][o + i], self.hand_cmd["kp"][o + i], self.hand_cmd["kd"][o + i] = m.q, m.kp, m.kd


class SimBridge:
    def __init__(self, sim, interface="lo"):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl import default as msgs
        from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Point32_, Twist_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import Error_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_, LowCmd_, LowState_
        ChannelFactoryInitialize(SIM_DOMAIN, interface)
        self.sim, self.pubs, self.subs = sim, {}, []
        for topic, kind in (("rt/lowstate", LowState_), ("rt/state_vel", Twist_), ("rt/height_state", Point32_),
                            ("rt/height_alarm", Error_), ("rt/dex3/left/state", HandState_),
                            ("rt/dex3/right/state", HandState_)):
            self.pubs[topic] = ChannelPublisher(topic, kind)
            self.pubs[topic].Init()
        for topic, kind, fn in (("rt/lowcmd", LowCmd_, sim.on_lowcmd), ("rt/cmd_vel", Twist_, sim.on_cmd_vel),
                                ("rt/dex3/left/cmd", HandCmd_, lambda m: sim.on_hand("left", m)),
                                ("rt/dex3/right/cmd", HandCmd_, lambda m: sim.on_hand("right", m))):
            sub = ChannelSubscriber(topic, kind)
            sub.Init(fn, 1)
            self.subs.append(sub)
        self.low, self.twist = msgs.unitree_hg_msg_dds__LowState_(), msgs.geometry_msgs_msg_dds__Twist_()
        self.point, self.error = msgs.geometry_msgs_msg_dds__Point32_(), msgs.unitree_go_msg_dds__Error_()
        self.hand = msgs.unitree_hg_msg_dds__HandState_()
        self.low.mode_machine, self.error.source = MODE_MACHINE, ALARM_SOURCE

    def publish_body(self):
        s = self.sim
        for slot, q, dq in zip(s.slots, s.data.qpos[s.q_body], s.data.qvel[s.v_body]):
            self.low.motor_state[slot].q, self.low.motor_state[slot].dq = float(q), float(dq)
        self.low.motor_state[LIFT_SLOT].q = s.lift / LIFT_RAD_TO_M
        self.pubs["rt/lowstate"].Write(self.low)

    def publish_rest(self):
        s = self.sim
        self.twist.linear.x = float(s.velocity[0] / BASE_MPS_FULL)
        self.twist.linear.z = float(s.velocity[1] / LIFT_MPS_FULL)
        self.twist.angular.z = float(TURN_SIGN * s.velocity[2] / BASE_RPS_FULL)
        self.pubs["rt/state_vel"].Write(self.twist)
        self.point.z = s.lift * 1000.0
        self.pubs["rt/height_state"].Write(self.point)
        self.error.state = s.alarm_bits()
        self.pubs["rt/height_alarm"].Write(self.error)
        for o, side in ((0, "left"), (7, "right")):
            for i, q in enumerate(s.data.qpos[s.q_hand[o:o + 7]]):
                self.hand.motor_state[i].q = float(q)
            self.pubs[f"rt/dex3/{side}/state"].Write(self.hand)

    def run(self, stop=lambda: False, on_frame=None):
        """Real-time loop: physics at 1 kHz, rt/lowstate at 200 Hz, everything else at 50 Hz."""
        tick, start = 0, time.monotonic()
        while not stop():
            for _ in range(5):
                self.sim.step(time.monotonic())
            tick += 1
            self.publish_body()
            if tick % 4 == 0:
                self.publish_rest()
                if on_frame:
                    on_frame()
            behind = start + tick * 5 * DT - time.monotonic()
            if behind > 0:
                time.sleep(behind)
            elif behind < -0.5:  # cannot keep up; do not try to catch up in a burst
                start = time.monotonic() - tick * 5 * DT


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--view", action="store_true", help="open the 3D window")
    p.add_argument("--interface", default="lo", help="DDS network interface (default lo: this computer only)")
    p.add_argument("--lift", type=float, default=0.45, help="lift height at the start, 0 to 0.84 m (default 0.45)")
    args = p.parse_args()
    sim = Sim(args.lift)
    bridge = SimBridge(sim, args.interface)
    print(f"simulator running on DDS domain {SIM_DOMAIN}, Ctrl+C to stop", flush=True)
    stop = threading.Event()  # finish the current step before leaving: an interrupted 3D window crashes
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    if args.view:
        import mujoco.viewer
        others = set(threading.enumerate())
        with mujoco.viewer.launch_passive(sim.model, sim.data) as view:
            bridge.run(stop=lambda: stop.is_set() or not view.is_running(), on_frame=view.sync)
        for t in set(threading.enumerate()) - others:  # leaving before the window has closed crashes
            t.join(5.0)
    else:
        bridge.run(stop=stop.is_set)


if __name__ == "__main__":
    main()
