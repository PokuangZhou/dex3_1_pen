"""Robot facts for the R1-A7-D. Sources are Unitree's own R1-D code (unitree_robotskills, unitree_sim_isaaclab)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XR_TELEOPERATE = os.path.join(ROOT, "third_party", "xr_teleoperate")
FULL_URDF = os.path.join(ROOT, "assets", "generated", "r1_a7_d_dex3.urdf")
UPPER_URDF = os.path.join(ROOT, "assets", "generated", "r1_a7_d_upper.urdf")

REAL_DOMAIN = 0
SIM_DOMAIN = int(os.environ.get("R1D_SIM_DOMAIN", "1"))  # another number runs a second, separate simulator
assert SIM_DOMAIN != REAL_DOMAIN

# rt/lowcmd and rt/lowstate slots -------------------------------------------------------------------------------------
NUM_SLOTS = 35
LIFT_SLOT = 12  # The lift column (height = q * 0.00382 m/rad). NEVER commanded through rt/lowcmd.
WAIST_SLOT = 13
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_JOINTS = [f"{side}_{j}_joint" for side in ("left", "right") for j in _ARM]
ARM_SLOTS = list(range(15, 29))  # left 15-21, right 22-28
HEAD_SLOTS = [29, 30]  # pitch, yaw
SLOT_JOINT = {WAIST_SLOT: "waist_yaw_joint", 29: "head_pitch_joint", 30: "head_yaw_joint",
              **dict(zip(ARM_SLOTS, ARM_JOINTS))}
COMMANDED_SLOTS = sorted(SLOT_JOINT)

# (kp, kd) as in Unitree's R1-D driver
_ARM_GAINS = [(100.0, 2.0)] * 4 + [(50.0, 2.0)] * 3
GAINS = {**dict(zip(ARM_SLOTS, _ARM_GAINS * 2)), WAIST_SLOT: (100.0, 3.0), 29: (50.0, 2.0), 30: (10.0, 0.1)}
# Forearms forward, elbows slightly out: a good place to start working from
READY_ARM = {"left": [-0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0], "right": [-0.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0]}
GRAVITY_TORQUE_MAX = [15.0] * 4 + [4.0] * 3  # N m, caps a wrong model

# Dex3-1, in the order of the hand's own motors -----------------------------------------------------------------------
HAND_JOINTS = {s: [f"{s}_hand_{j}_joint" for j in
                   ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")]
               for s in ("left", "right")}
HAND_GAINS = (1.5, 0.2)

# Base and lift, rt/cmd_vel, normalized to [-1, 1] ---------------------------------------------------------------------
# Unitree gives 1.0 m/s and 1.2 rad/s at full scale; one of its robots measured 0.87 and 0.785. Using the larger
# numbers means the robot can only be slower than asked, never faster.
BASE_MPS_FULL, BASE_RPS_FULL, LIFT_MPS_FULL = 1.0, 1.2, 0.08
TURN_SIGN = -1.0  # on the real robot a positive angular.z turns RIGHT (Unitree's Isaac simulator does the opposite)
ALARM_SOURCE = 200
ALARM_NOT_HOMED, ALARM_LOWER, ALARM_UPPER, ALARM_STALL = 1, 2, 4, 8
LIFT_MAX_M = 0.84
LIFT_RAD_TO_M = 0.00382
