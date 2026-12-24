# Unitree Dex3-1 right hand

Meshes, kinematics, joint ranges, torque limits and inertials come from Unitree's
[unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/dexterous_hand_description/dex3_1)
(`dex3_1_r.urdf`, commit `743b282fe037feace1e4a4b7e3439fbbdb16c4b6`), BSD 3-Clause, see [LICENSE](LICENSE).

`xmls/dex3_right.xml` restates the URDF as MJCF. The index and middle finger meshes are
byte-identical upstream, so one copy of each (`right_hand_finger_0/1_link.STL`) serves both.
Joints are listed in the motor order of Unitree's right-hand DDS messages: thumb 0-2,
index 0-1, middle 0-1.

Not from Unitree, and not measured on a real hand:

- **Servo gains** `kp = 1.5`, `kd = 0.15`: inside the range of Unitree's own examples
  (`kp` 0.5-1.5, `kd` 0.1-0.2).
- **Joint armature, damping and friction loss**: estimates.
- **Fingertip pads**: a 6 mm sphere on each distal link for the rounded tactile fingertip.
- **Contact stiffness and friction**.
- **Wrist collision shapes**: the R1D forearm behind the palm with its wrist joints at zero.
