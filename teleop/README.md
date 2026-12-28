# R1-A7-D teleoperation

Python teleoperation for the Unitree R1-A7-D with keyboard, SpaceMouse or your own arms in front of a camera. By default **only the two arms move**; the
wheels, the lift and the Dex3-1 hands are never commanded unless you ask for them.

**Status: everything works in the simulator. On the real robot, the SpaceMouse has been used; camera input has not, and
it has been tested with video files only, not yet with a RealSense camera.**

## Try it

Run all commands in this folder. `setup.sh` needs conda; it downloads the robot model, the pose model and Unitree's code,
which are not part of this repository.

```bash
./setup.sh                  # once
./run.sh sim --view         # terminal 1: simulated robot
./run.sh teleop             # terminal 2: move the arms with the keyboard
./run.sh test               # all tests, about four minutes; close the simulator first
```

Press ENTER, hold H until the forearm points forward, then move the hand:

| Key (in the teleop terminal) | |
|---|---|
| ENTER | arms on / pause |
| 1 / 2 | use the left / right hand |
| W / S, A / D, R / F | hand forward / back, left / right, up / down |
| I / K, J / L, U / O | tip the fingers up / down, turn left / right, roll left / right |
| H (hold) | go to the ready pose, forearm forward |
| SPACE | stop everything and hold |
| Q | pause; Q again lowers the arms and quits |
| arrows, PAGE UP / DOWN | drive and turn, lift up / down (only with `--base`) |

Directions are the robot's own: "left" is the robot's left. Hold a key to move and let go to stop; a tap moves the hand
about 1 cm. A terminal repeats only the last key held, so there is one motion at a time.

| Option | |
|---|---|
| `--input spacemouse` | SpaceMouse moves the selected hand in all directions at once; the keys keep working |
| `--arm left` / `right` | only that arm moves; the other one is locked |
| `--hand-speed`, `--hand-turn` | speed of the hand, 0.1 m/s and 0.4 rad/s by default |
| `--base` | also control the wheels and the lift |
| `--hands` | also control the Dex3-1 hands (only `xr` and `demo` move fingers so far) |
| `--input demo`, `--input xr` | scripted motion (simulator only); headset hand tracking |

### SpaceMouse

If the program says it has no access, allow it once, then plug it in again:

```bash
sudo cp tools/70-spacemouse.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules
```

Its first two buttons select the left / right hand. ENTER, SPACE and Q stay on the keyboard. The axis directions follow
published device tables; check them in the simulator first.

### Your own arms, seen by a camera

A RealSense D435i (or any webcam) watches you; the robot's arms take the pose of yours, left for left. No calibration:
only the directions of your upper arms and forearms, relative to your own chest, are used. Colour picture only, no depth.

```bash
./run.sh camera                          # camera and skeleton only, no robot; press Q before you go on
./run.sh sim --view                      # terminal 1
./run.sh teleop --input vision           # terminal 2
```

Stand 1.5 to 3 m in front of the camera, chest towards it, visible from head to hips, nobody else in the picture. Press
ENTER, in the terminal or the camera window. Once both arms have been seen for three seconds without a break, the robot
moves slowly to your pose, then follows.

| What happens | What the robot does |
|---|---|
| ENTER, SPACE or Q | on / off, stop, off (Q again lowers the arms and quits) |
| one arm is hidden | that arm holds still, and comes back slowly |
| you leave the picture or turn away for 1 s, or the camera fails | arms off, until ENTER |
| you move faster than `--arm-speed` | it lags behind; 1 rad/s by default, at most 1.5 |

The window shows your skeleton (green: trusted, red: not) and the robot (white) with its target (orange). The robot's hand
stays in line with the forearm: wrists and fingers are not followed, and each hand stays on its own side of the body. The
delay is about a quarter of a second in the simulator.

| Option | |
|---|---|
| `--camera 0` | a webcam instead; or a video file, simulator only |
| `--pose-model lite` | faster, less accurate |
| `--no-window` | no camera window |

The tests of the whole program with camera input need a video of one person, visible from head to hips, who moves both
arms calmly: `R1D_TEST_CLIP=/path/to/video.mp4 ./run.sh test tests/test_vision_program.py`. They are skipped without it.

## How it fits together

```
input device ──Command──> teleop.py ──> arm.py   ──> rt/lowcmd (arms, waist, head)
 sources/jog.py <── keyboard.py          hands.py ──> rt/dex3/{left,right}/cmd   only with --hands
                <── spacemouse.py        base.py  ──> rt/cmd_vel (wheels, lift)  only with --base
 sources/vision.py <── retarget.py       robot.py joins them; sim.py plays the robot
                   <── camera.py (MediaPipe, its own process)
 sources/xr.py, demo.py (via ik.py)
```

Keyboard, SpaceMouse and camera share one IK step (`step_towards` in `ik.py`). To add a device, write a `Source` whose
`read()` returns a `Command` (see `command.py`), and add it to `--input` in `teleop.py`.

`third_party/xr_teleoperate` (Unitree) is used unmodified, for headset input and finger retargeting only. Its R1-A7 arm
controller and IK are **not** used, because they do not fit the "-D" robot:

- It commands `rt/lowcmd` slot 12 to zero at startup. On the R1-A7-D that slot is the lift.
- Its arm model has other forearm and wrist lengths and three times the wrist pitch range.

## Safety

Built in: speed limits; hold when commands or feedback stop or a motor reports a fault, with a restart only by ENTER; forearms and hands slow
down and stop before they reach the base, floor, torso, head or the other arm; arms are lowered before the program ends, also after Ctrl+C or
closing the terminal. It does not take over while another program sends arm commands. Without `--base` the program does not start when the lift is too low to lower the arms again.

Not built in: any check against tables, walls or people, or for the upper arms. **If the program crashes, the
computer goes to sleep or the network drops while the arms are raised, they fall.** The hardware emergency stop is the only real stop.

The arm model and the collision check assume that Dex3-1 hands are mounted, even when they are not controlled.

## Running on the robot

Connect the computer to the robot with an Ethernet cable (Unitree's own tools use DDS over the wire; over Wi-Fi they need
a forwarder on the robot). The computer's wired address must be 192.168.123.x with netmask 255.255.255.0, different from
the robot's own devices (.164 is its computer, .120 its lidar). `ip -br addr` shows the interface name.

```bash
./run.sh check --interface <port>        # looks at the robot, sends nothing to the motors
```

Continue only when it says "Ready." and the arm angles match what you see. Hanging arms read about 1.4 at the elbow and
near 0 elsewhere. Then, with someone at the emergency stop, free space around the robot and the lift at 0.45 m or higher:

```bash
./run.sh teleop --real --interface <port> --input spacemouse --arm right --arm-speed 0.3 --hand-speed 0.03 --hand-turn 0
```

1. Type `yes`. The robot's own motion mode is released (the arms are without power for about half a second) and the
   program holds the arms where they are. **Do not press ENTER yet.** Check that nothing moves, then press Q: the arms go
   to their hanging pose and the robot's own mode returns, which may move the arms itself.
2. Start again and press ENTER. Waist and head turn slowly to the front, if they are not there already.
3. Hold H until the forearm points forward, then push the SpaceMouse gently.
4. Leave out `--hand-turn 0` and raise the speeds once this works.

### With the camera

Only after the steps above work, and after the same command without `--real` does what you expect:

```bash
./run.sh teleop --real --interface <port> --input vision --arm right --arm-speed 0.3
```

You cannot be the one at the emergency stop: your arms are busy, and the robot copies what you do with them. Stay out of
its reach. To stop, somebody presses SPACE, or you turn away or walk out of the picture.

### Notes

`--arm right` locks the left arm: it holds the pose it was found in and is only moved at the end, if it was raised.

These come from Unitree's published code or are estimates, and need checking on your robot:

1. Wrist pitch range (0.52 rad here).
2. Dex3-1 mounting position (`DEX3_MOUNT_XYZ` in `tools/build_models.py`) is estimated.
3. With `--base`: turning direction (`TURN_SIGN` in `constants.py`); Unitree's robot code and its simulator disagree.
4. With `--hands`: order of the right hand's finger motors; index and middle may be swapped (xr_teleoperate contradicts
   itself).
