# Dex3-1 pen spinning

One right Unitree Dex3-1 hand, arm locked with the palm facing up, learns to turn a 160 mm pen about the palm normal. Training uses [mjlab](https://github.com/mujocolab/mjlab), MuJoCo Warp and PPO. There is no recorded motion for this hand, so the policy learns from a reward for net rotation and starts each episode from a stored stable grasp.

> **Status:** the code runs, but no policy has been trained yet, and there is no code for the real hand. Servo gains, joint friction, armature and contact friction are [estimates](src/wuji_mjlab/assets/robots/unitree_dex3/SOURCE.md); measure them before running a policy on hardware.

## Set up on NVIDIA Brev

Use one GPU with at least 24 GB of memory and Ubuntu 22.04 or later. With the [Brev CLI](https://docs.nvidia.com/brev/) installed and logged in on your computer:

```bash
brev search --min-vram 24                        # GPUs and hourly prices
brev create dex3 --gpu-name <name> --stoppable   # billing starts here
brev refresh                                     # adds "dex3" to your SSH config
ssh dex3
```

On the instance, work in `~/workspace`, the only folder that [survives a stop](https://docs.nvidia.com/brev/cli/instance-management):

```bash
mkdir -p ~/workspace && cd ~/workspace
git clone https://github.com/PokuangZhou/dex3_1_pen
cd dex3_1_pen
bash scripts/brev/setup.sh
```

The script installs the system libraries and the locked environment, runs the tests and finishes with three training iterations at full size. If those run out of GPU memory, add `env.scene.num_envs=8192` to the training commands.

## Train

Work inside `tmux` so that training survives a lost connection:

```bash
export PATH="$HOME/.pixi/bin:$PATH"
tmux new -s train        # detach: Ctrl+B, D; return: tmux attach -t train
```

**Stage 1: turn the pen under nominal physics.**

```bash
pixi run train --task UnitreeDex3_PenSpin_Nominal \
  --agent.max-iterations 3000 agent.run_name=nominal
```

To watch it, start TensorBoard in a second SSH session, then forward the port from your computer and open <http://localhost:6006>:

```bash
pixi run tensorboard --logdir logs/rsl_rl --port 6006   # on the instance
brev port-forward dex3 --port 6006:6006                 # on your computer
```

| Curve | Meaning |
|---|---|
| `Metrics/spin/full_turn` | Share of episodes that completed a full turn |
| `Metrics/spin/turns`, `Metrics/spin/rpm` | Net turns per episode and mean speed; the command is 7.6–15.3 rpm |
| `Episode_Metrics/supported_share` | Share of time with at least two digits on the pen |
| `Episode_Termination/pen_dropped`, `pen_tilted` | Episodes that ended early |

Go on to stage 2 only when most episodes complete a full turn and two digits hold the pen most of the time. If `turns` stays low while episodes last the full 20 s, the policy has learned to hold the pen without turning it. In that case raise the spin reward, for example `env.rewards.spin.weight=10`, and start stage 1 again.

**Stage 2: continue with randomization.** This starts from the newest stage 1 checkpoint and adds varied friction, mass, size, servo gains and sensor errors. Pushes on the pen begin at 40% of the total iterations, stage 1 included, and reach full strength at 80%.

```bash
pixi run train --task UnitreeDex3_PenSpin \
  --agent.resume True --agent.load-run '.*_nominal' --agent.load-checkpoint 'model_.*' \
  --agent.max-iterations 5000 agent.run_name=randomized
```

An interrupted run continues the same way: use its own task and `--agent.load-run '.*_<run name>'`, and set `--agent.max-iterations` to the iterations that are left. Checkpoints are saved every 250 iterations under `logs/rsl_rl/unitree_dex3_pen_spin/`.

## Watch and export a policy

```bash
CHECKPOINT="logs/rsl_rl/unitree_dex3_pen_spin/<run>/model_<N>.pt"
MUJOCO_GL=egl pixi run play --task UnitreeDex3_PenSpin --checkpoint-file "$CHECKPOINT" \
  --video True --video-length 1000 --video-width 1280 --video-height 720 --viewer viser
pixi run export-onnx "$CHECKPOINT"
```

`play` uses the nominal hand and pen, writes the video to `<run>/videos/play/` and keeps a browser viewer open on port 8080 until you press Ctrl+C. The export writes `policy.onnx` and `config.json` with the joint order, action scale, target-error limit and servo gains.

## Copy the results and stop paying

On your computer:

```bash
rsync -az dex3:workspace/dex3_1_pen/logs/ logs/
brev stop dex3      # keeps ~/workspace; "brev delete dex3" erases everything
```

Check the Brev console afterwards: a stopped instance can still be charged for storage.

## The task

| | |
|---|---|
| Task IDs | `UnitreeDex3_PenSpin_Nominal`: nominal hand and pen, exact pen pose, no disturbances<br>`UnitreeDex3_PenSpin`: randomized hand and pen, camera model, disturbances |
| Pen | 160 mm long, 14.9 mm shaft, 21 g, with ArUco tag ends |
| Actions | 7 joint-target increments at 50 Hz: up to 0.06 rad per step for `thumb_0`, 0.12 rad for the others. The target stays within 0.5 rad of the measured joint angle, which limits the servo's position torque to 0.75 N·m |
| Observations | Commanded direction and rate, joint positions, velocities and servo errors, pen position and shaft direction, last action; five steps of history |
| Main reward | Newly turned angle, up to the commanded 0.8–1.6 rad/s. Angle turned back must be regained before it counts again, so rocking the pen earns nothing |
| Other rewards | Pen centred and level, at least two digits touching. Penalties for hard contact, wrist contact, fast pen motion, torque and dropping |
| Episode end | 20 s, pen more than 70 mm from the centre of the grasp, or pen tilted by more than 50° |

The pen turns counterclockwise seen from in front of the palm. To train the other direction, add `env.commands.spin.directions=[-1]`. Joints are ordered as in Unitree's right-hand messages: thumb 0–2, index 0–1, middle 0–1.

`src/wuji_mjlab/tasks/pen_spin/config/unitree_dex3/grasp_bank.npz` holds 320 start grasps for each of 12 pen headings, so training sees every phase of a turn from the first iteration. Left untouched in simulation, about 5% of them slip out within two seconds. After changing the hand, pen or contact model, rebuild the bank with `pixi run dex3-grasp-bank` (a few minutes on the CPU); the task warns when it no longer matches.

## Origin and license

This is a reduced and modified copy of [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) v2026.12.8 by Wuji Technology, Apache 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The WUJI Hand tasks and all deployment code were removed. The Dex3-1 hand, the reference-free task and the grasp search were added, and the shared training, export and pen code was adapted. The hand model comes from Unitree Robotics under the [BSD 3-Clause license](src/wuji_mjlab/assets/robots/unitree_dex3/LICENSE).
