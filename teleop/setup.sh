#!/usr/bin/env bash
# Everything this project needs, from scratch: ./setup.sh   (about 7 GB, mostly PyTorch for the finger retargeting)
set -euo pipefail
unset PYTHONPATH LD_LIBRARY_PATH
cd "$(dirname "$0")"

fetch() {  # repository, commit
  [ -d "third_party/$1" ] || git clone "https://github.com/unitreerobotics/$1.git" "third_party/$1"
  git -C "third_party/$1" checkout -q "$2"
}
mkdir -p third_party
fetch xr_teleoperate 7e5026e
fetch unitree_sdk2_python 814556d
XR=third_party/xr_teleoperate/teleop
git -C third_party/xr_teleoperate submodule update --init --depth 1

ENV="$(conda info --base)/envs/r1d"
[ -x "$ENV/bin/python" ] || conda create -y -n r1d -c conda-forge python=3.10 pinocchio=3.1.0 numpy=1.26.4 libjpeg-turbo
PIP="$ENV/bin/python -m pip install"
$PIP -e third_party/unitree_sdk2_python
$PIP -e $XR/teleimager -e $XR/televuer
$PIP -e $XR/robot_control/dex-retargeting
$PIP -r third_party/xr_teleoperate/requirements.txt mujoco==3.17.0 pytest "params-proto==2.13.2"  # vuer 0.0.60 breaks with 3.x

# Camera input: RealSense driver and MediaPipe Pose. --no-deps, because MediaPipe would install a second OpenCV over the
# one that is there; the second line is the part of its requirements that is still missing.
$PIP --no-deps mediapipe==1.5.0 pyrealsense2==2.59.2.11152
$PIP --no-deps flatbuffers==25.12.19 sounddevice==0.5.6 cffi==2.1.1 pycparser==3.11 certifi
mkdir -p assets/models
for m in lite full; do
  [ -f "assets/models/pose_landmarker_$m.task" ] || curl -fL -o "assets/models/pose_landmarker_$m.task" \
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_$m/float16/latest/pose_landmarker_$m.task"
done

# Unitree's R1-D model (Apache-2.0)
URL=https://huggingface.co/datasets/unitreerobotics/unitree_sim_isaaclab_usds/resolve/main/assets/urdf/r1_d_description
if [ ! -f assets/r1_d/r1_d_with_dex1_1.urdf ]; then
  mkdir -p assets/r1_d/meshes
  curl -fL -o assets/r1_d/r1_d_with_dex1_1.urdf "$URL/r1_d_with_dex1_1.urdf"
  grep -o 'meshes/[A-Za-z0-9_]*\.STL' assets/r1_d/r1_d_with_dex1_1.urdf | grep -v Dex1 | sort -u |
    xargs -P 8 -I{} curl -sfL -o assets/r1_d/{} "$URL/{}"
fi
"$ENV/bin/python" tools/build_models.py

# Certificate for the headset connection
CERT="$HOME/.config/xr_teleoperate"
if [ ! -f "$CERT/cert.pem" ]; then
  mkdir -p "$CERT"
  openssl req -x509 -nodes -days 365 -newkey rsa:2048 -keyout "$CERT/key.pem" -out "$CERT/cert.pem" -subj /CN=r1d-teleop
  chmod 600 "$CERT/key.pem"
fi
echo "done. Try: ./run.sh sim --view"
