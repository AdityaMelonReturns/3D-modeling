#!/usr/bin/env bash
# RunPod one-time setup. Target: Ubuntu 22.04 + CUDA pod.
#
#   bash setup.sh
#
# Installs COLMAP (CUDA), OpenMVS if available, and the Python deps the
# reconstruction stage needs. Everything lands in /workspace so it survives on a
# network volume -- pods are wiped on stop, volumes are not.
set -euo pipefail

WORK=${WORK:-/workspace}
mkdir -p "$WORK"/{input,output,logs}

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
  echo "!! no GPU visible -- dense MVS will fall back to CPU and be very slow"; }

echo "=== apt deps ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  colmap ffmpeg git cmake build-essential unzip rsync \
  libeigen3-dev libboost-all-dev libopencv-dev 2>&1 | tail -2

echo "=== COLMAP ==="
colmap -h 2>&1 | head -2 || { echo "!! colmap not on PATH"; exit 1; }
# CUDA support is what makes dense MVS viable; report it explicitly so a
# CPU-only build is caught now rather than six hours into a run.
if colmap patch_match_stereo -h 2>&1 | grep -qi "cuda"; then
  echo "    CUDA dense support: present"
else
  echo "    !! CUDA dense support NOT detected in this colmap build."
  echo "       Dense MVS will be unusably slow. Use the colmap/colmap:latest"
  echo "       docker image instead, or build from source with -DCUDA_ENABLED=ON."
fi

echo "=== python deps ==="
pip install -q --no-cache-dir numpy scipy pandas pillow opencv-python-headless trimesh pycolmap 2>&1 | tail -1

echo
echo "Setup complete. Workspace: $WORK"
echo "Next:  bash run_colmap.sh $WORK/input/House1_S1 $WORK/output/House1_S1"
