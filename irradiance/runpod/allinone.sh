#!/usr/bin/env bash
# One shot: build COLMAP with CUDA, reconstruct House 1, densify, export.
# Writes one progress line per stage to /workspace/logs/RUN.log so it can be
# polled with a single short command and survives an SSH drop.
#
#   setsid bash /workspace/allinone.sh < /dev/null > /workspace/logs/stdout.log 2>&1 &
set -u

L=/workspace/logs/RUN.log
mkdir -p /workspace/logs
: > "$L"
say() { echo "$(date +%H:%M:%S) $*" >> "$L"; }

IN=/workspace/input/House1_S1
OUT=/workspace/out_gpu
CM=colmap                                   # replaced by the CUDA build if it lands

say "START"

# ---------------------------------------------------------------- CUDA build
export DEBIAN_FRONTEND=noninteractive
export PATH=/usr/local/cuda/bin:$PATH
if [ ! -x /workspace/colmap-cuda/bin/colmap ]; then
  say "BUILD_DEPS"
  apt-get update -qq >> /workspace/logs/build.log 2>&1
  apt-get install -y -qq git cmake ninja-build build-essential \
    libboost-all-dev libeigen3-dev libflann-dev libfreeimage-dev libmetis-dev \
    libgoogle-glog-dev libgtest-dev libsqlite3-dev libglew-dev \
    libcgal-dev libceres-dev colmap >> /workspace/logs/build.log 2>&1
  say "BUILD_DEPS_DONE rc=$?"

  say "BUILD_CLONE"
  rm -rf /workspace/colmap-src
  git clone --depth 1 -b 3.9.1 https://github.com/colmap/colmap.git \
    /workspace/colmap-src >> /workspace/logs/build.log 2>&1
  mkdir -p /workspace/colmap-src/build && cd /workspace/colmap-src/build
  say "BUILD_CMAKE"
  cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DCUDA_ENABLED=ON \
    -DCMAKE_CUDA_ARCHITECTURES=all-major -DGUI_ENABLED=OFF -DTESTS_ENABLED=OFF \
    -DCMAKE_INSTALL_PREFIX=/workspace/colmap-cuda >> /workspace/logs/build.log 2>&1
  say "BUILD_CMAKE_DONE rc=$?"
  say "BUILD_NINJA"
  ninja -j "$(nproc)" >> /workspace/logs/build.log 2>&1 && \
    ninja install >> /workspace/logs/build.log 2>&1
  say "BUILD_NINJA_DONE rc=$?"
fi

if [ -x /workspace/colmap-cuda/bin/colmap ]; then
  CM=/workspace/colmap-cuda/bin/colmap
  GPU=1
  say "USING_CUDA_COLMAP"
else
  CM=colmap
  GPU=0
  say "CUDA_BUILD_FAILED_USING_CPU"
fi

# ---------------------------------------------------------------- reconstruct
rm -rf "$OUT"; mkdir -p "$OUT/sparse" "$OUT/logs"
DB="$OUT/db.db"

for G in stills video; do
  [ -f "$IN/list_$G.txt" ] || continue
  $CM feature_extractor --database_path "$DB" --image_path "$IN/images" \
    --image_list_path "$IN/list_$G.txt" --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --SiftExtraction.use_gpu $GPU --SiftExtraction.max_image_size 2400 \
    --SiftExtraction.max_num_features 8192 \
    >> "$OUT/logs/feat.log" 2>&1
  say "FEATURES_$G rc=$?"
done

$CM exhaustive_matcher --database_path "$DB" --SiftMatching.use_gpu $GPU \
  --SiftMatching.guided_matching 1 >> "$OUT/logs/match.log" 2>&1
say "MATCH rc=$?"

$CM mapper --database_path "$DB" --image_path "$IN/images" \
  --output_path "$OUT/sparse" --Mapper.num_threads "$(nproc)" \
  --Mapper.min_num_matches 10 --Mapper.abs_pose_min_num_inliers 12 \
  >> "$OUT/logs/mapper.log" 2>&1
say "MAPPER rc=$?"

# pick the model with the most registered images
BEST=""; BESTN=0
for d in "$OUT"/sparse/*/; do
  [ -d "$d" ] || continue
  N=$($CM model_analyzer --path "$d" 2>&1 | grep -oP 'Registered images: \K[0-9]+' | head -1)
  N=${N:-0}
  say "MODEL $d registered=$N"
  if [ "$N" -gt "$BESTN" ]; then BESTN=$N; BEST=$d; fi
done
say "BEST $BEST n=$BESTN"
[ -z "$BEST" ] && { say "NO_MODEL"; say "ALLDONE"; exit 1; }

$CM model_analyzer --path "$BEST" >> "$L" 2>&1

# ---------------------------------------------------------------- georegister
$CM model_aligner --input_path "$BEST" --output_path "$OUT/sparse_geo" \
  --ref_images_path "$IN/geo_priors.txt" --ref_is_gps 0 \
  --alignment_type custom --robust_alignment 1 \
  --robust_alignment_max_error 6 >> "$OUT/logs/align.log" 2>&1
if [ -f "$OUT/sparse_geo/images.bin" ] || [ -f "$OUT/sparse_geo/images.txt" ]; then
  ALIGNED="$OUT/sparse_geo"; say "ALIGN_OK"
else
  ALIGNED="$BEST"; say "ALIGN_FAILED (s21 will align in python)"
fi

mkdir -p "$OUT/sparse_txt"
$CM model_converter --input_path "$ALIGNED" --output_path "$OUT/sparse_txt" \
  --output_type TXT >> "$OUT/logs/conv.log" 2>&1
say "TXT_EXPORT rc=$?"

# ---------------------------------------------------------------- dense
if [ "$GPU" = "1" ]; then
  $CM image_undistorter --image_path "$IN/images" --input_path "$ALIGNED" \
    --output_path "$OUT/dense" --output_type COLMAP --max_image_size 2000 \
    >> "$OUT/logs/dense.log" 2>&1
  say "UNDISTORT rc=$?"
  $CM patch_match_stereo --workspace_path "$OUT/dense" \
    --PatchMatchStereo.geom_consistency 1 --PatchMatchStereo.filter 1 \
    --PatchMatchStereo.max_image_size 2000 >> "$OUT/logs/dense.log" 2>&1
  say "PATCHMATCH rc=$?"
  $CM stereo_fusion --workspace_path "$OUT/dense" \
    --output_path "$OUT/dense/fused.ply" >> "$OUT/logs/dense.log" 2>&1
  say "FUSION rc=$?"
  $CM poisson_mesher --input_path "$OUT/dense/fused.ply" \
    --output_path "$OUT/dense/meshed.ply" --PoissonMeshing.trim 7 \
    >> "$OUT/logs/dense.log" 2>&1
  say "MESH rc=$?"
  ls -la "$OUT/dense/"*.ply >> "$L" 2>&1
else
  say "DENSE_SKIPPED_NO_CUDA"
fi

say "ALLDONE"
