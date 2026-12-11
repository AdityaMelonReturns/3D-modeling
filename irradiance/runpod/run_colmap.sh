#!/usr/bin/env bash
# Full COLMAP reconstruction for one structure, georegistered to true north.
#
#   bash run_colmap.sh <INPUT_DIR> <OUTPUT_DIR> [--fast]
#
# INPUT_DIR is one of the data/sfm_input/<House>/<Structure> folders produced by
# src/s04_prepare_sfm.py. It must contain:
#   images/            frames, EXIF rotation already baked in
#   list_stills.txt    stills   -- one intrinsic group
#   list_video.txt     video    -- a DIFFERENT intrinsic group (optional)
#   geo_priors.txt     name X Y Z in local ENU metres, stills only
#
# The two image lists matter: stills and video frames come from different
# lenses. Sharing one camera model across them corrupts the bundle adjustment.
set -euo pipefail

IN=${1:?usage: run_colmap.sh <input_dir> <output_dir> [--fast]}
OUT=${2:?usage: run_colmap.sh <input_dir> <output_dir> [--fast]}
FAST=${3:-}

IMAGES="$IN/images"
DB="$OUT/database.db"
mkdir -p "$OUT"/{sparse,dense,logs}
LOG="$OUT/logs/run.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date -Is) reconstruction: $IN -> $OUT ==="
echo "images: $(ls "$IMAGES" | wc -l)"

MAXDIM=3200; [[ "$FAST" == "--fast" ]] && MAXDIM=1600

extract_group () {                 # $1 = list file, $2 = label
  local list="$1" label="$2"
  [[ -f "$list" ]] || return 0
  echo "--- features: $label ($(wc -l < "$list") images) ---"
  colmap feature_extractor \
    --database_path "$DB" --image_path "$IMAGES" \
    --image_list_path "$list" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --SiftExtraction.use_gpu 1 \
    --SiftExtraction.max_image_size "$MAXDIM" \
    --SiftExtraction.estimate_affine_shape 1 \
    --SiftExtraction.domain_size_pooling 1
}

# 1 -- features, one camera model per intrinsic group
extract_group "$IN/list_stills.txt" stills
extract_group "$IN/list_video.txt"  video

# 2 -- matching. 65 images = ~2k pairs, exhaustive is affordable and strictest.
echo "--- matching ---"
N=$(ls "$IMAGES" | wc -l)
if (( N <= 150 )); then
  colmap exhaustive_matcher --database_path "$DB" \
    --SiftMatching.use_gpu 1 --SiftMatching.guided_matching 1
else
  colmap sequential_matcher --database_path "$DB" \
    --SiftMatching.use_gpu 1 --SequentialMatching.loop_detection 1
fi

# 3 -- sparse. Priors are loose because handheld close-range work drifts.
echo "--- sparse reconstruction ---"
colmap mapper --database_path "$DB" --image_path "$IMAGES" --output_path "$OUT/sparse" \
  --Mapper.ba_refine_principal_point 1 \
  --Mapper.min_num_matches 15 \
  --Mapper.abs_pose_min_num_inliers 15 \
  --Mapper.filter_max_reproj_error 4

NMODELS=$(find "$OUT/sparse" -maxdepth 1 -mindepth 1 -type d | wc -l)
echo "sparse models produced: $NMODELS"
if (( NMODELS == 0 )); then
  echo "!! NO MODEL REGISTERED -- this is itself a Part 1 result. Stopping."
  exit 2
fi
BEST=$(for d in "$OUT"/sparse/*/; do
         echo "$(colmap model_analyzer --path "$d" 2>/dev/null | grep -oP 'Registered images: \K[0-9]+' || echo 0) $d"
       done | sort -rn | head -1 | awk '{print $2}')
echo "best model: $BEST"
colmap model_analyzer --path "$BEST" | tee "$OUT/logs/model_stats.txt"

# 4 -- georegister to local ENU metres using the still-photo GPS priors.
# This is what puts the model in a metric, true-north frame; every surface
# azimuth downstream depends on it.
echo "--- georegistration ---"
if colmap model_aligner \
      --input_path "$BEST" --output_path "$OUT/sparse_geo" \
      --ref_images_path "$IN/geo_priors.txt" --ref_is_gps 0 \
      --alignment_type custom --robust_alignment 1 \
      --robust_alignment_max_error 5.0 2>"$OUT/logs/aligner.err"; then
  echo "aligned -> $OUT/sparse_geo"
  ALIGNED="$OUT/sparse_geo"
else
  echo "!! model_aligner failed (see logs/aligner.err). Continuing unaligned;"
  echo "   s20 will fall back to the EXIF-heading north solve."
  ALIGNED="$BEST"
fi
mkdir -p "$OUT/sparse_txt"
colmap model_converter --input_path "$ALIGNED" --output_path "$OUT/sparse_txt" --output_type TXT

# 5 -- dense. The expensive stage; needs CUDA.
if [[ "$FAST" == "--fast" ]]; then
  echo "--- skipping dense (--fast) ---"
else
  echo "--- dense MVS ---"
  colmap image_undistorter --image_path "$IMAGES" --input_path "$ALIGNED" \
    --output_path "$OUT/dense" --output_type COLMAP --max_image_size "$MAXDIM"
  colmap patch_match_stereo --workspace_path "$OUT/dense" \
    --PatchMatchStereo.geom_consistency 1 --PatchMatchStereo.filter 1
  colmap stereo_fusion --workspace_path "$OUT/dense" \
    --output_path "$OUT/dense/fused.ply"
  colmap poisson_mesher --input_path "$OUT/dense/fused.ply" \
    --output_path "$OUT/dense/meshed.ply" --PoissonMeshing.trim 7
  echo "mesh -> $OUT/dense/meshed.ply"
fi

echo "=== $(date -Is) done ==="
echo "Pull back: sparse_txt/, dense/fused.ply, dense/meshed.ply, logs/"
