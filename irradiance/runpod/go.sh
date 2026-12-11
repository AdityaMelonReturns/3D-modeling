#!/usr/bin/env bash
# Detached House 1 reconstruction. Launch with:
#   setsid nohup /workspace/go.sh < /dev/null > /dev/null 2>&1 &
# Progress is written to /workspace/logs/GO.log, one line per stage, so the
# run survives an SSH drop and can be polled with a single short command.
IN=/workspace/input/House1_S1
OUT=/workspace/output/House1_S1
CM=${CM:-colmap}
rm -rf "$OUT"; mkdir -p "$OUT/sparse" "$OUT/logs"
DB="$OUT/database.db"
L=/workspace/logs/GO.log
mkdir -p /workspace/logs; : > "$L"

echo "START $(date -Is) using $CM" >> "$L"

for G in stills video; do
  [ -f "$IN/list_$G.txt" ] || continue
  $CM feature_extractor \
    --database_path "$DB" --image_path "$IN/images" \
    --image_list_path "$IN/list_$G.txt" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --SiftExtraction.use_gpu "${USE_GPU:-0}" \
    --SiftExtraction.max_image_size 1600 --SiftExtraction.max_num_features 4000 \
    --SiftExtraction.num_threads 24 \
    >> "$OUT/logs/feat.log" 2>&1
  echo "FEATURES_$G rc=$? $(date -Is)" >> "$L"
done

$CM exhaustive_matcher --database_path "$DB" \
  --SiftMatching.use_gpu "${USE_GPU:-0}" --SiftMatching.num_threads 24 \
  >> "$OUT/logs/match.log" 2>&1
echo "MATCH rc=$? $(date -Is)" >> "$L"

$CM mapper --database_path "$DB" --image_path "$IN/images" \
  --output_path "$OUT/sparse" --Mapper.num_threads 24 \
  --Mapper.min_num_matches 15 --Mapper.abs_pose_min_num_inliers 15 \
  >> "$OUT/logs/mapper.log" 2>&1
echo "MAPPER rc=$? $(date -Is)" >> "$L"

for d in "$OUT"/sparse/*/; do
  [ -d "$d" ] || continue
  echo "MODEL $d" >> "$L"
  $CM model_analyzer --path "$d" 2>&1 | grep -E "Registered|Points|Mean|error" >> "$L"
  $CM model_converter --input_path "$d" --output_path "$d" --output_type TXT >> "$L" 2>&1
done

echo "ALLDONE $(date -Is)" >> "$L"
