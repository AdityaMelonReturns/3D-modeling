# RunPod runbook

Everything here is written so the GPU window is spent computing, not configuring.
Total expected GPU time for House 1: **20–40 minutes**.

## Before you start the pod

Upload `data/sfm_input/House1/House1_S1/` (65 images, ~110 MB: 8 full-resolution
stills plus 57 video frames). That is the only input the reconstruction needs.

## Pod spec

| | |
|---|---|
| GPU | any 24 GB card — RTX 4090 / A5000 / L4 |
| Image | `colmap/colmap:latest` if you can set a custom image, else any Ubuntu 22.04 + CUDA template |
| Volume | **attach a network volume mounted at `/workspace`** |
| Disk | 50 GB |

The network volume is the one thing not to skip. Pods are wiped when stopped;
a dense run that finishes into ephemeral storage is a run you did twice.

## Commands

```bash
# 1. once per pod
cd /workspace && bash setup.sh

# 2. upload input to /workspace/input/House1_S1 (runpodctl, scp or the web UI)

# 3. reconstruct  (add --fast for a 5-minute sparse-only smoke test first)
bash run_colmap.sh /workspace/input/House1_S1 /workspace/output/House1_S1 --fast
bash run_colmap.sh /workspace/input/House1_S1 /workspace/output/House1_S1

# 4. pull results back — this is all that is needed locally
tar czf /workspace/House1_S1_results.tar.gz \
    -C /workspace/output/House1_S1 sparse_txt dense/fused.ply dense/meshed.ply logs
```

**Run `--fast` first.** It does features → matching → sparse → georegistration and
skips dense, in about five minutes. If the sparse model does not register, dense
cannot help and you have saved the rest of the window.

## What to check before paying for dense

`logs/model_stats.txt` after the `--fast` run:

| Field | What it needs to say |
|---|---|
| Registered images | ideally 45+ of 65. Under 25 means the set fragmented |
| Mean reprojection error | under ~1.5 px |
| Points | a few thousand at minimum |

Also check `logs/aligner.err` is empty. If georegistration failed, the model has
no true-north frame and `s20_surfaces.py` falls back to the EXIF-heading solve —
usable, but the reported azimuth uncertainty will be larger.

## After the pod

```bash
tar xzf House1_S1_results.tar.gz -C models/House1/colmap/
python src/s20_surfaces.py "House 1"
```

## Cost notes

- Dense MVS at `--max_image_size 3200` on 65 images: roughly 15–30 min on a 4090.
- Do **not** run Radiance here. It is CPU-bound; paying GPU rates for it wastes
  the budget. It runs locally.
- Hunyuan3D / TRELLIS for House 4 is a separate, later pod — it needs the model
  weights downloaded (~10 GB) and is unrelated to this pipeline.
