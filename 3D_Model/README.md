# 3D Model

Build a 3D model of a house defect (hole, crack, peeling paint, rot...) from a handful of phone photos, and measure
it in 3D: depth, width, length, area, volume, tilt. Each defect also gets a point cloud and a mesh you can open.

This file is the whole story: the problem, every approach tried before the final one (and why each was replaced),
how the final version works, and how to run it. Only the final version's code is kept here.

---

## 1. The problem

A defect photographed from a few angles should become a 3D shape we can measure. The hard part is not the outline
of the defect - it is knowing **where each camera stood** and **how far away every pixel is**, from only 4-20 phone
photos of a mostly plain surface.

Test data: the same 8 defect sets as `../Defect_Measurement` (photos shared from
`../Defect_Measurement/defect_measurement/data/photos`).

---

## 2. The journey

```mermaid
flowchart LR
  A1["1. COLMAP<br/>classic 3D from photos"] --> A2["2. Depth Pro + SAM2<br/>AI depth, guessed cameras"]
  A2 --> A3["3. DA3 + SAM2<br/>AI depth AND camera positions"]
  A3 --> F["4. FINAL: Qwen3-VL + SAM2 + DA3<br/>AI also boxes + checks"]
```

### Approach 1 - COLMAP (classic photogrammetry)
```
photos -> match feature points between photos -> camera positions -> sparse -> dense point cloud -> mesh
```
- **Worked:** a 3D model for all 8 sets. Where the ruler lay flat we got sizes (roof crack ~25-28 cm,
  ceiling hole ~5-7 cm); these became the pilot estimates.
- **Problem:** COLMAP needs many well-spread, textured photos. With 4-9 photos of plain walls it often could not
  place the cameras (peeling_paint: only 4 of 11 photos joined the model). Railing lean came out 29-36 deg
  depending on which points were included.

### Approach 2 - Depth Pro + SAM2
```
each photo -> Depth Pro (AI: distance of every pixel) ; SAM2 outlines the defect
camera positions guessed from the phone's tilt sensor -> merge -> measure
```
- **Worked:** depth for every photo, even single ones; SAM2 gave clean defect outlines from a box.
- **Problem:** camera positions were a guess (phone sensor + "all cameras look at the same spot") - every defect
  came back `pose_confidence: low`.

### Approach 3 - DA3 + SAM2 (+ Depth Pro as a cross-check)
```
all photos of one defect -> DA3 -> depth AND camera positions together
SAM2 masks -> project into 3D with DA3's cameras -> one point cloud -> plane -> measure -> mesh
```
- **Worked:** the camera-position problem was fixed - DA3 computes them jointly instead of guessing.
- **Problems left:** boxes for SAM2 were drawn by hand; nobody checked SAM2's masks automatically; two depth models
  (DA3 and Depth Pro) doing overlapping jobs (they disagreed by 16-529% per photo).

### Approach 4 - FINAL: Qwen3-VL + SAM2 + DA3 (this code)
- **Qwen3-VL** (an AI that reads images) now does the two manual jobs: draws the defect box and checks SAM2's mask.
- **One model per job**: DA3 for geometry, Depth Pro dropped.
- **What came next:** the lead's review concluded that for most defects 3D is overkill - defects are now measured
  from one photo in `../Defect_Measurement`. This 3D pipeline stays for cases that need a real 3D shape.

---

## 3. How the final version works

```mermaid
flowchart TD
  P["Photos of one defect"] --> V1["[V1] Qwen3-VL: usable? + box around the defect"]
  V1 --> E["[E] SAM2: box -> precise defect mask"]
  E --> V2["[V2] Qwen3-VL: does the mask match the defect? (flag, not a stop)"]
  P --> BC["[B+C] DA3: all photos together -> depth + camera position"]
  BC --> D["[D] Ruler-in-frame scale correction (mandatory)"]
  V2 --> F["[F] Masked pixels -> 3D points, merged into one cloud"]
  D --> F
  F --> G["[G] Fit the 'undamaged surface' plane"]
  G --> H["[H] Measure: depth, width, length, area, volume, tilt"]
  H --> I["[I] Mesh (alpha-shape, best-effort)"]
  H --> J["[J] Qwen3-VL: plain-English severity"]
```

| Model | Job | Why |
|---|---|---|
| Qwen3-VL-4B-Instruct | quality gate, auto-box, mask check, severity text | runs locally on the pod, no API key; 30B did not fit the pod's ~40 GB storage quota |
| SAM2 (hiera large) | box -> precise mask | proven in every earlier approach |
| DA3 (DA3-BASE) | depth + camera positions, all photos jointly | no hard photo-overlap minimum; computes cameras instead of guessing |

Stage by stage:
- **[A]** load the defect's photos (+ optional phone sensor metadata, used only for tilt).
- **[V1]** Qwen marks each photo usable or not and draws the box. A manual box in `prompts/<defect>.json` overrides it.
- **[B+C]** DA3 computes depth and camera position for all usable photos together.
- **[D]** the ruler in frame corrects DA3's scale (DA3's "metric" depth is not trusted on its own).
- **[E]** SAM2 turns each box into a mask. **[V2]** Qwen checks it; a "no" is logged as a confidence flag.
- **[F]** masked depth -> 3D points, merged across photos (saved to disk immediately).
- **[G]** plane through the surrounding undamaged surface. **[H]** measurements against that plane, saved before meshing.
- **[I]** alpha-shape mesh - if it fails, the run still succeeds. **[J]** Qwen writes a severity summary.

| File | What |
|---|---|
| `run_defect.py` | runs one defect end to end |
| `pipeline/vlm_qwen.py` | Qwen3-VL calls |
| `pipeline/segment.py` | SAM2 |
| `pipeline/geometry_da3.py` | DA3 depth + cameras |
| `pipeline/scale.py`, `fusion.py`, `plane.py`, `measure.py`, `mesh_export.py`, `interpret.py`, `gravity.py`, `common.py` | the stages above |
| `prompts/` | optional manual boxes; `prompts_manual/` = hand-drawn boxes used to score Qwen's boxes |
| `remote_setup_base_gpu.sh`, `remote_setup_final_gpu.sh` | pod setup (run base first, then final) |
| `run_defect_on_runpod.sh` | ships one defect to the pod, runs it, pulls results back |
| `summarize_qwen.py` | builds `output/QWEN_REVIEW.md` (Qwen's verdicts + box IoU vs hand-drawn) |

---

## 4. Results

`output/<defect>/`: `measurements.json`, `interpretation.json`, point cloud, mesh, debug masks.
`output/QWEN_REVIEW.md`: which photos Qwen approved, which masks it trusted, its severity calls.

Known limits: needs a GPU pod; Qwen-4B's boxes need checking against hand-drawn ones.
**Ruler length:** the code now uses the measured 17.0 cm ruler body (it used 15 cm before). The results in `output/`
were produced with 15 cm, so their sizes are ~13% too large until the next GPU re-run.

## 5. Run it

```
# dependencies: requirements.txt (the setup scripts install them on the pod); test: pytest -q tests
# on a GPU pod, once:
bash remote_setup_base_gpu.sh && bash remote_setup_final_gpu.sh
# from the laptop, one defect:
./run_defect_on_runpod.sh <defect_id> <ssh_host> <ssh_port> root ~/.ssh/id_ed25519 [defect_type]
python summarize_qwen.py
```
