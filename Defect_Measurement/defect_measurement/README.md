# Defect Measurement

Measure house defects (holes, cracks, gaps, rot, peeling paint, leaning railings) from **one phone photo**, in
centimetres, with every number saying where its scale came from and how much to trust it.

This file is the whole story: the problem, every approach tried (in order, and why each was replaced), how the
final version works, its results, and how to run it.

---

## 1. The problem

Home inspectors photograph defects. We want sizes: how big the hole is, how long the crack is, how much paint has
peeled, how far a railing leans. A photo only has **pixels**, so we need a way to turn pixels into centimetres and
to outline exactly what the defect is.

Test data: **8 defect sets, 55 prompted photos** (ceiling hole, roof crack, wall hole, fascia gap, leaning railing,
peeling paint, rotten wood, rotten rail). The pilot study gave rough hand estimates for some of them (ceiling hole
~5-7 cm, roof crack ~25-28 cm, wood1 split ~10-15 cm).

---

## 2. The journey (every approach, in order)

```mermaid
flowchart LR
  A1["1. COLMAP<br/>3D from many photos"] --> A2["2. Depth Pro + SAM2<br/>depth per photo"]
  A2 --> A3["3. DA3 + SAM2<br/>3D point clouds"]
  A3 --> A4["4. Qwen3-VL + SAM2 + DA3<br/>AI checks + 3D"]
  A4 --> V1["v1. Single-photo<br/>measurement with a ruler"]
  V1 --> V2["v2. + building parts as scale<br/>+ dark core"]
  V2 --> V3["v3. Natural-object library<br/>(FINAL)"]
```

### Approach 1 - COLMAP: build a 3D model from many photos
```
many photos of one defect -> match points between photos -> 3D point cloud -> mesh -> measure on the mesh
```
- **Result:** a 3D model for all 8 sets. Sizes only where the ruler lay flat (roof crack ~25-28 cm, ceiling hole
  ~5-7 cm) - these became the pilot estimates.
- **Why replaced:** needs 6+ well-spread photos and a GPU; sizes still came from the ruler in the end.

### Approach 2 - Depth Pro + SAM2: depth from a single photo
```
one photo -> Depth Pro (AI guesses distance of every pixel) -> SAM2 outlines the defect -> depth inside the outline
```
- **Result:** a depth map per photo, but it is a guess of distance, not a true 3D shape.
- **Why replaced:** depth "guessed" by AI was not reliable enough to measure millimetres.

### Approach 3 - DA3 + SAM2: 3D point clouds from a few photos
```
few photos -> DA3 (AI 3D reconstruction) -> point cloud + mesh -> SAM2 outline -> measure in 3D
```
- **Result:** point clouds and meshes for all 8 sets, Depth Pro as a cross-check.
- **Why replaced:** still heavy (GPU pod), and angles came out wrong because two coordinate frames were mixed.

### Approach 4 - Qwen3-VL + SAM2 + DA3: an AI that checks the photos first
```
photos -> Qwen (AI) rejects bad photos, draws a box -> SAM2 outline -> Qwen checks the outline -> DA3 3D -> measure
```
- **Result:** Qwen approved/rejected photos and outlines; 3D as before.
- **Why replaced:** the lead's review - *"for most defects 3D is overkill; make it a measurement problem."*

### v1 - Single-photo measurement with the ruler (lead's one-pager)
```
photo + hand-drawn box -> outline -> find the blue ruler -> straighten the view -> measure in cm
```
- Outline by defect type: **SAM2** for holes/rot (sharp edges), a **line filter** for cracks/gaps, **colour
  difference** for peeling paint.
- Found along the way: the ruler is **17.0 x 2.1 cm, not 15 cm** (read from its printed ticks) - older sizes were
  ~13% too big; gravity is now taken in each photo's own camera frame (old code mixed frames: walls read ~90 deg);
  fake rulers (shadows, glass, a wagon) are rejected.

### v2 - Building parts as the scale + the dark core (lead's intern brief)
- **No ruler?** Use a standard-size building part (shingle course 5 in, 2x6 board 5.5 in, deck board, brick...)
  with a sourced size table.
- **Dark core:** inside the defect outline, the part much darker than the clean surface = the most damaged area.
  An area, never a depth.
- **Depth groundwork:** a field capture protocol (probe band + side photo) and a classifier that will only train once
  200 probe-labelled defects exist (0 so far).

### v3 - Natural-object library (FINAL - this code)
- **19 standard objects**, each with a source (`docs/REFERENCE_SIZES.md`).
- **Several objects per photo**, combined; disagreement over 15% lowers confidence.
- **Building parts check the ruler**: catches rulers held in the air (rotten_wood's ruler was 1.5-5.7x closer to the
  camera than the fence -> those sizes were several times too large).
- **Trust table**: each object type is checked against the ruler; types that fail are not used.
- **Every photo gets two answers**: with the ruler, and without it (library only), side by side.

---

## 3. How the final version works

```mermaid
flowchart TD
  P["Photo"] --> B["Box around the defect<br/>(hand-drawn today, a detector later)"]
  B --> O{"Defect type"}
  O -->|"hole / rot / tear"| S["SAM2 outline"]
  O -->|"crack / gap"| F["Line filter + skeleton"]
  O -->|"peeling paint"| C["Colour difference<br/>(tight + loose)"]
  S --> SC
  F --> SC
  C --> SC
  SC{"Scale: pixels to cm"} -->|"1. ruler found"| R["Blue ruler<br/>+ straighten view"]
  SC -->|"2. no ruler"| L["Natural-object library<br/>(shingles, 2x6, brick...)"]
  SC -->|"3. nothing"| N["Pixel sizes only<br/>'not measured'"]
  R --> M["Measure: area, length, width, extent<br/>angle vs gravity, dark core"]
  L --> M
  M --> J["JSON + overlay image per photo<br/>every number: source + confidence + uncertainty"]
```

| Part | File |
|---|---|
| Settings (ruler size, per-defect settings) | `config.py` |
| One command for everything | `run.py` |
| Ruler detection + straightening | `measure/card.py` |
| Outlines (SAM2 / line filter / colour) | `measure/segment.py`, `measure/edges.py` |
| Measurements | `measure/metrics.py` |
| Angle vs gravity | `measure/gravity.py` |
| Natural-object library | `measure/reference.py`, `measure/reference_sizes.py` |
| Dark core + depth features | `measure/depth_band.py` |
| Hand-drawn boxes | `prompts/`, `prompts_reference/` |
| Library test against the ruler | `reference_acceptance.py` |
| Depth classifier (waits for labels) | `train_depth_band.py`, `labels/` |
| Field protocol, size table, lead's one-pager | `docs/` |

---

## 4. Results (final run, `output/`)

| Defect | With ruler | Without ruler (library) | Pilot |
|---|---|---|---|
| Ceiling hole (05) | 7.5 cm across, 52 cm2 (high) | no standard object in photo | 5-7 cm - **match** |
| Roof crack (03) | 9.9 cm (low) | **20.5 cm** from shingles (medium) | 25-28 cm |
| Roof crack (01, no ruler) | - | **26.7 cm** from shingles | 25-28 cm - **match** |
| wood1 split (06) | 19.1 cm (medium) | 15.5 cm from 2x6 rail cap (medium) | 10-15 cm |
| Railing | posts 2-7 deg from vertical | same (no scale needed) | 29-36 deg (unreliable 3D fit) |
| Gap | 1.7-2.3 mm wide (low) | no standard object | - |
| Peeling paint | 1.2-11.6 cm2 (range) | boards failed the trust check | - |
| Hole | not measured (no ruler) | no standard object | 2-3 cm guess |
| Rotten wood | low - ruler held in the air | outline on siding, not the rot | - |

- Library test on the 25 ruler photos: a standard object on 14; 2x6 rail cap **trusted** (13.3 vs 14.0 cm);
  deck boards / fence boards **not** (wrong type or hand-held ruler). See `output/REFERENCE_ACCEPTANCE.md`.
- Every photo, both answers: `output/RESULTS_RULER_VS_LIBRARY.md`. Overlay images: `output/<defect>/<shot>_overlay.jpg`.

**Plain conclusion:** the ruler stays the main method (about +-5-10% when it lies on the surface). Without a ruler
we can measure to about +-15-20%, but only when a standard object is visible on the same surface - true for 7 of
55 current photos (close-ups). One extra wider photo per defect would make the library usable most of the time.

---

## 5. Run it

```
pip install -r requirements.txt   # + requirements-sam2.txt only for NEW photos
pytest -q tests                  # 8 regression tests (ruler, fake ruler, gravity, maths, library, end-to-end)
python run.py                    # all 8 sets (uses cached SAM2 masks in output/<defect>/masks)
python reference_acceptance.py   # library vs ruler test + trust table
python train_depth_band.py       # depth classifier label status (needs 200 labels)
```
- Photos: `data/photos/<defect>/images` + `metadata` (original zips in `data/zips/`, not in git).
- SAM2 checkpoint (only for new photos): `checkpoints/sam2/sam2.1_hiera_large.pt` (not in git, 900 MB).

## 6. Still open
- Tape-measure the ruler body (17.0 cm assumed - every size depends on it).
- Redraw the rotten_wood and roof boxes on the real defects; replace hand-drawn boxes with a detector.
- Collect 200 probe-labelled rot/hole photos (protocol in `docs/CAPTURE_PROTOCOL.md`).
