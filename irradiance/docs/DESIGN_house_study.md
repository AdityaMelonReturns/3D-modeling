# House 1 — Solar, Rain and Wetness Model

**Shelton, Washington · 47.2088 N, 123.1094 W**

The only design document. Everything is here: the problem, all three versions,
what changed between them, the results, and how to run it.

Results live in **`OUTPUT/`**. Nothing else needs opening.

---

# Contents

1. [The question](#1-the-question)
2. [What House 1 gave us](#2-what-house-1-gave-us)
3. [The whole flow](#3-the-whole-flow)
4. [Version 1 — photographs to a number](#4-version-1--photographs-to-a-number)
5. [Version 2 — rebuild the physics](#5-version-2--rebuild-the-physics)
6. [Version 3 — answer the real question](#6-version-3--answer-the-real-question)
7. [House 1 results](#7-house-1-results)
8. [Reading the OUTPUT folder](#8-reading-the-output-folder)
9. [What to trust](#9-what-to-trust)
10. [Running it](#10-running-it)
11. [Version comparison](#11-version-comparison)

---

# 1. The question

> For House 1's roof and each of its walls: how much sun and rain does it get
> in a year, how much do the trees change that, and **which parts stay wet**?

Wet surfaces rot. That last clause is the point.

**Why a 3D model is needed:** how much sun a wall gets depends almost entirely
on **which way it faces**. South gets a lot, north gets little. So what we need
from the model is the **direction** of each surface.

**The model is the measuring instrument, not the deliverable.**

---

# 2. What House 1 gave us

| | |
|---|---|
| Photographs | 23 |
| Video | 1 (46 s walk-around) |
| Taken | 3 November 2024, 13:44–14:33 |
| Weather that day | complete overcast |
| Camera | iPhone 15 Pro, all 24 mm |

**These are home-inspection photos, not survey photos.** Close-ups of siding, a
basement window well, a rain barrel, a garden path. The brief assumes 60–80%
overlap between frames. House 1 does not have it.

**Of 23 photographs, 8 are usable** for building geometry.

Measured, not assumed: run those 8 through reconstruction alone and **only 3
register**. They do not see enough of each other.

**The video rescued it** — 57 sharp frames at 4 fps, taking House 1 from 8
images to 65. It is the only reason a reconstruction exists, and the brief
never mentions it.

---

# 3. The whole flow

```
  23 photos + 1 video  ─────────────────────────────── INPUT
            │
   ┌────────┴─────────┐
   │   READ & CLEAN   │  EXIF (GPS, compass, time) → CLIP filter → ffmpeg frames
   └────────┬─────────┘  23 photos → 8 usable, +57 video frames = 65
            │
   ┌────────┴─────────┐
   │   3D GEOMETRY    │  COLMAP on GPU → dense scan, 209k points
   └────────┬─────────┘  compass → wall directions (no 3D needed)
            │            → a clean box: 11.0 × 8.5 m, 2.6 m walls, 45° roof
   ┌────────┴─────────┐
   │     WEATHER      │  PVGIS typical year (sun) + Open-Meteo 2023 (rain, wind,
   └────────┬─────────┘  temperature, humidity) — one real year, consistent
            │
   ┌────────┴─────────┐
   │     PHYSICS      │  surfaces cut into 0.25 m patches (3,483 of them)
   │                  │    SUN   145 sky patches, Perez brightness, rays traced
   │                  │    RAIN  free-fall + wind-driven, any tilt
   │                  │    TREES monthly transmittance per species
   └────────┬─────────┘
            │
   ┌────────┴─────────┐
   │ MOISTURE BALANCE │  hourly: water in (rain) − water out (Penman drying)
   └────────┬─────────┘  → HOURS WET PER YEAR
            │
         OUTPUT/          3D models · pictures · tables
```

---

# 4. Version 1 — photographs to a number

**Goal:** get from photographs to an irradiance field at all.

## Models and tools, and why each

| Step | Tool | Why that one |
|---|---|---|
| Read metadata | Pillow EXIF | GPS, compass heading, focal, timestamp — 100% complete on all 23 |
| Filter photos | **CLIP ViT-B/32, zero-shot** | classical features (blur, sky, edges) scored AUC 0.68 — near chance. CLIP got **0.966** with no training data |
| Video frames | ffmpeg + sharpness gating | motion blur poisons feature matching |
| Reconstruct | **COLMAP** (SIFT → SfM → PatchMatch MVS) | standard open-source photogrammetry |
| Wall directions | compass + clustering | works with **no 3D model**, which is what keeps sparse houses alive |
| Sun | **pvlib** + PVGIS typical year | NREL solar position, real weather |
| Rain | **ISO 15927-3** + ERA5 hourly | the standard driving-rain index |

## The one design decision that matters

**We do not simulate on the photo scan.** A roof overhang is 30–60 cm; a scan
from ground level smears that edge, and the overhang is exactly what drives the
result. So: **the scan measures, a clean box simulates.** Radiance and every
other radiation engine needs watertight solids anyway.

## What v1 got right

Direction is the hinge. The building shades itself. Filter the inspection
photos out. The video is what makes it possible.

## What v1 got wrong — three bugs, all found later

1. **Ground-reflected light collapsed to zero** — every surface understated
2. **The rain formula was for vertical walls only** — House 1's roof under-counted ~6×
3. **The sky was assumed uniformly bright** when deciding what the eave blocks

---

# 5. Version 2 — rebuild the physics

**Why:** the lead's direction that geometry would come from satellite outlines
plus a LiDAR height model. Reconstruction came off the critical path, so the
physics had to carry the weight.

## Fix 1 — ground-reflected light

v1 put the ground in the list of things that *block* light, then asked *"what
fraction of downward rays are not blocked?"* The ground blocks all of them, so
the answer was always zero.

The right question is the opposite: **what fraction of the view is ground?**

| Surface | v2 result | analytic check |
|---|---|---|
| vertical wall | 125 kWh/m²/yr | 127 |
| 45° roof | 39 | 37 |
| horizontal | 0 | 0 |

**Worth ≈ +105 kWh/m²/yr on every House 1 surface.**

## Fix 2 — the sky is not uniformly bright

Most diffuse daylight comes from a bright ring around the sun and a bright band
near the horizon. House 1's eave blocks the sky **directly above** each wall —
the dim part. So v1 over-penalised shaded walls on clear days and
under-penalised them in overcast. Wrong in both directions.

**v2 splits the sky into 145 Tregenza patches**, gives each a radiance from the
**Perez all-weather model**, and ray-traces visibility to each one — computed
once, reused for all 8,760 hours. Same method as Radiance's `gendaymtx`.

**Worth ≈ +24 kWh/m²/yr.** Real, and much smaller than the bug above. Reported
separately so the two are not conflated.

## Fix 3 — geometry became composable

v1 built one box. v2 builds a scene from parts:

| Builder | Where the data comes from |
|---|---|
| `from_footprint()` — **polygon** + eave + ridge height | **satellite outline + LiDAR** |
| `neighbour()` | same, for adjacent buildings |
| `vegetation()` | **LiDAR canopy height model** |
| `awning()`, `porch_roof()`, `dormer()`, `chimney()` | declared explicitly |

House 1 is a plain box, so this changed nothing *for House 1* — but it is what
lets satellite + LiDAR geometry drop straight in.

**On awnings:** LiDAR will not resolve a 0.9 m awning, and inferring one from a
point cloud is not defensible. They shade a great deal, so they go in as
**stated assumptions with a sensitivity band**, never as pretend measurements.

## v2 validation

- Sky dome integrates to exactly **2π steradians**
- Diffuse energy conserved to **0.33%** over the year
- Against pvlib on bare planes: **all five orientations within 3%**

---

# 6. Version 3 — answer the real question

**Why:** v2 computed sun and rain well but ended at a made-up index:

```
damp_risk = normalise(rain) × (1 − normalise(sun))
```

No units. Can't compare two houses. Can't set a threshold. It looked like an
answer without being one.

## Fix 1 — hours wet, not an index

v3 runs an **hourly water balance on every patch**:

```
water on surface = previous + rain this hour − evaporation this hour
```

Evaporation is **Penman open-water** — the standard form for a freely wet
surface — driven by sunlight, air temperature, humidity and wind (reduced at
sheltered patches via their sky view).

Output is **hours wet per year**: a real quantity, the same one mould-growth
and corrosion standards use, banded against ISO 9223.

## Fix 2 — rain now sees the real shape

v2's rain model still imported the v1 single-box code, so it could not see
anything the sun model could. v3 puts both on one scene and one ray engine,
differing only in which direction rays are cast.

## Fix 3 — the rain formula was wrong for roofs

v1 and v2 both applied ISO 15927-3's **vertical wall** formula to every
surface, including House 1's roof. That applies a compass cosine to a surface
that barely has a compass direction, and omits rain simply **falling** on it.

**Fixed by splitting the flux:**

```
free fall      rain × cos(tilt)
wind-driven    (2/9)·v·R^(8/9) × sin(tilt) × cos(wind − facing)
```

At 90° tilt this reduces exactly to the ISO wall formula, as it must.

**House 1's roof went from 432 to 1,247 l/m²/yr** against 1,391 mm annual
rainfall. A roof catches nearly all the rain landing on it.

## Fix 4 — trees go bare in winter

v2 gave each tree one transmittance all year. A deciduous tree passes 0.18 in
leaf and 0.62 bare — and **in Shelton the bare season is the wet season**. v2
was shading a December storm with a summer canopy.

v3 resolves this monthly, per species:

```
evergreen   J0.08  F0.08  M0.08 ... D0.08     (no seasonal change)
deciduous   J0.62  F0.62  M0.62 ... D0.62     (bare Nov–Apr, 0.18 in leaf)
```

House 1 has one conifer, two deciduous, one shrub.

## Fix 5 — one weather source

Found while re-running House 1: v3 was taking **rain from a real 2023 record
but wind from a synthetic typical year**. For wind-driven rain the correlation
between them *is* the mechanism — storms are windy. Mixing sources destroyed it
and under-reported driving rain on the walls by about a third.

Now rain, wind, temperature and humidity all come from the same real year.
Storms are 1.13× windier than average, as they should be.

---

# 7. House 1 results

**Envelope, area-weighted: sun 796 kWh/m²/yr · rain 658 l/m²/yr · wet 2,033 h/yr**

| Surface | Faces | Area | Sun kWh/m²/yr | Rain l/m²/yr | **Hours wet** | Class |
|---|---|---|---|---|---|---|
| **North roof** | 344.5° | 80.6 m² | 562 | 1,025 | **3,277** | persistently wet |
| **South roof** | 164.5° | 80.6 m² | 1,466 | 1,247 | **2,656** | persistently wet |
| West gable | 254.5° | 20.2 m² | 543 | 207 | 1,629 | frequently damp |
| West wall | 254.5° | 22.1 m² | 577 | 152 | 1,233 | frequently damp |
| South wall | 164.5° | 28.6 m² | 816 | 211 | 991 | occasionally damp |
| East gable | 74.5° | 20.2 m² | 372 | 50 | 910 | occasionally damp |
| East wall | 74.5° | 22.1 m² | 639 | 44 | 610 | occasionally damp |
| North wall | 344.5° | 28.6 m² | 314 | 22 | 607 | occasionally damp |

## The result worth showing

> House 1's two roof slopes catch almost the same rain — **1,025 and 1,247
> l/m²/yr** — but the north slope is wet **3,277 hours a year** against the
> south slope's **2,656**.

Same water landing on both. The south slope gets **2.6× the sunlight** and
dries. That 621-hour difference is drying, and nothing else.

**v2's index could not have found this.** It would have ranked the south slope
wetter — more rain lands on it — and stopped.

## What this says about House 1

- **The north roof is the problem surface.** Wettest, and the least sun of any
  large surface.
- **The west side is next** — gable 1,629 h, wall 1,233 h. It faces the
  prevailing wet-season wind with only moderate sun.
- **The north wall gets the least sun of anything (314) yet is nearly the
  driest (607 h)** — the eave shelters it from driving rain. **Low sun alone
  does not make a surface wet.**

---

# 8. Reading the OUTPUT folder

```
OUTPUT/
├── 1_3D (open and rotate)/
│     0_photo_scan_of_House1.ply      the real scan, 209k points, true colour
│     1_SUN.ply                       annual sunlight
│     2_RAIN.ply                      wind-driven rain
│     3_HOURS_WET_red_is_worst.ply    ← THE ANSWER
├── 2_Pictures/
│     1_results_overview.png          all results in one figure
│     2_photo_scan.png                the reconstruction, three views
│     3_which_photos_were_used.png    camera positions, and why 15 were dropped
└── 3_Numbers/
      MAIN_TABLE_every_surface.csv    8 rows — the table above
      every_patch_detail.csv          3,483 rows behind the maps
      accuracy_scan_vs_compass.csv    the 26° error bar
      house1_model_inputs.json        the six numbers the model was built from
```

**Open a `.ply` by double-clicking** — Windows 3D Viewer. Drag to rotate.

## Colour legends

**`1_SUN.ply`** — black → purple → red → orange → yellow

| Colour | Sun |
|---|---|
| black / dark purple | 0–200 kWh/m²/yr — shaded nearly all year |
| orange | ~800 |
| bright yellow | 1,500+ — full sun |

Look for the **dark stripe along the top of every wall** — that is the eave
shadow. Also: south roof bright, north roof dark. That is your check that north
is in the right place.

**`2_RAIN.ply`** — pale yellow → green → blue → navy (pale = dry, navy = wettest)

Mirror image of the sun map: dry under the eave, wet at the bottom.

**`3_HOURS_WET_red_is_worst.ply`** — red → yellow → green

| Colour | Meaning |
|---|---|
| **RED** | **wet and never dries** |
| GREEN | dries out — safe |

A surface can take a lot of rain and still be green if it gets enough sun.
**Red means both problems at once.** The reddest area is the north roof.

**`0_photo_scan_of_House1.ply`** is not colour-coded by a value — it shows the
real photographic colour of the house. You can see the shingled siding, a
window, green foliage.

---

# 9. What to trust

## The direction uncertainty — the biggest one

House 1's wall directions come from the **phone compass**. The photogrammetry
gives an independent second opinion, and the two **disagree by 26° on average**
(worst 41°).

A 16° error already moves east and west walls by 22–29%. At 26° it is larger.
**This is the largest single uncertainty in every number above.**

## The dimensions are estimated, not measured

11.0 × 8.5 m, 2.6 m walls, 45° roof, 0.5 m eave — from photographs and camera
distances.

The reconstruction was asked to measure them and returned **2.7 m width and an
8.6° roof pitch** — plainly wrong; its "roof" planes are the ground. It covers
one facade strip, not a closed building. **Those values were rejected, not
used.** Writing them in would have been worse than the estimates.

**The blocker is photo coverage, not computing power.** No GPU creates a side
of House 1 nobody photographed.

## Eave depth

Not measurable from the scan. Assumed 0.5 m, with a stated band: at 0.3 m the
walls get 26% less than unshaded, at 1.0 m 45% less. Five minutes with a photo
and a door for scale would close this.

## The shadow check could not be done

House 1 was photographed under **complete overcast**. There are no cast shadows
in any of the 23 frames. Not a method failure — a data limitation, and why the
direction chain went unvalidated until the reconstruction gave a second opinion.

## Also approximate

- Three of four trees are **representative placements**, not surveyed
- No water absorbed into timber, no overnight condensation — both lengthen
  wetness, so the hours quoted are a **lower bound**
- No light bouncing between surfaces
- Wind shelter is first-order, not a wind field
- Rigorous wind-driven rain needs CFD — out of scope, and stated

---

# 10. Running it

## House 1, as delivered

```bash
cd v3/src
python run_v3.py --spec ../data/scene_house1.json --tag house1_v3 --patch 0.3
python export_v3.py
```

**34 seconds. No GPU.**

## A different house

1. Edit `v3/data/scene_house1.json` — or copy it. The building block takes
   either a rectangle (`length`, `width`, `ridge_azimuth`) or a **`footprint`
   polygon**, plus `eave_height` and `ridge_height`. That polygon-plus-heights
   form is exactly what satellite + LiDAR produces.
2. Add `awnings`, `porches`, `dormers`, `neighbours`, `trees` as needed. Trees
   take a `profile`: `evergreen`, `deciduous` or `shrub`.
3. Run the two commands above with your `--spec` and `--tag`.

## A house you only have photographs of

```bash
cd src
python s00_exif_extract.py && python s01_features.py
python s01b_clip_classify.py && python s02_filter.py
python s03_video_frames.py "House 2" && python s04_prepare_sfm.py
python s20_orientation.py "House 2"      # wall directions from the compass
```

Then put the resulting numbers into a scene JSON and run v3.

Reconstruction (optional, needs a GPU) — see `runpod/README.md`. The one thing
that matters there: **install COLMAP from conda-forge, never build from
source.** Three sessions were lost to that.

---

# 11. Version comparison

| | v1 | v2 | v3 |
|---|---|---|---|
| Sun on House 1 | yes, understated | corrected | same |
| Ground-reflected light | **broken (~0)** | fixed, +105 kWh/m²/yr | same |
| Sky brightness | assumed uniform | **Perez, 145 patches** | same |
| Geometry | one box | **polygon + attachments** | same |
| Rain on the roof | **6× too low** | same bug | **fixed** |
| Rain sees real shape | no | **no** | **yes** |
| Trees in winter | in leaf | in leaf | **bare** |
| Weather sources | mixed | mixed | **one real year** |
| Damp answer | — | an index | **hours per year** |
| Validation | — | within 3% of pvlib | + analytic ground check |
| Needs a GPU | yes | no | no |
| Runtime, House 1 | ~30 min + GPU | ~1 min | **34 s** |

**Five real bugs were found and fixed across v2 and v3. Three came from v1.**

---

# What would improve House 1 most

1. **A complete walk-around video.** Closes the 26° direction error and gives
   real dimensions. One capture, one run — the GPU path is solved and
   documented.
2. **Measure the eave depth off a photograph.** Minutes of work, removes the
   second-largest unknown.
3. **Survey the four trees** — bearings from two photographs each, heights from
   shadow length. Turns the tree effect from indicative into measured.

Everything else is refinement.

---

# Where the code lives

| Folder | What |
|---|---|
| `OUTPUT/` | **the results — start here** |
| `v3/src/` | the current engine: weather, canopy, solver, moisture, export |
| `v3/data/` | scene definitions (House 1 and a worked example) |
| `src/` | v1 pipeline (photo filtering, reconstruction prep) + v2 engine (sky, scene, solver) |
| `models/` | the COLMAP reconstruction of House 1 |
| `data/` | source photographs and metadata |
| `runpod/` | GPU runbook, only needed for reconstruction |
