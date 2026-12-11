# Irradiance

Per-surface solar, wind-driven rain and **time of wetness** on a building — the
physics half of the problem. Geometry comes from somewhere else; this computes
the field on it.

Two things are in here:

1. **`engine/`** — the model, built and validated on House 1 (Shelton, WA), the
   house we have photographs of.
2. **`city/`** — the adapter that runs the same engine on a whole
   neighbourhood of lidar-derived LoD2 buildings (Cedar River R1, 766 homes).

---

## The question

> For every exterior surface: how much sun and rain does it get in a year, how
> much do the trees change that, and **which surfaces stay wet**?

Wet surfaces rot. The last clause is the point, and it is what the engine
answers in hours per year rather than an index.

---

## Results so far

### Cedar River R1 — 766 buildings, measured geometry

```
3,256 roof planes · 35,972 patches of 2.5 m
occluders: 50,400 building faces + 1,269,016 terrain + 6,564 lidar trees
7,489 s on CPU — no GPU

roofs, area-weighted:  sun 913 kWh/m²/yr · rain 1,132 l/m²/yr · wet 2,926 h/yr
sun across roof patches: 0 – 1,389 kWh/m²/yr
```

| | |
|---|---|
| Best solar roof | 1646 LAKE YOUNGS WAY SE — **1,191 kWh/m²/yr**, 195 m² |
| Wettest roof | 3409 SE 7TH ST — **3,502 h/yr**, only 757 kWh/m²/yr of sun |

`docs/results/city/R1_neighbourhood.png` is the map; `R1_by_building.csv` has one row
per address.

### House 1 — the method, end to end on photographs

Pictures and tables: `docs/results/house/` (overview, photo scan, photos used, per-surface table).

```
envelope:  sun 796 kWh/m²/yr · rain 658 l/m²/yr · wet 2,033 h/yr
```

The result that shows the model working: House 1's **two roof slopes catch
almost the same rain** — 1,025 and 1,247 l/m²/yr — but the north slope is wet
**3,277 hours a year** against the south slope's **2,656**. Same water in; the
south slope gets 2.6× the sun and dries. A damp *index* ranks these the wrong
way round, because more rain lands on the south slope.

---

## How it works

```
geometry  +  weather
   │
   ├─ surfaces cut into patches (0.25 m for one house, 2.5 m for a city)
   │
   ├─ SUN    145 Tregenza sky patches, Perez all-weather radiance,
   │         daylight coefficients; direct beam ray-traced per patch
   ├─ RAIN   free-fall + wind-driven, correct for any tilt
   ├─ TREES  monthly transmittance by species (conifer flat 0.08,
   │         broadleaf 0.18 in leaf → 0.62 bare)
   │
   └─ MOISTURE  hourly water balance, Penman drying
                → HOURS WET PER YEAR
```

Weather: **PVGIS** typical year for irradiance, **Open-Meteo ERA5** for rain,
wind, temperature and humidity — all surface variables from one real year, so
storms are windy (they are 1.13× the annual mean here). Mixing a synthetic
typical year's wind with a real year's rain breaks the correlation that drives
wind-driven rain entirely.

### Validated, not asserted

| Check | Result |
|---|---|
| Sky dome solid angle | 6.2832 sr — 2π exactly |
| Annual diffuse energy conserved | **0.33%** |
| vs pvlib, unobstructed plane, 5 orientations | **all within 3%** |
| Ground view factor vs `0.5(1−cos tilt)` | 125 vs 127, 39 vs 37, 0 vs 0 |

---

## Layout

| Path | What |
|---|---|
| `engine/v1_v2/` | photo pipeline (EXIF → CLIP filter → video frames → COLMAP prep) and the v2 engine (`skymodel`, `scene`, `solver2`, `raytrace`) |
| `engine/v3/` | current engine: `solver3`, `moisture`, `canopy`, `weather3`, plus scene definitions |
| `city/` | Cedar River adapter: `rf_scene` (load + orient + plane-cluster), `rf_solve` (Embree), `rf_glb` (coloured scene export), `viewer_index.html` |
| `runpod/` | GPU runbook — only needed for photogrammetry |
| `docs/` | `DESIGN_house_study.md` (full House 1 write-up), `irradiance_brief.docx`, `results/house/` + `results/city/` |

---

## Running it

```bash
pip install numpy pandas scipy pvlib trimesh matplotlib pillow embreex

# one house, from a scene definition — ~30 s, CPU
cd engine/v3 && python run_v3.py --spec scene_house1.json --tag house1 --patch 0.3

# a city, from digital-cousin scene.glb + scene.json + trees.json
cd city && python rf_solve.py --patch 2.5 --buildings all --roofs-only
python rf_glb.py            # coloured GLBs + viewer + index.html
cd ../results && python -m http.server 8777    # open 127.0.0.1:8777/index.html
```

`city/` expects `scene.glb`, `scene.json` and `trees.json` in `../data/`.
Those are not in this repo — the imagery they derive from is licensed.

**To get the interactive 3D map running on your own machine, follow
[VIEW_THE_3D_MAP.md](VIEW_THE_3D_MAP.md) — six steps.**

---

## What is approximate

Stated rather than buried:

- **No material absorption or condensation** in the water balance. Both lengthen
  wetness, so the hours quoted are a **lower bound**.
- **No light bouncing between surfaces** — a wall lit by a bright neighbour
  contributes nothing.
- **Wind shelter is first-order** (scaled by sky view), not a wind field.
  Rigorous wind-driven rain needs CFD.
- **145 sky patches** under-resolve the circumsolar peak at low sun: 0.67% of
  daylight hours, 0.33% of annual energy.
- **~660 of 35,972 R1 patches read exactly 0 kWh/m²/yr** — almost certainly
  patches buried inside the thin LoD2 solids where the ray offset fails. They
  pull the 913 average down and are the next thing to fix.
- For House 1 only: dimensions are photo-estimated and wall directions carry
  **26°** of uncertainty. None of that applies to the city, where geometry is
  measured.

---

## Three bugs worth knowing about

Found by validating rather than by the results looking wrong:

1. **Ground-reflected light collapsed to zero.** The ground was in the list of
   things that *block* light, and the view factor was measured as "rays not
   blocked". The right question is "what fraction of the view is ground". Worth
   **+105 kWh/m²/yr** on every surface.
2. **The rain formula was for vertical walls only.** ISO 15927-3's
   `cos(wind − azimuth)` was applied to roofs, which have barely any azimuth,
   and free-fall was missing entirely. Roofs were **~6× under-counted**.
3. **Wind and rain came from different years.** Real storms were arriving on
   average winds, under-reporting driving rain on walls by about a third.
