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
3,253 roof planes · 33,485 valid patches of 2.5 m  (168,179 m² of roof)
occluders: 50,400 building faces + 1,269,016 terrain + 6,564 lidar trees
7,489 s on CPU — no GPU

roofs, area-weighted:  sun 981 kWh/m²/yr · rain 1,219 l/m²/yr · wet 3,153 h/yr
across valid roof patches:  sun 26–1,389 · rain 70–1,501 · wet 1,243–3,694
```

A further 2,487 patches (6.9%) are **excluded**: they sit inside overlapping
LoD2 solids, see no sky at all and record zeros for everything. They are
modelling artifacts, not dark roofs — see
[What is approximate](#what-is-approximate).

| | |
|---|---|
| Best solar plane | 1789 OLYMPIA CT SE — **1,356 kWh/m²/yr**, 64 m² |
| Wettest plane | 3000 SE ROYAL HILLS DR — **3,571 h/yr**, only 613 kWh/m²/yr of sun |
| Worst moss risk | 13417 SE 151ST ST — index **0.94**, 3,540 h wet on 444 kWh/m²/yr |
| Neighbourhood PV potential | **23.5 MWp**, 18.5 GWh/yr; 2,436 of 3,253 planes worth quoting |
| Roof run-off | **174 Ml/yr** across the neighbourhood |

`docs/results/city/R1_neighbourhood.png` is the map; `R1_by_building.csv` has one row
per address and `R1_derived.csv` one row per roof plane with every index below.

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

## What it predicts

Hours wet and kWh/m² are intermediate quantities. These turn them into
something to act on. Each is defined in code with its thresholds named, in
[`engine/v3/risk.py`](engine/v3/risk.py) and
[`engine/v3/potential.py`](engine/v3/potential.py), and each is on the map.

| Prediction | What drives it | R1 result |
|---|---|---|
| **Moss & algae** | wet **and** shaded — the two multiply, so neither alone is enough | 265 planes *very likely* or worse, 1,719 *unlikely* |
| **Solar PV** | shaded plane-of-array × area, 20% modules, PR 0.80, 70% usable | 23.5 MWp → 18.5 GWh/yr; 75% of planes worth quoting |
| **Roof run-off** | driving rain × area × 0.85 run-off, less a 0.5 mm first flush | 174 Ml/yr; per-plane litres and gutter peak flow |
| **Coating / UV life** | cumulative dose, 5% of POA, ranks which elevation repaints first | 4 bands, sheltered → severe |
| **Timber decay** | wet hours weighted by temperature (Viitanen / ASHRAE 160 floor at 5 °C) | per-house only — needs the hourly film series |
| **Freeze–thaw** | transitions through 0 °C *while wet*, not hours below zero | per-house only — same reason |

The last two need the hourly film series per patch, which the city run does not
keep (35,972 patches × 8,760 h would be 2.5 GB). They run in the house pipeline.

**These are indices, not calibrated models.** They are built from published
thresholds and they rank surfaces; none has been checked against surveyed
buildings, which needs inspection data we do not have. Material, texture,
coatings, biocides and the zinc flashing that suppresses growth for metres
downslope are all unmodelled, and material matters enormously — so read moss
risk as *how hospitable is this surface*, not *this will be mossy*.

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
storms are windy. Mixing a synthetic typical year's wind with a real year's
rain breaks the correlation that drives wind-driven rain entirely.

### The equations

The short version; **[docs/PHYSICS.md](docs/PHYSICS.md)** has every formula,
every constant, the angle conventions and the test that guards each one.

Angles are ENU throughout: azimuth **α** clockwise from north (0 = N, 180 = S),
tilt **β** from horizontal (0 = flat roof, 90 = wall). The outward normal is
`n = (sin α sin β, cos α sin β, cos β)`.

**Sun** — three terms, every hour, summed to kWh/m²/yr:

```
POA = DNI·max(cos θ,0)·V        beam, ray-traced to the sun
    + Σ₁₄₅ L·max(n·d,0)·ω·V     sky, Perez radiance over the Tregenza dome
    + GHI·ρ·F_ground            ground, ρ = 0.2
```

`V` is visibility along that ray — 0 blocked, 1 clear, or the product of tree
transmittances passed through. `L` is normalised so `Σ L cos ζ ω = DHI`, which
makes diffuse energy conserved by construction. `F_ground` is measured by ray
casting and converges on the analytic `½(1 − cos β)`.

**Rain** — free fall plus the ISO 15927-3 wind-driven term, generalised from a
vertical wall to any tilt:

```
R_driving = R·max(cos β,0) + (2/9)·v·R^(8/9)·sin β·max(cos(D−α),0)
```

At β = 0 this is pure free fall; at β = 90 it reduces exactly to the ISO wall
formula. R is mm/h on the horizontal, v the 10 m wind in m/s, D the direction
the wind blows from.

**Wetness** — an hourly film balance, which is what actually predicts decay:

```
W ← min(W + R_driving − E, 0.30 mm)          wet while W > 0.02 mm
E = Δ/(Δ+γ)·Rn/λ + γ/(Δ+γ)·[6.43(1+0.536u)·VPD/λ]/24        (Penman)
```

### Validated, not asserted

`python -m pytest` — **192 tests, ~25 s, no network required.**

| Check | Result |
|---|---|
| Sky dome solid angle | 6.2832 sr — 2π exactly |
| Diffuse energy conserved | **< 0.5%** annual, < 1% worst hour |
| vs pvlib, 5 orientations, ground included | **all within 3.4%** |
| Ground view factor vs `½(1 − cos β)` | within **0.04** at 0°, 30°, 60°, 90° |
| Overcast dome never inverts | horizon ring < 35% of diffuse |
| Rain at β = 0 / β = 90 | reduces to free fall / ISO wall form |
| Sun shortens a wet spell | the headline finding, as an assertion |
| Water balance closes | evaporation ≤ rain, always |
| City face mapping | 3,256 surface names reproduce the solver's exactly |
| Buried patches collapse a colour scale | reproduced, then excluded |
| Moss index ranks north above south slope | the House 1 contrast, as an assertion |
| PV: two routes to the same kWh agree | kWp × specific yield = POA × area × PR |
| PV specific yield is 700–1,000 kWh/kWp | Pacific Northwest sanity bound |
| Run-off: 1,000 mm on 1 m² = 1,000 l | units checked, not asserted |
| Freeze–thaw counts transitions, not cold hours | 48 h frozen = **one** cycle |
| Browser ramp tracks matplotlib | within its own 256-entry staircase |

---

## Layout

| Path | What |
|---|---|
| `engine/v1_v2/` | photo pipeline (EXIF → CLIP filter → video frames → COLMAP prep) and the v2 engine (`skymodel`, `scene`, `solver2`, `raytrace`) |
| `engine/v3/` | current engine: `solver3`, `moisture`, `canopy`, `weather3`, `validity` (which patches are real), `risk` (moss, decay, freeze–thaw), `potential` (PV, water, UV), plus scene definitions |
| `city/` | Cedar River adapter: `rf_scene` (load + orient + plane-cluster), `rf_faces` (values onto triangles), `rf_solve` (Embree), `rf_derive` (corrected means + every index), `rf_glb` (scene + layer export), `viewer_index.html` |
| `runpod/` | GPU runbook — only needed for photogrammetry |
| `tests/` | 192 tests; no network or scene data needed |
| `docs/` | [`PHYSICS.md`](docs/PHYSICS.md) — every formula, constant and angle convention; the House 1 write-up; `results/house/` + `results/city/` |

---

## Running it

```bash
pip install -r requirements.txt
python -m pytest          # 192 tests, ~25 s

# one house, from a scene definition — ~30 s, CPU
cd engine/v3 && python run_v3.py --spec scene_house1.json --tag house1 --patch 0.3

# a city, from digital-cousin scene.glb + scene.json + trees.json
cd city && python rf_solve.py --patch 2.5 --buildings all --roofs-only
python rf_derive.py         # corrected means + moss / PV / run-off / UV
python rf_glb.py            # scene.glb + layer stack + viewer + index.html
cd results && python -m http.server 8777       # open 127.0.0.1:8777/index.html
```

`rf_glb.py` writes the geometry once and the field beside it:

```
R1_scene.glb     terrain, 766 buildings, 6,564 trees      39 MB, loaded once
R1_layers.bin    one uint16 per roof face per layer      171 KB, 5 layers
R1_layers.json   scale, units, colour ramp, note per layer
R1_roofs.json    click-to-inspect record per roof plane
```

Switching layer in the viewer repaints an existing buffer rather than
downloading another 39 MB scene, so a sixth layer costs 35 KB.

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
- **2,487 of 35,972 R1 patches (6.9%) are buried inside overlapping LoD2
  solids** — they see none of the 145 sky patches and record zero sun, zero
  rain and zero wetness. Those zeros are artifacts of the reconstruction, not
  dark roofs, so they are now detected (`svf == 0`) and excluded from every
  mean and every colour scale. 3 roof planes vanish entirely; 431 more keep
  their valid patches. Leaving them in biased the headline means low by about
  7% and, worse, anchored every percentile ramp at zero, which squeezed the
  real 2,564–3,507 h wetness range into the red fifth of the scale and made
  open sunlit roofs look as wet as sheltered ones.
- **The risk and potential indices are uncalibrated.** They rank surfaces from
  published thresholds; they do not predict dates, and they know nothing about
  roof material.
- For House 1 only: dimensions are photo-estimated and wall directions carry
  **26°** of uncertainty. None of that applies to the city, where geometry is
  measured.

---

## Five bugs worth knowing about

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
4. **Roof faces took their colour from across the ridge.** The map coloured a
   face from the nearest patch on the same *building*, and just north of a
   ridge the nearest patch is on the south slope. North-facing error fell from
   39.2 to 16.4 kWh/m²/yr once each face was restricted to its own plane; 10%
   of faces moved by over 200. The two slopes are the entire point of the
   study, so smearing one into the other was not cosmetic.
5. **Buried patches made the whole map red.** Covered above — the physics was
   right and was separately re-verified (within narrow driving-rain bands,
   brighter patches are 157–291 h *drier*; across 546 buildings with both
   slopes, south is 289 h drier than north). What was wrong was the colour
   scale, anchored at zero by patches that should never have been plotted.
