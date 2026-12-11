# See the 3D map on your own machine

The interactive map of Cedar River R1 — 766 buildings with our sunlight and
wetness painted on the real roofs, trees and terrain included.

The scene files are **not in this repo**: the GLBs are ~31 MB each and they
derive from the digital-cousin scene, which carries a no-redistribution licence
on its imagery. You already have that data, so you build them locally. Six steps,
about 2 hours of which 2 h 5 m is the solver running by itself.

---

### 1. Get this repo

```bash
git clone https://github.com/AdityaMelonReturns/3D-modeling.git
cd 3D-modeling/irradiance
```

### 2. Install the dependencies

```bash
pip install numpy pandas scipy pvlib trimesh matplotlib pillow embreex
```

`embreex` is the one that matters — it is Intel's ray tracer. Without it the
occlusion falls back to pure NumPy and the run goes from 2 hours to roughly a
day.

### 3. Drop the R1 scene in

From the digital-cousin build for AOI **R1**, copy three files into
`irradiance/data/`:

```
irradiance/data/scene.glb      the LoD2 buildings + terrain
irradiance/data/scene.json     per-building metadata (address, year, centre lat/lon)
irradiance/data/trees.json     the 6,564 lidar tree crowns
```

Nothing else is needed — no orthophotos, no point clouds.

### 4. Run the solver (~2 h, CPU, no GPU)

```bash
cd city
python rf_solve.py --patch 2.5 --buildings all --roofs-only
```

It pulls one year of weather for the scene centre (PVGIS + Open-Meteo), cuts
every roof into 2.5 m patches, and ray-traces each one against 50,400 building
faces, 1.27M terrain faces and 6,564 trees.

The weather is fetched once and cached in `irradiance/cache/`, so re-runs do not
touch the network. If PVGIS is blocked on your network — it sits behind a
certificate some corporate proxies will not verify — run it once from anywhere
that works and copy the two CSVs from `cache/` across.

Writes to `irradiance/results/`: `R1_patches.csv`, `R1_surfaces.csv`,
`R1_by_building.csv`.

*Want to check it works first?* `--buildings 0:20` does twenty houses in about
three minutes.

### 5. Paint the 3D scene

```bash
python rf_glb.py
```

Writes `R1_scene_SUN.glb`, `R1_scene_WET.glb`, `R1_roofs.json`, `index.html`
and a `R1_neighbourhood.png` overview — all into `irradiance/results/`.

### 6. Open it

```bash
cd ../results
python -m http.server 8777
```

Then open **http://127.0.0.1:8777/index.html** in Chrome.

> It has to be served over http, not opened as a `file://` path — browsers block
> the GLB fetch otherwise, and you get a black screen.

---

## What you are looking at

| | |
|---|---|
| **Sunlight** | bright yellow = most sun, black = least. South-facing slopes win. |
| **Wetness** | red = stays wet all year, green = dries between storms. |
| **Trees / Terrain** | toggles. They were always in the physics — the buttons only hide the drawing. |
| **Click a roof** | its address, pitch, azimuth, area, sunlight, driving rain and hours wet. |
| **Drag / scroll / right-drag** | orbit, zoom, pan. **R** resets the view. |

## Putting it in the digital-cousin viewer instead

`R1_scene_SUN.glb` keeps the original node layout (`terrain`, `roofs`, `walls`,
plus a `trees` node). Drop it in as `viewer/public/<AOI>/scene.glb` and the
existing viewer renders it with the irradiance colours in place of the
orthophoto texture.
