# The physics, in full

Every formula the pipeline uses, the angle conventions behind them, and the
value of every constant. Written so the numbers can be checked rather than
taken on trust.

Each section names the file it lives in and the test that guards it.

---

## 1. Angle conventions

Everything is in **ENU**: x east, y north, z up. Get this wrong and north and
south roofs swap, which is the one comparison the project exists to make.

| Symbol | Meaning | Convention |
|---|---|---|
| **α** | surface azimuth | degrees clockwise from **north**. 0 = N, 90 = E, 180 = S, 270 = W |
| **β** | surface tilt | degrees from horizontal. 0 = flat roof, 90 = vertical wall |
| **Z** | solar zenith | degrees from vertical. 0 = overhead, 90 = horizon |
| **γ<sub>s</sub>** | solar azimuth | same convention as α |
| **h** | solar altitude | 90 − Z |
| **θ** | angle of incidence | between the sun and the surface normal |
| **ζ** | sky patch zenith angle | 0 at the zenith |
| **γ** | sun-to-patch angle | angular separation of a sky patch from the sun |

The outward surface normal is

```
n = ( sin α · sin β ,  cos α · sin β ,  cos β )
```

so a flat roof gives `n = (0, 0, 1)`, and a south wall (α = 180°, β = 90°)
gives `n = (0, −1, 0)` — pointing south, as it must.

The sun direction uses the same frame:

```
s = ( cos h · sin γs ,  cos h · cos γs ,  sin h )
```

and the angle of incidence is simply `cos θ = s · n`.

→ `engine/v1_v2/geo.py`, guarded by `tests/test_geometry.py::TestOrientation`

---

## 2. Sun

Total irradiance on a patch, every hour, is three separate terms:

```
POA  =  beam  +  sky diffuse  +  ground reflected          [W/m²]
```

Annual energy is the hourly sum ÷ 1000, giving **kWh/m²/yr**.

### 2.1 Beam (direct sunlight)

```
beam = DNI · max(cos θ, 0) · V(s)
```

`V(s)` is 1 if the sun is visible from that patch and 0 if something blocks it
— settled by casting a ray from the patch toward the sun and testing it against
every occluder. Partial transmitters (trees) multiply instead of blocking:
`V = Π τᵢ` over everything the ray passes through.

Sun directions are binned to **2°** before tracing, so the 8,760 hours collapse
to a few hundred distinct directions. Shading geometry does not change
meaningfully inside 2°, and it is what makes a city solve finish in hours.

### 2.2 Sky diffuse — the daylight coefficient method

The sky is not treated as uniform. It is divided into the **145 Tregenza
patches**: seven bands of constant altitude plus a zenith cap.

| Band centre altitude | Patches |
|---|---|
| 6° | 30 |
| 18° | 30 |
| 30° | 24 |
| 42° | 24 |
| 54° | 18 |
| 66° | 12 |
| 78° | 6 |
| zenith cap | 1 |

Each band is 12° tall, so a patch's solid angle is

```
ω = (2π / n_band) · ( sin a₂ − sin a₁ )
```

and the 145 of them sum to **2π steradians exactly** — a complete hemisphere.

Each patch gets a radiance from the **Perez all-weather model** (Perez, Seals &
Michalsky 1993). Relative luminance of a patch at zenith angle ζ, sitting γ
away from the sun:

```
lv(ζ, γ) = [ 1 + a · exp( b / cos ζ ) ] · [ 1 + c · exp( d · γ ) + e · cos²γ ]
```

The first bracket is the **gradation** (how brightness varies with height above
the horizon), the second the **indicatrix** (brightening around the sun). The
five coefficients come from a table of eight sky-clearness bins, each
interpolated as `x = x₁ + x₂·Z + Δ·(x₃ + x₄·Z)`.

The two quantities that pick the bin and interpolate within it:

```
sky clearness    ε = [ (DHI + DNI)/DHI + κZ³ ] / [ 1 + κZ³ ]      κ = 1.041
sky brightness   Δ = DHI · m / I₀                                  (m = air mass)
```

ε runs from 1 (solid overcast) to above 6 (clear blue). Bin edges are
1.065, 1.230, 1.500, 1.950, 2.800, 4.500, 6.200. Bin 1 uses the special forms
for c and d given in the paper, because the linear expression goes unstable
there.

**Δ is clamped to [0.01, 0.6]**, the range Perez fitted. Past ~0.6 the
coefficient `b` turns positive and `exp(b/cos ζ)` inverts the dome, making the
horizon brighter than the zenith by up to eight orders of magnitude. Since the
dome is renormalised to DHI afterwards, an inverted sky conserves energy
perfectly and would never show up in an energy check — it would simply move the
hour's diffuse onto the horizon ring, which is exactly where neighbours and
trees block it. Measured over a synthetic Pacific-Northwest year Δ peaks at
0.44 and never reaches the ceiling, so this is a guard rail, not a correction.

Air mass is Kasten-Young, clipped at the horizon:

```
m = 1 / [ cos Z + 0.50572 · (96.07995 − Z)^−1.6364 ]
```

Whatever shape Perez produces, it is then **normalised so the dome reproduces
the hour's DHI exactly**:

```
L = lv · DHI / Σ ( lv · cos ζ · ω )
```

This is the step that makes total diffuse energy conserved by construction. The
patch's share is then

```
sky diffuse = Σ over 145 patches [ L · max(n · d, 0) · ω · V(d) ]
```

with the same visibility term `V` as the beam. Because the geometry factor
`max(n · d, 0) · ω` does not depend on the hour, it is computed once per
surface and reused for all 8,760 — that is the daylight-coefficient idea, and
it is why this is tractable at all.

### 2.3 Ground reflected

```
ground = GHI · ρ · F_ground          ρ = 0.2 (albedo)
```

`F_ground` is the fraction of the patch's hemisphere occupied by ground, found
by casting **300 cosine-weighted rays** (4,000 in the tests) and counting those
that reach the ground *and* are not intercepted on the way. For an unobstructed
plane this converges on the closed form

```
F_ground = ½ · (1 − cos β)
```

which is 0 for a flat roof and 0.5 for a vertical wall.

> This is where the worst bug in the project lived. The ground was in the
> occluder list and `F_ground` was being measured as "rays *not* blocked" — so
> every ray that found the ground counted as blocked and ground-reflected light
> collapsed to zero. Worth **+105 kWh/m²/yr** on every surface.

→ `engine/v3/solver3.py`, guarded by `tests/test_solver.py` (five orientations
against pvlib, and the view factor against the closed form)

---

## 3. Rain

Rain reaching a surface has **two** components, and the split matters.

```
R_driving = R · max(cos β, 0)  +  (2/9) · v · R^(8/9) · sin β · max(cos(D − α), 0)
            └──── free fall ────┘   └──────────── wind driven ────────────────┘
```

| Symbol | Meaning | Unit |
|---|---|---|
| R | rainfall in the hour, on the horizontal | mm/h |
| v | wind speed at 10 m | m/s |
| D | wind direction, degrees it blows **from** | ° |
| α, β | surface azimuth and tilt | ° |

The wind-driven term is the **ISO 15927-3** driving-rain index. The standard
states it for a *vertical wall*; the `sin β` generalises it to any tilt, and at
β = 90° it reduces exactly to the ISO form.

Two limits make it obvious:

- **flat roof** (β = 0): `R_driving = R`. All free fall, wind direction
  irrelevant.
- **vertical wall** (β = 90): no free fall at all; pure wind-driven, and zero
  on the leeward side where `cos(D − α) < 0`.

> The second bug: the ISO wall formula was being applied to roofs on its own.
> Roofs have barely any azimuth, so `cos(D − α)` was near-arbitrary, and free
> fall was missing entirely. Roofs came out **~6× under-counted**.

Sheltering is handled the same way as sunlight — rain is traced along the
**drop's** path, not straight down. A drop falls at terminal velocity 5 m/s
while being carried sideways at the wind speed, so it arrives along

```
elevation = atan( v_terminal / v_wind )
```

Those directions are binned to 5°. Hours below **0.05 mm** are skipped.

→ `engine/v3/solver3.py`, guarded by `tests/test_moisture.py::TestRainOnATiltedSurface`

---

## 4. Trees

A canopy is not a wall. Each crown is an **analytic ellipsoid** — one quadratic
per ray rather than hundreds of triangles — and it transmits rather than blocks:

```
τ(month) = τ_leaf      during leaf-on
           τ_bare      during leaf-off
```

| Profile | τ in leaf | τ bare | In leaf |
|---|---|---|---|
| evergreen (conifer) | 0.08 | 0.08 | all year — no seasonal change |
| deciduous (broadleaf) | 0.18 | 0.62 | May – October |
| shrub | 0.25 | 0.55 | May – October |
| constant | 0.15 | 0.15 | v2 behaviour, kept for comparison |

Month by month, deciduous runs
`J.62 F.62 M.62 A.62 M.19 J.18 J.18 A.18 S.18 O.18 N.62 D.62`.

A bare broadleaf passing 62% of light against 18% in summer is a large seasonal
swing, and the bare half is the wet half of the year here — so it matters most
exactly where it matters most.

→ `engine/v3/canopy.py`

---

## 5. Wetness — the part that is the point

Rain tells you what lands. **Time of wetness** tells you what rots. They are
not the same, and ranking by the first gets the answer backwards.

An hourly water balance on every patch. `W` is the water film in mm:

```
W ← min( W + R_driving − E , W_max )        W_max = 0.30 mm
wet if W > 0.02 mm
```

Anything above `W_max` runs off. `E` is **Penman** evaporation for a wetted
surface, mm/h:

```
E = Δ/(Δ+γ) · Rn/λ  +  γ/(Δ+γ) · [ 6.43 (1 + 0.536 u) · VPD / λ ] / 24
    └─ radiation ─┘     └──────────── aerodynamic ────────────────┘
```

with

```
es  = 0.6108 · exp( 17.27 T / (T + 237.3) )        Tetens, kPa
Δ   = 4098 · es / (T + 237.3)²                     kPa/K
VPD = es − es · RH/100
Rn  = max( 0.70 · POA − 45 , 0 )                   W/m², then to MJ/m²/h
```

| Constant | Value | What it is |
|---|---|---|
| λ | 2.45 MJ/kg | latent heat of vaporisation |
| γ | 0.0665 kPa/K | psychrometric constant at sea level |
| absorptivity | 0.70 | shortwave absorbed by a weathered surface |
| long-wave loss | 45 W/m² | net radiative loss to the sky |
| W_max | 0.30 mm | film held before run-off |
| wet threshold | 0.02 mm | below this, counted dry |

Wind at the surface is reduced for shelter:

```
u = u₁₀ · sqrt( SVF / 0.5 )
```

Full speed on an exposed vertical wall (SVF ≈ 0.5), about 40% under a deep
eave (SVF ≈ 0.08). First-order, and stated as such — the rigorous answer needs
a wind field.

Reported per patch: **hours wet**, longest unbroken wet spell, number of
wetting events, total evaporation, total driving rain. Bands follow the spirit
of ISO 9223:

| Hours/yr | Band |
|---|---|
| ≤ 250 | dry |
| 250 – 1,000 | occasionally damp |
| 1,000 – 2,500 | frequently damp |
| 2,500 – 4,500 | persistently wet |
| > 4,500 | almost always wet |

### Why this is the whole point

House 1's two roof slopes, same size, same 45° pitch, opposite directions:

| | South (α = 164.5°) | North (α = 344.5°) |
|---|---|---|
| driving rain | **1,247** l/m²/yr | 1,025 l/m²/yr |
| sunlight | 1,466 kWh/m²/yr | 562 kWh/m²/yr |
| **hours wet** | **2,656** | **3,277** |

The south slope catches *more* rain and is wet *621 fewer hours a year*,
because it gets 2.6× the sun and dries between storms. Any index built on
rainfall ranks these two exactly the wrong way round.

→ `engine/v3/moisture.py`, guarded by
`tests/test_moisture.py::TestTimeOfWetness::test_sun_shortens_the_wet_spell`

---

## 6. Which patches are real

A patch centre laid on a roof plane can land **inside** a neighbouring LoD2
solid, because reconstructed solids overlap. Such a patch sees none of the 145
sky patches, so the solver records zero beam, zero diffuse, zero ground
reflection, zero rain and zero wetness. Those zeros are artifacts of the
reconstruction, not measurements of a dark roof.

**The test is `svf == 0`.** A patch that can see no part of a 2π hemisphere is
enclosed; an exposed surface, however deeply shaded, retains some small view.
In Cedar River R1 every one of the 2,487 affected patches has `svf = 0.000`
*and* zero sun *and* zero rain *and* zero wetness simultaneously, so this is an
unambiguous test rather than a threshold that needs tuning.

```
35,972 roof patches
  33,485 valid     (93.1%)
   2,487 buried    (6.9%)   → excluded from every mean and every colour scale

3,256 roof planes
   3,253 carried forward
       3 entirely buried, dropped
     431 partly buried, keep their valid patches
```

Carrying the zeros through did three things:

1. **Biased every area-weighted mean low** by about 7% — the headline sun
   figure moved from 913 to **981 kWh/m²/yr** and wetness from 2,926 to
   **3,153 h/yr** once they were removed.
2. **Anchored every percentile colour scale at zero.** Real wetness spans
   2,564–3,507 h — a 943 h range. With the zeros in, the 2nd percentile is 0,
   so that whole range occupies the top fifth of the ramp and every roof,
   open or sheltered, renders the same alarming red. This is a plotting bug
   that looks exactly like a physics bug, and it was reported as one.
3. **Made a genuinely dark north slope indistinguishable** from a modelling
   artifact.

The physics was re-verified separately and is correct: within narrow
driving-rain bands, brighter patches are **157–291 hours drier** in 5 of 6
bands, and across 546 buildings carrying both slopes the south slope is **289
hours drier** than the north. The raw positive correlation between sun and
wetness (r = +0.70) is a confound — exposed patches catch more sun *and* more
rain, and rain dominates.

→ `engine/v3/validity.py`, guarded by `tests/test_validity.py`

---

## 7. What the field predicts

Hours wet and kWh/m² are intermediate quantities. These are the mechanisms
they feed. All six are **indices built from published thresholds**, not models
calibrated against surveyed buildings — they rank surfaces, they do not
predict dates.

### 7.1 Moss and algae

Colonisation needs water for long enough to metabolise *and* shade — direct
sun both desiccates and delivers UV. The two are each necessary, so they
**multiply**; averaging them would call a bone-dry shaded roof and a soaking
sunlit roof both "moderate", when neither supports growth.

```
wet   = ramp(hours_wet, 1500, 3000)
shade = 1 − ramp(kWh/m²,  400, 1100)
index = wet · shade · (0.80 + 0.20·ramp(longest_spell_h, 24, 72))
```

`ramp(x, lo, hi)` is 0 below `lo`, 1 above `hi`, linear between.

| Threshold | Value | Why |
|---|---|---|
| wet floor / ceiling | 1,500 / 3,000 h/yr | below, growth is slow and patchy; above, moisture has stopped limiting |
| sun floor / ceiling | 400 / 1,100 kWh/m²/yr | below, deeply shaded; above, an open plane that dries hard |
| spell length | 24 → 72 h | one long unbroken wet period matters more than the same hours split up |

Bands: 0.25 *possible* · 0.45 *likely* · 0.65 *very likely* · 0.85 *near
certain*. The scale is **absolute, not percentile-stretched** — stretching it
would make the worst roof in any neighbourhood look equally bad everywhere.

**Not modelled:** nutrient supply and spore availability (a roof under a tree
gets no credit for the litter it collects), surface material and texture,
pitch-driven run-off, coatings and biocides, and zinc or copper flashing that
suppresses growth for metres downslope. Material matters enormously and we do
not know it.

### 7.2 Timber decay

Decay fungi need free water **and** warmth together. Viitanen's dose-response
work on Scots pine and spruce — which underpins the VTT mould model and the
ASHRAE 160 criteria — puts the practical floor near 5 °C: below that, growth
effectively stops whatever the wetness. Hours wet alone therefore overstates
risk in a cold damp climate, which is precisely this climate.

```
decay_hours = Σ_hours  wet(h) · ramp(T(h), 5 °C, 25 °C)
```

Reported in hours, not as a 0–1 index, so it can be compared against the raw
wet hours it refines. Bands at 150 / 600 / 1,500 h.

### 7.3 Freeze–thaw

Spalling of masonry, render and tile needs the surface to be wet **and** to
cross zero. A dry frost does nothing; a wet mild winter does nothing. What
counts is the number of **transitions**, so 48 hours continuously frozen is
one cycle, not 48.

```
cycles = Σ_hours  wet(h) ∧ (T(h−1) > 0 °C ∧ T(h) ≤ 0 °C)
```

7.2 and 7.3 both need the hourly film series per patch. The city run does not
keep it — 35,972 patches × 8,760 hours would be 2.5 GB — so they run in the
house pipeline, where the arrays are already in memory.

→ `engine/v3/risk.py`, guarded by `tests/test_risk.py`

### 7.4 Solar PV

```
kWp    = area · 0.70 · 0.20 · 1 kW/m²        (STC)
kWh/yr = POA · area · 0.70 · 0.20 · 0.80
```

| Constant | Value | Source |
|---|---|---|
| module efficiency | 0.20 | mono-Si ships at 0.20–0.23; the conservative end |
| performance ratio | 0.80 | inverter, temperature derate, soiling, mismatch, wiring — the standard planning figure for a temperate maritime climate |
| usable fraction | 0.70 | fire-access setbacks, vents, flues, dormers, valleys, edge zone |
| minimum plane | 10 m², 650 kWh/m²/yr | below either, no installer quotes |

POA here is the **shaded** plane-of-array total, so tree and neighbour shading
is already in it — which is the whole reason to compute this from the solved
field rather than from a map of roof areas. Specific yield (kWh per kWp per
year) is `POA × PR`, and lands at 700–1,000 for the Pacific Northwest, which
is the sanity bound the tests assert.

R1: **23.5 MWp** across 168,179 m² of roof, **18.5 GWh/yr**, with 2,436 of
3,253 planes worth quoting.

### 7.5 Rainwater and drainage

The driving-rain total already carries the free-fall term `R·cos β`, so
`wdr × plane area` is the volume arriving on that plane in litres per year,
with tilt accounted for.

```
run-off     = wdr · area · 0.85
harvestable = run-off − events · 0.5 mm · area
peak flow   = max_hourly_rain · area · 0.85 / 3600      l/s
```

0.85 is the usual run-off coefficient for tile and sheet metal; a porous or
deeply textured covering is lower. The 0.5 mm first flush is the diverted
volume per event, carrying dust, moss debris and bird fouling.

**Peak flow is a floor, not a design figure.** An hourly series understates a
true design storm, which is set by a short burst rather than an hour's mean —
use a local rainfall-intensity standard for actual gutter sizing.

R1: **174 Ml/yr** of roof run-off.

### 7.6 UV and coating life

Coatings, sealants, membranes and plastics age with cumulative solar dose, and
manufacturers' accelerated weathering is quoted against total received energy.
About 5% of broadband POA is UV at sea level, so

```
UV dose = POA · 0.05        kWh/m²/yr
```

This is a scaling of POA, so it cannot reorder anything — which is why it
appears in the click panel and gets no map layer of its own. It says which
elevation reaches a repaint first, not when. Bands at 400 / 700 / 1,000
kWh/m²/yr: *sheltered* → *moderate* → *high* → *severe*.

→ `engine/v3/potential.py`, guarded by `tests/test_potential.py`

---

## 8. Weather

| Source | Supplies |
|---|---|
| **PVGIS** typical meteorological year | DNI, GHI, DHI |
| **Open-Meteo ERA5**, one real year | rain, wind speed, wind direction, temperature, humidity |

Every *surface* variable comes from the same real year. This is deliberate:
wind-driven rain is driven by the **correlation** between rain and wind —
storms are windy, fair weather is calm. Pairing a TMY's synthetic wind with a
real year's rain destroys that correlation and under-reports driving rain on
walls by roughly a third.

> The third bug was exactly this: wind and rain were coming from different
> years, so real storms arrived on average winds.

Fetched once, then cached in `cache/`. The simulation year is **2023** — a
365-day year, because 8,760 hours is assumed throughout.

---

## 9. Everything that is approximate

Stated rather than buried:

- **No material absorption or condensation.** Both lengthen wetness, so the
  quoted hours are a **lower bound**.
- **No inter-reflection.** A wall lit by a bright neighbour gets nothing from
  it.
- **Wind shelter is first-order**, scaled by sky view rather than a wind field.
- **145 sky patches** under-resolve the circumsolar peak at low sun: 0.67% of
  daylight hours, 0.33% of annual energy.
- **Sun binned to 2°, rain to 5°.**
- **2,487 of 35,972 R1 patches are buried** inside overlapping LoD2 solids and
  are excluded — see section 6. The exclusion is reported on every run and in
  the viewer's legend; it is never silent.
- **The six predictions in section 7 are uncalibrated indices.** They rank
  surfaces from published thresholds. None has been checked against inspection
  data, and none knows the roof material.
- **House 1 only:** photo-estimated dimensions, wall directions carry **26°**
  of uncertainty. None of this applies to the city, where geometry is measured.

---

## 10. What is checked automatically

`python -m pytest` — 192 tests, about 25 seconds, no network needed.

| Check | Result |
|---|---|
| Sky dome solid angle | 2π exactly |
| Diffuse energy conserved | < 0.5% annual, < 1% worst hour |
| vs pvlib, 5 orientations | all within 3.4% (worst: north roof) |
| Ground view factor vs ½(1 − cos β) | within 0.04 at 0°, 30°, 60°, 90° |
| Overcast dome never inverts | horizon ring < 35% of diffuse |
| Rain at β = 0 and β = 90 | reduces to free fall / ISO wall form |
| Sun shortens a wet spell | the headline finding, as an assertion |
| Water balance closes | evaporation ≤ rain, always |
| City face mapping | 3,256 surface names reproduce the solver's exactly |
| Ridge stays sharp | median error < 20 kWh/m²/yr per plane |
| Buried patch test is not a tuned threshold | `svf > 1e-9`, and 1e-12 still fails |
| Buried zeros collapse a percentile scale | reproduced, then excluded |
| Moss needs both drivers | dry-shaded < 0.05, wet-sunny < 0.05, wet-shaded > 0.9 |
| Moss ranks north above south slope | the House 1 contrast, as an assertion |
| Decay ignores cold wet hours | 100 h at 2 °C scores 0.0 |
| Freeze–thaw counts transitions | 48 h frozen = **one** cycle |
| PV: two routes to the same kWh agree | kWp × specific yield = POA × area × PR |
| PV specific yield 700–1,000 kWh/kWp | Pacific Northwest sanity bound |
| Run-off units | 1,000 mm on 1 m² = 1,000 l |
| Harvest never goes negative | a dry year of brief showers |
| uint16 layer round-trip | error < one quantisation step |
| No real value collides with the NODATA sentinel | 10,000 values, 0 collisions |
| Browser ramp tracks matplotlib | within matplotlib's own 256-entry staircase |
