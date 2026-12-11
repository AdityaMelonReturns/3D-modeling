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

## 6. Weather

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

## 7. Everything that is approximate

Stated rather than buried:

- **No material absorption or condensation.** Both lengthen wetness, so the
  quoted hours are a **lower bound**.
- **No inter-reflection.** A wall lit by a bright neighbour gets nothing from
  it.
- **Wind shelter is first-order**, scaled by sky view rather than a wind field.
- **145 sky patches** under-resolve the circumsolar peak at low sun: 0.67% of
  daylight hours, 0.33% of annual energy.
- **Sun binned to 2°, rain to 5°.**
- **~660 of 35,972 R1 patches read exactly 0** — patches buried inside thin
  LoD2 solids where the ray offset fails. They pull the average down. At plane
  level only 3 of 3,256 survive, so the map is clean.
- **House 1 only:** photo-estimated dimensions, wall directions carry **26°**
  of uncertainty. None of this applies to the city, where geometry is measured.

---

## 8. What is checked automatically

`python -m pytest` — 120 tests, about 20 seconds, no network needed.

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
