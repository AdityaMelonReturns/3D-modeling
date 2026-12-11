"""Step 2c -- wind-driven rain per surface patch, with geometric shelter.

Method
------
Quantity comes from ISO 15927-3, the standard airfield driving-rain index:

    I = (2/9) * v * r^(8/9) * cos(D - theta)     [litres/m2 per hour]

with v the 10 m wind speed, r the hourly rainfall, D the direction the wind
blows FROM and theta the wall's outward normal azimuth. Summed over the year
this is the wall driving-rain index. Only hours where cos(D - theta) > 0 count:
rain cannot be driven onto a wall the wind is blowing away from.

Shelter comes from the same ray-casting used for sun. Rain arrives along a
vector that is horizontal at the wind speed and falling at the drop's terminal
velocity, so its elevation below horizontal is atan(v_terminal / v_wind). A ray
is cast from each patch back along that vector; if it hits the building, that
patch is sheltered for that hour. This is what puts the dry band under an eave
and the weathered band at the bottom of the same wall.

Honest limits, stated rather than buried:
  * The rigorous treatment of wind-driven rain is CFD -- the wind field bends
    around the building and concentrates rain at corners and the top of walls
    (Blocken & Carmeliet's catch-ratio work). This model has no wind field, so
    it will understate corner and parapet exposure.
  * Terminal velocity is taken as a single representative value rather than a
    drop-size distribution.
  * ISO's terrain, topography and wall factors (C_R, C_T, O, W) are not applied;
    the geometric shelter factor replaces the obstruction/wall factors with
    something computed from the actual geometry.

Usage:  python s31_rain.py "House 1" [--patch 0.25]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import trimesh

import config as C
from building import ground_plane
from raytrace import occlude
from s30_solar import load_building

TERMINAL_VELOCITY_MS = 5.0          # representative raindrop fall speed
MIN_RAIN_MM = 0.05                  # below this an hour is not a rain hour


def fetch_hourly_weather(lat: float, lon: float, year: int) -> tuple[pd.DataFrame, str]:
    """Hourly rain + wind for the site.

    Open-Meteo's archive is ERA5-based, free and needs no key. PVGIS carries
    wind but no precipitation, so it cannot serve this model alone.
    """
    import urllib.request

    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat:.4f}&longitude={lon:.4f}"
           f"&start_date={year}-01-01&end_date={year}-12-31"
           "&hourly=precipitation,wind_speed_10m,wind_direction_10m"
           "&timezone=UTC&wind_speed_unit=ms")
    try:
        with urllib.request.urlopen(url, timeout=45) as r:
            js = json.loads(r.read().decode())
        h = js["hourly"]
        df = pd.DataFrame({
            "time": pd.to_datetime(h["time"], utc=True),
            "rain_mm": np.nan_to_num(np.array(h["precipitation"], dtype=float)),
            "wind_ms": np.nan_to_num(np.array(h["wind_speed_10m"], dtype=float)),
            "wind_dir": np.nan_to_num(np.array(h["wind_direction_10m"], dtype=float)),
        })
        return df, f"Open-Meteo ERA5 archive, {year}"
    except Exception as exc:                                  # noqa: BLE001
        print(f"  (Open-Meteo unavailable: {type(exc).__name__}; using climate normals)")

    # fallback: spread the annual normal over a plausible wet-season pattern
    times = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="1h", tz="UTC")
    month_w = np.array([1.45, 1.15, 1.10, 0.75, 0.55, 0.40,
                        0.20, 0.25, 0.50, 1.15, 1.65, 1.60])
    w = month_w[times.month - 1]
    rng = np.random.default_rng(0)
    wet = rng.random(len(times)) < 0.12 * w / w.mean()
    rain = np.where(wet, rng.gamma(1.4, 0.9, len(times)) * w, 0.0)
    rain *= C.ANNUAL_RAINFALL_MM / rain.sum()
    return pd.DataFrame({
        "time": times, "rain_mm": rain,
        "wind_ms": np.clip(rng.gamma(2.5, C.MEAN_WIND_SPEED_MS / 2.5, len(times)), 0, 25),
        "wind_dir": (C.PREVAILING_WET_SEASON_WIND_DIR
                     + rng.normal(0, 45, len(times))) % 360,
    }), "climate normals (synthetic hourly pattern)"


def rain_vectors(wind_dir: np.ndarray, wind_ms: np.ndarray) -> np.ndarray:
    """Unit vectors pointing back along the incoming rain, i.e. toward its source.

    Wind direction is the bearing the wind comes FROM, so the source direction
    is that bearing, tilted up by atan(v_terminal / v_wind).
    """
    el = np.arctan2(TERMINAL_VELOCITY_MS, np.maximum(wind_ms, 0.3))
    az = np.radians(wind_dir)
    return np.c_[np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]


def solve_surface_rain(surface, wx: pd.DataFrame, occluders, bin_deg: float = 5.0):
    az_s, _ = surface.azimuth_tilt
    pts, n = surface.patches, surface.normal

    rain_hours = wx["rain_mm"].values > MIN_RAIN_MM
    w = wx[rain_hours]
    if not len(w):
        z = np.zeros(len(pts))
        return dict(label=surface.label, kind=surface.kind, azimuth=float(az_s),
                    area_m2=float(surface.area), patch_xyz=pts,
                    wdr_open=0.0, wdr_patch=z, shelter_frac=z, n_rain_hours=0)

    cos_inc = np.cos(np.radians(w["wind_dir"].values - az_s))
    driving = np.where(cos_inc > 0,
                       (2.0 / 9.0) * w["wind_ms"].values
                       * np.power(w["rain_mm"].values, 8.0 / 9.0) * cos_inc, 0.0)
    wdr_open = float(driving.sum())

    # bin incoming rain directions the same way sun directions are binned
    vec = rain_vectors(w["wind_dir"].values, w["wind_ms"].values)
    el = np.degrees(np.arcsin(np.clip(vec[:, 2], -1, 1)))
    key = np.c_[np.round(w["wind_dir"].values / bin_deg).astype(int),
                np.round(el / bin_deg).astype(int)]
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    caz, cel = np.radians(uniq[:, 0] * bin_deg), np.radians(uniq[:, 1] * bin_deg)
    dirs = np.c_[np.cos(cel) * np.sin(caz), np.cos(cel) * np.cos(caz), np.sin(cel)]

    hits_front = dirs @ n > 1e-6
    exposure = np.zeros((len(pts), len(dirs)))
    if hits_front.any():
        fd = dirs[hits_front]
        o = np.repeat(pts, len(fd), axis=0)
        d = np.tile(fd, (len(pts), 1))
        weight = np.ones(len(o))
        for mesh, trans in occluders:
            weight *= np.where(occlude(o, d, mesh), trans, 1.0)
        exposure[:, hits_front] = weight.reshape(len(pts), len(fd))

    wdr_patch = (exposure[:, inv] * driving).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        shelter = np.where(wdr_open > 0, 1.0 - wdr_patch / wdr_open, 0.0)

    return dict(label=surface.label, kind=surface.kind, azimuth=float(az_s),
                area_m2=float(surface.area), patch_xyz=pts,
                wdr_open=wdr_open, wdr_patch=wdr_patch, shelter_frac=shelter,
                n_rain_hours=int(rain_hours.sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    ap.add_argument("--patch", type=float, default=C.PATCH_SIZE_M)
    a = ap.parse_args()
    tag = a.house.replace(" ", "")

    b, p = load_building(a.house)
    surfaces = b.surfaces(a.patch)
    occ = [(trimesh.util.concatenate([b.mesh(), ground_plane(b.centre)]), 0.0)]

    print(f"=== {a.house}: wind-driven rain (ISO 15927-3 + geometric shelter) ===")
    wx, src = fetch_hourly_weather(p["origin_lat"], p["origin_lon"], C.SIM_YEAR)
    print(f"  weather: {src}")
    print(f"  annual rainfall {wx['rain_mm'].sum():.0f} mm over "
          f"{(wx['rain_mm'] > MIN_RAIN_MM).sum()} rain hours; "
          f"mean wind {wx['wind_ms'].mean():.1f} m/s")
    wet = wx[wx["rain_mm"] > MIN_RAIN_MM]
    rose = np.histogram(wet["wind_dir"], bins=8, range=(0, 360),
                        weights=wet["rain_mm"])[0]
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    print("  rain-weighted wind rose: "
          + "  ".join(f"{nm} {100 * v / rose.sum():.0f}%" for nm, v in zip(names, rose)))

    rows, prows = [], []
    for s in surfaces:
        r = solve_surface_rain(s, wx, occ)
        k = r["wdr_patch"]
        mean = float(k.mean()) if len(k) else 0.0
        rows.append(dict(surface=r["label"], kind=r["kind"],
                         azimuth_deg=round(r["azimuth"], 1),
                         area_m2=round(r["area_m2"], 1),
                         wdr_unsheltered_l_m2=round(r["wdr_open"], 1),
                         wdr_mean_l_m2=round(mean, 1),
                         wdr_min_l_m2=round(float(k.min()), 1) if len(k) else 0.0,
                         wdr_max_l_m2=round(float(k.max()), 1) if len(k) else 0.0,
                         shelter_pct=round(100 * float(r["shelter_frac"].mean()), 1)))
        xyz = r["patch_xyz"]
        prows.append(pd.DataFrame({"surface": r["label"], "kind": r["kind"],
                                   "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
                                   "wdr_l_m2": k, "shelter_frac": r["shelter_frac"]}))
        print(f"    {r['label']:16s} az {r['azimuth']:5.1f} | "
              f"{mean:6.1f} l/m2/yr (open {r['wdr_open']:6.1f}, "
              f"sheltered {100 * float(r['shelter_frac'].mean()):4.1f}%)")

    pd.DataFrame(rows).to_csv(C.TABLES / f"{tag}_surfaces_rain.csv", index=False)
    pd.concat(prows, ignore_index=True).to_csv(C.TABLES / f"{tag}_patches_rain.csv",
                                               index=False)
    print(f"\n-> {(C.TABLES / f'{tag}_surfaces_rain.csv').relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
