"""Shared fixtures.

The suite runs with no network and no licensed scene data. Anything that needs
the Cedar River scene is skipped rather than failed, so a clean clone is green.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "engine" / "v1_v2", ROOT / "engine" / "v3", ROOT / "city"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SCENE = ROOT / "data" / "scene.glb"
needs_scene = pytest.mark.skipif(
    not SCENE.exists(), reason="Cedar River scene not present (licensed, local only)")


def synthetic_weather(n_days=4, lat=47.2, lon=-123.1, tz="US/Pacific",
                      year=2023, clearness=0.72):
    """A small Weather built from real solar geometry and a clear-sky model.

    Real pvlib solar positions so the sun actually moves, then a Haurwitz
    clear-sky GHI split into beam and diffuse. No network, no TMY file, and
    short enough that a full solve runs in a test.
    """
    import pvlib
    from weather3 import Weather

    loc = pvlib.location.Location(lat, lon, tz, 0.0)
    # spread the days across the year so summer and winter geometry both appear
    days = pd.to_datetime([f"{year}-{m:02d}-15" for m in
                           np.linspace(1, 12, n_days).round().astype(int)])
    times = pd.DatetimeIndex(
        np.concatenate([pd.date_range(d, periods=24, freq="1h").values for d in days])
    ).tz_localize(tz)

    sp = loc.get_solarposition(times)
    zen = sp["apparent_zenith"].values
    azi = sp["azimuth"].values
    extra = pvlib.irradiance.get_extra_radiation(times).values

    cosz = np.cos(np.radians(np.clip(zen, 0, 90)))
    ghi = np.where(zen < 90, 1098.0 * cosz * np.exp(-0.059 / np.maximum(cosz, 1e-3)), 0.0)
    ghi *= clearness / 0.75
    dhi = np.clip(ghi * 0.22, 0, None)
    dni = np.where(cosz > 0.01, np.clip((ghi - dhi) / np.maximum(cosz, 1e-3), 0, 1100), 0.0)

    n = len(times)
    rng = np.random.default_rng(0)
    return Weather(
        times=times, solar_zenith=zen, solar_azimuth=azi,
        dni=dni, ghi=ghi, dhi=dhi, dni_extra=extra,
        temp_air=np.full(n, 12.0), rel_humidity=np.full(n, 78.0),
        wind_speed=np.full(n, 3.0), wind_dir=np.full(n, 200.0),
        rain_mm=rng.gamma(0.4, 0.8, n) * (rng.random(n) < 0.25),
        source="synthetic (test)")


@pytest.fixture(scope="session")
def wx():
    return synthetic_weather()


def flat_surface(azimuth_deg, tilt_deg, size=6.0, step=1.5, at=(0.0, 0.0, 10.0)):
    """A square planar Surface at the given orientation, gridded into patches."""
    from building import Surface, _grid_polygon
    from geo import azimuth_tilt_to_normal

    n = azimuth_tilt_to_normal(azimuth_deg, tilt_deg)
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(helper, n); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    c = np.asarray(at, float)
    h = size / 2
    verts = np.array([c - h*e1 - h*e2, c + h*e1 - h*e2, c + h*e1 + h*e2, c - h*e1 + h*e2])
    s = Surface(f"test_{azimuth_deg:.0f}_{tilt_deg:.0f}", "roof", verts, n)
    s.patches, s.patch_area = _grid_polygon(verts, n, step)
    return s
