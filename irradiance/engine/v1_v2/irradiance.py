"""Per-patch annual solar irradiance with self-shading and occlusion.

Method
------
Direct beam is solved exactly per patch: for every hour the sun is up and in
front of the patch, a ray is cast at the sun. Sun directions are binned to a
small angular grid first, because the sun revisits nearly the same position
many times a year and the ray result only depends on direction -- this turns
~4,500 hourly casts per patch into a few hundred.

Diffuse sky is solved by view factor: a cosine-weighted hemisphere sample per
patch gives the fraction of sky it can actually see, and the plane-of-array sky
diffuse is scaled by it. This is the standard sky-view-factor simplification --
it assumes the sky is isotropic when deciding *which* part is blocked, while
still using an anisotropic (Perez/Hay-Davies) model for the total. Under a deep
overhang the blocked sky is disproportionately the bright circumsolar region,
so this slightly over-estimates shaded diffuse. Stated here rather than hidden;
full daylight-coefficient treatment via Radiance is the upgrade path.

Ground-reflected is scaled by the patch's ground view factor the same way.

Everything is CPU-bound and takes about a minute for one house. No GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pvlib

from raytrace import cosine_hemisphere, occlude


@dataclass
class SkyConditions:
    """Hourly driving data plus solar geometry for one site-year.

    Carries wind alongside irradiance because the wind-driven rain model in
    s31_rain.py needs the same hourly series, from the same source year.
    """
    times: pd.DatetimeIndex
    solar_zenith: np.ndarray
    solar_azimuth: np.ndarray
    dni: np.ndarray
    ghi: np.ndarray
    dhi: np.ndarray
    source: str
    dni_extra: np.ndarray = None
    wind_speed: np.ndarray = None
    wind_direction: np.ndarray = None
    temp_air: np.ndarray = None

    @property
    def elevation(self) -> np.ndarray:
        return 90.0 - self.solar_zenith

    def sun_vectors(self) -> np.ndarray:
        """Unit vectors pointing at the sun, in ENU."""
        el = np.radians(self.elevation)
        az = np.radians(self.solar_azimuth)
        return np.c_[np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]


def load_sky(lat: float, lon: float, tz: str, altitude: float = 0.0,
             year: int = 2024, prefer_tmy: bool = True) -> SkyConditions:
    """Hourly irradiance for the site. Tries a real TMY, falls back to clear sky.

    Clear-sky is fine for *relative* results (how much an eave costs a wall) but
    overstates absolute annual totals badly in the Pacific Northwest, where
    overcast dominates. The source is recorded and reported so no one reads a
    clear-sky total as a real yield.
    """
    loc = pvlib.location.Location(lat, lon, tz, altitude)
    times = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="1h", tz=tz)
    if len(times) != 8760:
        raise ValueError(f"{year} is a leap year; use a 365-day year so TMY aligns")
    sp = loc.get_solarposition(times)
    extra = pvlib.irradiance.get_extra_radiation(times).values

    if prefer_tmy:
        try:
            tmy = pvlib.iotools.get_pvgis_tmy(lat, lon, map_variables=True, timeout=40)[0]
            tmy = tmy.tz_convert(tz).sort_index()
            # A TMY stitches months from different years, so align by calendar
            # position (month, day, hour) rather than by timestamp.
            tmy = tmy[~tmy.index.duplicated(keep="first")]
            tmy["_k"] = list(zip(tmy.index.month, tmy.index.day, tmy.index.hour))
            tmy = tmy.drop_duplicates("_k").set_index("_k")
            want = list(zip(times.month, times.day, times.hour))
            sel = tmy.reindex(want)
            miss = sel[["dni", "ghi", "dhi"]].isna().mean().mean()
            if miss < 0.02:
                sel = sel.ffill().bfill()
                return SkyConditions(
                    times, sp["apparent_zenith"].values, sp["azimuth"].values,
                    sel["dni"].values, sel["ghi"].values, sel["dhi"].values,
                    "PVGIS TMY", dni_extra=extra,
                    wind_speed=sel["wind_speed"].values,
                    wind_direction=sel["wind_direction"].values,
                    temp_air=sel["temp_air"].values)
            print(f"  (PVGIS TMY had {miss:.1%} gaps; using clear sky)")
        except Exception as exc:                        # noqa: BLE001
            print(f"  (PVGIS TMY unavailable: {type(exc).__name__}: {exc}; using clear sky)")

    cs = loc.get_clearsky(times, model="ineichen")
    return SkyConditions(times, sp["apparent_zenith"].values, sp["azimuth"].values,
                         cs["dni"].values, cs["ghi"].values, cs["dhi"].values,
                         "Ineichen clear sky", dni_extra=extra)


def _bin_sun(sky: SkyConditions, bin_deg: float = 2.0):
    """Group hours by rounded sun direction. Returns (hour_mask, cell_idx, dirs)."""
    up = sky.elevation > 0.5
    az = sky.solar_azimuth[up]
    el = sky.elevation[up]
    key = np.c_[np.round(az / bin_deg).astype(int), np.round(el / bin_deg).astype(int)]
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    caz = np.radians(uniq[:, 0] * bin_deg)
    cel = np.radians(uniq[:, 1] * bin_deg)
    dirs = np.c_[np.cos(cel) * np.sin(caz), np.cos(cel) * np.cos(caz), np.sin(cel)]
    return up, inv, dirs


def solve_surface(surface, sky: SkyConditions, occluders, *, albedo=0.2,
                  sky_samples=600, sun_bin_deg=2.0, model="haydavies",
                  canopy_transmittance=None, seed=0):
    """Annual per-patch irradiance for one surface.

    occluders: a single mesh, or list of (mesh, transmittance) pairs. A
    transmittance of 0 is opaque (buildings); ~0.15 is a summer broadleaf
    canopy, which passes some beam rather than blocking it outright.

    Returns dict with per-patch annual kWh/m2 (shaded and unobstructed),
    view factors and the direct-beam shaded fraction.
    """
    az_s, tilt_s = surface.azimuth_tilt
    pts = surface.patches
    n = surface.normal
    n_pts = len(pts)

    # ---- plane-of-array components, unobstructed (the reference case)
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt_s, surface_azimuth=az_s,
        solar_zenith=sky.solar_zenith, solar_azimuth=sky.solar_azimuth,
        dni=sky.dni, ghi=sky.ghi, dhi=sky.dhi, albedo=albedo, model=model,
        dni_extra=sky.dni_extra)
    # pvlib returns Series for Series input and bare ndarrays for array input
    beam = np.nan_to_num(np.asarray(poa["poa_direct"], dtype=float))
    sky_dif = np.nan_to_num(np.asarray(poa["poa_sky_diffuse"], dtype=float))
    gnd_dif = np.nan_to_num(np.asarray(poa["poa_ground_diffuse"], dtype=float))

    meshes = occluders if isinstance(occluders, list) else [(occluders, 0.0)]

    # ---- diffuse and ground view factors, per patch
    dirs = cosine_hemisphere(n, sky_samples, seed=seed)
    up = dirs[:, 2] > 0
    o = np.repeat(pts, len(dirs), axis=0)
    d = np.tile(dirs, (n_pts, 1))

    open_w = np.ones(len(o))
    for mesh, trans in meshes:
        hit = occlude(o, d, mesh)
        open_w *= np.where(hit, trans, 1.0)
    open_w = open_w.reshape(n_pts, len(dirs))

    svf = (open_w * up).mean(axis=1) / max(up.mean(), 1e-9) * up.mean()
    gvf = (open_w * ~up).mean(axis=1)
    svf_open, gvf_open = up.mean(), (~up).mean()

    # ---- direct beam, per patch, via binned sun directions
    hmask, cell_of_hour, cell_dirs = _bin_sun(sky, sun_bin_deg)
    cos_aoi = cell_dirs @ n
    front = cos_aoi > 1e-6

    lit_w = np.zeros((n_pts, len(cell_dirs)))
    if front.any():
        fd = cell_dirs[front]
        o = np.repeat(pts, len(fd), axis=0)
        d = np.tile(fd, (n_pts, 1))
        w = np.ones(len(o))
        for mesh, trans in meshes:
            hit = occlude(o, d, mesh)
            w *= np.where(hit, trans, 1.0)
        lit_w[:, front] = w.reshape(n_pts, len(fd))

    beam_up = beam[hmask]
    weights = lit_w[:, cell_of_hour]                      # (n_pts, n_hours_up)
    beam_shaded = (weights * beam_up).sum(axis=1)
    beam_open = beam_up.sum()

    with np.errstate(invalid="ignore", divide="ignore"):
        shaded_frac = np.where(beam_open > 0, 1.0 - beam_shaded / beam_open, 0.0)

    total_open = (beam.sum() + sky_dif.sum() + gnd_dif.sum()) / 1000.0
    total_shaded = (beam_shaded
                    + sky_dif.sum() * svf / max(svf_open, 1e-9)
                    + gnd_dif.sum() * gvf / max(gvf_open, 1e-9)) / 1000.0

    sun_hours = ((weights > 0.5) * (beam_up > 120)).sum(axis=1).astype(float)
    sun_hours_open = float((beam_up > 120).sum())

    return dict(
        label=surface.label, kind=surface.kind, azimuth=float(az_s), tilt=float(tilt_s),
        area_m2=float(surface.area), n_patches=n_pts, patch_area=surface.patch_area,
        patch_xyz=pts,
        kwh_open=float(total_open), kwh_patch=total_shaded,
        svf=svf, gvf=gvf, beam_shaded_frac=shaded_frac,
        sun_hours_patch=sun_hours, sun_hours_open=sun_hours_open,
    )


def summarise(res: dict) -> dict:
    """Collapse a per-patch result to the row that goes in the surface table."""
    k = res["kwh_patch"]
    w = np.full(len(k), res["patch_area"])
    mean = float(np.average(k, weights=w))
    return dict(
        surface=res["label"], kind=res["kind"],
        azimuth_deg=round(res["azimuth"], 1), tilt_deg=round(res["tilt"], 1),
        area_m2=round(res["area_m2"], 1), n_patches=res["n_patches"],
        kwh_m2_unshaded=round(res["kwh_open"], 1),
        kwh_m2_mean=round(mean, 1),
        kwh_m2_min=round(float(k.min()), 1), kwh_m2_max=round(float(k.max()), 1),
        self_shading_loss_pct=round(100 * (1 - mean / res["kwh_open"]), 1) if res["kwh_open"] else 0.0,
        sun_hours_mean=round(float(np.average(res["sun_hours_patch"], weights=w))),
        sun_hours_unshaded=round(res["sun_hours_open"]),
        svf_mean=round(float(np.average(res["svf"], weights=w)), 3),
    )
