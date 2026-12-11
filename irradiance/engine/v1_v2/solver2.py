"""v2 irradiance solver: daylight coefficients over a discretised sky.

Difference from v1
------------------
v1 scaled the plane-of-array diffuse by a single sky view factor. v2 resolves
the sky into 145 Tregenza patches, gives each an anisotropic radiance from the
Perez model, and ray-traces visibility to each one. Diffuse then becomes

    E_diff(p, h) = sum_s  L(h,s) * cos(theta_ps) * omega_s * V(p,s)

Both the visibility matrix V and the geometric term are computed once and
reused across all 8,760 hours, so the whole year is one matrix product per
surface. It is more accurate than v1 and roughly the same cost.

Direct beam is unchanged in principle -- exact per-patch ray casting against
binned sun directions -- but now shares the same occluder list.
"""
from __future__ import annotations

import numpy as np
import pvlib

from raytrace import occlude
from skymodel import sky_radiance, tregenza_patches


def _bin_sun(sky, bin_deg: float = 2.0):
    up = sky.elevation > 0.5
    key = np.c_[np.round(sky.solar_azimuth[up] / bin_deg).astype(int),
                np.round(sky.elevation[up] / bin_deg).astype(int)]
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    az, el = np.radians(uniq[:, 0] * bin_deg), np.radians(uniq[:, 1] * bin_deg)
    dirs = np.c_[np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]
    return up, inv, dirs


def _transmission(origins, directions, occluders):
    """Product of transmittances along each ray. 1.0 = clear, 0.0 = fully blocked."""
    w = np.ones(len(origins))
    for geom, trans in occluders:
        hit = occlude(origins, directions, geom)
        w *= np.where(hit, trans, 1.0)
    return w


def solve(surface, sky, occluders, *, albedo=0.2, sun_bin_deg=2.0,
          ground_samples=400, seed=0, ground_mesh=None):
    """Annual per-patch irradiance for one surface.

    Returns a dict with per-patch annual kWh/m2 split into beam / sky-diffuse /
    ground-reflected, plus the unobstructed reference for each.
    """
    pts = surface.patches
    n = surface.normal
    n_pts = len(pts)
    az_s, tilt_s = surface.azimuth_tilt

    sky_dirs, sky_omega = tregenza_patches()
    sun_dirs_all = sky.sun_vectors()
    L = sky_radiance(sky, sun_dirs_all, sky_dirs, sky_omega)       # (hours, 145)

    # ---------------------------------------------------------------- diffuse
    # geometric term: how much each sky patch would contribute if fully visible
    cos_sky = np.maximum(sky_dirs @ n, 0.0)                        # (145,)
    geom = cos_sky * sky_omega                                     # (145,)
    live = geom > 1e-9

    V = np.zeros((n_pts, len(sky_dirs)))
    if live.any():
        sd = sky_dirs[live]
        o = np.repeat(pts, len(sd), axis=0)
        d = np.tile(sd, (n_pts, 1))
        V[:, live] = _transmission(o, d, occluders).reshape(n_pts, len(sd))

    sky_diff = (L * geom[None, :]) @ V.T                           # (hours, n_pts)
    sky_diff_open = (L * geom[None, :]).sum(axis=1)                # (hours,)

    # ------------------------------------------------------- ground reflected
    # The ground view factor is the fraction of the patch's hemisphere that
    # actually SEES ground -- not the fraction that escapes. v1 of this block
    # had the test inverted, which zeroed the component.
    rng = np.random.default_rng(seed)
    u1, u2 = rng.random(ground_samples), rng.random(ground_samples)
    r_, th = np.sqrt(u1), 2 * np.pi * u2
    local = np.c_[r_ * np.cos(th), r_ * np.sin(th), np.sqrt(np.clip(1 - u1, 0, 1))]
    helper = np.array([0., 0., 1.]) if abs(n[2]) < 0.9 else np.array([1., 0., 0.])
    t1 = np.cross(helper, n); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    hemi = local[:, 0:1] * t1 + local[:, 1:2] * t2 + local[:, 2:3] * n
    down = hemi[:, 2] < 0                      # only downward rays can see ground

    gvf = np.zeros(n_pts)
    if down.any() and ground_mesh is not None:
        dd = hemi[down]
        o = np.repeat(pts, len(dd), axis=0)
        d = np.tile(dd, (n_pts, 1))
        hits_ground = occlude(o, d, ground_mesh).reshape(n_pts, len(dd))
        # something else in the way means that ray never reaches the ground
        blocked = np.zeros_like(hits_ground)
        for geom, trans in occluders:
            if geom is ground_mesh:
                continue
            blocked |= (occlude(o, d, geom).reshape(n_pts, len(dd)) & (trans == 0.0))
        # cosine weighting is already in the sampling, so a plain mean is the VF
        gvf = (hits_ground & ~blocked).sum(axis=1) / len(hemi)

    gvf_open = 0.5 * (1 - np.cos(np.radians(tilt_s)))               # analytic
    ghi = np.nan_to_num(sky.ghi)
    gnd_open = ghi * albedo * gvf_open
    gnd = ghi[:, None] * albedo * gvf[None, :]

    # ------------------------------------------------------------------ beam
    hmask, cell_of_hour, cell_dirs = _bin_sun(sky, sun_bin_deg)
    cos_aoi = cell_dirs @ n
    front = cos_aoi > 1e-6
    lit = np.zeros((n_pts, len(cell_dirs)))
    if front.any():
        fd = cell_dirs[front]
        o = np.repeat(pts, len(fd), axis=0)
        d = np.tile(fd, (n_pts, 1))
        lit[:, front] = _transmission(o, d, occluders).reshape(n_pts, len(fd))

    dni_up = np.nan_to_num(sky.dni)[hmask]
    beam_open_h = dni_up * np.maximum(cos_aoi[cell_of_hour], 0.0)
    beam = (lit[:, cell_of_hour] * beam_open_h[None, :])

    kwh = lambda a: a.sum(axis=0) / 1000.0 if a.ndim == 2 else a.sum() / 1000.0

    beam_p = beam.sum(axis=1) / 1000.0
    sky_p = kwh(sky_diff)
    gnd_p = kwh(gnd)

    sun_hours = ((lit[:, cell_of_hour] > 0.5) & (beam_open_h > 120)[None, :]).sum(axis=1)

    return dict(
        label=surface.label, kind=surface.kind,
        azimuth=float(az_s), tilt=float(tilt_s),
        area_m2=float(surface.area), n_patches=n_pts,
        patch_area=surface.patch_area, patch_xyz=pts,
        kwh_patch=beam_p + sky_p + gnd_p,
        beam_patch=beam_p, sky_patch=sky_p, gnd_patch=gnd_p,
        kwh_open=float(beam_open_h.sum() / 1000.0 + sky_diff_open.sum() / 1000.0
                       + gnd_open.sum() / 1000.0),
        beam_open=float(beam_open_h.sum() / 1000.0),
        sky_open=float(sky_diff_open.sum() / 1000.0),
        gnd_open=float(gnd_open.sum() / 1000.0),
        svf=V @ (sky_omega) / (2 * np.pi),
        sun_hours_patch=sun_hours.astype(float),
        sun_hours_open=float((beam_open_h > 120).sum()),
    )


def summarise(r: dict) -> dict:
    k = r["kwh_patch"]
    w = np.full(len(k), r["patch_area"])
    mean = float(np.average(k, weights=w))
    return dict(
        surface=r["label"], kind=r["kind"],
        azimuth_deg=round(r["azimuth"], 1), tilt_deg=round(r["tilt"], 1),
        area_m2=round(r["area_m2"], 1), n_patches=r["n_patches"],
        kwh_m2_unshaded=round(r["kwh_open"], 1),
        kwh_m2_mean=round(mean, 1),
        kwh_m2_min=round(float(k.min()), 1), kwh_m2_max=round(float(k.max()), 1),
        shading_loss_pct=round(100 * (1 - mean / r["kwh_open"]), 1) if r["kwh_open"] else 0.0,
        beam_mean=round(float(np.average(r["beam_patch"], weights=w)), 1),
        sky_mean=round(float(np.average(r["sky_patch"], weights=w)), 1),
        gnd_mean=round(float(np.average(r["gnd_patch"], weights=w)), 1),
        svf_mean=round(float(np.average(r["svf"], weights=w)), 3),
        sun_hours_mean=round(float(np.average(r["sun_hours_patch"], weights=w))),
    )
