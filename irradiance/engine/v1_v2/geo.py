"""Local ENU projection and solar geometry helpers."""
from __future__ import annotations

import numpy as np

M_PER_DEG_LAT = 111320.0


def enu(lat, lon, lat0, lon0):
    """Project lat/lon to local east/north metres about (lat0, lon0).

    Flat-earth approximation -- exact enough over a site tens of metres across,
    and well inside the ~4-5 m GPS uncertainty these photos carry.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    m_per_deg_lon = M_PER_DEG_LAT * np.cos(np.radians(lat0))
    return (lon - lon0) * m_per_deg_lon, (lat - lat0) * M_PER_DEG_LAT


def azimuth_tilt_to_normal(azimuth_deg, tilt_deg):
    """(azimuth, tilt) in true-north convention -> unit normal in ENU.

    azimuth: compass bearing the surface faces (0=N, 90=E, 180=S, 270=W)
    tilt:    0 = horizontal facing up, 90 = vertical
    Returns (east, north, up).
    """
    az = np.radians(np.asarray(azimuth_deg, float))
    ti = np.radians(np.asarray(tilt_deg, float))
    return np.stack([np.sin(ti) * np.sin(az),
                     np.sin(ti) * np.cos(az),
                     np.cos(ti)], axis=-1)


def normal_to_azimuth_tilt(n):
    """Unit normal in ENU -> (azimuth, tilt) degrees, true-north convention."""
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    e, nn, u = n[..., 0], n[..., 1], n[..., 2]
    tilt = np.degrees(np.arccos(np.clip(u, -1, 1)))
    az = np.degrees(np.arctan2(e, nn)) % 360.0
    return az, tilt


def angular_difference(a, b):
    """Smallest signed difference a-b in degrees, wrapped to [-180, 180)."""
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0


def profile_angle(sun_el_deg, sun_az_deg, surf_az_deg):
    """Vertical shadow angle of the sun relative to a surface.

    tan(omega) = tan(alpha) / cos(gamma_sun - gamma_surface)

    This is what decides how far an overhang's shadow falls down the wall: a
    horizontal overhang of depth d casts its edge d*tan(omega) below itself.
    Returns NaN where the sun is behind the surface or below the horizon.
    """
    el = np.asarray(sun_el_deg, float)
    cosd = np.cos(np.radians(np.asarray(sun_az_deg, float) - np.asarray(surf_az_deg, float)))
    valid = (el > 0) & (cosd > 1e-3)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = np.degrees(np.arctan(np.tan(np.radians(np.clip(el, 0, 89.9))) / cosd))
    return np.where(valid, omega, np.nan)


def shadow_azimuth(sun_az_deg):
    """Compass bearing a shadow points toward, given the sun's azimuth."""
    return (np.asarray(sun_az_deg, float) + 180.0) % 360.0
