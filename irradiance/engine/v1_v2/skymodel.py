"""Discretised sky dome with an anisotropic radiance distribution.

Why this exists
---------------
v1 treated diffuse light with a single sky view factor: compute what fraction
of the sky a patch can see, and scale the plane-of-array diffuse by it. That
assumes the sky is uniformly bright when deciding *which* part is blocked.

It is not. On a clear day most diffuse light comes from a bright ring around the
sun and a brighter band near the horizon. An eave blocks the sky directly above
a wall -- which is the *dim* part -- so v1 over-penalised shaded surfaces in
clear weather and under-penalised them in overcast. The error runs the wrong way
in both directions, which is the worst kind.

v2 discretises the sky into Tregenza patches and gives each one a radiance from
the **Perez all-weather luminance model** (Perez, Seals & Michalsky 1993), the
same distribution Radiance's `gendaymtx` uses. Visibility from a surface patch
to each sky patch is then ray-traced once, and reused for all 8,760 hours:

    diffuse(p, h) = sum_s  L(h,s) * cos(theta_ps) * omega_s * V(p,s)

This is the daylight-coefficient method. It costs one ray per (surface patch,
sky patch) pair up front and a matrix product per hour after that -- cheaper
than v1's hemisphere sampling *and* physically right.
"""
from __future__ import annotations

import numpy as np

# Tregenza dome: 7 almucantar bands plus a zenith cap. Standard subdivision
# used by Radiance and the CIE -- 145 patches of near-equal solid angle.
TREGENZA_BANDS = [
    # (band centre altitude deg, number of patches)
    (6.0, 30), (18.0, 30), (30.0, 24), (42.0, 24),
    (54.0, 18), (66.0, 12), (78.0, 6),
]
BAND_HALF_WIDTH = 6.0  # degrees; the zenith cap is handled separately


def tregenza_patches() -> tuple[np.ndarray, np.ndarray]:
    """Return (directions (n,3) unit vectors in ENU, solid_angles (n,)).

    Solid angle of a band segment spanning altitudes [a1, a2] split into n
    patches is (2*pi/n) * (sin a2 - sin a1).
    """
    dirs, omegas = [], []
    for alt_c, n in TREGENZA_BANDS:
        a1 = np.radians(alt_c - BAND_HALF_WIDTH)
        a2 = np.radians(alt_c + BAND_HALF_WIDTH)
        omega = (2 * np.pi / n) * (np.sin(a2) - np.sin(a1))
        for k in range(n):
            az = 2 * np.pi * (k + 0.5) / n
            alt = np.radians(alt_c)
            dirs.append([np.cos(alt) * np.sin(az),
                         np.cos(alt) * np.cos(az),
                         np.sin(alt)])
            omegas.append(omega)
    # zenith cap: everything above the top band
    a1 = np.radians(TREGENZA_BANDS[-1][0] + BAND_HALF_WIDTH)
    omegas.append(2 * np.pi * (1.0 - np.sin(a1)))
    dirs.append([0.0, 0.0, 1.0])
    return np.array(dirs), np.array(omegas)


# Perez all-weather model coefficients, Table 1 of Perez, Seals & Michalsky
# (1993), "All-weather model for sky luminance distribution". Eight sky
# clearness bins; within each, every coefficient x is
#     x = x1 + x2*Z + Delta*(x3 + x4*Z)
# with Z the solar zenith in radians. Bin 1 (overcast) uses a special form for
# c and d, handled in perez_coefficients().
_PEREZ = np.array([
    # a1,a2,a3,a4,   b1,b2,b3,b4,   c1,c2,c3,c4,   d1,d2,d3,d4,   e1,e2,e3,e4
    [1.3525, -0.2576, -0.2690, -1.4366, -0.7670, 0.0007, 1.2734, -0.1233,
     2.8000, 0.6004, 1.2375, 1.0000, 1.8734, 0.6297, 0.9738, 0.2809,
     0.0356, -0.1246, -0.5718, 0.9938],
    [-1.2219, -0.7730, 1.4148, 1.1016, -0.2054, 0.0367, -3.9128, 0.9156,
     6.9750, 0.1774, 6.4477, -0.1239, -1.5798, -0.5081, -1.7812, 0.1080,
     0.2624, 0.0672, -0.2190, -0.4285],
    [-1.1000, -0.2515, 0.8952, 0.0156, 0.2782, -0.1812, -4.5000, 1.1766,
     24.7219, -13.0812, -37.7000, 34.8438, -5.0000, 1.5218, 3.9229, -2.6204,
     -0.0156, 0.1597, 0.4199, -0.5562],
    [-0.5484, -0.6654, -0.2672, 0.7117, 0.7234, -0.6219, -5.6812, 2.6297,
     33.3389, -18.3000, -62.2500, 52.0781, -3.5000, 0.0016, 1.1477, 0.1062,
     0.4659, -0.3296, -0.0876, -0.0329],
    [-0.6000, -0.3566, -2.5000, 2.3250, 0.2937, 0.0496, -5.6812, 1.8415,
     21.0000, -4.7656, -21.5906, 7.2492, -3.5000, -0.1554, 1.4062, 0.3988,
     0.0032, 0.0766, -0.0656, -0.1294],
    [-1.0156, -0.3670, 1.0078, 1.4051, 0.2875, -0.5328, -3.8500, 3.3750,
     14.0000, -0.9999, -7.1406, 7.5469, -3.4000, -0.1078, -1.0750, 1.5702,
     -0.0672, 0.4016, 0.3017, -0.4844],
    [-1.0000, 0.0211, 0.5025, -0.5119, -0.3000, 0.1922, 0.7023, -1.6317,
     19.0000, -5.0000, 1.2438, -1.9094, -4.0000, 0.0250, 0.3844, 0.2656,
     1.0468, -0.3788, -2.4517, 1.4656],
    [-1.0500, 0.0289, 0.4260, 0.3590, -0.3250, 0.1156, 0.7781, 0.0025,
     31.0625, -14.5000, -46.1148, 55.3750, -7.2312, 0.4050, 13.3500, 0.6234,
     1.5000, -0.6426, 1.8564, 0.5636],
])

_EPS_EDGES = np.array([1.065, 1.230, 1.500, 1.950, 2.800, 4.500, 6.200])
_KAPPA = 1.041


def sky_clearness(dni, dhi, zenith_rad):
    """Perez epsilon. Clamped where DHI is tiny to avoid blow-up at night."""
    dhi = np.maximum(dhi, 1e-6)
    z3 = _KAPPA * zenith_rad ** 3
    return ((dhi + dni) / dhi + z3) / (1.0 + z3)


# Perez et al. (1993) fitted the coefficient table over roughly
# 0.01 <= Delta <= 0.6. The expressions are linear in Delta and extrapolate
# badly: past about 0.6 the gradation coefficient b turns positive, and
# exp(b/cos zeta) then makes the horizon brighter than the zenith -- by eight
# orders of magnitude at Delta = 0.9. Because sky_radiance() renormalises the
# dome to DHI afterwards the hour's total energy still comes out right, so an
# inverted dome would be invisible to any energy check; it would just move the
# hour's diffuse onto the horizon ring, where neighbours and trees block it.
#
# This is a guard rail, not a correction. Over a synthetic Pacific-Northwest
# year (8,760 h, 4,302 with DHI > 1) the raw Delta peaks at 0.44 and never
# reaches the ceiling, because DHI and air mass are anti-correlated -- by the
# time air mass is large there is little diffuse left to scale. Annual diffuse
# on four orientations, unobstructed and with the horizon blocked below 20
# degrees, is identical to 0.0% with and without the clamp. It exists so that
# a different climate, a bad weather file or a unit slip cannot silently turn
# the sky upside down. Radiance's gendaymtx bounds the same quantity.
DELTA_MIN, DELTA_MAX = 0.01, 0.6


def sky_brightness(dhi, airmass, dni_extra):
    """Perez delta, clamped to the range the coefficient table was fitted over."""
    delta = dhi * np.maximum(airmass, 1e-6) / np.maximum(dni_extra, 1e-6)
    return np.clip(delta, DELTA_MIN, DELTA_MAX)


def perez_coefficients(eps, delta, zenith_rad):
    """Vectorised a,b,c,d,e for every hour. Shapes in -> (n,) each out."""
    idx = np.digitize(eps, _EPS_EDGES)          # 0..7
    idx = np.clip(idx, 0, 7)
    P = _PEREZ[idx]                              # (n, 20)
    Z = zenith_rad

    def lin(j):                                  # x1 + x2*Z + D*(x3 + x4*Z)
        return P[:, j] + P[:, j + 1] * Z + delta * (P[:, j + 2] + P[:, j + 3] * Z)

    a, b = lin(0), lin(4)
    c, d = lin(8), lin(12)
    e = lin(16)

    # Bin 1 (the overcast end) needs the special forms given in the paper --
    # the linear expression goes unstable there.
    low = idx == 0
    if low.any():
        c1, c2, c3, c4 = P[low, 8], P[low, 9], P[low, 10], P[low, 11]
        d1, d2, d3, d4 = P[low, 12], P[low, 13], P[low, 14], P[low, 15]
        Dl, Zl = delta[low], Z[low]
        c[low] = np.exp(np.power(np.maximum(Dl * (c1 + c2 * Zl), 0.0), c3)) - c4
        d[low] = -np.exp(Dl * (d1 + d2 * Zl)) + d3 + Dl * d4
    return a, b, c, d, e


def relative_luminance(a, b, c, d, e, cos_zeta, gamma):
    """Perez sky element relative luminance.

    lv = (1 + a*exp(b/cos zeta)) * (1 + c*exp(d*gamma) + e*cos^2 gamma)

    cos_zeta: cosine of the sky element's zenith angle (n_hours, n_sky)
    gamma:    angle between sky element and sun, radians (n_hours, n_sky)
    """
    cz = np.maximum(cos_zeta, 0.01)              # avoid the horizon singularity
    t1 = 1.0 + a[:, None] * np.exp(b[:, None] / cz)
    t2 = (1.0 + c[:, None] * np.exp(d[:, None] * gamma)
          + e[:, None] * np.cos(gamma) ** 2)
    return np.maximum(t1 * t2, 0.0)


def sky_radiance(sky, sun_dirs, sky_dirs, sky_omegas):
    """Radiance of each sky patch for each hour, W/m^2/sr.

    Normalised so that the cosine-weighted integral over the dome reproduces
    the hour's DHI exactly -- so however the distribution is shaped, the total
    diffuse energy is conserved and matches the weather file.

    Returns (n_hours, n_sky).
    """
    zen = np.radians(sky.solar_zenith)
    dni = np.nan_to_num(sky.dni)
    dhi = np.nan_to_num(sky.dhi)
    extra = sky.dni_extra if sky.dni_extra is not None else np.full_like(dhi, 1361.0)

    # Kasten-Young air mass, clipped at the horizon
    z_deg = np.clip(sky.solar_zenith, 0, 89.5)
    am = 1.0 / (np.cos(np.radians(z_deg))
                + 0.50572 * (96.07995 - z_deg) ** -1.6364)

    eps = sky_clearness(dni, dhi, zen)
    delta = sky_brightness(dhi, am, extra)
    a, b, c, d, e = perez_coefficients(eps, delta, zen)

    cos_zeta = np.broadcast_to(sky_dirs[:, 2], (len(dhi), len(sky_dirs)))
    cos_gamma = np.clip(sun_dirs @ sky_dirs.T, -1.0, 1.0)
    gamma = np.arccos(cos_gamma)

    lv = relative_luminance(a, b, c, d, e, cos_zeta, gamma)

    # normalise: sum(lv * cos_zeta * omega) == DHI
    denom = (lv * np.maximum(cos_zeta, 0.0) * sky_omegas[None, :]).sum(axis=1)
    scale = np.where(denom > 1e-9, dhi / np.maximum(denom, 1e-9), 0.0)
    L = lv * scale[:, None]
    return np.where(np.isfinite(L), L, 0.0)
