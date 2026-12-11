"""Step 2a -- recover building orientation from EXIF alone, no 3D model.

This is the method the brief hints at with "direction vector of the surface
from metadata", and it is what keeps Houses 3 and 4 in the study at all.

A photograph taken square-on to a wall has a camera heading opposite that
wall's outward normal, so heading + 180 is an estimate of the wall azimuth.
Individually each estimate is noisy -- the photographer is never exactly square
on, and phone compasses drift several degrees near metal. Pooled over a whole
shoot they are not: the estimates pile up into modes, one per wall face, and
the modes are recoverable.

The inspection close-ups the reconstruction filter throws away are the *best*
input here. A tight shot of siding or a window is almost by definition taken
square-on to that wall, so this step deliberately uses all frames, not the
filtered subset.

Also estimates the building centre by least-squares intersection of the view
rays, which gives a footprint position without any reconstruction.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import config as C
from geo import angular_difference, enu


def circular_modes(angles_deg: np.ndarray, bandwidth=12.0, min_weight=0.08,
                   grid_step=1.0):
    """Find peaks in a circular distribution by von-Mises-ish kernel density."""
    grid = np.arange(0, 360, grid_step)
    d = angular_difference(grid[:, None], angles_deg[None, :])
    dens = np.exp(-0.5 * (d / bandwidth) ** 2).sum(axis=1)
    dens /= dens.sum() * grid_step

    peaks = []
    for i, g in enumerate(grid):
        lo, hi = dens[(i - 1) % len(grid)], dens[(i + 1) % len(grid)]
        if dens[i] >= lo and dens[i] > hi:
            peaks.append((g, dens[i]))
    peaks.sort(key=lambda p: -p[1])

    out = []
    for g, dv in peaks:
        if any(abs(angular_difference(g, k[0])) < bandwidth * 1.5 for k in out):
            continue
        member = np.abs(angular_difference(angles_deg, g)) < bandwidth * 1.5
        w = member.mean()
        if w >= min_weight:
            a = np.radians(angles_deg[member])
            refined = np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360
            out.append((float(refined), float(w), int(member.sum()),
                        float(np.std(angular_difference(angles_deg[member], refined)))))
    return sorted(out, key=lambda t: -t[1])


def ray_intersection(origins_xy: np.ndarray, headings_deg: np.ndarray):
    """Least-squares point closest to all camera view rays."""
    th = np.radians(headings_deg)
    d = np.c_[np.sin(th), np.cos(th)]                 # heading is a compass bearing
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for p, u in zip(origins_xy, d):
        P = np.eye(2) - np.outer(u, u)                # project out the ray direction
        A += P
        b += P @ p
    return np.linalg.solve(A, b) if np.linalg.matrix_rank(A) == 2 else origins_xy.mean(0)


def orthogonal_fit(mode_azimuths, weights):
    """Fit a rectangular building: one angle theta, faces at theta+0/90/180/270."""
    best, best_cost = 0.0, np.inf
    for t in np.arange(0, 90, 0.25):
        faces = (t + np.array([0, 90, 180, 270])) % 360
        cost = 0.0
        for a, w in zip(mode_azimuths, weights):
            cost += w * np.min(np.abs(angular_difference(a, faces))) ** 2
        if cost < best_cost:
            best, best_cost = t, cost
    return best % 90, float(np.sqrt(best_cost))


def analyse(house: str, df: pd.DataFrame) -> dict:
    g = df[(df["house"] == house) & df["heading_deg"].notna()].copy()
    # drop the frames the cascade flagged as a different property; keep the
    # close-ups, they are the best square-on evidence we have
    g = g[g["reason"] != "far from house centroid"]

    wall_az = (g["heading_deg"].values + 180.0) % 360.0
    modes = circular_modes(wall_az)

    lat0, lon0 = g["lat"].median(), g["lon"].median()
    e, n = enu(g["lat"].values, g["lon"].values, lat0, lon0)
    centre = ray_intersection(np.c_[e, n], g["heading_deg"].values)

    theta, resid = orthogonal_fit([m[0] for m in modes], [m[1] for m in modes])
    faces = sorted(((theta + k) % 360) for k in (0, 90, 180, 270))

    print(f"\n=== {house} ===  {len(g)} frames with heading")
    print(f"  implied wall azimuths cluster into {len(modes)} modes:")
    for az, w, cnt, sd in modes:
        near = min(faces, key=lambda f: abs(angular_difference(az, f)))
        print(f"    {az:6.1f} deg  weight {w:4.1%}  n={cnt:2d}  spread +/-{sd:4.1f} deg"
              f"   -> nearest rectangular face {near:5.1f} (off by {angular_difference(az, near):+5.1f})")
    print(f"  best-fit rectangular building rotated {theta:.1f} deg, "
          f"faces at {', '.join(f'{f:.1f}' for f in faces)}")
    print(f"  weighted angular residual {resid:.1f} deg")
    print(f"  building centre from ray intersection: E {centre[0]:+.1f} m, N {centre[1]:+.1f} m "
          f"(origin {lat0:.6f}, {lon0:.6f})")

    d_cam = np.hypot(e - centre[0], n - centre[1])
    print(f"  camera standoff from that centre: median {np.median(d_cam):.1f} m, "
          f"range {d_cam.min():.1f}-{d_cam.max():.1f} m")

    return dict(house=house, n_frames=len(g), theta_deg=round(theta, 1),
                faces_deg=[round(f, 1) for f in faces],
                residual_deg=round(resid, 1),
                centre_e=round(float(centre[0]), 2), centre_n=round(float(centre[1]), 2),
                origin_lat=float(lat0), origin_lon=float(lon0),
                n_modes=len(modes),
                modes=[(round(a, 1), round(w, 3), c, round(s, 1)) for a, w, c, s in modes],
                camera_standoff_median_m=round(float(np.median(d_cam)), 1))


def main() -> int:
    houses = sys.argv[1:] or C.HOUSES
    df = pd.read_csv(C.TABLES / "filter_report.csv")
    df["reason"] = df["reason"].fillna("")
    rows = [analyse(h, df) for h in houses if (df["house"] == h).any()]
    out = pd.DataFrame(rows)
    out.to_csv(C.TABLES / "orientation_from_metadata.csv", index=False)
    print(f"\n-> {(C.TABLES / 'orientation_from_metadata.csv').relative_to(C.ROOT)}")
    print("\nThese azimuths come from EXIF alone. They are the independent")
    print("cross-check on whatever the photogrammetry reports, and for Houses 3")
    print("and 4 they are the only direction vectors available.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
