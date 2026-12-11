"""Step 1g -- replace the estimated building dimensions with measured ones.

Up to now building_params.json held numbers estimated from photographs. This
reads the georegistered reconstruction and measures them instead: footprint
size, wall height, roof pitch and ridge azimuth. It writes them back, so every
downstream number regenerates from measurement rather than guesswork.

The eave depth is NOT measured here -- a sparse cloud cannot resolve a 0.5 m
overhang reliably. It stays as the stated assumption with its sensitivity band.

Usage:  python s24_measure_building.py "House 1" [--apply]
        (without --apply it prints what it would change and stops)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import config as C
from geo import enu, normal_to_azimuth_tilt
from s21_from_colmap import (fit_planes, read_images_txt, read_points3d_txt,
                             robust_align)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    tag = a.house.replace(" ", "")
    base = C.MODELS / tag / "colmap"
    model = Path(a.model) if a.model else base / "sparse_txt"
    if not (model / "images.txt").exists():
        cand = sorted(base.glob("sparse/*/images.txt"), key=lambda p: p.stat().st_size)
        if not cand:
            raise SystemExit(f"no model under {base}")
        model = cand[-1].parent
    print(f"=== {a.house}: measuring from {model.relative_to(C.ROOT)} ===")

    imgs = read_images_txt(model / "images.txt")
    pts = read_points3d_txt(model / "points3D.txt")
    print(f"  {len(imgs)} images, {len(pts)} points")

    # --- put the model into metric ENU using the still-photo GPS priors
    prior_path = next((C.SFM / tag).glob("*/geo_priors.txt"), None)
    if prior_path is None:
        raise SystemExit("no geo_priors.txt")
    pri = {}
    for line in prior_path.read_text().splitlines():
        p = line.split()
        if len(p) == 4:
            pri[p[0]] = np.array([float(x) for x in p[1:]])

    m = imgs[imgs["name"].isin(pri)]
    print(f"  geo-priors matched: {len(m)} of {len(pri)}")
    if len(m) < 3:
        print("  !! fewer than 3 stills registered -- cannot set scale or north.")
        print("     The model is still usable for SHAPE (see s23) but not for")
        print("     absolute dimensions or azimuth. Stopping.")
        return 2

    scale, R, t, inl, resid = robust_align(
        m[["cx", "cy", "cz"]].values, np.array([pri[n] for n in m["name"]]))
    print(f"  alignment: scale {scale:.4f}, inliers {inl.sum()}/{len(m)}, "
          f"residual {np.median(resid[inl]):.2f} m")

    P = scale * (R @ pts[:, :3].T).T + t
    cam = scale * (R @ imgs[["cx", "cy", "cz"]].values.T).T + t
    centre = np.median(cam, axis=0)
    P = P[np.linalg.norm(P[:, :2] - centre[:2], axis=1) < 25]
    print(f"  {len(P)} points within 25 m of the cameras")

    # --- ground level and height
    z0 = np.percentile(P[:, 2], 2)
    z1 = np.percentile(P[:, 2], 98)
    print(f"  vertical extent: {z1 - z0:.2f} m (ground at z={z0:.2f})")

    planes = fit_planes(P, min_pts=120, thresh=0.08, max_planes=10)
    walls, roofs = [], []
    for n, d, pin in planes:
        if n[2] < 0:
            n = -n
        az, tilt = normal_to_azimuth_tilt(n)
        (walls if tilt > 60 else roofs).append((float(az), float(tilt), pin, len(pin)))

    print(f"\n  wall-like planes: {len(walls)}, roof-like: {len(roofs)}")
    for az, tilt, pin, n in sorted(walls, key=lambda x: -x[3])[:6]:
        ext = pin.max(0) - pin.min(0)
        print(f"    wall  az {az:6.1f}  tilt {tilt:5.1f}  {n:5d} pts  "
              f"extent {np.hypot(ext[0], ext[1]):.1f} x {ext[2]:.1f} m")
    for az, tilt, pin, n in sorted(roofs, key=lambda x: -x[3])[:4]:
        print(f"    roof  az {az:6.1f}  tilt {tilt:5.1f}  {n:5d} pts")

    if not walls:
        print("  !! no wall planes found -- cannot measure orientation")
        return 2

    # dominant wall gives the facade azimuth; ridge runs 90 deg to it
    az_main = max(walls, key=lambda x: x[3])[0]
    ridge_az = (az_main + 90.0) % 180.0
    pitch = float(np.median([t for _, t, _, _ in roofs])) if roofs else None

    # footprint from the horizontal spread of wall points
    wall_pts = np.vstack([p for _, _, p, _ in walls])
    th = np.radians(ridge_az)
    along = np.array([np.sin(th), np.cos(th)])
    across = np.array([np.cos(th), -np.sin(th)])
    u = wall_pts[:, :2] @ along
    v = wall_pts[:, :2] @ across
    length = float(np.percentile(u, 97) - np.percentile(u, 3))
    width = float(np.percentile(v, 97) - np.percentile(v, 3))
    wall_h = float(np.percentile(wall_pts[:, 2], 95) - z0)

    params = json.loads((C.DATA / "building_params.json").read_text())
    old = params.get(a.house, {})
    measured = {
        "length": round(length, 2), "width": round(width, 2),
        "wall_height": round(max(wall_h, 2.2), 2),
        "ridge_azimuth": round(ridge_az, 1),
    }
    if pitch is not None:
        measured["roof_pitch_deg"] = round(pitch, 1)

    print("\n  === estimated -> measured ===")
    for k, v in measured.items():
        print(f"    {k:18s} {old.get(k, '?'):>8} -> {v:>8}")
    print(f"    {'eave_depth':18s} {old.get('eave_depth', '?'):>8} -> "
          f"{old.get('eave_depth', '?'):>8}   (not measurable from a sparse cloud)")

    if a.apply:
        params[a.house] = {**old, **measured,
                           "source": "MEASURED from georegistered COLMAP model",
                           "orientation_residual_deg": None}
        (C.DATA / "building_params.json").write_text(json.dumps(params, indent=2))
        print("\n  building_params.json updated. Re-run s30/s31/s40/s50/s51.")
    else:
        print("\n  (dry run -- pass --apply to write these into building_params.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
