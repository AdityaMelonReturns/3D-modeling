"""Step 5 -- export the sun / rain / tree results as 3D files you can open and spin.

Until now the sun and rain results existed only as pictures inside PNG figures.
That is a picture *of* a 3D thing, not a 3D thing. This writes real coloured
meshes so every result opens the same way the photogrammetry model does:
double-click, rotate, zoom.

Each patch becomes a small coloured square on the building surface, so the
output looks like a building rather than a dot cloud.

Output (models/House1/fields/):
    House1_3D_sun.ply           coloured by annual sunlight
    House1_3D_rain.ply          coloured by wind-driven rain
    House1_3D_sun_with_trees.ply
    House1_3D_damp_risk.ply     wet and dark = red

Usage:  python s51_export_3d.py "House 1"
"""
from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from s30_solar import load_building


def quads_for_patches(surfaces, patches_df, value_col, cmap_name, invert=False):
    """Build a coloured quad mesh: one square per patch, laid on its surface."""
    by_label = {s.label: s for s in surfaces}
    verts, faces, cols = [], [], []

    vals = patches_df[value_col].values.astype(float)
    lo, hi = np.nanpercentile(vals, 1), np.nanpercentile(vals, 99)
    rng = max(hi - lo, 1e-9)
    cmap = plt.get_cmap(cmap_name)

    for label, grp in patches_df.groupby("surface"):
        s = by_label.get(label)
        if s is None:
            continue
        n = s.normal / np.linalg.norm(s.normal)
        # two in-plane axes
        helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(helper, n); e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        h = 0.5 * np.sqrt(max(s.patch_area, 1e-6))

        pts = grp[["x", "y", "z"]].values
        v = grp[value_col].values.astype(float)
        t = np.clip((v - lo) / rng, 0, 1)
        if invert:
            t = 1.0 - t
        rgb = (cmap(t)[:, :3] * 255).astype(int)

        for p, c in zip(pts, rgb):
            i0 = len(verts)
            verts.extend([p - e1 * h - e2 * h, p + e1 * h - e2 * h,
                          p + e1 * h + e2 * h, p - e1 * h + e2 * h])
            faces.extend([[i0, i0 + 1, i0 + 2], [i0, i0 + 2, i0 + 3]])
            cols.extend([c, c, c, c])

    return np.array(verts), np.array(faces), np.array(cols), (lo, hi)


def write_ply(path, verts, faces, cols):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_index\n")
        f.write("end_header\n")
        for v, c in zip(verts, cols):
            f.write(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
        for fc in faces:
            f.write(f"3 {fc[0]} {fc[1]} {fc[2]}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    a = ap.parse_args()
    tag = a.house.replace(" ", "")

    b, _ = load_building(a.house)
    out_dir = C.MODELS / tag / "fields"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {a.house}: exporting result fields as 3D ===")

    jobs = [
        ("House1_3D_sun.ply", f"{tag}_patches_solar.csv", "kwh_m2", "inferno",
         False, 0.25, "annual sunlight (bright = most sun)"),
        ("House1_3D_rain.ply", f"{tag}_patches_rain.csv", "wdr_l_m2", "YlGnBu",
         False, 0.25, "wind-driven rain (dark blue = wettest)"),
        ("House1_3D_sun_with_trees.ply", f"{tag}_patches_trees.csv",
         "kwh_m2_with_trees", "inferno", False, 0.3, "sunlight after trees"),
        ("House1_3D_rain_with_trees.ply", f"{tag}_patches_trees.csv",
         "wdr_l_m2_with_trees", "YlGnBu", False, 0.3, "rain after trees"),
    ]

    for name, table, col, cmap, inv, step, desc in jobs:
        path = C.TABLES / table
        if not path.exists():
            print(f"  (skip {name}: {table} not found)")
            continue
        df = pd.read_csv(path)
        if col not in df.columns:
            print(f"  (skip {name}: column {col} missing)")
            continue
        surfaces = b.surfaces(step)
        V, F, Cc, (lo, hi) = quads_for_patches(surfaces, df, col, cmap, inv)
        write_ply(out_dir / name, V, F, Cc)
        print(f"  {name:32s} {len(F):6d} faces   range {lo:.0f}-{hi:.0f}   {desc}")

    # damp risk: wet AND dark. red = worst.
    ps = C.TABLES / f"{tag}_patches_trees.csv"
    if ps.exists():
        df = pd.read_csv(ps)
        sun = df["kwh_m2_with_trees"].values.astype(float)
        rain = df["wdr_l_m2_with_trees"].values.astype(float)
        def norm(x):
            lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
            return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
        df["damp_risk"] = norm(rain) * (1.0 - norm(sun))
        surfaces = b.surfaces(0.3)
        V, F, Cc, (lo, hi) = quads_for_patches(surfaces, df, "damp_risk", "RdYlGn", True)
        write_ply(out_dir / "House1_3D_damp_risk.ply", V, F, Cc)
        print(f"  {'House1_3D_damp_risk.ply':32s} {len(F):6d} faces   "
              f"red = wet and never dries")

    print(f"\n-> {out_dir.relative_to(C.ROOT)}/")
    print("   Open any of these by double-clicking (Windows 3D Viewer),")
    print("   or in MeshLab / CloudCompare. Rotate and zoom like the point cloud.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
