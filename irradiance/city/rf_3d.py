"""Paint the real LoD2 roof mesh with the computed field, and render it.

    python rf_3d.py [--tag R1] [--field kwh_m2]

Earlier the .ply was built from flat squares at each patch centre, because the
patch CSV carries no normals. That reads acceptably from straight above and
badly from anywhere else. This instead colours **the actual roof triangles**
from the digital-cousin scene: every face takes the value of the nearest patch
on the same building, so what you rotate is the real neighbourhood geometry
with our field on it.

Writes:
    R1_3D_SUN_mesh.ply        real roof triangles, coloured by annual sunlight
    R1_3D_WET_mesh.ply        same, coloured by time of wetness
    R1_3D_views.png           four rendered viewpoints, so it can be seen
                              without opening anything
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rf_scene                                    # noqa: E402

RES = HERE.parent / "results"


def colour_faces(rf, pat, col, cmap_name, invert=False):
    """Per-face colour for the roof mesh, from the nearest patch on that building."""
    rm, rb = rf.roof_mesh, rf.roof_bid
    centres = rm.triangles_center
    vals = np.full(len(rm.faces), np.nan)

    for b, g in pat.groupby("bid"):
        idx = np.flatnonzero(rb == b)
        if len(idx) == 0 or len(g) == 0:
            continue
        tree = cKDTree(g[["x", "y", "z"]].values)
        d, j = tree.query(centres[idx])
        v = g[col].values[j]
        v[d > 6.0] = np.nan                   # too far from any patch: leave blank
        vals[idx] = v

    have = np.isfinite(vals)
    lo, hi = np.nanpercentile(vals[have], 2), np.nanpercentile(vals[have], 98)
    t = np.clip((vals - lo) / max(hi - lo, 1e-9), 0, 1)
    if invert:
        t = 1 - t
    rgb = np.full((len(vals), 3), 120, dtype=int)         # grey where unsolved
    rgb[have] = (plt.get_cmap(cmap_name)(t[have])[:, :3] * 255).astype(int)
    return rgb, have, (lo, hi)


def write_face_ply(path, mesh, face_rgb, keep):
    """PLY with per-vertex colour; only faces we actually solved."""
    f = mesh.faces[keep]
    v = mesh.vertices
    used, inv = np.unique(f.reshape(-1), return_inverse=True)
    vcol = np.zeros((len(used), 3), dtype=int)
    cnt = np.zeros(len(used))
    fi = inv.reshape(-1, 3)
    for k in range(3):
        np.add.at(vcol, fi[:, k], face_rgb[keep])
        np.add.at(cnt, fi[:, k], 1)
    vcol = (vcol / np.maximum(cnt, 1)[:, None]).astype(int)
    with open(path, "w") as fh:
        fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(used)}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        fh.write(f"element face {len(fi)}\nproperty list uchar int vertex_index\nend_header\n")
        for p, c in zip(v[used], vcol):
            fh.write(f"{p[0]:.2f} {p[1]:.2f} {p[2]:.2f} {c[0]} {c[1]} {c[2]}\n")
        for t3 in fi:
            fh.write(f"3 {t3[0]} {t3[1]} {t3[2]}\n")
    return len(fi)


def render(rf, pat, out):
    """Four 3D viewpoints of the coloured roofs, as one PNG."""
    rm = rf.roof_mesh
    rgb_s, have, (lo_s, hi_s) = colour_faces(rf, pat, "kwh_m2", "inferno")
    rgb_w, _, (lo_w, hi_w) = colour_faces(rf, pat, "hours_wet", "RdYlGn", invert=True)
    c = rm.triangles_center[have]
    cs, cw = rgb_s[have] / 255.0, rgb_w[have] / 255.0

    # keep it light: one point per face, sized so roofs read as surfaces
    fig = plt.figure(figsize=(16, 11))
    views = [(32, -60, "perspective"), (85, -90, "plan — from above"),
             (12, -90, "from the south"), (12, 0, "from the east")]
    for i, (el, az, name) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=cs, s=4, depthshade=False,
                   edgecolors="none")
        ax.view_init(elev=el, azim=az)
        ax.set_box_aspect((np.ptp(c[:, 0]), np.ptp(c[:, 1]),
                           max(np.ptp(c[:, 2]) * 4, 1)))
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("east (m)", fontsize=8); ax.set_ylabel("north (m)", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle("Cedar River R1 — annual sunlight painted on the real LoD2 roofs\n"
                 f"{have.sum():,} roof triangles · bright yellow = most sun, "
                 f"black = least  ({lo_s:.0f}–{hi_s:.0f} kWh/m²/yr)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return rgb_s, rgb_w, have, (lo_s, hi_s), (lo_w, hi_w)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="R1")
    a = ap.parse_args()

    rf = rf_scene.load()
    pat = pd.read_csv(RES / f"{a.tag}_patches.csv")
    pat = pat[pat.kind == "roof"]
    print(f"{len(pat):,} roof patches on {pat.bid.nunique()} buildings")

    rgb_s, rgb_w, have, rs, rw = render(rf, pat, RES / f"{a.tag}_3D_views.png")
    n = write_face_ply(RES / f"{a.tag}_3D_SUN_mesh.ply", rf.roof_mesh, rgb_s, have)
    write_face_ply(RES / f"{a.tag}_3D_WET_mesh.ply", rf.roof_mesh, rgb_w, have)
    print(f"  real roof triangles coloured: {n:,}")
    print(f"  sun  scale {rs[0]:.0f} -> {rs[1]:.0f} kWh/m2/yr")
    print(f"  wet  scale {rw[0]:.0f} -> {rw[1]:.0f} h/yr")
    print(f"\n-> {RES / f'{a.tag}_3D_SUN_mesh.ply'}")
    print(f"-> {RES / f'{a.tag}_3D_views.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
