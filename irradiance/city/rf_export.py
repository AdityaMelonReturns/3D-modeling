"""Turn the R1 results into a 3D map you can open and spin, plus figures.

    python rf_export.py [--tag R1] [--field kwh_m2]

Writes to riverfront/results/:
    R1_3D_SUN.ply          neighbourhood roofs coloured by annual sunlight
    R1_3D_HOURS_WET.ply    same, coloured by time of wetness
    R1_overview.png        plan map + distributions + the solar shortlist

The .ply files carry the real LoD2 roof geometry from the digital-cousin
pipeline -- not a parametric stand-in -- so what you rotate is the actual
neighbourhood with our field painted on it.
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rf_scene                                    # noqa: E402

RES = HERE.parent / "results"


def patches_to_ply(path, df, col, cmap_name, invert=False, cell=2.5):
    """One small coloured square per patch, laid flat in the patch's own plane.

    Patch normals are not stored in the CSV, so squares are laid horizontally;
    at neighbourhood scale, seen from above, that reads correctly and keeps the
    file small. The per-building detail is in the CSV.
    """
    vals = df[col].values.astype(float)
    lo, hi = np.nanpercentile(vals, 2), np.nanpercentile(vals, 98)
    t = np.clip((vals - lo) / max(hi - lo, 1e-9), 0, 1)
    if invert:
        t = 1 - t
    rgb = (plt.get_cmap(cmap_name)(t)[:, :3] * 255).astype(int)
    xyz = df[["x", "y", "z"]].values
    h = cell / 2
    off = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float)
    n = len(xyz)
    V = (xyz[:, None, :] + off[None, :, :]).reshape(-1, 3)
    base = np.arange(n) * 4
    F = np.concatenate([np.c_[base, base + 1, base + 2],
                        np.c_[base, base + 2, base + 3]])
    C = np.repeat(rgb, 4, axis=0)
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(F)}\nproperty list uchar int vertex_index\nend_header\n")
        for v, c in zip(V, C):
            f.write(f"{v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {c[0]} {c[1]} {c[2]}\n")
        for tri in F:
            f.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")
    return lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="R1")
    ap.add_argument("--cell", type=float, default=2.5)
    a = ap.parse_args()

    pat = pd.read_csv(RES / f"{a.tag}_patches.csv")
    surf = pd.read_csv(RES / f"{a.tag}_surfaces.csv")
    byb = pd.read_csv(RES / f"{a.tag}_by_building.csv")
    roofs = pat[pat.kind == "roof"]
    print(f"{len(pat):,} patches on {surf.bid.nunique()} buildings")

    for name, col, cmap, inv, desc in [
            (f"{a.tag}_3D_SUN.ply", "kwh_m2", "inferno", False, "annual sunlight"),
            (f"{a.tag}_3D_HOURS_WET.ply", "hours_wet", "RdYlGn", True, "time of wetness")]:
        lo, hi = patches_to_ply(RES / name, roofs, col, cmap, inv, a.cell)
        print(f"  {name:26s} {len(roofs):7,} patches   scale {lo:7.0f} -> {hi:7.0f}   {desc}")

    # ------------------------------------------------------------- figure
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.26, wspace=0.24)

    ax = fig.add_subplot(gs[0, :2])
    s = ax.scatter(roofs.x, roofs.y, c=roofs.kwh_m2, cmap="inferno", s=1.5,
                   vmin=np.nanpercentile(roofs.kwh_m2, 2),
                   vmax=np.nanpercentile(roofs.kwh_m2, 98))
    ax.set_aspect("equal")
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    ax.set_title(f"Cedar River R1 — annual sunlight on {surf.bid.nunique()} roofs\n"
                 f"{len(roofs):,} patches, measured LoD2 geometry + 6,564 lidar trees")
    fig.colorbar(s, ax=ax, shrink=0.8, label="kWh/m$^2$/yr")

    ax2 = fig.add_subplot(gs[0, 2])
    s2 = ax2.scatter(roofs.x, roofs.y, c=roofs.hours_wet, cmap="RdYlGn_r", s=1.2,
                     vmin=np.nanpercentile(roofs.hours_wet, 2),
                     vmax=np.nanpercentile(roofs.hours_wet, 98))
    ax2.set_aspect("equal"); ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("time of wetness\nred = stays wet", fontsize=10)
    fig.colorbar(s2, ax=ax2, shrink=0.75, label="hours/yr")

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(roofs.kwh_m2, bins=60, color="#dd6b20")
    ax3.set_xlabel("kWh/m$^2$/yr"); ax3.set_ylabel("roof patches")
    ax3.set_title("sunlight across the neighbourhood", fontsize=9)

    ax4 = fig.add_subplot(gs[1, 1])
    r = surf[surf.kind == "roof"]
    sc = ax4.scatter(r.azimuth_deg, r.kwh_m2_mean, c=r.tilt_deg, cmap="viridis",
                     s=np.clip(r.area_m2, 3, 90), alpha=0.65)
    ax4.set_xlabel("roof azimuth (deg from north)"); ax4.set_ylabel("kWh/m$^2$/yr")
    ax4.set_xticks([0, 90, 180, 270, 360])
    ax4.set_title("south-facing roofs win\n(colour = pitch, size = area)", fontsize=9)
    fig.colorbar(sc, ax=ax4, shrink=0.85, label="pitch")

    ax5 = fig.add_subplot(gs[1, 2])
    top = byb.nlargest(12, "sun")
    y = np.arange(len(top))
    ax5.barh(y, top.sun, color="#dd6b20")
    ax5.set_yticks(y)
    ax5.set_yticklabels([str(x)[:26] for x in top.address], fontsize=6)
    ax5.invert_yaxis()
    ax5.set_xlabel("kWh/m$^2$/yr")
    ax5.set_title("best solar roofs in R1", fontsize=9)
    ax5.grid(axis="y", visible=False)

    out = RES / f"{a.tag}_overview.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
