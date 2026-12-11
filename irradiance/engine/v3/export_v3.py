"""v3 outputs: coloured 3D models and figures, including the wetness map.

    python export_v3.py

Writes to v3/results/:
    models/v3_3D_sun.ply            annual sunlight
    models/v3_3D_rain.ply           wind-driven rain
    models/v3_3D_HOURS_WET.ply      time of wetness -- the headline output
    figures/v3_overview.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent / "v1_v2"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import moisture                         # noqa: E402
from run_v3 import build_scene          # noqa: E402

RES = HERE.parents[1] / "results"
(RES / "models").mkdir(parents=True, exist_ok=True)
(RES / "figures").mkdir(parents=True, exist_ok=True)


def quads(surfaces, df, col, cmap_name, invert=False, lo=None, hi=None):
    by = {s.label: s for s in surfaces}
    V, F, Cc = [], [], []
    vals = df[col].values.astype(float)
    lo = np.nanpercentile(vals, 1) if lo is None else lo
    hi = np.nanpercentile(vals, 99) if hi is None else hi
    cmap = plt.get_cmap(cmap_name)
    for label, g in df.groupby("surface"):
        s = by.get(label)
        if s is None:
            continue
        n = s.normal / np.linalg.norm(s.normal)
        helper = np.array([0., 0., 1.]) if abs(n[2]) < 0.9 else np.array([1., 0., 0.])
        e1 = np.cross(helper, n); e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        h = 0.5 * np.sqrt(max(s.patch_area, 1e-6))
        t = np.clip((g[col].values.astype(float) - lo) / max(hi - lo, 1e-9), 0, 1)
        if invert:
            t = 1 - t
        rgb = (cmap(t)[:, :3] * 255).astype(int)
        for p, c in zip(g[["x", "y", "z"]].values, rgb):
            i = len(V)
            V += [p - e1 * h - e2 * h, p + e1 * h - e2 * h,
                  p + e1 * h + e2 * h, p - e1 * h + e2 * h]
            F += [[i, i + 1, i + 2], [i, i + 2, i + 3]]
            Cc += [c] * 4
    return np.array(V), np.array(F), np.array(Cc), (lo, hi)


def write_ply(path, V, F, Cc):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(F)}\nproperty list uchar int vertex_index\nend_header\n")
        for v, c in zip(V, Cc):
            f.write(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
        for t in F:
            f.write(f"3 {t[0]} {t[1]} {t[2]}\n")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(HERE / "scene_house1.json"))
    ap.add_argument("--tag", default="house1_v3")
    ap.add_argument("--patch", type=float, default=0.3)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    s, _ = build_scene(spec)
    surfaces = s.surfaces(a.patch)
    df = pd.read_csv(RES / "tables" / f"{a.tag}_patches.csv")
    surf = pd.read_csv(RES / "tables" / f"{a.tag}_surfaces.csv")

    jobs = [
        (f"{a.tag}_3D_sun.ply", "kwh_m2", "inferno", False, "annual sunlight, kWh/m2/yr"),
        (f"{a.tag}_3D_rain.ply", "wdr_l_m2", "YlGnBu", False, "wind-driven rain, l/m2/yr"),
        (f"{a.tag}_3D_HOURS_WET.ply", "hours_wet", "RdYlGn", True, "hours wet per year"),
    ]
    for name, col, cmap, inv, desc in jobs:
        V, F, Cc, (lo, hi) = quads(surfaces, df, col, cmap, inv)
        write_ply(RES / "models" / name, V, F, Cc)
        print(f"  {name:24s} {len(F):6d} faces  scale {lo:7.0f} -> {hi:7.0f}   {desc}")

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.3, wspace=0.28)

    ax = fig.add_subplot(gs[0, :2], projection="3d")
    sc = ax.scatter(df.x, df.y, df.z, c=df.hours_wet, cmap="RdYlGn_r", s=5,
                    vmin=0, vmax=np.nanpercentile(df.hours_wet, 99))
    ax.set_box_aspect((np.ptp(df.x), np.ptp(df.y), np.ptp(df.z) * 2.0))
    ax.view_init(elev=22, azim=-58)
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.set_zlabel("z (m)")
    ax.set_title(f"{spec.get('name', 'scene')}\n"
                 "TIME OF WETNESS — hours per year with a water film\n"
                 "red = stays wet, green = dries quickly")
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.07, label="hours wet / year")

    axb = fig.add_subplot(gs[0, 2])
    e = surf.sort_values("hours_wet_mean")
    y = np.arange(len(e))
    axb.barh(y, e.hours_wet_mean, color=plt.get_cmap("RdYlGn_r")(
        np.clip(e.hours_wet_mean / max(e.hours_wet_mean.max(), 1), 0, 1)))
    axb.set_yticks(y); axb.set_yticklabels(e.surface, fontsize=7)
    axb.set_xlabel("hours wet / year")
    for x, lbl in [(250, "occasional"), (1000, "frequent"), (2500, "persistent")]:
        axb.axvline(x, ls="--", lw=0.8, color="#888")
        axb.text(x, -0.8, lbl, fontsize=6, rotation=90, color="#666")
    axb.set_title("ranked by time of wetness", fontsize=9)
    axb.grid(axis="y", visible=False)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.scatter(surf.kwh_m2_mean, surf.hours_wet_mean, s=surf.area_m2 * 2.5,
                c=surf.wdr_mean, cmap="YlGnBu", edgecolor="#333", lw=0.6)
    for _, r in surf.iterrows():
        ax2.annotate(r.surface.replace("house_", "").replace("dormer_S_", "d."),
                     (r.kwh_m2_mean, r.hours_wet_mean), fontsize=6,
                     xytext=(4, 3), textcoords="offset points")
    ax2.set_xlabel("annual sun (kWh/m$^2$/yr)"); ax2.set_ylabel("hours wet / year")
    ax2.set_title("more sun -> fewer wet hours\n(bubble colour = rain received)", fontsize=9)

    ax3 = fig.add_subplot(gs[1, 1])
    roofs = surf[surf.kind == "roof"]
    ax3.scatter(roofs.wdr_mean, roofs.hours_wet_mean, s=90, c="#c0392b")
    for _, r in roofs.iterrows():
        ax3.annotate(f"{r.surface.replace('house_','').replace('dormer_S_','d.')}\n"
                     f"{r.kwh_m2_mean:.0f} kWh", (r.wdr_mean, r.hours_wet_mean),
                     fontsize=6, xytext=(5, -8), textcoords="offset points")
    ax3.set_xlabel("rain received (l/m$^2$/yr)"); ax3.set_ylabel("hours wet / year")
    ax3.set_title("roofs: near-identical rain,\nvery different wetness — that is drying", fontsize=9)

    ax4 = fig.add_subplot(gs[1, 2])
    bins = [0, 250, 1000, 2500, 4500, 9000]
    names = ["dry", "occasional", "frequent", "persistent", "almost always"]
    cnt = pd.cut(surf.hours_wet_mean, bins=bins, labels=names, right=False).value_counts()
    cnt = cnt.reindex(names).fillna(0)
    ax4.bar(range(len(names)), cnt.values,
            color=plt.get_cmap("RdYlGn_r")(np.linspace(0.1, 0.9, len(names))))
    ax4.set_xticks(range(len(names)))
    ax4.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax4.set_ylabel("surfaces")
    ax4.set_title("wetness classes (ISO 9223 bands)", fontsize=9)

    out = RES / "figures" / f"{a.tag}_overview.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
