"""Step 4 -- the figures. Run after s02, s20, s30, s31, s40.

Usage:  python s50_figures.py "House 1"
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

import config as C
from geo import enu

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})
SUN_CMAP, RAIN_CMAP = "inferno", "YlGnBu"


def fig_coverage(house: str, tag: str):
    rep = pd.read_csv(C.TABLES / "filter_report.csv")
    g = rep[rep["house"] == house].copy()
    g["reason"] = g["reason"].fillna("")
    lat0, lon0 = g["lat"].median(), g["lon"].median()
    e, n = enu(g["lat"].values, g["lon"].values, lat0, lon0)
    g["e"], g["n"] = e, n
    keep = g["verdict"] == "keep"

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.6),
                                  gridspec_kw={"width_ratios": [1.35, 1]})
    for m, c, lab in [(~keep, "#c9ccd1", "rejected"), (keep, "#2b6cb0", "kept for SfM")]:
        ax.scatter(g.e[m], g.n[m], s=46, c=c, edgecolor="white", lw=0.8,
                   zorder=3, label=lab)
    for _, r in g.iterrows():
        th = np.radians(r["heading_deg"])
        col = "#2b6cb0" if r["verdict"] == "keep" else "#c9ccd1"
        ax.arrow(r["e"], r["n"], 2.4 * np.sin(th), 2.4 * np.cos(th),
                 head_width=0.5, color=col, alpha=0.85, lw=1.0, zorder=2)
    ax.set_aspect("equal")
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    ax.set_title(f"{house}: camera positions and view directions\n"
                 f"{keep.sum()} of {len(g)} frames survive the filter cascade")
    ax.legend(loc="best", frameon=False)

    order = g["reason"].replace("", "kept").value_counts()
    ax2.barh(order.index[::-1], order.values[::-1], color="#4a5568")
    ax2.set_title("why frames were dropped")
    ax2.set_xlabel("frames")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    p = C.FIGS / f"{tag}_coverage.png"
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def _wall_profile(ax, pat, surf, value_col, cmap, label):
    d = pat[pat["surface"] == surf]
    if d.empty:
        return
    # patches already sit on a regular grid, so group by their own rows rather
    # than re-binning -- re-binning leaves empty bins and draws phantom gaps
    prof = (d.assign(zr=d["z"].round(3)).groupby("zr")[value_col]
            .mean().sort_index())
    mid, vals = prof.index.values, prof.values
    ax.plot(vals, mid, lw=2.2, color=plt.get_cmap(cmap)(0.45))
    ax.fill_betweenx(mid, 0, vals, alpha=0.18, color=plt.get_cmap(cmap)(0.45))
    ax.set_xlim(left=0)
    ax.set_xlabel(label); ax.set_ylabel("height above ground (m)")
    ax.set_title(surf.split("_", 1)[1], fontsize=9)


def fig_solar(house: str, tag: str):
    pat = pd.read_csv(C.TABLES / f"{tag}_patches_solar.csv")
    summ = pd.read_csv(C.TABLES / f"{tag}_surfaces_solar.csv")

    fig = plt.figure(figsize=(14, 9.5))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.25, 1], hspace=0.32, wspace=0.28)

    ax = fig.add_subplot(gs[0, :2], projection="3d")
    s = ax.scatter(pat.x, pat.y, pat.z, c=pat.kwh_m2, cmap=SUN_CMAP, s=5,
                   vmin=0, vmax=pat.kwh_m2.quantile(0.99))
    ax.set_box_aspect((np.ptp(pat.x), np.ptp(pat.y), np.ptp(pat.z) * 2.2))
    ax.view_init(elev=22, azim=-56)
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.set_zlabel("z (m)")
    ax.set_title(f"{house}: annual solar, per 0.25 m patch\n"
                 "self-shading from eaves, soffits and gables included")
    fig.colorbar(s, ax=ax, shrink=0.62, pad=0.07, label="kWh/m$^2$/yr")

    axb = fig.add_subplot(gs[0, 2])
    w = summ.sort_values("kwh_m2_mean")
    y = np.arange(len(w))
    axb.barh(y, w.kwh_m2_unshaded, color="#e2e8f0", label="no self-shading")
    axb.barh(y, w.kwh_m2_mean, color="#dd6b20", label="with self-shading")
    axb.set_yticks(y); axb.set_yticklabels([t.split("_", 1)[1] for t in w.surface], fontsize=8)
    axb.set_xlabel("kWh/m$^2$/yr"); axb.legend(frameon=False, fontsize=8)
    axb.set_title("what the building costs itself")
    axb.grid(axis="y", visible=False)

    walls = [s for s in summ.surface if "wall" in s][:3]
    for i, wsurf in enumerate(walls):
        _wall_profile(fig.add_subplot(gs[1, i]), pat, wsurf, "kwh_m2", SUN_CMAP,
                      "kWh/m$^2$/yr")
    fig.text(0.5, 0.435, "Vertical profile up each wall -- the drop at the top is the eave shadow",
             ha="center", fontsize=9.5, color="#4a5568")
    p = C.FIGS / f"{tag}_solar.png"
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def fig_rain_and_damp(house: str, tag: str):
    pr = pd.read_csv(C.TABLES / f"{tag}_patches_rain.csv")
    sr = pd.read_csv(C.TABLES / f"{tag}_surfaces_rain.csv")
    ss = pd.read_csv(C.TABLES / f"{tag}_surfaces_solar.csv")
    m = sr.merge(ss[["surface", "kwh_m2_mean"]], on="surface")

    fig = plt.figure(figsize=(14, 5.4))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.3, 1, 1], wspace=0.3)

    ax = fig.add_subplot(gs[0], projection="3d")
    s = ax.scatter(pr.x, pr.y, pr.z, c=pr.wdr_l_m2, cmap=RAIN_CMAP, s=5,
                   vmin=0, vmax=pr.wdr_l_m2.quantile(0.99))
    ax.set_box_aspect((np.ptp(pr.x), np.ptp(pr.y), np.ptp(pr.z) * 2.2))
    ax.view_init(elev=22, azim=-56)
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.set_zlabel("z (m)")
    ax.set_title("wind-driven rain, per patch\n(ISO 15927-3 + geometric shelter)")
    fig.colorbar(s, ax=ax, shrink=0.62, pad=0.07, label="l/m$^2$/yr")

    ax2 = fig.add_subplot(gs[1])
    _wall_profile(ax2, pr, [x for x in sr.surface if "wall_A" in x][0],
                  "wdr_l_m2", RAIN_CMAP, "l/m$^2$/yr")
    ax2.set_title("driving rain up the wettest wall\ndry band under the eave", fontsize=9)

    ax3 = fig.add_subplot(gs[2])
    env = m[m["kind"].isin(["wall", "gable", "roof"])]
    sc = ax3.scatter(env.kwh_m2_mean, env.wdr_mean_l_m2, s=env.area_m2 * 2.4,
                     c=env.azimuth_deg, cmap="twilight", vmin=0, vmax=360,
                     edgecolor="#2d3748", lw=0.7, zorder=3)
    for _, r in env.iterrows():
        ax3.annotate(r.surface.split("_", 1)[1], (r.kwh_m2_mean, r.wdr_mean_l_m2),
                     fontsize=7, xytext=(5, 4), textcoords="offset points")
    ax3.set_xlabel("annual sun (kWh/m$^2$/yr)  ->  drying")
    ax3.set_ylabel("wind-driven rain (l/m$^2$/yr)  ->  wetting")
    ax3.set_title("wet vs dry: top-left stays damp\n(bubble = area, colour = azimuth)", fontsize=9)
    fig.colorbar(sc, ax=ax3, shrink=0.8, label="azimuth (deg)")
    fig.suptitle(f"{house}: rain load and the wet/dry balance", y=1.02)
    p = C.FIGS / f"{tag}_rain.png"
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def fig_trees_and_sensitivity(house: str, tag: str):
    td = C.TABLES / f"{tag}_trees_delta.csv"
    es = C.TABLES / f"{tag}_eave_sensitivity.csv"
    if not td.exists():
        return None
    d = pd.read_csv(td)
    d = d[d["kind"].isin(["wall", "gable", "roof"])].sort_values("kwh_no_trees")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    y = np.arange(len(d))
    axes[0].barh(y, d.kwh_no_trees, color="#e2e8f0", label="no trees")
    axes[0].barh(y, d.kwh_with_trees, color="#2f855a", label="with trees")
    axes[0].set_yticks(y); axes[0].set_yticklabels([t.split("_", 1)[1] for t in d.surface], fontsize=8)
    axes[0].set_xlabel("kWh/m$^2$/yr"); axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("sun, before and after trees"); axes[0].grid(axis="y", visible=False)

    axes[1].barh(y, d.wdr_no_trees, color="#e2e8f0", label="no trees")
    axes[1].barh(y, d.wdr_with_trees, color="#2b6cb0", label="with trees")
    axes[1].set_yticks(y); axes[1].set_yticklabels([])
    axes[1].set_xlabel("l/m$^2$/yr"); axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("driving rain, before and after trees"); axes[1].grid(axis="y", visible=False)

    if es.exists():
        s = pd.read_csv(es)
        axes[2].plot(s.eave_depth_m, s.walls_kwh_m2_shaded, "o-", color="#dd6b20", lw=2)
        axes[2].axhline(s.walls_kwh_m2_unshaded.iloc[0], ls="--", color="#718096",
                        label="no eave modelled")
        for _, r in s.iterrows():
            axes[2].annotate(f"-{r.loss_pct:.0f}%", (r.eave_depth_m, r.walls_kwh_m2_shaded),
                             xytext=(6, -12), textcoords="offset points", fontsize=8)
        axes[2].set_xlabel("eave depth (m)"); axes[2].set_ylabel("walls, kWh/m$^2$/yr")
        axes[2].set_title("sensitivity to the eave depth\n(the dominant geometric unknown)")
        axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{house}: Part 3 tree effect, and how much the eave assumption matters", y=1.03)
    fig.tight_layout()
    p = C.FIGS / f"{tag}_trees_sensitivity.png"
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def main() -> int:
    house = sys.argv[1] if len(sys.argv) > 1 else "House 1"
    tag = house.replace(" ", "")
    made = []
    for fn in (fig_coverage, fig_solar, fig_rain_and_damp, fig_trees_and_sensitivity):
        try:
            p = fn(house, tag)
            if p:
                made.append(p)
                print(f"  -> {p.relative_to(C.ROOT)}")
        except FileNotFoundError as exc:
            print(f"  (skipped {fn.__name__}: {exc})")
    print(f"\n{len(made)} figures in {C.FIGS.relative_to(C.ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
