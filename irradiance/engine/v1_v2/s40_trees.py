"""Step 3 -- add trees and re-run both fields.

Because self-shading is already modelled in Part 2, adding vegetation is not a
new method: trees are more geometry in the same scene. That is the payoff of
having moved to a geometry-aware engine at Part 2 rather than Part 3.

Canopies are given a transmittance rather than being treated as solid. A summer
broadleaf canopy passes roughly 10-20% of beam radiation; a dense conifer much
less. The same factor is applied to rain as canopy interception, which is a
simplification -- interception also depends on rainfall intensity and on
whether the canopy is already saturated -- but it captures the first-order
effect and keeps one consistent geometric model for both fields.

Tree heights can be estimated from the photographs: we know the exact solar
elevation at each capture time, so a tree's shadow length in a photo gives its
height directly. Positions come from the imagery. Both are recorded in
data/trees.json with a stated confidence.

Usage:  python s40_trees.py "House 1" [--patch 0.3]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import trimesh

import config as C
from building import ground_plane
from raytrace import Ellipsoid
from irradiance import load_sky, solve_surface, summarise
from s30_solar import load_building
from s31_rain import fetch_hourly_weather, solve_surface_rain


def load_trees(house: str):
    path = C.DATA / "trees.json"
    if not path.exists():
        return [], {}
    spec = json.loads(path.read_text()).get(house, {})
    out = []
    for t in spec.get("trees", []):
        # canopy as an analytic ellipsoid: exact, and ~100x cheaper per ray
        # than the few hundred triangles a meshed crown would cost
        x, y = t["position"][0], t["position"][1]
        z0 = t["position"][2] if len(t["position"]) > 2 else 0.0
        trunk_frac = float(t.get("trunk_frac", 0.35))
        crown_h = t["height"] * (1 - trunk_frac)
        centre = (x, y, z0 + t["height"] * trunk_frac + crown_h / 2)
        radii = (t["canopy_radius"], t["canopy_radius"], crown_h / 2)
        out.append((Ellipsoid(centre, radii),
                    float(t.get("transmittance", 0.15)), t))
    return out, spec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    ap.add_argument("--patch", type=float, default=0.3)
    a = ap.parse_args()
    tag = a.house.replace(" ", "")

    b, p = load_building(a.house)
    surfaces = b.surfaces(a.patch)
    base_mesh = trimesh.util.concatenate([b.mesh(), ground_plane(b.centre)])

    trees, spec = load_trees(a.house)
    if not trees:
        print(f"No trees defined for {a.house} in data/trees.json -- nothing to do.")
        return 1

    print(f"=== {a.house}: Part 3, trees ===")
    for _, trans, t in trees:
        print(f"  {t['id']:12s} at E{t['position'][0]:+6.1f} N{t['position'][1]:+6.1f}  "
              f"h={t['height']:4.1f} m  canopy r={t['canopy_radius']:4.1f} m  "
              f"transmittance {trans:.2f}  [{t.get('confidence', 'n/a')}]")

    occ_bare = [(base_mesh, 0.0)]
    occ_trees = occ_bare + [(m, tr) for m, tr, _ in trees]

    sky = load_sky(p["origin_lat"], p["origin_lon"], C.SITE_TZ,
                   altitude=C.SITE_ALT, year=C.SIM_YEAR)
    wx, wsrc = fetch_hourly_weather(p["origin_lat"], p["origin_lon"], C.SIM_YEAR)
    print(f"  sun: {sky.source} | rain: {wsrc}\n")

    rows, prows = [], []
    for s in surfaces:
        sun0 = summarise(solve_surface(s, sky, occ_bare, albedo=C.ALBEDO))
        sun1r = solve_surface(s, sky, occ_trees, albedo=C.ALBEDO)
        sun1 = summarise(sun1r)
        rain0 = solve_surface_rain(s, wx, occ_bare)
        rain1 = solve_surface_rain(s, wx, occ_trees)

        r0m = float(rain0["wdr_patch"].mean())
        r1m = float(rain1["wdr_patch"].mean())
        # reported as a signed change: negative = trees reduced it
        d_sun = -100 * (1 - sun1["kwh_m2_mean"] / sun0["kwh_m2_mean"]) if sun0["kwh_m2_mean"] > 1 else 0.0
        d_rain = -100 * (1 - r1m / r0m) if r0m > 0.1 else 0.0

        rows.append(dict(
            surface=s.label, kind=s.kind, azimuth_deg=sun0["azimuth_deg"],
            area_m2=sun0["area_m2"],
            kwh_no_trees=sun0["kwh_m2_mean"], kwh_with_trees=sun1["kwh_m2_mean"],
            sun_reduction_pct=round(d_sun, 1),
            sun_hours_no_trees=sun0["sun_hours_mean"],
            sun_hours_with_trees=sun1["sun_hours_mean"],
            wdr_no_trees=round(r0m, 1), wdr_with_trees=round(r1m, 1),
            rain_reduction_pct=round(d_rain, 1)))

        xyz = sun1r["patch_xyz"]
        prows.append(pd.DataFrame({
            "surface": s.label, "kind": s.kind,
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "kwh_m2_with_trees": sun1r["kwh_patch"],
            "wdr_l_m2_with_trees": rain1["wdr_patch"]}))

        print(f"  {s.label:16s} sun {sun0['kwh_m2_mean']:6.0f} -> {sun1['kwh_m2_mean']:6.0f} "
              f"({d_sun:+5.1f}%) | rain {r0m:6.1f} -> {r1m:6.1f} ({d_rain:+5.1f}%)")

    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / f"{tag}_trees_delta.csv", index=False)
    pd.concat(prows, ignore_index=True).to_csv(C.TABLES / f"{tag}_patches_trees.csv",
                                               index=False)

    env = df[df["kind"].isin(["wall", "gable", "roof"])]
    wsun = float((env.kwh_with_trees * env.area_m2).sum() / env.area_m2.sum())
    wsun0 = float((env.kwh_no_trees * env.area_m2).sum() / env.area_m2.sum())
    wrain = float((env.wdr_with_trees * env.area_m2).sum() / env.area_m2.sum())
    wrain0 = float((env.wdr_no_trees * env.area_m2).sum() / env.area_m2.sum())
    print(f"\n  envelope: sun {wsun0:.0f} -> {wsun:.0f} kWh/m2/yr ({100 * (1 - wsun / wsun0):+.1f}%)")
    print(f"            rain {wrain0:.0f} -> {wrain:.0f} l/m2/yr ({100 * (1 - wrain / wrain0):+.1f}%)")

    # The handoff the brief asks for: surfaces that are both dark and wet.
    walls = df[df["kind"].isin(["wall", "gable"])].copy()
    walls["dampness_rank"] = (walls.wdr_with_trees.rank(ascending=False)
                              + walls.kwh_with_trees.rank(ascending=True))
    worst = walls.sort_values("dampness_rank").head(3)
    print("\n  Most persistently damp (high driving rain, low drying sun):")
    for _, r in worst.iterrows():
        print(f"    {r.surface:16s} az {r.azimuth_deg:5.1f}  "
              f"rain {r.wdr_with_trees:6.1f} l/m2/yr  sun {r.kwh_with_trees:5.0f} kWh/m2/yr")
    print(f"\n-> {(C.TABLES / f'{tag}_trees_delta.csv').relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
