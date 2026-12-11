"""v2 demo: a full scene -- awnings, porch, carport, dormers, trees, neighbour.

The geometry here is assumed, not reconstructed. That is deliberate: the lead's
direction is that building geometry will come from satellite outlines plus a
LiDAR height model, so the job of this code is to *accept* geometry and compute
the field on it correctly.

Everything a satellite + LiDAR pipeline hands over maps directly onto the
builders in scene.py:

    building outline polygon      -> from_footprint(footprint_xy, ...)
    LiDAR eave / ridge heights    -> eave_height, ridge_height
    neighbouring building masses  -> neighbour()
    LiDAR canopy height model     -> vegetation(position, height, radius)

Attachments that LiDAR will not resolve -- awnings, porch roofs, carports --
are declared explicitly, because they are small, they matter a lot, and
guessing them from a point cloud is not defensible.

Usage:  python s60_scene_v2.py [--patch 0.25]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import config as C
import scene as SC
from irradiance import load_sky
from solver2 import solve, summarise


def build_scene(spec: dict) -> SC.Scene:
    """Turn a JSON scene description into geometry."""
    s = SC.Scene(spec.get("name", "scene"))
    b = spec["building"]

    fp = b.get("footprint")
    if fp is None:                       # rectangle shorthand
        s.add(SC.rect_building(
            "house", tuple(b.get("centre", (0, 0))), b["length"], b["width"],
            b["eave_height"], b["ridge_height"], b["ridge_azimuth"],
            eave_depth=b.get("eave_depth", 0.5)))
    else:
        s.add(SC.from_footprint(
            "house", fp, b["eave_height"], b.get("ridge_height"),
            roof=b.get("roof", "gable"), ridge_azimuth=b.get("ridge_azimuth"),
            eave_depth=b.get("eave_depth", 0.5)))

    for a in spec.get("awnings", []):
        s.add(SC.awning(a["id"], a["anchor"], a["azimuth"], a["width"],
                        a["depth"], tilt=a.get("tilt", 10.0)))
    for p in spec.get("porches", []):
        s.add(SC.porch_roof(p["id"], p["corner"], p["azimuth"], p["width"],
                            p["depth"], p["height"], tilt=p.get("tilt", 5.0)))
    for d in spec.get("dormers", []):
        s.add(SC.dormer(d["id"], d["centre"], d["azimuth"], d["width"],
                        d["height"], d["depth"], d["base_z"]))
    for c in spec.get("chimneys", []):
        s.add(SC.chimney(c["id"], c["centre"], c["size"], c["top_z"]))
    for nb in spec.get("neighbours", []):
        s.add(SC.neighbour(nb["id"], nb["footprint"], nb["height"]))
    for t in spec.get("trees", []):
        s.add(SC.vegetation(t["id"], t["position"], t["height"],
                            t["canopy_radius"],
                            transmittance=t.get("transmittance", 0.15)))
    s.add(SC.ground(size=spec.get("ground_size", 200.0)))
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=None)
    ap.add_argument("--patch", type=float, default=C.PATCH_SIZE_M)
    ap.add_argument("--tag", default="SceneV2")
    a = ap.parse_args()

    path = a.spec or (C.DATA / "scene_v2.json")
    spec = json.loads(open(path, encoding="utf-8").read())

    print(f"=== {spec.get('name','scene')} — v2 engine ===")
    s = build_scene(spec)
    print(s.summary())

    surfaces = s.surfaces(a.patch)
    occ = s.occluders()
    # the ground is needed separately: ground-reflected light is the fraction of
    # the hemisphere that SEES ground, which is a different test from occlusion
    ground_mesh = s.ground_mesh()
    n_patch = sum(len(x.patches) for x in surfaces)
    print(f"\n  {len(surfaces)} receiving surfaces, {n_patch} patches of {a.patch} m")
    print(f"  {len(occ)} occluder groups "
          f"({sum(len(g.faces) for g, _ in occ if hasattr(g, 'faces'))} triangles"
          f" + {sum(1 for g, _ in occ if not hasattr(g, 'faces'))} analytic)")

    site = spec.get("site", {})
    sky = load_sky(site.get("lat", C.SITE_LAT), site.get("lon", C.SITE_LON),
                   site.get("tz", C.SITE_TZ), site.get("alt", C.SITE_ALT),
                   C.SIM_YEAR)
    print(f"  weather: {sky.source}\n")

    rows, prows = [], []
    t0 = time.time()
    for su in surfaces:
        r = solve(su, sky, occ, albedo=C.ALBEDO, ground_mesh=ground_mesh)
        row = summarise(r)
        rows.append(row)
        xyz = r["patch_xyz"]
        prows.append(pd.DataFrame({
            "surface": r["label"], "kind": r["kind"],
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "kwh_m2": r["kwh_patch"], "beam": r["beam_patch"],
            "sky": r["sky_patch"], "ground": r["gnd_patch"],
            "svf": r["svf"], "patch_area": r["patch_area"]}))
        print(f"    {row['surface']:18s} {row['kind']:7s} az {row['azimuth_deg']:6.1f} "
              f"tilt {row['tilt_deg']:5.1f} | {row['kwh_m2_mean']:6.0f} kWh/m2 "
              f"(open {row['kwh_m2_unshaded']:6.0f}, -{row['shading_loss_pct']:4.1f}%) "
              f"| range {row['kwh_m2_min']:5.0f}-{row['kwh_m2_max']:5.0f}")

    df = pd.DataFrame(rows)
    patches = pd.concat(prows, ignore_index=True)
    df.to_csv(C.TABLES / f"{a.tag}_surfaces.csv", index=False)
    patches.to_csv(C.TABLES / f"{a.tag}_patches.csv", index=False)

    env = df[df["kind"].isin(["wall", "gable", "roof"])]
    wm = float((env.kwh_m2_mean * env.area_m2).sum() / env.area_m2.sum())
    wo = float((env.kwh_m2_unshaded * env.area_m2).sum() / env.area_m2.sum())
    print(f"\n  solved in {time.time() - t0:.0f}s")
    print(f"  envelope area-weighted: {wm:.0f} kWh/m2/yr vs {wo:.0f} unshaded "
          f"-> shading costs {100 * (1 - wm / wo):.1f}%")
    w = patches[patches.kind.isin(["wall", "gable"])]
    print(f"  walls and gables span {w.kwh_m2.min():.0f} to {w.kwh_m2.max():.0f} kWh/m2/yr")
    print(f"\n  components, area-weighted across the envelope:")
    for c, lbl in [("beam_mean", "direct beam"), ("sky_mean", "sky diffuse"),
                   ("gnd_mean", "ground reflected")]:
        print(f"    {lbl:18s} {float((env[c] * env.area_m2).sum() / env.area_m2.sum()):6.0f} kWh/m2/yr")
    print(f"\n-> {(C.TABLES / f'{a.tag}_surfaces.csv').relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
