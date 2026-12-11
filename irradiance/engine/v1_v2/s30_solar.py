"""Step 2b -- annual solar irradiance per surface patch, with self-shading.

Produces, for one house:
  results/tables/<house>_surfaces_solar.csv   per-surface summary
  results/tables/<house>_patches_solar.csv    per-patch field
  results/tables/<house>_eave_sensitivity.csv eave-depth sweep
  results/figures/<house>_solar_*.png         heat maps

Usage:  python s30_solar.py "House 1" [--patch 0.25] [--no-trees]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import trimesh

import config as C
from building import Building, ground_plane
from irradiance import load_sky, solve_surface, summarise


def load_building(house: str, eave_override: float | None = None) -> Building:
    params = json.loads((C.DATA / "building_params.json").read_text())
    if house not in params:
        raise SystemExit(f"no parameters for {house} in building_params.json")
    p = params[house]
    return Building(
        name=house.replace(" ", ""), centre=tuple(p["centre"]),
        length=p["length"], width=p["width"], wall_height=p["wall_height"],
        roof_pitch_deg=p["roof_pitch_deg"], ridge_azimuth=p["ridge_azimuth"],
        eave_depth=eave_override if eave_override is not None else p["eave_depth"],
    ), p


def run(house: str, patch: float, eave: float | None = None, quiet: bool = False):
    b, p = load_building(house, eave)
    surfaces = b.surfaces(patch)
    occ = [(trimesh.util.concatenate([b.mesh(), ground_plane(b.centre)]), 0.0)]

    sky = load_sky(p["origin_lat"], p["origin_lon"], C.SITE_TZ,
                   altitude=C.SITE_ALT, year=C.SIM_YEAR)
    if not quiet:
        print(f"  irradiance source: {sky.source}")
        print(f"  {len(surfaces)} surfaces, {sum(len(s.patches) for s in surfaces)} patches, "
              f"eave {b.eave_depth:.2f} m")

    results = []
    for s in surfaces:
        t0 = time.time()
        r = solve_surface(s, sky, occ, albedo=C.ALBEDO)
        results.append(r)
        if not quiet:
            row = summarise(r)
            print(f"    {s.label:16s} az {row['azimuth_deg']:5.1f} tilt {row['tilt_deg']:4.1f} "
                  f"| {row['kwh_m2_mean']:6.0f} kWh/m2 "
                  f"(open {row['kwh_m2_unshaded']:6.0f}, -{row['self_shading_loss_pct']:4.1f}%) "
                  f"| {time.time() - t0:4.1f}s")
    return b, p, sky, results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    ap.add_argument("--patch", type=float, default=C.PATCH_SIZE_M)
    ap.add_argument("--skip-sensitivity", action="store_true")
    a = ap.parse_args()
    tag = a.house.replace(" ", "")

    print(f"=== {a.house}: annual solar with self-shading ===")
    b, p, sky, results = run(a.house, a.patch)

    summary = pd.DataFrame([summarise(r) for r in results])
    summary.to_csv(C.TABLES / f"{tag}_surfaces_solar.csv", index=False)

    rows = []
    for r in results:
        xyz = r["patch_xyz"]
        rows.append(pd.DataFrame({
            "surface": r["label"], "kind": r["kind"],
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "azimuth": r["azimuth"], "tilt": r["tilt"],
            "kwh_m2": r["kwh_patch"], "svf": r["svf"],
            "beam_shaded_frac": r["beam_shaded_frac"],
            "sun_hours": r["sun_hours_patch"], "patch_area": r["patch_area"]}))
    patches = pd.concat(rows, ignore_index=True)
    patches.to_csv(C.TABLES / f"{tag}_patches_solar.csv", index=False)

    tot_area = summary["area_m2"].sum()
    w_mean = float((summary["kwh_m2_mean"] * summary["area_m2"]).sum() / tot_area)
    w_open = float((summary["kwh_m2_unshaded"] * summary["area_m2"]).sum() / tot_area)
    print(f"\n  whole-envelope area-weighted: {w_mean:.0f} kWh/m2/yr shaded vs "
          f"{w_open:.0f} unshaded -> self-shading costs {100 * (1 - w_mean / w_open):.1f}%")
    walls = patches[patches["kind"].isin(["wall", "gable"])]
    lo, hi = walls.kwh_m2.quantile(0.02), walls.kwh_m2.quantile(0.98)
    print(f"  across walls and gables alone: {lo:.0f} to {hi:.0f} kWh/m2/yr "
          f"(2nd-98th pct) -- a {hi / max(lo, 1):.1f}x range on the same envelope.")
    print("  That range is why a single value per surface is not reportable.")

    if not a.skip_sensitivity:
        print("\n  eave-depth sensitivity (the dominant geometric unknown):")
        sens = []
        for e in C.EAVE_SENSITIVITY_M:
            _, _, _, rs = run(a.house, max(a.patch, 0.4), eave=e, quiet=True)
            sm = pd.DataFrame([summarise(r) for r in rs])
            walls = sm[sm["kind"] == "wall"]
            wm = float((walls["kwh_m2_mean"] * walls["area_m2"]).sum() / walls["area_m2"].sum())
            wo = float((walls["kwh_m2_unshaded"] * walls["area_m2"]).sum() / walls["area_m2"].sum())
            sens.append(dict(eave_depth_m=e, walls_kwh_m2_shaded=round(wm, 1),
                             walls_kwh_m2_unshaded=round(wo, 1),
                             loss_pct=round(100 * (1 - wm / wo), 1)))
            print(f"    eave {e:.1f} m -> walls {wm:6.0f} kWh/m2/yr  "
                  f"({100 * (1 - wm / wo):4.1f}% below unshaded)")
        pd.DataFrame(sens).to_csv(C.TABLES / f"{tag}_eave_sensitivity.csv", index=False)

    print(f"\n-> {(C.TABLES / f'{tag}_surfaces_solar.csv').relative_to(C.ROOT)}")
    print(f"-> {(C.TABLES / f'{tag}_patches_solar.csv').relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
