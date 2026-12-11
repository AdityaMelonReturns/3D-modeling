"""Per-surface derived quantities for the city map: moss, PV, run-off, UV.

Two jobs, and the first is the important one.

1. Recompute every surface mean from **valid patches only**.

   `R1_surfaces.csv` was written by the solver with area-weighted means over
   all patches, including the 2,486 (6.9%) that sit buried inside overlapping
   LoD2 solids and record zeros for everything. Those zeros are modelling
   artifacts, not dark roofs, and they bias every mean low. engine/v3/validity
   explains the test; here we just apply it and say how many went.

2. Turn the solved field into things somebody would act on -- moss risk, PV
   yield, roof run-off, coating exposure -- using engine/v3/risk and
   engine/v3/potential.

Not computed here: timber decay and freeze-thaw. Both need the hourly film
series per patch, which the city run does not keep (35,972 patches x 8,760 h
would be 2.5 GB). They are available per-building in the v3 house pipeline,
and the modules take the hourly arrays directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "engine" / "v3"
for p in (str(HERE), str(V3)):
    if p not in sys.path:
        sys.path.insert(0, p)
import risk                                            # noqa: E402
import potential                                       # noqa: E402
import validity                                        # noqa: E402

RES = HERE / "results"


def valid_patches(pat, kind="roof"):
    """Roof patches that are really exposed, plus the count that were not."""
    p = pat[pat.kind == kind] if "kind" in pat.columns else pat
    stats = validity.summarise_validity(p)
    return validity.drop_buried(p), stats


def surface_means(pat_valid):
    """Area-weighted mean per surface over the patches that remain."""
    g = pat_valid.assign(
        _w=pat_valid.patch_area,
        _s=pat_valid.kwh_m2 * pat_valid.patch_area,
        _r=pat_valid.wdr_l_m2 * pat_valid.patch_area,
        _h=pat_valid.hours_wet * pat_valid.patch_area,
        _v=pat_valid.svf * pat_valid.patch_area,
    ).groupby("surface").agg(
        n_valid=("_w", "size"), valid_area=("_w", "sum"),
        _s=("_s", "sum"), _r=("_r", "sum"), _h=("_h", "sum"), _v=("_v", "sum"))
    out = pd.DataFrame(index=g.index)
    out["n_valid"] = g.n_valid
    out["valid_area"] = g.valid_area
    out["kwh_m2"] = g._s / g.valid_area
    out["wdr_l_m2"] = g._r / g.valid_area
    out["hours_wet"] = g._h / g.valid_area
    out["svf"] = g._v / g.valid_area
    return out


def build(tag="R1", quiet=False) -> tuple[pd.DataFrame, dict]:
    """One row per roof surface: corrected means plus every derived index."""
    pat = pd.read_csv(RES / f"{tag}_patches.csv")
    surf = pd.read_csv(RES / f"{tag}_surfaces.csv")
    surf = surf[surf.kind == "roof"].set_index("surface")

    pv_all, stats = valid_patches(pat)
    m = surface_means(pv_all)

    # patch area the solver laid on each surface in total, valid or not, so the
    # fraction lost can be reported and the event count de-biased
    tot = (pat[pat.kind == "roof"].groupby("surface").patch_area.sum()
           .rename("total_area"))
    df = m.join(tot).join(surf[["azimuth_deg", "tilt_deg", "area_m2", "bid",
                                "address", "longest_wet_spell_h", "wet_events",
                                "kwh_m2_unshaded", "shading_loss_pct"]])
    df["valid_frac"] = df.valid_area / df.total_area
    # surfaces with no valid patch at all never reach `m`, so count them here
    df.attrs["dead_surfaces"] = int(len(surf) - len(df))

    # wet_events was an area-weighted mean with buried patches contributing a
    # hard zero, so dividing by the valid fraction recovers the true mean
    # exactly rather than approximately.
    events = df.wet_events / df.valid_frac.clip(lower=1e-9)

    # ----- risk: moss. Decay and freeze-thaw need hourly data we do not keep.
    df["moss_index"] = risk.moss_index(df.hours_wet.values, df.kwh_m2.values,
                                       df.longest_wet_spell_h.values)
    df["moss_band"] = risk.moss_band(df.moss_index.values)

    # ----- potential: PV, water, UV
    area = df.area_m2.values
    df["pv_kwp"] = potential.pv_capacity_kwp(area)
    df["pv_yield_kwh"] = potential.pv_yield_kwh(df.kwh_m2.values, area)
    df["pv_specific"] = potential.pv_specific_yield(df.kwh_m2.values)
    df["pv_suitable"] = potential.pv_suitable(df.kwh_m2.values, area)
    df["pv_band"] = potential.pv_band(df.kwh_m2.values)
    df["runoff_l"] = potential.annual_runoff_litres(df.wdr_l_m2.values, area)
    df["harvest_l"] = potential.harvestable_litres(df.wdr_l_m2.values, area,
                                                   events.values)
    df["uv_kwh_m2"] = potential.uv_dose_kwh_m2(df.kwh_m2.values)
    df["coating_band"] = potential.coating_exposure_band(df.kwh_m2.values)

    if not quiet:
        _report(df, stats)
    return df, stats


def _wmean(v, w):
    ok = np.isfinite(v) & np.isfinite(w)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else float("nan")


def _report(df, stats):
    w = df.area_m2.values
    print(f"  patches: {stats['valid']:,} valid, {stats['buried']:,} buried "
          f"({stats['buried_pct']}%) -- excluded from every mean below")
    dead = int(df.attrs.get("dead_surfaces", 0))
    print(f"  surfaces: {len(df):,} roof planes carried forward, "
          f"{dead} dropped as entirely buried")
    part = int(((df.valid_frac < 0.999) & (df.valid_frac > 0)).sum())
    print(f"            {part} more are partly buried and keep their valid patches")
    print("  ROOFS, area-weighted over valid patches:")
    print(f"    sun        {_wmean(df.kwh_m2.values, w):7.0f} kWh/m2/yr")
    print(f"    rain       {_wmean(df.wdr_l_m2.values, w):7.0f} l/m2/yr")
    print(f"    wet        {_wmean(df.hours_wet.values, w):7.0f} h/yr")
    print(f"    moss index {_wmean(df.moss_index.values, w):7.2f}")
    print(f"    PV total   {np.nansum(df.pv_yield_kwh.values)/1e6:7.2f} GWh/yr "
          f"over {np.nansum(df.pv_kwp.values)/1000:.1f} MWp")
    print(f"    run-off    {np.nansum(df.runoff_l.values)/1e6:7.1f} Ml/yr")
    suit = df.pv_suitable.fillna(False).values.astype(bool)
    print(f"    PV-suitable planes: {suit.sum():,} of {len(df):,} "
          f"({100*suit.mean():.0f}%), {np.nansum(df.pv_yield_kwh.values[suit])/1e6:.2f} GWh/yr")
    for name, col in [("moss", "moss_band"), ("PV", "pv_band")]:
        vc = df[col].value_counts()
        print(f"    {name:5s} bands: " + " · ".join(f"{k} {v:,}" for k, v in vc.items()))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="R1")
    a = ap.parse_args()
    d, _ = build(a.tag)
    out = RES / f"{a.tag}_derived.csv"
    d.to_csv(out)
    print(f"  -> {out.name}  {len(d):,} roof surfaces")
