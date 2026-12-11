"""Step 1b -- validate the EXIF -> sun chain against shadows in the photos.

This is the cheapest high-value check in the project and it needs no 3D model.
Every number in Parts 2 and 3 rests on the same chain: EXIF timestamp + GPS ->
solar position -> incidence angle on a surface whose azimuth came from EXIF
heading. If that chain is wrong, everything downstream is wrong in a way no
amount of reconstruction quality would reveal.

So: compute the true solar azimuth for each photo's exact capture instant, and
compare it with the direction shadows actually run in that photo. A shadow on
level ground points along (sun_azimuth + 180).

Measured shadow bearings go in data/shadow_measurements.csv as
    name,shadow_bearing_deg,notes
and the residual is reported per photo. Without that file the script still
renders the overlays and prints the predictions, so the measurements can be
read straight off the figures.

Usage:  python s10_shadow_validate.py "House 1"
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pvlib

import config as C
from exif_utils import upright
from geo import angular_difference, shadow_azimuth


def sun_for_photos(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, r in df.iterrows():
        t = pd.Timestamp(r["datetime_local"])
        sp = pvlib.solarposition.get_solarposition(
            pd.DatetimeIndex([t]), r["lat"], r["lon"],
            altitude=r.get("altitude_m") or 0.0)
        az = float(sp["azimuth"].iloc[0])
        el = float(sp["apparent_elevation"].iloc[0])
        out.append(dict(
            name=r["name"], datetime_local=r["datetime_local"],
            lat=r["lat"], lon=r["lon"], camera_heading=r["heading_deg"],
            sun_azimuth=round(az, 2), sun_elevation=round(el, 2),
            shadow_bearing_predicted=round(float(shadow_azimuth(az)), 2),
            shadow_len_per_m=round(float(1.0 / np.tan(np.radians(el))), 2) if el > 1 else np.nan,
        ))
    return pd.DataFrame(out)


def overlay(df: pd.DataFrame, house: str, n: int = 6) -> Path:
    """Render photos with the predicted shadow direction drawn on them.

    The arrow is the compass bearing shadows should run, rotated into image
    space using the camera's own heading: a shadow bearing equal to the camera
    heading points away from the viewer (up the frame).
    """
    sel = df.dropna(subset=["sun_elevation"]).head(n)
    rows = int(np.ceil(len(sel) / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(15, 5.2 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (_, r) in zip(axes, sel.iterrows()):
        img = upright(Path(r["path"])).convert("RGB")
        img.thumbnail((700, 700))
        ax.imshow(img)
        h, w = np.array(img).shape[:2]

        rel = np.radians(angular_difference(r["shadow_bearing_predicted"],
                                            r["camera_heading"]))
        # screen x is +right, screen y is +down; a bearing equal to the camera
        # heading runs into the frame, drawn as pointing up
        dx, dy = np.sin(rel), -np.cos(rel)
        L = 0.22 * min(h, w)
        cx, cy = w * 0.5, h * 0.72
        ax.arrow(cx, cy, dx * L, dy * L, width=3, head_width=16,
                 color="#ff2d55", length_includes_head=True, zorder=5)
        ax.plot(cx, cy, "o", ms=7, color="#ff2d55", zorder=6)
        ax.set_title(f"{r['name'][9:15]}  sun az {r['sun_azimuth']:.1f} el {r['sun_elevation']:.1f}\n"
                     f"shadows should run {r['shadow_bearing_predicted']:.1f} deg "
                     f"(cam {r['camera_heading']:.0f})", fontsize=9)
        ax.axis("off")
    for ax in axes[len(sel):]:
        ax.axis("off")

    fig.suptitle(f"{house} - predicted shadow direction (arrow) vs photograph\n"
                 "arrow drawn in image space from the camera heading; "
                 "shadows on level ground should run parallel to it",
                 fontsize=11)
    fig.tight_layout()
    out = C.FIGS / f"{house.replace(' ', '')}_shadow_check.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    house = sys.argv[1] if len(sys.argv) > 1 else "House 1"
    meta = pd.read_csv(C.METADATA)
    g = meta[meta["house"] == house].copy()
    if g.empty:
        raise SystemExit(f"no images for {house}")

    sun = sun_for_photos(g)
    sun = sun.merge(g[["name", "path"]], on="name")

    print(f"=== {house}: sun geometry at capture ===")
    print(f"  {len(sun)} frames, {sun['datetime_local'].min()} to {sun['datetime_local'].max()}")
    print(f"  sun azimuth {sun.sun_azimuth.min():.1f}-{sun.sun_azimuth.max():.1f} deg, "
          f"elevation {sun.sun_elevation.min():.1f}-{sun.sun_elevation.max():.1f} deg")
    lo = sun.sun_elevation.median()
    print(f"  median shadow length: {1 / np.tan(np.radians(lo)):.2f} m per metre of height "
          f"(elevation {lo:.1f} deg)")
    if lo < 30:
        print("  -> low sun, long shadows: good conditions for this validation")
    else:
        print("  -> high sun, short shadows: weak conditions for this validation")

    sun.drop(columns=["path"]).to_csv(
        C.TABLES / f"{house.replace(' ', '')}_sun_at_capture.csv", index=False)

    meas_path = C.DATA / "shadow_measurements.csv"
    if meas_path.exists():
        m = pd.read_csv(meas_path).merge(sun, on="name", how="inner")
        if len(m):
            m["residual_deg"] = angular_difference(m["shadow_bearing_deg"],
                                                   m["shadow_bearing_predicted"])
            print(f"\n  measured shadows: {len(m)} frames")
            for _, r in m.iterrows():
                print(f"    {r['name'][9:15]}  measured {r['shadow_bearing_deg']:6.1f}  "
                      f"predicted {r['shadow_bearing_predicted']:6.1f}  "
                      f"residual {r['residual_deg']:+6.1f} deg")
            rms = float(np.sqrt((m["residual_deg"] ** 2).mean()))
            print(f"\n  RMS residual {rms:.1f} deg, bias {m['residual_deg'].mean():+.1f} deg")
            print("  This is the accuracy of the EXIF heading -> true north chain.")
            m.to_csv(C.TABLES / f"{house.replace(' ', '')}_shadow_residuals.csv", index=False)
    else:
        print(f"\n  No {meas_path.name} yet -- read shadow bearings off the overlay figure")
        print("  and record them there as: name,shadow_bearing_deg,notes")

    fig = overlay(sun, house)
    print(f"\n-> {fig.relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
