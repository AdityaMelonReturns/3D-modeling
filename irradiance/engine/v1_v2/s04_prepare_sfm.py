"""Step 0f -- assemble a COLMAP-ready input set per house/structure.

Combines the filtered upright stills with the video frames, and writes the
geo-priors COLMAP needs to place the model in a real-world frame:

  images/             all frames, EXIF rotation already baked into pixels
  geo_priors.txt      "name X Y Z" in local ENU metres, for model_aligner
  camera_priors.csv   heading + focal per still, for the north solve
  README.txt          what is in here and which commands to run

Video frames carry no per-frame GPS, so only the stills appear in the geo
priors. That is enough: the stills pin the model, the video supplies overlap.
"""
from __future__ import annotations

import shutil
import sys

import numpy as np
import pandas as pd

import config as C
from geo import enu


def main() -> int:
    rep = pd.read_csv(C.TABLES / "filter_report.csv")
    kept = rep[rep["verdict"] == "keep"].copy()

    for house, g in kept.groupby("house"):
        tag = house.replace(" ", "")
        lat0, lon0 = g["lat"].median(), g["lon"].median()

        for struct, gs in g.groupby("structure"):
            sdir = C.SFM / tag / struct.replace(" ", "")
            imgs = sdir / "images"
            imgs.mkdir(parents=True, exist_ok=True)

            # move the stills the filter already wrote upright
            for f in sdir.glob("*.jpg"):
                f.replace(imgs / f.name)

            still_names = {r.replace(" ", "_") for r in gs["name"]}
            n_still = len(still_names)

            # video frames join the largest structure of the house only --
            # a walk-around video covers the main building
            n_vid = 0
            biggest = g.groupby("structure").size().idxmax()
            vsrc = C.FRAMES / tag
            if struct == biggest and vsrc.exists():
                for f in sorted(vsrc.glob("*.jpg")):
                    dst = imgs / f.name
                    if not dst.exists():
                        shutil.copy2(f, dst)
                    n_vid += 1

            # image lists per intrinsic group -- stills and video frames come
            # from different lenses and MUST NOT share a camera model in COLMAP
            stills_here = sorted(n for n in still_names if (imgs / n).exists())
            video_here = sorted(f.name for f in imgs.glob("*.jpg") if f.name not in still_names)
            (sdir / "list_stills.txt").write_text("\n".join(stills_here) + "\n")
            if video_here:
                (sdir / "list_video.txt").write_text("\n".join(video_here) + "\n")

            e, n = enu(gs["lat"].values, gs["lon"].values, lat0, lon0)
            z = gs["altitude_m"].values - np.nanmedian(gs["altitude_m"].values)
            with open(sdir / "geo_priors.txt", "w") as fh:
                for name, x, y, zz in zip(gs["name"], e, n, z):
                    fh.write(f"{name.replace(' ', '_')} {x:.3f} {y:.3f} {zz:.3f}\n")

            gs.assign(east_m=e, north_m=n, up_m=z)[
                ["name", "east_m", "north_m", "up_m", "heading_deg", "focal35_mm",
                 "width_upright", "height_upright", "datetime_local"]
            ].to_csv(sdir / "camera_priors.csv", index=False)

            (sdir / "README.txt").write_text(
                f"{house} / {struct}\n"
                f"{n_still} filtered stills + {n_vid} video frames = {n_still + n_vid} images\n"
                f"origin (lat, lon) = {lat0:.6f}, {lon0:.6f}   ENU metres\n\n"
                "geo_priors.txt covers the stills only; video frames have no per-frame GPS.\n"
                "Run runpod/run_colmap.sh with this directory as INPUT.\n")

            print(f"{house} / {struct}: {n_still} stills + {n_vid} video = "
                  f"{n_still + n_vid} images -> {sdir.relative_to(C.ROOT)}")

    print(f"\nready for reconstruction under {C.SFM.relative_to(C.ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
