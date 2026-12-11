"""Run the whole CPU pipeline for one house.

    python run_all.py "House 1"

Everything here runs without a GPU. The reconstruction stage (runpod/) is the
only part that needs one, and it slots in between s04 and s20 -- the pipeline
produces results without it, then sharpens when the measured geometry lands.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).parent / "v1_v2"

STAGES = [
    ("s00_exif_extract.py", [], "read EXIF from every image"),
    ("s01_features.py", [], "image content features"),
    ("s01b_clip_classify.py", [], "CLIP building-vs-detail scoring"),
    ("s02_filter.py", [], "filter cascade + go/no-go gate"),
    ("s03_video_frames.py", ["{house}"], "recover frames from the walk-around video"),
    ("s04_prepare_sfm.py", [], "assemble COLMAP input (GPU stage runs on this)"),
    ("s10_shadow_validate.py", ["{house}"], "sun geometry at capture"),
    ("s20_orientation.py", ["{house}"], "direction vectors from EXIF alone"),
    ("s30_solar.py", ["{house}"], "annual solar with self-shading"),
    ("s31_rain.py", ["{house}"], "wind-driven rain with shelter"),
    ("s40_trees.py", ["{house}"], "trees: Part 3"),
    ("s50_figures.py", ["{house}"], "figures"),
]


def main() -> int:
    house = sys.argv[1] if len(sys.argv) > 1 else "House 1"
    only = sys.argv[2] if len(sys.argv) > 2 else None
    t0 = time.time()
    for script, args, desc in STAGES:
        if only and only not in script:
            continue
        a = [x.format(house=house) for x in args]
        print(f"\n{'=' * 72}\n>> {script}  --  {desc}\n{'=' * 72}")
        r = subprocess.run([sys.executable, script, *a], cwd=SRC)
        if r.returncode != 0:
            print(f"\n!! {script} exited {r.returncode}")
            return r.returncode
    print(f"\nAll stages complete in {time.time() - t0:.0f}s")
    print("Results: results/tables/, results/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
