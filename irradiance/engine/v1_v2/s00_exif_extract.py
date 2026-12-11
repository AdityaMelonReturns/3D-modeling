"""Step 0a -- read EXIF from every image into one master table.

Everything downstream reads data/metadata.csv. Run this first.
"""
from __future__ import annotations

import sys

import pandas as pd

import config as C
from exif_utils import read_exif


def main() -> int:
    images = sorted(p for p in C.RAW.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg"))
    if not images:
        print(f"No images under {C.RAW}. Extract the zip into data/raw first.")
        return 1

    rows = []
    for p in images:
        try:
            rows.append(read_exif(p))
        except Exception as exc:                      # noqa: BLE001 - report and continue
            print(f"  !! {p.name}: {exc}")
            rows.append({"path": str(p), "name": p.name, "house": p.parent.name,
                         "read_error": str(exc)})

    df = pd.DataFrame(rows).sort_values(["house", "name"]).reset_index(drop=True)
    df.to_csv(C.METADATA, index=False)

    print(f"{len(df)} images -> {C.METADATA.relative_to(C.ROOT)}\n")

    have = lambda c: df[c].notna().sum()             # noqa: E731
    print("Metadata completeness")
    for col, label in [("lat", "GPS position"), ("heading_deg", "true-north heading"),
                       ("altitude_m", "altitude"), ("focal35_mm", "focal length"),
                       ("datetime_local", "timestamp"), ("tz_offset", "tz offset")]:
        n = (df[col].astype(str).str.len() > 0).sum() if col == "tz_offset" else have(col)
        flag = "OK " if n == len(df) else "!! "
        print(f"  {flag}{label:22s} {n}/{len(df)}")

    print("\nPer house")
    for h, g in df.groupby("house"):
        rot = (g["orientation"].fillna(1) != 1).sum()
        print(f"  {h}: {len(g):2d} images | focal35 {sorted(g['focal35_mm'].dropna().unique().astype(int))}"
              f" | rotation tag set on {rot}/{len(g)}")

    videos = sorted(p for p in C.RAW.rglob("*") if p.suffix.lower() in (".mov", ".mp4"))
    print(f"\n{len(videos)} videos found "
          f"({sum(p.stat().st_size for p in videos) / 1e6:.0f} MB) -- see s03_video_frames.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
