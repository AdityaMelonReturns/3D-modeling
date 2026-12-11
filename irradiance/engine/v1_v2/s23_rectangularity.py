"""Step 1f -- is the building actually rectangular? A check that needs no georegistration.

The EXIF-only orientation fit (s20) left House 1 with a 15.8 deg residual, and
two readings were possible: either the plan is not rectangular, or the phone
compass drifted. Those imply very different things for the irradiance numbers,
so it matters which.

Angles *between* planes are rotation-invariant. They can be measured from a
reconstruction that has no true-north frame at all, which is exactly the model
we have. If the wall planes meet at right angles, the plan is rectangular and
the EXIF residual must be compass error.

Usage:  python s23_rectangularity.py "House 1" [--model <dir>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from geo import angular_difference
from s21_from_colmap import fit_planes, read_points3d_txt

PERP_TOL = 10.0      # deg from 90 to call a pair perpendicular
PARA_TOL = 10.0      # deg from 0 to call a pair parallel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    tag = a.house.replace(" ", "")
    base = C.MODELS / tag / "colmap"
    model = Path(a.model) if a.model else None
    if model is None:
        cand = sorted(base.glob("sparse/*/points3D.txt"),
                      key=lambda p: p.stat().st_size)
        if not cand:
            raise SystemExit(f"no model under {base}")
        model = cand[-1].parent
    print(f"=== {a.house}: rectangularity from {model.relative_to(C.ROOT)} ===")

    pts = read_points3d_txt(model / "points3D.txt")
    P = pts[:, :3]
    d = np.linalg.norm(P - np.median(P, axis=0), axis=1)
    P = P[d < np.percentile(d, 92)]
    print(f"  {len(P)} points after outlier trim")

    planes = fit_planes(P, min_pts=150, thresh=0.05, max_planes=8)
    N = np.array([n for n, _, _ in planes])
    sizes = [len(p) for _, _, p in planes]
    print(f"  {len(planes)} planes fitted\n")

    rows = []
    for i in range(len(N)):
        for j in range(i + 1, len(N)):
            ang = float(np.degrees(np.arccos(np.clip(abs(N[i] @ N[j]), 0, 1))))
            rel = ("perpendicular" if abs(ang - 90) < PERP_TOL else
                   "parallel" if ang < PARA_TOL else "oblique")
            rows.append(dict(plane_a=i, plane_b=j, pts_a=sizes[i], pts_b=sizes[j],
                             angle_deg=round(ang, 1), relation=rel))
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / f"{tag}_plane_angles.csv", index=False)

    perp = df[df.relation == "perpendicular"]
    para = df[df.relation == "parallel"]
    print(f"  perpendicular pairs: {len(perp)}  -> corner angles "
          f"{perp.angle_deg.min():.1f}-{perp.angle_deg.max():.1f} deg, "
          f"mean {perp.angle_deg.mean():.1f}")
    print(f"  parallel pairs:      {len(para)}  -> opposite walls agree to "
          f"{para.angle_deg.max():.1f} deg")

    verdict_rect = len(perp) >= 3 and abs(perp.angle_deg.mean() - 90) < 8
    print(f"\n  VERDICT: the plan is "
          f"{'substantially RECTANGULAR' if verdict_rect else 'NOT clearly rectangular'}")

    # compare against the EXIF mode spacing
    ori_path = C.TABLES / "orientation_from_metadata.csv"
    if ori_path.exists():
        ori = pd.read_csv(ori_path)
        row = ori[ori.house == a.house]
        if len(row):
            import ast
            modes = ast.literal_eval(row.iloc[0]["modes"])
            resid = float(row.iloc[0]["residual_deg"])
            print("\n  EXIF wall-azimuth modes (weight-ordered):")
            for az, w, n, sd in modes:
                print(f"    {az:6.1f} deg   weight {w:5.1%}  n={n:2d}  spread +/-{sd:.1f}")
            print(f"  weighted residual against a rectangular fit: {resid:.1f} deg")
            if verdict_rect and resid > 8:
                print("\n  => The reconstruction says the plan IS rectangular, so that")
                print(f"     {resid:.1f} deg residual is not geometry. It is compass error plus")
                print("     off-square shooting. Treat the EXIF-only azimuths as carrying")
                print(f"     a bias of order {resid:.0f} deg until georegistration pins them down.")
                print("\n     Caveat: plane fitting on a sparse, video-only model carries a")
                print(f"     few degrees of its own noise -- corners measure "
                      f"{perp.angle_deg.mean():.0f} +/- {perp.angle_deg.std():.0f} deg, not exactly 90.")
                print("     Read it as 'rectangular within a few degrees', which is still")
                print(f"     enough to rule out a {resid:.0f} deg geometric explanation.")
    print(f"\n-> {(C.TABLES / f'{tag}_plane_angles.csv').relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
