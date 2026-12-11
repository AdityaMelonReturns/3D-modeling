"""Step 1e -- render the reconstruction so it can be looked at without a 3D viewer.

Produces a PNG of the sparse point cloud and camera trajectory, and exports a
PLY that opens in MeshLab, CloudCompare or the Windows 3D Viewer.

Usage:  python s22_model_figures.py "House 1" [--model <dir>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from s21_from_colmap import read_images_txt, read_points3d_txt


def write_ply(path: Path, pts: np.ndarray, colors: np.ndarray | None = None):
    n = len(pts)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            x, y, z = pts[i]
            if colors is None:
                f.write(f"{x:.4f} {y:.4f} {z:.4f}\n")
            else:
                r, g, b = colors[i]
                f.write(f"{x:.4f} {y:.4f} {z:.4f} {int(r)} {int(g)} {int(b)}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    tag = a.house.replace(" ", "")
    base = C.MODELS / tag / "colmap"
    model = Path(a.model) if a.model else base / "sparse_txt"
    if not (model / "images.txt").exists():
        cand = sorted(base.glob("sparse/*/images.txt"))
        if not cand:
            raise SystemExit(f"no model at {model}")
        model = cand[-1].parent
        print(f"  using {model}")

    imgs = read_images_txt(model / "images.txt")
    pts = read_points3d_txt(model / "points3D.txt")
    P = pts[:, :3]
    cams = imgs[["cx", "cy", "cz"]].values

    # COLMAP's arbitrary frame has no scale or orientation until georegistered;
    # centre and robustly scale it so the figure is at least readable
    centre = np.median(P, axis=0)
    P = P - centre
    cams = cams - centre
    s = np.percentile(np.linalg.norm(P, axis=1), 90)
    keep = np.linalg.norm(P, axis=1) < s * 1.6
    P, err = P[keep], pts[keep, 3]

    out = base / "sparse_points.ply"
    col = plt.get_cmap("viridis")(1 - np.clip(err / 2.0, 0, 1))[:, :3] * 255
    write_ply(out, P, col)

    fig = plt.figure(figsize=(15, 5.4))
    views = [(22, -60, "perspective"), (89, -90, "plan (from above)"), (2, -90, "elevation")]
    for i, (el, az, name) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=1.2, c=err, cmap="viridis_r",
                   vmin=0, vmax=1.5, alpha=0.6)
        ax.plot(cams[:, 0], cams[:, 1], cams[:, 2], "-", color="#dd6b20", lw=1.4,
                alpha=0.9)
        ax.scatter(cams[:, 0], cams[:, 1], cams[:, 2], s=14, c="#dd6b20",
                   depthshade=False, label="camera path")
        ax.view_init(elev=el, azim=az)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        if i == 1:
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{a.house}: COLMAP sparse reconstruction — "
                 f"{len(imgs)} registered images, {len(pts)} points\n"
                 "colour = reprojection error (darker is better); orange = camera path",
                 fontsize=10)
    fig.tight_layout()
    p = C.FIGS / f"{tag}_reconstruction.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)

    print(f"  {len(imgs)} images, {len(pts)} points, "
          f"mean reproj {pts[:, 3].mean():.2f} px")
    print(f"-> {p.relative_to(C.ROOT)}")
    print(f"-> {out.relative_to(C.ROOT)}  (open in MeshLab / CloudCompare / 3D Viewer)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
