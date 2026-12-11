"""Step 0b -- per-image content features used by the filter cascade.

The decisive filter in this project separates building-scale frames (useful for
geometry) from close-up inspection detail (useful to the home inspector, noise
to a reconstruction). These features are the evidence for that call; the rules
that act on them live in s02_filter.py so thresholds stay auditable.
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
import pandas as pd

import config as C
from exif_utils import upright

WORK_W = 900          # analysis resolution; features are scale-normalised


def _sky_mask(bgr: np.ndarray) -> np.ndarray:
    """Sky pixels connected to the top edge.

    Handles both conditions in this corpus: November overcast (bright, almost
    unsaturated) and August blue sky.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(float), hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    overcast = (v > 0.55) & (s < 0.28)
    blue = (h > 90) & (h < 135) & (s > 0.18) & (v > 0.35)
    cand = (overcast | blue).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    # keep only components touching the top edge -- excludes bright concrete,
    # white garage doors and pale siding, which otherwise read as sky
    n, lab = cv2.connectedComponents(cand)
    keep = np.zeros_like(cand)
    top = lab[: max(2, lab.shape[0] // 50), :]
    for cid in np.unique(top):
        if cid != 0:
            keep |= (lab == cid).astype(np.uint8)
    return keep.astype(bool)


def _line_stats(gray: np.ndarray) -> dict:
    """Long straight edges: how many, how long, how varied in direction.

    A building seen at range gives long edges at several angles (roof, eaves,
    corners). Lap siding at 1 m gives long edges at a single angle.
    """
    diag = float(np.hypot(*gray.shape))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80,
                            minLineLength=int(0.18 * diag), maxLineGap=12)
    if lines is None:
        return dict(n_long_lines=0, longest_line_frac=0.0, line_angle_spread=0.0,
                    line_angle_modes=0)
    seg = lines[:, 0, :]
    lengths = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    angles = np.degrees(np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0])) % 180.0
    long_m = lengths > 0.25 * diag
    hist = np.histogram(angles[long_m], bins=12, range=(0, 180))[0] if long_m.any() else np.zeros(12)
    return dict(
        n_long_lines=int(long_m.sum()),
        longest_line_frac=float(lengths.max() / diag),
        line_angle_spread=float(np.std(angles[long_m])) if long_m.sum() > 1 else 0.0,
        line_angle_modes=int((hist >= max(1, 0.15 * hist.sum() if hist.sum() else 1)).sum()),
    )


def _region_diversity(bgr: np.ndarray, k: int = 5) -> float:
    """Entropy of k-means colour clusters.

    A facade shot contains sky + roof + wall + ground. A siding close-up is one
    material filling the frame, so its cluster mass concentrates.
    """
    small = cv2.resize(bgr, (80, 60)).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, _ = cv2.kmeans(small, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    p = np.bincount(labels.ravel(), minlength=k) / labels.size
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(k))


def features(path) -> dict:
    img = np.array(upright(path).convert("RGB"))[:, :, ::-1]      # -> BGR
    h0, w0 = img.shape[:2]
    scale = WORK_W / max(h0, w0)
    bgr = cv2.resize(img, (int(w0 * scale), int(h0 * scale)))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    sky = _sky_mask(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60))

    out = dict(
        path=str(path),
        name=path.name,
        lap_var=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        brightness=float(gray.mean() / 255.0),
        contrast=float(gray.std() / 255.0),
        sky_frac=float(sky.mean()),
        sky_top_frac=float(sky[: H // 4].mean()),
        green_frac=float(green.mean()),
        green_bottom_frac=float(green[H // 2:].mean()),
        region_diversity=_region_diversity(bgr),
    )
    out.update(_line_stats(gray))
    return out


def main() -> int:
    meta = pd.read_csv(C.METADATA)
    rows = []
    for i, p in enumerate(meta["path"], 1):
        from pathlib import Path
        rows.append(features(Path(p)))
        if i % 10 == 0 or i == len(meta):
            print(f"  {i}/{len(meta)}")
    df = pd.DataFrame(rows)
    out = C.DATA / "image_features.csv"
    df.to_csv(out, index=False)
    print(f"\n-> {out.relative_to(C.ROOT)}")
    print(df.describe().T[["mean", "min", "50%", "max"]].to_string(float_format=lambda v: f"{v:8.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
