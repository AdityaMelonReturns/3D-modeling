"""Step 1d -- turn a COLMAP sparse model into measured geometry.

Reads the text-format sparse reconstruction, puts it into a real-world frame,
extracts planar surfaces, and compares the wall azimuths against the EXIF-only
estimates from s20_orientation.py. That comparison is the cross-tool variation
the brief asks for -- two fully independent methods, so their disagreement
bounds the error on every irradiance number downstream.

Georegistration is done here rather than relying on `colmap model_aligner`,
whose flags move between versions: camera centres are matched to the GPS priors
by image name and a similarity transform (Umeyama, with RANSAC) is solved for
scale, rotation and translation. That fixes metric scale and true north in one
step.

Usage:  python s21_from_colmap.py "House 1" [--model models/House1/colmap/sparse_txt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from geo import angular_difference, normal_to_azimuth_tilt


# ----------------------------------------------------------------- COLMAP IO
def read_images_txt(path: Path) -> pd.DataFrame:
    """Camera poses. COLMAP stores world->camera; we want the camera centre."""
    rows = []
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
    for i in range(0, len(lines), 2):                 # every second line is points
        p = lines[i].split()
        if len(p) < 10:
            continue
        qw, qx, qy, qz = map(float, p[1:5])
        tx, ty, tz = map(float, p[5:8])
        R = quat_to_R(qw, qx, qy, qz)
        centre = -R.T @ np.array([tx, ty, tz])
        rows.append(dict(image_id=int(p[0]), camera_id=int(p[8]), name=p[9],
                         cx=centre[0], cy=centre[1], cz=centre[2],
                         qw=qw, qx=qx, qy=qy, qz=qz))
    return pd.DataFrame(rows)


def read_points3d_txt(path: Path) -> np.ndarray:
    pts = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) >= 8:
            pts.append([float(p[1]), float(p[2]), float(p[3]),
                        float(p[7])])                 # x y z reproj_error
    return np.array(pts) if pts else np.zeros((0, 4))


def quat_to_R(qw, qx, qy, qz) -> np.ndarray:
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


# -------------------------------------------------------------- registration
def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity transform src -> dst: returns (scale, R, t)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = D.T @ S / len(src)
    U, d, Vt = np.linalg.svd(cov)
    S_fix = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S_fix[2, 2] = -1
    R = U @ S_fix @ Vt
    scale = float((d * np.diag(S_fix)).sum() / max(S.var(0).sum(), 1e-12))
    t = mu_d - scale * R @ mu_s
    return scale, R, t


def robust_align(src, dst, iters=400, thresh=4.0, seed=0):
    """RANSAC similarity fit. GPS is good to ~4-5 m, so outliers are expected."""
    rng = np.random.default_rng(seed)
    n = len(src)
    if n < 3:
        raise SystemExit(f"only {n} geo-priors matched a registered image -- cannot align")
    best_inl, best = None, None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm((s * (R @ src.T).T + t) - dst, axis=1)
        inl = err < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl, best = inl, (s, R, t)
    if best_inl.sum() >= 3:
        best = umeyama(src[best_inl], dst[best_inl])
    s, R, t = best
    resid = np.linalg.norm((s * (R @ src.T).T + t) - dst, axis=1)
    return s, R, t, best_inl, resid


# ------------------------------------------------------------- plane fitting
def fit_planes(pts: np.ndarray, min_pts=120, iters=600, thresh=0.12,
               max_planes=12, seed=0):
    """Sequential RANSAC plane extraction. Returns list of (normal, d, inlier_pts)."""
    rng = np.random.default_rng(seed)
    remaining = pts.copy()
    out = []
    for _ in range(max_planes):
        if len(remaining) < min_pts:
            break
        best_inl, best_plane = None, None
        for _ in range(iters):
            idx = rng.choice(len(remaining), 3, replace=False)
            a, b, c = remaining[idx]
            nrm = np.cross(b - a, c - a)
            ln = np.linalg.norm(nrm)
            if ln < 1e-9:
                continue
            nrm = nrm / ln
            d = -nrm @ a
            inl = np.abs(remaining @ nrm + d) < thresh
            if best_inl is None or inl.sum() > best_inl.sum():
                best_inl, best_plane = inl, (nrm, d)
        if best_inl is None or best_inl.sum() < min_pts:
            break
        # refit on inliers via PCA for a cleaner normal
        P = remaining[best_inl]
        c = P.mean(0)
        nrm = np.linalg.svd(P - c)[2][-1]
        out.append((nrm, float(-nrm @ c), P))
        remaining = remaining[~best_inl]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default="House 1")
    ap.add_argument("--model", default=None, help="folder with cameras/images/points3D .txt")
    a = ap.parse_args()
    tag = a.house.replace(" ", "")
    model = Path(a.model) if a.model else (C.MODELS / tag / "colmap" / "sparse_txt")
    if not (model / "images.txt").exists():
        raise SystemExit(f"no COLMAP text model at {model}")

    print(f"=== {a.house}: measured geometry from COLMAP ===")
    imgs = read_images_txt(model / "images.txt")
    pts = read_points3d_txt(model / "points3D.txt")
    print(f"  registered images: {len(imgs)}")
    print(f"  sparse points: {len(pts)}  mean reproj error "
          f"{pts[:, 3].mean():.2f} px" if len(pts) else "  no points")

    # --- georegister against the EXIF GPS priors
    prior_path = C.SFM / tag / f"{tag}_S1" / "geo_priors.txt"
    if not prior_path.exists():
        cands = list((C.SFM / tag).glob("*/geo_priors.txt"))
        prior_path = cands[0] if cands else None
    if prior_path is None:
        raise SystemExit("no geo_priors.txt found")

    pri = {}
    for line in prior_path.read_text().splitlines():
        p = line.split()
        if len(p) == 4:
            pri[p[0]] = np.array([float(p[1]), float(p[2]), float(p[3])])

    m = imgs[imgs["name"].isin(pri)]
    print(f"  geo-priors matched to registered images: {len(m)} of {len(pri)}")
    src = m[["cx", "cy", "cz"]].values
    dst = np.array([pri[n] for n in m["name"]])
    scale, R, t, inl, resid = robust_align(src, dst)
    print(f"  similarity fit: scale {scale:.4f}, inliers {inl.sum()}/{len(src)}, "
          f"residual median {np.median(resid[inl]):.2f} m (GPS itself is +/-4-5 m)")

    P = pts[:, :3] if len(pts) else np.zeros((0, 3))
    P_enu = (scale * (R @ P.T).T + t) if len(P) else P
    cam_enu = scale * (R @ imgs[["cx", "cy", "cz"]].values.T).T + t

    # keep points near the cameras -- strips distant background reconstruction
    if len(P_enu):
        centre = np.median(cam_enu, axis=0)
        keep = np.linalg.norm(P_enu[:, :2] - centre[:2], axis=1) < 30.0
        P_enu = P_enu[keep]
    print(f"  points within 30 m of the camera cluster: {len(P_enu)}")

    out_dir = C.MODELS / tag / "colmap"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / "points_enu.xyz", P_enu, fmt="%.4f")
    pd.DataFrame({"name": imgs["name"], "east": cam_enu[:, 0],
                  "north": cam_enu[:, 1], "up": cam_enu[:, 2]}).to_csv(
        out_dir / "cameras_enu.csv", index=False)

    # --- planes, and the azimuths they imply
    planes = fit_planes(P_enu) if len(P_enu) > 400 else []
    rows = []
    for i, (nrm, d, pin) in enumerate(planes):
        if nrm[2] < 0:
            nrm = -nrm
        az, tilt = normal_to_azimuth_tilt(nrm)
        # a wall normal is horizontal; flip to the outward-facing side later
        kind = "roof/ground" if tilt < 55 else "wall"
        ext = pin.max(0) - pin.min(0)
        rows.append(dict(plane=i, kind=kind, n_points=len(pin),
                         azimuth_deg=round(float(az), 1), tilt_deg=round(float(tilt), 1),
                         extent_x=round(float(ext[0]), 1), extent_y=round(float(ext[1]), 1),
                         extent_z=round(float(ext[2]), 1),
                         z_min=round(float(pin[:, 2].min()), 2),
                         z_max=round(float(pin[:, 2].max()), 2)))
    pl = pd.DataFrame(rows)
    if len(pl):
        pl.to_csv(C.TABLES / f"{tag}_colmap_planes.csv", index=False)
        print(f"\n  planes found: {len(pl)}")
        print(pl.to_string(index=False))

    # --- the variation table: COLMAP planes vs EXIF-only azimuths
    ori_path = C.TABLES / "orientation_from_metadata.csv"
    if ori_path.exists() and len(pl):
        ori = pd.read_csv(ori_path)
        row = ori[ori["house"] == a.house]
        if len(row):
            faces = json.loads(row.iloc[0]["faces_deg"].replace("'", '"'))
            walls = pl[pl["kind"] == "wall"]
            cmp_rows = []
            for _, w in walls.iterrows():
                # a wall plane's normal is ambiguous by 180 deg; compare both
                cands = [w.azimuth_deg, (w.azimuth_deg + 180) % 360]
                best_f, best_d = None, 999
                for f in faces:
                    for cnd in cands:
                        dd = abs(angular_difference(cnd, f))
                        if dd < best_d:
                            best_d, best_f = dd, f
                cmp_rows.append(dict(colmap_plane=int(w.plane), n_points=int(w.n_points),
                                     colmap_azimuth=w.azimuth_deg,
                                     nearest_exif_face=best_f,
                                     disagreement_deg=round(best_d, 1)))
            cmp = pd.DataFrame(cmp_rows).sort_values("n_points", ascending=False)
            cmp.to_csv(C.TABLES / f"{tag}_variation_table.csv", index=False)
            print("\n  === VARIATION TABLE: photogrammetry vs EXIF-only ===")
            print(cmp.to_string(index=False))
            if len(cmp):
                print(f"\n  median disagreement {cmp.disagreement_deg.median():.1f} deg, "
                      f"worst {cmp.disagreement_deg.max():.1f} deg")
                print("  This is the error bar on every azimuth in the irradiance model.")

    print(f"\n-> {out_dir.relative_to(C.ROOT)}/points_enu.xyz, cameras_enu.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
