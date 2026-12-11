"""Step 0d -- the filter cascade, and the go/no-go gate.

Nothing is deleted. Every image gets a verdict and a reason, written to
results/tables/filter_report.csv, so any rejection can be reviewed and undone.

Cascade order matters: cheap deterministic rules first (duplicates, position,
blur), then the learned building-scale classifier, then per-house grouping into
camera intrinsic groups and separate structures.
"""
from __future__ import annotations

import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from geo import enu

SCALE_FEATURES = ["clip_building", "sky_top_frac", "green_frac", "contrast",
                  "region_diversity", "line_angle_spread"]


def load() -> pd.DataFrame:
    df = pd.read_csv(C.METADATA)
    for extra in ("image_features.csv", "clip_scores.csv"):
        p = C.DATA / extra
        if not p.exists():
            raise SystemExit(f"missing {p.name} -- run s01_features.py and s01b_clip_classify.py first")
        df = df.merge(pd.read_csv(p).drop(columns=["path"], errors="ignore"), on="name")
    gt = C.DATA / "ground_truth_labels.csv"
    if gt.exists():
        df = df.merge(pd.read_csv(gt), on="name", how="left")
    return df


def _auc(pos, neg) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def _scores(y, p, thr=0.5) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return dict(accuracy=float((pred == y).mean()), auc=_auc(p[y == 1], p[y == 0]),
                recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp))


def fit_building_classifier(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Score every frame for "shows a building at usable scale".

    Two candidates are compared under leave-one-out cross-validation on the 76
    hand-labelled frames: CLIP's zero-shot score alone, and a logistic
    regression combining CLIP with the geometric features from s01_features.py.

    On this corpus the combined model is *worse* out-of-sample (AUC 0.931 vs
    0.966) -- the geometric features are weak here (best single-feature AUC
    0.68) and 76 samples is too few for the regression to learn around them.
    So the shipped filter uses CLIP alone. Both numbers are reported rather
    than the winner only, because "we tried the fancier model and it lost" is
    part of the result.
    """
    lab = df["label"].notna()
    y = (df.loc[lab, "label"] == "building").astype(int).values
    clip = df.loc[lab, "clip_building"].values

    X = df.loc[lab, SCALE_FEATURES].values
    loo = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        loo[te] = m.predict_proba(X[te])[:, 1]

    stats = {"n_labelled": int(lab.sum()),
             "clip_only": _scores(y, clip),
             "combined_loo": _scores(y, loo)}
    stats["chosen"] = "clip_only" if stats["clip_only"]["auc"] >= stats["combined_loo"]["auc"] else "combined_loo"
    return df["clip_building"].values, stats


def main() -> int:
    df = load()
    df["verdict"] = "keep"
    df["reason"] = ""

    def reject(mask, reason):
        newly = mask & (df["verdict"] == "keep")
        df.loc[newly, "verdict"] = "reject"
        df.loc[newly, "reason"] = reason
        return int(newly.sum())

    print("FILTER CASCADE\n" + "=" * 70)

    # 1 -- exact duplicates
    dup = df.duplicated(subset=["house", "md5"], keep="first")
    print(f"1. exact duplicates (md5)          rejected {reject(dup, 'exact duplicate'):3d}")

    # 2 -- spatial outliers, per house, robust centroid
    out_mask = pd.Series(False, index=df.index)
    for h, g in df.groupby("house"):
        lat0, lon0 = g["lat"].median(), g["lon"].median()
        e, n = enu(g["lat"], g["lon"], lat0, lon0)
        d = np.hypot(e, n)
        df.loc[g.index, "dist_from_centroid_m"] = d
        out_mask.loc[g.index] = d > C.OUTLIER_MAX_DIST_M
    print(f"2. spatial outliers (>{C.OUTLIER_MAX_DIST_M:.0f} m)       rejected {reject(out_mask, 'far from house centroid'):3d}")

    # 3 -- blur
    print(f"3. blur (lap var < {C.BLUR_MIN_VAR_LAPLACIAN:.0f})           "
          f"rejected {reject(df['lap_var'] < C.BLUR_MIN_VAR_LAPLACIAN, 'blurred'):3d}")

    # 4 -- building-scale classifier
    proba, stats = fit_building_classifier(df)
    df["p_building"] = proba
    print(f"4. not building-scale              rejected "
          f"{reject(df['p_building'] < 0.5, 'close-up detail / not building-scale'):3d}")
    print(f"\n   validated on {stats['n_labelled']} hand labels:")
    for key, name in [("clip_only", "CLIP zero-shot alone"), ("combined_loo", "CLIP + geometry (LOO)")]:
        s, mark = stats[key], "  <- used" if stats["chosen"] == key else ""
        print(f"     {name:24s} acc {s['accuracy']:.1%}  AUC {s['auc']:.3f}  "
              f"recall {s['recall']:.1%}  precision {s['precision']:.1%}{mark}")
    if stats["chosen"] == "clip_only":
        print("     -> adding geometric features hurt out-of-sample; shipped filter is CLIP alone")

    # 5 -- intrinsic groups and structure clusters, on survivors only
    df["camera_group"] = df["focal35_mm"].fillna(0).astype(int).astype(str) + "mm_" \
        + df["width_upright"].astype(str) + "x" + df["height_upright"].astype(str)
    df["structure"] = ""
    keep = df["verdict"] == "keep"
    for h, g in df[keep].groupby("house"):
        lat0, lon0 = g["lat"].median(), g["lon"].median()
        e, n = enu(g["lat"], g["lon"], lat0, lon0)
        xy = np.c_[e, n]
        if len(g) >= 4:
            from scipy.cluster.hierarchy import fcluster, linkage
            lab = fcluster(linkage(xy, "average"), t=18.0, criterion="distance")
        else:
            lab = np.ones(len(g), int)
        df.loc[g.index, "structure"] = [f"{h}_S{i}" for i in lab]

    print("\n" + "=" * 70 + "\nPER HOUSE\n")
    gate = []
    for h, g in df.groupby("house"):
        k = g[g["verdict"] == "keep"]
        groups = sorted(k["camera_group"].unique())
        structs = sorted(k["structure"].unique())
        span = 0.0
        if len(k) > 1:
            e, n = enu(k["lat"], k["lon"], k["lat"].median(), k["lon"].median())
            span = float(np.hypot(e.max() - e.min(), n.max() - n.min()))
        hdg = k["heading_deg"].dropna().values
        cover = int(np.unique((hdg // 45).astype(int)).size) if len(hdg) else 0
        verdict = ("GO" if len(k) >= 15 else "MARGINAL" if len(k) >= 6 else "NO-GO")
        gate.append(dict(house=h, total=len(g), kept=len(k), camera_groups=len(groups),
                         structures=len(structs), heading_octants=cover,
                         site_span_m=round(span, 1), gate=verdict))
        print(f"{h}: {len(g):2d} -> {len(k):2d} kept | intrinsics {groups} | "
              f"structures {len(structs)} | heading octants {cover}/8 | span {span:.0f} m | {verdict}")

    gate_df = pd.DataFrame(gate)
    gate_df.to_csv(C.TABLES / "go_nogo.csv", index=False)

    cols = ["house", "name", "verdict", "reason", "p_building", "clip_building", "label",
            "camera_group", "structure", "dist_from_centroid_m", "lat", "lon",
            "altitude_m", "heading_deg", "focal35_mm", "width_upright", "height_upright",
            "datetime_local", "path"]
    df[cols].to_csv(C.TABLES / "filter_report.csv", index=False)

    # materialise the kept sets with EXIF rotation baked in
    from exif_utils import upright
    n_written = 0
    for h, g in df[df["verdict"] == "keep"].groupby("house"):
        for struct, gs in g.groupby("structure"):
            d = C.SFM / h.replace(" ", "") / struct.replace(" ", "")
            d.mkdir(parents=True, exist_ok=True)
            for _, r in gs.iterrows():
                dst = d / r["name"].replace(" ", "_")
                if not dst.exists():
                    upright(__import__("pathlib").Path(r["path"])).convert("RGB").save(dst, quality=95)
                n_written += 1
    print(f"\nwrote {n_written} upright images to {C.SFM.relative_to(C.ROOT)}/")
    print(f"tables -> {(C.TABLES / 'filter_report.csv').relative_to(C.ROOT)}, "
          f"{(C.TABLES / 'go_nogo.csv').relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
