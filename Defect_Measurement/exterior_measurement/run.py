"""Exterior measurement with natural-object rulers - one command reproduces every number.

    python run.py            # measure all 100 houses from cached SAM3 masks, write results/ and REPORT.md
    python run.py --report   # only rebuild REPORT.md from results/measurements.csv

Needs masks/ from segment_sam3.py (run once on a GPU pod).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from extmeasure import house as H  # noqa: E402
from extmeasure.geometry import StreetCamera  # noqa: E402
from extmeasure.library import RULERS, STANDARD_COMPONENTS, STORY_RIDGE_RANGES_M  # noqa: E402
from extmeasure.masks import ImageMasks  # noqa: E402

DATA = os.path.join(HERE, "data")
MASKS = os.path.join(HERE, "masks")
RES = os.path.join(HERE, "results")
OV = os.path.join(RES, "overlays")
SOURCES = {"mly": ("mly_view", "street view (Mapillary)"), "asr": ("assessor_photo_0", "assessor photo")}


def measure_house(pid):
    rec = {"pid": pid}
    hdir = os.path.join(DATA, "houses", pid)
    cam = StreetCamera(json.load(open(os.path.join(hdir, "camera.json"))))
    for src, (img_name, _) in SOURCES.items():
        mbase = os.path.join(MASKS, pid, img_name)
        ipath = os.path.join(hdir, img_name + ".jpg")
        if not (os.path.exists(ipath) and ImageMasks.exists(mbase)):
            rec[src] = {"status": "no image or no SAM3 masks"}
            continue
        im = ImageMasks(mbase)
        img = np.array(Image.open(ipath).convert("RGB"))
        gray = np.array(Image.open(ipath).convert("L"))
        prefer = [x for x in range(0, im.w, 16) if cam.hits(float(x))] if src == "mly" else None
        r, ctx = H.measure_ruler(im, gray, prefer)
        res = {"ruler": r}
        lines = [f"{pid} {src}  R: ridge {r.get('ridge_m')} m  eave {r.get('eave_m')} m  ({r.get('status')})"]
        if src == "mly":
            st = ctx["st"] if ctx else None
            g = H.measure_geometry(im, cam, st)
            res["geometry"] = g
            res["components_geometry"] = H.components_geometry(im, cam) if g.get("status") == "ok" else {}
            lines.append(f"G: ridge {g.get('ridge_m')} m  eave {g.get('eave_m')} m  width {g.get('front_width_m')} m")
        if ctx:
            lines.append("rulers: " + ", ".join(x["name"] for x in ctx.get("rulers", [])) if ctx.get("rulers") else "rulers: none usable")
        os.makedirs(OV, exist_ok=True)
        H.overlay(img, ctx, lines, os.path.join(OV, f"{pid}_{src}.jpg"))
        rec[src] = res
    return rec


def flatten(rec):
    row = {"pid": rec["pid"]}
    for src in SOURCES:
        s = rec.get(src, {})
        r = s.get("ruler", {})
        row[f"{src}_R_status"] = r.get("status", s.get("status"))
        for k in ("ridge_m", "eave_m", "front_width_m", "stories", "ground_from"):
            row[f"{src}_R_{k}"] = r.get(k)
        sc = r.get("scale") or {}
        row[f"{src}_R_rulers"] = "+".join(sc.get("names", []))
        row[f"{src}_R_unc_pct"] = sc.get("uncertainty_pct")
        row[f"{src}_R_agree"] = sc.get("agree")
        for name, v in (r.get("visible_rulers") or {}).items():
            row[f"{src}_vis_{name}"] = v["visible"]
            row[f"{src}_big_{name}"] = v["big_enough"]
        for u in r.get("rulers", []):
            row[f"{src}_use_{u['name']}"] = True
        comp = r.get("components", {})
        if src == "mly" and s.get("geometry", {}).get("status") == "ok":
            g = s["geometry"]
            for k in ("ridge_m", "eave_m", "front_width_m", "footprint_visible_width_m", "house_in_view", "stories", "ground_from", "cam_h_est_m"):
                row[f"mly_G_{k}"] = g.get(k)
            comp = s.get("components_geometry") or comp
            row["mly_comp_from"] = "geometry"
        for key in ("front_door", "garage_door", "window"):
            items = comp.get(key, [])
            if items:
                best = max(items, key=lambda i: i["score"]) if key != "window" else None
                if best:
                    row[f"{src}_{key}_w_cm"], row[f"{src}_{key}_h_cm"] = best["width_cm"], best["height_cm"]
                else:
                    row[f"{src}_window_w_cm"] = float(np.median([i["width_cm"] for i in items]))
                    row[f"{src}_window_h_cm"] = float(np.median([i["height_cm"] for i in items]))
                    row[f"{src}_window_n"] = len(items)
    return row


def calibrate_ruler_ridge(df):
    """A ruler sits on the front wall; the ridge is further back, so it looks
    smaller and the ruler method reads ridges low (the baseline's bias). On the
    street view each house has BOTH the ruler and the geometry ridge, so the
    typical shortfall k = median(geometry / ruler) is learned there - from
    camera geometry, never from LiDAR - and applied to the ruler ridge on both
    images (column *_R_ridge_cal_m). k is written to results/calibration.json."""
    g = pd.to_numeric(df.get("mly_G_ridge_m"), errors="coerce")
    r = pd.to_numeric(df.get("mly_R_ridge_m"), errors="coerce")
    ok = g.notna() & r.notna() & (r > 0)
    k = float((g[ok] / r[ok]).median()) if ok.sum() >= 10 else None
    json.dump({"ridge_k": k, "n_houses": int(ok.sum()),
               "meaning": "ruler ridge x k = calibrated ridge; learned from street-view geometry, not LiDAR"},
              open(os.path.join(RES, "calibration.json"), "w"), indent=1)
    for src in SOURCES:
        c = f"{src}_R_ridge_m"
        if k and c in df:
            df[f"{src}_R_ridge_cal_m"] = (pd.to_numeric(df[c], errors="coerce") * k).round(2)
            df[f"{src}_R_stories_cal"] = [H.stories_from(rr, ee) if pd.notna(rr) else None
                                          for rr, ee in zip(df[f"{src}_R_ridge_cal_m"], pd.to_numeric(df.get(f"{src}_R_eave_m"), errors="coerce"))]
    return df


# ------------------------------------------------------------------ report ---
def _err(est, truth):
    v = pd.concat([pd.to_numeric(est, errors="coerce"), pd.to_numeric(truth, errors="coerce")], axis=1).dropna()
    if len(v) < 3:
        return None
    e = v.iloc[:, 0] - v.iloc[:, 1]
    pe = e.abs() / v.iloc[:, 1] * 100
    return dict(n=len(v), med_abs_m=e.abs().median(), med_pct=pe.median(), p90_pct=pe.quantile(0.9),
                signed_m=e.median(), rho=v.iloc[:, 0].corr(v.iloc[:, 1], method="spearman"))


def _row(name, est, truth):
    r = _err(est, truth)
    if r is None:
        return f"| {name} | 0 | - | - | - | - | - |"
    return (f"| {name} | {r['n']} | {r['med_abs_m']:.2f} | {r['med_pct']:.0f}% | {r['p90_pct']:.0f}% | "
            f"{r['signed_m']:+.2f} | {r['rho']:+.2f} |")


def lidar_suspicious(D):
    """LiDAR ridge far outside what the assessor story count allows -> a tree or
    a neighbour's roof inside the footprint (e.g. 12.7 m on a 1-story house)."""
    lo = D["stories_n"].map(lambda s: STORY_RIDGE_RANGES_M.get(s, (4.0, 10.0))[0])
    hi = D["stories_n"].map(lambda s: STORY_RIDGE_RANGES_M.get(s, (4.0, 10.0))[1])
    return (D.lidar_ridge_m > hi + 2.5) | (D.lidar_ridge_m < lo - 1.5)


def report(M):
    L = pd.read_csv(os.path.join(DATA, "labels.csv"), dtype={"pid": str})
    T = pd.read_csv(os.path.join(DATA, "lidar_truth.csv"), dtype={"pid": str})
    B = pd.read_csv(os.path.join(DATA, "measurements.csv"), dtype={"pid": str})
    D = L.merge(T, on="pid", how="left").merge(M, on="pid", how="left").merge(
        B[["pid", "A_cam_m", "B_mly_door_m", "B_asr_door_m"]], on="pid", how="left")
    D["stories_n"] = pd.to_numeric(D.stories, errors="coerce")
    D["lidar_suspicious"] = lidar_suspicious(D)
    clean = D[~D.lidar_suspicious]
    n = len(D)
    out = ["# Exterior measurement with natural-object rulers - report", "",
           f"100 Spokane houses, two images each. Truth: LiDAR 2022 ridge/eave (`data/lidar_truth.csv`), assessor stories and "
           f"footprint (`data/labels.csv`). Reproduce every number: `python run.py` (SAM3 masks: `segment_sam3.py`, once, on a GPU).", "",
           f"**LiDAR caveat:** {int(D.lidar_suspicious.sum())} houses have a LiDAR ridge far outside what their story count allows "
           f"(a tree or neighbour inside the footprint). Errors are shown on all houses and without those.", ""]
    for src, (_, title) in SOURCES.items():
        out += [f"## {title}", ""]
        # ruler set
        out += ["### Ruler set", "", "| Object | Size used | Visible on (houses) | Big enough on | Usable as ruler on | Source |",
                "|---|---|---|---|---|---|"]
        for name, spec in RULERS.items():
            vis = int(D.get(f"{src}_vis_{name}", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
            big = int(D.get(f"{src}_big_{name}", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
            use = int(D.get(f"{src}_use_{name}", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
            out.append(f"| {name} | {spec['dim']} {spec['size_cm']:.1f} cm (+-{spec['tolerance_pct']}%) | {vis} | {big} | {use} | "
                       f"{spec['source'].split(' - ')[0][:90]} |")
        out.append("")
        # coverage
        cov = {"ridge height (ruler)": f"{src}_R_ridge_m", "eave height (ruler)": f"{src}_R_eave_m",
               "front width (ruler)": f"{src}_R_front_width_m", "front door size": f"{src}_front_door_h_cm",
               "garage door size": f"{src}_garage_door_h_cm", "window size": f"{src}_window_h_cm"}
        if src == "mly":
            cov = {"ridge height (geometry)": "mly_G_ridge_m", "eave height (geometry)": "mly_G_eave_m",
                   "front width (geometry)": "mly_G_front_width_m", **cov}
        out += ["### Coverage (houses with a number, of 100)", "", "| Measurement | Houses |", "|---|---|"]
        out += [f"| {k} | {int(pd.to_numeric(D.get(c), errors='coerce').notna().sum()) if c in D else 0} |" for k, c in cov.items()]
        out.append("")
        # height accuracy
        out += ["### Height accuracy vs LiDAR ridge", "",
                "| Method | n | median abs error m | median abs error % | 90th pct error % | median signed m | Spearman |",
                "|---|---|---|---|---|---|---|"]
        methods = [(f"ruler, raw (this work)", f"{src}_R_ridge_m"),
                   (f"ruler, set-back corrected (this work)", f"{src}_R_ridge_cal_m")]
        if src == "mly":
            methods = [("geometry (this work)", "mly_G_ridge_m")] + methods + [("baseline A_cam", "A_cam_m"),
                                                                               ("baseline door ruler", "B_mly_door_m")]
        else:
            methods += [("baseline door ruler", "B_asr_door_m")]
        for label, c in methods:
            if c in D:
                out.append(_row(label, D[c], D.lidar_ridge_m))
                out.append(_row(label + ", LiDAR-plausible houses", clean[c], clean.lidar_ridge_m))
        out.append("")
        ecol = "mly_G_eave_m" if src == "mly" else f"{src}_R_eave_m"
        if ecol in D:
            out += ["Eave height vs LiDAR eave (LiDAR eave is rough):", "",
                    "| Method | n | median abs error m | median abs error % | 90th pct error % | median signed m | Spearman |",
                    "|---|---|---|---|---|---|---|", _row(ecol, D[ecol], D.lidar_eave_m), ""]
        # stories
        scol = "mly_G_stories" if src == "mly" and "mly_G_stories" in D else (
            f"{src}_R_stories_cal" if f"{src}_R_stories_cal" in D else f"{src}_R_stories")
        if scol in D:
            S = D[D.stratum != "split"][[scol, "stories_n"]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(S):
                acc = (S[scol] == S.stories_n).mean() * 100
                ct = pd.crosstab(S.stories_n, S[scol])
                out += [f"### Stories vs assessor (1 / 1.5 / 2 story houses; split level excluded)", "",
                        f"Correct: **{acc:.0f}%** of {len(S)} houses (from `{scol}`; thresholds from the README's ridge "
                        f"ranges, not fitted). Rows = assessor, columns = measured:", "",
                        "| assessor \\ measured | " + " | ".join(str(c) for c in ct.columns) + " |",
                        "|---|" + "---|" * len(ct.columns)]
                out += [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(ct.index, ct.values)]
                out.append("")
        # width
        wcol = "mly_G_front_width_m" if src == "mly" else f"{src}_R_front_width_m"
        if wcol in D:
            out += ["### Front width", "", "| Compared with | n | median abs error m | median abs error % | 90th pct % | median signed m | Spearman |",
                    "|---|---|---|---|---|---|---|"]
            if src == "mly" and "mly_G_footprint_visible_width_m" in D:
                inv = D["mly_G_house_in_view"].astype(str).str.lower() == "true"
                out.append(_row(f"footprint corner-to-corner width (house fully in view: {int(inv.sum())} houses)",
                                D.loc[inv, wcol], D.loc[inv, "mly_G_footprint_visible_width_m"]))
                out.append(f"| ({int((~inv).sum())} houses are wider than the photo - cut at an image edge - not scored) | | | | | | |")
            out.append(_row("footprint long side", D[wcol], D.footprint_long_m))
            out.append(_row("footprint short side", D[wcol], D.footprint_short_m))
            out.append("")
        # components
        out += ["### Component sizes (median, IQR) vs standard", "",
                "| Component | n | width cm | height cm | standard |", "|---|---|---|---|---|"]
        std = {"front_door": "91 x 203 cm (36 x 80 in)", "garage_door": "244/274 or 488 wide x 213 cm high", "window": "no standard"}
        for key in ("front_door", "garage_door", "window"):
            w = pd.to_numeric(D.get(f"{src}_{key}_w_cm"), errors="coerce").dropna() if f"{src}_{key}_w_cm" in D else pd.Series(dtype=float)
            h = pd.to_numeric(D.get(f"{src}_{key}_h_cm"), errors="coerce").dropna() if f"{src}_{key}_h_cm" in D else pd.Series(dtype=float)
            if len(h):
                out.append(f"| {key} | {len(h)} | {w.median():.0f} ({w.quantile(.25):.0f}-{w.quantile(.75):.0f}) | "
                           f"{h.median():.0f} ({h.quantile(.25):.0f}-{h.quantile(.75):.0f}) | {std[key]} |")
        if src == "mly":
            out.append("\nStreet view component sizes come from camera geometry (independent of the rulers).")
        else:
            out.append("\nA ruler object is sized with the OTHER rulers only (leave-one-out), never with itself.")
        out.append("")
        # worst 10
        main = "mly_G_ridge_m" if src == "mly" else (f"{src}_R_ridge_cal_m" if f"{src}_R_ridge_cal_m" in D else f"{src}_R_ridge_m")
        if main in D:
            W = D[["pid", main, "lidar_ridge_m", "stories", "lidar_suspicious", f"{src}_R_rulers", f"{src}_R_status"] +
                  ([c for c in ["mly_G_ground_from"] if c in D] if src == "mly" else [f"{src}_R_ground_from"])].copy()
            W["err_pct"] = (pd.to_numeric(W[main], errors="coerce") - W.lidar_ridge_m) / W.lidar_ridge_m * 100
            W = W.dropna(subset=["err_pct"]).reindex(W.err_pct.abs().sort_values(ascending=False).index).head(10)
            out += ["### 10 worst houses", "", "| House | Measured m | LiDAR m | Error | Why | Overlay |", "|---|---|---|---|---|---|"]
            for _, w in W.iterrows():
                out.append(f"| {w.pid} | {w[main]} | {w.lidar_ridge_m} | {w.err_pct:+.0f}% | {why(w, src)} | "
                           f"[image](results/overlays/{w.pid}_{src}.jpg) |")
            out.append("")
    open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out[:12]))


def why(w, src):
    if w.lidar_suspicious:
        return f"LiDAR ridge implausible for a {w.stories}-story house (tree or neighbour in the footprint)"
    gf = w.get("mly_G_ground_from") if src == "mly" else w.get(f"{src}_R_ground_from")
    if isinstance(gf, str) and "assumed" in gf:
        return "wall base hidden (cars / bushes) - camera height assumed"
    if not isinstance(w.get(f"{src}_R_rulers"), str) or not w.get(f"{src}_R_rulers"):
        return "no usable ruler object"
    return "under-read: ridge hidden or set far back" if w.err_pct < 0 else "over-read: outline includes trees / neighbour"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if not a.report:
        pids = sorted(os.listdir(os.path.join(DATA, "houses")))
        pids = pids[:a.limit] if a.limit else pids
        rows, per = [], {}
        for i, pid in enumerate(pids):
            rec = measure_house(pid)
            per[pid] = rec
            rows.append(flatten(rec))
            print(f"{i + 1}/{len(pids)} {pid}", flush=True)
        json.dump(per, open(os.path.join(RES, "per_house.json"), "w"), indent=1, default=float)
        df = calibrate_ruler_ridge(pd.DataFrame(rows))
        df.to_csv(os.path.join(RES, "measurements.csv"), index=False)
    report(pd.read_csv(os.path.join(RES, "measurements.csv"), dtype={"pid": str}))


if __name__ == "__main__":
    main()
