"""Measure one house in one image (step 3 of TASK.md).

Two methods, reported separately:
  R  natural-object ruler  - works on BOTH images (street view and assessor photo)
       px/cm from the combined rulers; heights = (ground row - eave/ridge row) / px/cm
  G  camera geometry       - street view only (camera.json + footprint), no ruler needed
       heights from each column's ray and its distance to the footprint
On the street view the final height is G where it is available (it knows the
distance to every wall), with R reported beside it as a check.

Rows used (per house column):
  ridge  = top of the roof/house outline
  eave   = lower edge of the roof outline (85th percentile -> the eave line, not a gable peak)
  ground = lowest of: wall base, garage-door bottom (driveway level), door bottom + steps
           (the wall base alone is often hidden by bushes and cars)
"""
import numpy as np
import cv2

from . import rulers as R
from .library import STORY_RIDGE_RANGES_M

MIN_SCORE = 0.5


def _largest_central(im, concept, prefer_cols=None):
    """The instance most likely to be THE house: large, central, overlapping prefer_cols."""
    best, best_s = None, -1
    for inst in im.instances(concept, MIN_SCORE):
        x0, y0, x1, y1 = inst["box"]
        cx = (x0 + x1) / 2 / im.w
        central = 1.0 - min(abs(cx - 0.5) * 2, 1.0)
        s = inst["area"] * (0.4 + central)
        if prefer_cols is not None and len(prefer_cols):
            lo, hi = min(prefer_cols), max(prefer_cols)
            s *= 0.3 + max(0.0, min(x1, hi) - max(x0, lo)) / max(x1 - x0, 1)
        if s > best_s:
            best, best_s = inst, s
    return best


def structure(im, prefer_cols=None):
    """House + roof masks and the per-column rows."""
    house_inst = _largest_central(im, "house", prefer_cols)
    if house_inst is None:
        return None
    house = im.mask("house", house_inst["index"])
    hb = house_inst["box"]
    roof = np.zeros_like(house)
    for inst in im.instances("roof", MIN_SCORE):
        b = inst["box"]
        ov = max(0, min(b[2], hb[2]) - max(b[0], hb[0])) / max(b[2] - b[0], 1)
        if ov > 0.5:
            roof |= im.mask("roof", inst["index"])
    full = house | roof
    cols = np.nonzero(full.any(0))[0]
    if len(cols) < 10:
        return None
    # trim columns at the sides where the outline is a sliver (trees, fences)
    hgt = full.sum(0)
    cols = cols[hgt[cols] >= 0.25 * np.percentile(hgt[cols], 90)]
    top = np.array([np.argmax(full[:, x]) for x in cols])
    base = np.array([full.shape[0] - 1 - np.argmax(full[::-1, x]) for x in cols])
    roof_bot = np.array([(roof.shape[0] - 1 - np.argmax(roof[::-1, x])) if roof[:, x].any() else -1 for x in cols])
    return dict(house=house, roof=roof, house_box=hb, cols=cols, top=top, base=base, roof_bot=roof_bot,
                house_score=house_inst["score"])


def ground_row(im, st, rulers):
    """Lowest credible ground row and where it came from."""
    cands = [("wall base", float(np.percentile(st["base"], 85)))]
    for r in rulers:
        if r["name"] == "garage_door":
            cands.append(("garage door bottom", float(r["box"][3])))
        if r["name"] == "front_door":
            y = float(r["box"][3])
            steps = [i for i in im.instances("steps", MIN_SCORE)
                     if i["box"][1] >= r["box"][3] - 0.2 * (r["box"][3] - r["box"][1])
                     and i["box"][0] < r["box"][2] and i["box"][2] > r["box"][0]]
            if steps:
                y = max(y, max(s["box"][3] for s in steps))
                cands.append(("door + steps bottom", y))
            else:
                cands.append(("door bottom", y))
    src, y = max(cands, key=lambda c: c[1])
    return y, src, cands


def eave_ridge_rows(st):
    rb = st["roof_bot"][st["roof_bot"] >= 0]
    eave = float(np.percentile(rb, 85)) if len(rb) >= 5 else None
    ridge = float(np.percentile(st["top"], 10))
    return eave, ridge


def stories_from(ridge_m, eave_m):
    """Story count from height, with the README's expected ridge ranges (not fitted to this data)."""
    if ridge_m is None:
        return None
    if eave_m is not None and eave_m >= 4.8:
        return 2.0
    if ridge_m < STORY_RIDGE_RANGES_M[1.5][0]:
        return 1.0
    if ridge_m < 7.25:
        return 1.5
    return 2.0


def measure_ruler(im, gray, prefer_cols=None):
    """Method R on any image. prefer_cols: street-view columns that hit the
    assessor footprint, so the right house is picked when neighbours show."""
    st = structure(im, prefer_cols)
    if st is None:
        return {"status": "no house found"}, None
    rul = R.find_rulers(im, st["house_box"], gray)
    vis = R.visible_counts(im, st["house_box"])
    out = {"visible_rulers": vis, "rulers": [{k: (round(v, 3) if isinstance(v, float) else v)
                                              for k, v in r.items() if k != "box"} for r in rul]}
    comb = R.combine(rul)
    if comb is None:
        out["status"] = "no usable ruler"
        return out, dict(st=st, rulers=rul)
    ppc = comb["px_per_cm"]
    yg, gsrc, _ = ground_row(im, st, rul)
    eave, ridge = eave_ridge_rows(st)
    out.update(status="ok", scale=comb, ground_from=gsrc,
               ridge_m=round((yg - ridge) / ppc / 100, 2),
               eave_m=None if eave is None else round((yg - eave) / ppc / 100, 2),
               front_width_m=round((st["cols"].max() - st["cols"].min()) / ppc / 100, 2))
    out["stories"] = stories_from(out["ridge_m"], out["eave_m"])
    out["components"] = components_ruler(im, rul)
    return out, dict(st=st, rulers=rul, ppc=ppc, yg=yg, eave=eave, ridge=ridge)


def components_ruler(im, rul):
    """Door / garage door / window sizes. A ruler object is measured only with
    the OTHER rulers (leave-one-out), never with itself."""
    res = {}
    for key, concept, own in [("front_door", "front door", "front_door"), ("garage_door", "garage door", "garage_door"),
                              ("window", "window", None)]:
        comb = R.combine(rul, exclude=(own,) if own else ())
        if comb is None:
            continue
        ppc = comb["px_per_cm"]
        items = []
        for inst in im.instances(concept, MIN_SCORE):
            b = inst["box"]
            items.append({"width_cm": round((b[2] - b[0]) / ppc, 1), "height_cm": round((b[3] - b[1]) / ppc, 1),
                          "score": inst["score"], "scale_from": comb["names"]})
        if items:
            res[key] = items
    return res


def measure_geometry(im, cam, st):
    """Method G on the street view: per column, distance to the front wall
    (near hit) and to the middle of the footprint (ridge)."""
    if st is None:
        return {"status": "no house found"}
    rows = []
    for x, top, base, rb in zip(st["cols"][::4], st["top"][::4], st["base"][::4], st["roof_bot"][::4]):
        h = cam.hits(float(x))
        if not h:
            continue
        d_near = h[0]
        d_mid = (h[0] + h[-1]) / 2 if len(h) >= 2 else h[0]
        rows.append((float(x), top, base, rb, d_near, d_mid))
    if len(rows) < 5:
        return {"status": "house outline does not line up with the footprint"}
    cam_h_est = cam.estimate_cam_h([(x, b, dn) for x, _, b, _, dn, _ in rows])
    base_ok = cam_h_est is not None
    ridge, eave, widths = [], [], []
    for x, top, base, rb, dn, dm in rows:
        z_ground = (cam.height_at(x, base, dn, 0.0)) if base_ok else -2.5  # relative to camera height
        ridge.append(cam.height_at(x, top, dm, 0.0) - z_ground)
        if rb >= 0:
            eave.append(cam.height_at(x, rb, dn, 0.0) - z_ground)
    xs = [r[0] for r in rows]
    pl = cam.ground_point(min(xs), rows[int(np.argmin(xs))][4])
    pr = cam.ground_point(max(xs), rows[int(np.argmax(xs))][4])
    out = dict(status="ok", columns=len(rows), ground_from="wall base" if base_ok else "assumed camera height 2.5 m",
               cam_h_est_m=None if cam_h_est is None else round(cam_h_est, 2),
               ridge_m=round(float(np.percentile(ridge, 80)), 2),
               eave_m=round(float(np.percentile(eave, 20)), 2) if len(eave) >= 3 else None,
               front_width_m=round(float(np.hypot(pr[0] - pl[0], pr[1] - pl[1])), 2),
               footprint_visible_width_m=round(cam.footprint_visible_width(), 2),
               house_in_view=cam.footprint_in_view())
    out["stories"] = stories_from(out["ridge_m"], out["eave_m"])
    return out


def components_geometry(im, cam):
    """Door / garage / window sizes on the street view from geometry alone (independent of any ruler)."""
    res = {}
    for key, concept in [("front_door", "front door"), ("garage_door", "garage door"), ("window", "window")]:
        items = []
        for inst in im.instances(concept, MIN_SCORE):
            x0, y0, x1, y1 = inst["box"]
            xc = (x0 + x1) / 2
            h = cam.hits(xc)
            if not h:
                continue
            d = h[0]
            hgt = d * (np.tan(cam.elev(xc, y0)) - np.tan(cam.elev(xc, y1)))
            pl, pr = cam.ground_point(x0, d), cam.ground_point(x1, d)
            items.append({"width_cm": round(float(np.hypot(pr[0] - pl[0], pr[1] - pl[1])) * 100, 1),
                          "height_cm": round(float(hgt) * 100, 1), "score": inst["score"]})
        if items:
            res[key] = items
    return res


def overlay(img_rgb, ctx, lines, path):
    o = img_rgb.copy()
    if ctx and ctx.get("st"):
        st = ctx["st"]
        o[st["house"]] = (0.6 * o[st["house"]] + [0, 0.4 * 255, 0.4 * 160]).astype(np.uint8)
        o[st["roof"]] = (0.6 * o[st["roof"]] + [0.4 * 255, 0.4 * 140, 0]).astype(np.uint8)
        for r in ctx.get("rulers", []):
            x0, y0, x1, y1 = map(int, r["box"])
            cv2.rectangle(o, (x0, y0), (x1, y1), (255, 0, 255), 3)
            cv2.putText(o, r["name"], (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        x0, x1 = int(st["cols"].min()), int(st["cols"].max())
        for key, col in (("yg", (0, 255, 0)), ("eave", (255, 255, 0)), ("ridge", (255, 80, 80))):
            if ctx.get(key) is not None:
                cv2.line(o, (x0, int(ctx[key])), (x1, int(ctx[key])), col, 3)
    for i, t in enumerate(lines):
        cv2.putText(o, t, (12, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(o, t, (12, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    s = min(1.0, 1200 / max(o.shape[:2]))
    cv2.imwrite(path, cv2.cvtColor(cv2.resize(o, None, fx=s, fy=s), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
