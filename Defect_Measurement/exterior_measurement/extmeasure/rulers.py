"""Natural-object rulers: find usable instances, turn each into px/cm, combine.

A ruler instance is USABLE when SAM3 is confident (score), it is big enough
in pixels (min_px), its box has the right shape (aspect) and it sits on the
house (centre inside the house box). Usable counts per object are what the
report's "ruler set" table is built from.
"""
import numpy as np
from scipy.signal import find_peaks

from .library import RULERS

MIN_SCORE = 0.5
AGREE_PCT = 20.0


def _on_house(box, house_box, margin=0.05):
    if house_box is None:
        return True
    x0, y0, x1, y1 = house_box
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return x0 - mx <= cx <= x1 + mx and y0 - my <= cy <= y1 + my


def _brick_period(gray, mask):
    """Vertical spacing of brick courses inside a brick-wall mask (px), or None."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 400:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = gray[y0:y1 + 1, x0:x1 + 1].astype(float)
    m = mask[y0:y1 + 1, x0:x1 + 1]
    with np.errstate(invalid="ignore"):
        prof = np.nanmean(np.where(m, crop, np.nan), axis=1)
    prof = np.nan_to_num(prof - np.nanmean(prof))
    if len(prof) < 40:
        return None
    ac = np.correlate(prof, prof, "full")[len(prof) - 1:]
    ac /= ac[0] + 1e-9
    pk, _ = find_peaks(ac[4:len(ac) // 3])
    if len(pk) == 0:
        return None
    p = pk[np.argmax(ac[4:][pk])] + 4
    return float(p) if ac[p] > 0.25 else None


def find_rulers(im, house_box, gray=None):
    """All usable ruler instances in one image: list of dict(name, px_per_cm, tol_pct, box, score)."""
    out = []
    for name, spec in RULERS.items():
        for inst in im.instances(spec["sam3"], MIN_SCORE):
            b = inst["box"]
            w, h = b[2] - b[0], b[3] - b[1]
            if not _on_house(b, house_box):
                continue
            if spec["dim"] == "repeat":
                if gray is None or min(w, h) < spec["min_px"]:
                    continue
                period = _brick_period(gray, im.mask(spec["sam3"], inst["index"]))
                if period is None:
                    continue
                out.append(dict(name=name, px_per_cm=period / spec["size_cm"], tol_pct=spec["tolerance_pct"],
                                box=b, score=inst["score"], px=period))
                continue
            if h < spec["min_px"] or not (spec["aspect"][0] <= h / max(w, 1) <= spec["aspect"][1]):
                continue
            if name == "stair_riser":
                continue        # riser count can't be read reliably -> counted as visible, never used as a ruler
            out.append(dict(name=name, px_per_cm=h / spec["size_cm"], tol_pct=spec["tolerance_pct"],
                            box=b, score=inst["score"], px=h))
    # one best instance per ruler type (largest = finest scale)
    best = {}
    for r in out:
        if r["name"] not in best or r["px"] > best[r["name"]]["px"]:
            best[r["name"]] = r
    return list(best.values())


def visible_counts(im, house_box):
    """Per ruler object: is it visible at all / big enough (for the ruler-set table)."""
    res = {}
    for name, spec in RULERS.items():
        insts = [i for i in im.instances(spec["sam3"], MIN_SCORE) if _on_house(i["box"], house_box)]
        big = [i for i in insts if (i["box"][3] - i["box"][1]) >= spec["min_px"]]
        res[name] = {"visible": bool(insts), "big_enough": bool(big)}
    return res


def combine(rulers, exclude=()):
    """Weighted median px/cm over the usable rulers (weights 1/tolerance^2).
    exclude: ruler names to leave out (so an object is never measured by itself)."""
    rs = [r for r in rulers if r["name"] not in exclude]
    if not rs:
        return None
    v = np.array([r["px_per_cm"] for r in rs])
    w = 1 / np.array([r["tol_pct"] for r in rs]) ** 2
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    med = float(v[o][np.searchsorted(cw, cw[-1] / 2)])
    spread = float((v.max() - v.min()) / med * 100) if len(v) > 1 else None
    unc = float(np.sqrt(1 / w.sum()))
    if spread is not None:
        unc = max(unc, spread / 2)
    return dict(px_per_cm=med, uncertainty_pct=round(unc, 1), n=len(rs), names=[r["name"] for r in rs],
                spread_pct=None if spread is None else round(spread, 1),
                agree=spread is None or spread <= AGREE_PCT)
