"""Synthetic check of the measuring code: draw a house with KNOWN sizes into a
real camera (flat ground, camera 2.5 m high), save fake SAM3 masks in the same
format segment_sam3.py writes, run the measurement, compare.

    python tests/synthetic_house.py
"""
import json, math, os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from extmeasure.geometry import StreetCamera
from extmeasure.masks import ImageMasks
from extmeasure import house as H

EAVE, RIDGE, DOOR_H, DOOR_W, CAM_H = 3.0, 5.0, 80 * 2.54 / 100, 36 * 2.54 / 100, 2.5


def row_for(cam, x, z, d):
    """Image row where a point at height z, distance d, sits in column x."""
    target = math.atan2(z - CAM_H, d)
    lo, hi = -5 * cam.H, 6 * cam.H
    for _ in range(60):
        mid = (lo + hi) / 2
        if cam.elev(x, mid) > target: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def build(pid):
    cam = StreetCamera(json.load(open(os.path.join(HERE, "data", "houses", pid, "camera.json"))))
    Hh, W = cam.H, cam.W
    house = np.zeros((Hh, W), bool); roof = np.zeros_like(house); door = np.zeros_like(house)
    cols = [x for x in range(W) if cam.hits(float(x))]
    xc = cols[len(cols) // 2]
    dn_c = cam.hits(float(xc))[0]
    half_door_px = DOOR_W / 2 * cam.f / dn_c
    for x in cols:
        h = cam.hits(float(x)); dn, dm = h[0], (h[0] + h[-1]) / 2
        yg, ye, yr = row_for(cam, x, 0, dn), row_for(cam, x, EAVE, dn), row_for(cam, x, RIDGE, dm)
        y0, y1 = int(max(0, yr)), int(min(Hh - 1, yg))
        house[y0:y1 + 1, x] = True
        roof[y0:int(min(Hh - 1, ye)) + 1, x] = True
        if abs(x - xc) <= half_door_px:
            door[int(row_for(cam, x, DOOR_H, dn)):int(yg) + 1, x] = True
    def inst(m, s=0.9):
        ys, xs = np.nonzero(m)
        return dict(masks=m[None], boxes=np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], float), scores=np.array([s]))
    res = {"house": inst(house), "roof": inst(roof), "front door": inst(door)}
    tmp = tempfile.mkdtemp()
    base = os.path.join(tmp, "mly_view")
    arrays, meta = {}, {"shape": [Hh, W], "concepts": {}}
    for i, (k, r) in enumerate(res.items()):
        arrays[f"c{i}_masks"] = np.packbits(r["masks"], axis=-1); arrays[f"c{i}_boxes"] = r["boxes"]; arrays[f"c{i}_scores"] = r["scores"]
        meta["concepts"][k] = {"key": f"c{i}", "n": 1, "boxes": r["boxes"].tolist(), "scores": r["scores"].tolist(), "areas": [int(r["masks"].sum())]}
    np.savez_compressed(base + ".npz", **arrays); json.dump(meta, open(base + ".json", "w"))
    return cam, ImageMasks(base), cols


if __name__ == "__main__":
    pid = sorted(os.listdir(os.path.join(HERE, "data", "houses")))[0]
    cam, im, cols = build(pid)
    gray = np.zeros((im.h, im.w), np.uint8)
    r, ctx = H.measure_ruler(im, gray, cols[::16])
    g = H.measure_geometry(im, cam, ctx["st"])
    comp = H.components_geometry(im, cam)
    print(f"truth : eave {EAVE} m, ridge {RIDGE} m, door {DOOR_W*100:.0f} x {DOOR_H*100:.0f} cm, "
          f"footprint width seen {cam.footprint_visible_width():.2f} m")
    print(f"G     : eave {g['eave_m']} m, ridge {g['ridge_m']} m, width {g['front_width_m']} m, ground from {g['ground_from']}, cam_h {g['cam_h_est_m']}")
    print(f"R     : eave {r.get('eave_m')} m, ridge {r.get('ridge_m')} m, rulers {r.get('scale', {}).get('names')}")
    print(f"door by geometry: {comp.get('front_door')}")
