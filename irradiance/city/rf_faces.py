"""Map every roof triangle to the solved surface it actually belongs to.

Why this exists
---------------
`rf_glb.face_values` used to colour a face from the nearest patch **on the same
building**, within 8 m. On a simple gable that quietly crosses the ridge: a face
just north of the ridge line sits closer to a patch on the south slope than to
the nearest patch on its own slope, and takes the south slope's value.

Those two slopes are the entire point of the study -- on House 1 they differ by
621 hours of wetness a year -- so smearing one into the other at every ridge is
not a cosmetic problem. It is the one comparison the map exists to show.

The fix is to stop guessing. `rf_scene._planes_from_faces` already returns the
exact face indices of each plane, and `building_surfaces` names the j-th plane
of a building `b{bid:04d}_{kind}{j}`. Re-running the same clustering here
reproduces that mapping exactly, so each face can be given values from patches
on its own plane and nowhere else.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rf_scene                                        # noqa: E402


def surface_faces(rf, kind="roof", min_area=2.0):
    """{surface name -> (face indices, plane normal)}, named as the solver named them."""
    mesh, fb = ((rf.roof_mesh, rf.roof_bid) if kind == "roof"
                else (rf.wall_mesh, rf.wall_bid))
    out = {}
    for b in np.unique(fb):
        idx = np.flatnonzero(fb == b)
        if len(idx) == 0:
            continue
        # the same footprint centre building_surfaces uses, so _orient agrees
        widx = np.flatnonzero(rf.wall_bid == b)
        fc = (rf.wall_mesh.triangles_center[widx].mean(axis=0)
              if len(widx) else mesh.triangles_center[idx].mean(axis=0))
        planes = rf_scene._planes_from_faces(mesh, idx, kind, int(b),
                                             min_area=min_area,
                                             footprint_centre=fc)
        for j, pl in enumerate(planes):
            out[f"b{int(b):04d}_{kind}{j}"] = (pl["faces"], pl["normal"])
    return out


def face_values(rf, pat, col, kind="roof", k=4, power=2.0, max_d=6.0):
    """Per-face value, interpolated from patches on that face's own plane.

    Inverse-distance over the k nearest patches *of the same surface*. Staying
    inside the surface is what keeps the ridge sharp; the interpolation only
    removes the 2.5 m blockiness within a plane, where the field really is
    smooth. Faces on planes the solver never produced come back NaN.
    """
    mesh = rf.roof_mesh if kind == "roof" else rf.wall_mesh
    centres = mesh.triangles_center
    vals = np.full(len(mesh.faces), np.nan)

    by_surface = {n: g for n, g in pat.groupby("surface")}
    sf = surface_faces(rf, kind)

    def interp(pts, v, targets):
        kk = min(k, len(pts))
        d, j = cKDTree(pts).query(targets, k=kk)
        if kk == 1:
            d, j = d[:, None], j[:, None]
        w = 1.0 / np.maximum(d, 1e-3) ** power
        w[d > max_d] = 0.0
        tot = w.sum(axis=1)
        return np.where(tot <= 0, v[j[:, 0]],
                        (w * v[j]).sum(axis=1) / np.maximum(tot, 1e-12))

    solved = {}                       # bid -> [(normal, pts, values)]
    hit = 0
    for name, (faces, nrm) in sf.items():
        g = by_surface.get(name)
        if g is None or len(g) == 0:
            continue
        pts = g[["x", "y", "z"]].values
        v = g[col].values.astype(float)
        vals[faces] = interp(pts, v, centres[faces])
        hit += len(faces)
        solved.setdefault(int(name[1:5]), []).append((nrm, pts, v))

    # Faces on planes below the solver's 2 m2 threshold -- small dormer cheeks
    # and slivers -- were never solved. Rather than leave them grey, give each
    # the nearest patch on the plane of THAT building whose normal best matches
    # its own. That keeps a north-facing sliver reading as north-facing, which
    # a plain nearest-patch fill would not.
    fb = rf.roof_bid if kind == "roof" else rf.wall_bid
    normals = _oriented_normals(rf, kind)
    left = np.flatnonzero(np.isnan(vals))
    filled = 0
    for f in left:
        cand = solved.get(int(fb[f]))
        if not cand:
            continue
        n = normals[f]
        best = max(cand, key=lambda c: float(n @ c[0]))
        vals[f] = interp(best[1], best[2], centres[f][None, :])[0]
        filled += 1
    return vals, hit, filled, len(left) - filled


def _oriented_normals(rf, kind):
    """Face normals flipped the way _orient does, so comparisons are meaningful."""
    mesh, fb = ((rf.roof_mesh, rf.roof_bid) if kind == "roof"
                else (rf.wall_mesh, rf.wall_bid))
    n = mesh.face_normals.copy()
    c = mesh.triangles_center
    if kind == "roof":
        n[n[:, 2] < 0] *= -1
    else:
        for b in np.unique(fb):
            idx = np.flatnonzero(fb == b)
            away = c[idx, :2] - c[idx, :2].mean(axis=0)
            flip = np.einsum("ij,ij->i", n[idx, :2], away) < 0
            n[idx[flip]] *= -1
    return n


def face_surface_names(rf, kind="roof", known=None):
    """Surface name per face, including the sub-threshold slivers.

    `surface_faces` only names faces on planes the solver actually produced.
    The leftovers are dormer cheeks and slivers below the 2 m2 threshold; they
    still have to be painted, and painting them grey speckles 15% of the roof
    area. Each gets the plane of its OWN building whose normal best matches its
    own, which is the same rule `face_values` uses to fill them, so a
    north-facing sliver keeps reading as north-facing.

    `known` optionally restricts the candidates to surfaces that have a value.
    """
    mesh = rf.roof_mesh if kind == "roof" else rf.wall_mesh
    fb = rf.roof_bid if kind == "roof" else rf.wall_bid
    names = np.full(len(mesh.faces), None, dtype=object)

    by_building = {}
    for name, (faces, nrm) in surface_faces(rf, kind).items():
        if known is not None and name not in known:
            continue
        names[faces] = name
        by_building.setdefault(int(name[1:5]), []).append((nrm, name))

    normals = _oriented_normals(rf, kind)
    for f in np.flatnonzero(names == None):            # noqa: E711
        cand = by_building.get(int(fb[f]))
        if cand:
            names[f] = max(cand, key=lambda c: float(normals[f] @ c[0]))[1]
    return names
