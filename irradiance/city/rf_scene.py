"""Load the Cedar River (R1) digital-cousin scene and turn it into solvable surfaces.

What this scene is
------------------
766 buildings along the Cedar River between Renton and Maple Valley, built by
the digital-cousin pipeline from 3DEP lidar + King County footprints. 701 of
them are LoD 2.2 -- real roof planes recovered by Roofer, not extruded boxes.
Plus 6,564 trees with position, height and crown radius from the lidar canopy
model, and a 1.27M-face terrain mesh.

This is exactly the geometry source the lead described: "satellite + satellite
lidar". So nothing here is reconstructed or assumed -- the shapes are measured,
and our job is only to compute the field on them.

Frame conversion
----------------
The viewer frame is **x east, y UP, z south** (metres). Our engine is ENU:
**x east, y north, z up**. So:

    ENU = (x_viewer, -z_viewer, y_viewer)

Surfaces
--------
Roof and wall triangles are grouped by their `_bid` vertex attribute, then
clustered into planes by normal + offset. Each cluster becomes one Surface the
irradiance solver can grid and solve, exactly like the parametric houses in v3.
"""
from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

_V2 = Path(__file__).resolve().parents[1] / "engine" / "v1_v2"
if str(_V2) not in sys.path:
    sys.path.insert(0, str(_V2))
from building import Surface, _grid_polygon          # noqa: E402
from geo import normal_to_azimuth_tilt               # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def viewer_to_enu(v: np.ndarray) -> np.ndarray:
    """x east, y up, z south  ->  x east, y north, z up."""
    v = np.asarray(v, dtype=float)
    return np.c_[v[:, 0], -v[:, 2], v[:, 1]]


@dataclass
class Riverfront:
    scene_json: dict
    buildings: list            # metadata rows from scene.json
    trees: list
    roof_mesh: trimesh.Trimesh     # ENU
    wall_mesh: trimesh.Trimesh     # ENU
    terrain: trimesh.Trimesh       # ENU
    roof_bid: np.ndarray           # per-face building index
    wall_bid: np.ndarray

    @property
    def lat(self):
        return self.scene_json["center_ll"][1]

    @property
    def lon(self):
        return self.scene_json["center_ll"][0]


def _face_bid(g: trimesh.Trimesh) -> np.ndarray:
    """Per-face building id, from the per-vertex `_bid` attribute."""
    bid = np.asarray(g.vertex_attributes["_bid"]).reshape(-1)
    return bid[g.faces[:, 0]].astype(int)


def load(glb: Path | None = None, scene_json: Path | None = None,
         trees_json: Path | None = None) -> Riverfront:
    glb = glb or DATA / "scene.glb"
    sj = json.loads((scene_json or DATA / "scene.json").read_text())
    tj = json.loads((trees_json or DATA / "trees.json").read_text())

    sc = trimesh.load(glb, process=False)
    names = list(sc.geometry)
    # step08 adds terrain, roofs, walls, ghosts in that order
    terr, roofs, walls = (sc.geometry[names[0]], sc.geometry[names[1]],
                          sc.geometry[names[2]])

    rb, wb = _face_bid(roofs), _face_bid(walls)
    for g in (terr, roofs, walls):
        g.vertices = viewer_to_enu(g.vertices)

    return Riverfront(sj, sj["buildings"], tj, roofs, walls, terr, rb, wb)


# ------------------------------------------------------------ plane clustering
def _orient(normals: np.ndarray, centres: np.ndarray, kind: str,
            footprint_centre: np.ndarray) -> np.ndarray:
    """Make normals point OUT of the building.

    The GLB splits vertices for UVs, so every triangle is its own connected
    component and trimesh's winding repair cannot propagate -- 22% of roof
    faces come through pointing downward. Winding is therefore unusable and we
    orient on physical grounds instead:

      roof : the outward normal points up. Roofer LoD2.2 is the building
             envelope; it contains no modelled soffits, so a downward-facing
             roof face is a reversed triangle, not a real surface.
      wall : the outward normal points away from the footprint centre.
    """
    n = normals.copy()
    if kind == "roof":
        n[n[:, 2] < 0] *= -1
    else:
        away = centres[:, :2] - footprint_centre[:2]
        flip = np.einsum("ij,ij->i", n[:, :2], away) < 0
        n[flip] *= -1
    return n


def _planes_from_faces(mesh: trimesh.Trimesh, idx: np.ndarray, kind: str,
                       bid: int, *, normal_tol=0.12, offset_tol=0.45,
                       min_area=2.0, footprint_centre=None):
    """Group a building's faces into planar surfaces.

    Two faces share a plane when their normals agree to `normal_tol` (as a dot
    product) and their plane offsets agree to `offset_tol` metres. Roofer
    output is already planar per roof part, so this mostly just re-assembles
    what the LoD2 reconstruction found.
    """
    if len(idx) == 0:
        return []
    c = mesh.triangles_center[idx]
    fc = footprint_centre if footprint_centre is not None else c.mean(axis=0)
    n = _orient(mesh.face_normals[idx], c, kind, fc)
    d = np.einsum("ij,ij->i", n, c)
    a = mesh.area_faces[idx]

    order = np.argsort(-a)
    taken = np.zeros(len(idx), bool)
    out = []
    for k in order:
        if taken[k]:
            continue
        same = (~taken) & (n @ n[k] > 1 - normal_tol) & (np.abs(d - d[k]) < offset_tol)
        if not same.any():
            continue
        taken |= same
        area = float(a[same].sum())
        if area < min_area:
            continue
        tri = mesh.triangles[idx[same]]
        pts = tri.reshape(-1, 3)
        nrm = n[same] * a[same, None]
        nrm = nrm.sum(axis=0)
        nrm /= np.linalg.norm(nrm)
        out.append(dict(bid=bid, kind=kind, normal=nrm, points=pts,
                        area=area, faces=idx[same]))
    return out


def building_surfaces(rf: Riverfront, bids, *, patch_step=1.0,
                      min_area=2.0) -> list[Surface]:
    """Planar Surfaces, gridded and ready for the solver, for the given buildings."""
    out = []
    for b in np.atleast_1d(bids):
        for mesh, fb, kind in ((rf.roof_mesh, rf.roof_bid, "roof"),
                               (rf.wall_mesh, rf.wall_bid, "wall")):
            idx = np.flatnonzero(fb == b)
            if len(idx) == 0:
                continue
            # footprint centre from the building's wall faces, for wall orientation
            widx = np.flatnonzero(rf.wall_bid == b)
            fc = (rf.wall_mesh.triangles_center[widx].mean(axis=0)
                  if len(widx) else mesh.triangles_center[idx].mean(axis=0))
            for j, pl in enumerate(_planes_from_faces(mesh, idx, kind, int(b),
                                                      min_area=min_area,
                                                      footprint_centre=fc)):
                pts = pl["points"]
                nrm = pl["normal"]
                # a convex hull in the plane is enough to grid on; roof parts
                # from Roofer are convex or near enough
                o = pts.mean(axis=0)
                helper = (np.array([0., 0., 1.]) if abs(nrm[2]) < 0.9
                          else np.array([1., 0., 0.]))
                e1 = np.cross(helper, nrm); e1 /= np.linalg.norm(e1)
                e2 = np.cross(nrm, e1)
                uv = np.c_[(pts - o) @ e1, (pts - o) @ e2]
                try:
                    from scipy.spatial import ConvexHull
                    hull = uv[ConvexHull(uv).vertices]
                except Exception:                     # noqa: BLE001
                    continue
                verts = o + hull[:, :1] * e1 + hull[:, 1:2] * e2
                s = Surface(f"b{int(b):04d}_{kind}{j}", kind, verts, nrm)
                s.patches, s.patch_area = _grid_polygon(verts, nrm, patch_step)
                if len(s.patches):
                    out.append(s)
    return out


def tree_occluders(rf: Riverfront, *, centre=None, radius=None):
    """Trees as analytic ellipsoids in ENU, optionally limited to a radius.

    trees.json gives p = [x, z, y] in the viewer frame, h = height, r = crown
    radius, k = kind ('c' conifer / 'd' deciduous).
    """
    from raytrace import Ellipsoid
    out = []
    for t in rf.trees:
        x, z, y = t["p"]
        e = np.array([x, -z, y])                     # -> ENU
        if centre is not None and np.hypot(*(e[:2] - np.asarray(centre)[:2])) > radius:
            continue
        h, r = float(t["h"]), float(t["r"])
        crown_h = h * 0.65
        out.append((Ellipsoid((e[0], e[1], e[2] + h * 0.35 + crown_h / 2),
                              (r, r, crown_h / 2)),
                    0.08 if t.get("k") == "c" else 0.18, t))
    return out


def summary(rf: Riverfront) -> str:
    b = rf.buildings
    lods = {}
    for x in b:
        lods[x.get("lod")] = lods.get(x.get("lod"), 0) + 1
    h = np.array([t["h"] for t in rf.trees], dtype=float)
    return "\n".join([
        f"{rf.scene_json.get('label')}",
        f"  centre {rf.lat:.5f} N {rf.lon:.5f} W",
        f"  buildings {len(b)}   LoD mix {lods}",
        f"  roof faces {len(rf.roof_mesh.faces):,}  wall faces {len(rf.wall_mesh.faces):,}"
        f"  terrain {len(rf.terrain.faces):,}",
        f"  trees {len(rf.trees)}   height {h.min():.0f}-{h.max():.0f} m "
        f"(median {np.median(h):.0f})",
    ])
