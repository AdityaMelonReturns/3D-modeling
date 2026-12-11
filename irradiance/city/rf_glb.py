"""Write the irradiance back into a scene.glb that the digital-cousin viewer loads.

    python rf_glb.py [--tag R1]

The point: produce the SAME 3D map the viewer already shows -- terrain, 766
buildings, the lot -- but with the roofs painted by what we computed. Drop the
output into `viewer/public/R1x/` and open `index.html?aoi=R1X` and you are
looking at the neighbourhood with the irradiance on it.

Also renders the whole neighbourhood to PNG with the real roof triangles
filled, so it can be seen without running the viewer.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh
from matplotlib.collections import PolyCollection
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rf_scene                                   # noqa: E402
import rf_faces                                   # noqa: E402
import _inputs                                    # noqa: E402

RES = HERE / "results"


def face_values(rf, pat, col, _report=[False]):
    """Value per roof face, from patches on that face's OWN roof plane.

    Delegates to rf_faces, which reproduces the solver's plane clustering so a
    face can only take values from the surface it belongs to. The previous
    nearest-patch-in-building search crossed ridge lines: it put 2.4x the error
    on north-facing planes and moved 10% of faces by over 200 kWh/m2/yr.
    """
    vals, hit, filled, grey = rf_faces.face_values(rf, pat, col)
    if not _report[0]:
        print(f"  faces: {hit:,} on their own plane · {filled:,} oriented fill "
              f"(sub-2 m² facets) · {grey:,} unresolved")
        _report[0] = True
    return vals


def colours(vals, cmap, invert=False, lo=None, hi=None):
    ok = np.isfinite(vals)
    lo = np.nanpercentile(vals[ok], 2) if lo is None else lo
    hi = np.nanpercentile(vals[ok], 98) if hi is None else hi
    t = np.clip((vals - lo) / max(hi - lo, 1e-9), 0, 1)
    if invert:
        t = 1 - t
    rgba = np.full((len(vals), 4), [0.45, 0.45, 0.47, 1.0])
    rgba[ok] = plt.get_cmap(cmap)(t[ok])
    return rgba, lo, hi


def enu_to_viewer(v):
    """Back to the viewer frame: x east, y up, z south."""
    v = np.asarray(v, float)
    return np.c_[v[:, 0], v[:, 2], -v[:, 1]]


def tree_mesh(rf):
    """All 6,564 lidar trees as drawable geometry.

    They were occluders in the physics from the start -- every roof number
    already accounts for their shade -- but nothing was drawing them, so the
    scene looked like bare roofs floating on terrain.

    Each tree gets a trunk as well as a crown. Without one the crowns hover,
    and at eye level the scene stops reading as a neighbourhood. Crowns keep
    their species shape: conifers a cone, broadleaves a sphere, both sized from
    the lidar crown the solver actually ray-traced against, so what is drawn is
    what shaded the roof.
    """
    import rf_scene as _rs
    parts = []
    cone = trimesh.creation.cone(radius=1.0, height=1.0, sections=9)
    ball = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    trunk = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=6)
    CROWN_C, CROWN_B, BARK = ([44, 86, 52, 255], [104, 146, 66, 255],
                              [74, 58, 44, 255])
    for ell, _, meta in _rs.tree_occluders(rf):
        conifer = meta.get("k") == "c"
        rx, ry, rz = ell.radii
        cx, cy, cz = ell.centre

        g = (cone if conifer else ball).copy()
        if conifer:
            g.apply_scale([rx, ry, rz * 2.0])
            g.apply_translation([cx, cy, cz - rz])
            base = cz - rz                      # cone apex sits at centre+rz
        else:
            g.apply_scale([rx, ry, rz])
            g.apply_translation([cx, cy, cz])
            base = cz - rz * 0.6
        g.visual = trimesh.visual.ColorVisuals(
            g, face_colors=np.tile(CROWN_C if conifer else CROWN_B,
                                   (len(g.faces), 1)))
        parts.append(g)

        # trunk from a little below the crown down to the ground it stands on
        h = max(base - (cz - rz * (2.0 if conifer else 1.0)), 1.2)
        t = trunk.copy()
        t.apply_scale([max(rx * 0.11, 0.12), max(ry * 0.11, 0.12), h])
        t.apply_translation([cx, cy, base - h / 2 + 0.3])
        t.visual = trimesh.visual.ColorVisuals(
            t, face_colors=np.tile(BARK, (len(t.faces), 1)))
        parts.append(t)
    return trimesh.util.concatenate(parts)


def write_glb(rf, rgba, out, trees=None):
    """Same node layout as the original scene.glb, roofs vertex-coloured.

    `geom_name` as well as `node_name`: trimesh names the exported mesh from
    the geometry key, not the node, so without it every mesh arrives in the
    viewer called geometry_0..3 and anything keyed on the name -- the Trees and
    Terrain toggles, the click handler skipping terrain -- silently never fires.
    """
    sc = trimesh.Scene()

    def add(mesh, colours, name):
        g = mesh.copy()
        g.visual = trimesh.visual.ColorVisuals(g, face_colors=colours)
        g.vertices = enu_to_viewer(g.vertices)
        sc.add_geometry(g, node_name=name, geom_name=name)

    add(rf.terrain, np.tile([116, 122, 110, 255], (len(rf.terrain.faces), 1)), "terrain")
    add(rf.roof_mesh, (rgba * 255).astype(np.uint8), "roofs")
    add(rf.wall_mesh, np.tile([198, 193, 184, 255], (len(rf.wall_mesh.faces), 1)), "walls")
    if trees is not None:
        t = trees.copy()
        t.vertices = enu_to_viewer(t.vertices)
        sc.add_geometry(t, node_name="trees", geom_name="trees")

    sc.export(out)
    return out.stat().st_size / 1e6


def render(rf, pat, out):
    """Neighbourhood plan + perspective, real triangles filled."""
    rm = rf.roof_mesh
    tri = rm.triangles
    specs = [("kwh_m2", "inferno", False, "ANNUAL SUNLIGHT", "kWh/m²/yr"),
             ("hours_wet", "RdYlGn", True, "TIME OF WETNESS", "hours/yr")]

    fig = plt.figure(figsize=(19, 10))
    for k, (col, cmap, inv, title, unit) in enumerate(specs):
        vals = face_values(rf, pat, col)
        rgba, lo, hi = colours(vals, cmap, inv)
        ok = np.isfinite(vals)

        # plan view: fill every roof triangle, which reads as a real map
        ax = fig.add_subplot(1, 2, k + 1)
        polys = tri[ok][:, :, :2]
        ax.add_collection(PolyCollection(polys, facecolors=rgba[ok], linewidths=0))
        ax.set_xlim(tri[:, :, 0].min(), tri[:, :, 0].max())
        ax.set_ylim(tri[:, :, 1].min(), tri[:, :, 1].max())
        ax.set_aspect("equal")
        ax.set_facecolor("#15171a")
        ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
        ax.set_title(f"{title}\n{ok.sum():,} roof faces · {lo:.0f}–{hi:.0f} {unit}",
                     fontsize=12)
        sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap),
                                   norm=plt.Normalize(lo, hi))
        cb = fig.colorbar(sm, ax=ax, shrink=0.65)
        cb.set_label(unit)
        if inv:
            cb.ax.invert_yaxis()

    fig.suptitle("Cedar River R1 — 766 buildings, measured LoD2 roofs from 3DEP lidar\n"
                 "irradiance and wetness computed per 2.5 m patch, "
                 "with 6,564 lidar trees and the full terrain as occluders", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=135, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_roofs_json(tag, pat, out):
    """Click-to-inspect data for the viewer: one record per roof plane.

    The viewer raycasts the GLB, converts the hit back to ENU and snaps to the
    nearest record, so these are surface centroids with the headline numbers.
    Short keys because 3,256 records ride in the page.
    """
    import json
    surf = pd.read_csv(RES / f"{tag}_surfaces.csv")
    surf = surf[surf.kind == "roof"].set_index("surface")
    cen = pat.groupby("surface")[["x", "y", "z"]].mean()
    rows = []
    for name, c in cen.iterrows():
        if name not in surf.index:
            continue
        r = surf.loc[name]
        a = r.address
        rows.append({"b": int(r.bid), "a": "" if pd.isna(a) else str(a),
                     "x": round(c.x, 1), "y": round(c.y, 1), "z": round(c.z, 1),
                     "az": round(float(r.azimuth_deg), 1),
                     "ti": round(float(r.tilt_deg), 1),
                     "ar": round(float(r.area_m2), 1),
                     "kw": round(float(r.kwh_m2_mean), 1),
                     "rn": round(float(r.wdr_mean), 1),
                     "hw": int(round(float(r.hours_wet_mean)))})
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return len(rows)


@_inputs.guard
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="R1")
    a = ap.parse_args()

    _inputs.require_scene(rf_scene.DATA)
    _inputs.require_results(RES, f"{a.tag}_patches.csv", f"{a.tag}_surfaces.csv")

    rf = rf_scene.load()
    pat = pd.read_csv(RES / f"{a.tag}_patches.csv")
    pat = pat[pat.kind == "roof"]
    print(f"{len(pat):,} roof patches on {pat.bid.nunique()} buildings")

    render(rf, pat, RES / f"{a.tag}_neighbourhood.png")
    print(f"  -> {a.tag}_neighbourhood.png")

    tm = tree_mesh(rf)
    print(f"  trees: {len(rf.trees):,} -> {len(tm.faces):,} faces")

    for col, cmap, inv, name in [("kwh_m2", "inferno", False, "SUN"),
                                 ("hours_wet", "RdYlGn", True, "WET")]:
        vals = face_values(rf, pat, col)
        rgba, lo, hi = colours(vals, cmap, inv)
        mb = write_glb(rf, rgba, RES / f"{a.tag}_scene_{name}.glb", trees=tm)
        print(f"  -> {a.tag}_scene_{name}.glb  {mb:.1f} MB   scale {lo:.0f}–{hi:.0f}")
    n = write_roofs_json(a.tag, pat, RES / f"{a.tag}_roofs.json")
    shutil.copyfile(HERE / "viewer_index.html", RES / "index.html")
    print(f"  -> {a.tag}_roofs.json  {n:,} roof planes (click-to-inspect)")
    print("  -> index.html")
    print("")
    print(f"To see it:   cd {RES}")
    print("             python -m http.server 8777")
    print("             open http://127.0.0.1:8777/index.html")
    print("")
    print("(Or drop a .glb into the digital-cousin viewer at "
          "viewer/public/<AOI>/scene.glb.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
