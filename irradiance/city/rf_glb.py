"""Write the solved field into a scene the browser can show.

    python rf_glb.py [--tag R1]

Output is one geometry file plus a small stack of per-face layers:

    R1_scene.glb     terrain, 766 buildings, 6,564 trees      ~38 MB, loaded once
    R1_layers.bin    one uint16 per roof face per layer       ~170 KB
    R1_layers.json   scale, units, colour ramp, note per layer
    R1_roofs.json    click-to-inspect record per roof plane

The layers used to be one 38 MB GLB each, which meant re-downloading the whole
neighbourhood to change what was painted on it. Separating the field from the
geometry makes switching instant and makes adding a sixth layer cost 35 KB.

Two correctness points are baked in here:

  * only **valid** patches are used. 6.9% sit buried inside overlapping LoD2
    solids and record zeros for everything (see engine/v3/validity). Left in,
    they anchor every percentile scale at zero and the map reads solid red.
  * the roof mesh is **unmerged** before colouring. With shared vertices a
    vertex on a ridge line is shared by the north and south planes and gets
    the average of the two, which smears the single comparison this map exists
    to show. Unmerging costs 29k vertices and keeps the ridge exact.

Also renders the neighbourhood to PNG with the real roof triangles filled, so
it can be read without a browser.
"""
from __future__ import annotations

import argparse
import json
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rf_scene                                   # noqa: E402
import rf_faces                                   # noqa: E402
import rf_derive                                  # noqa: E402
import _inputs                                    # noqa: E402

RES = HERE / "results"
NODATA = 65535                  # uint16 sentinel: no valid patch on this face
# Ramp samples shipped to the browser. The browser lerps between them, so this
# is a continuous ramp where matplotlib's own 256-entry table is a staircase --
# 128 stops already track the colormap closer than matplotlib tracks itself
# (its largest adjacent-entry step is 4.2/255 on inferno).
RAMP_N = 128


# --------------------------------------------------------------- the layers
#
# `src` says where a face's value comes from:
#   "patch"   interpolated from the patches on that face's own plane, so the
#             value varies within a plane -- what you want for a measured field
#   "surface" one number for the whole plane, because the quantity is defined
#             per plane (a PV array or a gutter serves the plane, not a facet)
#
# `fixed` pins the colour scale instead of taking 2nd-98th percentiles. Only
# the moss index gets it, because its band boundaries are absolute: stretching
# it to percentiles would make the worst roof in any neighbourhood look equally
# bad everywhere.
LAYERS = [
    dict(id="sun", col="kwh_m2", src="patch", cmap="inferno",
         label="Annual sunlight", unit="kWh/m²/yr",
         note="bright = most sun. South-facing slopes win. "
              "Shaded by the real trees and neighbours."),
    dict(id="wet", col="hours_wet", src="patch", cmap="RdYlGn_r",
         label="Time of wetness", unit="hours/yr",
         note="red = stays wet. Green dries between storms. "
              "Scale spans the real range, so the spread is visible."),
    dict(id="rain", col="wdr_l_m2", src="patch", cmap="YlGnBu",
         label="Driving rain", unit="l/m²/yr",
         note="rain actually landing on the plane: free-fall plus the "
              "wind-driven part on the windward side."),
    dict(id="moss", col="moss_index", src="surface", cmap="YlGn",
         label="Moss & algae risk", unit="index 0–1", fixed=(0.0, 1.0),
         note="wet AND shaded. Bands: 0.25 possible · 0.45 likely · "
              "0.65 very likely · 0.85 near certain. Ranks planes, not dates."),
    dict(id="pv", col="pv_yield_kwh", src="surface", cmap="viridis",
         label="Solar PV yield", unit="kWh/yr per plane",
         note="whole-plane generation at 20% modules, 0.80 performance ratio, "
              "70% of the plane usable. Big sunny planes win twice."),
]


def ramp_hex(cmap, n=RAMP_N):
    """The matplotlib colormap as n hex stops, so the browser matches the PNG."""
    c = plt.get_cmap(cmap)(np.linspace(0, 1, n))[:, :3]
    return ["#%02x%02x%02x" % tuple(int(round(v * 255)) for v in row) for row in c]


def face_values(rf, pat, col, _report=[False]):
    """Value per roof face, from valid patches on that face's OWN roof plane.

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


def surface_face_values(rf, series, _cache={}):
    """One value per face, taken from the plane the face belongs to.

    Slivers below the solver's 2 m2 threshold belong to no solved plane, so
    they borrow the best-matching plane on their own building rather than
    going grey -- 2,694 faces, 15% of the roof area, which as speckle would
    read as missing data instead of small facets.
    """
    lut = {k: v for k, v in series.to_dict().items() if np.isfinite(v)}
    key = tuple(sorted(lut))
    if key not in _cache:
        _cache.clear()
        _cache[key] = rf_faces.face_surface_names(rf, known=set(lut))
    names = _cache[key]
    return np.array([lut.get(n, np.nan) for n in names], float)


def layer_values(rf, pat, der, spec):
    return (face_values(rf, pat, spec["col"]) if spec["src"] == "patch"
            else surface_face_values(rf, der[spec["col"]]))


def scale(vals, fixed=None):
    """Colour-scale bounds: either pinned, or 2nd-98th percentile of real data.

    Percentiles over finite values only -- faces with no valid patch are NaN
    and must not drag the low end to zero, which is exactly what buried
    patches used to do.
    """
    if fixed is not None:
        return float(fixed[0]), float(fixed[1])
    ok = np.isfinite(vals)
    if not ok.any():
        return 0.0, 1.0
    return float(np.percentile(vals[ok], 2)), float(np.percentile(vals[ok], 98))


def colours(vals, cmap, lo, hi):
    ok = np.isfinite(vals)
    t = np.clip((vals - lo) / max(hi - lo, 1e-9), 0, 1)
    rgba = np.full((len(vals), 4), [0.45, 0.45, 0.47, 1.0])
    rgba[ok] = plt.get_cmap(cmap)(t[ok])
    return rgba


def quantise(vals, lo, hi):
    """uint16 per face; NODATA where there is nothing to show."""
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    t = np.clip((np.where(ok, v, lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    q = np.rint(t * (NODATA - 1)).astype(np.uint16)
    q[~ok] = NODATA
    return q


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


def unmerged_roofs(rf):
    """Roof mesh with one vertex set per triangle, so face i owns 3i..3i+2.

    Two reasons. Colour: shared vertices average the planes that meet at them,
    which blurs every ridge. Addressing: the browser rewrites colours per face,
    and an identity vertex layout makes that a flat loop rather than a lookup.
    """
    m = rf.roof_mesh.copy()
    m.unmerge_vertices()
    assert len(m.vertices) == 3 * len(m.faces)
    assert np.array_equal(m.faces, np.arange(3 * len(m.faces)).reshape(-1, 3))
    return m


def write_glb(rf, roofs, rgba, out, trees=None):
    """Same node layout as the original scene.glb, roofs vertex-coloured.

    `geom_name` as well as `node_name`: trimesh names the exported mesh from
    the geometry key, not the node, so without it every mesh arrives in the
    viewer called geometry_0..3 and anything keyed on the name -- the Trees and
    Terrain toggles, the click handler skipping terrain -- silently never fires.
    """
    sc = trimesh.Scene()

    def add(mesh, colours_, name):
        g = mesh.copy()
        g.visual = trimesh.visual.ColorVisuals(g, face_colors=colours_)
        g.vertices = enu_to_viewer(g.vertices)
        sc.add_geometry(g, node_name=name, geom_name=name)

    add(rf.terrain, np.tile([116, 122, 110, 255], (len(rf.terrain.faces), 1)), "terrain")
    add(roofs, (rgba * 255).astype(np.uint8), "roofs")
    add(rf.wall_mesh, np.tile([198, 193, 184, 255], (len(rf.wall_mesh.faces), 1)), "walls")
    if trees is not None:
        t = trees.copy()
        t.vertices = enu_to_viewer(t.vertices)
        sc.add_geometry(t, node_name="trees", geom_name="trees")

    sc.export(out)
    return out.stat().st_size / 1e6


def write_layers(stack, bin_out, json_out):
    """uint16 per face per layer, back to back, with a manifest beside it."""
    meta = []
    buf = []
    off = 0
    for spec, vals, (lo, hi) in stack:
        q = quantise(vals, lo, hi)
        buf.append(q.tobytes())
        meta.append({k: spec[k] for k in ("id", "label", "unit", "note")}
                    | {"lo": round(lo, 3), "hi": round(hi, 3),
                       "ramp": ramp_hex(spec["cmap"]), "offset": off,
                       "count": int(len(q)), "src": spec["src"],
                       "nodata": int((q == NODATA).sum())})
        off += q.nbytes
    bin_out.write_bytes(b"".join(buf))
    json_out.write_text(json.dumps({"nodata": NODATA, "layers": meta},
                                   separators=(",", ":")), encoding="utf-8")
    return off


def render(rf, pat, der, out):
    """Neighbourhood plan, real triangles filled, one panel per layer."""
    tri = rf.roof_mesh.triangles
    n = len(LAYERS)
    ncol = 3
    nrow = -(-n // ncol)
    fig = plt.figure(figsize=(6.6 * ncol, 6.4 * nrow))
    for k, spec in enumerate(LAYERS):
        vals = layer_values(rf, pat, der, spec)
        lo, hi = scale(vals, spec.get("fixed"))
        rgba = colours(vals, spec["cmap"], lo, hi)
        ok = np.isfinite(vals)

        ax = fig.add_subplot(nrow, ncol, k + 1)
        ax.add_collection(PolyCollection(tri[ok][:, :, :2],
                                         facecolors=rgba[ok], linewidths=0))
        ax.set_xlim(tri[:, :, 0].min(), tri[:, :, 0].max())
        ax.set_ylim(tri[:, :, 1].min(), tri[:, :, 1].max())
        ax.set_aspect("equal")
        ax.set_facecolor("#15171a")
        ax.set_xlabel("east (m)")
        if k % ncol == 0:
            ax.set_ylabel("north (m)")
        ax.set_title(f"{spec['label'].upper()}\n{ok.sum():,} faces · "
                     f"{lo:,.0f}–{hi:,.0f} {spec['unit']}", fontsize=11)
        sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(spec["cmap"]),
                                   norm=plt.Normalize(lo, hi))
        fig.colorbar(sm, ax=ax, shrink=0.62).set_label(spec["unit"])

    fig.suptitle("Cedar River R1 — 766 buildings, measured LoD2 roofs from 3DEP lidar\n"
                 "per 2.5 m patch, with 6,564 lidar trees and the terrain as occluders; "
                 "patches buried inside overlapping solids excluded", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_roofs_json(der, pat, out):
    """Click-to-inspect data for the viewer: one record per roof plane.

    The viewer raycasts the GLB, converts the hit back to ENU and snaps to the
    nearest record, so these are surface centroids with the headline numbers.
    Short keys because 3,253 records ride in the page.
    """
    cen = pat.groupby("surface")[["x", "y", "z"]].mean()
    rows = []
    for name, r in der.iterrows():
        if name not in cen.index:
            continue
        c = cen.loc[name]
        a = r.address
        rows.append({"b": int(r.bid), "a": "" if pd.isna(a) else str(a),
                     "x": round(c.x, 1), "y": round(c.y, 1), "z": round(c.z, 1),
                     "az": round(float(r.azimuth_deg), 1),
                     "ti": round(float(r.tilt_deg), 1),
                     "ar": round(float(r.area_m2), 1),
                     "kw": round(float(r.kwh_m2), 1),
                     "sl": round(float(r.shading_loss_pct), 1),
                     "rn": round(float(r.wdr_l_m2), 1),
                     "hw": int(round(float(r.hours_wet))),
                     "sp": int(round(float(r.longest_wet_spell_h))),
                     "mi": round(float(r.moss_index), 2),
                     "mb": str(r.moss_band),
                     "pk": round(float(r.pv_kwp), 1),
                     "py": int(round(float(r.pv_yield_kwh))),
                     "pb": str(r.pv_band),
                     "ro": int(round(float(r.runoff_l))),
                     "hv": int(round(float(r.harvest_l))),
                     "uv": round(float(r.uv_kwh_m2), 1),
                     "cb": str(r.coating_band),
                     "vf": round(float(r.valid_frac), 3)})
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
    der, stats = rf_derive.build(a.tag)
    der.to_csv(RES / f"{a.tag}_derived.csv")

    pat = pd.read_csv(RES / f"{a.tag}_patches.csv")
    pat = pat[pat.kind == "roof"]
    import validity                                        # noqa: E402
    pat = validity.drop_buried(pat)
    print(f"{len(pat):,} valid roof patches on {pat.bid.nunique()} buildings")

    render(rf, pat, der, RES / f"{a.tag}_neighbourhood.png")
    print(f"  -> {a.tag}_neighbourhood.png")

    stack = []
    for spec in LAYERS:
        vals = layer_values(rf, pat, der, spec)
        lo, hi = scale(vals, spec.get("fixed"))
        stack.append((spec, vals, (lo, hi)))
        n_bad = int((~np.isfinite(vals)).sum())
        print(f"  layer {spec['id']:5s} {lo:9,.1f} – {hi:9,.1f} {spec['unit']:<18s}"
              f" {n_bad:,} faces with no data")

    tm = tree_mesh(rf)
    print(f"  trees: {len(rf.trees):,} -> {len(tm.faces):,} faces")

    roofs = unmerged_roofs(rf)
    base = colours(stack[0][1], LAYERS[0]["cmap"], *stack[0][2])
    mb = write_glb(rf, roofs, base, RES / f"{a.tag}_scene.glb", trees=tm)
    print(f"  -> {a.tag}_scene.glb  {mb:.1f} MB  "
          f"({len(roofs.faces):,} roof faces, unmerged)")

    nb = write_layers(stack, RES / f"{a.tag}_layers.bin",
                      RES / f"{a.tag}_layers.json")
    print(f"  -> {a.tag}_layers.bin  {nb/1024:.0f} KB  "
          f"({len(stack)} layers x {len(roofs.faces):,} faces)")
    print(f"  -> {a.tag}_layers.json")

    n = write_roofs_json(der, pat, RES / f"{a.tag}_roofs.json")
    print(f"  -> {a.tag}_roofs.json  {n:,} roof planes (click-to-inspect)")

    html = (HERE / "viewer_index.html").read_text(encoding="utf-8")
    (RES / "index.html").write_text(html.replace("__TAG__", a.tag), encoding="utf-8")
    print("  -> index.html")
    print("")
    print(f"To see it:   cd {RES}")
    print("             python -m http.server 8777")
    print("             open http://127.0.0.1:8777/index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
