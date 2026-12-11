"""Composable scene geometry: buildings, attachments, vegetation, neighbours.

v1 could only build one rectangular mass with a gable roof. That was enough to
prove self-shading matters, but it cannot express the things that actually
shade a real house: window awnings, dormers, a porch roof, a carport, the
neighbour's garage.

v2 treats the scene as a list of parts. Every part contributes **occluders**
(geometry that blocks light and rain) and optionally **receivers** (surfaces we
compute irradiance on). A window awning is occluder-only. A wall is both.

Footprints are polygons, not rectangles, because that is what building outlines
from satellite imagery and LiDAR actually look like. `from_footprint()` takes a
polygon plus an eave height and a ridge height -- precisely the three things a
LiDAR-derived building model gives you -- and produces walls, roof planes and
the eave overhang.

Everything is in local ENU metres: +x east, +y north, +z up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from building import Surface, _grid_polygon
from geo import normal_to_azimuth_tilt
from raytrace import Ellipsoid


# ----------------------------------------------------------------- helpers
def _poly_normal(v: np.ndarray) -> np.ndarray:
    n = np.cross(v[1] - v[0], v[2] - v[0])
    ln = np.linalg.norm(n)
    if ln < 1e-12:
        raise ValueError("degenerate polygon")
    return n / ln


def _quad(p0, p1, p2, p3, label, kind, flip=False) -> Surface:
    v = np.array([p0, p1, p2, p3], dtype=float)
    n = _poly_normal(v)
    if flip:
        n = -n
        v = v[::-1]
    return Surface(label, kind, v, n)


def _tri(p0, p1, p2, label, kind, flip=False) -> Surface:
    v = np.array([p0, p1, p2], dtype=float)
    n = _poly_normal(v)
    if flip:
        n = -n
        v = v[::-1]
    return Surface(label, kind, v, n)


def _mesh_from_quads(quads) -> trimesh.Trimesh:
    V, F = [], []
    for q in quads:
        i = len(V)
        V.extend(q)
        for k in range(1, len(q) - 1):          # fan-triangulate any polygon
            F.append([i, i + k, i + k + 1])
    m = trimesh.Trimesh(vertices=np.array(V, float), faces=np.array(F), process=False)
    return m


def _signed_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ccw(xy: np.ndarray) -> np.ndarray:
    """Force counter-clockwise winding so outward normals come out outward."""
    return xy if _signed_area(xy) > 0 else xy[::-1]


def oriented_bbox(xy: np.ndarray):
    """Minimum-area rectangle of a footprint. Returns (centre, u, v, half_len, half_wid).

    Used to give an arbitrary polygon a sensible ridge direction for gable and
    hip roofs -- real footprints are rarely perfect rectangles but their roofs
    almost always align with the dominant axis.
    """
    best = None
    for i in range(len(xy)):
        e = xy[(i + 1) % len(xy)] - xy[i]
        ln = np.linalg.norm(e)
        if ln < 1e-9:
            continue
        u = e / ln
        v = np.array([-u[1], u[0]])
        pu, pv = xy @ u, xy @ v
        area = (pu.max() - pu.min()) * (pv.max() - pv.min())
        if best is None or area < best[0]:
            cu, cv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
            best = (area, u, v, (pu.max() - pu.min()) / 2, (pv.max() - pv.min()) / 2,
                    cu * u + cv * v)
    _, u, v, hl, hw, centre = best
    return centre, u, v, hl, hw


# ----------------------------------------------------------------- the scene
@dataclass
class Part:
    """One piece of the scene."""
    name: str
    receivers: list = field(default_factory=list)   # Surface objects we solve on
    occluders: list = field(default_factory=list)   # (geometry, transmittance)


@dataclass
class Scene:
    name: str = "scene"
    parts: list = field(default_factory=list)

    def add(self, part: Part) -> "Scene":
        self.parts.append(part)
        return self

    # -- what the solver consumes -------------------------------------------
    def surfaces(self, patch_step: float = 0.25) -> list[Surface]:
        out = []
        for p in self.parts:
            for s in p.receivers:
                s.patches, s.patch_area = _grid_polygon(s.vertices, s.normal, patch_step)
                out.append(s)
        return out

    def ground_mesh(self):
        """The ground part's mesh, if any. Needed separately: ground-reflected
        light is the fraction of the hemisphere that SEES ground, which is a
        different question from whether a ray is blocked."""
        g = next((p for p in self.parts if p.name == "ground"), None)
        return g.occluders[0][0] if g else None

    def occluders(self, merge_opaque: bool = True, include_ground: bool = False) -> list:
        """All occluders, with opaque triangle meshes merged into one for speed.

        The ground is excluded by default. Every ray the solver casts for sky or
        beam travels upward -- sky patches all sit above the horizon and the sun
        is only sampled above it -- so a ground plane can never legitimately
        block one. Leaving it in only corrupts the ground-reflected term.
        """
        opaque, other = [], []
        for p in self.parts:
            if p.name == "ground" and not include_ground:
                continue
            for geom, trans in p.occluders:
                if merge_opaque and trans == 0.0 and isinstance(geom, trimesh.Trimesh):
                    opaque.append(geom)
                else:
                    other.append((geom, trans))
        out = []
        if opaque:
            out.append((trimesh.util.concatenate(opaque), 0.0))
        return out + other

    def summary(self) -> str:
        lines = [f"Scene '{self.name}': {len(self.parts)} parts"]
        n_rx = n_oc = 0
        for p in self.parts:
            tag = []
            if p.receivers:
                tag.append(f"{len(p.receivers)} surfaces")
            if p.occluders:
                tag.append(f"{len(p.occluders)} occluders")
            lines.append(f"   {p.name:24s} {', '.join(tag) if tag else 'empty'}")
            n_rx += len(p.receivers)
            n_oc += len(p.occluders)
        lines.append(f"   {'TOTAL':24s} {n_rx} receiving surfaces, {n_oc} occluder groups")
        return "\n".join(lines)


# ----------------------------------------------------------------- builders
def from_footprint(name: str, footprint_xy, eave_height: float,
                   ridge_height: float | None = None, *, roof: str = "gable",
                   ridge_azimuth: float | None = None, eave_depth: float = 0.5,
                   ground_z: float = 0.0, receiving: bool = True) -> Part:
    """Building mass from a footprint polygon and two heights.

    This is the shape a satellite outline plus a LiDAR height model gives you:
    an outline, the height where the walls stop (eave), and the height of the
    ridge. Everything else is derived.

    roof: 'flat', 'gable' or 'hip'.
    """
    xy = ccw(np.asarray(footprint_xy, dtype=float))
    n = len(xy)
    z0, z1 = ground_z, ground_z + eave_height
    rec, occ_quads = [], []

    # ---- walls: one vertical quad per footprint edge
    for i in range(n):
        a, b = xy[i], xy[(i + 1) % n]
        p0 = np.array([a[0], a[1], z0])
        p1 = np.array([b[0], b[1], z0])
        p2 = np.array([b[0], b[1], z1])
        p3 = np.array([a[0], a[1], z1])
        s = _quad(p0, p1, p2, p3, f"{name}_wall{i}", "wall")
        # outward check: normal should point away from the footprint centroid
        if s.normal[:2] @ (((a + b) / 2) - xy.mean(axis=0)) < 0:
            s = _quad(p0, p1, p2, p3, f"{name}_wall{i}", "wall", flip=True)
        if receiving:
            rec.append(s)
        occ_quads.append(s.vertices)

    # ---- floor, so rays cannot leak in from below
    occ_quads.append(np.array([[xy[0, 0], xy[0, 1], z0]] +
                              [[p[0], p[1], z0] for p in xy[1:3]] +
                              [[xy[-1, 0], xy[-1, 1], z0]]))

    centre, u, v, hl, hw = oriented_bbox(xy)

    if roof == "flat" or ridge_height is None:
        deck = np.array([[p[0], p[1], z1] for p in xy[:4]]) if n >= 4 else None
        if deck is not None:
            s = _quad(*deck, f"{name}_roof", "roof")
            if s.normal[2] < 0:
                s = _quad(*deck, f"{name}_roof", "roof", flip=True)
            if receiving:
                rec.append(s)
            occ_quads.append(s.vertices)
    else:
        rise = ridge_height - eave_height
        if ridge_azimuth is not None:
            th = np.radians(ridge_azimuth)
            u = np.array([np.sin(th), np.cos(th)])
            v = np.array([np.cos(th), -np.sin(th)])
            pu, pv = xy @ u, xy @ v
            hl, hw = (pu.ptp()) / 2, (pv.ptp()) / 2
            centre = ((pu.max() + pu.min()) / 2) * u + ((pv.max() + pv.min()) / 2) * v

        over = eave_depth
        Lo, Wo = hl + over, hw + over

        def P(du, dv, z):
            p = centre + u * du + v * dv
            return np.array([p[0], p[1], z])

        # two roof planes from the fascia up to the ridge
        for sgn, tag in ((+1, "A"), (-1, "B")):
            q = [P(-Lo, sgn * Wo, z1), P(+Lo, sgn * Wo, z1),
                 P(+Lo, 0, ground_z + ridge_height), P(-Lo, 0, ground_z + ridge_height)]
            s = _quad(*q, f"{name}_roof{tag}", "roof")
            if s.normal[2] < 0:
                s = _quad(*q, f"{name}_roof{tag}", "roof", flip=True)
            if receiving:
                rec.append(s)
            occ_quads.append(s.vertices)

        # gable triangles (as quads with a doubled apex, so the grid code copes)
        for sgn, tag in ((+1, "C"), (-1, "D")):
            apex = P(sgn * hl, 0, ground_z + ridge_height)
            tri = [P(sgn * hl, -hw, z1), P(sgn * hl, +hw, z1), apex]
            s = _tri(*tri, f"{name}_gable{tag}", "gable")
            if s.normal[:2] @ (u * sgn) < 0:
                s = _tri(*tri, f"{name}_gable{tag}", "gable", flip=True)
            if receiving:
                rec.append(s)
            occ_quads.append(s.vertices)

        # horizontal soffits closing the overhang -- these are the blocking edge
        for sgn in (+1, -1):
            occ_quads.append(np.array([P(-Lo, sgn * hw, z1), P(+Lo, sgn * hw, z1),
                                       P(+Lo, sgn * Wo, z1), P(-Lo, sgn * Wo, z1)]))
            occ_quads.append(np.array([P(sgn * hl, -Wo, z1), P(sgn * hl, +Wo, z1),
                                       P(sgn * Lo, +Wo, z1), P(sgn * Lo, -Wo, z1)]))

    return Part(name, rec, [(_mesh_from_quads(occ_quads), 0.0)])


def awning(name: str, anchor_xyz, azimuth: float, width: float, depth: float,
           *, tilt: float = 0.0, receiving: bool = False) -> Part:
    """A window awning or canopy projecting from a wall.

    anchor_xyz: midpoint of the awning's attachment line on the wall
    azimuth:    which way the wall faces, degrees true north
    width:      along the wall
    depth:      how far it projects
    tilt:       degrees it drops over its depth (0 = horizontal)
    """
    a = np.radians(azimuth)
    out = np.array([np.sin(a), np.cos(a), 0.0])          # away from the wall
    along = np.array([np.cos(a), -np.sin(a), 0.0])       # along the wall
    c = np.asarray(anchor_xyz, dtype=float)
    drop = depth * np.tan(np.radians(tilt))
    q = [c - along * width / 2,
         c + along * width / 2,
         c + along * width / 2 + out * depth - np.array([0, 0, drop]),
         c - along * width / 2 + out * depth - np.array([0, 0, drop])]
    top = _quad(*q, f"{name}_top", "awning")
    if top.normal[2] < 0:
        top = _quad(*q, f"{name}_top", "awning", flip=True)
    return Part(name, [top] if receiving else [], [(_mesh_from_quads([top.vertices]), 0.0)])


def porch_roof(name: str, corner_xy, azimuth: float, width: float, depth: float,
               height: float, *, tilt: float = 5.0, receiving: bool = True) -> Part:
    """A porch, carport or deck roof: a slab standing off the wall.

    Same geometry as an awning but larger, lower and usually a receiver in its
    own right -- these are surfaces that get wet and stay dark.
    """
    p = awning(name, (corner_xy[0], corner_xy[1], height), azimuth, width, depth,
               tilt=tilt, receiving=receiving)
    p.name = name
    return p


def dormer(name: str, centre_xy, azimuth: float, width: float, height: float,
           depth: float, base_z: float, *, receiving: bool = True) -> Part:
    """A dormer box projecting from a roof plane.

    Modelled as a small gabled mass: it shades the roof either side of it and
    its own face is a receiving surface.
    """
    return from_footprint(
        name,
        _rect_footprint(centre_xy, azimuth, width, depth),
        eave_height=height, ridge_height=height + 0.6 * width,
        roof="gable", ridge_azimuth=(azimuth + 90) % 360,
        eave_depth=0.15, ground_z=base_z, receiving=receiving)


def chimney(name: str, centre_xy, size: float, top_z: float,
            base_z: float = 0.0) -> Part:
    """A chimney or vent stack. Occluder only -- small but casts a long shadow."""
    return from_footprint(name, _rect_footprint(centre_xy, 0.0, size, size),
                          eave_height=top_z - base_z, ridge_height=None,
                          roof="flat", ground_z=base_z, receiving=False)


def neighbour(name: str, footprint_xy, height: float, ground_z: float = 0.0) -> Part:
    """A neighbouring building. Blocks light; we do not compute irradiance on it."""
    return from_footprint(name, footprint_xy, eave_height=height,
                          ridge_height=None, roof="flat",
                          ground_z=ground_z, receiving=False)


def vegetation(name: str, position, height: float, canopy_radius: float,
               *, transmittance: float = 0.15, trunk_frac: float = 0.35) -> Part:
    """A tree canopy as an analytic ellipsoid with a transmittance.

    From a LiDAR canopy height model you get exactly these three numbers per
    tree: position, height, and crown radius.
    """
    x, y = position[0], position[1]
    z0 = position[2] if len(position) > 2 else 0.0
    crown_h = height * (1.0 - trunk_frac)
    centre = (x, y, z0 + height * trunk_frac + crown_h / 2)
    radii = (canopy_radius, canopy_radius, crown_h / 2)
    return Part(name, [], [(Ellipsoid(centre, radii), float(transmittance))])


def ground(name: str = "ground", centre=(0, 0), size: float = 200.0,
           z: float = 0.0) -> Part:
    g = trimesh.creation.box(extents=[size, size, 0.05])
    g.apply_translation([centre[0], centre[1], z - 0.025])
    return Part(name, [], [(g, 0.0)])


def _rect_footprint(centre_xy, azimuth: float, length: float, width: float):
    a = np.radians(azimuth)
    u = np.array([np.sin(a), np.cos(a)])
    v = np.array([np.cos(a), -np.sin(a)])
    c = np.asarray(centre_xy, dtype=float)
    hl, hw = length / 2, width / 2
    return np.array([c - u * hl - v * hw, c + u * hl - v * hw,
                     c + u * hl + v * hw, c - u * hl + v * hw])


def rect_building(name: str, centre_xy, length: float, width: float,
                  eave_height: float, ridge_height: float, ridge_azimuth: float,
                  **kw) -> Part:
    """Convenience wrapper: the v1 shape, expressed in the v2 system."""
    return from_footprint(name, _rect_footprint(centre_xy, ridge_azimuth, length, width),
                          eave_height, ridge_height, roof="gable",
                          ridge_azimuth=ridge_azimuth, **kw)
