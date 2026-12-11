"""Parametric building solids, and the patch grids irradiance is solved on.

Why parametric rather than the raw photogrammetry mesh: an eave is a 0.3-0.6 m
feature, and ground-level MVS resolves roof edges badly -- it smears the
overhang into the wall or produces a ragged fringe. Shading computed on that
geometry would look confident and be wrong. So photogrammetry supplies the
dimensions it measures well (footprint, wall height, roof pitch, azimuth) and
the shading features are placed explicitly at measured depths.

Radiance and every other radiation engine needs watertight solids anyway; raw
MVS output is not admissible input.

Everything is in local ENU metres: +x east, +y north, +z up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from geo import normal_to_azimuth_tilt


@dataclass
class Surface:
    """One planar face, with the patch grid the solver samples."""
    label: str
    kind: str                      # wall | roof | gable | soffit | porch_roof
    vertices: np.ndarray           # (n,3) polygon, CCW seen from outside
    normal: np.ndarray             # (3,) unit, outward
    patches: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    patch_area: float = 0.0

    @property
    def azimuth_tilt(self):
        return normal_to_azimuth_tilt(self.normal)

    @property
    def area(self) -> float:
        v = self.vertices
        return float(0.5 * np.linalg.norm(
            np.cross(v[1:-1] - v[0], v[2:] - v[0]).sum(axis=0)))


def _grid_polygon(verts: np.ndarray, normal: np.ndarray, step: float):
    """Sample a planar polygon on a regular grid, returned as 3D points.

    Points sit slightly proud of the surface (1 mm along the normal) so rays
    cast from them do not immediately re-hit their own face.
    """
    origin = verts[0]
    # pick the longest edge as the in-plane axis -- polygons can carry repeated
    # or near-coincident vertices (a gable apex, a clipped corner) and taking
    # verts[1]-verts[0] blindly then divides by zero
    edges = verts - origin
    lens = np.linalg.norm(edges, axis=1)
    k = int(np.argmax(lens))
    if lens[k] < 1e-9:
        return np.asarray([origin + normal * 1e-3]), 0.0
    e1 = edges[k] / lens[k]
    e2 = np.cross(normal, e1)
    n2 = np.linalg.norm(e2)
    if n2 < 1e-9:
        return np.asarray([origin + normal * 1e-3]), 0.0
    e2 /= n2

    uv = np.c_[(verts - origin) @ e1, (verts - origin) @ e2]
    umin, vmin = uv.min(0)
    umax, vmax = uv.max(0)

    nu = max(1, int(np.ceil((umax - umin) / step)))
    nv = max(1, int(np.ceil((vmax - vmin) / step)))
    us = umin + (np.arange(nu) + 0.5) * (umax - umin) / nu
    vs = vmin + (np.arange(nv) + 0.5) * (vmax - vmin) / nv
    U, V = np.meshgrid(us, vs, indexing="ij")
    pts_uv = np.c_[U.ravel(), V.ravel()]

    from matplotlib.path import Path as MplPath
    inside = MplPath(uv).contains_points(pts_uv, radius=1e-9)
    pts_uv = pts_uv[inside]
    if len(pts_uv) == 0:                      # sliver face -- use its centroid
        pts_uv = uv.mean(0, keepdims=True)

    pts = origin + pts_uv[:, :1] * e1 + pts_uv[:, 1:2] * e2
    cell = ((umax - umin) / nu) * ((vmax - vmin) / nv)
    return pts + normal * 1e-3, cell


@dataclass
class Building:
    """Rectangular mass, gable roof, eave overhang on all four sides.

    ridge_azimuth is the compass bearing the ridge line runs along; the two
    roof planes then face ridge_azimuth +/- 90.
    """
    name: str
    centre: tuple[float, float] = (0.0, 0.0)
    length: float = 11.0           # along the ridge
    width: float = 9.0             # across the ridge
    wall_height: float = 2.6       # ground to eave
    roof_pitch_deg: float = 45.0
    ridge_azimuth: float = 90.0
    eave_depth: float = 0.6        # horizontal overhang beyond the wall
    ground_z: float = 0.0

    def _frame(self):
        a = np.radians(self.ridge_azimuth)
        along = np.array([np.sin(a), np.cos(a), 0.0])           # ridge direction
        across = np.array([np.sin(a + np.pi / 2), np.cos(a + np.pi / 2), 0.0])
        return along, across

    def surfaces(self, patch_step: float = 0.25) -> list[Surface]:
        along, across = self._frame()
        c = np.array([self.centre[0], self.centre[1], self.ground_z])
        L, W, H = self.length / 2, self.width / 2, self.wall_height
        rise = (self.width / 2) * np.tan(np.radians(self.roof_pitch_deg))
        ridge_z = H + rise

        def P(u, v, z):
            return c + along * u + across * v + np.array([0, 0, z])

        out: list[Surface] = []

        # four walls
        walls = [("wall_A", +W, +across), ("wall_B", -W, -across)]
        for label, v, n in walls:
            verts = np.array([P(-L, v, 0), P(+L, v, 0), P(+L, v, H), P(-L, v, H)])
            out.append(Surface(f"{self.name}_{label}", "wall", verts, n / np.linalg.norm(n)))
        for label, u, n in [("wall_C", +L, +along), ("wall_D", -L, -along)]:
            verts = np.array([P(u, -W, 0), P(u, +W, 0), P(u, +W, H), P(u, -W, H)])
            out.append(Surface(f"{self.name}_{label}", "wall", verts, n / np.linalg.norm(n)))

        # gable triangles above the end walls. ridge_z is recomputed below to
        # include the eave, so use the same value the mesh uses.
        gable_ridge_z = H + (W + self.eave_depth) * np.tan(np.radians(self.roof_pitch_deg))
        for label, u, n in [("gable_C", +L, +along), ("gable_D", -L, -along)]:
            verts = np.array([P(u, -W, H), P(u, +W, H), P(u, 0, gable_ridge_z)])
            out.append(Surface(f"{self.name}_{label}", "gable", verts, n / np.linalg.norm(n)))

        # Eave detail. Modelled as the standard residential construction: a
        # horizontal soffit running out from the wall top to the fascia, with
        # the roof plane starting above the fascia. The blocking edge is then
        # the soffit's outer edge at wall-top height -- which is exactly the
        # classic overhang the profile-angle rule describes.
        #
        # (Continuing the roof plane straight through the wall instead, as if
        # the rafter tails were exposed, drops the blocking edge below the wall
        # top and buries the whole upper wall in permanent shadow. That is a
        # real but uncommon detail, and it is not what the eave sensitivity
        # figures assume.)
        pitch = np.radians(self.roof_pitch_deg)
        over_h = self.eave_depth
        ridge_z = H + (W + over_h) * np.tan(pitch)

        for label, s in [("soffit_A", +1), ("soffit_B", -1)]:
            v_in, v_out = s * W, s * (W + over_h)
            verts = np.array([P(-L - over_h, v_in, H), P(+L + over_h, v_in, H),
                              P(+L + over_h, v_out, H), P(-L - over_h, v_out, H)])
            out.append(Surface(f"{self.name}_{label}", "soffit", verts,
                               np.array([0.0, 0.0, -1.0])))

        for label, s in [("roof_A", +1), ("roof_B", -1)]:
            eave_v = s * (W + over_h)
            verts = np.array([
                P(-L - over_h, eave_v, H), P(+L + over_h, eave_v, H),
                P(+L + over_h, 0, ridge_z), P(-L - over_h, 0, ridge_z)])
            n = (across * s * np.cos(pitch) + np.array([0, 0, 1]) * np.sin(pitch))
            out.append(Surface(f"{self.name}_{label}", "roof", verts, n / np.linalg.norm(n)))

        for s in out:
            s.patches, s.patch_area = _grid_polygon(s.vertices, s.normal, patch_step)
        return out

    def mesh(self) -> trimesh.Trimesh:
        """Watertight-ish occluder solid: walls, gables and the overhanging roof.

        Used only for ray occlusion, so small non-manifold seams at the eave are
        harmless -- what matters is that the overhang is present at its real
        depth and blocks rays.
        """
        along, across = self._frame()
        c = np.array([self.centre[0], self.centre[1], self.ground_z])
        L, W, H = self.length / 2, self.width / 2, self.wall_height
        pitch = np.radians(self.roof_pitch_deg)
        over = self.eave_depth
        Lo, Wo = L + over, W + over
        ridge_z = H + Wo * np.tan(pitch)

        def P(u, v, z):
            return c + along * u + across * v + np.array([0, 0, z])

        V = np.array([
            P(-L, -W, 0), P(+L, -W, 0), P(+L, +W, 0), P(-L, +W, 0),          # 0-3   base
            P(-L, -W, H), P(+L, -W, H), P(+L, +W, H), P(-L, +W, H),          # 4-7   wall top
            P(-Lo, -Wo, H), P(+Lo, -Wo, H), P(+Lo, +Wo, H), P(-Lo, +Wo, H),  # 8-11  fascia
            P(-Lo, 0, ridge_z), P(+Lo, 0, ridge_z),                          # 12-13 ridge (roof)
            P(-L, 0, ridge_z), P(+L, 0, ridge_z),                            # 14-15 gable apex
        ])
        # The gable walls sit at +/-L and the roof overhangs them out to +/-Lo,
        # with a rake soffit between -- the same detail as the eave, turned 90
        # degrees. Putting the gable at +/-Lo instead (flush gable) buries the
        # gable surface inside the occluder and reports it as 100% shaded.
        F = [
            [0, 2, 1], [0, 3, 2],                                   # floor
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],             # four walls
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            [5, 6, 15], [7, 4, 14],                                 # gable walls at +/-L
            [4, 5, 9], [4, 9, 8], [6, 7, 11], [6, 11, 10],          # eave soffits
            [5, 6, 10], [5, 10, 9], [7, 4, 8], [7, 8, 11],          # rake soffits
            [8, 9, 13], [8, 13, 12],                                # roof plane, -across
            [10, 11, 12], [10, 12, 13],                             # roof plane, +across
        ]
        m = trimesh.Trimesh(vertices=V, faces=np.array(F), process=True)
        m.fix_normals()
        return m


def tree(position, height=9.0, canopy_radius=3.0, trunk_frac=0.35,
         sections=12) -> trimesh.Trimesh:
    """Crude tree occluder: trunk cylinder plus an ellipsoid canopy.

    Canopy transmittance is applied in the solver, not the geometry -- a solid
    canopy that passes a fraction of rays is closer to reality than a hollow
    one, and far cheaper than modelling leaves.
    """
    x, y = position[0], position[1]
    z0 = position[2] if len(position) > 2 else 0.0
    trunk_h = height * trunk_frac
    trunk = trimesh.creation.cylinder(radius=max(0.12, canopy_radius * 0.09),
                                      height=trunk_h, sections=sections)
    trunk.apply_translation([x, y, z0 + trunk_h / 2])
    crown_h = height - trunk_h
    crown = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    crown.apply_scale([canopy_radius, canopy_radius, crown_h / 2])
    crown.apply_translation([x, y, z0 + trunk_h + crown_h / 2])
    return trimesh.util.concatenate([trunk, crown])


def ground_plane(centre=(0, 0), size=120.0, z=0.0) -> trimesh.Trimesh:
    g = trimesh.creation.box(extents=[size, size, 0.05])
    g.apply_translation([centre[0], centre[1], z - 0.025])
    return g
