"""Vectorised ray occlusion against small triangle soups.

Occluder meshes here are tiny -- a parametric house is ~40 triangles, a whole
site with trees a few hundred. At that size a brute-force Moller-Trumbore test
across all triangles at once beats any acceleration structure, and it removes
the rtree/embree dependency, which does not install cleanly on Windows.

Cost is O(rays x triangles), evaluated in chunks to bound memory.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-8


def _triangles(mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tri = np.asarray(mesh.triangles, dtype=np.float64)
    v0 = tri[:, 0, :]
    return v0, tri[:, 1, :] - v0, tri[:, 2, :] - v0


def any_hit(origins: np.ndarray, directions: np.ndarray, mesh,
            t_min: float = 1e-4, t_max: float = np.inf,
            chunk_elems: int = 12_000_000) -> np.ndarray:
    """True where the ray from origins[i] along directions[i] hits the mesh.

    origins and directions broadcast against each other; directions need not be
    normalised, but t_min/t_max are then in units of |direction|.
    """
    origins = np.atleast_2d(np.asarray(origins, dtype=np.float64))
    directions = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    if len(origins) == 1 and len(directions) > 1:
        origins = np.repeat(origins, len(directions), axis=0)
    if len(directions) == 1 and len(origins) > 1:
        directions = np.repeat(directions, len(origins), axis=0)

    v0, e1, e2 = _triangles(mesh)
    n_tri = len(v0)
    n_ray = len(origins)
    out = np.zeros(n_ray, dtype=bool)
    if n_tri == 0:
        return out

    step = max(1, int(chunk_elems // max(1, n_tri)))
    for s in range(0, n_ray, step):
        o = origins[s:s + step, None, :]           # (k,1,3)
        d = directions[s:s + step, None, :]

        pv = np.cross(d, e2[None, :, :])           # (k,m,3)
        det = np.einsum("ijk,jk->ij", pv, e1)
        parallel = np.abs(det) < EPS
        inv_det = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, det))

        tv = o - v0[None, :, :]
        u = np.einsum("ijk,ijk->ij", tv, pv) * inv_det

        qv = np.cross(tv, e1[None, :, :])
        v = np.einsum("ijk,ijk->ij", d, qv) * inv_det

        t = np.einsum("ijk,jk->ij", qv, e2) * inv_det

        hit = (~parallel) & (u >= -EPS) & (v >= -EPS) & (u + v <= 1 + EPS) \
            & (t > t_min) & (t < t_max)
        out[s:s + step] = hit.any(axis=1)
    return out


def visibility_fraction(origins: np.ndarray, directions: np.ndarray, mesh,
                        **kw) -> np.ndarray:
    """Fraction of the given directions that escape, per origin.

    origins (n,3) x directions (m,3) -> (n,) in [0,1]. Used for sky view
    factors: pass a cosine-weighted hemisphere sample and the result is the
    view factor directly.
    """
    n, m = len(origins), len(directions)
    o = np.repeat(origins, m, axis=0)
    d = np.tile(directions, (n, 1))
    blocked = any_hit(o, d, mesh, **kw).reshape(n, m)
    return 1.0 - blocked.mean(axis=1)


def cosine_hemisphere(normal: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    """Cosine-weighted directions about a normal.

    Cosine weighting is what makes a plain mean of the escape fraction equal
    the view factor -- no extra weighting needed downstream.
    """
    rng = np.random.default_rng(seed)
    u1, u2 = rng.random(n_samples), rng.random(n_samples)
    r, th = np.sqrt(u1), 2 * np.pi * u2
    local = np.c_[r * np.cos(th), r * np.sin(th), np.sqrt(np.clip(1 - u1, 0, 1))]

    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(helper, n)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return local[:, 0:1] * t1 + local[:, 1:2] * t2 + local[:, 2:3] * n


class Ellipsoid:
    """Analytic ellipsoid occluder -- the right shape for a tree canopy.

    A meshed canopy costs hundreds of triangles each and dominates the ray
    budget; the closed-form test is exact and costs one quadratic per ray.
    Exposes .triangles as empty so it can sit in the same occluder lists, but
    any_hit dispatches to its own intersect().
    """

    def __init__(self, centre, radii):
        self.centre = np.asarray(centre, dtype=float)
        self.radii = np.asarray(radii, dtype=float)

    def intersect(self, origins, directions, t_min=1e-4):
        o = (np.asarray(origins, float) - self.centre) / self.radii
        d = np.asarray(directions, float) / self.radii
        a = np.einsum("ij,ij->i", d, d)
        b = 2.0 * np.einsum("ij,ij->i", o, d)
        c = np.einsum("ij,ij->i", o, o) - 1.0
        disc = b * b - 4 * a * c
        hit = disc > 0
        if not hit.any():
            return hit
        sq = np.sqrt(np.where(hit, disc, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-b - sq) / (2 * a)
            t2 = (-b + sq) / (2 * a)
        return hit & ((t1 > t_min) | (t2 > t_min))


def occlude(origins, directions, occluder, **kw):
    """Dispatch to the analytic test for Ellipsoid, triangle test otherwise."""
    if isinstance(occluder, Ellipsoid):
        return occluder.intersect(origins, directions)
    return any_hit(origins, directions, occluder, **kw)


class EllipsoidSet:
    """Many ellipsoids tested in one vectorised pass.

    A neighbourhood carries thousands of tree crowns. Handing the solver one
    Ellipsoid per tree makes it loop in Python thousands of times per surface,
    which dominates everything else. This tests all of them at once:
    (n_rays x n_ellipsoids) arithmetic, one quadratic each, no Python loop.
    """

    def __init__(self, centres, radii):
        self.c = np.atleast_2d(np.asarray(centres, dtype=float))   # (m,3)
        self.r = np.atleast_2d(np.asarray(radii, dtype=float))     # (m,3)
        self.lo = (self.c - self.r).min(axis=0)
        self.hi = (self.c + self.r).max(axis=0)

    def __len__(self):
        return len(self.c)

    def intersect(self, origins, directions, t_min=1e-4, chunk=200_000):
        o = np.atleast_2d(np.asarray(origins, dtype=float))
        d = np.atleast_2d(np.asarray(directions, dtype=float))
        n = len(o)
        out = np.zeros(n, dtype=bool)
        if len(self.c) == 0:
            return out
        step = max(1, chunk // max(1, len(self.c)))
        for s in range(0, n, step):
            oo = o[s:s + step, None, :] - self.c[None, :, :]
            dd = d[s:s + step, None, :] / self.r[None, :, :]
            oo = oo / self.r[None, :, :]
            a = np.einsum("ijk,ijk->ij", dd, dd)
            b = 2.0 * np.einsum("ijk,ijk->ij", oo, dd)
            c = np.einsum("ijk,ijk->ij", oo, oo) - 1.0
            disc = b * b - 4 * a * c
            ok = disc > 0
            if not ok.any():
                continue
            sq = np.sqrt(np.where(ok, disc, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-b - sq) / (2 * a)
                t2 = (-b + sq) / (2 * a)
            out[s:s + step] = (ok & ((t1 > t_min) | (t2 > t_min))).any(axis=1)
        return out


def _occlude_dispatch(origins, directions, occluder, **kw):
    if isinstance(occluder, (Ellipsoid, EllipsoidSet)) or hasattr(occluder, "intersect"):
        return occluder.intersect(origins, directions)
    return any_hit(origins, directions, occluder, **kw)


occlude = _occlude_dispatch
