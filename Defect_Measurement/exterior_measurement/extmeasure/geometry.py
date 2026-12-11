"""Metric geometry for the Mapillary street view (camera.json + assessor footprint).

The world ray of pixel (x, y) is  (x - W/2 + 0.5)*rt - (y - H/2 + 0.5)*up + f_px*fw
(east, north, up). Cast along a column, the ray meets the footprint polygon:
  near hit  = the front wall the camera sees
  far hit   = the back wall
A point at row y in that column, at horizontal distance d, is at height
  CAM_H + d * tan(elevation(y))  above the ground under the camera.

Improvements over the baseline (data/measure.py):
  - the ridge sits roughly midway between front and back wall, so it uses the
    MIDDLE distance (near+far)/2, not the front wall (baseline read ridges low)
  - camera height is estimated per house from the visible wall base when the
    base is not hidden, instead of always assuming 2.5 m
"""
import math

import numpy as np
import shapely

CAM_H_DEFAULT = 2.5          # car rig; README: not known exactly
CAM_H_RANGE = (1.6, 3.6)


class StreetCamera:
    def __init__(self, cam):
        self.cam = cam
        self.fw, self.rt, self.up = (np.array(cam[k], float) for k in ("fw", "rt", "up"))
        self.W, self.H, self.f = cam["W"], cam["H"], cam["f_px"]
        self.E, self.N = cam["camera_E"], cam["camera_N"]
        self.poly = shapely.from_wkt(cam["footprint_wkt"])

    def ray(self, x, y):
        X, Y = x - self.W / 2 + 0.5, y - self.H / 2 + 0.5
        return X * self.rt - Y * self.up + self.f * self.fw

    def elev(self, x, y):
        v = self.ray(x, y)
        return math.atan2(v[2], math.hypot(v[0], v[1]))

    def hits(self, x, reach=120.0):
        """Horizontal distances along column x to where the ray crosses the
        footprint boundary, sorted (near ... far); [] if it misses."""
        v = self.ray(x, self.H / 2)
        az = np.array([v[0], v[1]])
        az /= np.linalg.norm(az)
        seg = shapely.LineString([(self.E, self.N), (self.E + az[0] * reach, self.N + az[1] * reach)])
        hit = seg.intersection(self.poly.boundary)
        if hit.is_empty:
            return []
        pts = [hit] if hit.geom_type == "Point" else [g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"]
        return sorted(math.hypot(p.x - self.E, p.y - self.N) for p in pts)

    def height_at(self, x, y, d, cam_h):
        return cam_h + d * math.tan(self.elev(x, y))

    def ground_point(self, x, d):
        """World (E, N) of the point at horizontal distance d along column x."""
        v = self.ray(x, self.H / 2)
        az = np.array([v[0], v[1]]) / math.hypot(v[0], v[1])
        return self.E + az[0] * d, self.N + az[1] * d

    def footprint_visible_width(self):
        """Front width the camera should see: distance between the footprint's
        two outermost corners as seen from the camera (smallest and largest
        bearing). This is the truth the measured front width is compared with."""
        poly = self.poly if self.poly.geom_type == "Polygon" else max(self.poly.geoms, key=lambda g: g.area)
        xs, ys = poly.exterior.xy
        f = np.array([self.fw[0], self.fw[1]]) / math.hypot(self.fw[0], self.fw[1])
        r = np.array([f[1], -f[0]])                 # right, in the ground plane
        dx, dy = np.array(xs) - self.E, np.array(ys) - self.N
        bearing = np.arctan2(dx * r[0] + dy * r[1], dx * f[0] + dy * f[1])
        i, j = int(np.argmin(bearing)), int(np.argmax(bearing))
        return float(math.hypot(xs[i] - xs[j], ys[i] - ys[j]))

    def footprint_in_view(self, margin_deg=1.0):
        """False when the house is wider than the photo (cut at an image edge) -
        then its front width can't be measured from this view."""
        poly = self.poly if self.poly.geom_type == "Polygon" else max(self.poly.geoms, key=lambda g: g.area)
        xs, ys = poly.exterior.xy
        f = np.array([self.fw[0], self.fw[1]]) / math.hypot(self.fw[0], self.fw[1])
        r = np.array([f[1], -f[0]])
        dx, dy = np.array(xs) - self.E, np.array(ys) - self.N
        b = np.degrees(np.arctan2(dx * r[0] + dy * r[1], dx * f[0] + dy * f[1]))
        return bool(np.abs(b).max() < self.cam.get("hfov_deg", 70) / 2 - margin_deg)

    def estimate_cam_h(self, columns):
        """Camera height from the wall base: the base is on the ground, so
        0 = cam_h + d*tan(elev_base). columns: list of (x, base_row, d).
        Only bases clearly below the horizon count; median, clamped."""
        vals = []
        for x, yb, d in columns:
            e = self.elev(x, yb)
            if e < -math.radians(2):
                vals.append(-d * math.tan(e))
        if len(vals) < 5:
            return None
        h = float(np.median(vals))
        return h if CAM_H_RANGE[0] <= h <= CAM_H_RANGE[1] else None
