"""Geometry for the modelling tools: push/pull, drawing, snapping, picking rays and the sun."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient


# =========================================================================== footprints
def _rings(poly: Polygon) -> list:
    poly = orient(poly, 1.0)
    return [np.asarray(r.coords)[:-1, :2] for r in [poly.exterior, *poly.interiors]]


def edge_geometry(poly: Polygon, ring: int, edge: int):
    """(start, end, outward unit normal) of one wall of the footprint, in plan."""
    pts = _rings(poly)[ring]
    p, q = pts[edge % len(pts)], pts[(edge + 1) % len(pts)]
    d = q - p
    n = np.array([d[1], -d[0]]) / np.linalg.norm(d)  # outward for CCW shells and CW holes
    return p, q, n


def nearest_edge(poly: Polygon, xy) -> tuple:
    """(ring, edge) of the wall closest to plan point *xy* (ring 0 = outside, 1.. = courtyards)."""
    xy = np.asarray(xy, float)[:2]
    best, best_d = (0, 0), math.inf
    for ri, pts in enumerate(_rings(poly)):
        q = np.roll(pts, -1, axis=0)
        d = q - pts
        t = np.clip(np.einsum("ij,ij->i", xy - pts, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
        dist = np.linalg.norm(pts + t[:, None] * d - xy, axis=1)
        i = int(np.argmin(dist))
        if dist[i] < best_d:
            best, best_d = (ri, i), dist[i]
    return best


def _tidy(geom) -> Polygon:
    polys = [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and g.area > 1e-9]
    if not polys:
        return Polygon()
    poly = max(polys, key=lambda g: g.area)
    return orient(shapely.simplify(poly, 1e-7, preserve_topology=True), 1.0)  # drops collinear corners


def push_pull_polygon(poly: Polygon, ring: int, edge: int, distance: float) -> Polygon:
    """Move one wall of a footprint outwards (distance > 0) or inwards (< 0), like extruding that face."""
    if abs(distance) < 1e-9:
        return orient(poly, 1.0)
    p, q, n = edge_geometry(poly, ring, edge)
    off = n * distance
    strip = Polygon([p, q, q + off, p + off]).buffer(0)
    out = _tidy(poly.union(strip) if distance > 0 else poly.difference(strip))
    if out.is_empty or out.area < 1e-6:
        raise ValueError("That would remove the whole building.")
    return out


def regular_polygon(center, radius: float, sides: int = 24, start_deg: float = 0.0) -> Polygon:
    """A circle drawn as a regular polygon (SketchUp draws circles the same way), counter-clockwise."""
    if radius <= 0 or sides < 3:
        raise ValueError("A circle needs a radius above 0 and at least 3 sides.")
    a = np.radians(start_deg) + np.arange(int(sides)) * (2 * np.pi / int(sides))
    cx, cy = float(center[0]), float(center[1])
    return Polygon(np.column_stack([cx + radius * np.cos(a), cy + radius * np.sin(a)]))


def rectangle(a, b) -> Polygon:
    (x0, y0), (x1, y1) = a[:2], b[:2]
    return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def rotate_xy(points, angle_deg: float, origin) -> np.ndarray:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    rel = np.asarray(points, float)[:, :2] - np.asarray(origin, float)[:2]
    return np.column_stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]]) + np.asarray(origin)[:2]


def snap_point(xy, grid: float = 0.0, vertices=None, radius: float = 0.5) -> tuple:
    """Snap a plan point to the nearest existing corner (within *radius*), else to the grid."""
    xy = np.asarray(xy, float)[:2]
    if vertices is not None and len(vertices):
        v = np.asarray(vertices, float)[:, :2]
        d = np.linalg.norm(v - xy, axis=1)
        i = int(np.argmin(d))
        if d[i] <= radius:
            return float(v[i, 0]), float(v[i, 1])
    if grid > 0:
        xy = np.round(xy / grid) * grid
    return float(xy[0]), float(xy[1])


# =========================================================================== picking maths
def ray_plane_z(origin, direction, z: float):
    """Where a ray hits the horizontal plane at height *z* (None if it never does)."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    if abs(d[2]) < 1e-12:
        return None
    t = (z - o[2]) / d[2]
    return None if t <= 0 else o + t * d


def line_ray_param(line_point, line_dir, ray_origin, ray_dir) -> float:
    """Parameter t of the point on the line (point + t*dir) closest to the ray; for push/pull drags."""
    u, v = np.asarray(line_dir, float), np.asarray(ray_dir, float)
    w0 = np.asarray(line_point, float) - np.asarray(ray_origin, float)
    a, b, c = u @ u, u @ v, v @ v
    d, e = u @ w0, v @ w0
    denom = a * c - b * b
    if abs(denom) < 1e-12:
        return 0.0
    return float((b * e - c * d) / denom)


# =========================================================================== sun
def shadow_polygon(poly: Polygon, height: float, sun_vec) -> Polygon:
    """Shadow a flat-roofed block casts on the ground it stands on: the footprint swept along the sun rays."""
    s = np.asarray(sun_vec, float)
    if s[2] <= 1e-6 or height <= 0:
        return Polygon()
    off = -s[:2] * (height / s[2])
    parts = [poly, affinity.translate(poly, off[0], off[1])]
    for ring in [poly.exterior, *poly.interiors]:
        c = np.asarray(ring.coords)[:, :2]
        for p, q in zip(c[:-1], c[1:]):
            quad = Polygon([p, q, q + off, p + off])
            if quad.area > 1e-12:
                parts.append(quad.buffer(0))
    return shapely.union_all(parts)


def sun_direction(latitude: float, day_of_year: int, solar_hour: float):
    """Unit vector towards the sun (x = east, y = north, z = up), elevation and azimuth in degrees.

    Uses local solar time (12:00 = sun highest) so no time zone or longitude is needed.
    """
    phi = math.radians(latitude)
    decl = math.radians(23.44) * math.sin(2 * math.pi * (284 + day_of_year) / 365)
    h = math.radians(15.0 * (solar_hour - 12.0))
    sin_alt = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(h)
    alt = math.asin(max(-1.0, min(1.0, sin_alt)))
    az_from_south = math.atan2(math.sin(h), math.cos(h) * math.sin(phi) - math.tan(decl) * math.cos(phi))
    az = (math.degrees(az_from_south) + 180.0) % 360.0
    a = math.radians(az)
    vec = np.array([math.cos(alt) * math.sin(a), math.cos(alt) * math.cos(a), math.sin(alt)])
    return vec, math.degrees(alt), az
