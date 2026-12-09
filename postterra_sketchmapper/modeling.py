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


# =========================================================================== curves
def arc_steps(sweep_rad: float, per_turn: int = 24) -> int:
    """How many straight pieces an arc of *sweep_rad* is drawn with: as fine as a circle of *per_turn* sides."""
    return max(2, int(math.ceil(abs(sweep_rad) / (2 * math.pi) * max(int(per_turn), 3) - 1e-9)))


def _turn(v, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def tangent_arc(start, tangent, end, per_turn: int = 24):
    """An arc from *start* to *end* that leaves *start* along *tangent*, so it carries on smoothly from the side
    drawn before. Returns (the points after *start*, the last one *end*; the direction it arrives in; its radius).
    Straight when *end* lies dead ahead, or so far behind that no sensible arc fits."""
    p, e = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    t = np.asarray(tangent, float)[:2]
    t = t / max(float(np.linalg.norm(t)), 1e-12)
    c = e - p
    length = float(np.linalg.norm(c))
    if length < 1e-9:
        return np.zeros((0, 2)), t, math.inf
    a = math.atan2(t[0] * c[1] - t[1] * c[0], float(t @ c))  # from the tangent to the chord, + = to the left
    if abs(a) < 1e-6 or abs(a) > math.pi * 0.95:
        return e[None, :], c / length, math.inf
    sweep = 2.0 * a
    r = length / (2.0 * math.sin(a))  # signed: the centre is on the left when it turns left
    centre = p + r * np.array([-t[1], t[0]])
    ang = np.linspace(0.0, sweep, arc_steps(sweep, per_turn) + 1)[1:]
    rel = p - centre
    pts = centre + np.column_stack([np.cos(ang) * rel[0] - np.sin(ang) * rel[1],
                                    np.sin(ang) * rel[0] + np.cos(ang) * rel[1]])
    pts[-1] = e
    return pts, _turn(t, sweep), abs(r)


def bulge_arc(p, q, bulge: float, normal, per_turn: int = 24) -> np.ndarray:
    """The corners strictly between *p* and *q* of an arc whose middle stands *bulge* off the straight line, towards
    *normal* (away from it when *bulge* is negative). Empty when there is no bulge."""
    p, q = np.asarray(p, float)[:2], np.asarray(q, float)[:2]
    length = float(np.linalg.norm(q - p))
    s = float(bulge)
    if abs(s) < 1e-6 or length < 1e-9:
        return np.zeros((0, 2))
    n = np.asarray(normal, float)[:2]
    n = n / max(float(np.linalg.norm(n)), 1e-12) * math.copysign(1.0, s)
    s = abs(s)
    radius = (length * length / 4.0 + s * s) / (2.0 * s)
    top = (p + q) / 2.0 + n * s  # the middle of the arc
    centre = top - n * radius
    sweep = 4.0 * math.atan2(2.0 * s, length)
    rel_p, rel_top = p - centre, top - centre
    direction = math.copysign(1.0, rel_p[0] * rel_top[1] - rel_p[1] * rel_top[0])  # p turns towards the top
    k = arc_steps(sweep, per_turn)
    k += k % 2  # an even count puts a corner right at the middle: the bulge is exactly as typed
    return np.array([centre + _turn(rel_p, direction * sweep * i / k) for i in range(1, k)])


def bend_edge(poly: Polygon, ring: int, edge: int, bulge: float, per_turn: int = 24) -> Polygon:
    """The footprint with one wall bent into an arc: its middle *bulge* metres out (in, when negative). The walls
    keep facing outwards; a bend that would make walls cross is refused before anything changes."""
    rings = _rings(poly)
    pts = rings[ring]
    k = edge % len(pts)
    p, q, n = edge_geometry(poly, ring, edge)
    mid = bulge_arc(p, q, bulge, n, per_turn)
    if not len(mid):
        return orient(poly, 1.0)
    rings[ring] = np.vstack([pts[:k + 1], mid, pts[k + 1:]])
    out = Polygon(rings[0], rings[1:])
    # a true bend adds (out) or takes away (in) just the piece between the old wall and the arc; anything else
    # (an arc so deep it wraps round the far walls, or runs into another part of the building) is refused
    piece = Polygon([p, *mid, q]).area
    expected = poly.area + (piece if bulge > 0 else -piece)
    if not out.is_valid or expected < 1e-6 or abs(out.area - expected) > 1e-6 * max(1.0, poly.area):
        raise ValueError("That bend would make the walls cross: bend it less.")
    return orient(out, 1.0)


def corner_turns(ring) -> np.ndarray:
    """How far (degrees) the outline turns at each corner of a closed ring (its first point repeated at the end)."""
    xy = np.asarray(ring, float)[:-1, :2]
    d_in = xy - np.roll(xy, 1, axis=0)
    d_out = np.roll(xy, -1, axis=0) - xy
    turn = np.arctan2(d_out[:, 1], d_out[:, 0]) - np.arctan2(d_in[:, 1], d_in[:, 0])
    return np.degrees(np.abs((turn + np.pi) % (2 * np.pi) - np.pi))


def hard_corners(ring, soft_deg: float = 20.0) -> np.ndarray:
    """Which corners of a closed ring are real corners: the outline turns by *soft_deg* or more there. The small
    turns between the short sides of a curve are soft, like SketchUp's softened edges."""
    return corner_turns(ring) >= float(soft_deg)


def edge_runs(ring, soft_deg: float = 20.0) -> list:
    """The ring's sides (side k runs from corner k to k + 1) in runs that meet at real corners: the many short sides
    of a curve form one run. A ring without a real corner (a circle) is one run."""
    hard = hard_corners(ring, soft_deg)
    n = len(hard)
    if not hard.any():
        return [list(range(n))]
    start = int(np.argmax(hard))
    runs, cur = [], []
    for k in range(n):
        e = (start + k) % n
        cur.append(e)
        if hard[(e + 1) % n]:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


# =========================================================================== ready shapes (the Shapes panel)
SHAPES = (  # key, name, group
    ("square", "Square", "Basic"), ("rectangle", "Rectangle", "Basic"), ("rounded", "Rounded box", "Basic"),
    ("triangle", "Triangle", "Basic"), ("pentagon", "Pentagon", "Basic"), ("hexagon", "Hexagon", "Basic"),
    ("octagon", "Octagon", "Basic"), ("star", "Star", "Basic"), ("plus", "Plus", "Basic"),
    ("circle", "Circle", "Round and curved"), ("oval", "Oval", "Round and curved"),
    ("pill", "Pill", "Round and curved"), ("half", "Half circle", "Round and curved"),
    ("quarter", "Quarter circle", "Round and curved"), ("arch", "Round front", "Round and curved"),
    ("bowed", "Bowed front", "Round and curved"), ("ring", "Round courtyard", "Round and curved"),
    ("lshape", "L shape", "Building plans"), ("ushape", "U shape", "Building plans"),
    ("tshape", "T shape", "Building plans"), ("hshape", "H shape", "Building plans"),
    ("courtyard", "Courtyard", "Building plans"), ("stepped", "Stepped", "Building plans"),
)
SHAPE_NAMES = {k: name for k, name, _g in SHAPES}


def _unit_shape(key: str, per_turn: int):
    """The shape about the origin, roughly one unit across (preset_shape scales and places it)."""
    seg = max(2, int(per_turn) // 4)  # pieces of a rounded corner: as fine as the circles
    if key == "square":
        return box(-0.5, -0.5, 0.5, 0.5)
    if key == "rectangle":
        return box(-0.5, -0.3, 0.5, 0.3)
    if key == "rounded":
        return box(-0.38, -0.23, 0.38, 0.23).buffer(0.12, quad_segs=seg)
    if key in ("triangle", "pentagon", "hexagon", "octagon"):
        sides = {"triangle": 3, "pentagon": 5, "hexagon": 6, "octagon": 8}[key]
        return regular_polygon((0, 0), 0.5, sides, start_deg={3: 90.0, 5: 90.0, 6: 0.0, 8: 22.5}[sides])
    if key == "star":
        a = math.pi / 2 + np.arange(10) * math.pi / 5
        r = np.where(np.arange(10) % 2 == 0, 0.5, 0.2)
        return Polygon(np.column_stack([r * np.cos(a), r * np.sin(a)]))
    if key == "plus":
        return box(-0.5, -0.17, 0.5, 0.17).union(box(-0.17, -0.5, 0.17, 0.5))
    if key == "circle":
        return regular_polygon((0, 0), 0.5, per_turn)
    if key == "oval":
        return affinity.scale(regular_polygon((0, 0), 0.5, per_turn), 1.0, 0.62, origin=(0, 0))
    if key == "pill":
        return shapely.LineString([(-0.3, 0.0), (0.3, 0.0)]).buffer(0.2, quad_segs=seg)
    if key in ("half", "quarter"):
        sweep = math.pi if key == "half" else math.pi / 2
        a = np.linspace(0.0, sweep, arc_steps(sweep, per_turn) + 1)
        return Polygon([(0.0, 0.0), *(np.column_stack([np.cos(a), np.sin(a)]) * 0.5)])
    if key == "arch":
        return box(-0.5, -0.45, 0.5, 0.1).union(regular_polygon((0, 0.1), 0.5, per_turn).intersection(
            box(-0.5, 0.1, 0.5, 0.6)))
    if key == "bowed":
        block = box(-0.5, -0.3, 0.5, 0.3)
        return bend_edge(block, *nearest_edge(block, (0.0, 0.3)), 0.14, per_turn)  # the front (top) wall
    if key == "ring":
        return regular_polygon((0, 0), 0.5, per_turn).difference(regular_polygon((0, 0), 0.24, per_turn))
    if key == "lshape":
        return box(-0.5, -0.5, 0.5, -0.12).union(box(-0.5, -0.5, -0.12, 0.5))
    if key == "ushape":
        return box(-0.5, -0.5, 0.5, 0.5).difference(box(-0.2, -0.1, 0.2, 0.6))
    if key == "tshape":
        return box(-0.5, 0.12, 0.5, 0.5).union(box(-0.18, -0.5, 0.18, 0.12))
    if key == "hshape":
        return box(-0.5, -0.5, 0.5, 0.5).difference(box(-0.18, 0.2, 0.18, 0.6)).difference(
            box(-0.18, -0.6, 0.18, -0.2))
    if key == "courtyard":
        return box(-0.5, -0.5, 0.5, 0.5).difference(box(-0.24, -0.24, 0.24, 0.24))
    if key == "stepped":
        return box(-0.5, -0.5, 0.5, -0.17).union(box(-0.5, -0.5, 0.17, 0.17)).union(box(-0.5, -0.5, -0.17, 0.5))
    raise ValueError(f"There is no ready shape called {key!r}.")


def preset_shape(key: str, size: float = 12.0, turn_deg: float = 0.0, centre=(0.0, 0.0),
                 per_turn: int = 24) -> Polygon:
    """A ready footprint from the Shapes panel: *size* metres across its longer side, turned *turn_deg* degrees and
    standing centred on *centre*. Counter-clockwise (holes clockwise), so its walls face outwards."""
    if size <= 0:
        raise ValueError("A shape needs a size above 0.")
    poly = _tidy(_unit_shape(key, per_turn))
    x0, y0, x1, y1 = poly.bounds
    poly = affinity.translate(poly, -(x0 + x1) / 2, -(y0 + y1) / 2)
    f = float(size) / max(x1 - x0, y1 - y0)
    poly = affinity.scale(poly, f, f, origin=(0, 0))
    if turn_deg:
        poly = affinity.rotate(poly, float(turn_deg), origin=(0, 0))
    return orient(affinity.translate(poly, float(centre[0]), float(centre[1])), 1.0)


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
    if t <= 0:
        return None
    p = o + t * d
    p[2] = z  # on the plane exactly: the height worked out along the ray keeps its rounding (7.200000000000002)
    return p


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
