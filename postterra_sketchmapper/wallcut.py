"""The Cut tool's geometry: a shape drawn on a building's face (a wall, mostly), then pushed in (a recess), pulled
out (a bump) or opened right through the building (a hole), as one step.

Shapes are drawn in the face's own axes (u level along a wall, v up; see solid.face_axes) and come back as (N, 2)
counter-clockwise outlines with no repeated last point:

* ``square_outline``: two corners (Shift keeps it square);
* ``circle_outline``: a centre and a radius, with more sides as it grows (about 4 cm each, 48 to 144);
* ``curve_outline``: a smooth closed curve through clicked points (centripetal Catmull-Rom), some sides straight;
* ``free_outline``: a pencil stroke, jitter dropped, smoothed and closed back to its start.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .solid import FaceError, _polygons

SIDE = 0.04  # m: about how long one side of a round shape is
MIN_SIDES = 48  # a full circle has at least this many sides ...
MAX_SIDES = 144  # ... and at most this many
SILL = 0.02  # m: a shape reaching the foot of a wall stops this far above it (the footprint never notches)
WALL_LEFT = 0.02  # m: wall left round a hole through, and how far short of the back a too-deep push stops
SNAP_BACK = 0.05  # m: a push this near the back of the building snaps to a hole through
ZONE_TOL = 1e-3  # m: how near a face must lie to a cut to count as part of it (solid.CutZone)
KEEP = 0.02  # m: free draw keeps a point only this far from the last one kept
SMOOTH_PASSES = 2  # Chaikin passes over a free-drawn stroke
SIMPLIFY = 0.005  # m: then points this near the smoothed line are dropped
SMALLEST = 0.01  # m: a shape smaller than this across is refused


def _tiny():
    return FaceError("Draw a bigger shape (at least 1 cm across).")


def _ccw(xy) -> np.ndarray:
    """*xy* as a counter-clockwise outline without a repeated last point."""
    p = orient(Polygon(np.asarray(xy, float)), 1.0)
    return np.asarray(p.exterior.coords)[:-1, :2].copy()


def _largest(geom) -> Polygon | None:
    polys = _polygons(geom)
    return max(polys, key=lambda p: p.area) if polys else None


def round_sides(radius: float) -> int:
    """How many sides a full circle of *radius* gets: sides about SIDE long, MIN_SIDES to MAX_SIDES."""
    return int(np.clip(math.ceil(2.0 * math.pi * float(radius) / SIDE - 1e-9), MIN_SIDES, MAX_SIDES))


def square_outline(a, b, square: bool = False) -> np.ndarray:
    """The rectangle with corners *a* and *b*; *square*: both sides as long as the longer one, the drag's way."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = b - a
    if square:
        side = float(np.abs(d).max())
        d = np.where(d < 0, -side, side)
        b = a + d
    (x0, y0), (x1, y1) = np.minimum(a, b), np.maximum(a, b)
    if x1 - x0 < SMALLEST or y1 - y0 < SMALLEST:
        raise _tiny()
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def circle_outline(centre, radius: float) -> np.ndarray:
    """A circle as round_sides(radius) corners on it, counter-clockwise from the right."""
    r = float(radius)
    if 2.0 * r < SMALLEST:
        raise _tiny()
    n = round_sides(r)
    a = np.arange(n) * (2.0 * math.pi / n)
    c = np.asarray(centre, float)[:2]
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def _distinct(points) -> np.ndarray:
    p = np.asarray(points, float).reshape(-1, 2)
    keep = [0] + [i for i in range(1, len(p)) if np.hypot(*(p[i] - p[i - 1])) > 1e-9]
    p = p[keep]
    while len(p) > 1 and np.hypot(*(p[0] - p[-1])) <= 1e-9:
        p = p[:-1]
    return p


def _catmull_rom(p0, p1, p2, p3, steps: int) -> np.ndarray:
    """Points from p1 (included) towards p2 (left out) on the centripetal Catmull-Rom curve through p0..p3."""
    def knot(t, a, b):
        return t + max(float(np.hypot(*(b - a))), 1e-9) ** 0.5

    t0 = 0.0
    t1 = knot(t0, p0, p1)
    t2 = knot(t1, p1, p2)
    t3 = knot(t2, p2, p3)
    t = np.linspace(t1, t2, steps + 1)[:-1][:, None]
    a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
    a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
    a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
    out = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
    out[0] = p1  # exactly the clicked point
    return out


def curve_outline(points, straight=()) -> np.ndarray:
    """A smooth closed curve through every point in *points* (each side bends to carry on smoothly into the next),
    except the sides in *straight*: side i runs from points[i] to points[i + 1] (the last back to the first)."""
    p = _distinct(points)
    n = len(p)
    if n < 3:
        raise FaceError("Click at least three points for a curve.")
    straight = {int(i) % n for i in straight}
    x, y = p[:, 0], p[:, 1]
    if 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) < 0:  # drawn clockwise: turn it round
        p = p[::-1].copy()
        straight = {(n - 2 - i) % n for i in straight}
    if max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) < SMALLEST:
        raise _tiny()
    pieces = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        if i in straight:
            pieces.append(p1[None])
            continue
        steps = int(np.clip(math.ceil(float(np.hypot(*(p2 - p1))) / SIDE), 8, 64))
        pieces.append(_catmull_rom(p0, p1, p2, p3, steps))
    ring = np.vstack(pieces)
    poly = Polygon(ring)
    if not poly.is_valid:  # a curve that crosses itself: its biggest loop
        poly = _largest(shapely.make_valid(poly))
        if poly is None:
            raise _tiny()
        return _ccw(poly.exterior.coords)
    return _ccw(ring)


def _chaikin(p: np.ndarray) -> np.ndarray:
    q = np.roll(p, -1, axis=0)
    return np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], axis=1).reshape(-1, 2)


def free_outline(points) -> np.ndarray:
    """A pencil stroke made into a shape: points closer than KEEP to the last one kept are dropped (hand jitter),
    the closed line is smoothed (Chaikin) and simplified, and a stroke that crosses itself keeps its biggest loop."""
    p = np.asarray(points, float).reshape(-1, 2)
    kept = [p[0]] if len(p) else []
    for q in p[1:]:
        if np.hypot(*(q - kept[-1])) >= KEEP:
            kept.append(q)
    p = _distinct(kept)
    if len(p) < 3 or max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) < SMALLEST:
        raise _tiny()
    for _ in range(SMOOTH_PASSES):
        p = _chaikin(p)
    poly = _largest(shapely.make_valid(Polygon(p)))
    if poly is None:
        raise _tiny()
    poly = _largest(shapely.make_valid(poly.simplify(SIMPLIFY)))
    if poly is None or max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) < SMALLEST:
        raise _tiny()
    return _ccw(poly.exterior.coords)
