"""Rectangles at any angle, and drawing axes that can be turned (plain geometry: no Qt, no window).

Testers asked for a Rectangle that is "free, not fixed to 1 angle only". SketchUp's answers are used:

* **Turned drawing axes** (SketchUp's Axes tool, on the ground plan): an angle (degrees counter-clockwise from the
  plan's X) and an origin. The Rectangle draws square to them, the snap grid and the ground grid turn with them, and
  the red/green axis inference follows them. ``to_axes`` / ``from_axes`` go between the plan and the axes' own
  coordinates; ``grid_snap`` snaps on the turned grid.
* **A rectangle that lines up with the edge it starts on.** A first corner clicked on a building's outline edge (or
  corner) that is turned away from the axes gives that edge's angle (``edge_angle_at``).
* **Inference for a rotated rectangle's first side** (``infer_direction``): straight along the red or green axis,
  parallel to a nearby edge or square to it, as SketchUp's magenta "Parallel to edge" / "Perpendicular to edge".
* ``frame_rectangle``: the rectangle from a corner (or the centre) to the opposite corner, square to an angle.
* ``rotated_by_size``: the rectangle from typed length, width and angle.
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Polygon

INFER_DEG = 2.5  # the first side goes onto an axis or along/square to an edge when this near (degrees)
LINE_UP_DEG = 0.5  # an edge less turned than this from the axes (mod 90) changes nothing


def norm_angle(deg: float) -> float:
    """*deg* in [-180, 180)."""
    return (float(deg) + 180.0) % 360.0 - 180.0


def fold90(deg: float) -> float:
    """The turn of a square frame: *deg* folded into [-45, 45) (a frame turned 90 degrees is the same frame)."""
    return (float(deg) + 45.0) % 90.0 - 45.0


def _cs(deg: float):
    a = math.radians(float(deg))
    return math.cos(a), math.sin(a)


def to_axes(xy, angle: float = 0.0, origin=(0.0, 0.0)) -> np.ndarray:
    """Plan point(s) *xy* in the coordinates of axes turned by *angle* about *origin* (red = first, green = second)."""
    p = np.asarray(xy, float)
    q = p[..., :2] - np.asarray(origin, float)[:2]
    c, s = _cs(angle)
    return np.stack([c * q[..., 0] + s * q[..., 1], -s * q[..., 0] + c * q[..., 1]], axis=-1)


def from_axes(uv, angle: float = 0.0, origin=(0.0, 0.0)) -> np.ndarray:
    """The plan point(s) of axes coordinates *uv* (the inverse of ``to_axes``)."""
    q = np.asarray(uv, float)
    c, s = _cs(angle)
    o = np.asarray(origin, float)[:2]
    return np.stack([c * q[..., 0] - s * q[..., 1] + o[0], s * q[..., 0] + c * q[..., 1] + o[1]], axis=-1)


def axis_dirs(angle: float = 0.0):
    """(red, green) unit plan directions of axes turned by *angle*."""
    c, s = _cs(angle)
    return np.array([c, s]), np.array([-s, c])


def grid_snap(xy, step: float, angle: float = 0.0, origin=(0.0, 0.0), vertices=None, radius: float = 0.5):
    """The point on the turned snap grid nearest *xy* (an existing corner within *radius* wins, as
    modeling.snap_point does on the plain grid). No change when *step* <= 0 and no corner is near."""
    xy = np.asarray(xy, float)[:2]
    if vertices is not None and len(vertices):
        v = np.asarray(vertices, float).reshape(-1, np.shape(vertices)[-1])[:, :2]
        d = np.linalg.norm(v - xy, axis=1)
        i = int(np.argmin(d))
        if d[i] <= radius:
            return v[i].copy()
    if step <= 0:
        return xy.copy()
    uv = to_axes(xy, angle, origin)
    return from_axes(np.round(uv / step) * step, angle, origin)


def frame_rectangle(first, corner, angle: float = 0.0, from_centre: bool = False) -> Polygon:
    """The rectangle with sides along axes turned by *angle* (degrees) from *first* to the opposite *corner*, or,
    *from_centre*, with *first* as its middle and *corner* as one corner. Counter-clockwise."""
    a = np.asarray(first, float)[:2]
    b = np.asarray(corner, float)[:2]
    du, dv = to_axes(b, angle, a)
    if from_centre:
        uv = np.array([[-du, -dv], [du, -dv], [du, dv], [-du, dv]])
    else:
        uv = np.array([[0.0, 0.0], [du, 0.0], [du, dv], [0.0, dv]])
    pts = from_axes(uv, angle, a)
    poly = Polygon(pts)
    return poly if poly.exterior.is_ccw else Polygon(pts[::-1])


def frame_size(first, corner, angle: float = 0.0, from_centre: bool = False) -> tuple:
    """(along red, along green) of ``frame_rectangle``: its sides in metres (whole size from the centre)."""
    du, dv = to_axes(np.asarray(corner, float)[:2], angle, np.asarray(first, float)[:2])
    k = 2.0 if from_centre else 1.0
    return abs(float(du)) * k, abs(float(dv)) * k


def rotated_by_size(corner, length: float, width: float, angle: float) -> Polygon:
    """The rectangle from *corner*: its first side *length* m at *angle* degrees (counter-clockwise from the plan's
    X), the other *width* m to the left of it (minus: to the right). Counter-clockwise."""
    a = np.asarray(corner, float)[:2]
    u, v = axis_dirs(angle)
    pts = [a, a + u * length, a + u * length + v * width, a + v * width]
    poly = Polygon(pts)
    return poly if poly.exterior.is_ccw else Polygon(pts[::-1])


def segment_angle(a, b) -> float:
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _segments(segments) -> np.ndarray:
    arr = np.asarray(segments, float)
    return arr.reshape(-1, 4) if arr.size else np.empty((0, 4))


def _distances(seg: np.ndarray, p) -> np.ndarray:
    a, b = seg[:, :2], seg[:, 2:]
    d = b - a
    l2 = np.einsum("ij,ij->i", d, d)
    t = np.clip(np.divide(np.einsum("ij,ij->i", np.asarray(p, float)[:2] - a, d), l2, out=np.zeros(len(a)),
                          where=l2 > 0), 0.0, 1.0)
    foot = a + t[:, None] * d
    return np.hypot(*(foot - np.asarray(p, float)[:2]).T)


def edge_angle_at(point, segments, tol: float, axes: float = 0.0):
    """The angle (degrees) of the outline edge that *point* lies on (within *tol* m), when that edge is turned away
    from the axes; else None. At a corner the longer of the edges there is taken (a square-cornered building gives
    the same frame either way)."""
    seg = _segments(segments)
    if not len(seg):
        return None
    d = _distances(seg, point)
    near = np.flatnonzero(d <= tol)
    if not len(near):
        return None
    lengths = np.hypot(*(seg[near, 2:] - seg[near, :2]).T)
    best = near[np.lexsort((-lengths, np.round(d[near] / max(tol, 1e-9) * 4)))][0]  # nearest first, then longest
    ang = segment_angle(seg[best, :2], seg[best, 2:])
    if abs(fold90(ang - axes)) < LINE_UP_DEG or float(np.hypot(*(seg[best, 2:] - seg[best, :2]))) < 1e-6:
        return None
    return ang


def nearby_edges(segments, points, reach: float, limit: int = 12) -> np.ndarray:
    """The outline edges within *reach* m of any of *points* (nearest first, at most *limit*), as an (n, 4) array."""
    seg = _segments(segments)
    if not len(seg):
        return seg
    d = np.min([_distances(seg, p) for p in points], axis=0)
    keep = np.flatnonzero(d <= reach)
    keep = keep[np.argsort(d[keep])][:limit]
    return seg[keep]


def infer_direction(base, point, edges=(), axes: float = 0.0, tol_deg: float = INFER_DEG, near=None):
    """SketchUp-style inference for a side drawn from *base* towards *point*: straight along the red or green axis
    (axes turned by *axes* degrees), parallel to one of *edges* or square to it, when the side is within *tol_deg*
    of that direction. Returns (point on that direction at the same length along it, kind, edge) where kind is
    "x" / "y" (red / green axis), "parallel", "perpendicular" or None (then *point* comes back as it is).
    *near*(direction, metres from that line): is the mouse near enough on the screen (ui/cadtools._pull_near)?"""
    b = np.asarray(base, float)[:2]
    p = np.asarray(point, float)[:2]
    d = p - b
    length = float(np.hypot(*d))
    if length < 1e-9:
        return p.copy(), None, None
    ang = math.degrees(math.atan2(d[1], d[0]))
    best = None  # (off degrees, rank, kind, direction degrees, edge)

    def pulls(off, target):
        if off > tol_deg or near is None:
            return off <= tol_deg
        u = _cs(target)
        return near(u, abs(float(u[0] * d[1] - u[1] * d[0])))

    for k, kind in ((0, "x"), (1, "y")):
        for flip in (0.0, 180.0):
            target = axes + 90.0 * k + flip
            off = round(abs(norm_angle(ang - target)), 9)
            if pulls(off, target) and (best is None or (off, 0) < best[:2]):
                best = (off, 0, kind, target, None)
    for e in _segments(edges):
        ea = segment_angle(e[:2], e[2:])
        if float(np.hypot(*(e[2:] - e[:2]))) < 1e-6:
            continue
        for extra, kind, rank in ((0.0, "parallel", 1), (90.0, "perpendicular", 2)):  # a tie: parallel (the
            for flip in (0.0, 180.0):  # same direction on a square-cornered building, the edge it runs along lit)
                target = ea + extra + flip
                off = round(abs(norm_angle(ang - target)), 9)
                if pulls(off, target) and (best is None or (off, rank) < best[:2]):
                    best = (off, rank, kind, target, e.copy())
    if best is None:
        return p.copy(), None, None
    u = np.array(_cs(best[3]))
    along = float(d @ u)  # the mouse's length along that direction (the side keeps where the hand is along it)
    return b + u * along, best[2], best[4]


def axes_from_points(a, b) -> float | None:
    """The red axis's angle for the axes laid along a -> b (None when the points are the same)."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    if float(np.hypot(*(b - a))) < 1e-6:
        return None
    return norm_angle(segment_angle(a, b))


def grid_lines(centre, size: float, step: float, angle: float = 0.0, origin=(0.0, 0.0)) -> tuple:
    """The ground grid square to turned axes: (middle in plan, list of (2, 2) plan lines) covering a square of
    *size* round *centre*, the lines through the axes' *origin* every *step* m."""
    c = to_axes(np.asarray(centre, float)[:2], angle, origin)
    c = np.round(c / step) * step
    half = math.ceil(size / (2 * step)) * step
    ticks = np.arange(-half, half + step / 2, step)
    lines = []
    for t in ticks:
        lines.append(from_axes(np.array([[c[0] + t, c[1] - half], [c[0] + t, c[1] + half]]), angle, origin))
        lines.append(from_axes(np.array([[c[0] - half, c[1] + t], [c[0] + half, c[1] + t]]), angle, origin))
    return from_axes(c, angle, origin), lines
