"""Axis-aligned (rectilinear) polygons and exact 2D booleans on them, for Rooms.

Ported from SketchCraft (MIT), see LICENSE-sketchcraft.txt: ``core/src/rectpoly.rs``.

Every edge of these polygons runs along x or y, so the booleans use coordinate compression: cut the plane by every
distinct x and y of both shapes, and each grid cell is wholly in or out of each shape. The result is the boundary
between the kept and dropped cells. No tolerance games: coordinates within 1e-9 of each other are one coordinate.

A polygon is a list of corners ``(x, y)``, counter-clockwise for an outer outline (clockwise for a hole in a result).
Pure Python: no numpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

SAME = 1e-9


class RectPolyError(ValueError):
    """A boolean result that has no clean outline; the message says why in plain words."""


class Op(Enum):
    """What to do with two shapes."""

    UNION = "union"
    SUBTRACT = "subtract"
    INTERSECT = "intersect"

    def keep(self, a: bool, b: bool) -> bool:
        if self is Op.UNION:
            return a or b
        if self is Op.SUBTRACT:
            return a and not b
        return a and b


@dataclass(frozen=True)
class Edge:
    """One straight edge: along x (``horizontal``) or y, at ``v`` on the other axis, from ``lo`` to ``hi``.
    ``fwd``: the polygon runs along it toward larger coordinates (counter-clockwise: south and east sides go forward)."""

    horizontal: bool
    v: float
    lo: float
    hi: float
    fwd: bool

    def side(self) -> str:
        """Which side of the shape this edge is (the way its outside faces), for a counter-clockwise outline."""
        if self.horizontal:
            return "south" if self.fwd else "north"
        return "east" if self.fwd else "west"


def rect_poly(r) -> list:
    """The rectangle ``(x0, y0, x1, y1)`` as a counter-clockwise polygon."""
    return [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]


def signed_area(p) -> float:
    """Signed area (positive for counter-clockwise)."""
    n = len(p)
    return sum(p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1] for i in range(n)) / 2.0


def area(p) -> float:
    return abs(signed_area(p))


def bbox(p) -> tuple:
    """``(x0, y0, x1, y1)``."""
    xs = [q[0] for q in p]
    ys = [q[1] for q in p]
    return (min(xs), min(ys), max(xs), max(ys))


def is_rectilinear(p) -> bool:
    """Is every edge along x or y?"""
    n = len(p)
    return n >= 4 and all(
        abs(p[i][0] - p[(i + 1) % n][0]) < 1e-7 or abs(p[i][1] - p[(i + 1) % n][1]) < 1e-7 for i in range(n)
    )


def simplify(p) -> list:
    """Counter-clockwise, with repeated corners and corners in the middle of a straight run removed."""
    q: list = []
    for pt in p:
        pt = (float(pt[0]), float(pt[1]))
        if not q or abs(q[-1][0] - pt[0]) > 1e-7 or abs(q[-1][1] - pt[1]) > 1e-7:
            q.append(pt)
    while len(q) > 1 and abs(q[0][0] - q[-1][0]) < 1e-7 and abs(q[0][1] - q[-1][1]) < 1e-7:
        q.pop()
    while len(q) >= 3:
        n = len(q)
        found = None
        for i in range(n):
            a, b, c = q[(i - 1) % n], q[i], q[(i + 1) % n]
            if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) < 1e-9:
                found = i
                break
        if found is None:
            break
        del q[found]
    if signed_area(q) < 0.0:
        q.reverse()
    return q


def edges(p) -> list:
    """The edges of a rectilinear polygon, in order (edge ``i`` runs from corner ``i`` to corner ``i + 1``)."""
    n = len(p)
    out = []
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        if abs(a[1] - b[1]) < 1e-7:
            out.append(Edge(True, a[1], min(a[0], b[0]), max(a[0], b[0]), b[0] > a[0]))
        else:
            out.append(Edge(False, a[0], min(a[1], b[1]), max(a[1], b[1]), b[1] > a[1]))
    return out


def contains(p, q) -> bool:
    """Is ``q`` inside the polygon (a point exactly on an edge may go either way)?"""
    n = len(p)
    inside = False
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        if (a[1] > q[1]) != (b[1] > q[1]) and q[0] < a[0] + (q[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]):
            inside = not inside
    return inside


def offset(p, d: float) -> list:
    """Move every edge of a counter-clockwise rectilinear polygon ``d`` outward (negative: inward)."""
    n = len(p)

    def normal(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy)
        return (dy / ln, -dx / ln)

    out = []
    for i in range(n):
        n1 = normal(p[(i - 1) % n], p[i])
        n2 = normal(p[i], p[(i + 1) % n])
        out.append((p[i][0] + (n1[0] + n2[0]) * d, p[i][1] + (n1[1] + n2[1]) * d))
    return out


def _distinct(v) -> list:
    """Sorted distinct coordinates (values within ``SAME`` are one)."""
    out: list = []
    for x in sorted(v):
        if not out or x - out[-1] > SAME:
            out.append(x)
    return out


class _Grid:
    def __init__(self, a, b):
        pts = list(a) + list(b)
        self.xs = _distinct(q[0] for q in pts)
        self.ys = _distinct(q[1] for q in pts)

    @property
    def nx(self) -> int:
        return max(len(self.xs) - 1, 0)

    @property
    def ny(self) -> int:
        return max(len(self.ys) - 1, 0)

    def centre(self, i, j):
        return ((self.xs[i] + self.xs[i + 1]) / 2.0, (self.ys[j] + self.ys[j + 1]) / 2.0)

    def cell_area(self, i, j) -> float:
        return (self.xs[i + 1] - self.xs[i]) * (self.ys[j + 1] - self.ys[j])


def overlap_area(a, b) -> float:
    """The area the two shapes have in common."""
    g = _Grid(a, b)
    s = 0.0
    for i in range(g.nx):
        for j in range(g.ny):
            c = g.centre(i, j)
            if contains(a, c) and contains(b, c):
                s += g.cell_area(i, j)
    return s


def boolean(a, b, op: Op) -> list:
    """``a`` combined with ``b`` by ``op``, as outlines: counter-clockwise outer outlines and clockwise holes (corners
    simplified). A result whose shapes touch only at a corner is refused (``RectPolyError``): it has no clean outline."""
    g = _Grid(a, b)
    nx, ny = g.nx, g.ny
    keep = [[op.keep(contains(a, g.centre(i, j)), contains(b, g.centre(i, j))) for j in range(ny)] for i in range(nx)]

    def at(i, j):
        return 0 <= i < nx and 0 <= j < ny and keep[i][j]

    # directed boundary edges with the kept cell on the left, between grid corners (i, j)
    nxt: dict = {}
    for i in range(nx):
        for j in range(ny):
            if not keep[i][j]:
                continue
            if not at(i, j - 1):
                nxt.setdefault((i, j), []).append((i + 1, j))
            if not at(i + 1, j):
                nxt.setdefault((i + 1, j), []).append((i + 1, j + 1))
            if not at(i, j + 1):
                nxt.setdefault((i + 1, j + 1), []).append((i, j + 1))
            if not at(i - 1, j):
                nxt.setdefault((i, j + 1), []).append((i, j))
    if any(len(v) > 1 for v in nxt.values()):
        raise RectPolyError(
            "the result would touch itself at a corner: nudge the box so the shapes overlap or leave a clear gap"
        )
    loops = []
    seen: set = set()
    for s in sorted(nxt):
        if s in seen:
            continue
        pts = []
        cur = s
        while True:
            seen.add(cur)
            pts.append((g.xs[cur[0]], g.ys[cur[1]]))
            cur = nxt[cur][0]
            if cur == s:
                break
        # `simplify` turns clockwise loops round, so put a hole back the way it was
        hole = signed_area(pts) < 0.0
        q = simplify(pts)
        if hole:
            q.reverse()
        loops.append(q)
    return loops


def boolean_single(a, b, op: Op) -> list:
    """As ``boolean``, for a result that must be one plain outline (no holes, one piece): the counter-clockwise
    outline, or ``RectPolyError`` saying why not."""
    loops = boolean(a, b, op)
    outers = [lp for lp in loops if signed_area(lp) > 0.0]
    if len(loops) > len(outers):
        raise RectPolyError(
            "that would leave a hole in the room: drag the box to an edge of the room instead of into the middle"
        )
    if not outers:
        raise RectPolyError("that would leave nothing of the room")
    if len(outers) > 1:
        raise RectPolyError("that would split the room in two: a room has to stay in one piece")
    return list(outers[0])


def label_point(p):
    """A point to hang a label on: inside the outline, near its middle. The centroid when that is inside (a
    rectangle's is its centre); otherwise the centre of the largest cell of the outline's grid."""
    a = signed_area(p)
    n = len(p)
    if abs(a) > 1e-12:
        cx = cy = 0.0
        for i in range(n):
            u, v = p[i], p[(i + 1) % n]
            w = u[0] * v[1] - v[0] * u[1]
            cx += (u[0] + v[0]) * w
            cy += (u[1] + v[1]) * w
        c = (cx / (6.0 * a), cy / (6.0 * a))
        if contains(p, c):
            return c
    g = _Grid(p, [])
    best = None
    for i in range(g.nx):
        for j in range(g.ny):
            c = g.centre(i, j)
            if contains(p, c) and (best is None or g.cell_area(i, j) > best[0]):
                best = (g.cell_area(i, j), c)
    if best is None:
        return tuple(p[0]) if p else (0.0, 0.0)
    return best[1]
