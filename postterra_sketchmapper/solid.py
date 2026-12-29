"""Buildings made of faces, like SketchUp: push/pull any face, draw a shape on a face to split it, split a face with a
line, offset a face's edge inwards, move an edge (pull a ridge line up for a gable roof).

A Solid is a list of planar faces over shared vertices. Each face is one outer loop (counter-clockwise seen from
outside) and any number of hole loops; neighbouring faces share their vertices, so the model stays closed. Every
operation returns a new Solid (undo keeps the old one) or raises FaceError with a sentence for the user.

The building's footprint, base and roof heights are worked out from its faces (see outlines.Building), so plans,
wall stickers and exports keep working.
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient

WELD = 1e-6  # vertices closer than this are the same vertex (m)
ON_EDGE = 1e-5  # a vertex this close to another face's edge is inserted into it
PERPENDICULAR = 1e-3  # |n1 · n2| below this: the faces are at right angles
ROOF_NZ = 0.3  # a face looking up more than this (about 72° or flatter) is roof
LEAN_NZ = 0.02  # a steeper face leaning back more than this (about 89°) is roof too when it starts above
#                the ground and nothing hangs over it: a spire, a steep mansard (see Solid.roof_faces)
FLAT_ROOF_NZ = 0.999  # a roof looking up more than this is flat: its sides can be pulled out (pull_roof_edge)
SHEET = 0.01  # m: how wide the footprint of an upright sheet without thickness is drawn
ROOF_EDGE_THICKNESS = 0.3  # m: how much of the walls under a roof's side moves out with it
ROOF_EDGE_BAND_MAX = 1.5  # m: a wall under the roof no taller than this (a band drawn there) moves whole
FACES_KEPT = 50_000  # faces whose triangles are kept for the next shapes (Solid._triangulate); then they start again
_FACE_TRIANGLES: dict = {}  # (ring lengths, the corners' coordinates) -> that face cut into triangles
_NO_TRIANGLES = (np.zeros((0, 3), np.int64), np.zeros((0, 3)))
for _a in _NO_TRIANGLES:
    _a.flags.writeable = False


class FaceError(ValueError):
    """An operation that can't be done on these faces (the message says why)."""


def _pairs(loop):
    return zip(loop, loop[1:] + loop[:1])


def _on_segment(q, a, b, tol: float = 1e-7) -> bool:
    """Whether point *q* lies on segment a-b, strictly between its ends."""
    ab, aq = np.asarray(b, float) - a, np.asarray(q, float) - a
    L = float(np.linalg.norm(ab))
    if L < tol:
        return False
    t = float(aq @ ab) / L  # distance along the segment
    return tol < t < L - tol and float(np.linalg.norm(aq - (t / L) * ab)) < tol


def _edge_candidates(P: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> tuple:
    """(edge indices e, point indices k), same length: the pairs worth testing exactly, so every point P[k] that
    might lie within ON_EDGE of segment pa[e]-pb[e]. An extra pair only costs a little time; a missed one leaves
    a crack between two faces of the model."""
    from scipy.spatial import cKDTree

    if not len(pa) or not len(P):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    # a point within ON_EDGE of a segment is within half its length + ON_EDGE of its middle: one ball per edge
    near = cKDTree(P).query_ball_point((pa + pb) / 2, np.linalg.norm(pb - pa, axis=1) / 2 + ON_EDGE)
    e = np.repeat(np.arange(len(near), dtype=np.int64), [len(c) for c in near])
    return e, np.fromiter((i for c in near for i in c), np.int64, len(e))


def _newell(points: np.ndarray) -> np.ndarray:
    """Normal of a (possibly slightly bent) loop; its length is twice the area."""
    p = np.asarray(points, float)
    q = np.concatenate([p[1:], p[:1]])  # the next point of each (np.roll did the same, slower)
    return np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
                     np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                     np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])


def _newells(vertices: np.ndarray, loops) -> np.ndarray:
    """:func:`_newell` of every loop (vertex indices) at once: (loops, 3)."""
    lens = np.fromiter(map(len, loops), np.int64, len(loops))
    if not len(lens) or lens.min() < 1:
        return np.array([_newell(vertices[loop]) if len(loop) else np.zeros(3) for loop in loops]).reshape(-1, 3)
    idx = np.fromiter(itertools.chain.from_iterable(loops), np.int64, int(lens.sum()))
    starts = np.cumsum(lens) - lens
    nxt = np.arange(1, len(idx) + 1)
    nxt[starts + lens - 1] = starts  # each loop's last point goes round to its first
    p = vertices[idx]
    q = p[nxt]
    terms = np.column_stack([(p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2]),
                             (p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0]),
                             (p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])])
    return np.add.reduceat(terms, starts, axis=0)


def face_axes(normal) -> tuple:
    """(u, v): in-plane axes, u horizontal when the face is not flat, so (u, v, normal) is right-handed."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    # the cross products written out (np.cross's own sums, without its overhead: this runs for every face)
    if abs(n[2]) < 0.99:
        u = np.array([0.0 * n[2] - n[1], n[0] - 0.0 * n[2], 0.0 * n[1] - 0.0 * n[0]])  # (0, 0, 1) × n
    else:
        u = np.array([1.0, 0.0, 0.0]) - n * n[0]
    u /= np.linalg.norm(u)
    return u, np.array([n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]])


def mark_key(p, q) -> tuple:
    """The key of the line from *p* to *q* in Solid.marks: both ends rounded to 0.1 mm, in order."""
    a = tuple(round(float(c), 4) + 0.0 for c in np.asarray(p, float)[:3])
    b = tuple(round(float(c), 4) + 0.0 for c in np.asarray(q, float)[:3])
    return (a, b) if a <= b else (b, a)


def envelope_facets(polygon: Polygon, planes, upper: bool = False) -> list:
    """Roof facets from planes z = a·x + b·y + c: each plane where it is the lowest (gable, hip, shed and pyramid
    roofs), or with *upper* the highest (valley and butterfly roofs). Returns [(2D polygon, (a, b, c))]."""
    planes = [np.asarray(p, float) for p in planes]
    x0, y0, x1, y1 = polygon.bounds
    big = max(x1 - x0, y1 - y0) * 4 + 10.0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out = []
    for i, pi in enumerate(planes):
        region = polygon
        for j, pj in enumerate(planes):
            if i == j:
                continue
            # pi <= pj (or >= for upper):  (ai-aj) x + (bi-bj) y + (ci-cj) <= 0
            a, b, c = (pi - pj) * (-1 if upper else 1)
            norm = np.hypot(a, b)
            if norm < 1e-12:
                if c > 1e-9 or (abs(c) <= 1e-9 and j < i):
                    region = Polygon()
                    break
                continue
            # the half-plane as a big polygon: points with a x + b y + c <= 0
            nx, ny = a / norm, b / norm
            d = -(a * cx + b * cy + c) / norm  # signed distance from the centre to the line, along -n
            px, py = cx + nx * d, cy + ny * d  # a point on the line
            tx, ty = -ny, nx
            half = Polygon([(px + tx * big, py + ty * big), (px - tx * big, py - ty * big),
                            (px - tx * big - nx * big, py - ty * big - ny * big),
                            (px + tx * big - nx * big, py + ty * big - ny * big)])
            region = region.intersection(half)
            if region.is_empty:
                break
        out += [(p, tuple(pi)) for p in _polygons(region, 1e-4)]
    return out


def _plane_z(abc, x, y, base_z):
    a, b, c = abc
    return max(a * x + b * y + c, base_z + 0.1)


def _polygons(geom, min_area=1e-6) -> list:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > min_area else []
    if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
        return [g for part in geom.geoms for g in _polygons(part, min_area)]
    return []


ZONE_TOL = 1e-3  # m: a face this near a cut zone counts as made by that cut


@dataclass(frozen=True, eq=False)
class CutZone:
    """What a Cut (wallcut.py) leaves on a solid: the shape drawn on a face and how far it was pushed. Faces lying in
    it are the cut's own (the sides and back of a hole, the top of a bump) and look like the face it was cut from
    (Solid.roof_faces); a new roof cuts it back in (wallcut.recut)."""
    outline: np.ndarray  # (N, 3) world points on the cut face's plane, counter-clockwise seen from outside
    normal: np.ndarray  # (3,) outward normal of the face that was cut
    depth: float  # along the normal: < 0 pushed in, > 0 pulled out; a hole through: minus the thickness
    through: bool = False
    kind: str = "wall"  # "wall" or "roof": the face it was cut from

    def to_dict(self) -> dict:
        return {"outline": np.round(self.outline, 6).tolist(), "normal": np.round(self.normal, 9).tolist(),
                "depth": round(float(self.depth), 6), "through": bool(self.through), "kind": self.kind}

    @classmethod
    def from_dict(cls, d) -> "CutZone":
        return cls(np.asarray(d["outline"], float), np.asarray(d["normal"], float), float(d["depth"]),
                   bool(d.get("through", False)), str(d.get("kind", "wall")))

    def _moved(self, outline, linear, mirror: bool) -> "CutZone":
        if mirror:
            outline = outline[::-1].copy()
        n = _newell(outline)
        n = n / np.linalg.norm(n) if np.linalg.norm(n) > 0 else linear @ self.normal
        stretch = float(np.linalg.norm(linear @ self.normal))  # how a length along the normal grows
        return CutZone(outline, n, self.depth * stretch, self.through, self.kind)

    def transformed(self, a) -> "CutZone":
        a = np.asarray(a, float)
        return self._moved(self.outline @ a[:3, :3].T + a[:3, 3], a[:3, :3], np.linalg.det(a[:3, :3]) < 0)

    def scaled_z(self, base: float, factor: float) -> "CutZone":
        k = float(factor)
        out = self.outline.copy()
        out[:, 2] = base + (out[:, 2] - base) * k
        return self._moved(out, np.diag([1.0, 1.0, k]), k < 0)

    @functools.cached_property
    def _shape(self) -> tuple:
        u, v = face_axes(self.normal)
        o = self.outline[0]
        q = self.outline - o
        poly = Polygon(np.column_stack([q @ u, q @ v])).buffer(ZONE_TOL)
        lo, hi = min(self.depth, 0.0) - ZONE_TOL, max(self.depth, 0.0) + ZONE_TOL
        ends = np.vstack([self.outline, self.outline + self.normal * self.depth])
        return o, u, v, poly, lo, hi, ends.min(0) - ZONE_TOL, ends.max(0) + ZONE_TOL

    def holds(self, point) -> bool:
        """Whether *point* lies in the cut: within its depth along the normal, and inside its shape."""
        o, u, v, poly, lo, hi, _bmin, _bmax = self._shape
        q = np.asarray(point, float) - o
        t = float(q @ self.normal)
        if not lo <= t <= hi:
            return False
        return bool(poly.covers(Point(float(q @ u), float(q @ v))))

    def holds_all(self, points) -> np.ndarray:
        """holds() for each of *points* (n, 3), all at once."""
        o, u, v, poly, lo, hi, _bmin, _bmax = self._shape
        q = np.asarray(points, float).reshape(-1, 3) - o
        t = q @ self.normal
        out = (t >= lo) & (t <= hi)
        if out.any():
            out[out] = shapely.covers(poly, shapely.points(np.column_stack([q[out] @ u, q[out] @ v])))
        return out

    def near(self, points) -> bool:
        """Whether the box round *points* touches the cut's box (a quick test before holds)."""
        _o, _u, _v, _poly, _lo, _hi, bmin, bmax = self._shape
        p = np.asarray(points, float)
        return bool(np.all(p.max(0) >= bmin) and np.all(p.min(0) <= bmax))


class _Hanging(list):
    """Solid._overhangs' faces, with their boxes in one array: which of thousands are over a point is asked often."""

    def over(self, c) -> list:
        if len(self) < 16:
            return self
        if not hasattr(self, "boxes"):
            self.boxes = np.array([(*row[3], *row[4]) for row in self])
        b = self.boxes
        return [self[i] for i in np.flatnonzero((b[:, 0] <= c[0]) & (c[0] <= b[:, 2]) & (b[:, 1] <= c[1])
                                                & (c[1] <= b[:, 3]))]


def _uncracked(p):
    """*p* without the holes that are no more than a crack: pieces joined a hair apart leave one."""
    if not isinstance(p, Polygon) or all(Polygon(r).area > 1e-6 for r in p.interiors):
        return p
    return Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area > 1e-6])


def _on_shared_points(polys: list, tol: float = 2e-5) -> list:
    """The outlines of *polys*, with corners that are the same but for rounding made one, also where another polygon's
    corner lies on an edge. (Two slopes of a roof met at points a ten-millionth of a metre apart: the edge between them
    was then two edges, and the roof came out open or with a corner at the wrong height.) The first ones stay."""
    P = np.array(list(dict.fromkeys(map(tuple, shapely.get_coordinates(polys).tolist()))))
    kept, gone = [], np.zeros(len(P), bool)
    for i, p in enumerate(P):
        if not gone[i]:
            kept.append(p)
            gone |= np.hypot(*(P - p).T) <= tol
    return [shapely.snap(p.boundary, shapely.MultiPoint(kept), tol) for p in polys]


class Solid:
    __slots__ = ("vertices", "faces", "zones", "_memo", "marks")

    def __init__(self, vertices, faces, zones=None, marks=None):
        self.vertices = np.asarray(vertices, float).reshape(-1, 3)
        self.faces = [[[int(i) for i in loop] for loop in face] for face in faces]
        self.zones = None if zones is None else tuple(zones)  # CutZones; None: not set (a later edit keeps them)
        self._memo = None  # what is worked out once from the faces (a Solid never changes: edits make a new one)
        self.marks = None if marks is None else dict(marks)  # the Eraser's Ctrl / Alt: {mark_key(p, q): "soft" |
        # "hard"}; None: not set (an edit keeps the lines still there), empty: none, on purpose

    def kept(self, key: str, make):
        """*make()*, worked out once for this solid and kept (read-only)."""
        if self._memo is None:
            self._memo = {}
        if key not in self._memo:
            value = make()
            for a in (value if isinstance(value, tuple) else (value,)):
                if isinstance(a, np.ndarray):
                    a.flags.writeable = False
            self._memo[key] = value
        return self._memo[key]

    def with_zones(self, zones) -> "Solid":
        """The same faces with these cut zones (an empty tuple: none, on purpose)."""
        return Solid(self.vertices, self.faces, tuple(zones), self.marks)

    # ------------------------------------------------------------------ softened and hardened lines (Eraser)
    def with_marks(self, marks) -> "Solid":
        """The same faces with these softened / hardened lines ({mark_key(p, q): "soft" | "hard"})."""
        return Solid(self.vertices, self.faces, self.zones, marks)

    def marked(self, a, b, kind) -> "Solid":
        """The line from point *a* to point *b* (an edge of this solid) softened ("soft": not drawn, the faces each
        side read as one), hardened ("hard": drawn even on a soft fold) or back to normal (None)."""
        key = mark_key(a, b)
        if key not in {mark_key(self.vertices[i], self.vertices[j]) for i, j in self.edges()}:
            raise FaceError("That line isn't an edge of the building's walls.")
        marks = dict(self.marks or {})
        if kind is None:
            marks.pop(key, None)
        else:
            marks[key] = kind
        return self.with_marks(marks)

    def carried_marks(self, marks) -> dict | None:
        """The marks (of the solid this one was made from) whose lines are still edges here."""
        if not marks:
            return None
        have = {mark_key(self.vertices[i], self.vertices[j]) for i, j in self.edges()}
        kept = {k: v for k, v in marks.items() if k in have}
        return kept or None

    def _moved_marks(self, fn) -> dict | None:
        if not self.marks:
            return None
        out = {}
        for (p, q), kind in self.marks.items():
            pq = fn(np.array([p, q], float))
            out[mark_key(pq[0], pq[1])] = kind
        return out

    # ------------------------------------------------------------------ making one
    @classmethod
    def from_prism(cls, polygon: Polygon, z0: float, z1: float) -> "Solid":
        """A block: floor, flat roof and one wall per footprint edge (courtyard walls face the courtyard)."""
        poly = orient(polygon, 1.0)
        V, floor, roof, walls = [], [], [], []
        for ring in [poly.exterior, *poly.interiors]:
            xy = np.asarray(ring.coords)[:-1, :2]
            n = len(xy)
            base = len(V)
            V += [(x, y, z0) for x, y in xy] + [(x, y, z1) for x, y in xy]
            bottom = list(range(base, base + n))
            top = list(range(base + n, base + 2 * n))
            floor.append(bottom[::-1])
            roof.append(top)
            walls += [[[bottom[k], bottom[(k + 1) % n], top[(k + 1) % n], top[k]]] for k in range(n)]
        return cls._cleaned(V, [floor, roof, *walls])

    @classmethod
    def from_facets(cls, footprint: Polygon, base_z: float, facets, step: float = 0.02) -> "Solid":
        """A building from roof pieces: *facets* = [(2D polygon, (a, b, c))], each on its plane z = a·x + b·y + c,
        together covering the footprint (small gaps and overlaps are fine). Pieces that meet at the same height
        share their edge; where they meet at different heights a vertical wall joins them (a step, a tower on a
        podium); round the footprint the walls go down to *base_z*."""
        fp = orient(footprint, 1.0)
        shapes = [(p, np.asarray(abc, float)) for p, abc in facets if p is not None and p.area > 1e-6]
        if not shapes or fp.is_empty:
            raise FaceError("The roof has no faces.")
        lines = shapely.union_all([fp.boundary] + [p.boundary for p, _ in shapes])
        pieces = [g for g in shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))
                  if g.area > 1e-8 and fp.contains(g.representative_point())]
        if not pieces:
            raise FaceError("The roof doesn't cover the footprint.")
        owner = []
        for g in pieces:
            areas = [g.intersection(p).area if p.intersects(g) else 0.0 for p, _ in shapes]
            k = int(np.argmax(areas))
            if areas[k] <= 0:
                rp = g.representative_point()
                k = int(np.argmin([p.distance(rp) for p, _ in shapes]))
            owner.append(k)
        pieces = [orient(g, 1.0) for g in pieces]

        def key(x, y):
            return (round(float(x), 7), round(float(y), 7))

        # the height of every corner on each roof piece that meets there; heights within *step* become one
        raw = {}
        for g, k in zip(pieces, owner):
            a, b, c = shapes[k][1]
            for ring in [g.exterior, *g.interiors]:
                for x, y in np.asarray(ring.coords)[:-1, :2]:
                    raw.setdefault(key(x, y), {})[k] = max(a * x + b * y + c, base_z + 0.1)
        height = {}
        for node, zs in raw.items():
            items = sorted(zs.items(), key=lambda kv: kv[1])
            group = [items[0]]
            for item in items[1:] + [None]:
                if item is not None and item[1] - group[-1][1] < step:
                    group.append(item)
                    continue
                mean = float(np.mean([z for _, z in group]))
                for k, _z in group:
                    height[(node, k)] = mean
                group = [item] if item is not None else []

        V, faces = [], []

        def vid(xy, z):
            V.append((float(xy[0]), float(xy[1]), float(z)))
            return len(V) - 1

        def z_of(xy, k):
            return height[(key(*xy), k)]

        edges = {}  # directed edge (start, end) -> the piece's facet on its left
        for g, k in zip(pieces, owner):
            for ring in [g.exterior, *g.interiors]:
                xy = np.asarray(ring.coords)[:-1, :2]
                for i in range(len(xy)):
                    edges[(key(*xy[i]), key(*xy[(i + 1) % len(xy)]))] = k
        for (p, q), a in edges.items():
            b = edges.get((q, p))
            if b is None:  # the footprint's edge: a wall down to the ground
                faces.append([[vid(p, base_z), vid(q, base_z), vid(q, z_of(q, a)), vid(p, z_of(p, a))]])
                continue
            if b == a or a > b:  # inside one roof piece, or done from the other side
                continue
            dp, dq = z_of(p, a) - z_of(p, b), z_of(q, a) - z_of(q, b)
            if abs(dp) < 1e-9 and abs(dq) < 1e-9:
                continue
            if dp >= 0 and dq >= 0:  # a higher: the wall faces b, on the right
                faces.append([[vid(p, z_of(p, b)), vid(q, z_of(q, b)), vid(q, z_of(q, a)), vid(p, z_of(p, a))]])
            elif dp <= 0 and dq <= 0:  # b higher: the wall faces a, on the left
                faces.append([[vid(q, z_of(q, a)), vid(p, z_of(p, a)), vid(p, z_of(p, b)), vid(q, z_of(q, b))]])
            else:  # they cross along this edge: two triangles
                t = dp / (dp - dq)
                m = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
                zp_a, zp_b, zq_a, zq_b = z_of(p, a), z_of(p, b), z_of(q, a), z_of(q, b)
                zm = zp_a + t * (zq_a - zp_a)
                if dp > 0:
                    faces.append([[vid(p, zp_b), vid(m, zm), vid(p, zp_a)]])
                    faces.append([[vid(q, zq_a), vid(m, zm), vid(q, zq_b)]])
                else:
                    faces.append([[vid(m, zm), vid(p, zp_a), vid(p, zp_b)]])
                    faces.append([[vid(m, zm), vid(q, zq_b), vid(q, zq_a)]])
        for k in sorted(set(owner)):  # each roof piece's parts together, on its plane
            merged = shapely.union_all([g for g, o in zip(pieces, owner) if o == k])
            for part in _polygons(merged, 1e-8):
                part = orient(part, 1.0)
                loops = []
                for ring in [part.exterior, *part.interiors]:
                    xy = np.asarray(ring.coords)[:-1, :2]
                    loops.append([vid((x, y), height.get((key(x, y), k), _plane_z(shapes[k][1], x, y, base_z)))
                                  for x, y in xy])
                faces.append(loops)
        faces.append([[vid(xy, base_z) for xy in np.asarray(r.coords)[:-1, :2][::-1]]
                      for r in [fp.exterior, *fp.interiors]])
        return cls._cleaned(V, faces, drop_degenerate=True).merged_coplanar()

    @classmethod
    def from_layers(cls, region: Polygon, top, bottom, step: float = 0.02) -> "Solid":
        """The closed solid between two surfaces over *region*: *top* and *bottom* = [(2D polygon, (a, b, c))], each
        piece on its plane z = a·x + b·y + c, each list together covering the region (small gaps and overlaps are
        fine, as in from_facets). Where neighbouring pieces meet at different heights, on top or underneath, a
        vertical face joins them (a roof's gable over its wall, the edge of its overhang); round the region's edge
        the sides go from the bottom up to the top. Raises FaceError when the bottom comes up through the top."""
        found, said = [], None
        region = _uncracked(region)
        top, bottom = ([(p if p is None else _uncracked(p), abc) for p, abc in pieces] for pieces in (top, bottom))
        for shared in (False, True):  # (on a few crooked plans in a thousand only the second way comes out whole)
            try:
                s, whole = cls._from_layers(region, top, bottom, step, shared)
            except FaceError as e:
                said = said or e
                continue
            if whole and s.is_closed():
                return s
            found.append(s)
        if not found:
            raise said
        return next((s for s in found if s.is_closed()), found[0])

    @classmethod
    def _from_layers(cls, region: Polygon, top, bottom, step: float, shared: bool) -> tuple:
        """from_layers, and whether all pieces met their neighbours (else there are walls inside the solid). *shared*:
        corners that are the same but for rounding are made one first."""
        rg = orient(region, 1.0)
        layers = []
        for pieces in (top, bottom):
            shapes = [(p, np.asarray(abc, float)) for p, abc in pieces if p is not None and p.area > 1e-6]
            if not shapes:
                raise FaceError("The roof has no faces.")
            layers.append(shapes)
        outlines = [rg] + [p for shapes in layers for p, _ in shapes]
        lines = shapely.union_all(_on_shared_points(outlines) if shared else [p.boundary for p in outlines])
        cells = [orient(g, 1.0) for g in shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))
                 if g.area > 1e-8 and rg.contains(g.representative_point())]
        if rg.is_empty or not cells:
            raise FaceError("The roof doesn't cover the walls.")

        def owner_of(g, shapes):
            areas = [g.intersection(p).area if p.intersects(g) else 0.0 for p, _ in shapes]
            k = int(np.argmax(areas))
            if areas[k] <= 0:
                rp = g.representative_point()
                k = int(np.argmin([p.distance(rp) for p, _ in shapes]))
            return k

        owners = [(owner_of(g, layers[0]), owner_of(g, layers[1])) for g in cells]

        def key(x, y):
            return (round(float(x), 7), round(float(y), 7))

        def heights(side):  # (node, owner) -> z; heights within *step* of each other at a node take the height of
            # the piece listed first (a roof's seat on its walls, listed first, stays exactly at the eaves)
            raw = {}
            for g, own in zip(cells, owners):
                k = own[side]
                a, b, c = layers[side][k][1]
                for ring in [g.exterior, *g.interiors]:
                    for x, y in np.asarray(ring.coords)[:-1, :2]:
                        raw.setdefault(key(x, y), {})[k] = a * x + b * y + c
            out = {}
            for node, zs in raw.items():
                items = sorted(zs.items(), key=lambda kv: kv[1])
                group = [items[0]]
                for item in items[1:] + [None]:
                    if item is not None and item[1] - group[-1][1] < step:
                        group.append(item)
                        continue
                    first = min(group)[1]
                    for k, _z in group:
                        out[(node, k)] = first
                    group = [item] if item is not None else []
            return out

        z_top, z_bot = heights(0), heights(1)
        for g, (kt, kb) in zip(cells, owners):
            for ring in [g.exterior, *g.interiors]:
                for x, y in np.asarray(ring.coords)[:-1, :2]:
                    if z_bot[(key(x, y), kb)] > z_top[(key(x, y), kt)] - 1e-6:
                        raise FaceError("The roof's underside comes through its top.")

        V, faces = [], []

        def vid(xy, z):
            V.append((float(xy[0]), float(xy[1]), float(z)))
            return len(V) - 1

        def step_faces(p, q, zl, zr, below):
            """The vertical face along p -> q between the left cell's height *zl* and the right cell's *zr* (each a
            pair: at p, at q) of one surface: *below* = the solid is below it (the top) or above it (the bottom).
            It looks to the side where the solid stops first."""
            ep, eq = (zl[0] - zr[0], zl[1] - zr[1]) if below else (zr[0] - zl[0], zr[1] - zl[1])
            if abs(ep) < 1e-9 and abs(eq) < 1e-9:
                return
            lo = (min(zl[0], zr[0]), min(zl[1], zr[1]))
            hi = (max(zl[0], zr[0]), max(zl[1], zr[1]))
            if ep >= 0 and eq >= 0:  # looks right
                faces.append([[vid(p, lo[0]), vid(q, lo[1]), vid(q, hi[1]), vid(p, hi[0])]])
            elif ep <= 0 and eq <= 0:  # looks left
                faces.append([[vid(q, lo[1]), vid(p, lo[0]), vid(p, hi[0]), vid(q, hi[1])]])
            else:  # the two surfaces cross along this edge: two triangles
                t = ep / (ep - eq)
                m = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
                zm = zl[0] + t * (zl[1] - zl[0])
                if ep > 0:
                    faces.append([[vid(p, lo[0]), vid(m, zm), vid(p, hi[0])]])
                    faces.append([[vid(q, lo[1]), vid(m, zm), vid(q, hi[1])]])
                else:
                    faces.append([[vid(m, zm), vid(p, lo[0]), vid(p, hi[0])]])
                    faces.append([[vid(m, zm), vid(q, lo[1]), vid(q, hi[1])]])

        edges = {}  # directed edge (start, end) -> (top owner, bottom owner) of the cell on its left
        for g, own in zip(cells, owners):
            for ring in [g.exterior, *g.interiors]:
                xy = np.asarray(ring.coords)[:-1, :2]
                for i in range(len(xy)):
                    edges[(key(*xy[i]), key(*xy[(i + 1) % len(xy)]))] = own
        ends = [(np.add(p, q) / 2.0) for p, q in edges if (q, p) not in edges]
        whole = float(shapely.distance(rg.boundary, shapely.points(np.array(ends))).max()) < 1e-4
        for (p, q), (ta, ba) in edges.items():
            other = edges.get((q, p))
            if other is None:  # the region's edge: a side from the bottom up to the top
                faces.append([[vid(p, z_bot[(p, ba)]), vid(q, z_bot[(q, ba)]), vid(q, z_top[(q, ta)]),
                               vid(p, z_top[(p, ta)])]])
                continue
            if (p, q) > (q, p):  # done from the other side
                continue
            tb, bb = other
            if ta != tb:
                step_faces(p, q, (z_top[(p, ta)], z_top[(q, ta)]), (z_top[(p, tb)], z_top[(q, tb)]), True)
            if ba != bb:
                step_faces(p, q, (z_bot[(p, ba)], z_bot[(q, ba)]), (z_bot[(p, bb)], z_bot[(q, bb)]), False)
        for side, z_of, up in ((0, z_top, True), (1, z_bot, False)):  # each piece's cells together, on its plane
            for k in sorted({own[side] for own in owners}):
                merged = shapely.union_all([g for g, own in zip(cells, owners) if own[side] == k])
                abc = layers[side][k][1]
                for part in _polygons(merged, 1e-8):
                    part = orient(part, 1.0)
                    loops = []
                    for ring in [part.exterior, *part.interiors]:
                        xy = np.asarray(ring.coords)[:-1, :2]
                        loop = [vid((x, y), z_of.get((key(x, y), k), float(abc[0] * x + abc[1] * y + abc[2])))
                                for x, y in xy]
                        loops.append(loop if up else loop[::-1])
                    faces.append(loops)
        return cls._cleaned(V, faces, drop_degenerate=True).merged_coplanar(), whole

    def merged_coplanar(self, angle_deg: float = 0.5, dist: float = 1e-3, only=None, pairs=None) -> "Solid":
        """Neighbouring faces on one plane become one face, as when SketchUp erases the edge between them: a gable
        end is one wall, not one piece each side of the ridge. With *only* (face indices), only those faces are
        joined, to each other. With *pairs* (collection of (min(f, g), max(f, g)) pairs), only those face pairs
        are joined across their shared edge."""
        nf = len(self.faces)
        normals = self.normals()  # read-only, worked out once for this shape
        offsets = [float(normals[f] @ self.vertices[self.faces[f][0][0]]) for f in range(nf)]
        cos = math.cos(math.radians(angle_deg))
        parent = list(range(nf))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for fs in self._edge_faces().values():
            if len(fs) == 2 and fs[0] != fs[1]:
                f, g = fs
                if only is not None and (f not in only or g not in only):
                    continue
                if pairs is not None and (min(f, g), max(f, g)) not in pairs:
                    continue
                if normals[f] @ normals[g] >= cos and abs(offsets[f] - offsets[g]) < dist:
                    parent[find(g)] = find(f)
        groups = {}
        for f in range(nf):
            groups.setdefault(find(f), []).append(f)
        if all(len(m) == 1 for m in groups.values()):
            return self
        faces = []
        for members in groups.values():
            if len(members) == 1:
                faces.append(self.faces[members[0]])
                continue
            _p, o, u, v = self.polygon2d(members[0])
            ids = np.array(sorted({i for f in members for loop in self.faces[f] for i in loop}), np.int64)
            xy = np.column_stack([(self.vertices[ids] - o) @ u, (self.vertices[ids] - o) @ v])
            from scipy.spatial import cKDTree

            tree = cKDTree(xy)

            def at(x, y):  # the vertex there (the union may move a point by a rounding error)
                d, k = tree.query((x, y))
                return int(ids[k]) if d < 1e-6 else None
            polys = []
            for f in members:
                rings = [[(float((self.vertices[i] - o) @ u), float((self.vertices[i] - o) @ v)) for i in loop]
                         for loop in self.faces[f]]
                polys.append(Polygon(rings[0], rings[1:]))
            new = []
            try:
                joined = shapely.union_all(polys)
            except shapely.errors.GEOSException:  # (one a hair wide folds over itself)
                joined = shapely.union_all(shapely.make_valid(polys))
            for part in _polygons(joined, 1e-12):
                part = orient(part, 1.0)
                loops = []
                for ring in [part.exterior, *part.interiors]:
                    loop = [at(float(x), float(y)) for x, y in np.asarray(ring.coords)[:-1]]
                    if any(i is None for i in loop):
                        new = None
                        break
                    loops.append(loop)
                if new is None:
                    break
                new.append(loops)
            faces.extend(new if new else [self.faces[f] for f in members])
        return Solid._cleaned(self.vertices, faces)

    @classmethod
    def from_roof(cls, polygon: Polygon, base_z: float, facets) -> "Solid":
        """A building with a shaped roof (see from_facets)."""
        return cls.from_facets(polygon, base_z, facets)

    def copy(self) -> "Solid":
        return Solid(self.vertices.copy(), self.faces, self.zones, self.marks)

    # ------------------------------------------------------------------ saving
    def to_dict(self) -> dict:
        d = {"v": np.round(self.vertices, 6).tolist(), "f": self.faces}
        if self.zones:
            d["z"] = [z.to_dict() for z in self.zones]
        if self.marks:
            d["m"] = [[list(p), list(q), kind] for (p, q), kind in self.marks.items()]
        return d

    @classmethod
    def from_dict(cls, d) -> "Solid":
        zones = tuple(CutZone.from_dict(z) for z in d["z"]) if d.get("z") else None
        marks = {mark_key(p, q): kind for p, q, kind in d["m"]} if d.get("m") else None
        return cls(np.asarray(d["v"], float), d["f"], zones, marks)

    # ------------------------------------------------------------------ looking at it
    def loop_points(self, f: int, i: int = 0) -> np.ndarray:
        return self.vertices[self.faces[f][i]]

    def normal(self, f: int) -> np.ndarray:
        return self.normals()[f].copy()  # every face's at once: asking for one face's is mostly the first of many

    def normals(self) -> np.ndarray:
        """Every face's outward normal, (faces, 3), worked out once and all at once (read-only: copy it to change
        it). A face with no area looks up."""
        def make():
            n = _newells(self.vertices, [face[0] for face in self.faces])
            length = np.linalg.norm(n, axis=1, keepdims=True)
            return np.where(length > 0, n / np.where(length > 0, length, 1.0), (0.0, 0.0, 1.0))
        return self.kept("normals", make)

    def area(self, f: int) -> float:
        return float(self.polygon2d(f)[0].area)

    def polygon2d(self, f: int) -> tuple:
        """(Polygon in the face's own axes, origin, u, v)."""
        n = self.normal(f)
        u, v = face_axes(n)
        o = self.vertices[self.faces[f][0][0]]
        rings = [np.column_stack([(p - o) @ u, (p - o) @ v]) for p in (self.vertices[loop] for loop in self.faces[f])]
        return Polygon(rings[0], rings[1:]), o, u, v

    def centroid(self, f: int) -> np.ndarray:
        poly, o, u, v = self.polygon2d(f)
        if not poly.is_valid:
            poly = max(_polygons(poly.buffer(0)) or [poly.convex_hull], key=lambda p: p.area)
        c = poly.representative_point()
        return o + c.x * u + c.y * v

    def volume(self) -> float:
        """Inside volume (m³); positive when the faces face out."""
        v, f, _ = self.triangles()
        t = v[f]
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0) if len(f) else 0.0

    def is_closed(self) -> bool:
        """Every edge is used once each way: no gaps between faces and none turned round."""
        directed = [(a, b) for face in self.faces for loop in face for a, b in _pairs(loop)]
        return sorted(directed) == sorted((b, a) for a, b in directed)

    @property
    def bounds(self) -> tuple:
        return self.vertices.min(0), self.vertices.max(0)

    def face_at(self, point, normal=None, tol: float = 0.05) -> int | None:
        """The face under *point* (that faces the way of *normal*, if given)."""
        p = np.asarray(point, float)
        best = None
        N = self.normals()
        firsts = self.kept("firsts", lambda: self.vertices[[face[0][0] for face in self.faces]]
                            if self.faces else np.zeros((0, 3)))
        near = np.abs(np.einsum("ij,ij->i", p - firsts, N)) <= tol  # its plane passes by the point
        if normal is not None:
            near &= N @ np.asarray(normal, float) >= 0.8
        for f in np.flatnonzero(near):
            f = int(f)
            n = N[f]
            poly, o, u, v = self.polygon2d(f)
            dist = abs(float(np.dot(p - o, n)))
            q = Point(float((p - o) @ u), float((p - o) @ v))
            inside = poly.buffer(0).distance(q) if not poly.is_valid else poly.distance(q)
            if inside > tol:
                continue
            score = dist + inside
            if best is None or score < best[0]:
                best = (score, f)
        return None if best is None else best[1]

    def edges(self) -> list:
        """Every edge once, as (vertex a, vertex b)."""
        seen = set()
        out = []
        for face in self.faces:
            for loop in face:
                for a, b in _pairs(loop):
                    k = (min(a, b), max(a, b))
                    if k not in seen:
                        seen.add(k)
                        out.append(k)
        return out

    def _edge_faces(self) -> dict:
        out = {}
        for f, face in enumerate(self.faces):
            for loop in face:
                for a, b in _pairs(loop):
                    out.setdefault((min(a, b), max(a, b)), []).append(f)
        return out

    def feature_edges(self, angle_deg: float = 1.0) -> list:
        """Edges between faces that are not flat with each other (the lines SketchUp draws): [(a, b)]."""
        cos = np.cos(np.radians(angle_deg))
        normals = self.normals()  # read-only, worked out once for this shape
        out = []
        for (a, b), fs in self._edge_faces().items():
            if len(fs) != 2 or float(np.dot(normals[fs[0]], normals[fs[1]])) < cos:
                out.append((a, b))
        return out

    def coplanar_split_edges(self, angle_deg: float = 0.5, dist: float = 1e-3) -> list[tuple[int, int, int, int]]:
        """Interior edges shared by exactly two distinct coplanar faces: ``[(u, v, f, g), ...]``."""
        nf = len(self.faces)
        if nf < 2:
            return []
        normals = self.normals()
        offsets = [float(normals[f] @ self.vertices[self.faces[f][0][0]]) for f in range(nf)]
        cos = math.cos(math.radians(angle_deg))
        out = []
        for (u, v), fs in self._edge_faces().items():
            if len(fs) != 2 or fs[0] == fs[1]:
                continue
            f, g = (fs[0], fs[1]) if fs[0] < fs[1] else (fs[1], fs[0])
            if float(normals[f] @ normals[g]) >= cos and abs(offsets[f] - offsets[g]) < dist:
                out.append((int(u), int(v), int(f), int(g)))
        return out

    def erase_coplanar_edge(self, a, b, tol: float = 0.05) -> "Solid | None":
        """Erase the interior coplanar split edge matching segment *(a, b)* (within *tol* metres) and heal the
        two coplanar faces on either side back into one surface. Returns the healed Solid (with redundant
        collinear vertices removed), or ``None`` if no coplanar split edge matches."""
        edges = self.coplanar_split_edges()
        if not edges:
            return None
        pa = np.asarray(a, float).reshape(3)
        pb = np.asarray(b, float).reshape(3)
        mid = 0.5 * (pa + pb)
        ab_len = float(np.linalg.norm(pb - pa))

        def seg_dist(p, s0, s1) -> float:
            d = s1 - s0
            L2 = float(d @ d)
            if L2 < 1e-18:
                return float(np.linalg.norm(p - s0))
            t = float(np.clip(float((p - s0) @ d) / L2, 0.0, 1.0))
            return float(np.linalg.norm(p - (s0 + t * d)))

        best = None
        for u, v, f, g in edges:
            pu, pv = self.vertices[u], self.vertices[v]
            end_d = min(
                max(float(np.linalg.norm(pu - pa)), float(np.linalg.norm(pv - pb))),
                max(float(np.linalg.norm(pu - pb)), float(np.linalg.norm(pv - pa))),
            )
            score = None
            if end_d <= tol:
                score = (0, end_d)
            else:
                da = seg_dist(pa, pu, pv)
                db = seg_dist(pb, pu, pv)
                if max(da, db) <= tol:
                    score = (1, max(da, db))
                elif ab_len > 1e-9:
                    du = seg_dist(pu, pa, pb)
                    dv = seg_dist(pv, pa, pb)
                    if max(du, dv) <= tol:
                        score = (2, max(du, dv))
                elif seg_dist(mid, pu, pv) <= tol:
                    score = (3, seg_dist(mid, pu, pv))
            if score is not None and (best is None or score < best[0]):
                best = (score, f, g)
        if best is None:
            return None
        _score, f, g = best
        healed = self.merged_coplanar(pairs={(min(f, g), max(f, g))})
        if len(healed.faces) >= len(self.faces):
            return None
        healed = healed._strip_collinear()
        if self.zones is not None or self.marks:
            marks = healed.carried_marks(self.marks) if self.marks else None
            healed = Solid(healed.vertices, healed.faces, self.zones, marks)
        return healed

    def nearest_edge(self, point, max_dist: float = np.inf, skip_floor: bool = True):
        """(a, b, distance) of the edge nearest *point*, or None if none is within *max_dist*."""
        p = np.asarray(point, float)
        zmin = self.vertices[:, 2].min()
        best = None
        for a, b in self.edges():  # lines drawn on a flat face count too
            pa, pb = self.vertices[a], self.vertices[b]
            if skip_floor and pa[2] - zmin < 1e-6 and pb[2] - zmin < 1e-6:
                continue
            d = pb - pa
            t = float(np.clip(np.dot(p - pa, d) / max(np.dot(d, d), 1e-12), 0.0, 1.0))
            dist = float(np.linalg.norm(p - (pa + t * d)))
            if dist <= max_dist and (best is None or dist < best[2]):
                best = (a, b, dist)
        return best

    def triangles(self) -> tuple:
        """(vertices, (n, 3) faces, face index of each triangle) for drawing; outward normals. Worked out once for
        this solid (a redraw after an edit only re-triangulates the buildings that changed); each call gets copies."""
        return tuple(a.copy() for a in self.kept("triangles", self._triangulate))

    def _triangulate(self) -> tuple:
        self.normals()  # every face's direction at once (polygon2d reads them; roof_faces wants them later)
        V = [self.vertices]
        extra = len(self.vertices)
        F, owner = [], []
        for f, face in enumerate(self.faces):
            ids = [i for loop in face for i in loop]
            # a face is cut the same way wherever its corners are the same: an edit's new shape takes the triangles
            # of every face it did not change (most of a big building's, after a window) from the shape before
            key = (tuple(len(loop) for loop in face), self.vertices[ids].tobytes())
            got = _FACE_TRIANGLES.get(key)
            if got is None:
                got = self._face_triangles(f, ids)
                if len(_FACE_TRIANGLES) >= FACES_KEPT:
                    _FACE_TRIANGLES.clear()
                _FACE_TRIANGLES[key] = got
            corners, added = got
            if not len(corners):
                continue
            rows = np.asarray(ids, np.int64)[np.maximum(corners, 0)]
            if len(added):  # points the cutting added inside the face: new vertices after the others
                new = corners < 0
                rows[new] = extra - 1 - corners[new]
                V.append(added)
                extra += len(added)
            F.append(rows)
            owner.append(np.full(len(rows), f, np.int64))
        verts = np.vstack(V)
        if not F:
            return verts, np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
        return verts, np.concatenate(F), np.concatenate(owner)

    def _face_triangles(self, f: int, ids: list) -> tuple:
        """Face *f* cut into triangles: ((n, 3) corners, each a place in *ids* (the face's corners, ring after ring)
        or -1 - j for the j-th point added; (j, 3) the points added). Read-only: kept for every shape with this face."""
        from .outlines import triangulate_polygon

        poly, o, u, v = self.polygon2d(f)
        if not poly.is_valid:
            poly = _polygons(poly.buffer(0))
            poly = max(poly, key=lambda p: p.area) if poly else None
        if poly is None or poly.area < 1e-9:
            return _NO_TRIANGLES
        pts = self.vertices[ids]
        xy = np.column_stack([(pts - o) @ u, (pts - o) @ v])
        # corners found by their rounded place: rounded in numpy, all at once
        lookup = dict(zip(map(tuple, np.round(xy, 6).tolist()), range(len(ids))))
        tris = np.asarray(triangulate_polygon(poly), float).reshape(-1, 3, 2)
        corners, added = [], []
        for t, keys in zip(tris.tolist(), np.round(tris, 6).tolist()):
            row = []
            for (x, y), key in zip(t, keys):
                k = lookup.get(tuple(key))
                if k is None:
                    k = int(np.argmin(np.hypot(xy[:, 0] - x, xy[:, 1] - y)))
                    if not np.hypot(xy[k, 0] - x, xy[k, 1] - y) < 1e-4:
                        added.append(o + x * u + y * v)
                        k = -len(added)
                row.append(k)
            corners.append(row)
        out = (np.asarray(corners, np.int64).reshape(-1, 3), np.asarray(added, float).reshape(-1, 3))
        for a in out:
            a.flags.writeable = False
        return out

    def footprint(self) -> Polygon:
        """The ground outline: the floor faces seen from above (or, without a floor, everything seen from above)."""
        zmin = float(self.vertices[:, 2].min())
        parts = []
        for f, face in enumerate(self.faces):
            n = self.normal(f)
            if n[2] < -0.7 and np.all(self.vertices[face[0], 2] - zmin < 0.05):
                parts.append(Polygon(self.vertices[face[0], :2], [self.vertices[h, :2] for h in face[1:]]).buffer(0))
        if not parts:
            parts = [Polygon(self.vertices[face[0], :2]).buffer(0) for f, face in enumerate(self.faces)
                     if abs(self.normal(f)[2]) > 0.1]
        geom = shapely.union_all([p for p in parts if not p.is_empty]) if parts else Polygon()
        polys = _polygons(geom)
        if not polys and self.faces and float(np.ptp(self.vertices[:, 2])) > 1e-3:  # upright sheets only (an open
            # shape, editable.py): a thin strip under each of them
            feet = [LineString(self.vertices[[a, b], :2]) for a, b in self.edges()
                    if np.linalg.norm(self.vertices[a, :2] - self.vertices[b, :2]) > 1e-6]
            polys = _polygons(shapely.union_all(feet).buffer(SHEET / 2, cap_style="flat", join_style="mitre")) if feet else []
        if not polys:
            return Polygon()
        return orient(max(polys, key=lambda p: p.area).simplify(1e-6), 1.0)

    def heights(self) -> tuple:
        """(base, roof, top): the lowest point, the lowest roof edge (eaves) and the highest point."""
        z = self.vertices[:, 2]
        base, top = float(z.min()), float(z.max())
        normals = self.normals()  # read-only, worked out once for this shape
        up = [int(f) for f in np.flatnonzero(self.roof_faces(normals))]
        down = self._overhangs(normals, base)
        open_up = [f for f in up if not self._under_cover(f, down)] or up  # a sill in a wall recess is no roof
        roof_z = [float(self.vertices[i, 2]) for f in open_up for i in self.faces[f][0] if self.vertices[i, 2] > base + 0.05]
        return base, (min(roof_z) if roof_z else top), top

    def roof_faces(self, normals=None) -> np.ndarray:
        """Which faces are roof (one bool per face): those looking up more than ROOF_NZ, and steeper ones leaning
        back more than LEAN_NZ that start above the ground and are open to the sky (a spire, a steep mansard).
        Walls standing on the ground, even leaning in, and the curved sides of a window recess stay walls."""
        if normals is None:  # worked out once for this solid
            return self.kept("roof_faces", lambda: self.roof_faces(self.normals())).copy()
        base = float(self.vertices[:, 2].min()) if len(self.vertices) else 0.0
        out = np.zeros(len(self.faces), bool)
        down = foot = None
        for f, n in enumerate(normals):
            if n[2] > ROOF_NZ:
                out[f] = True
            elif n[2] > LEAN_NZ and self.vertices[self.faces[f][0], 2].min() > base + 0.05:
                if foot is None:  # a leaning wall split by a line still starts on the ground: judge it whole
                    foot = self._plane_feet(normals)
                if foot[f] <= base + 0.05:
                    continue
                if down is None:  # steep faces over it count too: the upper sides of a round window recess
                    down = self._overhangs(normals, base, LEAN_NZ)
                out[f] = not self._under_cover(f, down)
        if self.zones:  # faces a Cut made look like the face it was cut from (wallcut.py)
            self._zone_looks(out)
        return out

    def _zone_looks(self, out) -> None:
        """roof_faces: each face lying in a cut zone takes the look of the face that was cut (later cuts win). The
        boxes round the faces are tested for all faces at once; a face's inside point is worked out once."""
        loops = [face[0] for face in self.faces]
        if not loops:
            return
        pts = self.vertices[np.concatenate(loops)]
        counts = np.array([len(lp) for lp in loops])
        starts = np.concatenate([[0], np.cumsum(counts[:-1])])
        lo, hi = np.minimum.reduceat(pts, starts), np.maximum.reduceat(pts, starts)
        inside, known = self._quick_inside_points(pts, starts, counts)
        for zone in self.zones:
            bmin, bmax = zone._shape[6:8]
            cand = np.flatnonzero(np.all(hi >= bmin, axis=1) & np.all(lo <= bmax, axis=1))
            for f in cand[~known[cand]]:  # other faces: centroid's (slower) point, once
                inside[f], known[f] = self.centroid(int(f)), True
            if len(cand):
                out[cand[zone.holds_all(inside[cand])]] = zone.kind == "roof"

    def _quick_inside_points(self, pts, starts, counts) -> tuple:
        """(points, known): the middle of the corners of each triangle and convex four-sided face without holes (a
        cut's sides), all at once; *known* says which faces have one."""
        inside = np.zeros((len(self.faces), 3))
        holes = np.array([len(face) > 1 for face in self.faces])
        known = (counts <= 4) & ~holes
        tri = np.flatnonzero(known & (counts == 3))
        if len(tri):
            inside[tri] = pts[starts[tri][:, None] + np.arange(3)].mean(1)
        quad = np.flatnonzero(known & (counts == 4))
        if len(quad):
            p = pts[starts[quad][:, None] + np.arange(4)]  # (q, 4, 3)
            e = np.roll(p, -1, axis=1) - p
            turn = np.einsum("qij,qj->qi", np.cross(e, np.roll(e, -1, axis=1)), self.normals()[quad])
            convex = np.all(turn > 1e-12, axis=1) | np.all(turn < -1e-12, axis=1)
            inside[quad] = p.mean(1)
            known[quad[~convex]] = False
        known[counts < 3] = False
        return inside, known

    def _plane_feet(self, normals) -> np.ndarray:
        """The lowest point of each face together with the neighbours in its own plane (joined edge to edge): a
        face's foot, as if lines drawn across a surface weren't there."""
        nf = len(self.faces)
        parent = list(range(nf))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        offsets = [float(normals[f] @ self.vertices[self.faces[f][0][0]]) for f in range(nf)]
        for fs in self._edge_faces().values():
            if len(fs) == 2 and fs[0] != fs[1]:
                f, g = fs
                if float(normals[f] @ normals[g]) > 0.9999 and abs(offsets[f] - offsets[g]) < 1e-3:
                    parent[find(g)] = find(f)
        low = {}
        for f in range(nf):
            z = float(self.vertices[self.faces[f][0], 2].min())
            r = find(f)
            low[r] = min(low.get(r, z), z)
        return np.array([low[find(f)] for f in range(nf)])

    def _overhangs(self, normals, base: float, limit: float = ROOF_NZ) -> list:
        """Faces that could hang over another (looking down more than *limit*, above the ground): (face, normal,
        outer loop's points, its xy box), for _under_cover."""
        down = []
        for g, n in enumerate(normals):
            if n[2] < -limit:
                P = self.vertices[self.faces[g][0]]
                if P[:, 2].min() > base + 0.05:
                    down.append((g, n, P, P[:, :2].min(0) - 1e-9, P[:, :2].max(0) + 1e-9))
        return _Hanging(down)

    def _under_cover(self, f: int, down) -> bool:
        """Whether a face in *down* (see heights) hangs over the middle of upward face *f* (the head of a window or
        door recess over its sill): then *f* is not open to the sky."""
        c = self.centroid(f)
        for g, n, P, lo, hi in (down.over(c) if isinstance(down, _Hanging) else down):
            if g == f or not (lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1]):
                continue
            o = P[0]
            zg = o[2] - (n[0] * (c[0] - o[0]) + n[1] * (c[1] - o[1])) / n[2]  # its plane, right above c
            if zg <= c[2] + 1e-3:
                continue
            ring = [self.vertices[loop][:, :2] for loop in self.faces[g]]
            if Polygon(ring[0], ring[1:]).buffer(0).covers(Point(c[0], c[1])):  # its edge too (an arch's top)
                return True
        return False

    # ------------------------------------------------------------------ changing it (each returns a new Solid)
    def transformed(self, a) -> "Solid":
        """Under a 4×4 transform; a mirror turns the loops round so the faces still face out."""
        a = np.asarray(a, float)
        v = self.vertices @ a[:3, :3].T + a[:3, 3]
        faces = self.faces
        if np.linalg.det(a[:3, :3]) < 0:
            faces = [[loop[::-1] for loop in face] for face in faces]
        zones = None if self.zones is None else [z.transformed(a) for z in self.zones]
        return Solid(v, faces, zones, self._moved_marks(lambda P: P @ a[:3, :3].T + a[:3, 3]))

    def push_pull(self, f, distance: float, new_sides: bool = False, through: bool = True,
                  copy: bool = False, direction=None) -> "Solid":
        """Move face *f* out along its normal (in, if negative), or along unit 3D vector *direction* when given
        (must satisfy ``direction @ normal > 0.15``, e.g. ``(0, 0, 1)`` to extrude straight up from a sloped roof).
        Neighbouring faces parallel to the move direction stretch with it; along other edges new side faces are made
        (a step, a bump-out or a recess). With *new_sides* or *copy* (SketchUp's Ctrl) every edge gets a new side
        face: the faces round it stay as they were, with a line where it was.

        *f* may also be a list of faces that move together, each *distance* along its own normal: where two of
        them meet, the corner goes to where both moved planes cross (a mitre), so a band round a many-sided wall
        stays one closed ring (see wall_run and band_faces)."""
        d = float(distance)
        sel = sorted({int(g) for g in np.atleast_1d(f)})
        if not sel:
            raise FaceError("Pick a face to push or pull.")
        if abs(d) < 1e-9:
            return self.copy()
        new_sides = bool(new_sides) or (bool(copy) and d > 0)
        normals = self.normals()  # read-only, worked out once for this shape
        dir_vec = None
        if direction is not None:
            dv = np.asarray(direction, float).reshape(3)
            dn = float(np.linalg.norm(dv))
            if dn < 1e-9:
                raise FaceError("Push/Pull direction can't be zero.")
            dv = dv / dn
            for k in sel:
                if float(np.dot(dv, normals[k])) <= 0.15:
                    raise FaceError("Push/Pull direction is too flat against that face.")
            dir_vec = dv
        if len(sel) == 1 and self.stands_alone(sel[0]):  # a face with nothing round it becomes a solid
            return self._thickened(sel[0], d, normals[sel[0]] if dir_vec is None else dir_vec)
        if len(sel) == 1:
            from . import solid_bodies

            if solid_bodies.touching(self):  # several bodies side by side (an imported model): just the one
                return solid_bodies.push_alone(self, sel[0], d, new_sides, through, False, dir_vec)
        through = through and len(sel) == 1  # through=False: refuse instead (the roof edge tool)
        if through and d < 0:
            limit = self.push_limit(sel[0], dir_vec)
            if limit is not None and d <= limit + 1e-5:  # flush with or past opposite wall: clamp & carve cleanly
                return self._swept_push(sel[0], limit, dir_vec, through_limit=True)
        if through and self._sweep_meets_others(sel[0], d, dir_vec):  # it would run into other faces: cut / add
            return self._swept_push(sel[0], d, dir_vec)
        chosen = set(sel)
        faces = [[list(loop) for loop in face] for face in self.faces]
        owner = {}
        for g, face in enumerate(faces):
            for loop in face:
                for a, b in _pairs(loop):
                    owner[(a, b)] = g
        stretch, side = {}, []
        for k in sel:
            n = normals[k]
            move_dir = dir_vec if dir_vec is not None else n
            for loop in faces[k]:
                for a, b in _pairs(loop):
                    g = owner.get((b, a))
                    if g is not None and g != k and g in chosen:
                        continue  # between two faces that move together
                    if (g is not None and g != k and not new_sides
                            and abs(float(np.dot(normals[g], move_dir))) < PERPENDICULAR):
                        stretch[(a, b)] = g
                    else:
                        side.append((a, b))
        on_side = {v for e in side for v in e}
        fverts = sorted({v for k in sel for loop in faces[k] for v in loop})
        new = {v: len(self.vertices) + k for k, v in enumerate(fverts)}
        V = np.vstack([self.vertices, self.vertices[fverts] + self._push_offsets(sel, fverts, stretch, d, dir_vec)])
        moved = {v for v in fverts if v not in on_side}
        for g, face in enumerate(faces):
            if g not in chosen:
                for loop in face:
                    loop[:] = [new[v] if v in moved else v for v in loop]
        for (a, b), g in stretch.items():
            A = new[a] if a in moved else a
            B = new[b] if b in moved else b
            insert = ([new[b]] if b not in moved else []) + ([new[a]] if a not in moved else [])
            if not insert:
                continue
            for loop in faces[g]:
                k = next((i for i in range(len(loop)) if loop[i] == B and loop[(i + 1) % len(loop)] == A), None)
                if k is not None:
                    loop[k + 1:k + 1] = insert
                    for p in (a, b):  # the face ends at p (a corner): p goes, the next face takes new[p]
                        if p not in moved and p in loop and len(loop) > 3:
                            i = loop.index(p)
                            before, after = loop[i - 1], loop[(i + 1) % len(loop)]
                            far = after if before == new[p] else before if after == new[p] else None
                            if far is not None and _on_segment(V[new[p]], V[p], V[far]):
                                del loop[i]
                    break
        for k in sel:
            faces[k] = [[new[v] for v in loop] for loop in faces[k]]
        first_side = len(faces)
        faces += [[[a, b, new[b], new[a]]] for a, b in side]
        raw = Solid(V, faces)
        for g in set(stretch.values()) | (chosen if len(sel) > 1 else set()):  # pushed through: inside out
            if float(np.dot(raw.normal(g), normals[g])) < 0.5 or np.linalg.norm(_newell(V[faces[g][0]])) < 1e-9:
                if through:  # past a neighbour's far edge: SketchUp cuts through (or adds), no limit
                    return self._swept_push(sel[0], d, dir_vec)
                raise FaceError("Can't push that far: faces would pass through each other.")
        if len(sel) > 1:  # the ledge under a band of many facets is one ring face, not one strip a facet
            twice_area = np.linalg.norm(_newells(V, [face[0] for face in faces[first_side:]]), axis=1)
            sides = {first_side + k for k in np.flatnonzero(twice_area > 1e-9).tolist()}
            merged = raw.merged_coplanar(only=sides)
            V, faces = merged.vertices, merged.faces
        out = Solid._cleaned(V, faces, drop_degenerate=True)
        try:
            out._check("push that far")
        except FaceError:
            if not through:
                raise
            return self._swept_push(sel[0], d, dir_vec)
        return out

    def stands_alone(self, f: int) -> bool:
        """Is face *f* a sheet of its own: no other face on any of its edges?"""
        mine = {(min(a, b), max(a, b)) for loop in self.faces[f] for a, b in _pairs(loop)}
        return not any((min(a, b), max(a, b)) in mine for g, face in enumerate(self.faces) if g != f
                       for loop in face for a, b in _pairs(loop))

    def _thickened(self, f: int, d: float, way) -> "Solid":
        """Sheet *f* pulled *d* along *way*: a closed solid between where it was and where it goes."""
        n = len(self.vertices)
        ids = sorted({v for loop in self.faces[f] for v in loop})
        new = {v: n + k for k, v in enumerate(ids)}
        V = np.vstack([self.vertices, self.vertices[ids] + np.asarray(way, float) * d])
        here, there = [list(loop) for loop in self.faces[f]], [[new[v] for v in loop] for loop in self.faces[f]]
        sides = [[[a, b, new[b], new[a]]] for loop in here for a, b in _pairs(loop)]
        faces = [[list(loop) for loop in face] for face in self.faces]
        if d > 0:
            faces[f] = there
            faces += [[loop[::-1] for loop in here], *sides]
        else:  # pushed in: it stays in front, the far side is new
            faces += [[loop[::-1] for loop in there], *[[side[0][::-1]] for side in sides]]
        return Solid._cleaned(V, faces)

    def _sweep_box(self, f: int, d: float, direction=None) -> tuple:
        P = self.vertices[sorted({v for loop in self.faces[f] for v in loop})]
        v = self.normal(f) if direction is None else np.asarray(direction, float)
        Q = np.vstack([P, P + v * d])
        return Q.min(axis=0), Q.max(axis=0)

    def _sweep_meets_others(self, f: int, d: float, direction=None) -> bool:
        """Might face *f* moved *d* along its normal (or *direction*) run into a face that isn't next to it (one
        sharing none of its corners)? A quick box + half-space test, and for a straight push one along the face's own
        directions for what that leaves (along x and y, all of a turned wall is in the way of a hole in it): when it
        might, push_pull cuts or adds the swept block instead (_swept_push), which is right either way."""
        lo, hi = self._sweep_box(f, d, direction)
        lo, hi = lo + 1e-6, hi - 1e-6
        o = self.vertices[self.faces[f][0][0]]
        n = self.normal(f)
        move_dir = n if direction is None else np.asarray(direction, float)
        dn = d * float(np.dot(move_dir, n))
        mine = {v for loop in self.faces[f] for v in loop}
        swept = own = None
        for g, face in enumerate(self.faces):
            if g == f or mine.intersection(face[0]):
                continue
            P = self.vertices[face[0]]
            if not ((P.min(axis=0) < hi).all() and (P.max(axis=0) > lo).all()):
                continue
            proj = (P - o) @ n
            if d > 0:
                if float(proj.max()) <= 1e-6 or float(proj.min()) > dn + 1e-6:
                    continue
            else:
                if float(proj.min()) >= -1e-6 or float(proj.max()) < dn - 1e-6:
                    continue
            if direction is not None:
                return True
            if swept is None:
                here = self.vertices[sorted(mine)] - o
                swept, own = np.vstack([here, here + move_dir * d]), face_axes(n)
            ways = np.array([*own, self.normal(g)]).T
            a, b = swept @ ways, (P - o) @ ways
            apart = (a.max(axis=0) < b.min(axis=0) - 1e-6) | (a.min(axis=0) > b.max(axis=0) + 1e-6)
            if not apart.any():  # (apart along one of them: a plane fits in between)
                return True
        return False

    def push_limit(self, f: int, direction=None) -> float | None:
        """Inward Push/Pull limit (a negative distance in metres) where pushing face *f* along its normal (or
        *direction*) reaches an opposite parallel bounding face (e.g. carving a gable or shed triangle on a front wall
        all the way to the opposite back wall, or punching through a slab). Returns ``None`` when no opposite parallel
        face covers *f*'s swept projection."""
        f = int(f)
        if not 0 <= f < len(self.faces):
            return None
        normals = self.normals()
        n = normals[f]
        if direction is None:
            move_dir = n
        else:
            dv = np.asarray(direction, float).reshape(3)
            dn = float(np.linalg.norm(dv))
            if dn < 1e-9:
                return None
            move_dir = dv / dn
        dn_dir = float(np.dot(move_dir, n))
        if dn_dir <= 0.15:
            return None
        opp = np.flatnonzero(normals @ n < -0.999)
        if not len(opp):
            return None
        poly_f, o, u, v = self.polygon2d(f)
        if not poly_f.is_valid:
            poly_f = poly_f.buffer(0)
        area_f = float(poly_f.area)
        if area_f < 1e-9:
            return None
        hits = []
        for g in opp.tolist():
            if g == f:
                continue
            face_g = self.faces[g]
            p0 = self.vertices[face_g[0][0]]
            t_g = float(np.dot(p0 - o, n)) / dn_dir
            if t_g >= -1e-6:
                continue
            rings = []
            for loop in face_g:
                q = (self.vertices[loop] - o) - t_g * move_dir
                rings.append(np.column_stack([q @ u, q @ v]))
            poly_g = Polygon(rings[0], rings[1:])
            if not poly_g.is_valid:
                poly_g = poly_g.buffer(0)
            if poly_g.is_empty:
                continue
            inter = poly_f.intersection(poly_g)
            if inter.area > 1e-6:
                hits.append((t_g, inter))
        if not hits:
            return None
        hits.sort(key=lambda item: -item[0])  # nearest opposite face first (least negative t)
        planes = []
        for t_g, geom in hits:
            if planes and abs(t_g - planes[-1][0]) < 1e-4:
                planes[-1][1].append(geom)
            else:
                planes.append((t_g, [geom]))
        covered = Polygon()
        tol_area = max(1e-5, 1e-4 * area_f)
        for t_g, geoms in planes:
            covered = shapely.union_all([covered, *geoms]) if not covered.is_empty else shapely.union_all(geoms)
            if poly_f.difference(covered).area <= tol_area:
                return float(t_g)
        return None

    def _carve_past_margin(self, f: int, limit: float, move_dir: np.ndarray) -> float:
        """Small punch-through margin (<= 1 mm) past an opposite bounding face at *limit* so BSP subtract cleanly
        eliminates the coplanar back face without touching any geometry behind a courtyard gap."""
        n = self.normal(f)
        dn_dir = float(np.dot(move_dir, n))
        o = self.vertices[self.faces[f][0][0]]
        gap = 1e-3
        for g, face in enumerate(self.faces):
            if g == f:
                continue
            proj = ((self.vertices[face[0]] - o) @ n) / dn_dir
            behind = proj[proj < limit - 1e-4]
            if len(behind):
                nearest_gap = float(limit - behind.max())
                if nearest_gap > 1e-6:
                    gap = min(gap, 0.25 * nearest_gap)
        return max(gap, 1e-5)

    def _swept_push(self, f: int, d: float, direction=None, through_limit: bool = False) -> "Solid":
        """Push/Pull with no limit, as SketchUp does: the block face *f* sweeps moving *d* along its normal (or
        *direction*) is added (pulled out) or cut away (pushed in). Pushed flush with a face behind, that part goes
        (the faces merge); through the far side it is a hole, clamped cleanly at the opposite wall while preserving
        existing user-drawn split lines on untouched faces."""
        from . import csg
        from .solid_ops import _welded, solid_from_mesh

        poly, o, u, v = self.polygon2d(f)
        n = self.normal(f)
        move_dir = n if direction is None else np.asarray(direction, float)
        behind = -np.sign(d) * 1e-3  # the block starts just behind the face: no faces lying on each other
        d_end = d - self._carve_past_margin(f, d, move_dir) if (through_limit and d < 0) else d
        block = Solid.from_prism(poly, min(behind, d_end), max(behind, d_end))
        B = block.vertices
        block = Solid(o + B[:, :1] * u + B[:, 1:2] * v + B[:, 2:3] * move_dir, block.faces)
        Vs, Fs, owner = self.triangles()
        Vb, Fb, _ = block.triangles()
        nf = len(self.faces)
        V, F, _, tag = csg.csg("union" if d > 0 else "subtract",
                               (Vs, Fs, None, owner),
                               (Vb, Fb, None, np.full(len(Fb), nf, np.int64)))
        if len(F) == 0:
            raise FaceError("That would push the whole building away: use Erase to delete it.")
        try:
            Vw, Fw = _welded(np.asarray(V, float), F, 1e-7)
            keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
            Fw, tw = Fw[keep], np.asarray(tag, np.int64)[keep]
            faces = _flat_faces_tagged(Vw, Fw, tw, {int(f), nf})
            out = Solid._cleaned(Vw, faces, drop_degenerate=True)._strip_collinear()
            if out.is_closed():
                return out
            return solid_from_mesh(V, F)._strip_collinear()
        except FaceError:
            from . import solid_bodies

            if len(np.unique(solid_bodies.bodies(self))) > 1:
                return solid_bodies.push_alone(self, f, d, direction=direction)
            raise FaceError("Can't push that far: the shape would come apart there. Try a shorter push.") from None

    def _push_offsets(self, sel, fverts, stretch, d, direction=None) -> np.ndarray:
        """How far each vertex of the pushed faces *sel* goes: *d* along the normal (or *direction*) of every pushed
        face it is on, and none across a face that stretches (the smallest such move: a mitre where pushed faces
        meet)."""
        if len(sel) == 1:
            v = self.normal(sel[0]) if direction is None else np.asarray(direction, float)
            return np.tile(v * d, (len(fverts), 1))  # one face: exactly along its normal or custom direction
        if direction is not None:
            return np.tile(np.asarray(direction, float) * d, (len(fverts), 1))
        rows = {v: [] for v in fverts}
        for k in sel:
            n = self.normal(k)
            for v in {v for loop in self.faces[k] for v in loop}:
                rows[v].append((n, d))
        for (a, b), g in stretch.items():
            n = self.normal(g)
            for v in (a, b):
                rows[v].append((n, 0.0))
        out = np.zeros((len(fverts), 3))
        for i, v in enumerate(fverts):
            A = np.array([r[0] for r in rows[v]])
            rhs = np.array([r[1] for r in rows[v]])
            x = np.linalg.lstsq(A, rhs, rcond=None)[0]
            if np.abs(A @ x - rhs).max() > 1e-6 * max(1.0, abs(d)):
                raise FaceError("Those faces can't move together: push them one at a time.")
            if np.linalg.norm(x) > 20.0 * abs(d):  # nearly parallel faces meeting: a corner far away
                raise FaceError("Those faces meet at too sharp a corner to move together.")
            out[i] = x
        return out

    def wall_run(self, f: int, soft_deg: float = 20.0) -> list:
        """Face *f* and the walls joined to it at soft folds (less than *soft_deg*, the Soften angle, but not flat:
        a line drawn between two parts of one wall is a hard edge) that stand over the same heights: the facets of
        one curved or many-sided wall, or of a band cut round it by a line. Push/Pull moves them as one surface.
        Roofs and floors are never joined: [f] alone."""
        n0 = self.normal(f)
        if abs(n0[2]) > 0.1:
            return [int(f)]
        lo, hi = self._z_range(f)
        cos_soft, cos_flat = math.cos(math.radians(float(soft_deg))), math.cos(math.radians(0.5))
        adjacent = {}
        for (a, b), fs in self._edge_faces().items():
            if len(fs) == 2 and fs[0] != fs[1]:
                adjacent.setdefault(fs[0], set()).add(fs[1])
                adjacent.setdefault(fs[1], set()).add(fs[0])
        normals = {}

        def normal(g):
            if g not in normals:
                normals[g] = self.normal(g)
            return normals[g]

        run, todo = {int(f)}, [int(f)]
        while todo:
            g = todo.pop()
            for h in adjacent.get(g, ()):
                if h in run or abs(normal(h)[2]) > 0.1:
                    continue
                c = float(np.dot(normal(g), normal(h)))
                if not (cos_soft < c < cos_flat):
                    continue
                zl, zh = self._z_range(h)
                if abs(zl - lo) < 1e-3 and abs(zh - hi) < 1e-3:
                    run.add(h)
                    todo.append(h)
        return sorted(run)

    def band_faces(self, z: float, above: bool = True, tol: float = 1e-3) -> list:
        """The wall faces just above (or below) a level line at height *z* drawn round the walls (cut_walls): those
        whose bottom (top) edge lies on the line next to a wall in the same plane on its other side."""
        out = []
        ef = self._edge_faces()
        for f in range(len(self.faces)):
            n = self.normal(f)
            if abs(n[2]) > 0.1:
                continue
            lo, hi = self._z_range(f)
            if abs((lo if above else hi) - z) > tol:
                continue
            for loop in self.faces[f][:1]:
                for a, b in _pairs(loop):
                    pa, pb = self.vertices[a], self.vertices[b]
                    if abs(pa[2] - z) > tol or abs(pb[2] - z) > tol:
                        continue
                    other = [g for g in ef.get((min(a, b), max(a, b)), []) if g != f]
                    if any(float(np.dot(self.normal(g), n)) > 0.9999 for g in other):
                        out.append(f)
                        break
                else:
                    continue
                break
        return out

    def cut_walls(self, z: float, faces=None) -> "Solid":
        """A level line round the walls at height *z*: every wall (or only *faces*) that the height crosses is split
        there, as when a line is drawn across each facet of a many-sided wall. Corners shared by two walls stay one
        vertex, so the model stays closed."""
        z = float(z)
        targets = {}
        from shapely.ops import split

        roof = self.roof_faces()
        for f in (range(len(self.faces)) if faces is None else faces):
            n = self.normal(f)
            if roof[f] or n[2] < -ROOF_NZ:
                continue  # roofs and floors
            lo, hi = self._z_range(f)
            if not (lo + 1e-4 < z < hi - 1e-4):
                continue
            poly, o, u, v = self.polygon2d(f)
            if not poly.is_valid or abs(v[2]) < 1e-9:
                continue
            y = (z - o[2]) / v[2]  # u is level, so the height only changes along v
            x0, _y0, x1, _y1 = poly.bounds
            parts = _polygons(split(poly, LineString([(x0 - 1.0, y), (x1 + 1.0, y)])))
            if len(parts) >= 2:
                targets[int(f)] = parts
        if not targets:
            raise FaceError(f"No wall reaches {z:.2f} m: draw the line between the ground floor and the roof.")
        return self._replace_faces(targets)

    def roof_edge(self, f: int, point, soft_deg: float = 20.0):
        """The side of flat roof *f* nearest *point* and the walls standing under it: (a, b, walls), (a, b) the edge's
        vertices; *walls* every wall face under that straight side (a wall split by upright lines counts whole) or, round
        a curved wall, its facets that fold softly. None when *f* is not a flat roof or that side has no wall under it."""
        n = self.normal(f)
        if n[2] < FLAT_ROOF_NZ:
            return None
        p = np.asarray(point, float)
        best = None
        for a, b in _pairs(self.faces[f][0]):
            pa, pb = self.vertices[a], self.vertices[b]
            d = pb - pa
            t = float(np.clip(np.dot(p - pa, d) / max(float(np.dot(d, d)), 1e-12), 0.0, 1.0))
            dist = float(np.linalg.norm(p - (pa + t * d)))
            if best is None or dist < best[0]:
                best = (dist, int(a), int(b))
        if best is None:
            return None
        _, a, b = best
        ef = self._edge_faces()
        under = [g for g in ef.get((min(a, b), max(a, b)), []) if g != f and abs(self.normal(g)[2]) <= 0.1]
        if not under:
            return None
        g = under[0]
        ng = self.normal(g)
        dg = float(np.dot(ng, self.vertices[self.faces[g][0][0]]))
        walls = set(self.wall_run(g, soft_deg))
        for loop in self.faces[f]:  # the other walls under this straight side: in the same plane, under the roof
            for u, w in _pairs(loop):
                for h in ef.get((min(u, w), max(u, w)), []):
                    nh = self.normal(h)
                    if h != f and abs(nh[2]) <= 0.1 and float(np.dot(nh, ng)) > 0.9999 \
                            and abs(float(np.dot(ng, self.vertices[self.faces[h][0][0]])) - dg) < 1e-4:
                        walls.add(h)
        return a, b, sorted(walls)

    def pull_roof_edge(self, f: int, point, distance: float, thickness: float = ROOF_EDGE_THICKNESS,
                       soft_deg: float = 20.0) -> "Solid":
        """Pull the side of flat roof *f* nearest *point* out sideways by *distance* (in, when negative): the top
        *thickness* of the walls under that side moves out with the roof, which grows over the gap (a canopy or eaves
        reaching the next block); the walls below stay. A wall under the roof that is already a band (a line drawn
        across it, no taller than ROOF_EDGE_BAND_MAX) moves whole instead. The model stays closed, its faces outwards."""
        found = self.roof_edge(f, point, soft_deg)
        if found is None:
            raise FaceError("Pull out the side of a flat roof over a wall: this side has no wall under it.")
        a, _b, walls = found
        thickness = float(thickness)
        if not thickness > 0:
            raise FaceError("The roof edge must be thicker than 0.")
        z_top = float(self.vertices[a, 2])
        z_cut = z_top - thickness
        tall = [w for w in walls if self._z_range(w)[1] - self._z_range(w)[0] > ROOF_EDGE_BAND_MAX
                and self._z_range(w)[0] < z_cut - 1e-4]
        s = self.cut_walls(z_cut, faces=tall) if tall else self
        mine = set(walls)
        band = []
        for h in range(len(s.faces)):  # the parts of those walls right under the roof
            nh = s.normal(h)
            if abs(nh[2]) > 0.1:
                continue
            lo, hi = s._z_range(h)
            if abs(hi - z_top) > 1e-4 or (lo < z_cut - 1e-4 and hi - lo > ROOF_EDGE_BAND_MAX):
                continue
            poly, o, u, v = s.polygon2d(h)
            rp = (poly if poly.is_valid else poly.buffer(0)).representative_point()
            if rp.is_empty:
                continue
            inside = self.face_at(o + rp.x * u + rp.y * v, nh, tol=1e-3)  # a point of it, on one of those walls
            if inside in mine:
                band.append(h)
        if not band:
            raise FaceError("That roof edge has no wall under it to pull out.")
        out = s.push_pull(band, distance, through=False)
        return out.with_zones(self.zones) if self.zones else out

    def _z_range(self, f: int) -> tuple:
        z = self.vertices[[i for loop in self.faces[f] for i in loop], 2]
        return float(z.min()), float(z.max())

    def draw_on_face(self, f: int, points) -> "Solid":
        """Split face *f* by a shape drawn on it (3D points in its plane): the shape becomes its own face."""
        poly, o, u, v = self.polygon2d(f)
        q = np.asarray(points, float) - o
        shape = Polygon(np.column_stack([q @ u, q @ v])).buffer(0)
        inside = _polygons(poly.intersection(shape))
        if not inside:
            raise FaceError("Draw the shape on the face.")
        rest = _polygons(poly.difference(shape))
        if not rest:
            return self.copy()
        return self._replace_face(f, inside + rest)

    def split_face(self, f: int, a, b, *more) -> "Solid":
        """Split face *f* with the line from *a* to *b* (both on its edges), or with a bent line a, b, more...
        that starts and ends on its edges (a door outline from the floor edge and back, a stepped band)."""
        poly, o, u, v = self.polygon2d(f)
        pts = [np.array([(np.asarray(p, float) - o) @ u, (np.asarray(p, float) - o) @ v]) for p in (a, b, *more)]
        pts = [p for i, p in enumerate(pts) if i == 0 or np.linalg.norm(p - pts[i - 1]) > 1e-9]
        if len(pts) < 2 or max(np.linalg.norm(p - pts[0]) for p in pts) < 1e-3:
            raise FaceError("Draw a longer line.")
        d0 = (pts[0] - pts[1]) / np.linalg.norm(pts[0] - pts[1])
        d1 = (pts[-1] - pts[-2]) / np.linalg.norm(pts[-1] - pts[-2])
        line = LineString([pts[0] + d0 * 1e-4, *pts[1:-1], pts[-1] + d1 * 1e-4])  # just past the edges
        from shapely.ops import split

        parts = _polygons(split(poly, line))
        if len(parts) < 2:
            raise FaceError("Draw the line from one edge of the face to another.")
        return self._replace_face(f, parts)

    def offset_face(self, f: int, distance: float) -> "Solid":
        """A copy of the face's outline *distance* inside it, making a ring face and an inner face."""
        if distance <= 0:
            raise FaceError("Offset goes inwards: give a distance above 0.")
        poly, o, u, v = self.polygon2d(f)
        inner = _polygons(poly.buffer(-float(distance), join_style="mitre", mitre_limit=10.0))
        if not inner:
            raise FaceError(f"The face is too small for an offset of {distance:g} m.")
        rest = _polygons(poly.difference(shapely.union_all(inner)))
        return self._replace_face(f, inner + rest)

    def move_vertices(self, ids, delta) -> "Solid":
        """Move vertices (an edge, a corner); faces that bend are folded into triangles, as SketchUp does."""
        V = self.vertices.copy()
        V[sorted({int(i) for i in ids})] += np.asarray(delta, float)
        return self.at_corners(V)

    def at_corners(self, V, came: list | None = None) -> "Solid":
        """The solid with its vertices at *V*, folded as in :meth:`move_vertices`. *came* gets the number that each
        face of it had here."""
        ids = set(np.flatnonzero(np.any(V != self.vertices, axis=1)).tolist())
        moved = Solid(V, self.faces)
        faces, was = [], []
        for f, face in enumerate(moved.faces):
            flat = not ids & {i for loop in face for i in loop} or moved._planar(f)
            faces += [face] if flat else [[list(t)] for t in self._bent(f, V)]
            was += [f] * (len(faces) - len(was))
        out = Solid._cleaned(V, faces, drop_degenerate=True, came=was)
        if came is not None:
            came[:] = was
        out._check("move it that far")
        return out

    def _bent(self, f: int, V) -> list:
        """Face *f*, bent by its corners' new places *V*, cut into triangles between its corners. FaceError when it would
        cross itself."""
        _v, tris, _owner = Solid(V, [self.faces[f]]).triangles()
        if len(tris) and int(tris.max()) < len(V):
            return tris.tolist()
        poly, o, u, v = self.polygon2d(f)  # it crosses itself as seen square to its new way: as seen the old way
        ids = [i for loop in self.faces[f] for i in loop]
        xy = np.column_stack([(V[ids] - o) @ u, (V[ids] - o) @ v])
        ends = np.cumsum([len(loop) for loop in self.faces[f]])
        rings = np.split(xy, ends[:-1])
        bent = Polygon(rings[0], rings[1:])
        if bent.is_valid and bent.area > 1e-9 and bent.exterior.is_ccw == poly.exterior.is_ccw:
            from .outlines import triangulate_polygon

            out = [[ids[int(np.argmin(np.hypot(*(xy - p).T)))] for p in t] for t in triangulate_polygon(bent)]
            if all(len(set(t)) == 3 for t in out):
                return out
        raise FaceError("Can't move it that far: faces would pass through each other.")

    def scaled_z(self, base: float, factor: float) -> "Solid":
        k = float(factor)
        V = self.vertices.copy()
        V[:, 2] = base + (V[:, 2] - base) * k
        faces = tuple(tuple(loop[::-1] for loop in face) for face in self.faces) if k < 0 else self.faces
        zones = None if self.zones is None else [z.scaled_z(base, k) for z in self.zones]
        def up(P):
            P = P.copy()
            P[:, 2] = base + (P[:, 2] - base) * k
            return P
        return Solid(V, faces, zones, self._moved_marks(up))

    # ------------------------------------------------------------------ helpers
    def _planar(self, f: int, tol: float = 1e-4) -> bool:
        n = self.normal(f)
        p = self.vertices[[i for loop in self.faces[f] for i in loop]]
        return bool(np.all(np.abs((p - p.mean(0)) @ n) < tol))

    def _replace_face(self, f: int, polys2d) -> "Solid":
        """Face *f* becomes *polys2d* (in its own axes); points that were corners keep their vertex."""
        return self._replace_faces({f: polys2d})

    def _replace_faces(self, parts: dict) -> "Solid":
        """Each face f in *parts* becomes parts[f] (polygons in its own axes): the first keeps the face's place, the
        others are added at the end. Points that were corners keep their vertex; new points two faces share become
        one vertex (_cleaned welds them)."""
        V = [self.vertices]
        count = len(self.vertices)
        faces = [list(face) for face in self.faces]
        normals = {}
        for f, polys2d in parts.items():
            poly, o, u, v = self.polygon2d(f)
            normals[f] = self.normal(f)
            old = [i for loop in self.faces[f] for i in loop]
            oxy = np.column_stack([(self.vertices[old] - o) @ u, (self.vertices[old] - o) @ v])
            new_faces = []
            for p in polys2d:
                p = orient(p, 1.0)
                loops = []
                for ring in [p.exterior, *p.interiors]:
                    loop = []
                    for x, y in np.asarray(ring.coords)[:-1]:
                        k = int(np.argmin(np.hypot(oxy[:, 0] - x, oxy[:, 1] - y)))
                        if np.hypot(oxy[k, 0] - x, oxy[k, 1] - y) < 1e-7:
                            loop.append(old[k])
                        else:
                            V.append((o + x * u + y * v)[None])
                            loop.append(count)
                            count += 1
                    loops.append(loop)
                new_faces.append(loops)
            faces[f] = new_faces[0]
            faces += new_faces[1:]
        out = Solid._cleaned(np.vstack(V), faces)
        for f, n in normals.items():
            if float(np.dot(out.normal(f), n)) < 0.9:  # the new parts must still face the same way
                raise FaceError("That shape doesn't fit on the face.")
        return out

    def _check(self, what: str):
        for f in range(len(self.faces)):
            poly = self.polygon2d(f)[0]
            if not poly.is_valid and self._planar(f):
                raise FaceError(f"Can't {what}: faces would pass through each other.")

    @staticmethod
    def _cleaned(vertices, faces, drop_degenerate: bool = False, came: list | None = None) -> "Solid":
        """Weld vertices that touch, put vertices that lie on an edge into that edge (no gaps between faces), drop
        loops that collapsed, and drop unused vertices. *came*: one entry for each face; those of dropped ones go."""
        V = np.asarray(vertices, float).reshape(-1, 3)
        n = len(V)
        parent = np.arange(n)
        if n > 1:
            from scipy.spatial import cKDTree

            for i, j in sorted(cKDTree(V).query_pairs(WELD)):
                ri, rj = i, j
                while parent[ri] != ri:
                    ri = parent[ri]
                while parent[rj] != rj:
                    rj = parent[rj]
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            for i in range(n):
                r = i
                while parent[r] != r:
                    r = parent[r]
                parent[i] = r

        def tidy(loop):
            out = []
            for i in loop:
                r = int(parent[i])
                if not out or out[-1] != r:
                    out.append(r)
            while len(out) > 1 and out[0] == out[-1]:
                out.pop()
            changed = True  # a spike (a, b, a) folds back on itself: drop it
            while changed and len(out) >= 3:
                changed = False
                m = len(out)
                for k in range(m):
                    if out[(k - 1) % m] == out[(k + 1) % m]:
                        for i in sorted({k, (k + 1) % m}, reverse=True):
                            del out[i]
                        changed = True
                        break
            return out

        faces = [[tidy(loop) for loop in face] for face in faces]
        if came is not None:
            came[:] = [c for c, face in zip(came, faces) if len(face[0]) >= 3]
        faces = [[face[0]] + [h for h in face[1:] if len(h) >= 3] for face in faces if len(face[0]) >= 3]
        used = np.array(sorted({i for face in faces for loop in face for i in loop}), np.int64)
        if len(used):  # every edge at once: only the vertices near an edge are tested exactly against it
            P = V[used]
            spots = [(face, li) for face in faces for li in range(len(face))]
            loops = [face[li] for face, li in spots]
            A = np.fromiter((a for loop in loops for a in loop), np.int64)
            B = np.fromiter((b for loop in loops for b in loop[1:] + loop[:1]), np.int64)
            e, k = _edge_candidates(P, V[A], V[B])
            pa, d = V[A[e]], V[B[e]] - V[A[e]]
            L2 = np.einsum("ij,ij->i", d, d)
            t = np.einsum("ij,ij->i", P[k] - pa, d) / np.maximum(L2, 1e-18)
            off = np.linalg.norm(P[k] - (pa + t[:, None] * d), axis=1)
            hit = (L2 >= 1e-18) & (off < ON_EDGE) & (t > 1e-9) & (t < 1 - 1e-9) & (used[k] != A[e]) & (used[k] != B[e])
            e, k, t = e[hit], k[hit], t[hit]
            order = np.lexsort((t, e))  # by edge, then along it
            e, ins = e[order], used[k[order]]
            cut = np.searchsorted(e, np.arange(len(A) + 1))  # edge n's vertices are ins[cut[n]:cut[n + 1]]
            n = 0
            for (face, li), loop in zip(spots, loops):
                out = []
                for a in loop:
                    out.append(a)
                    out += ins[cut[n]:cut[n + 1]].tolist()
                    n += 1
                face[li] = out
        solid = Solid(V, faces)
        if drop_degenerate:
            twice_area = np.linalg.norm(_newells(V, [face[0] for face in solid.faces]), axis=1)
            solid = Solid(V, [face for face, a in zip(solid.faces, twice_area) if a > 1e-9])
            if came is not None:
                came[:] = [c for c, a in zip(came, twice_area) if a > 1e-9]
        return solid._compact()

    def _strip_collinear(self, tol: float = 1e-6) -> "Solid":
        """Drop redundant degree-2 strictly collinear mid-edge vertices (e.g. triangulation/BSP split artifacts on a
        straight gable edge) without touching corners or T-junctions (degree >= 3)."""
        V = self.vertices
        faces = [[list(lp) for lp in fc] for fc in self.faces]
        while True:
            nbrs = {}
            for fc in faces:
                for lp in fc:
                    for a, b in _pairs(lp):
                        nbrs.setdefault(a, set()).add(b)
                        nbrs.setdefault(b, set()).add(a)
            drop = []
            for v, ns in nbrs.items():
                if len(ns) != 2:
                    continue
                a, b = tuple(ns)
                ab = V[b] - V[a]
                L = float(np.linalg.norm(ab))
                if L < 1e-12:
                    continue
                av = V[v] - V[a]
                t = float(av @ ab) / (L * L)
                if 0.0 < t < 1.0 and float(np.linalg.norm(av - t * ab)) < tol:
                    drop.append(v)
            if not drop:
                break
            removed = False
            for v in sorted(drop):
                if all(len(lp) > 3 for fc in faces for lp in fc if v in lp):
                    for fc in faces:
                        for lp in fc:
                            if v in lp:
                                lp[:] = [i for i in lp if i != v]
                    removed = True
            if not removed:
                break
        return Solid(V, faces)._compact()

    # ------------------------------------------------------------------ Intersect Faces & Reverse / Orient Faces
    def intersect_faces(self, cutter_solids) -> "Solid":
        """Non-destructively imprint and split faces of *self* along exact intersection lines with *cutter_solids*.

        *cutter_solids* may be a single ``Solid``, a ``(V, F)`` triangle mesh tuple, or an iterable of them.
        Neither *self* nor any cutter solid is deleted; affected faces are cleanly partitioned along the intersection
        segments so the user can inspect or erase excess portions (roof valleys, dormers, pitched wall cuts).
        """
        return intersect_faces(self, cutter_solids)

    def reverse_face(self, f: int) -> "Solid":
        """Flip the loop winding (and therefore outward normal) of face *f*."""
        return reverse_face(self, f)

    def reverse_faces(self, faces=None) -> "Solid":
        """Flip the loop winding of *faces* (or every face when *faces* is None)."""
        return reverse_faces(self, faces)

    def orient_faces(self) -> "Solid":
        """Consistently orient all faces outward using connected-component edge propagation and signed volume."""
        return orient_faces(self)

    def _compact(self) -> "Solid":
        used = sorted({i for face in self.faces for loop in face for i in loop})
        remap = {old: k for k, old in enumerate(used)}
        return Solid(self.vertices[used] if used else np.zeros((0, 3)),
                     [[[remap[i] for i in loop] for loop in face] for face in self.faces])


def _tri_plane_segments(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                        plane_o: np.ndarray, plane_n: np.ndarray, eps: float = 1e-7) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exact intersection segment(s) between 3D triangle (p0, p1, p2) and plane (plane_o, plane_n)."""
    d0 = float(np.dot(p0 - plane_o, plane_n))
    d1 = float(np.dot(p1 - plane_o, plane_n))
    d2 = float(np.dot(p2 - plane_o, plane_n))
    if (d0 > eps and d1 > eps and d2 > eps) or (d0 < -eps and d1 < -eps and d2 < -eps):
        return []
    if abs(d0) <= eps and abs(d1) <= eps and abs(d2) <= eps:
        segs = []
        for a, b in ((p0, p1), (p1, p2), (p2, p0)):
            if float(np.linalg.norm(b - a)) > 1e-6:
                segs.append((a, b))
        return segs
    pts = []
    for (pa, da), (pb, db) in (((p0, d0), (p1, d1)), ((p1, d1), (p2, d2)), ((p2, d2), (p0, d0))):
        if abs(da) <= eps and abs(db) <= eps:
            pts.append(pa)
            pts.append(pb)
        elif abs(da) <= eps:
            pts.append(pa)
        elif abs(db) <= eps:
            pts.append(pb)
        elif (da > 0.0) != (db > 0.0):
            t = da / (da - db)
            pts.append(pa + t * (pb - pa))
    uniq = []
    for pt in pts:
        if not any(float(np.linalg.norm(pt - q)) < 1e-6 for q in uniq):
            uniq.append(pt)
    if len(uniq) < 2:
        return []
    if len(uniq) > 2:
        best_pair, best_d = (uniq[0], uniq[1]), -1.0
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                dist = float(np.linalg.norm(uniq[j] - uniq[i]))
                if dist > best_d:
                    best_d, best_pair = dist, (uniq[i], uniq[j])
        uniq = list(best_pair)
    if float(np.linalg.norm(uniq[1] - uniq[0])) <= 1e-6:
        return []
    return [(uniq[0], uniq[1])]


def _extract_lines(geom, min_len: float = 1e-6) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > min_len else []
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(_extract_lines(g, min_len))
        return out
    return []


def _split_face_by_segments(poly_f: Polygon, segs_2d: list[tuple[tuple[float, float], tuple[float, float]]],
                            tol: float = 1e-4) -> list[Polygon] | None:
    """Partition planar 2D polygon *poly_f* along 2D line segments *segs_2d*.
    Handles chords, T-junctions, roof valleys, and closed inner loops/islands (preserving holes).
    Returns list of disjoint CCW Polygons covering *poly_f*, or None if no split occurred."""
    if not segs_2d:
        return None
    if not poly_f.is_valid:
        polys = _polygons(poly_f.buffer(0))
        if not polys:
            return None
        poly_f = max(polys, key=lambda p: p.area)
    poly_f = orient(poly_f, 1.0)
    if poly_f.area <= 1e-8:
        return None
    bnd = poly_f.boundary
    clip_region = poly_f.buffer(tol)

    raw_ends = []
    for a, b in segs_2d:
        ls = LineString([a, b])
        if ls.length <= 1e-6:
            continue
        inter = ls.intersection(clip_region)
        for part in _extract_lines(inter, min_len=1e-6):
            coords = list(part.coords)
            for i in range(len(coords) - 1):
                p, q = coords[i], coords[i + 1]
                if math.hypot(q[0] - p[0], q[1] - p[1]) > 1e-6:
                    raw_ends.append([np.array(p, float), np.array(q, float)])
    if not raw_ends:
        return None

    # Snap endpoints near the face boundary onto the exact boundary so chords close cleanly
    for pair in raw_ends:
        for idx in (0, 1):
            pt = Point(float(pair[idx][0]), float(pair[idx][1]))
            if bnd.distance(pt) <= tol:
                snapped = bnd.interpolate(bnd.project(pt))
                pair[idx] = np.array([snapped.x, snapped.y], float)

    # Weld nearby segment endpoints to each other so chains / closed inner loops seal cleanly
    anchors: list[np.ndarray] = []
    for pair in raw_ends:
        for idx in (0, 1):
            p = pair[idx]
            matched = None
            for anc in anchors:
                if float(np.hypot(p[0] - anc[0], p[1] - anc[1])) <= tol:
                    matched = anc
                    break
            if matched is None:
                anchors.append(p)
            else:
                pair[idx] = matched

    lines = [bnd]
    for p, q in raw_ends:
        if float(np.hypot(q[0] - p[0], q[1] - p[1])) > 1e-6:
            lines.append(LineString([(float(p[0]), float(p[1])), (float(q[0]), float(q[1]))]))
    if len(lines) == 1:
        return None

    noded = shapely.unary_union(lines)
    raw_cells = [g for g in shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
                 if isinstance(g, Polygon) and g.is_valid and g.area > 1e-7]
    if not raw_cells:
        return None

    # Process smallest polygons first so closed inner loops carve holes out of enclosing cells cleanly
    covered = Polygon()
    pieces: list[Polygon] = []
    for cell in sorted(raw_cells, key=lambda g: g.area):
        rem = cell.difference(covered) if not covered.is_empty else cell
        for part in _polygons(rem, 1e-7):
            if poly_f.contains(part.representative_point()):
                pieces.append(orient(part, 1.0))
        covered = shapely.union(covered, cell) if not covered.is_empty else cell

    if not pieces:
        return None
    total_area = sum(p.area for p in pieces)
    if abs(total_area - poly_f.area) > max(1e-4, 1e-3 * poly_f.area):
        return None
    if len(pieces) == 1 and len(pieces[0].interiors) == len(poly_f.interiors):
        return None
    return pieces


def _cutter_mesh(item):
    """Extract (V, F) triangle soup from a Solid or a (V, F) tuple."""
    if item is None:
        return None
    if isinstance(item, Solid):
        if not len(item.faces) or not len(item.vertices):
            return None
        v, f, _ = item.triangles()
        return (v, f) if len(f) else None
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        v = np.asarray(item[0], float).reshape(-1, 3)
        f = np.asarray(item[1], np.int64).reshape(-1, 3)
        return (v, f) if len(f) else None
    return None


def intersect_faces(target_solid: Solid, cutter_solids) -> Solid:
    """Compute exact plane-plane intersection lines between *target_solid* faces and *cutter_solids* and
    imprint/split affected faces non-destructively (neither solid is deleted)."""
    if not isinstance(target_solid, Solid):
        raise TypeError("target_solid must be a Solid")
    if not len(target_solid.faces) or not len(target_solid.vertices):
        return target_solid.copy()
    if isinstance(cutter_solids, Solid) or (
            isinstance(cutter_solids, tuple) and len(cutter_solids) == 2
            and isinstance(cutter_solids[0], np.ndarray)):
        raw_cutters = [cutter_solids]
    else:
        raw_cutters = list(cutter_solids or ())

    t_lo, t_hi = target_solid.bounds
    cutters = []
    for item in raw_cutters:
        if item is target_solid:
            continue
        mesh = _cutter_mesh(item)
        if mesh is None:
            continue
        cv, cf = mesh
        c_lo, c_hi = cv.min(axis=0), cv.max(axis=0)
        if np.any(t_lo > c_hi + 1e-4) or np.any(t_hi < c_lo - 1e-4):
            continue
        tris = cv[cf]  # (M, 3, 3)
        tri_lo = tris.min(axis=1)
        tri_hi = tris.max(axis=1)
        cutters.append((tris, tri_lo, tri_hi))
    if not cutters:
        return target_solid.copy()

    normals = target_solid.normals()
    parts: dict[int, list[Polygon]] = {}
    for f, face in enumerate(target_solid.faces):
        f_verts = target_solid.vertices[face[0]]
        f_lo = f_verts.min(axis=0) - 1e-4
        f_hi = f_verts.max(axis=0) + 1e-4
        poly_f, o, u, v = target_solid.polygon2d(f)
        n = normals[f]
        segs_2d: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for tris, tri_lo, tri_hi in cutters:
            mask = np.all(tri_hi >= f_lo, axis=1) & np.all(tri_lo <= f_hi, axis=1)
            for idx in np.flatnonzero(mask):
                p0, p1, p2 = tris[idx]
                for a3, b3 in _tri_plane_segments(p0, p1, p2, o, n):
                    da, db = a3 - o, b3 - o
                    segs_2d.append(((float(da @ u), float(da @ v)), (float(db @ u), float(db @ v))))
        if not segs_2d:
            continue
        split = _split_face_by_segments(poly_f, segs_2d)
        if split is not None:
            parts[f] = split

    if not parts:
        return target_solid.copy()
    out = target_solid._replace_faces(parts)
    if target_solid.zones is not None:
        out = out.with_zones(target_solid.zones)
    marks = out.carried_marks(target_solid.marks)
    if marks is not None:
        out = out.with_marks(marks)
    return out


def reverse_face(solid: Solid, f: int) -> Solid:
    """Flip the loop winding of face *f* on *solid*, inverting its normal."""
    if not isinstance(solid, Solid):
        raise TypeError("solid must be a Solid")
    fi = int(f)
    if fi < 0 or fi >= len(solid.faces):
        raise FaceError(f"Face index {fi} out of range (0..{len(solid.faces) - 1}).")
    new_faces = [
        [list(lp[::-1]) for lp in face] if i == fi else [list(lp) for lp in face]
        for i, face in enumerate(solid.faces)
    ]
    return Solid(solid.vertices.copy(), new_faces, solid.zones, solid.marks)


def reverse_faces(solid: Solid, faces=None) -> Solid:
    """Flip the loop winding of the given *faces* (or all faces when *faces* is None)."""
    if not isinstance(solid, Solid):
        raise TypeError("solid must be a Solid")
    if not solid.faces:
        return solid.copy()
    if faces is None:
        sel = set(range(len(solid.faces)))
    else:
        sel = {int(i) for i in faces}
        for fi in sel:
            if fi < 0 or fi >= len(solid.faces):
                raise FaceError(f"Face index {fi} out of range (0..{len(solid.faces) - 1}).")
    if not sel:
        return solid.copy()
    new_faces = [
        [list(lp[::-1]) for lp in face] if i in sel else [list(lp) for lp in face]
        for i, face in enumerate(solid.faces)
    ]
    return Solid(solid.vertices.copy(), new_faces, solid.zones, solid.marks)


def orient_faces(solid: Solid) -> Solid:
    """Consistently orient all faces of *solid* outward using edge-consistency BFS and signed volume."""
    if not isinstance(solid, Solid):
        raise TypeError("solid must be a Solid")
    nf = len(solid.faces)
    if nf == 0:
        return solid.copy()

    # Map undirected edge (min, max) -> list of (face_idx, +1 if a<b else -1)
    edge_uses: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fi, face in enumerate(solid.faces):
        for loop in face:
            for a, b in _pairs(loop):
                if a == b:
                    continue
                if a < b:
                    edge_uses.setdefault((a, b), []).append((fi, 1))
                else:
                    edge_uses.setdefault((b, a), []).append((fi, -1))

    adj: list[list[tuple[int, bool]]] = [[] for _ in range(nf)]
    for uses in edge_uses.values():
        if len(uses) == 2 and uses[0][0] != uses[1][0]:
            (f1, d1), (f2, d2) = uses
            # Manifold adjacent faces must traverse shared edge in opposite directions;
            # if d1 == d2, one face must be flipped relative to the other.
            same_dir = (d1 == d2)
            adj[f1].append((f2, same_dir))
            adj[f2].append((f1, same_dir))

    visited = [False] * nf
    flip = [False] * nf
    for seed in range(nf):
        if visited[seed]:
            continue
        comp = [seed]
        visited[seed] = True
        flip[seed] = False
        q_idx = 0
        while q_idx < len(comp):
            cur = comp[q_idx]
            q_idx += 1
            for nb, must_differ in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    flip[nb] = (not flip[cur]) if must_differ else flip[cur]
                    comp.append(nb)

        comp_faces = [
            [list(lp[::-1]) for lp in solid.faces[f]] if flip[f] else [list(lp) for lp in solid.faces[f]]
            for f in comp
        ]
        comp_solid = Solid(solid.vertices, comp_faces)
        vol = comp_solid.volume()
        if comp_solid.is_closed() or abs(vol) > 1e-6:
            invert_comp = vol < 0.0
        else:
            verts_used = sorted({i for f in comp for lp in solid.faces[f] for i in lp})
            center = solid.vertices[verts_used].mean(axis=0) if verts_used else np.zeros(3)
            score = 0.0
            for idx_local in range(len(comp)):
                n_f = comp_solid.normal(idx_local)
                c_f = comp_solid.centroid(idx_local)
                score += comp_solid.area(idx_local) * float(np.dot(n_f, c_f - center))
            invert_comp = score < 0.0
        if invert_comp:
            for f in comp:
                flip[f] = not flip[f]

    new_faces = [
        [list(lp[::-1]) for lp in solid.faces[f]] if flip[f] else [list(lp) for lp in solid.faces[f]]
        for f in range(nf)
    ]
    return Solid(solid.vertices.copy(), new_faces, solid.zones, solid.marks)


def _flat_faces_tagged(V: np.ndarray, F: np.ndarray, tags: np.ndarray, merge_tags: set,
                       angle_deg: float = 0.5, dist: float = 1e-3) -> list:
    """Merge coplanar adjacent triangles into planar face loops while preserving boundaries between distinct
    untouched source faces (e.g. user-drawn split lines on a wall survive carving an adjacent face through)."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return []
    tags = np.asarray(tags, np.int64).reshape(-1)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    off = np.einsum("ij,ij->i", n, a)
    parent = np.arange(len(F))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ef = {}
    for fi, tri in enumerate(F):
        for k in range(3):
            u, v = int(tri[k]), int(tri[(k + 1) % 3])
            ef.setdefault((min(u, v), max(u, v)), []).append((fi, (u, v)))
    cos = math.cos(math.radians(angle_deg))
    for uses in ef.values():
        if len(uses) == 2:
            f, g = uses[0][0], uses[1][0]
            tf, tg = int(tags[f]), int(tags[g])
            if tf != tg and tf not in merge_tags and tg not in merge_tags:
                continue
            if n[f] @ n[g] >= cos and abs(off[f] - off[g]) < dist:
                parent[find(g)] = find(f)
    groups = {}
    for fi in range(len(F)):
        groups.setdefault(find(fi), []).append(fi)
    faces = []
    for members in groups.values():
        if len(members) == 1:
            faces.append([[int(i) for i in F[members[0]]]])
            continue
        own = {(int(F[fi, k]), int(F[fi, (k + 1) % 3])) for fi in members for k in range(3)}
        nxt = {}
        simple = True
        for u, v in own:
            if (v, u) not in own:
                if u in nxt:
                    simple = False
                    break
                nxt[u] = v
        loops, seen = [], set()
        for start in (list(nxt) if simple else []):
            if start in seen:
                continue
            loop, u = [], start
            while u not in seen:
                seen.add(u)
                loop.append(u)
                u = nxt.get(u)
                if u is None:
                    simple = False
                    break
            if not simple or u != start:
                simple = False
                break
            loops.append(loop)
        normal = n[members].sum(axis=0)
        normal /= max(np.linalg.norm(normal), 1e-300)
        signed = [float(np.cross(V[lp], np.roll(V[lp], -1, axis=0)).sum(axis=0) @ normal) for lp in loops]
        outer = [k for k, s in enumerate(signed) if s > 0]
        if not simple or len(outer) != 1:
            faces.extend([[int(i) for i in F[fi]]] for fi in members)
            continue
        faces.append([loops[outer[0]]] + [lp for k, lp in enumerate(loops) if k != outer[0]])
    return faces
