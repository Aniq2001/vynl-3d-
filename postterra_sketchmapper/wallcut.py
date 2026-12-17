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

from collections import Counter
from dataclasses import dataclass, field, replace
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import split as shapely_split

from .solid import FaceError, Solid, _newell, _polygons, face_axes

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
DEFAULT_DETACH_THICKNESS = 0.25  # m: default slab thickness when detaching a cut face as a separate part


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


# =========================================================================== cutting a shape into a solid
@dataclass
class CutPlan:
    """A shape ready to cut into face *face* of a solid (plan_cut): its outline in the face's own axes (cut to the
    face, the sill kept), what lies behind it, and whether a hole right through is allowed."""
    face: int
    outline: np.ndarray  # (N, 2) counter-clockwise in the face's axes (origin o, axes u, v)
    o: np.ndarray
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray  # the face's outward normal
    kind: str  # "wall" or "roof": what the face is, so what the cut's own faces look like
    inside: bool  # WALL_LEFT of the face left all round the shape
    thickness: float | None  # how far the solid goes behind the shape (along -n)
    back: int | None  # the face behind, when the whole shape lands on it
    through_reason: str | None  # None: a hole through is allowed; else why not
    max_depth: float  # the deepest push in (thickness - WALL_LEFT)
    _far: np.ndarray = field(default=None, repr=False)

    def points3d(self) -> np.ndarray:
        return self.o + self.outline[:, :1] * self.u + self.outline[:, 1:2] * self.v

    def middle3d(self) -> np.ndarray:
        q = Polygon(self.outline).representative_point()
        return self.o + q.x * self.u + q.y * self.v

    def far_ends(self) -> np.ndarray:
        """How far behind each outline point the back face is (a hole through ends there)."""
        return self._far


def _ray_hits(origins, direction, V, F) -> np.ndarray:
    """For each origin, the distance along *direction* to the nearest triangle of (V, F) (inf when none)."""
    origins = np.asarray(origins, float)
    if not len(F):
        return np.full(len(origins), np.inf)
    T = np.asarray(V, float)[np.asarray(F, np.int64)]
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    d = np.asarray(direction, float)
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    T0, e1, e2, p, det = T[ok, 0], e1[ok], e2[ok], p[ok], det[ok]
    out = np.full(len(origins), np.inf)
    for i, o in enumerate(origins):
        s = o - T0
        a = np.einsum("ij,ij->i", s, p) / det
        q = np.cross(s, e1)
        b = (q @ d) / det
        t = np.einsum("ij,ij->i", e2, q) / det
        hit = (a >= -1e-9) & (b >= -1e-9) & (a + b <= 1 + 1e-9) & (t > 1e-7)
        if hit.any():
            out[i] = float(t[hit].min())
    return out


def plan_cut(s, f: int, outline3d, tris=None, floor: float | None = None) -> CutPlan:
    """Get a shape (3D points on face *f*) ready to cut: cut to the face; on a wall standing on the building's foot,
    kept SILL above it; and, behind it, how thick the solid is and whether a hole right through can be made.
    *tris*: the solid's triangles (V, F), when the caller has them already. *floor*: the building's foot (default
    the solid's lowest point; -inf for a roof piece, whose bottom sits on the walls)."""
    poly, o, u, v = s.polygon2d(f)
    n = s.normal(f)
    q = np.asarray(outline3d, float) - o
    shape = shapely.make_valid(Polygon(np.column_stack([q @ u, q @ v])))
    wall = abs(float(n[2])) < 0.3
    base = float(s.vertices[:, 2].min()) if floor is None else float(floor)
    face_low = float(s.vertices[[i for loop in s.faces[f] for i in loop], 2].min())
    if wall and face_low - base < 1e-3 and v[2] > 1e-6:  # a door down to the floor: keep a sill
        y = (base + SILL - o[2]) / v[2]
        x0, _y0, x1, y1 = shape.bounds
        shape = shape.intersection(shapely.box(x0 - 1.0, y, x1 + 1.0, max(y1, y) + 1.0))
    shape = _largest(shape.intersection(poly.buffer(0) if not poly.is_valid else poly))
    if shape is None or max(shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1]) < SMALLEST:
        raise FaceError("Draw the shape on the face.")
    outline = _ccw(shape.exterior.coords)
    kind = "roof" if s.roof_faces()[f] else "wall"
    inside = bool(poly.buffer(-WALL_LEFT + 1e-7).covers(Polygon(outline)))
    plan = CutPlan(f, outline, o, u, v, n, kind, inside, None, None, None, math.inf)
    pts = plan.points3d()
    V, F = (s.triangles()[:2] if tris is None else tris)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if len(F):  # leave out the triangles in the front face's own plane
        on_front = np.all(np.abs((V[F] - o) @ n) < 1e-6, axis=1)
        F = F[~on_front]
    rays = np.vstack([pts, plan.middle3d()[None]])
    far = _ray_hits(rays, -n, V, F)
    plan._far = far[:-1]
    if np.all(np.isfinite(far)):
        plan.thickness = float(far.min())
        plan.max_depth = max(0.0, plan.thickness - WALL_LEFT)
        hits = rays - far[:, None] * n
        g = s.face_at(hits[-1], tol=1e-3)
        if g is not None:
            gp, go, gu, gv = s.polygon2d(g)
            gn = s.normal(g)
            on_plane = np.all(np.abs((hits - go) @ gn) < 1e-4)
            hq = hits[:-1] - go
            hole = Polygon(np.column_stack([hq @ gu, hq @ gv]))
            if on_plane and hole.is_valid and gp.buffer(-WALL_LEFT + 1e-7).covers(hole):
                plan.back = int(g)
    if not wall or kind != "wall":
        plan.through_reason = "A hole through goes through a wall, not a roof or floor"
    elif not inside:
        plan.through_reason = "Leave 2 cm of wall round a hole through"
    elif plan.back is None:
        plan.through_reason = "The back isn't one flat wall behind the shape"
    return plan


def _through(s, plan: CutPlan):
    """*s* with a hole along the plan's shape from its face right through to the face behind."""
    from .solid import Solid

    f, g = plan.face, plan.back
    poly, o, u, v = s.polygon2d(f)
    shape = Polygon(plan.outline)
    front = plan.points3d()
    gp, go, gu, gv = s.polygon2d(g)
    gn = s.normal(g)
    t = ((front - go) @ gn) / float(plan.n @ gn)  # along -n to the back face's plane
    back = front - t[:, None] * plan.n
    bq = back - go
    hole = Polygon(np.column_stack([bq @ gu, bq @ gv]))
    rest_front = _polygons(poly.difference(shape))
    rest_back = _polygons(gp.difference(hole))
    if not rest_front or not rest_back:
        raise FaceError("Leave 2 cm of wall round a hole through")
    opened = s._replace_faces({f: rest_front, g: rest_back})
    k = len(opened.vertices)
    m = len(front)
    V = np.vstack([opened.vertices, front, back])
    sides = [[[k + i, k + (i + 1) % m, k + m + (i + 1) % m, k + m + i]] for i in range(m)]
    out = Solid._cleaned(V, opened.faces + sides)
    if not out.is_closed():
        raise FaceError("The hole couldn't be made there: try a smaller shape.")
    return out, float(t.max())


def cut(s, plan: CutPlan, depth: float, through: bool = False):
    """*s* with the planned shape pushed in (*depth* < 0, at most plan.max_depth), pulled out (> 0), opened right
    through (*through*), or only drawn as a face of its own (depth 0). Returns a new Solid whose cut zones (see
    solid.CutZone) end with this cut, so the cut's faces keep the look of the face it was cut from."""
    from .solid import CutZone

    before = tuple(s.zones or ())
    if through:
        if plan.through_reason is not None:
            raise FaceError(plan.through_reason)
        out, thick = _through(s, plan)
        return out.with_zones(before + (CutZone(plan.points3d(), plan.n.copy(), -thick, True, plan.kind),))
    depth = float(depth)
    drawn = s.draw_on_face(plan.face, plan.points3d())
    if abs(depth) < 1e-9:  # kept as a zone of depth 0: a Push/Pull of that face later takes it along (follow_push)
        return drawn.with_zones(before + (CutZone(plan.points3d(), plan.n.copy(), 0.0, False, plan.kind),))
    if depth < 0:
        depth = max(depth, -plan.max_depth)
        if depth > -1e-6:
            raise FaceError("There's no room behind that face to push into.")
    g = drawn.face_at(plan.middle3d(), plan.n, tol=0.01)
    if g is None:
        raise FaceError("The shape could not be drawn on that face.")
    out = drawn.push_pull(g, depth)
    return out.with_zones(before + (CutZone(plan.points3d(), plan.n.copy(), depth, False, plan.kind),))


def follow_push(s, f, distance: float, zones) -> tuple:
    """The cut zones of *s* after its face *f* is pushed *distance* along its normal (Push/Pull): a cut whose end
    face it is (a recess's back, a bump's top, a shape kept as a face) goes as deep as that face now goes, so its
    sides keep the look of the face it was cut from. Other cuts stay as they are."""
    from dataclasses import replace

    from .solid import ZONE_TOL

    n = s.normal(f)
    loop = s.vertices[s.faces[f][0]]
    out = []
    for z in zones:
        o, u, v, poly = z._shape[:4]
        if not z.through and float(n @ z.normal) > 1 - 1e-6:
            q = loop - o
            if (np.all(np.abs(q @ z.normal - z.depth) <= ZONE_TOL)  # in the plane of the cut's end
                    and shapely.covers(poly, shapely.points(np.column_stack([q @ u, q @ v]))).all()):
                z = replace(z, depth=float(z.depth + distance))
        out.append(z)
    return tuple(out)


def recut(s, zones, floor: float | None = None):
    """(solid, kept, lost): *s* (a new roof on the same walls) with the cuts *zones* (CutZone, oldest first) made
    again, each where it was and as deep. A cut whose face is gone (a cut in the old roof) or that no longer fits is
    lost; the solid's zones are the cuts that came back. *floor*: as plan_cut's."""
    out = s.with_zones(())
    kept = lost = 0
    for zone in zones or ():
        o, u, v = zone._shape[:3]
        q = Polygon(np.column_stack([(zone.outline - o) @ u, (zone.outline - o) @ v])).representative_point()
        f = out.face_at(o + q.x * u + q.y * v, zone.normal, tol=0.05)
        if f is None:
            lost += 1
            continue
        try:
            out = cut(out, plan_cut(out, f, zone.outline, floor=floor), zone.depth, zone.through)
            kept += 1
        except FaceError:
            lost += 1
    return out, kept, lost


# =========================================================================== the live preview
def _lift(xy, o, u, v) -> np.ndarray:
    xy = np.asarray(xy, float).reshape(-1, 2)
    return o + xy[:, :1] * u + xy[:, 1:2] * v


def _flat_mesh(geom, o, u, v) -> tuple:
    """(vertices, triangles) of a 2D (multi)polygon in the plane o + x u + y v, facing u x v."""
    from .outlines import triangulate_polygon

    tris = [t for p in _polygons(geom) if p.area > 1e-12 for t in [triangulate_polygon(p)] if len(t)]
    if not tris:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    t = np.concatenate(tris)
    return _lift(t.reshape(-1, 2), o, u, v), np.arange(len(t) * 3, dtype=np.int64).reshape(-1, 3)


def _on_face(s, g, V, F) -> np.ndarray:
    """Which triangles (V, F) lie on face *g* of *s*: in its plane, facing its way, their middle on it."""
    if not len(F):
        return np.zeros(0, bool)
    poly, o, u, v = s.polygon2d(g)
    n = s.normal(g)
    T = V[F]
    flat = np.all(np.abs((T - o) @ n) < 1e-5, axis=1)
    facing = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]) @ n > 0
    mid = T.mean(axis=1) - o
    inside = shapely.contains_xy(poly.buffer(1e-6), mid @ u, mid @ v)
    return flat & facing & inside


class CutPreview:
    """The building while a shape is pushed or pulled: its own triangles less the face the shape is on, plus pieces
    made once (the face less the shape, the shape's cap; for a hole through, the face behind less the hole), so each
    mesh() only moves the cap and makes the sides (numpy). A shape that touches the face's edge (*exact*) runs the
    real cut every time instead.

    *V, F, kinds*: the building's own triangles (Project.building_triangles)."""

    def __init__(self, s, plan: CutPlan, V, F, kinds):
        from .outlines import ROOF, WALL, solid_kinds

        self.s, self.plan = s, plan
        self.exact = not plan.inside
        self.kind = ROOF if plan.kind == "roof" else WALL
        self._zmin = float(s.vertices[:, 2].min())
        self._through_mesh = None
        if self.exact:
            return
        V = np.asarray(V, float).reshape(-1, 3)
        F = np.asarray(F, np.int64).reshape(-1, 3)
        kinds = np.asarray(kinds, np.uint8)
        self._V, self._F, self._K = V, F, kinds
        self._face_kinds = solid_kinds(s)
        front = _on_face(s, plan.face, V, F)
        self._keep = ~front
        poly = s.polygon2d(plan.face)[0]
        shape = Polygon(plan.outline)
        self._front = _flat_mesh(poly.difference(shape), plan.o, plan.u, plan.v)
        self._cap = _flat_mesh(shape, plan.o, plan.u, plan.v)
        self._ring = plan.points3d()
        self._base = self._join([(V, F[self._keep], kinds[self._keep]),
                                 (*self._front, self._face_kinds[plan.face])])

    @staticmethod
    def _join(parts) -> tuple:
        Vs, Fs, Ks, off = [], [], [], 0
        for v, f, k in parts:
            if not len(f):
                continue
            Vs.append(v)
            Fs.append(f + off)
            Ks.append(np.broadcast_to(np.asarray(k, np.uint8), (len(f),)))
            off += len(v)
        if not Fs:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8)
        return np.vstack(Vs), np.vstack(Fs), np.concatenate(Ks)

    def _sides(self, front, back) -> tuple:
        """(vertices, triangles, kinds) of the quads from ring *front* to ring *back* (in front of it for a bump,
        behind it for a recess or a hole: the same winding faces out of the solid either way)."""
        m = len(front)
        i = np.arange(m)
        j = (i + 1) % m
        F = np.vstack([np.column_stack([i, j, m + j]), np.column_stack([i, m + j, m + i])])
        V = np.vstack([front, back])
        return V, F, self._kinds_of(V, F)

    def _kinds_of(self, V, F) -> np.ndarray:
        from .outlines import FLOOR, ROOF, WALL

        if self.kind == ROOF:
            return np.full(len(F), ROOF, np.uint8)
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        ground = np.all(T[:, :, 2] - self._zmin < 0.05, axis=1)
        return np.where((nz < -0.7) & ground, FLOOR, WALL).astype(np.uint8)

    def mesh(self, depth: float, through: bool = False) -> tuple:
        """(vertices, triangles, kinds) of the building with the shape pushed in (*depth* < 0), pulled out (> 0) or
        right through (*through*); kinds are outlines.WALL / ROOF / FLOOR."""
        from .outlines import solid_mesh

        plan = self.plan
        if through and plan.through_reason is not None:
            raise FaceError(plan.through_reason)
        if self.exact:
            return solid_mesh(cut(self.s, plan, depth, through))
        if through:
            if self._through_mesh is None:
                self._through_mesh = self._make_through()
            return self._through_mesh
        depth = float(depth)
        if depth < 0:
            depth = max(depth, -plan.max_depth)
        cv, cf = self._cap
        cap = cv + plan.n * depth
        parts = [self._base, (cap, cf, self._kinds_of(cap, cf) if len(cf) else np.zeros(0, np.uint8))]
        if abs(depth) > 1e-9:
            parts.append(self._sides(self._ring, self._ring + plan.n * depth))
        return self._join(parts)

    def _make_through(self) -> tuple:
        plan, s = self.plan, self.s
        g = plan.back
        back = _on_face(s, g, self._V, self._F)
        keep = self._keep & ~back
        gp, go, gu, gv = s.polygon2d(g)
        gn = s.normal(g)
        t = ((self._ring - go) @ gn) / float(plan.n @ gn)
        ring_back = self._ring - t[:, None] * plan.n
        q = ring_back - go
        hole = Polygon(np.column_stack([q @ gu, q @ gv]))
        parts = [(self._V, self._F[keep], self._K[keep]),
                 (*self._front, self._face_kinds[plan.face]),
                 (*_flat_mesh(gp.difference(hole), go, gu, gv), self._face_kinds[g]),
                 self._sides(self._ring, ring_back)]
        return self._join(parts)


# =========================================================================== straight line face cut & block slice
def line_cut_face(s: Solid, f: int, p0, p1, extend_to_boundary: bool = True) -> Solid:
    """Split face *f* of *s* along the straight line from *p0* to *p1* (3D points on or near the face plane).
    With *extend_to_boundary* (default True), a line drawn inside the face is extended to the face's edges so the
    face splits cleanly into two independently editable halves."""
    poly, o, u, v = s.polygon2d(f)
    if not poly.is_valid:
        poly = _largest(poly.buffer(0))
        if poly is None:
            raise FaceError("That face can't be split.")
    q0, q1 = np.asarray(p0, float)[:3] - o, np.asarray(p1, float)[:3] - o
    a2 = np.array([float(q0 @ u), float(q0 @ v)])
    b2 = np.array([float(q1 @ u), float(q1 @ v)])
    d2 = b2 - a2
    length = float(np.hypot(*d2))
    if length < SMALLEST:
        raise FaceError("Draw a longer cut line (at least 1 cm).")
    dir2 = d2 / length
    parts = _polygons(shapely_split(poly, LineString([a2 - dir2 * 1e-4, b2 + dir2 * 1e-4])))
    if len(parts) < 2 and extend_to_boundary:
        bx0, by0, bx1, by1 = poly.bounds
        span = math.hypot(bx1 - bx0, by1 - by0) + 10.0
        parts = _polygons(shapely_split(poly, LineString([a2 - dir2 * span, b2 + dir2 * span])))
    if len(parts) < 2:
        raise FaceError("Draw the line across the face to split it.")
    out = s._replace_face(f, parts)
    if s.zones:
        out = out.with_zones(s.zones)
    if s.marks:
        out = out.with_marks(out.carried_marks(s.marks))
    return out


def line_cut_building(prj, bid: int, point, normal, p0, p1, checkpoint: bool = True):
    """Split the face of building *bid* under *point* along the straight line *p0*..*p1* (one undo step).
    Works on both wall faces and roof faces (including separate RoofPiece roofs)."""
    return prj._edit_drawn(int(bid), point, normal, (p0, p1), lambda s, f: line_cut_face(s, f, p0, p1),
                           checkpoint=checkpoint)


def _connected_shells(s: Solid) -> list[Solid]:
    """Connected components of *s* sharing edges: [s] for a single closed solid, or one Solid per closed shell
    (e.g. walls + overhanging roof piece from roofs.whole)."""
    nf = len(s.faces)
    if nf <= 1:
        return [s]
    parent = list(range(nf))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for fs in s._edge_faces().values():
        if len(fs) >= 2:
            r0 = find(fs[0])
            for g in fs[1:]:
                parent[find(g)] = r0
    groups: dict[int, list[int]] = {}
    for f in range(nf):
        groups.setdefault(find(f), []).append(f)
    if len(groups) == 1:
        return [s]
    return [Solid(s.vertices, [s.faces[f] for f in members])._compact() for members in groups.values()]


def _extract_cap_loops(vertices: np.ndarray, cap_edges: list[tuple[int, int]], origin: np.ndarray,
                       u_c: np.ndarray, v_c: np.ndarray) -> list[list[int]]:
    """Trace directed boundary edges on the slicing plane into simple closed vertex-index loops."""
    if not cap_edges:
        return []
    outgoing: dict[int, list[int]] = {}
    xy: dict[int, tuple[float, float]] = {}
    for ei, (a, b) in enumerate(cap_edges):
        outgoing.setdefault(a, []).append(ei)
        for vi in (a, b):
            if vi not in xy:
                d = vertices[vi] - origin
                xy[vi] = (float(d @ u_c), float(d @ v_c))
    used = [False] * len(cap_edges)
    loops: list[list[int]] = []
    limit = len(cap_edges) + 2
    for start_ei, (a, b) in enumerate(cap_edges):
        if used[start_ei]:
            continue
        used[start_ei] = True
        loop = [a]
        prev, curr = a, b
        steps = 0
        while curr != a and steps < limit:
            loop.append(curr)
            cands = [ei for ei in outgoing.get(curr, ()) if not used[ei]]
            if not cands:
                break
            if len(cands) == 1:
                nxt_ei = cands[0]
            else:
                px, py = xy[prev]
                cx, cy = xy[curr]
                back_ang = math.atan2(py - cy, px - cx)

                def _turn(ei: int) -> float:
                    nx, ny = xy[cap_edges[ei][1]]
                    ang = (math.atan2(ny - cy, nx - cx) - back_ang) % (2.0 * math.pi)
                    return ang if ang > 1e-12 else 2.0 * math.pi

                nxt_ei = max(cands, key=_turn)
            used[nxt_ei] = True
            prev, curr = curr, cap_edges[nxt_ei][1]
            steps += 1
        if curr == a and len(loop) >= 3:
            loops.append(loop)
    return loops


def _cap_faces_from_edges(vertices: np.ndarray, cap_edges: list[tuple[int, int]], origin: np.ndarray,
                          cap_normal: np.ndarray) -> list[list[list[int]]]:
    """Build planar cap face(s) [outer_loop, hole_loop...] facing *cap_normal* from unmatched boundary edges."""
    u_c, v_c = face_axes(cap_normal)
    loops = _extract_cap_loops(vertices, cap_edges, origin, u_c, v_c)
    if not loops:
        return []
    outers = []  # (Polygon, loop)
    holes = []  # (Point, loop)
    for lp in loops:
        pts = vertices[lp] - origin
        xy = np.column_stack([pts @ u_c, pts @ v_c])
        area = 0.5 * float(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(np.roll(xy[:, 0], -1), xy[:, 1]))
        if area > 1e-9:
            outers.append((Polygon(xy), lp))
        elif area < -1e-9:
            hp = Polygon(xy)
            rep = hp.representative_point() if not hp.is_empty else Point(float(xy[0, 0]), float(xy[0, 1]))
            holes.append((rep, lp))
    if not outers:
        return []
    nested: list[list[list[int]]] = [[lp] for _poly, lp in outers]
    for rep, hlp in holes:
        owners = [(poly.area, idx) for idx, (poly, _lp) in enumerate(outers) if poly.buffer(1e-6).covers(rep)]
        if owners:
            nested[min(owners)[1]].append(hlp)
    return nested


def _clip_single_shell(s: Solid, origin: np.ndarray, normal: np.ndarray) -> Solid | None:
    """Clip a single closed shell *s* against the half-space ``(X - origin) · normal >= 0`` and cap the cut."""
    tol = 1e-7
    snap = 1e-6
    dists = (s.vertices - origin) @ normal
    if float(dists.max()) <= tol:
        return None
    if float(dists.min()) >= -tol:
        return s.copy()

    V_chunks = []
    v_count = 0
    kept_faces = []

    def _add_pts(pts3d: np.ndarray) -> list[int]:
        nonlocal v_count
        pts3d = np.asarray(pts3d, float).reshape(-1, 3).copy()
        d = (pts3d - origin) @ normal
        near = np.abs(d) < snap
        if np.any(near):
            pts3d[near] -= d[near, None] * normal
        V_chunks.append(pts3d)
        idx = list(range(v_count, v_count + len(pts3d)))
        v_count += len(pts3d)
        return idx

    for f, face in enumerate(s.faces):
        ids = [i for loop in face for i in loop]
        vd = dists[ids]
        if float(vd.max()) <= tol:
            continue
        if float(vd.min()) >= -tol:
            kept_faces.append([_add_pts(s.vertices[loop]) for loop in face])
            continue
        poly, o, u, v = s.polygon2d(f)
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
        a, b = float(u @ normal), float(v @ normal)
        c = float((o - origin) @ normal)
        L = math.hypot(a, b)
        if L < 1e-12:
            if c > tol:
                kept_faces.append([_add_pts(s.vertices[loop]) for loop in face])
            continue
        nx, ny, off = a / L, b / L, c / L
        bx0, by0, bx1, by1 = poly.bounds
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        big = max(bx1 - bx0, by1 - by0, 1.0) * 10.0 + 100.0
        dc = nx * cx + ny * cy + off
        px, py = cx - nx * dc, cy - ny * dc
        tx, ty = -ny, nx
        half = Polygon([
            (px - tx * big, py - ty * big),
            (px + tx * big, py + ty * big),
            (px + tx * big + nx * big, py + ty * big + ny * big),
            (px - tx * big + nx * big, py - ty * big + ny * big),
        ])
        for kp in _polygons(poly.intersection(half), min_area=1e-9):
            kp = orient(kp, 1.0)
            loops = []
            for ring in [kp.exterior, *kp.interiors]:
                xy = np.asarray(ring.coords)[:-1, :2]
                if len(xy) >= 3:
                    loops.append(_add_pts(o + xy[:, :1] * u + xy[:, 1:2] * v))
            if loops:
                kept_faces.append(loops)

    if not kept_faces:
        return None
    shell = Solid._cleaned(np.vstack(V_chunks), kept_faces, drop_degenerate=True)
    if not shell.faces:
        return None

    edge_counts: Counter[tuple[int, int]] = Counter()
    for face in shell.faces:
        for loop in face:
            m = len(loop)
            for k in range(m):
                edge_counts[(loop[k], loop[(k + 1) % m])] += 1
    cap_edges: list[tuple[int, int]] = []
    for (a, b), cnt in edge_counts.items():
        diff = cnt - edge_counts.get((b, a), 0)
        if diff > 0:
            cap_edges.extend([(b, a)] * diff)
    if not cap_edges:
        return shell if shell.is_closed() and shell.volume() > 1e-6 else None

    caps = _cap_faces_from_edges(shell.vertices, cap_edges, origin, -normal)
    if not caps:
        return None
    out = Solid._cleaned(shell.vertices, shell.faces + caps, drop_degenerate=True).merged_coplanar()
    if not out.is_closed() or out.volume() <= 1e-6:
        return None
    return out


def _join_shells(shells: list[Solid], template: Solid) -> Solid | None:
    if not shells:
        return None
    if len(shells) == 1:
        out = shells[0]
    else:
        V, faces, off = [], [], 0
        for sh in shells:
            V.append(sh.vertices)
            faces.extend([[[i + off for i in lp] for lp in face] for face in sh.faces])
            off += len(sh.vertices)
        out = Solid(np.vstack(V), faces)
    if template.zones:
        kept_z = tuple(z for z in template.zones if z.near(out.vertices))
        if kept_z:
            out = out.with_zones(kept_z)
    if template.marks:
        out = out.with_marks(out.carried_marks(template.marks))
    return out


def slice_solid_by_plane(s: Solid, plane_origin, plane_normal) -> tuple[Solid, Solid]:
    """Slice closed solid *s* into two closed, outward-facing solids ``(solid_a, solid_b)`` along the plane through
    *plane_origin* with normal *plane_normal* (``solid_a`` is the positive half-space, ``solid_b`` the negative)."""
    origin = np.asarray(plane_origin, float)[:3]
    n = np.asarray(plane_normal, float)[:3]
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        raise FaceError("The slice plane normal can't be zero.")
    n = n / norm
    pos_shells, neg_shells = [], []
    for sh in _connected_shells(s):
        a = _clip_single_shell(sh, origin, n)
        b = _clip_single_shell(sh, origin, -n)
        if a is not None:
            pos_shells.append(a)
        if b is not None:
            neg_shells.append(b)
    solid_a = _join_shells(pos_shells, s)
    solid_b = _join_shells(neg_shells, s)
    if solid_a is None or solid_b is None:
        raise FaceError("The slice line doesn't cut through the building.")
    if not solid_a.is_closed() or not solid_b.is_closed():
        raise FaceError("Couldn't slice the building cleanly along that line.")
    return solid_a, solid_b


def slice_solid(s: Solid, p0, p1, face_normal) -> tuple[Solid, Solid]:
    """Slice closed solid *s* completely through along the plane defined by the drawn line ``p0 -> p1`` and the face
    normal *face_normal*. Returns ``(solid_a, solid_b)``: two closed, outward-facing Solids with positive volume."""
    p0 = np.asarray(p0, float)[:3]
    p1 = np.asarray(p1, float)[:3]
    fn = np.asarray(face_normal, float)[:3]
    fn_len = float(np.linalg.norm(fn))
    if fn_len < 1e-12:
        raise FaceError("Pick a face to slice through.")
    fn = fn / fn_len
    d = p1 - p0
    d = d - float(d @ fn) * fn
    if float(np.linalg.norm(d)) < SMALLEST:
        raise FaceError("Draw a longer slice line (at least 1 cm).")
    plane_n = np.cross(d, fn)
    if float(np.linalg.norm(plane_n)) < 1e-12:
        raise FaceError("Draw a longer slice line on the face.")
    return slice_solid_by_plane(s, p0, plane_n)


def _building_from_solid(template, solid: Solid, *, new_id: int | None = None, name: str | None = None):
    """Build a standalone Building from *solid*, preserving *template*'s layer (and optional id/name)."""
    poly = solid.footprint()
    if poly.is_empty or poly.area < 1e-6:
        raise FaceError("That piece has no valid footprint.")
    base, roof, top = solid.heights()
    return replace(
        template,
        id=template.id if new_id is None else int(new_id),
        name=template.name if name is None else str(name),
        polygon=poly,
        base_z=base,
        roof_z=roof,
        top_z=top,
        solid=solid,
        roof=None,
    )


def slice_building(prj, bid: int, p0, p1, face_normal, checkpoint: bool = True) -> tuple[int, int]:
    """Slice building *bid* cleanly through along the plane defined by *p0*, *p1* and *face_normal*, creating two
    separate editable Building objects in *prj* in a single undo step. Preserves textures and layer.
    Returns ``(bid_a, bid_b)``."""
    bid = int(bid)
    b0 = prj.building(bid)
    if b0 is None:
        raise ValueError(f"There is no building #{bid}.")
    if bid in prj.locked_items()[0]:
        raise ValueError(f"Building #{bid} is on a locked layer.")
    whole = prj.view_solid(bid)
    sa, sb = slice_solid(whole, p0, p1, face_normal)
    new_id = max((x.id for x in prj.buildings), default=0) + 1
    b_a = _building_from_solid(b0, sa)
    b_b = _building_from_solid(b0, sb, new_id=new_id, name=f"{b0.name} (2)" if b0.name else "")
    if checkpoint:
        prj.checkpoint()
    old_ft = dict(getattr(prj, "building_face_textures", {}).get(bid, {}))
    prj.buildings = [b_a if b.id == bid else b for b in prj.buildings] + [b_b]
    if bid in prj.building_textures:
        prj.building_textures[new_id] = dict(prj.building_textures[bid])
    if old_ft and hasattr(prj, "_migrate_face_textures"):
        prj._migrate_face_textures(b0, b_a, source_textures=old_ft, target_id=bid)
        prj._migrate_face_textures(b0, b_b, source_textures=old_ft, target_id=new_id)
    prj._rebuild()
    return b_a.id, b_b.id


# =========================================================================== separate part / detach after cut
def extrude_polygon_solid(poly: Polygon, o, u, v, n, z0: float, z1: float, kind: str | None = None) -> Solid:
    """Create a closed, outward-facing Solid by extruding 2D *poly* in face frame ``(o, u, v)`` from *z0* to *z1*
    along outward normal *n* (with ``z1 > z0``). When *kind* is ``"roof"``, tags a CutZone so faces keep the roof
    material look."""
    from .solid import CutZone

    z0, z1 = float(z0), float(z1)
    if z1 - z0 < 1e-4:
        raise FaceError("The detached part must have positive thickness.")
    poly = _largest(shapely.make_valid(poly))
    if poly is None or poly.area < 1e-6:
        raise _tiny()
    prism = Solid.from_prism(orient(poly, 1.0), z0, z1)
    o = np.asarray(o, float)[:3]
    u = np.asarray(u, float)[:3]
    v = np.asarray(v, float)[:3]
    n = np.asarray(n, float)[:3]
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    B = prism.vertices
    V = o + B[:, :1] * u + B[:, 1:2] * v + B[:, 2:3] * n
    out = Solid(V, prism.faces)
    if not out.is_closed() or out.volume() <= 1e-7:
        raise FaceError("Couldn't build a closed solid for the detached part.")
    if kind == "roof":
        ring2d = _ccw(poly.exterior.coords)
        base_ring = o + ring2d[:, :1] * u + ring2d[:, 1:2] * v + z0 * n
        out = out.with_zones((CutZone(base_ring, n.copy(), z1 - z0, False, "roof"),))
    return out


def detach_cut_part(prj, bid: int, face_or_loop, depth: float | None = None, separate_only: bool = False, *,
                    normal=None, through: bool = False, checkpoint: bool = True) -> int:
    """Detach a cut shape (or an existing face) on building *bid* into its own independent editable Building in a
    single undo step, returning the new building's id.

    *face_or_loop* may be:
    - an ``int`` face index on the building's solid (or view solid);
    - a :class:`CutPlan` produced by :func:`plan_cut`;
    - a sequence of 3D points ``(N, 3)`` outlining the shape on a wall or roof face.

    When *separate_only* is False:
    - ``depth < 0`` (or *through*): cuts the recess/hole into the parent building and creates the exact detached plug
      spanning ``[d_in, 0]`` along the face normal;
    - ``depth >= 0`` (or ``None``): draws the outline on the parent face (for loops/plans) and extrudes the detached
      part outward ``[0, depth or DEFAULT_DETACH_THICKNESS]``.
    When *separate_only* is True:
    - leaves the parent building untouched and creates the standalone detached slab/block matching the face/loop."""
    bid = int(bid)
    b0 = prj.building(bid)
    if b0 is None:
        raise ValueError(f"There is no building #{bid}.")
    if bid in prj.locked_items()[0]:
        raise ValueError(f"Building #{bid} is on a locked layer.")

    s_whole = prj.view_solid(bid)
    parent_update = None  # updated Building for bid, or None if parent stays untouched
    kind = "wall"

    if isinstance(face_or_loop, (int, np.integer)):
        f_idx = int(face_or_loop)
        if not 0 <= f_idx < len(s_whole.faces):
            raise FaceError(f"There is no face #{f_idx} on building #{bid}.")
        poly, o, u, v = s_whole.polygon2d(f_idx)
        n = s_whole.normal(f_idx)
        kind = "roof" if bool(s_whole.roof_faces()[f_idx]) else "wall"
        mid = s_whole.centroid(f_idx)
        d_val = DEFAULT_DETACH_THICKNESS if (depth is None or abs(float(depth)) < 1e-6) else float(depth)
        if d_val < 0 and not separate_only:
            z0, z1 = d_val, 0.0
            piece = prj.piece_at(bid, mid, n) if b0.roof is not None else "walls"
            if piece == "roof":
                rs = b0.roof.solid
                rf = rs.face_at(mid, n, tol=0.05)
                if rf is None:
                    raise FaceError("Couldn't locate that face on the roof.")
                parent_update = replace(b0, roof=b0.roof.with_solid(rs.push_pull(rf, d_val)))
            else:
                ws = b0.solid if b0.solid is not None else Solid.from_prism(b0.polygon, b0.base_z, b0.roof_z)
                wf = ws.face_at(mid, n, tol=0.05)
                if wf is None:
                    raise FaceError("Couldn't locate that face on the building.")
                ns = ws.push_pull(wf, d_val)
                if ws.zones:
                    ns = ns.with_zones(follow_push(ws, wf, d_val, ws.zones))
                parent_update = _building_from_solid(b0, ns) if b0.roof is None else replace(
                    _building_from_solid(b0, ns), roof=b0.roof)
        else:
            z0, z1 = 0.0, abs(d_val)
        shape_poly = poly
    else:
        if isinstance(face_or_loop, CutPlan):
            pts3d = face_or_loop.points3d()
            mid = face_or_loop.middle3d()
            n_hint = face_or_loop.n
        else:
            pts3d = np.asarray(face_or_loop, float).reshape(-1, 3)
            if len(pts3d) < 3:
                raise _tiny()
            mid = pts3d.mean(axis=0)
            if normal is not None:
                n_hint = np.asarray(normal, float)[:3]
                n_hint = n_hint / max(float(np.linalg.norm(n_hint)), 1e-12)
            else:
                raw_n = _newell(pts3d)
                n_len = float(np.linalg.norm(raw_n))
                n_hint = raw_n / n_len if n_len > 1e-12 else None

        piece = "walls"
        target_s = b0.solid if b0.solid is not None else Solid.from_prism(b0.polygon, b0.base_z, b0.roof_z)
        floor = None
        if b0.roof is not None:
            piece, mid = prj._drawn_on(b0, mid, n_hint, pts3d)
            if piece == "roof":
                target_s = b0.roof.solid
                floor = -math.inf

        f_target = target_s.face_at(mid, n_hint, tol=0.05)
        if f_target is None and n_hint is not None:
            f_target = target_s.face_at(mid, -n_hint, tol=0.05)
        if f_target is None:
            f_target = target_s.face_at(mid, None, tol=0.05)
        if f_target is None:
            raise FaceError("Click on a wall or roof face of the building.")

        plan = plan_cut(target_s, f_target, pts3d, floor=floor)
        o, u, v, n, kind = plan.o, plan.u, plan.v, plan.n, plan.kind
        shape_poly = Polygon(plan.outline)

        if through:
            if plan.through_reason is not None:
                raise FaceError(plan.through_reason)
            z0, z1 = -float(plan.thickness), 0.0
            new_parent_s = None if separate_only else cut(target_s, plan, 0.0, through=True)
        elif depth is not None and float(depth) < -1e-6:
            d_in = max(float(depth), -plan.max_depth)
            if d_in > -1e-6:
                raise FaceError("There's no room behind that face to push into.")
            z0, z1 = d_in, 0.0
            new_parent_s = None if separate_only else cut(target_s, plan, d_in, through=False)
        else:
            t = float(depth) if (depth is not None and float(depth) > 1e-6) else DEFAULT_DETACH_THICKNESS
            z0, z1 = 0.0, t
            new_parent_s = None if separate_only else cut(target_s, plan, 0.0, through=False)

        if new_parent_s is not None:
            if piece == "roof":
                parent_update = replace(b0, roof=b0.roof.with_solid(new_parent_s))
            else:
                if target_s.marks and new_parent_s.marks is None:
                    new_parent_s = new_parent_s.with_marks(new_parent_s.carried_marks(target_s.marks))
                nb = _building_from_solid(b0, new_parent_s)
                parent_update = replace(nb, roof=b0.roof) if b0.roof is not None else nb

    part_solid = extrude_polygon_solid(shape_poly, o, u, v, n, z0, z1, kind=kind)
    new_id = max((x.id for x in prj.buildings), default=0) + 1
    new_b = _building_from_solid(b0, part_solid, new_id=new_id, name=f"{b0.name} (part)" if b0.name else "")

    if checkpoint:
        prj.checkpoint()
    old_ft = dict(getattr(prj, "building_face_textures", {}).get(bid, {}))
    if parent_update is not None:
        prj.buildings = [parent_update if b.id == bid else b for b in prj.buildings]
    prj.buildings.append(new_b)
    if bid in prj.building_textures:
        prj.building_textures[new_id] = dict(prj.building_textures[bid])
    if old_ft and hasattr(prj, "_migrate_face_textures"):
        if parent_update is not None:
            prj._migrate_face_textures(b0, parent_update, source_textures=old_ft, target_id=bid)
        prj._migrate_face_textures(b0, new_b, source_textures=old_ft, target_id=new_id)
    prj._rebuild()
    return new_b.id
