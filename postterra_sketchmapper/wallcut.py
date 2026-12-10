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
from dataclasses import dataclass, field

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
