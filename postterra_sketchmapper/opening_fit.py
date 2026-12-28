"""Doors, windows and other things stretched to the opening or wall panel they go into, and things that stay on their
wall when they are moved (no Qt; the window part is ui/shape_tools.py).

Glue needs nothing new in the file: a component copy sits on a face with the side its ``glue_axis`` names. An unglued
copy has the axis (0, 0, 0): it stays where it is, moves freely and cuts no opening."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import MultiPoint, Point, Polygon, box

from .solid import face_axes

Z = np.array([0.0, 0.0, 1.0])
ON_WALL = 0.02  # m: this near a face a thing sits on it
ON_IT = 0.1  # m: what stands out of a wall no more than this is a part of it (a pipe, a frame)
IN_WALL = 0.5  # m: what is seen this little behind a wall is the back of an opening in it
GAP = 1.5  # m: a gap in a wall up to twice this wide or high (a doorway, a window) is an opening in it
LEVEL = 0.9999  # cosine: a face that looks up more than this is a level floor, not a sloping roof
FLAT = 0.95  # cosine: on a slope that looks up more than this things stand upright (Project.glue_matrix)
MANY = 100_000  # triangles: a bigger part of a 3D model is not looked through for a face


@dataclass
class Place:
    """A rectangle on a wall: *corner* is its low left corner seen from outside."""

    bid: int
    corner: np.ndarray
    right: np.ndarray
    up: np.ndarray
    n: np.ndarray  # out of the wall
    w: float
    h: float
    kind: str  # "hole", "recess" or "panel"
    exact: bool  # is it really a rectangle? else the box round it


def wall_axes(n) -> tuple | None:
    """(right, up) on a face seen from outside; None for level faces."""
    n = np.asarray(n, float)
    up = Z - n * n[2]
    if np.linalg.norm(up) < 0.2:
        return None
    up = up / np.linalg.norm(up)
    right = np.cross(up, n)
    return right / np.linalg.norm(right), up


def _box(points, n, o, axes) -> tuple:
    d = np.asarray(points, float) - o
    q = np.column_stack([d @ axes[0], d @ axes[1]])
    poly = Polygon(q)
    lo, hi = q.min(axis=0), q.max(axis=0)
    return poly, lo, hi


def _place(bid, points, n, kind) -> Place | None:
    axes = wall_axes(n)
    if axes is None:
        return None
    o = np.asarray(points, float).mean(axis=0)
    poly, lo, hi = _box(points, n, o, axes)
    w, h = hi - lo
    if min(w, h) < 0.02:
        return None
    return Place(int(bid), o + lo[0] * axes[0] + lo[1] * axes[1], *axes, np.asarray(n, float), float(w), float(h), kind,
                 abs(poly.area - w * h) < 0.02 * w * h)


def place_under(prj, eye, way, bid=None, pos=None, normal=None, hidden=()) -> Place | None:
    """What a click means: the line of sight from *eye* along *way*, and what it hit (building *bid* at *pos*). A hole
    in a wall that the line goes through first, the back of a recess, else the flat panel hit."""
    eye, way = np.asarray(eye, float), np.asarray(way, float)
    way = way / np.linalg.norm(way)
    reach = np.inf if pos is None else float((np.asarray(pos, float) - eye) @ way)
    best = None
    for b in prj.buildings:
        if b.id in hidden:
            continue
        s = prj.view_solid(b.id)
        for f, face in enumerate(s.faces):
            if len(face) < 2:
                continue
            n = s.normal(f)
            down = float(n @ way)
            if down > -1e-6:
                continue
            at = s.vertices[face[0][0]]
            t = float((at - eye) @ n) / down
            if not 0 < t < reach - 1e-6 or (best is not None and t >= best[0]):
                continue
            axes = wall_axes(n)
            if axes is None:
                continue
            p = eye + way * t
            q = Point(float((p - at) @ axes[0]), float((p - at) @ axes[1]))
            for hole in face[1:]:
                if _box(s.vertices[list(hole)], n, at, axes)[0].buffer(1e-6).contains(q):
                    best = (t, b.id, s.vertices[list(hole)][::-1], n)
    back = None
    if bid is not None and prj.building(bid) is not None:
        s = prj.view_solid(bid)
        f = s.face_at(pos, normal, tol=0.1)
        if f is not None:
            back = _place(bid, s.vertices[list(s.faces[f][0])], s.normal(f), "panel")
    if best is None:
        return back
    hole = _place(best[1], best[2], best[3], "hole")
    if hole is None:
        return back
    if back is not None and back.bid == hole.bid and back.n @ hole.n > 0.999 and abs(back.w - hole.w) < 0.02 \
            and abs(back.h - hole.h) < 0.02:
        back.kind = "recess"
        return back
    return hole


def _frame(prj, bids, mids, group, place: Place) -> np.ndarray:
    """The thing's own axes: columns right, up, out and its origin."""
    a = np.eye(4)
    out = None if group is None else _out(group)
    if out is not None:
        axes = wall_axes(out)
        if axes is not None:
            a[:3, 0], a[:3, 1], a[:3, 2], a[:3, 3] = axes[0], axes[1], out, group.matrix[:3, 3]
            return a
    if group is not None:
        m = group.matrix[:3, :3]
    else:
        m = prj.model(mids[0]).matrix[:3, :3] if len(mids) == 1 else np.eye(3)
    level = [v / np.linalg.norm(v) for v in m.T if np.linalg.norm(v) > 1e-9 and abs(v[2]) < 0.2 * np.linalg.norm(v)]
    level = level or [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
    P = prj._items_points(bids, mids)
    out = min(level, key=lambda v: float(np.ptp(P @ v)))  # a door is thin from front to back
    out = np.array([out[0], out[1], 0.0]) / np.linalg.norm(out[:2])
    if out @ place.n < 0:
        out = -out
    axes = wall_axes(out)
    a[:3, 0], a[:3, 1], a[:3, 2] = axes[0], axes[1], out
    deep = P @ out
    a[:3, 3] = out * (deep.max() if place.kind == "hole" else deep.min())  # flush in a hole, on top of a panel
    return a


def _pack_of(prj, bids, mids):
    """The one group the things are (or None for a single model); ValueError for anything else."""
    from . import lines3d as ln

    if not bids and len(mids) == 1 and prj.group(prj.owner_of("model", mids[0])) is None:
        if ln.is_lines(prj.model(mids[0])):
            raise ValueError("3D lines cannot be a door or a window.")
        return None
    for g in prj.groups:
        b, m = prj.group_items(g.id)
        if set(b) == set(bids) and set(m) == set(mids):
            return g
    raise ValueError("Select one door, window, model or group first, then click the opening.")


def fit(prj, bids, mids, place: Place) -> dict:
    """The thing stretched in width and height to *place* and put there (its depth stays). One undo step.
    {"w", "h", "kind", "exact"}."""
    bids, mids = sorted(bids), sorted(mids)
    if bids:
        raise ValueError("Buildings are not stretched into openings: make it into a model first (Tools › Faces and "
                         "Edges).")
    if not mids:
        raise ValueError("Select a door, a window or another model first, then click the opening.")
    if set(mids) & set(prj.locked_items()[1]):
        raise ValueError("It is locked (its tag or its group): unlock it first.")
    g = _pack_of(prj, bids, mids)
    a = _frame(prj, bids, mids, g, place)
    back = np.linalg.inv(a)
    P = prj._items_points(bids, mids, cap=2_000_000)
    q = P @ back[:3, :3].T + back[:3, 3]
    lo, hi = q.min(axis=0), q.max(axis=0)
    if min(hi[0] - lo[0], hi[1] - lo[1]) < 1e-6:
        raise ValueError("It has no width or no height to stretch.")
    k = np.diag([place.w / (hi[0] - lo[0]), place.h / (hi[1] - lo[1]), 1.0, 1.0])
    k[:2, 3] = -lo[:2] * np.diag(k)[:2]
    to = np.eye(4)
    to[:3, 0], to[:3, 1], to[:3, 2], to[:3, 3] = place.right, place.up, place.n, place.corner
    base = prj.item_pose(bids, mids)
    prj.checkpoint()
    prj._apply_transform(base, to @ k @ back)
    return {"w": place.w, "h": place.h, "kind": place.kind, "exact": place.exact}


# ---------------------------------------------------------------------------------------------- glue
def group_of(prj, bids, mids):
    """The component copy that the things are, or None."""
    for g in prj.groups:
        if g.is_component:
            b, m = prj.group_items(g.id)
            if set(b) == set(bids) and set(m) == set(mids):
                return g
    return None


def _ways(groups) -> np.ndarray:
    """The way each of the copies *groups* looks with the side its glue_axis names: square to the face that side is on,
    also when the copy was stretched along one axis only. NaN for one that was let go."""
    m = np.array([g.matrix[:3, :3] for g in groups], float).reshape(-1, 3, 3).transpose(0, 2, 1)
    axis = np.array([g.glue_axis for g in groups], float).reshape(-1, 3, 1)
    flat = np.linalg.det(m) == 0
    m[flat], axis[flat] = np.eye(3), 0.0
    n = np.linalg.solve(m, axis)[:, :, 0]
    size = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(size > 0, size, np.nan)


def _out(g) -> np.ndarray | None:
    n = _ways([g])[0]
    return None if np.isnan(n[0]) else n


def wall_of(prj, g, reach: float = ON_WALL) -> tuple | None:
    """(building, outward normal, how far off) of the wall or roof that group *g* sits on (within *reach*)."""
    n = _out(g)
    if n is None:
        return None
    p = np.asarray(g.matrix[:3, 3], float)
    own, mids = prj.group_items(g.id)
    P = prj._items_points(own, mids)
    P = np.vstack([P, p]) if len(P) else p[None]
    low, top, near = P.min(axis=0), P.max(axis=0), reach + 0.1
    best = None
    for b in prj.buildings:
        if b.id in own:
            continue
        x0, y0, x1, y1 = b.polygon.bounds
        if b.roof is None and (top[0] < x0 - near or top[1] < y0 - near or low[0] > x1 + near or low[1] > y1 + near):
            continue
        s = prj.view_solid(b.id)
        lo, hi = s.bounds
        if np.any(top < lo - near) or np.any(low > hi + near):
            continue
        for f in np.flatnonzero(s.normals() @ n > 0.99):
            poly, o, u, v = s.polygon2d(int(f))
            m = s.normal(int(f))
            d = p - o
            off = float(d @ m)
            if abs(off) > reach or (best is not None and abs(off) >= abs(best[2])):
                continue
            flat = np.column_stack([(P - o) @ u, (P - o) @ v])
            if Polygon(poly.exterior).buffer(0.01).intersects(box(*flat.min(axis=0), *flat.max(axis=0))):
                best = (b.id, m, off)
    return best


def _copies_they_are(prj, bids, mids) -> list:
    """The component copies that the things are, none left over: one door, say, or three windows, but not a door and its
    house."""
    bids, mids = set(bids), set(mids)
    out, left = [], set(mids)
    for g in prj.groups:
        if not g.is_component:
            continue
        b, m = (set(items) for items in prj.group_items(g.id))
        if b == bids and m == mids:
            return [g]
        if m and not b and m <= left:
            out.append(g)
            left -= m
    return [] if left or bids else out


def _glued(prj, bids, mids) -> tuple:
    """(component copies that the things are, the normal of the walls or sloping roofs that all of them stick to), or
    ([], None). (What stands on a flat roof or a floor goes anywhere.)"""
    copies, normal = _copies_they_are(prj, bids, mids), None
    for g in copies:
        d = prj.definition(g.definition)
        out = None if d is None or d.glue == "none" else _out(g)
        if out is None or (normal is not None and out @ normal < 0.9999):
            return [], None
        found = wall_of(prj, g)
        if found is None or found[1][2] > 0.95 or (normal is not None and found[1] @ normal < 0.9999):
            return [], None
        normal = found[1] if normal is None else normal
    return copies, normal


def glued_normal(prj, bids, mids) -> np.ndarray | None:
    """When the things are component copies (a door, or some windows) that stick to walls facing one way, or to a sloping
    roof: the normal of those."""
    return _glued(prj, bids, mids)[1]


def on_its_wall(prj, bids, mids, point) -> np.ndarray:
    """*point* moved square to the wall that the things stick to, to where they sit on it: made bigger or smaller about
    it, they stay on the wall. As it is when they stick to none."""
    point = np.asarray(point, float)
    copies, n = _glued(prj, bids, mids)
    if n is None or (len(point) < 3 and abs(n[2]) > 1e-3):
        return point
    n = n[:len(point)]
    return point + n * float((copies[0].matrix[:len(point), 3] - point) @ n)


def along(delta, normal) -> np.ndarray:
    """A move kept on the face with *normal*."""
    d = np.asarray(delta, float)
    return d - normal * float(d @ normal)


def on_plane(o, ray, p, n, least: float = 0.02) -> np.ndarray | None:
    """Where the mouse's *ray* (from *o*) meets the plane through *p* with the normal *n*; None when it looks away from
    it or along it (*least*: the sine of the smallest angle to it)."""
    down = float(ray @ n)
    t = float((p - o) @ n) / down if abs(down) > least else -1.0
    return o + ray * t if t > 0 else None


class Walls:
    """Where component copy *g*, held at the point *held*, sits while the mouse moves it: on the wall (or sloping roof)
    seen under the mouse, when that faces its way. A door's or a window's opening in a wall is a part of it here, the
    copy's own one too; a copy that sits at the back of a ``niche`` goes on the backs of niches that nothing hangs in.
    ``hang``: the models that hang on walls facing that way, which the mouse looks through."""

    def __init__(self, prj, g, held, skip=()):
        self.prj, self.n, self.at = prj, _out(g), np.array(g.matrix[:3, 3], float)
        self.held = np.asarray(held, float)
        self.arm, self.body = self.held - self.at, prj._items_points(*prj.group_items(g.id))
        self.buildings, self.faces = [b for b in prj.buildings if b.id not in skip], {}
        self.boxes = _boxes(self.buildings)
        side = np.cross(self.n, Z)
        self.ways = np.array([side / max(float(np.linalg.norm(side)), 1e-12), Z, self.n]).T
        self.hang, self.others = set(), []
        for c in prj.groups:
            d = prj.definition(c.definition)
            n = None if d is None or d.glue == "none" else _out(c)
            if n is not None and n @ self.n > 0.99:
                self.hang |= set(prj.group_items(c.id)[1])
                self.others += [c.id] if c.id != g.id else []

    def _under(self, o, ray) -> list:
        """The buildings the ray may meet."""
        if not len(self.boxes):
            return []
        room = IN_WALL + float(np.linalg.norm(self.arm))
        slow = np.where(np.abs(ray) < 1e-12, 1e-12, ray)
        a, b = (self.boxes[:, 0] - room - o) / slow, (self.boxes[:, 1] + room - o) / slow
        near, far = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
        return [self.buildings[i] for i in np.flatnonzero((near <= far) & (far > 0))]

    def _faces(self, b) -> list:
        """[_Face] of building *b* that look the copy's way."""
        if b.id not in self.faces:
            s = self.prj.view_solid(b.id)
            self.faces[b.id] = [_Face(s, int(f), self) for f in np.flatnonzero(s.normals() @ self.n > 0.99)]
        return self.faces[b.id]

    @cached_property
    def niche(self) -> bool:
        """Whether the copy sits on a wall at the back of a shallow recess in another one."""
        if not len(self.body):
            return False
        mid = (self.body.min(axis=0) + self.body.max(axis=0)) / 2
        faces = [f for b in self._under(mid + self.n, -self.n) for f in self._faces(b)]
        return any(f.held is not None and f.has(f.outer, mid) for f in faces) and any(
            ON_WALL < float((f.p - self.at) @ f.n) <= IN_WALL and f.has(f.filled, mid) for f in faces)

    @cached_property
    def _spots(self) -> list:
        """(least, most) along the wall, up it and out of it, of each other copy that hangs there."""
        rows = [self.prj._items_points(*self.prj.group_items(c)) @ self.ways for c in self.others]
        room = np.array([ON_IT, ON_IT, IN_WALL])
        return [(r.min(axis=0) - room, r.max(axis=0) + room) for r in rows if len(r)]

    def hung(self, q) -> bool:
        """Whether another door or window hangs where *q* is."""
        q = q @ self.ways
        return any(np.all((q >= lo) & (q <= hi)) for lo, hi in self._spots)

    def under(self, o, ray, seen=None) -> np.ndarray | None:
        """Where the point held goes for the mouse's *ray* (from *o*), so that the copy is on the wall under it. *seen*:
        the nearest surface there, None for the sky. None when that is no such wall."""
        best, holes = None, None
        for b in self._under(o, ray):
            for f in self._faces(b):
                at = on_plane(o, ray, f.p, f.n) if ray @ f.n < 0 else None
                to = on_plane(o, ray, f.p + f.n * float(self.arm @ f.n), f.n)
                if at is None or to is None:
                    continue
                far, ahead = float((to - o) @ ray), -np.inf if seen is None else float((seen - f.p) @ f.n)
                if ahead > ON_IT:  # it stands in front of the wall: also of the point held?
                    on = float((seen - o) @ ray) > min(far, float((at - o) @ ray)) - 0.01 and f.has(f.wall, to)
                elif ahead >= -ON_WALL:
                    on = f.has(f.filled, seen)
                elif ahead >= -IN_WALL:  # the back of an opening
                    on = f.has(f.mine, at) or (f.has(f.filled, at) and (not self.niche or self.hung(seen)))
                elif not (on := f.has(f.own, at)) and f.has(f.wall, at):  # a component's hole goes right through
                    holes = self.prj.component_openings() if holes is None else holes
                    on = any(f.cut(h, at) for h in holes)
                if on and (best is None or far < best[0]):
                    best = far, to
        return None if best is None else best[1]


class _Face:
    """Face *f* of solid *s* for Walls *w*: the ``wall`` as it is, the same ``filled`` (its doors and windows, up to
    twice GAP wide or high, are wall too), ``own``, the gap in it that the copy stands in, and ``mine``, that and all
    the copy covers (a garage door's opening is bigger, and open at the foot of the wall). ``held``: None when the copy
    sits elsewhere."""

    def __init__(self, s, f: int, w):
        poly, self.p, self.u, self.v = s.polygon2d(f)
        self.n, self.wall, self.outer = s.normal(f), poly.buffer(0), Polygon(poly.exterior).buffer(0)
        self.held, self.body = w.held if abs(float((w.at - self.p) @ self.n)) <= ON_WALL else None, w.body

    @cached_property
    def filled(self):
        return self.wall.buffer(GAP, join_style="mitre").buffer(-GAP, join_style="mitre").union(self.wall)

    @cached_property
    def own(self):
        gaps = Polygon() if self.held is None else self.outer.union(self.filled).difference(self.wall)
        return next((g for g in getattr(gaps, "geoms", [gaps]) if self.has(g, self.held)), Polygon()) if gaps else gaps

    @cached_property
    def mine(self):
        if self.held is None or not len(self.body):
            return self.own
        flat = np.column_stack([(self.body - self.p) @ self.u, (self.body - self.p) @ self.v])
        return self.own.union(box(*flat.min(axis=0), *flat.max(axis=0)).buffer(ON_IT))

    def has(self, outline, q) -> bool:
        return outline.intersects(Point((q - self.p) @ self.u, (q - self.p) @ self.v))

    def cut(self, hole, q) -> bool:
        """Whether openings.Opening *hole* is cut in this face at *q*."""
        if abs(float(hole.normal @ self.n)) < 0.99 or abs(float((hole.origin - self.p) @ self.n)) > hole.tolerance:
            return False
        flat = np.column_stack([(hole.outline - self.p) @ self.u, (hole.outline - self.p) @ self.v])
        return self.has(MultiPoint(flat).convex_hull, q)


def walls_for(prj, bids, mids, held, skip=()) -> Walls | None:
    """The Walls for the things when they are one component copy that sticks to walls, on one now or not."""
    g = group_of(prj, bids, mids)
    d = None if g is None else prj.definition(g.definition)
    n = None if d is None or d.glue == "none" else _out(g)
    return None if n is None or n[2] > 0.95 else Walls(prj, g, held, skip)


def on_walls(prj) -> dict:
    """{number of a model: (where it sticks to its wall, the way it looks there)} of all copies that stick to a wall or
    a sloping roof (a door, a window, a lamp): they are meant to be in it."""
    out = {}
    for g in prj.groups:
        d = prj.definition(g.definition) if g.is_component else None
        n = None if d is None or d.glue == "none" else _out(g)
        if n is not None and n[2] <= 0.95:
            out.update(dict.fromkeys(prj.group_items(g.id)[1], (np.array(g.matrix[:3, 3], float), n)))
    return out


def sits_on(s, p, n, points) -> bool:
    """Does what sticks at *p*, looking the way *n*, sit on a face of solid *s*, or a little in or before it? *points*:
    of its body, some of which is on that face."""
    axes, first, low, high = s.kept("rims", lambda: _rims(s))
    N = s.normals()
    f = np.flatnonzero((N @ n > 0.99) & (np.abs(np.einsum("ij,ij->i", p - first, N)) <= IN_WALL))
    flat = np.asarray(points, float) @ axes[f]
    lo, hi = flat.min(axis=1), flat.max(axis=1)
    by = np.flatnonzero(np.all((lo <= high[f] + 0.01) & (hi >= low[f] - 0.01), axis=1))
    return any(Polygon(s.loop_points(f[k]) @ axes[f[k]]).buffer(0.01).intersects(box(*lo[k], *hi[k])) for k in by)


def _rims(s) -> tuple:
    """(the axes of each face of solid *s*, its first corner, its lowest and its highest corner in those axes)."""
    axes = np.array([np.column_stack(face_axes(n)) for n in s.normals()]).reshape(-1, 3, 2)
    rims = [s.loop_points(f) for f in range(len(s.faces))]
    ends = [((rim @ a).min(axis=0), (rim @ a).max(axis=0)) for rim, a in zip(rims, axes)]
    low, high = np.array(ends).reshape(-1, 2, 2).transpose(1, 0, 2)
    return axes, np.array([rim[0] for rim in rims]).reshape(-1, 3), low, high


# ---------------------------------------------------------------------------------------------- what is on a building
def on_buildings(prj, bids) -> set:
    """The models of the doors, windows, lamps, balconies ... on the walls and sloping roofs of the buildings *bids*,
    which go where those go. Worked out from where things are: links would be missing in designs saved long ago, and
    wrong once a door is dragged to another house. A copy is on one building only; one that was let go (glue_axis
    0, 0, 0) is on none, and neither is one that is on the wall of a room or on a 3D model."""
    bids, glued = set(bids), _sticky(prj)
    if not glued or not any(b.id in bids for b in prj.buildings):
        return set()
    now, kept = _as_it_is(prj), prj._things_kept
    if kept is None or kept[0] != now:
        kept = prj._things_kept = now, _Things(prj, glued, {} if kept is None else kept[1].sizes)
    return kept[1].on(prj, bids)


def _as_it_is(prj) -> tuple:
    """All of the design that on_buildings looks at: while this is the same, so is what it finds. By value, for matrices
    are changed in place too. (Polygons, solids and the arrays of a model are only ever replaced, and _Things keeps
    those arrays: no other one gets the number of one that went.)"""
    return ([(b.id, b.base_z, b.roof_z, b.polygon, b.solid, b.roof and b.roof.solid) for b in prj.buildings],
            [(g.id, g.definition, g.parent, g.glue_axis, tuple(g.buildings), tuple(g.models)) for g in prj.groups],
            [(m.id, tuple(id(a) for p in m.parts for a in (p.vertices, p.faces))) for m in prj.models],
            np.array([x.matrix for x in (*prj.groups, *prj.models)], float).tobytes(),
            [(d.name, d.glue, tuple(d.attributes.items())) for d in prj.definitions], tuple(prj.rooms),
            dict(prj.attached))


@dataclass
class _Seat:
    """How a thing sits on building *bid*."""

    bid: int
    part: float  # how much of it, seen from the front, has faces of the building behind it
    off: float  # m: how far off the nearest of those is
    wall: float  # how much of that part has the nearest one right behind it: next to nothing where its hole is
    hole: float  # how much of it is over a hole in one of those
    inside: bool  # one of those covers it: a roof that was made thicker, say


class _Things:
    """The doors, windows, lamps ... of a design as it is now, and the building each is on, looked up when it is asked
    for. *sizes*: {arrays of a model: the box round it} of the design as it was before."""

    def __init__(self, prj, glued, sizes: dict):
        models, inside = {m.id: m for m in prj.models}, {}
        for g in prj.groups:
            inside.setdefault(g.parent, []).append(g)

        def items(g) -> tuple:
            b, m = set(g.buildings), set(g.models)
            for c in inside.get(g.id, ()):
                more = items(c)
                b, m = b | more[0], m | more[1]
            return b, m

        self.items, self.around, self.rooms = items, {g.id: g for g in prj.groups}, tuple(prj.rooms)
        self.held = [a for m in prj.models for p in m.parts for a in (p.vertices, p.faces)]
        self.boxes, self.home, self.sizes, self.others, rows = _boxes(prj.buildings), {}, {}, None, []
        self.stuck = set()  # the models of all that sticks to something
        for g, n in zip(glued, _ways(glued)):
            b, m = items(g)
            self.stuck |= m
            if not np.isnan(n[0]) and m and not b and m <= models.keys():
                rows.append((g, n, m))
        self.groups, self.models = [g for g, _n, _m in rows], [m for _g, _n, m in rows]
        if rows:
            self.at, self.n = np.array([g.matrix for g in self.groups], float), np.array([n for _g, n, _m in rows])
            axes = {n.tobytes(): n for n in self.n}
            axes = {key: np.array(face_axes(n)) for key, n in axes.items()}
            self.axes = np.array([axes[n.tobytes()] for n in self.n])  # [thing, (right, up)]
            self._measure([[models[i] for i in m] for m in self.models], sizes)

    def _measure(self, models, sizes) -> None:
        """What each thing covers of its wall, from its own place on (``spot``: lowest, highest), and the box (``lo``,
        ``hi``) round all that is IN_WALL before and behind that."""
        of, models, keys = np.repeat(np.arange(len(models)), [len(row) for row in models]), sum(models, []), []
        for m in models:
            keys.append(tuple(id(p.vertices) for p in m.parts))
            if keys[-1] not in self.sizes:
                self.sizes[keys[-1]] = sizes.get(keys[-1]) or _size_of(m)
        ends, m = np.array([self.sizes[key] for key in keys]), np.array([m.matrix for m in models], float)
        turn = self.axes[of] @ m[:, :3, :3]
        mid = np.einsum("ijk,ik->ij", turn, ends.mean(axis=1))
        mid += np.einsum("ijk,ik->ij", self.axes[of], m[:, :3, 3] - self.at[of, :3, 3])
        half, first = np.einsum("ijk,ik->ij", abs(turn), np.ptp(ends, axis=1) / 2), np.unique(of, return_index=True)[1]
        self.spot = np.stack([np.minimum(np.minimum.reduceat(mid - half, first), 0.0) - 0.01,
                              np.maximum(np.maximum.reduceat(mid + half, first), 0.0) + 0.01], axis=1)
        turn = np.abs(turn)
        self.rough = set(of[((turn > 1e-9 * turn.max(axis=(1, 2), keepdims=True)).sum(axis=2) > 1).any(axis=1)])
        mid = self.at[:, :3, 3] + np.einsum("ij,ijk->ik", self.spot.mean(axis=1), self.axes)
        half = np.einsum("ij,ijk->ik", np.ptp(self.spot, axis=1) / 2, np.abs(self.axes)) + IN_WALL * np.abs(self.n)
        self.lo, self.hi = mid - half, mid + half

    @cached_property
    def walls(self) -> np.ndarray:
        """The walls of the rooms (room_ops.wall_rows)."""
        from . import room_ops

        return room_ops.wall_rows(self.rooms)

    def on(self, prj, bids) -> set:
        """The models of the things on the buildings *bids* of *prj*, the design as it was given."""
        if not self.groups:
            return set()
        near = np.unique(_touching(self.lo, self.hi, self.boxes[[b.id in bids for b in prj.buildings]])[0]).tolist()
        new = [k for k in near if k not in self.home]
        if new:
            seats = self._seats(prj, new)
            self.home.update((k, self._home(prj, k, seats.get(i, []))) for i, k in enumerate(new))
        return {m for k in near if self.home[k] in bids for m in self.models[k]}

    def _home(self, prj, k: int, seats) -> int | None:
        """The building thing *k* is on, one of *seats*: not one that has only the edge of it, the nearest, of those the
        one its hole is in, and then the one that has most of it. Of buildings on the same spot (a house copied in
        place, its doors with it) the thing that is number n of those on its own spot is on number n."""
        from . import designs, room_ops

        rows = [s for s in seats if s.off <= ON_WALL or s.hole > 0.5 or s.inside]  # (the others are only near it)
        if not rows:
            return None
        rows = [s for s in rows if s.part >= max(r.part for r in rows) / 2]
        rows = [s for s in rows if s.off <= min(r.off for r in rows) + ON_WALL]
        rows = [s for s in rows if s.wall <= min(r.wall for r in rows) + 0.05]
        rows = sorted((s for s in rows if s.part >= max(r.part for r in rows) - 0.01), key=lambda s: s.bid)
        g, number = self.groups[k], 0
        if len(rows) > 1:
            same = [self.groups[i] for i in np.flatnonzero(np.abs(self.at - self.at[k]).max(axis=(1, 2)) < 1e-6)]
            number = sorted(c.id for c in same if c.definition == g.definition).index(g.id)
        home = rows[min(number, len(rows) - 1)]
        if home.off > ON_WALL or (home.wall > 0.9 and designs.opening_of(prj.definition(g.definition).attributes)):
            # it is on no face there, or a door without a hole
            if room_ops.in_walls(self.walls, self.at[k, :3, 3], self.n[k]).any():
                return None
            if home.off > ON_WALL and (self._on_a_model(prj, k, home.hole <= 0.5) or self._on_a_floor(prj, k, home.bid)):
                return None
        a = self.around.get(g.parent)
        while a is not None and not (a.definition and home.bid not in self.items(a)[0]):
            a = self.around.get(a.parent)
        return home.bid if a is None else None  # (else it is a part of another component, which goes as a whole)

    def _on_a_model(self, prj, k: int, big: bool) -> bool:
        """Is a face of a 3D model right behind the middle of thing *k*? (Not one of the things: what hangs on a door
        goes with the house as the door does. Parts of more than MANY triangles are not looked at: *big* it is then.)"""
        if self.others is None:
            rows = [m for m in prj.models if m.id not in self.stuck and m.id not in prj.attached]
            self.others = rows, np.array([m.bounds() for m in rows]).reshape(-1, 2, 3)
        models, boxes = self.others
        q = self.at[k, :3, 3] + self.spot[k].mean(axis=0) @ self.axes[k]
        by = np.all((boxes[:, 0] - ON_WALL <= q) & (q <= boxes[:, 1] + ON_WALL), axis=1)
        for m in (models[i] for i in np.flatnonzero(by)):
            for p in m.parts:
                if len(p.faces) > MANY:
                    if big:
                        return True
                    continue
                V, F = m._to_world(p.vertices) - q, np.asarray(p.faces)
                T = (V @ self.axes[k].T)[F[(np.abs(V @ self.n[k]) <= ON_WALL)[F].all(axis=1)]]
                N = np.roll(T, -1, axis=1)
                side = T[..., 0] * N[..., 1] - T[..., 1] * N[..., 0]
                if np.any((np.all(side >= 0, axis=1) | np.all(side <= 0, axis=1)) & np.any(side != 0, axis=1)):
                    return True
        return False

    def _on_a_floor(self, prj, k: int, bid: int) -> bool:
        """Does thing *k* stand on something level of another building than *bid*, whose low roof is right over it?"""
        from . import roofs

        if self.n[k, 2] <= FLAT:
            return False
        q = self.at[k, :3, 3] + self.spot[k].mean(axis=0) @ self.axes[k]
        for i in np.flatnonzero(np.all((self.boxes[:, 0] - ON_WALL <= q) & (q <= self.boxes[:, 1] + ON_WALL), axis=1)):
            s = roofs.whole(prj.buildings[i])
            for f in np.flatnonzero(s.normals()[:, 2] > LEVEL).tolist() if prj.buildings[i].id != bid else ():
                if abs(s.vertices[s.faces[f][0][0], 2] - q[2]) <= ON_WALL:
                    poly, o, u, v = s.polygon2d(f)
                    if poly.covers(shapely.Point(float((q - o) @ u), float((q - o) @ v))):
                        return True
        return False

    def _seats(self, prj, ks) -> dict:
        """{number in *ks*: [_Seat]} of the things *ks* on the buildings they may be on."""
        from . import roofs

        for k in self.rough.intersection(ks):  # turned in its own axes: the box round it is too big
            flat = (prj._items_points((), self.models[k]) - self.at[k, :3, 3]) @ self.axes[k].T
            self.spot[k] = np.minimum(flat.min(axis=0), 0.0) - 0.01, np.maximum(flat.max(axis=0), 0.0) + 0.01
        self.rough.difference_update(ks)
        p, n, spot, lo, hi = self.at[ks, :3, 3], self.n[ks], self.spot[ks], self.lo[ks], self.hi[ks]
        i, j = _touching(lo, hi, self.boxes)
        order, rows, n_faces = np.argsort(j, kind="stable"), [], 0
        found, first = np.unique(j[order], return_index=True)
        for b, near in zip(found, np.split(i[order], first[1:])):
            s = roofs.whole(prj.buildings[b])
            at, start, size, first, many, low, high = s.kept("rings", lambda s=s: _rings(s))
            N = s.normals()
            off = np.einsum("ij,ij->i", N, s.vertices[at[start[first]]])[:, None] - N @ p[near].T
            to = (N @ n[near].T > 0.99) | (N[:, 2:] > FLAT) & (n[near, 2] > FLAT)
            f, t = np.nonzero(to & (N[:, 2:] <= LEVEL) & (abs(off) <= IN_WALL))
            off, t = off[f, t], near[t]
            face, ring = np.repeat(np.arange(len(f)), many[f]), _runs(first[f], many[f])  # all outlines of those faces
            by = np.all((low[ring] <= hi[t[face]]) & (high[ring] >= lo[t[face]]), axis=1)
            face, ring = face[by], ring[by]
            rows.append((t, np.full(len(f), b), off, face + n_faces, ring == first[f][face], size[ring],
                         s.vertices[at[_runs(start[ring], size[ring])]]))
            n_faces += len(f)
        if not n_faces:
            return {}
        t, b, off, face, outer, size, P = (np.concatenate(row) for row in zip(*rows))
        thing = np.repeat(t[face], size)
        flat = np.einsum("ij,ikj->ik", P - p[thing], self.axes[ks][thing]) - spot[thing, 0]
        flat /= np.ptp(spot, axis=1)[thing]  # (from here on what a thing covers is 0..1 by 0..1)
        first = np.cumsum(size) - size
        over, parts = _in_unit_box(flat, first, size)
        front = np.bincount(face[outer], over[outer], n_faces)  # of each face: how much of it is behind the thing
        holes = np.bincount(face[~outer], over[~outer], n_faces)  # and how much of that is holes
        pair, seat = np.unique(t * len(self.boxes) + b, return_inverse=True)
        t, b = np.divmod(pair, len(self.boxes))
        seen, part, hole, nearest = front > 0, *np.zeros((2, len(pair))), np.full(len(pair), np.inf)
        np.maximum.at(part, seat, front)
        np.maximum.at(hole, seat, holes)
        np.minimum.at(nearest, seat[seen], abs(off[seen]))
        by = seen & (abs(off) <= nearest[seat] + ON_WALL)
        wall = np.bincount(seat, np.maximum(front - holes, 0) * by, len(pair))
        most = np.minimum(np.bincount(seat, front, len(pair)), 1.0)
        part = np.where(np.bincount(t)[t] == 1, most, part)  # (near enough where there is one building only)
        for k in np.flatnonzero(part < 0.999999 * most):  # it has several faces behind it
            part[k] = shapely.union_all(parts[outer & (over > 0) & (seat[face] == k)]).area
        for k in np.flatnonzero((part > 0) & (nearest > ON_WALL) & (hole <= 0.5)).tolist():
            mine = np.flatnonzero(seat[face] == k)
            hole[k] = _gap([flat[i:i + n] for i, n in zip(first[mine], size[mine])], outer[mine], off[face[mine]])
        inside = np.bincount(seat, (front - holes > 0.5) & (off > ON_WALL), len(pair)) > 0
        out = {}
        for k in np.flatnonzero(part > 0.02).tolist():
            out.setdefault(int(t[k]), []).append(
                _Seat(prj.buildings[b[k]].id, part[k], nearest[k], wall[k] / part[k], hole[k], inside[k]))
        return out


def _sticky(prj) -> list:
    """The component copies that stick to a face (and weren't let go)."""
    names = {d.name for d in prj.definitions if d.glue != "none"}
    return [g for g in prj.groups if g.definition in names and any(g.glue_axis)]


def _size_of(m) -> tuple:
    """(lowest, highest corner) of model *m* in its own axes."""
    V = [np.asarray(p.vertices, float) for p in m.parts if len(p.vertices)] or [np.zeros((1, 3))]
    return np.min([v.min(axis=0) for v in V], axis=0), np.max([v.max(axis=0) for v in V], axis=0)


def _boxes(buildings) -> np.ndarray:
    """(lowest, highest corner) of each building with its roof."""
    xy = shapely.bounds([b.polygon for b in buildings]).reshape(-1, 4)
    lo = np.column_stack([xy[:, :2], [b.base_z for b in buildings]])
    hi = np.column_stack([xy[:, 2:], [b.roof_z for b in buildings]])
    for k, b in enumerate(buildings):
        for s in (b.solid, b.roof and b.roof.solid):
            if s is not None:
                low, high = s.bounds
                lo[k], hi[k] = np.minimum(lo[k], low), np.maximum(hi[k], high)
    return np.stack([lo, hi], axis=1)


def _touching(lo, hi, boxes) -> tuple:
    """(which of the boxes *lo* to *hi*, which of *boxes*) of all that touch."""
    tree = shapely.STRtree(shapely.box(*boxes[:, 0, :2].T, *boxes[:, 1, :2].T))
    i, j = tree.query(shapely.box(*lo[:, :2].T, *hi[:, :2].T))
    level = (lo[i, 2] <= boxes[j, 1, 2]) & (hi[i, 2] >= boxes[j, 0, 2])
    return i[level], j[level]


def _runs(first, count) -> np.ndarray:
    """first[0], first[0] + 1, ... (count[0] numbers), then first[1], ..., and so on."""
    return np.arange(count.sum()) + np.repeat(first - np.cumsum(count) + count, count)


def _rings(s) -> tuple:
    """The outlines of the faces of solid *s*, each face's own and then its holes: (the numbers of their corners one
    after another, where each begins in those, how many corners it has, the first one of each face, how many that has,
    the lowest and the highest corner of each)."""
    rings = [r for face in s.faces for r in face]
    at, size, many = np.concatenate(rings), np.array([len(r) for r in rings]), np.array([len(face) for face in s.faces])
    start = np.cumsum(size) - size
    P = s.vertices[at]
    return (at, start, size, np.cumsum(many) - many, many, np.minimum.reduceat(P, start), np.maximum.reduceat(P, start))


def _in_unit_box(xy, first, size) -> tuple:
    """(how big, the shape) of the part within 0..1 by 0..1 of each of the outlines that have the corners *xy*: *size*
    of them from *first* on."""
    lo, hi = np.minimum.reduceat(xy, first), np.maximum.reduceat(xy, first)
    to = np.arange(1, len(xy) + 1)
    to[first + size - 1] = first
    area = np.abs(np.add.reduceat(xy[:, 0] * xy[to, 1] - xy[to, 0] * xy[:, 1], first)) / 2
    a, b = np.maximum(lo, 0.0), np.minimum(hi, 1.0)
    out, parts = np.clip(b - a, 0, None).prod(axis=1), shapely.box(*a.T, *b.T)
    odd = np.flatnonzero((out > 0) & (area < 0.999999 * (hi - lo).prod(axis=1)))  # (else it is the box round it)
    if len(odd):
        shapes = shapely.polygons(shapely.linearrings(xy[_runs(first[odd], size[odd])],
                                                      indices=np.repeat(np.arange(len(odd)), size[odd])))
        bad = ~shapely.is_valid(shapes)
        shapes[bad] = shapely.buffer(shapes[bad], 0)
        parts[odd] = shapely.clip_by_rect(shapes, 0.0, 0.0, 1.0, 1.0)
        out[odd] = shapely.area(parts[odd])
    return out, parts


def _gap(rings, outer, off) -> float:
    """How much of 0..1 by 0..1 is an opening in a wall which :class:`_Seat` ``hole`` misses: one at the foot of the
    wall, or in a wall made of pieces. *rings*: the outlines of faces (*outer*) and of holes in them, *off*: how far
    off each is."""
    best, planes = 0.0, np.round(off, 4)
    for at in np.unique(planes):
        faces, holes = ([Polygon(r).buffer(0) for r, o, z in zip(rings, outer, planes) if z == at and o == kind]
                        for kind in (True, False))
        wall = shapely.union_all(faces).difference(shapely.union_all(holes))
        shut = wall.buffer(0.7, join_style="mitre").buffer(-0.7, join_style="mitre")  # (a gap as wide as the thing)
        best = max(best, shut.difference(wall).intersection(box(0, 0, 1, 1)).area)
    return best


def hung(prj, bids, mids) -> list:
    """[(copy, the way it looks)] when the things are all doors, windows, ... that stick to walls, else []."""
    rows = [(g, _out(g)) for g in _copies_among(prj, bids, mids) if prj.definition(g.definition).glue != "none"]
    rows = [(g, n) for g, n in rows if n is not None and n[2] <= 0.95]
    held = [prj.group_items(g.id) for g, _n in rows]
    whole = {i for b, _m in held for i in b} == set(bids) and {i for _b, m in held for i in m} == set(mids)
    return rows if whole else []


def beside(prj, bids, mids) -> list:
    """The moves along the wall, the shortest first, for things that are all doors, windows, ... on one wall: past
    their own width, to the right or else to the left, first those that stay on the wall. [] for other things."""
    rows = hung(prj, bids, mids)
    if not rows:
        return []
    n = rows[0][1]
    axes, found = wall_axes(n), wall_of(prj, rows[0][0])
    if axes is None or found is None or any(m @ n < 0.99 for _g, m in rows):
        return []
    P, right = prj._items_points(bids, mids), axes[0]
    s, wall = prj.view_solid(found[0]), Polygon()
    for f in np.flatnonzero(s.normals() @ n > 0.99):
        poly, o, u, v = s.polygon2d(int(f))
        if abs(float((rows[0][0].matrix[:3, 3] - o) @ n)) <= ON_WALL:
            at = [x * u + y * v + o for x, y in poly.exterior.coords]
            wall = wall.union(Polygon([(p @ axes[0], p @ axes[1]) for p in at]).buffer(0))
    body = MultiPoint(np.column_stack([P @ axes[0], P @ axes[1]])).convex_hull
    step, own = float(np.ptp(P @ right)) + 0.5, body.intersection(wall).area
    ways = [k * way * step for k in range(1, 25) for way in (1, -1)]
    stays = [translate(body, d).intersection(wall).area > 0.98 * own for d in ways]
    return [right * d for on in (True, False) for d, there in zip(ways, stays) if there is on]


def unglue(prj, bids, mids) -> int:
    """The chosen component copies let go of their face. One undo step; how many."""
    rows = [g for g in _copies_among(prj, bids, mids)
            if _out(g) is not None and prj.definition(g.definition).glue != "none"]
    if not rows:
        raise ValueError("Nothing here is glued to a face. Doors, windows and components with a Glue to setting are.")
    prj.checkpoint()
    for g in rows:
        g.glue_axis = (0.0, 0.0, 0.0)
    _redo_openings(prj)
    return len(rows)


def glue(prj, bids, mids) -> int:
    """The chosen component copies stick again to the face beside them (within 1 m: they are moved onto it)."""
    rows = _copies_among(prj, bids, mids)
    rows = [g for g in rows if prj.definition(g.definition).glue != "none"]
    if not rows:
        raise ValueError("Select a placed door or window, or a component copy with a Glue to setting (Components "
                         "panel). A plain model or group: make it a component first.")
    done = []
    was = {g.id: g.glue_axis for g in rows}
    for g in rows:
        sides = [g.glue_axis] if _out(g) is not None else \
            [prj._glue_axis_of(prj.definition(g.definition)), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)]
        rows_of = []
        for g.glue_axis in sides:
            w = wall_of(prj, g, 1.0)
            if w is not None:
                rows_of.append((abs(w[2]), g.glue_axis, w))
        best = min(rows_of, key=lambda r: r[0], default=(0.0, was[g.id], None))
        g.glue_axis = best[1]
        done.append((g, best[2]))
    now = {g.id: g.glue_axis for g in rows}
    for g in rows:
        g.glue_axis = was[g.id]
    done = [(g, w) for g, w in done if w is not None]
    if not done:
        raise ValueError("There is no wall or face behind it within 1 m: move it nearer first.")
    prj.checkpoint()
    for g, (_bid, n, off) in done:
        g = prj.group(g.id)
        g.glue_axis = now[g.id]
        if abs(off) > 1e-9:
            b, m = prj.group_items(g.id)
            prj.move_items(b, m, *(-n * off), checkpoint=False)
    _redo_openings(prj)
    return len(done)


def _copies_among(prj, bids, mids) -> list:
    """Every component copy among the things, whatever else is chosen with it."""
    out = []
    for g in prj.groups:
        if g.is_component:
            b, m = prj.group_items(g.id)
            if (b or m) and set(b) <= set(bids) and set(m) <= set(mids):
                out.append(g)
    return out


def _redo_openings(prj):
    if prj.building_mesh is not None:
        prj._rebuild()
