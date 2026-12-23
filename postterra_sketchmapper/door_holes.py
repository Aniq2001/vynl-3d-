"""The hole a ready-made door or window is set in goes with it (no Qt).

designs.place_in_wall pushes a recess into the wall's own faces and puts the frame in it as a component copy; nothing
in the design holds the two together. A frame moved on its own left its hole behind and was gone from view in the solid
wall. So Project.item_pose, the snapshot each move, turn or stretch starts from, keeps where the holes of the doors in it
are (:func:`start`), and Project._apply_transform has them follow (:func:`follow`): the old hole is closed, and there is
one where the door is now, if it is in a wall there. Each step starts from the walls as they were, so the steps of a drag
don't add up and a wall that the door only passes over is left as it was.

A wall pull moves the holes with the wall itself (room_ops.push_wall_face) and does without this."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import Point, Polygon

from . import face_pick
from .solid import CutZone, FaceError, Solid, _pairs, _polygons, face_axes

FLUSH = 0.02  # m: a door this near a wall's face is in that wall
EDGE = 0.01  # m of wall left along the end of a wall that a door hangs over
SAME = 1e-3  # m
FAR = 100.0  # m: a wall this far from the origin is worked on near it (map coordinates have too few digits for it)


@dataclass
class Door:
    gid: int
    shape: np.ndarray  # (N, 2) the outline of its hole, in its own axes (right, up)
    depth: float
    was: np.ndarray | None  # where it stood (4x4); None: a new copy
    host: int | None = None  # the building its hole is in


@dataclass
class Holes:
    """The doors and windows of a pose, and the buildings they have changed since, as they were."""
    doors: list
    going: frozenset  # the buildings that move with them
    before: dict = field(default_factory=dict)  # {building id: (Building, its painted faces)}
    closed: tuple = ((), {})  # (the doors that went, {building id: it without their holes})
    boxes: tuple | None = None


# ---------------------------------------------------------------------------------------------- one hole in one solid
class _Hole:
    """The hole of a door or window placed at *m*: its outline on the wall's plane (o, u, v), *n* out of the wall. All of
    it is *shift* from its place in the design, and so are the solids it is given (:meth:`near`)."""

    def __init__(self, shape, depth: float, m):
        m = np.array(m, float)
        self.shift = np.round(m[:3, 3] / FAR) * FAR  # (whole numbers: there and back changes no corner)
        m[:3, 3] -= self.shift
        n = -m[:3, 1]
        size = float(np.linalg.norm(n))
        self.n = n / size
        self.depth = float(depth) * size  # (a scaled copy's hole is as deep as the copy)
        self.o = m[:3, 3].copy()
        self.u, self.v = face_axes(self.n)
        self.points = self.o + np.asarray(shape, float) @ m[:3, [0, 2]].T
        self.outline = Polygon(self.flat(self.points)).buffer(0)
        self.middle = self.outline.representative_point()

    def near(self, s) -> Solid:
        return Solid(s.vertices - self.shift, s.faces, s.zones, s.marks) if self.shift.any() else s

    def flat(self, P) -> np.ndarray:
        q = np.asarray(P, float) - self.o
        return np.column_stack([q @ self.u, q @ self.v])

    def at(self, p: Point) -> np.ndarray:
        return self.o + p.x * self.u + p.y * self.v

    def faces(self, s) -> list:
        """[(face, its polygon)] of the wall's own faces that the hole is in or beside."""
        first = np.array([s.vertices[face[0][0]] for face in s.faces]).reshape(-1, 3)
        near = (s.normals() @ self.n > 0.9999) & (np.abs((first - self.o) @ self.n) <= FLUSH)
        out = []
        for f in np.flatnonzero(near):
            poly, o, _u, _v = s.polygon2d(int(f))
            x, y = self.flat(o)[0]
            poly = translate(poly if poly.is_valid else poly.buffer(0), x, y)
            if poly.intersects(self.outline):
                out.append((int(f), poly))
        return out

    def pocket(self, s) -> tuple:
        """(the faces of the hole in *s*, those of them at its back): none when there is no hole."""
        P = self.flat(s.vertices)
        deep = (s.vertices - self.o) @ self.n
        inside = shapely.covers(self.outline.buffer(SAME), shapely.points(P)) & (deep <= FLUSH)
        corners = [[i for loop in face for i in loop] for face in s.faces]
        mine = {f for f, c in enumerate(corners) if inside[c].all() and np.ptp(deep[c]) > SAME}
        rim = {f for f in mine if deep[corners[f]].max() >= -FLUSH}  # its sides start on the wall
        if not rim:
            return [], []
        maybe = mine | {f for f, c in enumerate(corners) if inside[c].all() and deep[c].max() < -SAME}
        near, seen, found, n = s._edge_faces(), set(), [], s.normals()
        for first in sorted(rim):
            if first in seen:
                continue
            seen.add(first)
            todo = [first]
            for f in todo:  # grows while it runs
                for e in face_pick.edges_of_faces(s, [f]):
                    for g in near[e]:
                        if g in maybe and g not in seen:
                            seen.add(g)
                            todo.append(g)
            if self._face_each_other([(P[corners[f]], n[f]) for f in todo if abs(n[f] @ self.n) < SAME]):
                found += todo
        return sorted(found), sorted(f for f in found if n[f] @ self.n > 0.9999)

    def _face_each_other(self, sides) -> bool:
        """Are the *sides*, [(corners on the wall's plane, normal)], those round a hole? Those of a post, or the end of
        the house where a door hangs over it, look away from each other."""
        ways = np.array([[n @ self.u, n @ self.v] for _p, n in sides]).reshape(-1, 2)
        mids = np.array([(p.min(axis=0) + p.max(axis=0)) / 2 for p, _n in sides]).reshape(-1, 2)
        wide = np.array([np.linalg.norm(np.ptp(p, axis=0)) for p, _n in sides])
        middle = wide @ mids / max(float(wide.sum()), 1e-12)
        return bool(wide @ np.einsum("ij,ij->i", mids - middle, ways) < -1e-6)

    def close(self, s) -> tuple | None:
        """(*s* without the hole, its cut zones), or None when it has none (or one that can't be closed)."""
        found, backs = self.pocket(s)
        if not found:
            return None
        out = self._slid_flush(s, found, backs) or self._patched(s, found, backs)
        return None if out is None else (out, [z for z in s.zones or () if not self._is_mine(z)])

    def _slid_flush(self, s, found, backs):
        """The corners of the back, and of what is in the hole, slid out onto those in front of them: the sides are gone
        then, also where a hole at the eaves has no edge above. (Solid.push_pull does it with a boolean, that says no now
        and then.) None for a hole right through the wall."""
        if not backs:
            return None
        mine = np.unique([i for f in found for loop in s.faces[f] for i in loop])
        deep = (s.vertices[mine] - self.o) @ self.n
        out = deep.max() - deep
        back, front = mine[out > SAME], mine[out <= SAME]
        V = s.vertices.copy()
        V[back] += out[out > SAME][:, None] * self.n
        apart = np.linalg.norm(V[back][:, None] - V[front][None], axis=2)
        k = apart.argmin(axis=1)
        there = apart[np.arange(len(back)), k] < SAME
        V[back[there]] = V[front[k[there]]]
        out = self._one_with_wall(s, Solid._cleaned(V, s.faces, drop_degenerate=True), found, backs)
        return out if out.is_closed() or not s.is_closed() else None

    def _patched(self, s, found, backs):
        """The faces of the hole taken out, and the wall closed over it (over both ends of one right through)."""
        gone, near = set(found), s._edge_faces()
        rims = face_pick._loops([(a, b) for f in found for loop in s.faces[f] for a, b in _pairs(loop)
                                 if any(g not in gone for g in near[min(a, b), max(a, b)])])
        if any(face_pick._plane_of_loop(s.vertices, r)[2] > face_pick.FLAT for r in rims):
            return None
        rest = Solid(s.vertices, [[list(loop) for loop in face] for f, face in enumerate(s.faces) if f not in gone])
        out = self._one_with_wall(s, face_pick._with_faces(rest, face_pick._as_faces(s.vertices, rims)), found, backs)
        return out if out.is_closed() or not s.is_closed() else None

    def _one_with_wall(self, s, out, found, backs):
        """*out*, which is *s* with the hole closed, with what closes it made one with the wall."""
        for f in backs:
            p = self.at(self._flat_middle(s, f)) + self._front(s, found) * self.n
            try:
                out = _joined(out, out.face_at(p, self.n, tol=SAME))
            except FaceError:  # (it stays a face of its own, flush with the wall)
                pass
        return out

    def _front(self, s, found) -> float:
        """Where the wall's face is, along the normal (a door may stand a little before or behind it)."""
        return float(max((s.vertices[i] - self.o) @ self.n for f in found for loop in s.faces[f] for i in loop))

    def _flat_middle(self, s, f: int) -> Point:
        return Polygon(self.flat(s.vertices[s.faces[f][0]])).buffer(0).representative_point()

    def _is_mine(self, zone) -> bool:
        P = np.asarray(zone.outline, float) - self.shift
        return (zone.depth < 0 and float(zone.normal @ self.n) > 0.9999
                and bool(np.all(np.abs((P - self.o) @ self.n) <= FLUSH))
                and bool(shapely.covers(self.outline.buffer(SAME), shapely.points(self.flat(P))).all()))

    def dressed(self, s, out, zones) -> Solid:
        """*out* back in its place in the design, with the softened lines of *s* (as it was there) and with *zones*
        (none, on purpose, when it had some)."""
        if self.shift.any():
            out = Solid(out.vertices + self.shift, out.faces)
        if s.marks and out.marks is None:
            from .line_erase import followed_marks

            out = out.with_marks(followed_marks(s, out))
        return out.with_zones(zones) if zones or s.zones is not None else out

    def part_on(self, faces) -> Polygon | None:
        """The part of the hole that lies on the wall's *faces*: all of it, or what is EDGE from the wall's end when it
        hangs over; None when its middle is not on the wall."""
        if not faces:
            return None
        wall = shapely.union_all([poly.buffer(1e-4, join_style="mitre") for _f, poly in faces])
        if wall.covers(self.outline):
            return self.outline
        left = self.outline.intersection(wall.buffer(-EDGE - 1e-4, join_style="mitre"))
        return next((p for p in _polygons(left) if p.covers(self.middle)), None)

    def cut(self, s, faces, part, zones: bool = False):
        """(*s* with *part* of the hole pushed into its *faces*, its cut zones), or None when none of it is there."""
        split, spots = {}, []
        for f, poly in faces:
            inside = _polygons(poly.intersection(part))
            if inside:
                x, y = self.flat(s.polygon2d(f)[1])[0]
                split[f] = [translate(p, -x, -y) for p in inside + _polygons(poly.difference(part))]
                spots += [self.at(p.representative_point()) for p in inside]
        if not split:
            return None
        out = s._replace_faces(split)

        def found():
            return sorted({f for f in (out.face_at(p, self.n, tol=FLUSH + SAME) for p in spots) if f is not None})

        if len(spots) > 1:  # over a line drawn on the wall: one hole all the same
            out = out.merged_coplanar(dist=FLUSH, only=set(found()))
        backs = [out.vertices[out.faces[f][0]].copy() for f in found()]
        for P in backs:
            p = self.at(Polygon(self.flat(P)).buffer(0).representative_point())
            f = out.face_at(p, self.n, tol=FLUSH + SAME)
            if f is None:
                raise FaceError("The opening could not be drawn on that wall.")
            out = out.push_pull(f, -self.depth)
        if s.is_closed() and not out.is_closed():
            raise FaceError("The opening could not be made in that wall.")
        kept = list(s.zones or ())
        if zones:  # it comes back when the roof is made again (wallcut.recut)
            kept += [CutZone(P + self.shift, self.n.copy(), -self.depth, False, "wall") for P in backs]
        return out, kept


def _joined(s, f: int | None):
    """*s* with face *f* made one with the wall round it. A line drawn on the wall that ends at *f* on two sides goes on
    across it."""
    if f is None:
        return s
    n, near, V = s.normals(), s._edge_faces(), s.vertices
    at = V[s.faces[f][0][0]]
    rows = []  # (where, the face of the wall there) of each side of f, in order
    for a, b in _pairs(s.faces[f][0]):
        for g in near[min(a, b), max(a, b)]:
            if g != f and n[f] @ n[g] > 0.99999 and abs((V[a] - at) @ n[g]) < face_pick.FLAT:
                rows.append((V[a], (V[a] + V[b]) / 2, g))
    walls = {g for _a, _mid, g in rows}
    ends = [a for (_a, _mid, before), (a, _m, g) in zip(rows[-1:] + rows[:-1], rows) if g != before]
    if len(walls) == 2 and len(ends) == 2:
        s = s.split_face(f, *ends)
    elif len(walls) != 1:
        return s
    for p in {g: mid for _a, mid, g in rows}.values():
        s = _one_across(s, p, n[f])
    return s


def _one_across(s, p, n):
    """*s* with the two faces beside the edge through *p*, that both look along *n*, made one."""
    N, V = s.normals(), s.vertices
    for (a, b), fs in s._edge_faces().items():
        if len(fs) == 2 and fs[0] != fs[1] and min(N[fs[0]] @ n, N[fs[1]] @ n) > 0.99999:
            way = V[b] - V[a]
            t = float(np.clip((p - V[a]) @ way / max(float(way @ way), 1e-18), 0, 1))
            if np.linalg.norm(V[a] + t * way - p) < 1e-6:
                return s.merged_coplanar(dist=face_pick.FLAT, pairs={(min(fs), max(fs))})._strip_collinear()
    return s


# ---------------------------------------------------------------------------------------------- one hole in a building
def _solids(b) -> dict:
    from .project import _solid_of

    return {"walls": _solid_of(b)} | ({} if b.roof is None else {"roof": b.roof.solid})


def _made_of(b, hole: _Hole, new: dict):
    """Building *b* with *new* ({"walls" or "roof": (solid, cut zones)}) for its solids."""
    from .project import _with_solid

    was = _solids(b)
    new = {k: hole.dressed(was[k], *row) for k, row in new.items() if row is not None}
    if not new:
        return None
    nb = _with_solid(b, new["walls"]) if "walls" in new else b
    return replace(nb, roof=replace(b.roof, solid=new["roof"])) if "roof" in new else nb


def _without(b, hole: _Hole):
    """*b* with the hole closed in its walls and its roof's gable; None when it has none there."""
    return _made_of(b, hole, {k: hole.close(hole.near(s)) for k, s in _solids(b).items()})


def _with(b, hole: _Hole):
    """*b* with the hole in it; None when the door is not in a wall of it."""
    solids = {k: hole.near(s) for k, s in _solids(b).items()}
    faces = {k: hole.faces(s) for k, s in solids.items()}
    part = hole.part_on(faces["walls"] + faces.get("roof", []))
    if part is None:
        return None
    return _made_of(b, hole, {k: hole.cut(s, faces[k], part, bool(faces.get("roof"))) for k, s in solids.items()})


def _has(b, hole: _Hole) -> bool:
    return any(hole.pocket(hole.near(s))[0] for s in _solids(b).values())


def _in_wall_of(b, hole: _Hole) -> bool:
    faces = [row for s in _solids(b).values() for row in hole.faces(hole.near(s))]
    return _has(b, hole) or hole.part_on(faces) is not None


# ---------------------------------------------------------------------------------------------- in the project
def _near(prj, holes: Holes, hole: _Hole) -> list:
    """The buildings that stay whose box the hole touches."""
    if holes.boxes is None:
        rows = [b for b in prj.buildings if b.id not in holes.going]
        top = [max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z,
                   b.roof.top() if b.roof is not None else b.roof_z) for b in rows]
        xy = np.array([b.polygon.bounds for b in rows], float).reshape(-1, 4)
        holes.boxes = ([b.id for b in rows], np.column_stack([xy[:, :2], [b.base_z for b in rows]]) - FLUSH,
                       np.column_stack([xy[:, 2:], top]) + FLUSH)
    ids, lo, hi = holes.boxes
    P = hole.points + hole.shift
    hit = np.all(P.min(axis=0) <= hi, axis=1) & np.all(P.max(axis=0) >= lo, axis=1)
    return [ids[i] for i in np.flatnonzero(hit)]


def _doors(prj, gids) -> list:
    from . import designs, room_ops

    return [Door(g.id, designs.opening_shape(key, vals), float(vals["depth"]), np.array(g.matrix, float))
            for g, key, vals in room_ops.wall_designs(prj, gids)]


def start(prj, gids, going) -> Holes | None:
    """What :func:`follow` needs of the groups *gids*, before they move with the buildings *going*; None when no door or
    window among them leaves a wall behind."""
    gids = set(gids)
    doors = _doors(prj, gids) if gids else []
    if not doors:
        return None
    going, locked = frozenset(int(i) for i in going), prj.locked_items()[0]
    out = Holes([], going)
    stay = [b for b in prj.buildings if b.id in going]
    others = [g for g in prj.groups if g.definition and g.id not in gids]
    for d in doors:
        hole = _Hole(d.shape, d.depth, d.was)
        if any(_in_wall_of(b, hole) for b in stay if _touches(b, hole)):
            continue  # its wall moves with it
        if not any(np.allclose(g.matrix, d.was, rtol=0, atol=SAME) for g in others):  # (a copy still on its original)
            d.host = next((i for i in _near(prj, out, hole) if i not in locked and _has(prj.building(i), hole)), None)
        out.doors.append(d)
    return out if out.doors else None


def _touches(b, hole: _Hole) -> bool:
    x0, y0, x1, y1 = b.polygon.bounds
    lo, hi = hole.points.min(axis=0) + hole.shift, hole.points.max(axis=0) + hole.shift
    return lo[0] <= x1 + FLUSH and hi[0] >= x0 - FLUSH and lo[1] <= y1 + FLUSH and hi[1] >= y0 - FLUSH


def follow(prj, holes: Holes | None) -> None:
    """Close the holes the doors of *holes* came from and make them where the doors are now, from the walls as they were
    before the first step."""
    if holes is None:
        return
    went = []
    for d in holes.doors:
        g = prj.group(d.gid)
        m = None if g is None else np.asarray(g.matrix, float)  # (None: it was deleted)
        if m is None or d.was is None or not np.allclose(m, d.was, rtol=0, atol=1e-9):
            went.append((d, m))

    def original(bid):
        return holes.before[bid][0] if bid in holes.before else prj.building(bid)

    key = tuple(d.gid for d, _m in went)
    if holes.closed[0] != key:
        closed = {}
        for d, _m in went:
            b = None if d.host is None else closed.get(d.host) or original(d.host)
            nb = None if b is None else _tried(_without, b, _Hole(d.shape, d.depth, d.was))
            if nb is not None:
                closed[d.host] = nb
        holes.closed = (key, closed)
    now, locked = dict(holes.closed[1]), prj.locked_items()[0]
    for d, m in went:
        if m is None:
            continue
        hole = _Hole(d.shape, d.depth, m)
        for bid in _near(prj, holes, hole):
            b = now.get(bid) or original(bid)
            nb = None if b is None or bid in locked else _tried(_with, b, hole)
            if nb is not None:
                now[bid] = nb
                break
    for bid in sorted(set(now) | set(holes.before)):
        if prj.building(bid) is None:
            continue
        if bid not in holes.before:
            holes.before[bid] = (prj.building(bid), dict(prj.building_face_textures.get(bid, {})))
        b0, paint = holes.before[bid]
        prj._put_roof(b0, now.get(bid, b0), False, source_textures=paint)


def _tried(fn, b, hole):
    """*fn(b, hole)*, or None where the wall's shape doesn't let it (the door moves all the same)."""
    try:
        return fn(b, hole)
    except (ValueError, shapely.errors.ShapelyError):  # (a FaceError is a ValueError)
        return None


def add(prj, gids) -> None:
    """Holes for the new copies *gids* of doors and windows, those that are in a wall without one."""
    doors = _doors(prj, set(gids)) if gids else []
    for d in doors:
        d.was = None
    if doors:
        follow(prj, Holes(doors, frozenset()))
