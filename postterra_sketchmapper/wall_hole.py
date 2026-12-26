"""The hole of one door or window in the faces of a wall (no Qt, and nothing of the design): the wall with the hole
filled again, and the wall with the hole cut in it, for many of them at once. door_holes.py does this for the doors of a
design as they move.

A hole is filled with blocks, each as deep as the hole is there: up to its back, or through a thin wall as far as the
wall's other side. Plane by plane, the faces where a block meets the wall go and those where it meets air are new, so
what else the hole ran into (a floor, the wall round the corner, the hole of the next door) comes out as it was before.
A hole is cut the same way, in the wall turned inside out. The wall is only changed when it then holds just as much more,
or less, as the blocks do."""
from __future__ import annotations

import copy

import numpy as np
import shapely
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize

from .solid import CutZone, FaceError, Solid, _polygons, face_axes

FLUSH = 0.02  # m: a door this near a wall's face is in that wall
EDGE = 0.01  # m of wall left along the end of a wall that a door hangs over
SAME = 1e-3  # m
FAR = 100.0  # m: a wall this far from the origin is worked on near it (map coordinates have too few digits for it)
LOOKS = 0.9999  # cosine: a face that looks the way the door does
FLAT = 1 - 1e-8  # cosine: two faces on one plane
GRID = 1e-7  # m: shapes on one plane are put together on this grid
TOUCH = 1e-5  # m: two shapes on one plane this near each other touch


def shift_near(point) -> np.ndarray:
    """How far from the origin the work near *point* is done (whole numbers: there and back changes no corner)."""
    return np.round(np.asarray(point, float) / FAR) * FAR


def moved_near(s: Solid, shift) -> Solid:
    return Solid(s.vertices - shift, s.faces, s.zones, s.marks) if np.any(shift) else s


class Hole:
    """The hole of a door or window placed at *m*: its outline on the wall's plane (o, u, v), *n* out of the wall. All of
    it is *shift* from its place in the design, and so must be the solids it is given (:func:`moved_near`)."""

    def __init__(self, shape, depth: float, m, shift=None):
        m = np.array(m, float)
        self.shift = shift_near(m[:3, 3]) if shift is None else shift
        m[:3, 3] -= self.shift
        n = np.cross(m[:3, 0], m[:3, 2])  # (square to the wall, also where that was stretched along one axis only)
        n *= -np.sign(n @ m[:3, 1]) / np.linalg.norm(n)
        self.depth = float(depth) * float(-n @ m[:3, 1])  # (a scaled copy's hole is as deep as the copy)
        self._lay(n, m[:3, 3].copy(), m[:3, 3] + np.asarray(shape, float) @ m[:3, [0, 2]].T)

    def _lay(self, n, o, points) -> None:
        self.n, self.o = n, o
        self.points = points - ((points - o) @ n)[:, None] * n
        self.u, self.v = face_axes(n)
        self.outline = Polygon(self.flat(self.points)).buffer(0)
        self.middle = self.outline.representative_point()
        self.wall = []  # [(which solid, face, its polygon)]: the wall's own faces beside the hole (see on_wall)
        self.plane = (*n, *o)  # (the same for all the holes on_wall in one plane: what is worked out in it is kept)

    def box(self) -> tuple:
        """(lowest, highest corner) in the design of the space the hole takes."""
        P = np.vstack([self.points, self.points - self.depth * self.n]) + self.shift
        return P.min(axis=0), P.max(axis=0)

    def flat(self, P) -> np.ndarray:
        q = np.asarray(P, float) - self.o
        return np.column_stack([q @ self.u, q @ self.v])

    def at(self, p: Point) -> np.ndarray:
        return self.o + p.x * self.u + p.y * self.v

    def seen_from(self, other: "Hole", p):
        """Polygon *p* of this hole's plane in the axes of *other*, a hole in the same plane."""
        axes = np.array([self.u, self.v])
        return p if other is self else shapely.transform(p, lambda xy: other.flat(self.o + xy @ axes))

    def beside(self, other: "Hole") -> bool:
        """Are the two in one plane, with some of the wall between them?"""
        return (self.n @ other.n > FLAT and abs((self.o - other.o) @ self.n) < TOUCH
                and self.seen_from(other, self.outline).distance(other.outline) > SAME)

    def _face(self, s, f: int) -> Polygon:
        """Face *f* of *s* seen in this hole's plane."""
        def made():
            poly = Polygon(self.flat(s.vertices[s.faces[f][0]]), [self.flat(s.vertices[r]) for r in s.faces[f][1:]])
            return poly if poly.is_valid else poly.buffer(0)

        return s.kept((self.plane, f), made)

    def _boxes(self, s) -> tuple:
        """(lowest, highest) of every face of *s* along (u, v, into the wall)."""
        def made():
            at = np.concatenate([face[0] for face in s.faces])
            starts = np.cumsum([0, *(len(face[0]) for face in s.faces[:-1])])
            q = np.column_stack([self.flat(s.vertices[at]), (self.o - s.vertices[at]) @ self.n])
            return np.minimum.reduceat(q, starts), np.maximum.reduceat(q, starts)

        return s.kept((self.plane, "boxes"), made)

    def on_wall(self, solids: dict) -> "Hole | None":
        """This hole on the plane of the wall that its middle is in (a door may stand FLUSH before or behind it), or None
        when there is none in *solids*, {name: Solid}."""
        middle, rows = self.at(self.middle), []
        for name, s in solids.items():
            N = s.normals()
            look = np.flatnonzero(N @ self.n > LOOKS)
            first = np.array([s.vertices[s.faces[f][0][0]] for f in look], float).reshape(-1, 3)
            off = np.einsum("ij,ij->i", first - middle, N[look]) / (N[look] @ self.n)
            rows += [(float(d), name, int(f), N[f]) for d, f in zip(off, look) if abs(d) <= FLUSH]
        rows.sort(key=lambda r: abs(r[0]))
        while rows:
            d, name, f, n = rows[0]
            a = solids[name].vertices[solids[name].faces[f][0][0]]
            mine = [r for r in rows if abs(r[0] - d) < SAME and r[3] @ n > FLAT]
            rows = [r for r in rows if not any(r is x for x in mine)]
            out = copy.copy(self)
            out._lay(n, n * float(n @ a), self.points)  # (one origin for all the holes in this plane)
            polys = [(name, f, out._face(solids[name], f)) for _d, name, f, _n in mine]
            out.wall = out._without_eaves([row for row in polys if row[2].distance(out.outline) < SAME])
            if not out.wall:
                continue
            front = out._front()
            if (_no_openings(front).buffer(TOUCH).covers(out.middle)
                    or _along(out.outline, front.boundary) > 0.5 * out.outline.length):  # (up to the top of the wall)
                out._line_up([p for _n, _f, p in out.wall])
                return out
        return None

    def _without_eaves(self, rows) -> list:
        """*rows*, as in ``wall``, without what lies over the solid that the hole is in: the edge of a roof that the wall
        was pushed up to is no part of the wall. (A gable's triangle stands on its wall.)"""
        own = {name: shapely.union_all([p for k, _f, p in rows if k == name], grid_size=GRID) for name, _f, _p in rows}
        if len(own) < 2:
            return rows
        mine = max(own, key=lambda k: (round(_along(self.outline, own[k].boundary), 3),
                                       _no_openings(own[k]).buffer(TOUCH).covers(self.middle)))
        return [row for row in rows if row[0] == mine or _no_openings(own[mine]).intersection(row[2]).area < SAME]

    def _line_up(self, shapes) -> None:
        """An edge of the hole that runs along a line of the *shapes* on its plane, or goes on from it, less than SAME
        beside it (the hole of the next door, the wall's end), is put on that line."""
        ring = np.asarray(orient(self.outline, 1.0).exterior.coords)[:-1]
        way = np.roll(ring, -1, axis=0) - ring
        size = np.hypot(*way.T)
        lines = [np.asarray(r.coords) for g in shapes for p in _polygons(g, 0.0) for r in (p.exterior, *p.interiors)]
        if size.min() < SAME or not lines:
            return
        A, B = np.vstack([r[:-1] for r in lines]), np.vstack([r[1:] for r in lines])
        way /= size[:, None]
        across = np.column_stack([way[:, 1], -way[:, 0]])
        a, b = (across @ P.T - np.einsum("ij,ij->i", across, ring)[:, None] for P in (A, B))  # how far beside the edge
        s, t = (way @ P.T - np.einsum("ij,ij->i", way, ring)[:, None] for P in (A, B))  # and how far along it
        along = np.minimum(np.maximum(s, t), size[:, None]) - np.maximum(np.minimum(s, t), 0)
        off = np.where((np.abs(a) < SAME) & (np.abs(a - b) < TOUCH) & (along > -SAME), (a + b) / 2, np.inf)
        by = off[np.arange(len(ring)), np.argmin(np.abs(off), axis=1)]
        by[~np.isfinite(by)] = 0.0
        if np.abs(by).max() < 1e-10:
            return
        both = np.stack([np.roll(across, 1, axis=0), across], axis=1)  # a corner goes with the two edges that meet in it
        there = np.column_stack([np.roll(by, 1), by])
        moved = Polygon(ring + np.einsum("ijk,ik->ij", np.linalg.pinv(both, rcond=0.1), there))  # (0.1: not far along
        # the edges where they are nearly one line, as in an arch)
        if moved.is_valid and moved.area > 0:
            self.outline = moved

    def _front(self):
        return self.wall[0][2] if len(self.wall) == 1 else shapely.union_all([p for _n, _f, p in self.wall],
                                                                            grid_size=GRID)

    def _behind(self, solids: dict, sign: int) -> list:
        """[(how deep, which solid, its polygon)] of the faces behind the hole's outline, the nearest first: those that
        look out of the wall (*sign* 1) or into it (-1)."""
        (x0, y0, x1, y1), out = self.outline.bounds, []
        for name, s in solids.items():
            lo, hi = self._boxes(s)
            near = np.all(lo[:, :2] < [x1 + EDGE, y1 + EDGE], axis=1)
            near &= np.all(hi > [x0 - EDGE, y0 - EDGE, SAME], axis=1)
            for f in np.flatnonzero(near & (sign * (s.normals() @ self.n) > LOOKS)):
                deep = float((self.o - s.vertices[s.faces[f][0][0]]) @ self.n)
                if deep > SAME:
                    out.append((deep, name, self._face(s, int(f))))
        return sorted(out, key=lambda r: r[0])

    def ends_at(self, back, p) -> float:
        """How much of the edge of *p*, a part of the hole, is that of its own *back*, a face behind it (EDGE when that
        is none of its own). A face that looks into the wall before it runs along more of it where the hole goes right
        through a thin wall; the hole of the next door, round the corner, only touches one side of it."""
        mine = back is not None and self.outline.buffer(SAME).covers(back)
        return max(EDGE, _along(p, back.boundary)) if mine else EDGE

    # ------------------------------------------------------------------------------------------ filled
    def blocks(self, solids: dict) -> list:
        """[(which solid, polygon on the wall, depth)] of the space the hole takes: none when the wall has no hole there,
        or one that isn't this door's (smaller, or part of a bigger one). For a hole :meth:`on_wall`."""
        wall = self._front()
        solids = {name: solids[name] for name, _f, _p in self.wall}  # (the eaves of a free roof can be in front of it)
        backs, rooms = (self._behind(solids, sign) for sign in (1, -1))
        self._line_up([p for _d, _n, p in backs + rooms])
        backs = [r for r in backs if r[2].intersects(self.outline)]
        open_ = [_no_openings(wall), *(p for deep, _n, p in backs if abs(deep - self.depth) < SAME)]
        open_ = _minus(shapely.union_all(open_, grid_size=GRID).intersection(self.outline, grid_size=GRID), wall)
        rest = next((p for p in open_ if p.distance(self.middle) < TOUCH), None)
        if rest is None or rest.boundary.intersection(wall.buffer(TOUCH)).length < 0.1 * rest.length:
            return []
        if not wall.intersection(self.outline).buffer(-EDGE / 2 - SAME).is_empty:
            return []  # there is wall where the door would have none
        out = []
        for deep, name, back in [*backs, (np.inf, None, None)]:
            left = []
            for p in _polygons(rest, 0.0):
                left += [] if back is None else _minus(p, back)
                for g in [p] if back is None else _solid_parts(p.intersection(back, grid_size=GRID)):
                    own = self.ends_at(back, g)
                    through = [(d, k) for d, k, q in rooms if d < deep - SAME and _along(g, q.boundary) > own]
                    if not through and back is None:
                        return []  # no telling how thick the wall is there
                    d, k = min(through) if through else (deep, name)
                    out.append((k, g, d))
            rest = shapely.union_all(left)
            if rest.is_empty:
                break
        return out

    def made(self, zone) -> bool:
        """Is *zone*, a CutZone, the one this hole left?"""
        P = np.asarray(zone.outline, float) - self.shift
        return (zone.depth < 0 and float(zone.normal @ self.n) > LOOKS
                and bool(np.all(np.abs((P - self.o) @ self.n) <= FLUSH))
                and bool(shapely.covers(self.outline.buffer(SAME), shapely.points(self.flat(P))).all()))

    # ------------------------------------------------------------------------------------------ cut
    def part(self) -> Polygon | None:
        """The part of the hole that lies on the wall: all of it, or what is EDGE from the wall's end when it hangs
        over; None when its middle is not on the wall."""
        if any(p.covers(self.outline) for _name, _f, p in self.wall):
            return self.outline
        wall = shapely.union_all([p.buffer(1e-4, join_style="mitre") for _name, _f, p in self.wall])
        if wall.covers(self.outline):
            return self.outline
        left = self.outline.intersection(wall.buffer(-EDGE - 1e-4, join_style="mitre"))
        return next((p for p in _polygons(left) if p.covers(self.middle)), None)

    def alone(self, solids: dict) -> tuple | None:
        """(which solid, face, the corners of what is pushed in) when the hole is all within one face of the wall and
        nothing else of the wall is in its way."""
        if len(self.wall) != 1:
            return None
        name, f, poly = self.wall[0]
        part = self.part()
        if part is None or part.interiors or not poly.covers(part) or poly.boundary.distance(part) < SAME:
            return None
        lo, hi = self._boxes(solids[name])
        x0, y0, x1, y1 = part.bounds
        near = np.all(lo < np.array([x1, y1, self.depth]) + SAME, axis=1)
        near &= np.all(hi > np.array([x0 - SAME, y0 - SAME, SAME]), axis=1)
        if near.any():
            return None
        ring = np.asarray(orient(part, 1.0).exterior.coords)[:-1]  # (u, v, n) is right-handed: seen from outside
        return name, f, self.o + ring @ np.array([self.u, self.v])

    def cut(self, solids: dict) -> dict:
        """{name: (the solid with the hole in it, [the outlines pushed in])} of those that change."""
        self._line_up([p for sign in (1, -1) for _d, _n, p in self._behind(solids, sign)])
        part, out = self.part(), {}
        for name in {k for k, _f, _p in self.wall} if part is not None else ():
            faces = [(f, p) for k, f, p in self.wall if k == name]
            row = tried(self._taken_out, solids[name], faces, part) or self._pushed_in(solids[name], faces, part)
            if row is not None:
                out[name] = row
        return out

    def _taken_out(self, s, faces, part):
        """(*s* without the wall behind *part*, as deep as the hole or as the wall is thick, [the outlines]), or None."""
        if not s.is_closed():
            return None
        wall = shapely.union_all([p for _f, p in faces], grid_size=GRID)
        fronts = _solid_parts(wall.intersection(part, grid_size=GRID))
        rest, blocks = shapely.union_all(fronts), []
        for deep, _name, back in self._behind({"": s}, -1):
            if deep < self.depth + SAME and rest.intersects(back):
                blocks += [(p, deep) for p in _solid_parts(rest.intersection(back, grid_size=GRID))]
                rest = shapely.union_all(_minus(rest, back))
        blocks += [(p, self.depth) for p in _solid_parts(rest)]
        out = _inside_out(_with_blocks(_inside_out(s), self, blocks)) if blocks else None
        if out is None or not _holds(out, s, blocks, -1):
            return None
        rings = [np.asarray(orient(p, 1.0).exterior.coords)[:-1] for p in fronts]
        return out, [self.o + ring @ np.array([self.u, self.v]) for ring in rings]

    def _pushed_in(self, s, faces, part):
        """The same with Push/Pull, for a wall that isn't closed or whose other side leans."""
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
            return sorted({f for f in (out.face_at(p, self.n, tol=SAME) for p in spots) if f is not None})

        if len(spots) > 1:  # over a line drawn on the wall: one hole all the same
            out = out.merged_coplanar(only=set(found()))
        fronts = [out.vertices[out.faces[f][0]].copy() for f in found()]
        for P in fronts:
            f = out.face_at(self.at(Polygon(self.flat(P)).buffer(0).representative_point()), self.n, tol=SAME)
            if f is None:
                raise FaceError("The opening could not be drawn on that wall.")
            out = out.push_pull(f, -self.depth)
        if s.is_closed() and not out.is_closed():
            raise FaceError("The opening could not be made in that wall.")
        return out, fronts


# ---------------------------------------------------------------------------------------------- the holes of a building
def tried(fn, *args):
    """What *fn* gives for *args*, or None where the wall's shape doesn't let it (the door moves all the same)."""
    try:
        return fn(*args)
    except (ValueError, shapely.errors.ShapelyError):  # (a FaceError is a ValueError)
        return None


def fill_holes(solids: dict, holes: list) -> dict:
    """{name: solid} of the *solids* {name: Solid} that change when *holes* are filled, those of them that there are."""
    now, rows = dict(solids), []
    for h in holes:
        on = tried(h.on_wall, solids)
        blocks = None if on is None else tried(on.blocks, solids)
        if blocks:
            rows.append((on, blocks))
    rows = _closed_up(now, rows)
    walls = []  # [[(hole, its blocks) in one plane]]
    for h, blocks in rows:
        mine = next((w for w in walls if h.n @ w[0][0].n > FLAT and abs((h.o - w[0][0].o) @ h.n) < TOUCH), None)
        if mine is None:
            walls.append([(h, blocks)])
        else:
            mine.append((h, blocks))
    alone = []
    for wall in walls:
        first = wall[0][0]
        together = [(k, h.seen_from(first, p), d) for h, blocks in wall for k, p, d in blocks]
        area = shapely.union_all([p for _k, p, _d in together]).area
        one = None
        if len(wall) > 1 and sum(p.area for _k, p, _d in together) - area < 1e-6:
            one = tried(_filled, now, first, together)
        if one is None or len(one) < len({k for k, _p, _d in together}):
            alone += [h for h, _blocks in wall]
        else:
            now.update(one)
    for h in alone:  # (what is left of it, where they overlap)
        on = tried(h.on_wall, now)
        now.update((None if on is None else tried(lambda on=on: _filled(now, on, on.blocks(now)))) or {})
    return {k: s for k, s in now.items() if s is not solids[k]}


def _filled(solids: dict, hole: Hole, blocks: list) -> dict:
    """{name: solid} with the *blocks* of *hole* in them: of those that can be filled."""
    out = {}
    for name in {k for k, _p, _d in blocks}:
        mine = [(p, d) for k, p, d in blocks if k == name]
        new = tried(_with_blocks, solids[name], hole, mine)
        if new is not None and _holds(new, solids[name], mine):
            out[name] = new
    return out


def _holds(new: Solid, s: Solid, blocks: list, sign: int = 1) -> bool:
    """Is *new* closed like *s*, and does it hold just as much more (*sign* -1: less) as the *blocks* [(polygon,
    depth)] do? (The corners in a file are rounded: the bigger the blocks, the more that makes.)"""
    if not s.is_closed():
        return True
    more = sign * sum(p.area * d for p, d in blocks)
    slack = 1e-5 + TOUCH * sum(p.area + p.length * d for p, d in blocks)
    return new.is_closed() and abs(_room(new) - _room(s) - more) < slack


def _room(s: Solid) -> float:
    """The volume of closed *s* from the outlines of its faces, whatever triangles they fall into."""
    def made():
        rings = [r for face in s.faces for r in face]
        at = s.vertices[np.concatenate(rings)]
        to = s.vertices[np.concatenate([[*r[1:], r[0]] for r in rings])]
        size = [sum(map(len, face)) for face in s.faces]
        first = np.repeat([s.vertices[face[0][0]] for face in s.faces], size, axis=0)
        return float(np.einsum("ij,ij->", first, np.cross(at - first, to - first)) / 6)

    return s.kept("room", made)


def _closed_up(now: dict, rows: list) -> list:
    """Fill, in *now* {name: solid}, those of *rows* [(hole, its blocks)] that lie within one face, as :func:`_opened`
    makes them: the hole's faces go, and the ring they leave in the wall's face. The rows that are left."""
    inside, left = {}, []
    for h, blocks in rows:
        name = blocks[0][0]
        pocket = _pocket(now[name], h, blocks) if len({k for k, _p, _d in blocks}) == 1 else None
        if pocket is None:
            left.append((h, blocks))
        else:
            inside.setdefault(name, []).append((h, blocks, *pocket))
    for name, mine in inside.items():
        s, gone, rings = now[name], set(), set()
        for _h, _blocks, f, ring, faces in mine:
            gone |= faces
            rings.add((f, ring))
        faces = [[r for i, r in enumerate(face) if (f, i) not in rings]
                 for f, face in enumerate(s.faces) if f not in gone]
        used = np.unique(np.concatenate([r for face in faces for r in face]))
        at = np.full(len(s.vertices), -1)
        at[used] = np.arange(len(used))
        new = Solid(s.vertices[used], [[[int(i) for i in at[r]] for r in face] for face in faces])
        if _holds(new, s, [(p, d) for _h, blocks, *_pocket in mine for _k, p, d in blocks]):
            now[name] = new
        else:
            left += [row[:2] for row in mine]
    return left


def _pocket(s: Solid, h: Hole, blocks: list) -> tuple | None:
    """(the wall's face, which of its rings, {the faces behind it}) for a hole that is all behind one ring of one face,
    with nothing else that opens into it."""
    if len(h.wall) != 1:
        return None
    f = h.wall[0][1]
    ring = next((i for i, r in enumerate(s.faces[f]) if i and Polygon(h.flat(s.vertices[r])).contains(h.middle)), None)
    if ring is None:
        return None
    beside = s.kept("beside", lambda: {e: g for g, face in enumerate(s.faces) for r in face for e in _steps(r)})
    rim = set(_steps(s.faces[f][ring]))
    faces, new = set(), {beside.get((b, a)) for a, b in rim}
    while new:
        if None in new or f in new:
            return None
        faces |= new
        new = {beside.get((b, a)) for g in new for r in s.faces[g] for a, b in _steps(r) if (b, a) not in rim} - faces
    at = s.vertices[sorted({i for g in faces for r in s.faces[g] for i in r})]
    if ((h.o - at) @ h.n).max() > max(d for _k, _p, d in blocks) + SAME:
        return None
    return (f, ring, faces) if shapely.covers(h.outline.buffer(SAME), shapely.points(h.flat(at))).all() else None


def _steps(ring) -> list:
    return list(zip(ring, [*ring[1:], ring[0]]))


def cut_holes(solids: dict, holes: list) -> tuple:
    """({name: solid} of the *solids* {name: Solid} that change when *holes* are cut, {name: [the outlines pushed in, as
    (points, hole)]}, [which of the holes there was no wall for])."""
    now, zones, left = dict(solids), {}, []
    once, later, boxes = {}, [], []
    for i, h in enumerate(holes):
        on = tried(h.on_wall, solids)
        if on is None:
            left.append(i)
            continue
        lo, hi = on.box()
        clear = all(np.any((lo > b + SAME) | (hi < a - SAME)) or on.beside(k) for k, a, b in boxes)
        boxes.append((on, lo, hi))
        one = tried(on.alone, solids) if clear else None
        if one is None:
            later.append((i, h))
        else:
            once.setdefault(one[0], []).append((*one[1:], on))
    for name, rows in once.items():
        now[name] = _opened(solids[name], rows)
        zones[name] = [(P, on) for _f, P, on in rows]
    for i, h in later:
        on = tried(h.on_wall, now)
        new = None if on is None else tried(on.cut, now)
        if not new:
            left.append(i)
        for name, (s, fronts) in (new or {}).items():
            now[name] = s
            zones.setdefault(name, []).extend((P, on) for P in fronts)
    return {k: s for k, s in now.items() if s is not solids[k]}, zones, left


def zones_after(s: Solid, filled=(), cut=()) -> list:
    """The cut zones of solid *s* (as it was) without those of the holes *filled*, and with those that were *cut*
    (cut_holes): with them a hole in a roof comes back when the roof is made again (wallcut.recut)."""
    return ([z for z in s.zones or () if not any(h.made(z) for h in filled)]
            + [CutZone(P + h.shift, h.n.copy(), -h.depth, False, "wall") for P, h in cut])


def back_in_place(was: Solid, s: Solid, shift, zones) -> Solid:
    """*s*, made of solid *was* near the origin, in its place in the design, with the softened lines of *was* and with
    *zones* (none, on purpose, when it had some)."""
    if np.any(shift):
        s = Solid(s.vertices + shift, s.faces)
    if was.marks and s.marks is None:
        from .line_erase import followed_marks

        s = s.with_marks(followed_marks(was, s))
    return s.with_zones(zones) if zones or was.zones is not None else s


def _inside_out(s: Solid) -> Solid:
    return Solid(s.vertices, [[ring[::-1] for ring in face] for face in s.faces])


def _opened(s: Solid, rows: list) -> Solid:
    """*s* with all the holes *rows*, [(face, corners, hole)], each :meth:`Hole.alone` in its face, pushed in at once."""
    V, faces, count = [s.vertices], list(s.faces), len(s.vertices)
    for f, P, h in rows:
        V += [P, P - h.depth * h.n]
        k = len(P)
        front = list(range(count, count + k))
        back = [i + k for i in front]
        count += 2 * k
        faces[f] = [*faces[f], front[::-1]]
        faces.append([back])
        faces += [[[a, b, b + k, a + k]] for a, b in zip(front, front[1:] + front[:1])]
    return Solid(np.vstack(V), faces)


# ---------------------------------------------------------------------------------------------- shapes on one plane
def _no_openings(geom):
    return shapely.union_all([Polygon(p.exterior) for p in _polygons(geom, 0.0)])


def _solid_parts(geom) -> list:
    """The polygons of *geom*, without those only a rounding error wide, and without slits in them as narrow as that."""
    return [Polygon(p.exterior, [r for r in p.interiors if not Polygon(r).buffer(-TOUCH).is_empty])
            for p in _polygons(geom, 1e-9) if not p.buffer(-TOUCH).is_empty]


def _minus(a, b) -> list:
    return _solid_parts(shapely.difference(a, b, grid_size=GRID))


def _along(p, line) -> float:
    """How much of the edge of *p* runs along *line*."""
    return p.boundary.intersection(line.buffer(TOUCH)).length if p.distance(line) < TOUCH else 0.0


def _shared_out(p: Polygon, beside: list) -> list:
    """[(face, a part of *p*)] for a new part *p* of a plane that the faces *beside* it, [(face, polygon)], take in: the
    lines between them, that ended at *p*, go on across it."""
    ends = []  # [(where a line ends at p, which way it goes on)]
    for i, (_f, a) in enumerate(beside):
        for _g, b in beside[i + 1:]:
            both = a.buffer(TOUCH).intersection(b.buffer(TOUCH))
            for spot in getattr(p.boundary.intersection(both), "geoms", [p.boundary.intersection(both)]):
                if spot.is_empty:
                    continue
                e = np.array(spot.centroid.coords[0])
                line = both.intersection(Point(e).buffer(0.02))
                xy = shapely.get_coordinates(line)
                far = xy[np.argmax(np.hypot(*(xy - e).T))] if len(xy) else e
                way = e - far
                if np.hypot(*way) > SAME:
                    ends.append((e, way / np.hypot(*way)))
    lines, single = [], []
    while ends:
        e, way = ends.pop()
        k = next((k for k, (g, w) in enumerate(ends) if w @ way < -0.999 and np.hypot(*(g - e)) > SAME
                  and abs(way[0] * (g - e)[1] - way[1] * (g - e)[0]) < SAME), None)
        if k is None:
            single.append((e, way))
        else:
            lines.append(LineString([e, ends.pop(k)[0]]))
    if len(single) == 2 and not lines:  # (a bend that was in the hole can't be known)
        lines, single = [LineString([single[0][0], single[1][0]])], []
    size = p.length
    for e, way in single:  # up to the line it met, or the other side
        across = LineString([e + way * SAME, e + way * size]).intersection(shapely.union_all([p.boundary, *lines]))
        xy = shapely.get_coordinates(across)
        if len(xy):
            lines.append(LineString([e, xy[np.argmin(np.hypot(*(xy - e).T))]]))
    parts = [p]
    if lines:
        long = [scale(x, 1 + 2 * TOUCH / x.length, 1 + 2 * TOUCH / x.length) for x in lines]
        parts = [g for g in polygonize(shapely.union_all([p.boundary, *long], grid_size=GRID))
                 if p.buffer(TOUCH).covers(g)] or [p]
    return [(max(beside, key=lambda row: _along(g, row[1].boundary))[0], g) for g in parts]


# ---------------------------------------------------------------------------------------------- blocks in a solid
def _with_blocks(s: Solid, hole: Hole, blocks: list) -> Solid:
    """*s* with the *blocks* [(polygon on the wall, depth)] of the hole, which is empty, filled."""
    from scipy.spatial import cKDTree

    tree, N = cKDTree(s.vertices), s.normals()
    first = np.array([s.vertices[face[0][0]] for face in s.faces])
    V, faces, more = [s.vertices], {}, []  # {face: its loops now}, [new faces]
    count = len(s.vertices)

    def corners(ring, o, e1, e2):
        nonlocal count
        P = o + np.asarray(ring.coords)[:-1] @ np.array([e1, e2])
        d, near = tree.query(P)
        ids = [int(k) if x < 2e-6 else count + i for i, (x, k) in enumerate(zip(d, near))]
        V.append(P)
        count += len(P)
        return ids

    def loops(p, o, e1, e2, sign):
        p = orient(p, sign)
        return [corners(ring, o, e1, e2) for ring in (p.exterior, *p.interiors)]

    for m, o, e1, e2, plus, minus in _sides_of(hole, blocks):
        turned = 1.0 if np.cross(e1, e2) @ m > 0 else -1.0
        on = np.flatnonzero((np.abs(N @ m) > FLAT) & (np.abs((first - o) @ m) < TOUCH))
        axes = np.column_stack([e1, e2])
        was = {1: {}, -1: {}}
        for f in on:
            rings = [(s.vertices[r] - o) @ axes for r in s.faces[f]]
            p = Polygon(rings[0], rings[1:])
            was[1 if N[f] @ m > 0 else -1][int(f)] = p if p.is_valid else p.buffer(0)
        new = {1: shapely.union_all(plus, grid_size=GRID), -1: shapely.union_all(minus, grid_size=GRID)}
        for way in (1, -1):
            against, mine = new[-way], was[way]
            now = {}
            for f, p in mine.items():
                if not against.is_empty and p.intersects(against):
                    parts = _minus(p, against)
                    if sum(g.area for g in parts) < p.area - 1e-9:
                        now[f] = parts
            add = [] if new[way].is_empty else _minus(new[way], shapely.union_all([*was[-way].values(), against]))
            for g in add:
                beside = [(f, q) for f, p in mine.items() for q in now.get(f, [p]) if _along(g, q.boundary) > SAME]
                if not beside:
                    more.append(loops(g, o, e1, e2, way * turned))
                    continue
                for f, part in _shared_out(g, beside) if len({f for f, _q in beside}) > 1 else [(beside[0][0], g)]:
                    now[f] = _solid_parts(shapely.union_all([*now.get(f, [mine[f]]), part], grid_size=GRID))
            for f, parts in now.items():
                faces[f] = [loops(p, o, e1, e2, way * turned) for p in parts]
    out = []
    for f, face in enumerate(s.faces):
        out += faces.get(f, [face])
    return Solid._cleaned(np.vstack(V), out + more, drop_degenerate=True)._strip_collinear()


def _sides_of(hole: Hole, blocks: list) -> list:
    """[(normal, origin, axis, axis, [polygons that look along the normal], [polygons that look against it])]: the sides
    of the *blocks*, those on one plane together."""
    out = [(hole.n, hole.o, hole.u, hole.v, [p for p, _d in blocks], [])]
    for p, d in blocks:
        row = next((r for r in out[1:] if abs((r[1] - hole.o) @ hole.n + d) < TOUCH), None)
        if row is None:
            out.append(row := (hole.n, hole.o - d * hole.n, hole.u, hole.v, [], []))
        row[5].append(p)
    upright = []
    for p, d in blocks:
        p = orient(p, 1.0)
        for ring in (p.exterior, *p.interiors):
            xy = np.asarray(ring.coords)
            for a, b in zip(xy, xy[1:]):
                way, size = b - a, float(np.hypot(*(b - a)))
                if size < 2 * GRID:
                    continue
                way = way / size
                m = way[1] * hole.u - way[0] * hole.v
                A = hole.o + a[0] * hole.u + a[1] * hole.v
                row = next((r for r in upright if abs(r[0] @ m) > FLAT and abs((A - r[1]) @ r[0]) < TOUCH), None)
                if row is None:
                    upright.append(row := (m, A, way[0] * hole.u + way[1] * hole.v, -hole.n, [], []))
                x0 = float((A - row[1]) @ row[2])
                x1 = x0 + size * (1.0 if m @ row[0] > 0 else -1.0)
                row[4 if m @ row[0] > 0 else 5].append(shapely.box(min(x0, x1), 0.0, max(x0, x1), d))
    return out + upright
