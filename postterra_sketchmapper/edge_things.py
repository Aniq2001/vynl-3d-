"""What is on a wall goes with it when Move takes an edge or a corner of the building to another place (no Qt).

The walls that meet in an edge turn, and get longer or shorter, when it goes. Only the edge itself was moved: the corners
of a window's recess stayed, and the wall was folded round the window in its old place.

A :class:`Stretch` is one such move. A wall that can stay flat turns as one piece with all that is within it: the
recesses of its doors and windows, a niche with a window in it, a shape drawn on it. They keep their distance from the
end that stays and from the foot of the wall, and what hangs on it (wall_things.Hung) goes along. The faces keep their
paint. A wall that has to fold (one point of it is pulled out) folds as before, round its doors, which stay in their
holes; so does a roof or a floor round what stands in it, a courtyard or a chimney, which must not lean with it."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from shapely.geometry import Polygon

from . import edge_moves
from .opening_fit import wall_axes
from .solid import FaceError, Solid, face_axes, mark_key
from .wall_hole import EDGE, LOOKS, SAME
from .wall_things import put_steps

FOUND = 1e-4  # m: a corner this near a point is the one meant
FLAT = 1e-6  # m: a face whose corners go less than this out of its plane is still in it
STEEP = 0.7  # cosine: a face that looks up or down less than this is a wall, with a foot; the others are roofs, floors
SQUARE = 0.2  # cosine: a hole goes through to a face that looks at least this much its way
DEEP = 1.0  # m: a hole right through that is deeper than this, and not a door's, is a passage: it stays
TOO_SHORT = "It can't go that far: a door, a window or something else on the wall would not fit on it any more"
NO_ROOM = "It can't go that far: a door or window needs the wall behind it"


@dataclass(eq=False)
class _Turn:
    """How a flat face goes: about *at*, which goes to *to*, by *r* (3x3)."""
    r: np.ndarray
    at: np.ndarray
    to: np.ndarray

    def of(self, P) -> np.ndarray:
        return self.to + (np.asarray(P, float) - self.at) @ self.r.T

    def matrix(self) -> np.ndarray:
        a = np.eye(4)
        a[:3, :3], a[:3, 3] = self.r, self.to - self.r @ self.at
        return a


@dataclass(eq=False)
class _Within:
    """Corners within a face, away from its edges: of a recess, a niche and the window in it, a drawn shape."""
    corners: set
    mouths: dict = field(default_factory=dict)  # {face: the corners there}, the wall's own: two for a hole right through


@dataclass(eq=False)
class _Wall:
    """A face with an edge that moves."""
    flat: bool  # False: it folds
    turn: _Turn | None = None  # None: it stays in its plane
    within: list = field(default_factory=list)


class Stretch:
    """Building *b* with its edge, or its corner (the same point twice), at *points* moved by *delta*, and what is on its
    walls (*hung*). :meth:`moved` is that change to its solid; ``start``, :meth:`done` and :meth:`put` are as in
    wall_things.Push. FaceError when something on a wall can't go there."""

    def __init__(self, b, hung, points, delta):
        from .project import _solid_of

        self.start, self._hung, self._b = b, hung, b
        self._s = s = _solid_of(b)
        self._ids = {_corner_at(s, p) for p in points}
        if None in self._ids:
            raise FaceError("Pick an edge of the building.")
        self._to = s.vertices.copy()
        self._to[sorted(self._ids)] += np.asarray(delta, float)
        self._turns = {}  # {corner within a wall: the _Turn it goes by}
        self._far = set()  # the corners where a hole comes out on the other side of the wall: they are put in its plane
        self._doors = [h for side in hung.sides.values() for h in side.holes]
        self._rims = self._corners_round([*self._doors, *hung.still])
        self._came = []  # the number each face of :meth:`moved` had before
        self._walls = self._turned() if np.any(np.asarray(delta, float)) else {}
        self._things = list({frozenset(w.corners): w for wall in self._walls.values() if wall.turn
                             for w in wall.within}.values())
        for w in self._things:
            self._take(w)
        self._fits()

    # ------------------------------------------------------------------ the walls
    def _turned(self) -> dict:
        """{face: _Wall} of the faces with a corner on their outline that moves."""
        s, V, out = self._s, self._to, {}
        for f, face in enumerate(s.faces):
            if not self._ids.intersection(face[0]):
                continue
            if np.abs((V[face[0]] - s.vertices[face[0][0]]) @ s.normal(f)).max() < FLAT:
                out[f] = _Wall(True)
                continue
            outer = Solid(V, [[face[0]]])
            within = [self._within(f, ring) for ring in face[1:]]
            out[f] = _Wall(False)
            if within and abs(s.normal(f)[2]) >= STEEP:
                continue
            if outer._planar(0) and None not in within and not any(map(self._holds_still, within)):
                out[f] = _Wall(True, self._turn(f, outer.normal(0), within), within)
        folds = True
        while folds:  # a hole right through that comes out in a wall that folds: this one can't turn with it either
            folds = [f for f, wall in out.items() if wall.turn and any(
                g in out and not out[g].flat for w in wall.within for g in w.mouths)]
            for f in folds:
                out[f] = _Wall(False)
        return out

    def _within(self, f: int, ring) -> _Within | None:
        """What the opening *ring* in face *f* leads to; None when that reaches the edge of the face, or the edge that
        moves, or goes on into the house: through an inner wall, or as a passage."""
        s, out, openings = self._s, _Within(set(ring)), {}
        faces_at, edge, todo = s.kept("faces_at", lambda: _faces_at(s)), self._ids.union(s.faces[f][0]), list(ring)
        while todo:
            i = todo.pop()
            if i in edge:
                return None
            for g in faces_at[i]:
                if i in s.faces[g][0]:  # a side or the back: all of it is within
                    more = {j for loop in s.faces[g] for j in loop}
                else:
                    loops = [loop for loop in s.faces[g][1:] if i in loop]
                    more = {j for loop in loops for j in loop}
                    openings.setdefault(g, set()).update(more)
                todo += more - out.corners
                out.corners |= more
        # (the back of a niche has the window in it, and goes too)
        out.mouths = {g: its for g, its in openings.items() if not out.corners.issuperset(s.faces[g][0])}
        o, n = s.vertices[ring[0]], s.normal(f)
        for g, its in out.mouths.items():
            if abs(float(s.normal(g) @ n)) < SQUARE:
                return None
            if np.abs((s.vertices[sorted(its)] - o) @ n).max() > DEEP and not any(
                    abs(float(h.n @ n)) > SQUARE and not out.corners.isdisjoint(self._rims[id(h)])
                    for h in (*self._doors, *self._hung.still)):  # (a wall gets this thick when one side of it goes)
                return None
        return out

    def _turn(self, f: int, n: np.ndarray, within: list) -> _Turn:
        """How face *f* goes when it looks the way *n* then. The corners of it that stay are all on one line."""
        s, ring = self._s, self._s.faces[f][0]
        was, now, m = s.vertices[ring], self._to[ring], s.normal(f)
        stay = [i for i in ring if i not in self._ids]
        at = to = s.vertices[min(stay, key=lambda i: s.vertices[i][2])]
        if abs(m[2]) < STEEP:  # a wall (however much it leans then)
            (right0, up0), axes = wall_axes(m), wall_axes(n)
            r = _least_turn(m, n) if axes is None else np.array([*axes, n]).T @ np.array([right0, up0, m])
            up1 = r @ up0
            if at[2] > was[:, 2].min() + SAME:  # its foot goes: what is on it stays as far from that
                to = at + (((now - at) @ up1).min() - ((was - at) @ up0).min()) * up1
            ids = [i for w in within for i in w.corners]
            if ids:  # the back of a recess goes down when the wall leans back: not through the floor
                high = s.vertices[ids][:, 2] - was[:, 2].min()
                low = _Turn(r, at, to).of(s.vertices[ids])[:, 2] - now[:, 2].min()
                to = to + max(float((np.minimum(high, EDGE) - low).max()), 0.0) / max(up1[2], FLAT) * up1
        else:
            r = _least_turn(m, n)
        return _Turn(r, at, to)

    def _way_of(self, f: int) -> _Turn | None:
        """How face *f* goes; None: it stays where it is, or folds."""
        if f in self._walls:
            return self._walls[f].turn
        return _one(self._turns.get(i) for i in self._s.faces[f][0] if i not in self._far)

    def _take(self, w: _Within) -> None:
        """The corners *w* go with their wall. Where a hole goes right through, those on its other side stay in the plane
        of that, or go as that does when another door looks out there; what is on its sides halfway (the hole of a round
        window far from 0,0 has such corners) stays halfway."""
        s, V, (f, own) = self._s, self._s.vertices, self._front(w)
        turn, ids = self._walls[f].turn if f in self._walls else None, sorted(w.corners)
        self._to[ids] = V[ids] if turn is None else turn.of(V[ids])
        self._turns.update(dict.fromkeys(ids, turn))
        m, o = s.normal(f), V[next(iter(w.mouths[f]))]
        n, sides = m if turn is None else turn.r @ m, self._between(w, f) if len(w.mouths) > 1 else []
        for g in w.mouths.keys() - {f}:
            ring, way = sorted(w.mouths[g]), self._walls[g].turn if g in self._walls else None
            P, p0, m0 = V[ring + sides], V[s.faces[g][0][0]], s.normal(g)
            front = P + ((o - P) @ m)[:, None] * m  # as seen square to the wall: on this side of it, and on the other
            deep = ((front - p0) @ m0) / float(m @ m0)
            back = front - deep[:, None] * m
            share = ((front - P) @ m) / deep
            front = front if turn is None else turn.of(front)
            if g in own:
                back = back if way is None else way.of(back)
            else:
                p1, m1 = (p0, m0) if way is None else (way.of(p0), way.r @ m0)
                if abs(float(m1 @ n)) < SQUARE:
                    raise FaceError(NO_ROOM)
                back = front + (((p1 - front) @ m1) / float(n @ m1))[:, None] * n
            if ((front - back) @ n * np.sign(deep))[:len(ring)].min() < EDGE:
                raise FaceError(NO_ROOM)
            self._to[ring + sides] = front + share[:, None] * (back - front)
            if g in own:
                self._to[ring] = V[ring] if way is None else way.of(V[ring])
                self._turns.update(dict.fromkeys(ring, way))
            self._far.update(sides if g in own else ring + sides)
            sides = []

    def _between(self, w: _Within, f: int) -> list:
        """The corners *w* at no mouth of the hole that are only on the sides of it, seen from its mouth in face *f*, or
        in the plane of another: not those on the back of a recess in it."""
        s, faces_at = self._s, self._s.kept("faces_at", lambda: _faces_at(self._s))
        side = np.abs(s.normals() @ s.normal(f)) < SQUARE
        rest = sorted(w.corners.difference(*w.mouths.values()))
        ends = np.array([np.abs((s.vertices[rest] - s.vertices[s.faces[g][0][0]]) @ s.normal(g)) < SAME
                         for g in w.mouths if g != f])
        return [i for i, end in zip(rest, ends.any(axis=0)) if end or all(side[g] for g in faces_at[i])]

    def _corners_round(self, holes) -> dict:
        """{id of a wall_hole.Hole: the corners of the building round it}: of the whole opening that it is in when that
        is bigger all round; none when the wall has no hole there."""
        if not holes:
            return {}
        from scipy.spatial import cKDTree  # (not at the start of the program: it is slow to load)

        s, out = self._s, {}
        tree = cKDTree(s.vertices)
        for h in holes:
            its = {i for near in tree.query_ball_point(h.points + h.shift, SAME) for i in near}
            for f in np.flatnonzero(s.normals() @ h.n > LOOKS) if not its else ():
                for ring in s.faces[f][1:]:
                    P = s.vertices[ring] - h.shift
                    if np.abs((P - h.o) @ h.n).max() < SAME and Polygon(h.flat(P)).buffer(0).covers(h.middle):
                        its.update(ring)
            out[id(h)] = its
        return out

    def _holds_still(self, w: _Within | None) -> bool:
        """Is the hole of a door that stays, as a locked one does, in it?"""
        return w is not None and not all(w.corners.isdisjoint(self._rims[id(h)]) for h in self._hung.still)

    def _front(self, w: _Within) -> tuple:
        """(the face with a mouth of *w* that it goes with, the faces that a door in it looks out of): one of those, and
        one that turns, if there is."""
        own = set()
        if len(w.mouths) > 1:
            own = {max(w.mouths, key=lambda f: float(self._s.normal(f) @ h.n)) for h in self._doors
                   if not w.corners.isdisjoint(self._rims[id(h)])}
        return min(own or w.mouths, key=lambda f: (not (f in self._walls and self._walls[f].turn), f)), own

    def _fits(self) -> None:
        """FaceError when something within a wall would come nearer to its edge than a hole may be, or over it. In a
        floor or a flat roof it is a room or a courtyard, with walls of its own: that may be any distance from it."""
        s, V = self._s, self._to
        flat = {f for f, wall in self._walls.items() if wall.flat} | {f for w in self._things for f in w.mouths}
        for f in sorted(f for f in flat if len(s.faces[f]) > 1):
            turn = self._walls[f].turn if f in self._walls else None
            n = s.normal(f) if turn is None else turn.r @ s.normal(f)
            was, now = _rings(s.vertices, s.faces[f], s.normal(f)), _rings(V, s.faces[f], n)
            level = abs(s.normal(f)[2]) >= STEEP
            if not _whole(now) and _whole(was):
                raise FaceError(edge_moves.INTO_ITSELF if level else TOO_SHORT)
            for a, b in () if level else zip(was[1:], now[1:]):
                if now[0].exterior.distance(b) < min(EDGE, was[0].exterior.distance(a)) - FLAT:
                    raise FaceError(TOO_SHORT)

    # ------------------------------------------------------------------ for Project._face_edit
    def moved(self, _s) -> Solid:
        """The solid of ``start`` with the edge moved, and all that goes with it."""
        out = edge_moves.moved_to(self._s, self._to, self._came, self._pieces())
        if self._s.marks:
            out = out.with_marks(self._marks(out))
        if self._s.zones:  # the shapes cut in the walls that turn (Solid.zones)
            out = out.with_zones([self._zone(z) for z in self._s.zones])
        return out

    def _pieces(self) -> np.ndarray:
        """A number for each corner, the same for those that go by the same _Turn; -1: on its own, or it stays."""
        out, numbers = np.full(len(self._to), -1), {}
        for i, turn in self._turns.items():
            if turn is not None and i not in self._far:
                out[i] = numbers.setdefault(id(turn), len(numbers))
        return out

    def _marks(self, out: Solid) -> dict:
        """The hidden and softened lines on *out*: each goes with its two corners."""
        s, V = self._s, self._to
        have = {mark_key(out.vertices[i], out.vertices[j]) for i, j in out.edges()}
        marks = dict(out.carried_marks(s.marks) or {})
        for i, j in s.edges():
            kind, key = s.marks.get(mark_key(s.vertices[i], s.vertices[j])), mark_key(V[i], V[j])
            if kind is not None and key in have:
                marks[key] = kind
        return marks

    def _zone(self, z):
        ids = [_corner_at(self._s, p) for p in z.outline]
        w = None if None in ids else next((w for w in self._things if w.corners.issuperset(ids)), None)
        if w is not None:
            P = self._to[ids]
            n = Solid(P, [[list(range(len(P)))]]).normal(0)
            far = [i for ring in w.mouths.values() if not ring.issuperset(ids) for i in ring]
            deep = np.copysign(np.abs((self._to[far] - P[0]) @ n).max(), z.depth) if z.through and far else z.depth
            return replace(z, outline=P, normal=n, depth=float(deep))
        for f, wall in self._walls.items():
            if wall.turn and self._s.normal(f) @ z.normal > LOOKS:
                o = self._s.vertices[self._s.faces[f][0][0]]
                if np.abs((z.outline - o) @ z.normal).max() < SAME:
                    mine, its = _rings(self._s.vertices - o, self._s.faces[f][:1], z.normal)[0], _flat(
                        z.outline - o, z.normal)
                    if mine.buffer(SAME).covers(Polygon(its)):
                        return z.transformed(wall.turn.matrix())
        return z

    def done(self, b):
        self._b, was, now = b, self._s.vertices.copy(), self._to.copy()
        b.solid.kept("moved", lambda: (was, now))  # for the dimensions on it (dims_follow.py)
        return b

    def put(self, prj, paint: dict | None) -> None:
        """The building in the project, and the things on its walls where they are then."""
        from .project import _with_solid

        b0, steps = self.start, []
        if b0.solid is None:  # (a plain block: its walls get numbers first)
            steps.append((_with_solid(b0, self._s), None))
        put_steps(prj, [(b0, None), *steps, (self._b, self._how)], paint)
        going = [(side, turn) for side in self._hung.sides.values() if (turn := self._goes(side))]
        for side in self._hung.went:
            if all(side is not other for other, _turn in going):
                prj._apply_transform(side.pose, np.eye(4))
        for side, turn in going:
            prj._apply_transform(side.pose, turn.matrix())
        self._hung.went = [side for side, _turn in going]

    def _how(self, _was, b) -> dict:
        """For Project._put_building: which face each one was. (Those of a wall that folded all were that wall.)"""
        return {"walls": dict(enumerate(self._came))} if len(self._came) == len(b.solid.faces) else {}

    def _goes(self, side) -> _Turn | None:
        """How what hangs on *side* goes; None: it stays. Doors go with their holes."""
        rims = [i for h in side.holes for i in self._rims[id(h)]]
        if rims:
            return _one(self._turns.get(i) for i in rims)
        faces = next(faces for (faces, _only), other in self._hung.sides.items() if other is side)
        return _one(self._way_of(f) if name == "walls" else None for name, f in faces)


def _one(ways):
    """The one way of all *ways* (_Turn or None); None when they differ."""
    ways = {id(t): t for t in ways}
    return next(iter(ways.values())) if len(ways) == 1 else None


def _corner_at(s: Solid, p) -> int | None:
    d = np.linalg.norm(s.vertices - np.asarray(p, float), axis=1)
    k = int(np.argmin(d))
    return None if d[k] > FOUND else k


def has_corners(s: Solid, points) -> bool:
    return all(_corner_at(s, p) is not None for p in points)


def _faces_at(s: Solid) -> list:
    """[the faces that have the corner] for each corner."""
    out = [set() for _ in s.vertices]
    for f, face in enumerate(s.faces):
        for loop in face:
            for i in loop:
                out[i].add(f)
    return out


def _flat(P, n) -> np.ndarray:
    return np.asarray(P, float) @ np.array(face_axes(n)).T


def _rings(V, face, n) -> list:
    """The outline of a face and its openings, seen square to it."""
    o = V[face[0][0]]
    return [Polygon(_flat(V[ring] - o, n)) for ring in face]


def _whole(rings) -> bool:
    """Are the openings within the outline, and apart from each other?"""
    return bool(Polygon(rings[0].exterior, [r.exterior for r in rings[1:]]).is_valid)


def _least_turn(m, n) -> np.ndarray:
    """The smallest turn that takes the way *m* to the way *n* (3x3)."""
    axis, c = np.cross(m, n), float(m @ n)
    if 1.0 + c < 1e-9:  # right round: the shape would be inside out
        raise FaceError(edge_moves.INTO_ITSELF)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + c)
