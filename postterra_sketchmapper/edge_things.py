"""What is on a wall goes with it when Move takes an edge or a corner of the building to another place (no Qt).

The walls that meet in an edge turn, and get longer or shorter, when it goes. Only the edge itself was moved: the corners
of a window's recess stayed, and the wall was folded round the window in its old place.

A :class:`Stretch` is one such move. A wall that can stay flat turns as one piece with all that is within it: the recesses
of its doors and windows, a niche, a shape drawn on it. They keep their distance from the end that stays and from the foot
of the wall, and what hangs on it (wall_things.Hung) goes along. The faces keep their numbers and their paint. A wall that
has to fold (one point of it is pulled out) folds as before, round its doors, which stay in their holes."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import MultiPoint, Polygon

from . import edge_moves
from .opening_fit import wall_axes
from .solid import FaceError, Solid, face_axes
from .wall_hole import EDGE, LOOKS, SAME

FOUND = 1e-4  # m: a corner this near a point is the one meant
FLAT = 1e-6  # m: a face whose corners go less than this out of its plane is still in it
STEEP = 0.7  # cosine: a face that looks up or down less than this is a wall, with a foot; the others are roofs, floors
SQUARE = 0.2  # cosine: a hole goes through to a face that looks at least this much its way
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
    """Corners within a face, away from its edges: of a recess, a niche, a drawn shape."""
    corners: set
    mouths: dict  # {face: its corners round the opening there}: two for a hole right through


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
        self._walls = self._turned() if np.any(np.asarray(delta, float)) else {}
        things = {frozenset(w.corners): w for wall in self._walls.values() if wall.turn for w in wall.within}
        for w in things.values():
            self._take(w)
        self._fits(things.values())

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
        moves."""
        s, out = self._s, _Within(set(ring), {})
        faces_at, edge, todo = s.kept("faces_at", lambda: _faces_at(s)), self._ids.union(s.faces[f][0]), list(ring)
        while todo:
            i = todo.pop()
            if i in edge:
                return None
            for g in faces_at[i]:
                if i in s.faces[g][0]:  # a side or the back: all of it is within
                    more = {j for loop in s.faces[g] for j in loop}
                else:
                    more = {j for loop in s.faces[g][1:] if i in loop for j in loop}
                    out.mouths.setdefault(g, set()).update(more)
                todo += more - out.corners
                out.corners |= more
        return out

    def _turn(self, f: int, n: np.ndarray, within: list) -> _Turn:
        """How face *f* goes when it looks the way *n* then. The corners of it that stay are all on one line."""
        s, ring = self._s, self._s.faces[f][0]
        was, now, m = s.vertices[ring], self._to[ring], s.normal(f)
        stay = [i for i in ring if i not in self._ids]
        at = to = s.vertices[min(stay, key=lambda i: s.vertices[i][2])]
        if max(abs(m[2]), abs(n[2])) < STEEP:
            (right0, up0), (right1, up1) = wall_axes(m), wall_axes(n)
            r = np.array([right1, up1, n]).T @ np.array([right0, up0, m])
            if at[2] > was[:, 2].min() + SAME:  # its foot goes: what is on it stays as far from that
                to = at + (((now - at) @ up1).min() - ((was - at) @ up0).min()) * up1
            ids = [i for w in within for i in w.corners]
            if ids:  # the back of a recess goes down when the wall leans back: not through the floor
                high = s.vertices[ids][:, 2] - was[:, 2].min()
                low = _Turn(r, at, to).of(s.vertices[ids])[:, 2] - now[:, 2].min()
                to = to + max(float((np.minimum(high, EDGE) - low).max()), 0.0) / up1[2] * up1
        else:
            r = _least_turn(m, n)
        return _Turn(r, at, to)

    def _way_of(self, f: int) -> _Turn | None:
        """How face *f* goes; None: it stays where it is, or folds."""
        if f in self._walls:
            return self._walls[f].turn
        ways = {id(t): t for t in (self._turns.get(i) for i in self._s.faces[f][0])}
        return next(iter(ways.values())) if len(ways) == 1 else None

    def _take(self, w: _Within) -> None:
        """The corners *w* go with their wall. Where a hole goes right through, those on its other side stay in the plane
        of that."""
        s, f = self._s, self._front(w)
        turn, ids = self._walls[f].turn if f in self._walls else None, sorted(w.corners)
        self._to[ids] = s.vertices[ids] if turn is None else turn.of(s.vertices[ids])
        self._turns.update(dict.fromkeys(ids, turn))
        n = s.normal(f) if turn is None else turn.r @ s.normal(f)
        o = self._to[next(iter(w.mouths[f]))]
        for g in w.mouths.keys() - {f}:
            wall, ring = self._walls.get(g), sorted(w.mouths[g])
            p, m = s.vertices[s.faces[g][0][0]], s.normal(g)
            if wall is not None and wall.turn:
                p, m = wall.turn.of(p), wall.turn.r @ m
            if abs(float(m @ n)) < SQUARE:
                raise FaceError(NO_ROOM)
            q = self._to[ring]
            q = q + (((p - q) @ m) / float(n @ m))[:, None] * n
            side = np.sign((s.vertices[ring[0]] - s.vertices[next(iter(w.mouths[f]))]) @ s.normal(f))
            if ((q - o) @ n * side).min() < EDGE:
                raise FaceError(NO_ROOM)
            self._to[ring] = q
            for i in ring:
                self._turns[i] = None

    def _is_of(self, r, w: _Within) -> int | None:
        """The face with the opening of *w* that wall_things.Recess *r* is made in; None: it is another one's."""
        s = self._s
        for f, ring in w.mouths.items():
            P = s.vertices[sorted(ring)] - r.on.shift
            if (s.normal(f) @ r.on.n > LOOKS and np.abs((P - r.on.o) @ r.on.n).max() < SAME
                    and r.on.outline.buffer(SAME).covers(MultiPoint(r.on.flat(P)))):
                return f
        return None

    def _holds_still(self, w: _Within | None) -> bool:
        """Is it the hole of a door that stays, as a locked one does?"""
        return w is not None and any(self._is_of(r, w) is not None for r in self._hung.still)

    def _front(self, w: _Within) -> int:
        """The face with the opening *w* that its door is on; the first that turns when it has none."""
        rows = [r for side in self._hung.sides.values() for r in side.recesses] if len(w.mouths) > 1 else []
        on = next((f for f in (self._is_of(r, w) for r in rows) if f is not None), None)
        return min(w.mouths, key=lambda f: (not (f in self._walls and self._walls[f].turn), f)) if on is None else on

    def _fits(self, things) -> None:
        """FaceError when something within a wall would come nearer to its edge than a hole may be, or over it."""
        s, V = self._s, self._to
        flat = {f for f, wall in self._walls.items() if wall.flat} | {f for w in things for f in w.mouths}
        for f in sorted(f for f in flat if len(s.faces[f]) > 1):
            turn = self._walls[f].turn if f in self._walls else None
            n = s.normal(f) if turn is None else turn.r @ s.normal(f)
            was, now = _rings(s.vertices, s.faces[f], s.normal(f)), _rings(V, s.faces[f], n)
            if not _whole(now) and _whole(was):
                raise FaceError(TOO_SHORT)
            for a, b in zip(was[1:], now[1:]):
                if now[0].exterior.distance(b) < min(EDGE, was[0].exterior.distance(a)) - FLAT:
                    raise FaceError(TOO_SHORT)

    # ------------------------------------------------------------------ for Project._face_edit
    def moved(self, _s) -> Solid:
        """The solid of ``start`` with the edge moved, and all that goes with it."""
        out = edge_moves.moved_to(self._s, self._to)
        if self._s.zones:  # the shapes cut in the walls that turn (Solid.zones)
            out = out.with_zones([self._zone(z) for z in self._s.zones])
        return out

    def _zone(self, z):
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
        self._b = b
        return b

    def put(self, prj, paint: dict | None) -> None:
        """The building in the project, and the things on its walls where they are then."""
        from .project import _with_solid

        b0, b = self.start, self._b
        painted = prj.building_face_textures.get(b0.id) if paint is None else paint
        if painted and len(b.solid.faces) == len(self._s.faces):  # (none folded: they have their numbers still)
            if b0.solid is None:  # (a plain block: its walls get numbers first)
                prj._put_building(b0, _with_solid(b0, self._s), paint)
                b0, paint = prj.building(b0.id), None
            prj._put_building(b0, b, paint, walls={f: f for f in range(len(b.solid.faces))})
        else:
            prj._put_building(b0, b, paint)
        going = [(side, turn) for side in self._hung.sides.values() if (turn := self._goes(side))]
        for side in self._hung.went:
            if all(side is not other for other, _turn in going):
                prj._apply_transform(side.pose, np.eye(4))
        for side, turn in going:
            prj._apply_transform(side.pose, turn.matrix())
        self._hung.went = [side for side, _turn in going]

    def _goes(self, side) -> _Turn | None:
        """How what hangs on *side* goes; None: it stays."""
        faces = next(faces for (faces, _only), other in self._hung.sides.items() if other is side)
        ways = {id(t): t for t in (self._way_of(f) if name == "walls" else None for name, f in faces)}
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
