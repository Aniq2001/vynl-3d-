"""What hangs on a wall goes with it when Push/Pull moves the wall (no Qt).

A door or window made by the design sits in a recess of the wall's own faces, its frame a component copy of its own; a
lamp, a balcony or a picture is only on the wall. Pushing the bare face left them all where they were: at the end of a
tunnel when the wall came out, on a block in front of it when it went in.

:func:`hung` finds, once and before anything moves, what hangs on each face of a building. A :class:`Push` is one push
of some of those faces: the building it starts from (``start``), the pushed building put right (:meth:`Push.done`), and
the things moved (:meth:`Push.move`). What pushes the faces in between knows nothing of doors, so what is drawn while
the mouse moves and the change itself are the same.

A recess goes whole: its back moves as far as the wall, and the faces keep their numbers and their paint. Where that
can't be (Ctrl's new sides, an angled push, a window that reaches into the roof, a door over the line between two parts
of a wall), the hole is filled before the push and cut again in the wall where the door is then (wall_hole.py)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from . import opening_fit
from .door_holes import Door, Walls, _doors, _same_parts, _solids as solids_of
from .solid import FaceError, Solid
from .wall_hole import EDGE, FLUSH, LOOKS, SAME, TOUCH, Hole, _along, _no_openings, _shared_out, tried


@dataclass
class Recess:
    """The hole of one door or window in a wall."""
    door: Door  # as deep as its hole is
    on: Hole  # on the wall (near the origin: wall_hole.moved_near)
    deep: float  # from the wall's face to its back, or to the wall's other side
    through: bool  # right through the wall
    walls: bool  # all of it in the walls, none in the roof piece
    back: np.ndarray | None  # its corners behind the wall's face, which can simply move; None: they can't
    crosses: bool  # over a line: some of it is in another part of the wall


@dataclass
class Side:
    """What hangs on one face of a building."""
    n: np.ndarray  # the way the face looks
    near: dict  # the solids of the building, near the origin
    recesses: list = field(default_factory=list)
    pose: dict = field(default_factory=dict)  # Project.item_pose of the things, where they were
    room: dict = field(default_factory=dict)  # {way: reach}

    def reach(self, way=None) -> tuple:
        """(how far in, below 0; how far out) the face can go along *way* (its normal when None): until the hole of a
        door in it would come out on the other side of the wall, or a wall in front would cover it."""
        key = None if way is None else tuple(way)
        if key not in self.room:
            way = self.n if way is None else way
            back = out = np.inf
            for r in self.recesses:
                back = min(back, r.deep if r.through else
                           _clear(r.on, self.near, r.on.o - r.deep * r.on.n, way, -1))
                out = min(out, _clear(r.on, self.near, r.on.o, way, 1))
            self.room[key] = (min(EDGE - back, 0.0), max(out - EDGE, 0.0))
        return self.room[key]

    def is_back(self, ring) -> bool:
        """Is the face with the outline *ring*, which looks the same way, the back of a recess? (It goes along.)"""
        for r in self.recesses:
            P = np.asarray(ring, float) - r.on.shift
            if np.ptp(P @ self.n) < SAME and abs(float((r.on.o - P[0]) @ self.n) - r.deep) < SAME:
                if r.on.outline.buffer(SAME).covers(Polygon(r.on.flat(P))):
                    return True
        return False


@dataclass
class Hung:
    """What hangs on the faces of a building."""
    sides: dict = field(default_factory=dict)  # {(which solid, face): Side}
    filled: dict = field(default_factory=dict)  # {the doors: the building without their holes}

    def on(self, faces) -> list:
        return [self.sides[f] for f in faces if f in self.sides]

    def backs(self, faces) -> set:
        """The faces that are the backs of the recesses in *faces*."""
        return {(name, int(f)) for side in self.on(faces) if side.recesses for name, s in side.near.items()
                for f in np.flatnonzero(s.normals() @ side.n > 0.9999)
                if side.is_back(s.vertices[s.faces[f][0]] + side.recesses[0].on.shift)}


def _unit(way):
    return None if way is None else np.asarray(way, float) / np.linalg.norm(way)


def moves(sides, distance: float, direction=None) -> list:
    """[(Side, the vector it goes by)] when their faces are pushed *distance*, each along its normal or all along
    *direction*."""
    way = _unit(direction)
    return [(s, (s.n if way is None else way) * float(distance)) for s in sides]


def reach(sides, direction=None) -> tuple:
    """Side.reach of all of *sides* together."""
    rows = [s.reach(_unit(direction)) for s in sides]
    return max((r[0] for r in rows), default=-np.inf), min((r[1] for r in rows), default=np.inf)


def limit_words(limit: float, out: bool) -> str:
    return f"Offset limited to {limit:.2f} m " + ("(a wall in front would cover a door or window)" if out else
                                                  "(a door or window needs the wall behind it)")


class Push:
    """Building *b* with the faces that *sides* hang on pushed *distance* (in when negative), along their normals or
    along *direction*; with *copy* (Ctrl) a pull leaves the wall where it was. FaceError when their doors and windows
    can't go that far. The faces themselves are for the caller to push, from ``start``."""

    def __init__(self, b, hung: Hung, sides, distance: float, copy: bool = False, direction=None):
        d = float(distance)
        limit = reach(sides, direction)[int(d > 0)]
        if abs(d) > abs(limit) + 1e-6:
            raise FaceError(limit_words(limit, d > 0))
        self.moves = moves(sides, d, direction)
        self._backs, self._again = [], []
        self._steps = [(b, None)]  # [(the building, how its faces came from those of the one before)]: see put
        for side, v in self.moves:
            for r in side.recesses:
                if direction is None and r.walls and r.through:
                    continue  # the wall is thinner or thicker, and the hole goes through it as before
                if direction is None and r.back is not None and not (d > 0 and (copy or r.crosses)):
                    self._backs.append((r.back, v))
                else:
                    self._again.append((r, v, max(float(v @ side.n), 0.0) if r.through else 0.0))
        if self._again:
            key = tuple(id(r) for r, _v, _more in self._again)
            if key not in hung.filled:
                hung.filled[key] = Walls().without(b, [(r.door, r.door.was) for r, _v, _more in self._again]) or b
            self._steps.append((hung.filled[key], _same_parts))
        if d < 0:  # (in first: the sides of the recess only ever get longer on the way)
            self._shift_backs()
        self.start = self._steps[-1][0]

    def _shift_backs(self) -> None:
        if self._backs:
            self._steps.append((_shifted(self._steps[-1][0], self._backs), _same_numbers))
            self._backs = []

    def done(self, b):
        """*b*, made of ``start`` with the faces pushed, with the holes where the doors and windows are then."""
        self._steps.append((b, _same_numbers))
        self._shift_backs()
        if self._again:
            rows = []
            for r, v, more in self._again:
                m = r.door.was.copy()
                m[:3, 3] += v
                rows.append((replace(r.door, depth=r.door.depth * (r.deep + more) / r.deep), m))
            b = self._steps[-1][0]
            self._steps.append((Walls().cut(b, rows)[0] or b, _same_parts))
        return self._steps[-1][0]

    def put(self, prj, paint: dict | None) -> None:
        """What :meth:`done` made in the place of the building, and the things where they are then (the caller made the
        undo step and rebuilds the project). *paint*: the pictures on the faces of the building when the drag began. It
        goes along step by step: the wall and the back of a recess in it look the same way and are near each other."""
        b0 = self._steps[0][0]
        painted = prj.building_face_textures.get(b0.id) if paint is None else paint
        steps = self._steps if painted else [self._steps[0], (self._steps[-1][0], None)]
        for (was, _how), (b, how) in zip(steps, steps[1:]):
            prj._put_building(was, b, paint, **({} if how is None else how(was, b)))
            paint = None
        for side, v in self.moves:
            a = np.eye(4)
            a[:3, 3] = v
            prj._apply_transform(side.pose, a)


def _same_numbers(was, b) -> dict:
    """For Project._put_building: the faces of the walls are the ones with their numbers in *was*, which new ones
    follow; {} when some are gone (it finds them by where they are then)."""
    if was.solid is None or b.solid is None:
        return {}
    N0, N1 = was.solid.normals(), b.solid.normals()
    same = len(N1) >= len(N0) and np.allclose(N0, N1[:len(N0)], atol=1e-6)
    return {"walls": {f: f for f in range(len(N0))}} if same else {}


def _shifted(b, rows):
    """*b* with the corners *P* of its walls moved by *v*, for all *rows* [(P, v)]."""
    s = b.solid
    P = np.vstack([p for p, _v in rows])
    by = np.vstack([np.tile(v, (len(p), 1)) for p, v in rows])
    far, at = cKDTree(s.vertices).query(P)
    V = np.array(s.vertices, float)
    V[at[far < TOUCH]] += by[far < TOUCH]
    return replace(b, solid=Solid(V, s.faces, s.zones, s.marks))


# ---------------------------------------------------------------------------------------------- found
def hung(prj, b, base=None) -> Hung:
    """What hangs on the faces of building *b*. With *base* (building_pose) it is found once: a typed
    distance starts from there again, when the things have moved already. Locked things stay where they are."""
    key = ("hung", b.id)
    if base is not None and key in base:
        return base[key]
    out = _found(prj, b)
    if base is not None:
        base[key] = out
    return out


def _found(prj, b) -> Hung:
    if not prj.groups and not prj.stickers:
        return Hung()
    walls = Walls()
    shift, near = walls.of(b)
    lo, hi = (np.array([f(s.vertices, axis=0) for s in near.values()]) for f in (np.min, np.max))
    lo, hi = lo.min(axis=0) + shift - FLUSH, hi.max(axis=0) + shift + FLUSH
    out, items = {}, {}

    def side(home) -> Side:
        return out.setdefault(home, Side(near[home[0]].normal(home[1]), near))

    at = np.array([g.matrix[:3, 3] for g in prj.groups], float).reshape(-1, 3)
    close = [g for g, ok in zip(prj.groups, np.all((at >= lo) & (at <= hi), axis=1)) if ok and g.definition]
    doors = {d.gid: d for d in _doors(prj, {g.id for g in close})} if close else {}
    locked = prj.locked_items()
    for g in close:
        if prj._stays(g, *locked):
            continue
        bids, mids = prj.group_items(g.id)
        if b.id in bids:
            continue
        if g.id in doors:
            home, recess = _door_at(doors[g.id], near, shift)
        else:
            n, recess = _looks(prj, g), None
            home = None if n is None else _face_at(near, _middle(prj, g, bids, mids) - shift, n)
        if home is None:
            continue
        if recess is not None:
            side(home).recesses.append(recess)
        held = items.setdefault(home, (set(), set()))
        held[0].update(bids - locked[0])
        held[1].update(mids - locked[1])
    for home, (bids, mids) in items.items():
        side(home).pose = prj.item_pose(bids, mids, holes=False)
    for i, st in enumerate(prj.stickers):
        if st.building_id == b.id:
            home = _face_at(near, np.asarray(st.center, float) - shift, np.asarray(st.normal, float))
            if home is not None:
                pose = side(home).pose
                pose.setdefault("stickers", {})[i] = (np.array(st.center, float), np.array(st.normal, float))
                pose.setdefault("sticker_sizes", {})[i] = (st.width, st.height)
    return Hung(out)


def _looks(prj, g):
    """The way a copy that sticks to a wall or a sloping roof looks there; None for one that doesn't."""
    n = None if prj.definition(g.definition).glue == "none" else opening_fit._out(g)
    return None if n is None or n[2] > 0.95 else n


def _middle(prj, g, bids, mids) -> np.ndarray:
    """The middle of copy *g*, seen on the wall it sticks to."""
    o, n = np.array(g.matrix[:3, 3], float), opening_fit._out(g)
    P = prj._items_points(bids, mids)
    m = (P.min(axis=0) + P.max(axis=0)) / 2 if len(P) else o
    return m - ((m - o) @ n) * n


def _face_at(near: dict, p, n) -> tuple | None:
    """(which solid, face) that the point *p* of a thing that looks the way *n* is on, over its openings too."""
    for name, s in near.items():
        N = s.normals()
        for f in np.flatnonzero(N @ n > 0.99):
            if abs(float((p - s.vertices[s.faces[f][0][0]]) @ N[f])) <= FLUSH:
                poly, o, u, v = s.polygon2d(int(f))
                if Polygon(poly.exterior).buffer(SAME).covers(Point(float((p - o) @ u), float((p - o) @ v))):
                    return name, int(f)
    return None


def _door_at(d: Door, near: dict, shift) -> tuple:
    """((which solid, face) door *d* is on, its Recess or None): (None, None) when it is in no wall of *near*."""
    on = tried(Hole(d.shape, d.depth, d.was, shift).on_wall, near)
    if on is None:
        return None, None
    home = _home(on)
    blocks = tried(on.blocks, near) or []
    room = _through(on, near)
    s, idx, walls = near["walls"], np.zeros(0, int), all(name == "walls" for name, _f, _p in on.wall)
    if walls:
        deep = (on.o - s.vertices) @ on.n
        first = min(room, _clear(on, near, on.o, on.n, -1))
        idx = np.flatnonzero((deep > SAME) & (deep < first - SAME)
                             & shapely.covers(on.outline.buffer(SAME), shapely.points(on.flat(s.vertices))))
    if not blocks and not len(idx):
        return home, None  # nothing behind the frame but the wall
    usual = d.depth * float(np.linalg.norm(d.was[:3, 1]))
    deepest = max([deep for _k, _p, deep in blocks] + ([float(((on.o - s.vertices[idx]) @ on.n).max())]
                                                       if len(idx) else []))
    door = replace(d, depth=d.depth * deepest / usual)  # (one made deeper by hand stays that deep)
    back = s.vertices[idx] + shift if len(idx) and _whole(s, idx, on.n) else None
    crosses = any((name, f) != home for name, f, _p in on.wall)
    return home, Recess(door, on, deepest, bool(np.isfinite(room)), walls, back, crosses)


def _home(on: Hole) -> tuple:
    """(which solid, face) the middle of a hole is on: over a line on the wall, the hole goes with that part."""
    if len(on.wall) == 1:
        return on.wall[0][:2]
    whole = [row[:2] for row in on.wall if _no_openings(row[2]).contains(on.middle)]
    if len(whole) == 1:
        return whole[0]
    parts = _shared_out(on.outline, [(row[:2], row[2]) for row in on.wall])
    return next((home for home, p in parts if p.distance(on.middle) < TOUCH), parts[0][0])


def _whole(s: Solid, idx, n) -> bool:
    """Can the corners *idx* move along *n* with every face staying flat?"""
    mine = set(idx.tolist())
    N = s.normals()
    for f, face in enumerate(s.faces):
        ids = {i for ring in face for i in ring}
        if mine & ids and not ids <= mine and abs(float(N[f] @ n)) > 1e-6:
            return False
    return True


def _through(on: Hole, near: dict) -> float:
    """How thick the wall is where the hole goes right through it; infinite when it has a back."""
    back = next((deep for deep, _name, p in on._behind(near, 1) if p.covers(on.middle)), np.inf)
    return min((deep for deep, _name, p in on._behind(near, -1)
                if deep < back - SAME and _along(on.outline, p.boundary) > EDGE), default=np.inf)


def _clear(on: Hole, near: dict, o, way, sign: int) -> float:
    """How far the outline of the hole, put at *o*, can go along *way* (*sign* 1) or back along it (-1) before it meets
    a face that looks against *way*: a wall in front of it, or the end of the wall behind it."""
    shape, best = on.outline.buffer(-SAME), np.inf
    if shape.is_empty:
        return best
    straight, into = way @ on.n > 1 - 1e-9, float(way @ on.n)
    x0, y0, x1, y1 = shape.bounds
    at = on.flat(np.asarray(o)[None])[0]
    for s in near.values():
        looks = s.normals() @ way < -1e-6
        if straight:
            lo, hi = on._boxes(s)
            looks &= np.all((lo[:, :2] < [x1, y1]) & (hi[:, :2] > [x0, y0]), axis=1)
        for f in np.flatnonzero(looks):
            rings = []
            for ring in s.faces[f]:
                P = s.vertices[ring] - o
                q = P - (P @ on.n)[:, None] / into * way
                rings.append(np.column_stack([q @ on.u, q @ on.v]) + at)
            over = shapely.get_coordinates(shape.intersection(Polygon(rings[0], rings[1:]).buffer(0)))
            if len(over):
                q = o + (over - at) @ np.array([on.u, on.v])
                far = sign * ((s.vertices[s.faces[f][0][0]] - q) @ s.normal(f)) / float(way @ s.normal(f))
                if far.max() > SAME:
                    best = min(best, max(float(far.min()), 0.0))
    return best
