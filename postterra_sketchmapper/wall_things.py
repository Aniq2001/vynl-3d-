"""What hangs on a wall goes with it when Push/Pull moves the wall (no Qt).

A door or window made by the design sits in a recess of the wall's own faces, its frame a component copy of its own; a
lamp, a balcony or a picture is only on the wall. Pushing the bare face left them all where they were: at the end of a
tunnel when the wall came out, on a block in front of it when it went in.

:func:`hung` finds, once and before anything moves, what hangs on each face of a building. A :class:`Push` is one push
of some of those faces: the building it starts from (``start``), the pushed building put right (:meth:`Push.done`), and
that one put in the project, with the things moved (:meth:`Push.put`). What pushes the faces in between knows nothing of
doors, so what is drawn while the mouse moves and the change itself are the same.

A recess goes whole: its back moves as far as the wall, and the faces keep their numbers and their paint. Where that
can't be (Ctrl's new sides, an angled push, a window that reaches into the roof, a door over the line between two parts
of a wall), the hole is filled before the push and cut again in the wall where the door is then (wall_hole.py).

A narrow band drawn round a door is its surround: pulled out of the wall it leaves the door, and then the two go with
the wall."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from shapely.geometry import Point, Polygon, box

from . import opening_fit, room_ops
from .door_holes import Door, Walls, _doors, _same_parts
from .solid import FaceError, Solid, face_axes
from .wall_hole import EDGE, FLUSH, LOOKS, SAME, TOUCH, Hole, _along, _no_openings, _shared_out, tried

UNDER = -0.3  # cosine: what looks down more than this is the underside of a roof (steep to 72 degrees), not a wall
BAND = 0.35  # m: a band no wider than this round a door is a surround, not a part of the wall
SQUARE = 1e-4  # cosine: the side of a recess is square to the wall (a file has corners to 1e-6 m, a recess is not deep)


@dataclass
class Recess:
    """The hole of one door or window in a wall."""
    door: Door | None  # as deep as its hole is; None: it is in a surround, which can only move with it
    on: Hole  # on the wall (near the origin: wall_hole.moved_near)
    deep: float  # from the wall's face to its back, or to the wall's other side
    through: bool  # right through the wall
    walls: bool  # all of it in the walls, none in the roof piece
    back: np.ndarray | None  # its corners behind the wall's face, which can simply move; None: they can't
    crosses: bool  # over a line: some of it is in another part of the wall
    front: float = 0.0  # how far its surround stands out of the wall


@dataclass(eq=False)
class Side:
    """What hangs on one face of a building."""
    n: np.ndarray  # the way the face looks
    moves_only: bool  # doors in a surround: not for Ctrl's new sides or an angled push
    solid: str  # the one that the face is of: "walls" or "roof"
    near: dict  # the solids of the building, near the origin
    recesses: list = field(default_factory=list)
    holes: list = field(default_factory=list)  # [Hole] of all its doors and windows, also of one without a Recess
    pose: dict = field(default_factory=dict)  # Project.item_pose of the things, where they were
    room: dict = field(default_factory=dict)  # {way: reach, ("eaves", which recess): to_eaves}

    def reach(self, way=None) -> tuple:
        """(how far in, below 0; how far out; [(from, to)]) the face can go along *way* (its normal when None): until
        the hole of a door in it would come out on the other side of the wall, or a wall in front would cover it, and
        not to where an overhang (eaves), that it can come out of again, would. (An angled push moves that face alone,
        into or out of the roof on the wall.)"""
        key = None if way is None else tuple(way)
        if key not in self.room:
            near = self.near if way is None else {self.solid: self.near[self.solid]}
            way = self.n if way is None else way
            back, out, eaves = np.inf, np.inf, []
            for r in self.recesses:
                back = min(back, r.deep if r.through else _clear(r.on, near, r.on.o - r.deep * r.on.n, way, -1))
                stop, a, b = _ahead(r.on, near, r.on.o + r.front * r.on.n, way)
                if r.door is None:  # (what is in a surround can only move, not be cut anew)
                    stop = min(stop, a)
                elif a < stop:
                    eaves.append((max(a - EDGE, 0.0), b - SAME if b < stop else np.inf))
                out = min(out, stop)
            self.room[key] = (min(EDGE - back, 0.0), max(out - EDGE, 0.0), eaves)
        return self.room[key]

    def to_eaves(self, r: Recess) -> float:
        """How far recess *r* can go out with the wall before that goes through the eaves, when they are one shape."""
        key = ("eaves", id(r))
        if key not in self.room:
            self.room[key] = max(_clear(r.on, self.near, r.on.o, r.on.n, 1) - EDGE, 0.0)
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
    sides: dict = field(default_factory=dict)  # {({(which solid, face)}: all to be pushed, moves_only): Side}
    filled: dict = field(default_factory=dict)  # {the doors: the building without their holes}
    went: list = field(default_factory=list)  # the sides whose things the last push from here took along
    still: list = field(default_factory=list)  # the holes of doors that stay where they are: locked ones

    def on(self, faces) -> list:
        """The sides that go when *faces* are pushed."""
        faces = set(faces)
        return [side for (needs, _only), side in self.sides.items() if needs <= faces]

    def backs(self, faces) -> set:
        """The faces that are the backs of the recesses in *faces*."""
        return {(name, int(f)) for side in self.on(faces) if side.recesses for name, s in side.near.items()
                for f in np.flatnonzero(s.normals() @ side.n > 0.9999)
                if side.is_back(s.vertices[s.faces[f][0]] + side.recesses[0].on.shift)}


def _unit(way):
    return None if way is None else np.asarray(way, float) / np.linalg.norm(way)


def moves(sides, distance: float, copy: bool = False, direction=None) -> list:
    """[(Side, the vector it goes by)] when their faces are pushed *distance*, each along its normal or all along
    *direction*; *copy*: as in Push."""
    way = _unit(direction)
    anew = way is not None or (copy and distance > 0)
    return [(s, (s.n if way is None else way) * float(distance)) for s in sides if not (anew and s.moves_only)]


def stop(sides, distance: float, direction=None, copy: bool = False) -> tuple:
    """(how much of *distance* the faces that *sides* hang on can go with their doors and windows; None, or what to say
    when that is less)."""
    d = float(distance)
    rooms = [s.reach(_unit(direction)) for s, _v in moves(sides, d, copy, direction)]
    if d <= 0:
        can = max([d, *(back for back, _out, _eaves in rooms)])
        why = "a door or window needs the wall behind it"
    else:
        out = min((out for _back, out, _eaves in rooms), default=np.inf)
        can, past, why = min(d, out), d, "a wall in front would cover a door or window"
        gaps = sorted(row for *_room, eaves in rooms for row in eaves)
        for a, b in reversed(gaps):
            if a + 1e-6 < can < b - 1e-6:
                can, why = a, "the overhang there would cover a door or window"
        for a, b in gaps:
            past = b if a + 1e-6 < past < b - 1e-6 else past
        if can < d < past <= out:
            why += f"; it can go on from {np.ceil(past * 100 - 1e-6) / 100:.2f} m"
    return can, None if abs(d - can) <= 1e-6 else f"Offset limited to {can:.2f} m ({why})"


class Push:
    """Building *b* with the faces that *sides* hang on pushed *distance* (in when negative), along their normals or
    along *direction*; with *copy* (Ctrl) a pull leaves the wall where it was. FaceError when their doors and windows
    can't go that far. The faces themselves are for the caller to push, from ``start``."""

    def __init__(self, b, hung: Hung, sides, distance: float, copy: bool = False, direction=None):
        d = float(distance)
        words = stop(sides, d, direction, copy)[1]
        if words:
            raise FaceError(words)
        self.moves = moves(sides, d, copy, direction)
        self._hung, self._backs, self._again = hung, [], []
        self._steps = [(b, None)]  # [(the building, how its faces came from those of the one before)]: see put
        for side, v in self.moves:
            for r in side.recesses:
                past = d > 0 and r.door is not None and d > side.to_eaves(r)  # (what is left of those fills the hole)
                if direction is None and r.walls and r.through and not past:
                    continue  # the wall is thinner or thicker, and the hole goes through it as before
                if direction is None and r.back is not None and not (d > 0 and (copy or r.crosses or past)):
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
        put_steps(prj, self._steps, paint)
        going = [side for side, _v in self.moves]  # (the others that went with the push before stand where they were)
        for side, v in [(side, 0.0) for side in self._hung.went if side not in going] + self.moves:
            a = np.eye(4)
            a[:3, 3] = v
            prj._apply_transform(side.pose, a)
        self._hung.went = going


def put_steps(prj, steps, paint: dict | None) -> None:
    """The last building of *steps* [(the building, how its faces came from those of the one before)] in the place of
    the first; its paint goes along step by step."""
    b0 = steps[0][0]
    painted = prj.building_face_textures.get(b0.id) if paint is None else paint
    steps = steps if painted else [steps[0], (steps[-1][0], None)]
    for (was, _how), (b, how) in zip(steps, steps[1:]):
        prj._put_building(was, b, paint, **({} if how is None else how(was, b)))
        paint = None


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
    from scipy.spatial import cKDTree  # (not at the start of the program: it is slow to load)

    s = b.solid
    P = np.vstack([p for p, _v in rows])
    by = np.vstack([np.tile(v, (len(p), 1)) for p, v in rows])
    far, at = cKDTree(s.vertices).query(P)
    V = np.array(s.vertices, float)
    V[at[far < TOUCH]] += by[far < TOUCH]
    return replace(b, solid=Solid(V, s.faces, s.zones, s.marks))


# ---------------------------------------------------------------------------------------------- found
def hung(prj, b, base=None) -> Hung:
    """What hangs on the faces of building *b*. With *base* (building_pose) it is found once: a typed distance starts
    from there again, when the things have moved already. Locked things stay where they are."""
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
    lo, hi = lo.min(axis=0) + shift - opening_fit.IN_WALL, hi.max(axis=0) + shift + opening_fit.IN_WALL
    out, items, found, parts, loose, other, still = {}, {}, [], [], [], {}, []

    def side(home) -> Side:
        name, f = min(home[0])  # (a surround and the wall round it look the same way)
        return out.setdefault(home, Side(near[name].normal(f), home[1], name, near))

    def take(home, recess, hole, bids, mids):
        if recess is not None:
            side(home).recesses.append(recess)
        if hole is not None:
            side(home).holes.append(hole)
        held = items.setdefault(home, (set(), set()))
        held[0].update(bids - locked[0])
        held[1].update(mids - locked[1])

    at = np.array([g.matrix[:3, 3] for g in prj.groups], float).reshape(-1, 3)
    close = [g for g, ok in zip(prj.groups, np.all((at >= lo) & (at <= hi), axis=1)) if ok and g.definition]
    doors = {d.gid: d for d in _doors(prj, {g.id for g in close})} if close else {}
    locked = prj.locked_items()
    for g in close:
        if prj._stays(g, *locked):
            still += [_door_at(doors[g.id], near, shift)[2]] if g.id in doors else []
            continue
        bids, mids = prj.group_items(g.id)
        if b.id in bids:
            continue
        if g.id in doors:
            home, recess, hole = _door_at(doors[g.id], near, shift)
            if recess is None and (room_ops.stands_in_a_room(prj, g) or _is_anothers(prj, walls, b, doors[g.id])):
                continue  # its hole is in the wall of a room or a block that stands by this one
        else:
            n, recess, hole = _looks(prj, g), None, None
            p = None if n is None else _middle(prj, g, bids, mids) - shift
            home = None if n is None else _on(_face_at(near, p, n))
            if home is None and n is not None and _face_at(near, p, n, _floors) is None:
                loose.append((g, n, bids, mids))
        if home is not None:
            if g.parent not in other:
                other[g.parent] = _in_another(prj, g, b.id)
            row = home, recess, hole, bids, mids, other[g.parent]
            (found if other[g.parent] is None else parts).append(row)
        else:
            still.append(hole)
    for *row, _whole in found:
        take(*row)
    if loose:  # what goes with the building because it sits on it goes with the face it sits on
        here = opening_fit.on_buildings(prj, {b.id})
        for g, n, bids, mids in loose:
            if mids and mids <= here:
                home = _on(_sits_on(near, g.matrix[:3, 3] - shift, n, prj._items_points(bids, mids) - shift))
                if home is not None:
                    take(home, None, None, set(), mids)
    for home, recess, _hole, _bids, mids, a in parts:  # a component with a door in another wall too can't go with this one
        if recess is not None:
            for held in [held for key, held in items.items() if not home[0] <= key[0]]:
                if mids - locked[1] <= held[1]:
                    held[0].difference_update(prj.group_items(a)[0])
                    held[1].difference_update(prj.group_items(a)[1])
    along = {i for _bids, mids in items.values() for i in mids}
    for home, recess, hole, bids, mids, _whole in parts:
        if mids - locked[1] <= along:  # the component it is a part of goes, and its hole must too
            take(home, recess, hole, bids, mids)
        else:
            still.append(hole)
    for home, (bids, mids) in items.items():
        side(home).pose = prj.item_pose(bids, mids, holes=False)
    for i, st in enumerate(prj.stickers):
        if st.building_id == b.id:
            home = _on(_face_at(near, np.asarray(st.center, float) - shift, np.asarray(st.normal, float),
                                lambda N, n: np.flatnonzero(N @ n > 0.99)))
            if home is not None:
                pose = side(home).pose
                pose.setdefault("stickers", {})[i] = (np.array(st.center, float), np.array(st.normal, float))
                pose.setdefault("sticker_sizes", {})[i] = (st.width, st.height)
    return Hung(out, still=[hole for hole in still if hole is not None])


def _is_anothers(prj, walls: Walls, b, d: Door) -> bool:
    """Is the hole of door *d* in another building, whose wall is in line with one of *b*?"""
    x, y, z = d.was[:3, 3]
    for o in prj.buildings:
        x0, y0, x1, y1 = o.polygon.bounds
        if o.id != b.id and x0 - 1 < x < x1 + 1 and y0 - 1 < y < y1 + 1 and z > o.base_z - 1 and walls.blocks(
                o, d, d.was):
            return True
    return False


def _in_another(prj, g, bid) -> int | None:
    """The biggest component without the building *bid* that copy *g* is a part of. It goes as a whole or stays, as when
    the building is moved (opening_fit._Things)."""
    out, a = None, prj.group(g.parent)
    while a is not None:
        if a.definition and bid not in prj.group_items(a.id)[0]:
            out = a.id
        a = prj.group(a.parent)
    return out


def _looks(prj, g):
    """The way a copy that sticks to a wall or a sloping roof looks there; None for one that doesn't."""
    return None if prj.definition(g.definition).glue == "none" else opening_fit._out(g)


def _middle(prj, g, bids, mids) -> np.ndarray:
    """The middle of copy *g*, seen on the wall it sticks to."""
    o, n = np.array(g.matrix[:3, 3], float), opening_fit._out(g)
    P = prj._items_points(bids, mids)
    m = (P.min(axis=0) + P.max(axis=0)) / 2 if len(P) else o
    return m - ((m - o) @ n) * n


def _seats(N, n) -> np.ndarray:
    """Which of the faces with the normals *N* a thing that looks the way *n* can sit on: on a slope that is nearly flat
    it stands upright, and what stands on a level floor stays there (as opening_fit._Things._seats has it)."""
    flat = (N[:, 2] > opening_fit.FLAT) & (n[2] > opening_fit.FLAT)
    return np.flatnonzero(((N @ n > 0.99) | flat) & (N[:, 2] <= opening_fit.LEVEL))


def _floors(N, n) -> np.ndarray:
    """Which of them are level, for a thing that stands upright."""
    return np.flatnonzero((N[:, 2] > opening_fit.LEVEL) & (n[2] > opening_fit.FLAT))


def _face_at(near: dict, p, n, seats=_seats) -> tuple | None:
    """(which solid, face) that the point *p* of a thing that looks the way *n* is on, over its openings too."""
    for name, s in near.items():
        N = s.normals()
        for f in seats(N, n):
            if abs(float((p - s.vertices[s.faces[f][0][0]]) @ N[f])) <= FLUSH:
                poly, o, u, v = s.polygon2d(int(f))
                if Polygon(poly.exterior).buffer(SAME).covers(Point(float((p - o) @ u), float((p - o) @ v))):
                    return name, int(f)
    return None


def _sits_on(near: dict, p, n, body) -> tuple | None:
    """(which solid, face) that a thing at *p* that looks the way *n* sits on when its middle is on none, at the top of
    a wall or over its corner: the nearest that some of its *body* is in front of, and then the one with most of it."""
    axes = np.array(face_axes(n)).T
    flat = np.vstack([body - p, np.zeros(3)]) @ axes
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    spot, rows = box(*lo, *hi), []
    for name, s in near.items():
        N = s.normals()
        for f in _seats(N, n):
            ring = s.vertices[s.faces[f][0]] - p
            off, q = abs(float(ring[0] @ N[f])), ring @ axes
            if off <= opening_fit.IN_WALL and np.all((q.min(axis=0) < hi) & (q.max(axis=0) > lo)):
                rows.append((off, Polygon(q).buffer(0).intersection(spot).area, name, int(f)))
    rows = [r for r in rows if r[1] > 0.02 * spot.area]
    if not rows:
        return None
    least = min(r[0] for r in rows) + opening_fit.ON_WALL
    return max((r for r in rows if r[0] <= least), key=lambda r: r[1])[2:]


def _on(*faces, moves_only: bool = False) -> tuple | None:
    """The key in Hung.sides of what goes when all of *faces* are pushed; None when a face is None."""
    return None if None in faces else (frozenset(faces), moves_only)


def _door_at(d: Door, near: dict, shift) -> tuple:
    """(the key in Hung.sides of what door *d* is on, or None when it is in no wall; its Recess or None; its Hole)."""
    hole = Hole(d.shape, d.depth, d.was, shift)
    on = tried(hole.on_wall, near)
    if on is None:
        return *(tried(_in_a_surround, hole, near) or (None, None)), hole
    face = _home(on)
    band = _band(on, face, near)
    home = _on(face) if band is None else _on(face, band)
    blocks = tried(on.blocks, near) or []
    room = _through(on, near)
    s, idx, walls = near["walls"], np.zeros(0, int), all(name == "walls" for name, _f, _p in on.wall)
    if walls:
        idx = np.flatnonzero(_corners(on, s, 0.0, min(room, _clear(on, near, on.o, on.n, -1))))
    if not blocks and not len(idx):
        return home, None, on  # nothing behind the frame but the wall
    usual = d.depth * float(np.linalg.norm(d.was[:3, 1]))
    deepest = max([deep for _k, _p, deep in blocks] + ([float(((on.o - s.vertices[idx]) @ on.n).max())]
                                                       if len(idx) else []))
    door = replace(d, depth=d.depth * deepest / usual)  # (one made deeper by hand stays that deep)
    back = s.vertices[idx] + shift if len(idx) and _whole(s, idx, on.n) else None
    crosses = any((name, f) != face for name, f, _p in on.wall)
    return home, Recess(door, on, deepest, bool(np.isfinite(room)), walls, back, crosses), on


def _band(on: Hole, face: tuple, near: dict) -> tuple | None:
    """(which solid, face) of the wall round *face* when that is only a surround, a narrow band drawn on the wall round
    the hole."""
    name, f = face
    s = near[name]
    band = Polygon(on._face(s, f).exterior)
    if not on.outline.buffer(BAND, join_style="mitre").covers(band):
        return None
    for g in np.flatnonzero(s.normals() @ on.n > LOOKS):
        if g != f and abs(float((s.vertices[s.faces[g][0][0]] - on.o) @ on.n)) < SAME:
            if _along(band, on._face(s, int(g)).boundary) > 0.5 * band.length:
                return name, int(g)
    return None


def _in_a_surround(on: Hole, near: dict) -> tuple | None:
    """The first two of _door_at for a door whose surround was pulled out of the wall (or pushed in): all there is in
    that opening of the wall goes along."""
    s = near["walls"]
    for f in np.flatnonzero(s.normals() @ on.n > LOOKS):
        if abs(float((s.vertices[s.faces[f][0][0]] - on.o) @ on.n)) > FLUSH:
            continue
        for ring in s.faces[f][1:]:
            out = copy(on)
            out._lay(s.normal(f), s.vertices[ring[0]], s.vertices[ring])
            if not out.outline.covers(Polygon(out.flat(on.points))):
                continue
            back, front = (_clear(out, near, out.o, out.n, way) for way in (-1, 1))
            at, deep = shapely.points(out.flat(s.vertices)), (out.o - s.vertices) @ out.n
            idx = np.flatnonzero(_corners(out, s, -front, back)  # (and not the edge of the opening: that is the wall's)
                                 & ((np.abs(deep) > SAME) | shapely.contains(out.outline.buffer(-SAME), at)))
            if len(idx) and _whole(s, idx, out.n):
                return (_on(("walls", int(f)), moves_only=True),
                        Recess(None, out, max(float(deep[idx].max()), 0.0), False, True, s.vertices[idx] + on.shift,
                               False, max(-float(deep[idx].min()), 0.0)))
    return None


def _corners(on: Hole, s: Solid, first: float, last: float) -> np.ndarray:
    """Which corners of *s* are those of the hole: between *first* and *last* deep behind its outline, and no further
    than the faces there that look out of the wall. (Another hole may touch its edge: a door exactly in line with it in
    the opposite wall, or round the corner.)"""
    lo, hi = on._boxes(s)
    (x0, y0, x1, y1), inside = on.outline.bounds, on.outline.buffer(-SAME)
    looks = (s.normals() @ on.n > LOOKS) & (lo[:, 2] > first + SAME) & (hi[:, 2] < last - SAME)
    looks &= np.all((lo[:, :2] < [x1, y1]) & (hi[:, :2] > [x0, y0]), axis=1)
    backs = [lo[f, 2] for f in np.flatnonzero(looks) if on._face(s, int(f)).intersects(inside)]
    if backs:
        first, last = max(first, min(backs) - 2 * SAME), min(last, max(backs) + 2 * SAME)
    deep = (on.o - s.vertices) @ on.n
    return ((deep > first + SAME) & (deep < last - SAME)
            & shapely.covers(on.outline.buffer(SAME), shapely.points(on.flat(s.vertices))))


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
        if mine & ids and not ids <= mine and abs(float(N[f] @ n)) > SQUARE:
            return False
    return True


def _through(on: Hole, near: dict) -> float:
    """How thick the wall is where the hole goes right through it; infinite when it has a back."""
    back, face = next(((deep, p) for deep, _name, p in on._behind(near, 1) if p.covers(on.middle)), (np.inf, None))
    own = on.ends_at(face, on.outline)
    return min((deep for deep, _name, p in on._behind(near, -1)
                if deep < back - SAME and _along(on.outline, p.boundary) > own), default=np.inf)


def _clear(on: Hole, near: dict, o, way, sign: int) -> float:
    """How far the outline of the hole, put at *o*, can go along *way* (*sign* 1) or back along it (-1) before it meets
    a face that looks against *way*: a wall in front of it, or the end of the wall behind it."""
    rows = [(a, b) if sign > 0 else (-b, -a) for a, b, _up in _met(on, near, o, way, -1)]
    return min((max(a, 0.0) for a, b in rows if b > SAME), default=np.inf)


def _ahead(on: Hole, near: dict, o, way) -> tuple:
    """(how far the outline of the hole, put at *o*, can go along *way* until it meets a wall; how far until it meets
    the underside of something, as the eaves of a house whose walls and roof are one shape; and where it is past all of
    those that end before the wall)."""
    rows = [(max(a, 0.0), up) for a, b, up in _met(on, near, o, way, -1) if b > SAME]
    wall = min((a for a, up in rows if up > UNDER), default=np.inf)
    under = min((a for a, up in rows if up <= UNDER), default=np.inf)
    past = max((b for a, b, _up in _met(on, near, o, way, 1) if b > under and a < wall), default=np.inf)
    return wall, under, past if past > under else np.inf


def _met(on: Hole, near: dict, o, way, looks: int) -> list:
    """[(from, to, how much it looks up)]: the faces that look along *way* (*looks* 1) or against it (-1) and are in
    front of or behind the outline of the hole, put at *o*, and how far they are from it along *way*. The roof counts
    only for a hole that is in it: its eaves go with the wall under them, or the wall goes through them."""
    shape, out = on.outline.buffer(-SAME), []
    if shape.is_empty:
        return out
    straight, into = way @ on.n > 1 - 1e-9, float(way @ on.n)
    x0, y0, x1, y1 = shape.bounds
    at = on.flat(np.asarray(o)[None])[0]
    for s in [near[name] for name in {"walls", *(row[0] for row in on.wall)} if name in near]:
        those = s.normals() @ way * looks > 1e-6
        if straight:
            lo, hi = on._boxes(s)
            those &= np.all((lo[:, :2] < [x1, y1]) & (hi[:, :2] > [x0, y0]), axis=1)
        for f in np.flatnonzero(those):
            rings = []
            for ring in s.faces[f]:
                P = s.vertices[ring] - o
                q = P - (P @ on.n)[:, None] / into * way
                rings.append(np.column_stack([q @ on.u, q @ on.v]) + at)
            over = shapely.get_coordinates(shape.intersection(Polygon(rings[0], rings[1:]).buffer(0)))
            if len(over):
                q = o + (over - at) @ np.array([on.u, on.v])
                far = ((s.vertices[s.faces[f][0][0]] - q) @ s.normal(f)) / float(way @ s.normal(f))
                out.append((float(far.min()), float(far.max()), float(s.normal(f)[2])))
    return out
