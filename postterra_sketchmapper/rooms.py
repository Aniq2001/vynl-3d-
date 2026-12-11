"""Rooms: a room is a rectilinear wall centre-line outline with a thickness, a height and a floor, placed in the world.

Ported from SketchCraft (MIT), see LICENSE-sketchcraft.txt: the planning logic of ``core/src/room.rs`` (snap to touch,
shared walls and their thickness, refusing overlaps, the ``new`` / ``combine`` / ``subtract`` modes).

Unlike SketchCraft, a room here is data, not mesh groups: a :class:`Room` holds its wall **centre-line** outline in its
own axes (counter-clockwise), and ``origin`` / ``angle`` place those axes in the world. The inside (floor, area,
labels) is the outline moved in by half a wall. Rooms that touch share a wall: the wall mesh is the union of every
room's wall band (:func:`wall_bands`), so a shared wall is built once.

All planning happens in a frame turned by the plan's angle, where every room whose axes are square to it (its angle
differs by a whole number of quarter turns, turned exactly) is axis-aligned. Rooms on other angles never combine or
share walls; they are only kept from running into each other.
Rooms whose ``base_z`` differ by more than 5 cm are on other levels and are ignored.

Nothing here changes anything: :func:`room_plan` returns the rooms as they would be after the action, or raises
:class:`RoomError` with a plain-English reason.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field, replace

import shapely
from shapely.geometry import Polygon

from . import rectpoly as rp

DEFAULT_THICKNESS = 0.15
DEFAULT_HEIGHT = 3.0
DEFAULT_FLOOR = 0.15
#: smallest inside width or depth of a room (metres)
MIN_INSIDE = 0.3
#: largest room side (metres): a sanity bound for typed or runaway drags
MAX_SIDE = 1000.0
#: thickest wall a room may have (metres)
MAX_THICKNESS = 1.5
#: rooms whose bases are this close are on the same level
LEVEL = 0.05
EPS = 1e-6
MODES = ("new", "combine", "subtract")


class RoomError(ValueError):
    """A room action that can't be done; the message says why, in plain words."""


# --- frames --------------------------------------------------------------------------------------------------------


def _cs(angle: float) -> tuple:
    """cos and sin of ``angle`` degrees, exact on the quarter turns (so square rooms stay exactly square)."""
    a = float(angle) % 360.0
    for q, cs in ((0.0, (1.0, 0.0)), (90.0, (0.0, 1.0)), (180.0, (-1.0, 0.0)), (270.0, (0.0, -1.0)), (360.0, (1.0, 0.0))):
        if abs(a - q) < 1e-12:
            return cs
    r = math.radians(a)
    return math.cos(r), math.sin(r)


def to_frame(p, angle: float) -> tuple:
    """A world point in the frame turned by ``angle`` degrees (about the world origin)."""
    c, s = _cs(angle)
    return (c * p[0] + s * p[1], -s * p[0] + c * p[1])


def from_frame(p, angle: float) -> tuple:
    """A point of the frame turned by ``angle`` degrees, in the world."""
    c, s = _cs(angle)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1])


def same_angle(a: float, b: float) -> bool:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0) < 1e-6


def quarter_turns(a: float, b: float) -> int | None:
    """How many quarter turns (0-3) take axes at ``b`` degrees to axes at ``a``, or None when they aren't square to
    each other. Rooms whose axes are square to each other (0° and 90°, say) snap, share walls and combine."""
    k = (float(a) - float(b)) / 90.0
    r = round(k)
    if abs(k - r) * 90.0 >= 1e-6:
        return None
    return int(r) % 4


def same_axes(a: float, b: float) -> bool:
    return quarter_turns(a, b) is not None


def _quarter(p, k: int) -> tuple:
    """``p`` turned by ``k`` quarter turns counter-clockwise, exactly."""
    x, y = p
    return ((x, y), (-y, x), (-x, -y), (y, -x))[k % 4]


# --- the room ------------------------------------------------------------------------------------------------------


def _pts(pts) -> tuple:
    return tuple((float(p[0]), float(p[1])) for p in pts)


@dataclass(frozen=True)
class Room:
    id: int
    name: str
    #: the wall centre-line outline in the room's own axes, counter-clockwise
    outline: tuple
    #: where the room's axes start in the world (x, y), and how far they are turned (degrees, counter-clockwise)
    origin: tuple = (0.0, 0.0)
    angle: float = 0.0
    thickness: float = DEFAULT_THICKNESS
    height: float = DEFAULT_HEIGHT
    floor: float = DEFAULT_FLOOR
    base_z: float = 0.0
    layer: str = "0"

    def __post_init__(self):
        object.__setattr__(self, "outline", _pts(self.outline))
        object.__setattr__(self, "origin", (float(self.origin[0]), float(self.origin[1])))

    # local geometry
    def inside(self) -> list:
        """The inside outline (the floor), in the room's axes."""
        return rp.offset(list(self.outline), -self.thickness / 2.0)

    def area(self) -> float:
        """Inside area (m²)."""
        return rp.area(self.inside())

    def is_rectangle(self) -> bool:
        return len(self.outline) == 4

    # placing it
    def to_world(self, pts) -> list:
        c, s = _cs(self.angle)
        ox, oy = self.origin
        return [(ox + c * p[0] - s * p[1], oy + s * p[0] + c * p[1]) for p in pts]

    def from_world(self, pts) -> list:
        c, s = _cs(self.angle)
        ox, oy = self.origin
        return [(c * (p[0] - ox) + s * (p[1] - oy), -s * (p[0] - ox) + c * (p[1] - oy)) for p in pts]

    def world_outline(self) -> list:
        return self.to_world(self.outline)

    def world_inside(self) -> list:
        return self.to_world(self.inside())

    def frame_origin(self) -> tuple:
        """Where the room's axes start in the frame turned by its angle."""
        return to_frame(self.origin, self.angle)

    def _turns(self, angle) -> int:
        k = quarter_turns(self.angle, angle)
        if k is None:
            raise RoomError(f"{self.name} isn't square to axes at {float(angle):g}°")
        return k

    def frame_outline(self, angle: float | None = None) -> list:
        """The centre-line outline in the frame turned by ``angle`` (default: the room's own angle), which must be
        square to the room's axes. Quarter turns are exact, and the outline stays counter-clockwise."""
        o = self.frame_origin()
        pts = [(o[0] + p[0], o[1] + p[1]) for p in self.outline]
        if angle is None:
            return pts
        k = self._turns(angle)
        return [_quarter(p, k) for p in pts]

    def with_frame_outline(self, centre, angle: float | None = None) -> "Room":
        """This room with a new centre-line outline given in the frame turned by ``angle`` (default: its own)."""
        if angle is not None:
            k = self._turns(angle)
            centre = [_quarter(p, -k) for p in centre]
        o = self.frame_origin()
        return replace(self, outline=tuple((p[0] - o[0], p[1] - o[1]) for p in centre))

    def wall_segment(self, edge: int) -> tuple:
        """The world centre-line segment of wall ``edge`` (from corner ``edge`` to corner ``edge + 1``)."""
        n = len(self.outline)
        a, b = self.to_world([self.outline[edge % n], self.outline[(edge + 1) % n]])
        return (a, b)


def to_dict(room: Room) -> dict:
    return {
        "id": int(room.id),
        "name": room.name,
        "outline": [[p[0], p[1]] for p in room.outline],
        "origin": [room.origin[0], room.origin[1]],
        "angle": float(room.angle),
        "thickness": float(room.thickness),
        "height": float(room.height),
        "floor": float(room.floor),
        "base_z": float(room.base_z),
        "layer": str(room.layer),
    }


def from_dict(d: dict) -> Room:
    return Room(
        id=int(d["id"]),
        name=str(d.get("name") or f"Room {int(d['id'])}"),
        outline=rp.simplify(d["outline"]),
        origin=tuple(d.get("origin", (0.0, 0.0))),
        angle=float(d.get("angle", 0.0)),
        thickness=float(d.get("thickness", DEFAULT_THICKNESS)),
        height=float(d.get("height", DEFAULT_HEIGHT)),
        floor=float(d.get("floor", DEFAULT_FLOOR)),
        base_z=float(d.get("base_z", 0.0)),
        layer=str(d.get("layer", "0")),
    )


def next_name(rooms) -> str:
    """"Room N", one past the highest "Room N" there is (renamed rooms don't count)."""
    ns = [0]
    for r in rooms:
        head, _, tail = r.name.partition(" ")
        if head == "Room" and tail.isdigit():
            ns.append(int(tail))
    return f"Room {max(ns) + 1}"


def next_id(rooms) -> int:
    return max((int(r.id) for r in rooms), default=0) + 1


def find(rooms, rid: int) -> Room:
    for r in rooms:
        if r.id == rid:
            return r
    raise RoomError("that room is gone")


# --- labels and walls ----------------------------------------------------------------------------------------------


def labels(room: Room) -> tuple:
    """(name, inside area "12.34 m²", L × W "4.00 × 3.50" for a rectangular room, "" otherwise)."""
    inside = room.inside()
    size = ""
    if room.is_rectangle():
        x0, y0, x1, y1 = rp.bbox(inside)
        w, d = x1 - x0, y1 - y0
        size = f"{max(w, d):.2f} × {min(w, d):.2f}"
    return (room.name, f"{rp.area(inside):.2f} m²", size)


def label_point(room: Room) -> tuple:
    """Where the labels go: a world point inside the room, near its middle."""
    return room.to_world([rp.label_point(room.inside())])[0]


def _body(e: rp.Edge, t: float) -> tuple:
    """The wall body of a stretch of centre line: thickened, with square ends, as a rectangle (x0, y0, x1, y1)."""
    h = t / 2.0
    if e.horizontal:
        return (e.lo - h, e.v - h, e.hi + h, e.v + h)
    return (e.v - h, e.lo - h, e.v + h, e.hi + h)


def wall_band(room: Room):
    """One room's walls (centre line ± half the thickness) as a shapely polygon in the world (x, y)."""
    bands = [Polygon(room.to_world(rp.rect_poly(_body(e, room.thickness)))) for e in rp.edges(room.outline)]
    return shapely.union_all(bands, grid_size=1e-7)


def wall_bands(rooms, base_z: float | None = None):
    """All rooms' walls as one shapely geometry in the world (x, y): shared walls appear once. ``base_z``: only the
    rooms on that level."""
    bands = []
    for r in rooms:
        if base_z is not None and abs(r.base_z - base_z) >= LEVEL:
            continue
        bands.extend(Polygon(r.to_world(rp.rect_poly(_body(e, r.thickness)))) for e in rp.edges(r.outline))
    if not bands:
        return shapely.GeometryCollection()
    return shapely.union_all(bands, grid_size=1e-7)


# --- planning ------------------------------------------------------------------------------------------------------


def _span(lo0, hi0, lo1, hi1) -> float:
    return min(hi0, hi1) - max(lo0, lo1)


def collinear(e: rp.Edge, f: rp.Edge) -> bool:
    """Do two edges lie on the same line and run alongside each other for some length?"""
    return e.horizontal == f.horizontal and abs(e.v - f.v) <= EPS and _span(e.lo, e.hi, f.lo, f.hi) > 1e-3


def gaps(lo: float, hi: float, covers) -> list:
    """What is left of ``lo..hi`` once ``covers`` are taken away."""
    out = []
    at = lo
    for c_lo, c_hi in sorted(covers):
        if c_lo > at + 1e-3:
            out.append((at, min(c_lo, hi)))
        at = max(at, c_hi)
    if hi > at + 1e-3:
        out.append((at, hi))
    return out


@dataclass
class _Other:
    """Another room on the same level and angle, in the shared frame."""

    room: Room
    centre: list
    inside: list
    edges: list
    bodies: list

    @classmethod
    def of(cls, room: Room, angle: float | None = None) -> "_Other":
        centre = room.frame_outline(angle)
        es = rp.edges(centre)
        return cls(room, centre, rp.offset(centre, -room.thickness / 2.0), es, [_body(e, room.thickness) for e in es])


def inside_ok(centre, inside) -> bool:
    """Is the inside a real shape: same corners as the centre line (none flipped by a too-thin part), no edge shorter
    than the smallest room, and nowhere narrower than the smallest room?"""
    if len(centre) != len(inside) or len(inside) < 4 or rp.signed_area(inside) <= 0.0:
        return False
    ce, ie = rp.edges(centre), rp.edges(inside)
    if not all(c.horizontal == i.horizontal and c.fwd == i.fwd and i.hi - i.lo >= MIN_INSIDE - EPS for c, i in zip(ce, ie)):
        return False

    def low(x: rp.Edge) -> bool:  # the inside lies above / east of it
        return x.fwd if x.horizontal else not x.fwd

    for e in ie:
        for f in ie:
            if e.horizontal != f.horizontal or not low(e) or low(f):
                continue
            gap = f.v - e.v
            lo, hi = max(e.lo, f.lo), min(e.hi, f.hi)
            if EPS < gap < MIN_INSIDE - EPS and hi - lo > 1e-3:
                mid, c = (e.v + f.v) / 2.0, (lo + hi) / 2.0
                if rp.contains(inside, (c, mid) if e.horizontal else (mid, c)):
                    return False
    return True


def _world_poly(pts, angle):
    return Polygon([from_frame(p, angle) for p in pts])


def _hits(a, b) -> bool:
    return a.intersection(b).area > EPS


def check_clear(centre, t: float, angle: float, others, turned, mode: str = "new") -> None:
    """Refuse (``RoomError``) a room outline ``centre`` (in the frame of ``angle``) with walls ``t`` thick that runs
    into ``others`` (``_Other`` on the same angle) or ``turned`` (``Room`` on other angles). ``mode`` picks the
    wording: "new", "combine" / "subtract", or "pull" (Wall pull)."""
    try:
        _check_clear(centre, t, angle, others, turned, mode)
    except _Clash as c:
        if mode == "pull":
            raise RoomError(f"can't pull that far: the walls would run into {c.args[0]}") from None
        raise RoomError(c.args[1]) from None


class _Clash(Exception):
    """(the other room's name, the message)"""


def _check_clear(centre, t, angle, others, turned, mode) -> None:
    inside = rp.offset(centre, -t / 2.0)
    mine = [_body(e, t) for e in rp.edges(centre)]

    for o in others:
        if rp.overlap_area(inside, o.inside) > EPS:
            if mode == "new":
                raise _Clash(o.room.name,
                            f"that overlaps {o.room.name}: drag the new room next to it (its wall will be shared), "
                            "not over it")
            raise _Clash(o.room.name, f"that would run into {o.room.name}: keep the room off other rooms")
        if any(rp.overlap_area(inside, rp.rect_poly(w)) > EPS for w in o.bodies):
            raise _Clash(o.room.name,
                        f"that runs into a wall of {o.room.name}: keep the room next to it, not across it")
        if any(rp.overlap_area(o.inside, rp.rect_poly(w)) > EPS for w in mine):
            raise _Clash(o.room.name,
                        f"that room's wall would cut into {o.room.name}: keep it next to it, not across it")
    if turned:
        w_inside = _world_poly(inside, angle)
        w_band = shapely.union_all([_world_poly(rp.rect_poly(w), angle) for w in mine])
        for r in turned:
            if _hits(w_inside, Polygon(r.world_inside())) or _hits(w_band, Polygon(r.world_inside())):
                raise _Clash(r.name, f"that overlaps {r.name}: keep the room off other rooms")
            if _hits(w_inside, wall_band(r)):
                raise _Clash(r.name, f"that runs into a wall of {r.name}: keep the room next to it, not across it")


@dataclass(frozen=True)
class RoomPlan:
    """What a room action would do."""

    #: every room after the action (the changed or new one in place)
    rooms: tuple
    #: the new or changed room
    room: Room
    #: what really happens: "new" (a room of its own), or "combine" / "subtract" on ``target``
    mode: str
    target: int | None = None
    #: the rooms whose walls it shares, with the side it shares them on: ((room id, "west"), ...)
    shared: tuple = ()
    #: a side was moved onto a neighbour's wall line
    snapped: bool = False
    #: world centre-line segments ((x0, y0), (x1, y1)) of walls that are gone after the action
    removed_walls: tuple = field(default_factory=tuple)


def _finite(*vs) -> bool:
    return all(isinstance(v, numbers.Real) and math.isfinite(float(v)) for v in vs)


def room_plan(rooms, a, b, mode: str = "new", thickness: float = DEFAULT_THICKNESS, *, angle: float = 0.0,
              base_z: float = 0.0) -> RoomPlan:
    """Work out what a box dragged from world point ``a`` to ``b`` (wall centre lines, in axes turned by ``angle``)
    does to ``rooms`` at level ``base_z``: a new room (``mode`` "new", or "combine" over bare ground), or the one room
    it overlaps combined with it / with the box cut out of it. Sides within one wall thickness of a neighbour's wall
    line snap onto it, a new room takes the thickness of the walls it shares, and anything that overlaps, splits, makes
    a hole or is too small is refused with ``RoomError``."""
    if mode not in MODES:
        raise RoomError(f"unknown room mode {mode!r}")
    a, b = tuple(a)[:2], tuple(b)[:2]
    if not _finite(*a, *b, thickness, angle, base_z) or not (0.0 < thickness <= MAX_THICKNESS):
        raise RoomError("that isn't a size a room can have")
    a, b = (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))
    thickness, angle, base_z = float(thickness), float(angle), float(base_z)
    rooms = list(rooms)
    fa, fb = to_frame(a, angle), to_frame(b, angle)
    r = [min(fa[0], fb[0]), min(fa[1], fb[1]), max(fa[0], fb[0]), max(fa[1], fb[1])]
    if r[2] - r[0] > MAX_SIDE or r[3] - r[1] > MAX_SIDE:
        raise RoomError(f"that room is too big (over {MAX_SIDE:g} m on a side)")
    level = [x for x in rooms if abs(x.base_z - base_z) < LEVEL]
    others = [_Other.of(x, angle) for x in level if same_axes(x.angle, angle)]
    turned = [x for x in level if not same_axes(x.angle, angle)]

    # snap to touch: a side within one wall thickness of a neighbour's wall line (running alongside it) goes onto it
    before = list(r)
    for i, e in enumerate(rp.edges(rp.rect_poly(before))):
        best = None
        for o in others:
            for f in o.edges:
                if f.horizontal != e.horizontal or _span(e.lo, e.hi, f.lo, f.hi) < 1e-3:
                    continue
                d = abs(f.v - e.v)
                if EPS < d <= thickness + EPS and (best is None or d < abs(best - e.v)):
                    best = f.v
        if best is not None:
            r[(1, 2, 3, 0)[i]] = best
    snapped = any(abs(x - y) > EPS for x, y in zip(r, before))

    # which room does a combine / subtract act on: the one whose inside the dragged box's inside overlaps
    target = None
    if mode != "new":
        if r[2] - r[0] < 0.05 or r[3] - r[1] < 0.05:
            raise RoomError("that box is too small to combine with or cut from a room")
        h = thickness / 2.0
        probe = (r[0] + h, r[1] + h, r[2] - h, r[3] - h)
        hits = []
        if probe[2] > probe[0] and probe[3] > probe[1]:
            hits = [o for o in others if rp.overlap_area(o.inside, rp.rect_poly(probe)) > EPS]
            w_probe = _world_poly(rp.rect_poly(probe), angle)
            for x in turned:
                if _hits(w_probe, Polygon(x.world_inside())):
                    raise RoomError(
                        f"{x.name} is turned to another angle: Combine and Subtract only work on a room square to "
                        "the box you drag"
                    )
        if not hits and mode == "subtract":
            raise RoomError("drag the box over a room to cut a notch out of it")
        if len(hits) > 1:
            raise RoomError(
                f"that overlaps {hits[0].room.name} and {hits[1].room.name}: Combine and Subtract work on one room "
                "at a time"
            )
        target = hits[0] if hits else None

    rest = [o for o in others if o is not target]
    if target is None:
        centre = rp.rect_poly(r)
        t, shared = _shared(centre, thickness, False, rest)
        _check_size(centre, t)
        check_clear(centre, t, angle, rest, turned, "new")
        origin = from_frame((r[0], r[1]), angle)
        local = [(p[0] - r[0], p[1] - r[1]) for p in centre]
        room = Room(next_id(rooms), next_name(rooms), local, origin, angle, t, base_z=base_z)
        return RoomPlan(tuple(rooms + [room]), room, "new", None, tuple(shared), snapped, ())

    op = rp.Op.UNION if mode == "combine" else rp.Op.SUBTRACT
    try:
        centre = rp.boolean_single(target.centre, rp.rect_poly(r), op)
    except rp.RectPolyError as exc:
        raise RoomError(str(exc)) from None
    if (abs(rp.overlap_area(centre, target.centre) - rp.area(target.centre)) < EPS
            and abs(rp.area(centre) - rp.area(target.centre)) < EPS):
        raise RoomError(f"that doesn't change {target.room.name}: drag the box so it adds to or cuts into the room")
    t = target.room.thickness
    t, shared = _shared(centre, t, True, rest)
    _check_size(centre, t)
    check_clear(centre, t, angle, rest, turned, mode)
    room = target.room.with_frame_outline(centre, angle)
    removed = _removed(target, centre, rest, angle)
    after = tuple(room if x.id == room.id else x for x in rooms)
    return RoomPlan(after, room, mode, room.id, tuple(shared), snapped, removed)


def _shared(centre, thickness: float, fixed: bool, others) -> tuple:
    """(the wall thickness to use, [(room id, side)] of the walls it shares). ``fixed``: the thickness is the room's
    own (a combine or subtract) and every shared wall must match it; otherwise it is taken from the shared walls."""
    t = thickness
    t_from = None
    shared: list = []
    for e in rp.edges(centre):
        for o in others:
            for f in o.edges:
                if not collinear(e, f):
                    continue
                ot = o.room.thickness
                clash = abs(ot - thickness) > EPS if fixed else (t_from is not None and abs(t_from - ot) > EPS)
                if clash:
                    raise RoomError(
                        "the rooms this one would share walls with have different wall thicknesses: draw it so it "
                        "only touches walls of one thickness"
                    )
                if not fixed:
                    t_from = t = ot
                if (o.room.id, e.side()) not in shared:
                    shared.append((o.room.id, e.side()))
    return t, shared


def _check_size(centre, t: float) -> None:
    if not inside_ok(centre, rp.offset(centre, -t / 2.0)):
        raise RoomError(f"that room is too small: its inside must be at least {MIN_INSIDE:g} m each way")


def _removed(target: _Other, centre, rest, angle: float) -> tuple:
    """World segments of the target's old walls that no wall stands on after the action (neither the room's new
    outline nor another room's wall on the same line)."""
    new_edges = rp.edges(centre)
    out = []
    for e in target.edges:
        covers = [(max(n.lo, e.lo), min(n.hi, e.hi)) for n in new_edges if collinear(e, n)]
        covers += [(max(f.lo, e.lo), min(f.hi, e.hi)) for o in rest for f in o.edges if collinear(e, f)]
        for lo, hi in gaps(e.lo, e.hi, covers):
            a, b = ((lo, e.v), (hi, e.v)) if e.horizontal else ((e.v, lo), (e.v, hi))
            out.append((from_frame(a, angle), from_frame(b, angle)))
    return tuple(out)
