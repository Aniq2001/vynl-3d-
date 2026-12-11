"""Wall pull on rooms: grab a room wall and move it sideways. The walls joined to it stretch or shrink to stay joined
(the room outline stays rectilinear), a wall shared with a neighbour moves for both rooms, and a pull that would
break a room is refused with nothing changed.

Ported from SketchCraft (MIT), see LICENSE-sketchcraft.txt: the rules of ``core/src/wallpull.rs`` (both sides move
together so the thickness stays, joined walls stretch along their own line, doors and windows ride along, a pull
that collapses, turns inside out or runs into something is refused). SketchCraft pulls mesh faces; here a room is
its centre-line outline (``rooms.Room``), so a pull moves one edge of that outline, and of every room on the same
level and angle whose edge lies on the same wall line alongside it (a shared wall).

Positive distances move the wall away from the picked room's inside (the room grows). :func:`pull` returns the
world move vector and the walls' world segments before the move, so callers can move the door and window groups
standing in them.
"""
from __future__ import annotations

import math
import numbers
import operator
from dataclasses import dataclass

from shapely.geometry import Polygon

from . import rectpoly as rp
from .rooms import (
    EPS,
    LEVEL,
    MIN_INSIDE,
    RoomError,
    _Other,
    check_clear,
    find,
    from_frame,
    inside_ok,
    same_axes,
)

#: largest pull (metres)
MAX_PULL = 10_000.0
#: walls shorter than this after a pull count as collapsed (metres)
MIN_EDGE = 1e-3


@dataclass(frozen=True)
class PullPlan:
    """What pulling a room wall moves."""

    rid: int
    edge: int
    #: the pull direction for a positive distance: away from the picked room's inside (world, unit)
    normal: tuple
    #: the picked wall's world centre-line segment ((x0, y0), (x1, y1))
    segment: tuple
    #: every wall that moves, as (room id, edge index), the picked one first
    moves: tuple
    #: their world centre-line segments, in the same order
    segments: tuple


@dataclass(frozen=True)
class PullResult:
    """The rooms after a pull, and how the walls moved (for the doors and windows standing in them)."""

    rooms: tuple
    #: the world move vector (x, y) of every moved wall
    vector: tuple
    #: the picked wall's world centre-line segment before the move
    segment: tuple
    #: every moved wall's world centre-line segment before the move (the picked one first)
    segments: tuple
    plan: PullPlan


def _frame_normal(e: rp.Edge) -> tuple:
    """The outward normal of a counter-clockwise outline's edge, in the frame."""
    if e.horizontal:
        return (0.0, -1.0) if e.fwd else (0.0, 1.0)
    return (1.0, 0.0) if e.fwd else (-1.0, 0.0)


def _segment(e: rp.Edge, angle: float) -> tuple:
    a, b = ((e.lo, e.v), (e.hi, e.v)) if e.horizontal else ((e.v, e.lo), (e.v, e.hi))
    return (from_frame(a, angle), from_frame(b, angle))


def pull_plan(rooms, rid: int, edge: int) -> PullPlan:
    """What pulling wall ``edge`` of room ``rid`` (edge ``i`` runs from outline corner ``i`` to ``i + 1``) moves: that
    wall, and the walls of rooms on the same level and square axes lying on the same line alongside it (shared walls, and
    walls shared with those). Raises ``RoomError`` for a room or wall that isn't there."""
    rooms = list(rooms)
    room = find(rooms, rid)
    n = len(room.outline)
    try:
        edge = operator.index(edge)
    except TypeError:
        raise RoomError(f"{room.name} has no such wall") from None
    if not 0 <= edge < n:
        raise RoomError(f"{room.name} has no such wall")
    mine = rp.edges(room.frame_outline())
    e = mine[edge]
    near = [r for r in rooms if abs(r.base_z - room.base_z) < LEVEL and same_axes(r.angle, room.angle)]
    all_edges = {(r.id, i): f for r in near for i, f in enumerate(rp.edges(r.frame_outline(room.angle)))}
    group = [(room.id, edge)]
    grew = True
    while grew:
        grew = False
        for key, f in all_edges.items():
            if key in group or f.horizontal != e.horizontal or abs(f.v - e.v) > EPS:
                continue
            if any(_alongside(all_edges[g], f) for g in group):
                group.append(key)
                grew = True
    nf = _frame_normal(e)
    normal = from_frame(nf, room.angle)
    segs = tuple(_segment(all_edges[g], room.angle) for g in group)
    return PullPlan(room.id, edge, normal, segs[0], tuple(group), segs)


def _alongside(e: rp.Edge, f: rp.Edge) -> bool:
    """Two edges on one line that run alongside each other for some length (a wall they share)."""
    return min(e.hi, f.hi) - max(e.lo, f.lo) > 1e-3


def pull(rooms, rid: int, edge: int, distance: float) -> PullResult:
    """Pull wall ``edge`` of room ``rid`` by ``distance`` metres (positive: away from the room's inside). Returns the
    rooms after the pull, or raises ``RoomError`` with nothing changed when a room would collapse, get too small,
    turn inside out, cross itself or run into another room."""
    if not isinstance(distance, numbers.Real) or not math.isfinite(float(distance)) or abs(distance) > MAX_PULL:
        raise RoomError("that distance isn't one the wall can be pulled")
    distance = float(distance)
    if abs(distance) < 1e-9:
        raise RoomError("pull the wall some distance (not zero)")
    rooms = list(rooms)
    plan = pull_plan(rooms, rid, edge)
    picked = find(rooms, rid)
    angle = picked.angle
    e = rp.edges(picked.frame_outline())[plan.edge]
    nf = _frame_normal(e)
    dx, dy = nf[0] * distance, nf[1] * distance

    by_room: dict = {}
    for r_id, i in plan.moves:
        by_room.setdefault(r_id, []).append(i)
    changed = {}
    for r_id, idxs in by_room.items():
        r = find(rooms, r_id)
        old = r.frame_outline(angle)
        n = len(old)
        pts = [list(p) for p in old]
        for i in idxs:
            for k in (i, (i + 1) % n):
                if e.horizontal:
                    pts[k][1] = old[k][1] + dy
                else:
                    pts[k][0] = old[k][0] + dx
        new = [tuple(p) for p in pts]
        _check_room(r, old, new)
        changed[r_id] = r.with_frame_outline(new, angle)

    after = [changed.get(r.id, r) for r in rooms]
    # nothing may run into anything: each moved room against every other room on its level
    for r_id, r in changed.items():
        level = [x for x in after if x.id != r_id and abs(x.base_z - r.base_z) < LEVEL]
        others = [_Other.of(x, angle) for x in level if same_axes(x.angle, angle)]
        turned = [x for x in level if not same_axes(x.angle, angle)]
        check_clear(r.frame_outline(angle), r.thickness, angle, others, turned, "pull")
    vector = (plan.normal[0] * distance, plan.normal[1] * distance)
    return PullResult(tuple(after), vector, plan.segment, plan.segments, plan)


def _check_room(room, old, new) -> None:
    """Refuse a pulled outline that collapses, turns inside out, crosses itself or gets too small."""
    for o, f in zip(rp.edges(old), rp.edges(new)):
        if f.hi - f.lo < MIN_EDGE:
            raise RoomError("can't pull that far: the wall beside it would shrink to nothing")
        if o.horizontal != f.horizontal or o.fwd != f.fwd:
            raise RoomError("can't pull that far: the wall beside it would turn inside out")
    if rp.signed_area(new) <= 0.0 or not Polygon(new).is_valid:
        raise RoomError(f"can't pull that far: the outline of {room.name} would cross itself")
    t = room.thickness
    # only the walls whose length the pull changes have to stay longer than the wall is thick
    shorter = any(
        f.hi - f.lo <= t and abs((f.hi - f.lo) - (o.hi - o.lo)) > EPS for o, f in zip(rp.edges(old), rp.edges(new))
    )
    if shorter or not inside_ok(new, rp.offset(new, -t / 2.0)):
        raise RoomError(
            f"can't pull that far: {room.name} would be too small (its inside must be at least {MIN_INSIDE:g} m each "
            "way)"
        )
