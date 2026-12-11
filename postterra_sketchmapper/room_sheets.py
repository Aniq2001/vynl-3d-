"""Rooms on drawing sheets (Rooms feature, task 6): the rooms' walls at their real thickness (with doors and windows
cut right through, room_ops.rooms_solid) as scene geometry, so every view cuts and draws them like any wall; on plans
each room's name, inside area and, for a rectangular room, its inside size (longer side first) in red; and the rooms'
wall corners as stops for the plan's dimension chains. Uses only the extension points of postterra_sketchmapper.sheets
(see its __init__ docstring); nothing in that package is changed.

Nothing is registered on import: ``register()`` does it (idempotent), called by the main window at start-up only while
``features.enabled("rooms")`` (ui/roomtool.py ``_init_room_tool``). ``unregister()`` takes it all back. Registered
hooks are harmless with no rooms: they add nothing.

Which rooms: rooms on hidden layers are left out. A view of the whole design (``items`` None) shows every room; a
view of a selection shows the rooms listed under ``items["rooms"]`` (ids), none when the selection doesn't list any.
Labels and chain stops only cover the rooms on the floor the plan cuts through (base <= cut height <= base + height).
"""
from __future__ import annotations

import numpy as np
import shapely

from . import rectpoly as rp
from . import room_ops
from . import rooms as rm

_UNREG: list = []


# --- which rooms -------------------------------------------------------------------------------------------------------


def _shown_rooms(prj, items) -> list:
    rooms = list(getattr(prj, "rooms", None) or [])
    if not rooms:
        return []
    hidden = {lay.name for lay in getattr(prj, "layers", []) if not getattr(lay, "visible", True)}
    rooms = [r for r in rooms if r.layer not in hidden]
    if items is not None:
        want = {int(i) for i in (items.get("rooms") or [])}
        rooms = [r for r in rooms if r.id in want]
    return rooms


def _cut_rooms(ctx) -> list:
    """The shown rooms on the floor the plan cuts through ([] for a view without a level cut)."""
    if ctx.clip is None:
        return []
    z = float(ctx.clip[0][2])
    return [r for r in _shown_rooms(ctx.project, ctx.spec.items)
            if r.base_z - rm.LEVEL <= z <= r.base_z + r.height + rm.LEVEL]


# --- the three hooks ---------------------------------------------------------------------------------------------------


def geometry(prj, items) -> list:
    """One GeomItem per level: the rooms' walls and floor slabs, with base_z the level's floor (the slab top)."""
    from .sheets.edges import feature_edges
    from .sheets.scene import GeomItem

    out = []
    for level in room_ops._levels(_shown_rooms(prj, items)):
        s = room_ops.rooms_solid(prj, level)
        if s is None or not s.faces:
            continue
        V, F, _owner = s.triangles()
        V = np.array(V, float).reshape(-1, 3)
        F = np.array(F, np.int64).reshape(-1, 3)
        if len(F) == 0:
            continue
        z0 = float(level[0].base_z)
        ids = ",".join(str(r.id) for r in level)
        name = level[0].name if len(level) == 1 else f"Rooms at {z0:+.2f}"
        out.append(GeomItem(("x", f"rooms:{ids}"), name, V[F].copy(), feature_edges(V, F), z0))
    return out


def room_size(room) -> tuple | None:
    """(L, W) inside, longer side first, for a rectangular room; None otherwise."""
    if not room.is_rectangle():
        return None
    x0, y0, x1, y1 = rp.bbox(room.inside())
    w, d = x1 - x0, y1 - y0
    return (max(w, d), min(w, d))


def draw_labels(ctx) -> None:
    """Plan contributor: name, area and size of each room on the cut floor, red, at the room's label point."""
    from .sheets import annotate

    for r in _cut_rooms(ctx):
        x, y = rm.label_point(r)
        centre = ctx.to_view(np.array([[x, y, float(ctx.clip[0][2])]]))[0]
        annotate.room_label(ctx.drawing, centre, r.name, r.area(), room_size(r))


def chain_stops(ctx) -> np.ndarray:
    """Chain-points source: every corner of the cut floor's walls (outside and inside faces), world XY."""
    rooms = _cut_rooms(ctx)
    if not rooms:
        return np.zeros((0, 2))
    walls = rm.wall_bands(rooms)
    if walls.is_empty:
        return np.zeros((0, 2))
    return np.asarray(shapely.get_coordinates(walls), float)


# --- switching it on and off -------------------------------------------------------------------------------------------


def register() -> None:
    """Add the rooms' geometry, plan labels and chain stops to drawing sheets (does nothing when already added)."""
    if _UNREG:
        return
    from .sheets import kinds, scene

    _UNREG.extend([scene.register_geometry_source(geometry),
                   kinds.register_contributor(("plan",), draw_labels),
                   kinds.register_chain_points(chain_stops)])


def unregister() -> None:
    while _UNREG:
        _UNREG.pop()()


def start() -> None:
    """register() for the main window at start-up: a sheets package missing or broken in this copy is not an error."""
    try:
        register()
    except Exception:
        pass
