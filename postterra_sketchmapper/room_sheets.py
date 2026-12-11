"""Rooms on drawing sheets (Rooms feature, task 6), through the extension points of postterra_sketchmapper.sheets
(see its __init__ docstring); nothing in that package is changed:
- the rooms' walls at their real thickness (doors and windows cut right through, room_ops.rooms_solid) as scene
  geometry, with the outer outline as footprint so the plan's door swings (and red door widths) open into the room;
- on plans, each room's name, inside area and, for a rectangle, its inside size (longer side first) in red, plus its
  inside width and length as red arrowed dimensions, wall face to wall face;
- the rooms' wall centre-line corners as stops for the plan's dimension chains.

Nothing is registered on import: ``register()`` does it (idempotent), called by the main window at start-up only while
``features.enabled("rooms")`` (ui/roomtool.py ``_init_room_tool``). ``unregister()`` takes it all back. Registered
hooks are harmless with no rooms: they add nothing.

Which rooms: rooms on hidden layers are left out. A view of the whole design (``items`` None) shows every room; a
view of a selection shows the rooms listed under ``items["rooms"]`` (ids), none when the selection doesn't list any.
Labels and chain stops only cover the rooms on the floor the plan cuts through (base <= cut height <= base + height).
"""
from __future__ import annotations

import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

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
        # the outer outline as footprint: the plan's door swings open into the room (annotate._opens_to)
        foot = shapely.union_all([Polygon(r.to_world(rp.offset(list(r.outline), r.thickness / 2.0))) for r in level],
                                 grid_size=1e-7)
        out.append(GeomItem(("x", f"rooms:{ids}"), name, V[F].copy(), feature_edges(V, F), z0, footprint=foot))
    return out


def room_size(room) -> tuple | None:
    """(L, W) inside, longer side first, for a rectangular room; None otherwise."""
    if not room.is_rectangle():
        return None
    x0, y0, x1, y1 = rp.bbox(room.inside())
    w, d = x1 - x0, y1 - y0
    return (max(w, d), min(w, d))


def draw_labels(ctx) -> None:
    """Plan contributor: for each room on the cut floor, its name, area and size in red at the room's label point,
    and its width and length as red arrowed dimensions from wall face to wall face (inside_dimensions)."""
    from .sheets import annotate

    for r in _cut_rooms(ctx):
        x, y = rm.label_point(r)
        centre = ctx.to_view(np.array([[x, y, float(ctx.clip[0][2])]]))[0]
        size = room_size(r)
        annotate.room_label(ctx.drawing, centre, r.name, r.area(), size)
        try:
            inside_dimensions(ctx, r, 3 if size is not None else 2)
        except Exception:
            pass  # a dimension that can't be placed is left out; the label stays


LABEL_CLEAR = 2.0  # mm between the label block and the inside dimension lines


def _piece(inside, line, at):
    """The piece of *line* inside the polygon that is nearest *at* (a LineString), or None."""
    got = inside.intersection(line)
    parts = [g for g in getattr(got, "geoms", [got]) if isinstance(g, LineString) and g.length > 1e-6]
    if not parts:
        return None
    return min(parts, key=lambda g: g.distance(at))


def inside_dimensions(ctx, room, rows: int) -> None:
    """The room's inside width (along its x axis) and length (along its y axis) as red arrowed dimensions, wall face
    to wall face: the width just below the label block, the length just left of it (in the room's own axes), each
    on the piece of that line inside the room nearest the label. A line that would leave the room is left out."""
    from .sheets import annotate
    from .sheets.drawing import CHAR_W, LINE_PITCH, RED

    z = float(ctx.clip[0][2])
    a0, a1 = ctx.to_view(np.array([[0.0, 0.0, z], [1.0, 0.0, z]]))
    k = float(np.linalg.norm(a1 - a0))  # view mm per world m
    if not k > 0:
        return
    inside = Polygon(room.inside())
    if not inside.is_valid or inside.is_empty:
        return
    lx, ly = rp.label_point(room.inside())
    name, area, size = rm.labels(room)
    texts = [name, area] + ([size] if rows > 2 else [])
    half_h = ((rows - 1) * annotate.DIM_TEXT * LINE_PITCH + annotate.DIM_TEXT) / 2.0 / k
    half_w = max(len(t) for t in texts) * CHAR_W * annotate.DIM_TEXT / 2.0 / k
    clear = LABEL_CLEAR / k
    x0, y0, x1, y1 = inside.bounds
    reach = (x1 - x0) + (y1 - y0) + 1.0

    def view(pts):
        return ctx.to_view(np.array([(p[0], p[1], z) for p in room.to_world(pts)]))

    for along, at, out in (((1.0, 0.0), (lx, ly - half_h - clear), (0.0, -1.0)),  # width, under the label
                           ((0.0, 1.0), (lx - half_w - clear, ly), (-1.0, 0.0))):  # length, left of the label
        if not inside.contains(Point(at)):
            continue
        line = LineString([(at[0] - along[0] * reach, at[1] - along[1] * reach),
                           (at[0] + along[0] * reach, at[1] + along[1] * reach)])
        piece = _piece(inside, line, Point(at))
        if piece is None:
            continue
        c = list(piece.coords)
        a, b = c[0], c[-1]
        va, vb = view([a, b])
        vo = view([at, (at[0] + out[0], at[1] + out[1])])
        ctx.drawing.extend(annotate.arrow_dimension(va, vb, vo[1] - vo[0], annotate.fmt_m(piece.length), rgb=RED))


def chain_stops(ctx) -> np.ndarray:
    """Chain-points source: the wall centre-line corners of the rooms on the cut floor (world XY, each once), so the
    plan's chains run room by room, wall centre to wall centre; the plan's outline adds the outside faces."""
    rooms = _cut_rooms(ctx)
    if not rooms:
        return np.zeros((0, 2))
    pts = np.array([p for r in rooms for p in r.world_outline()], float).reshape(-1, 2)
    return np.unique(np.round(pts, 9), axis=0)


# --- switching it on and off -------------------------------------------------------------------------------------------


def register() -> None:
    """Add the rooms' geometry, plan labels and chain stops to drawing sheets (does nothing when already added)."""
    if _UNREG:
        return
    from .sheets import kinds, scene

    try:  # each undo kept as it is made: a failure part way leaves nothing registered
        _UNREG.append(scene.register_geometry_source(geometry))
        _UNREG.append(kinds.register_contributor(("plan",), draw_labels))
        _UNREG.append(kinds.register_chain_points(chain_stops))
    except BaseException:
        unregister()
        raise


def unregister() -> None:
    while _UNREG:
        undo = _UNREG.pop()
        try:
            undo()
        except Exception as e:  # one that can't be undone must not keep the others
            print(f"PostTerra: rooms on sheets: unregister failed: {e!r}", file=sys.stderr)


def start() -> None:
    """register() for the main window at start-up: a sheets package missing from this copy is not an error."""
    try:
        register()
    except ImportError:  # a sheets package missing from this copy is not an error
        pass
    except Exception as e:  # the sheets package changes on its own: its error must never stop the window opening
        print(f"PostTerra: rooms could not be added to drawing sheets: {e!r}", file=sys.stderr)
