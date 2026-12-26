"""Rooms in a project: adding them, pulling their walls, their doors and windows, and their 3D walls and floors.

The room logic itself is in ``rooms.py`` and ``wallpull.py`` (ported from SketchCraft (MIT), see
LICENSE-sketchcraft.txt: ``core/src/room.rs`` and ``core/src/wallpull.rs``); here it meets the project. ``Project``
keeps thin methods that call these functions.

Doors and windows stay the existing design groups (``designs.py``, ``place == "wall"``). A room's openings are the
groups standing in its walls, found by where they are (like ``designs.openings_on``), so nothing stored goes stale:

- a group stands in a room wall when its origin (the bottom middle of the opening, on a wall face) lies within half
  the wall thickness (and a little) of the wall's centre line, it looks square across the wall, and it is between the
  room's base and the top of its walls;
- in a Building wall (``building_wall_groups``) as stickers do: on the edge within the design's depth, facing out.

Wall pull moves the groups in the pulled walls (each once, though a shared wall is two rooms' walls), and refuses a
pull that would leave a door or window of a shortened neighbour wall outside it (SketchCraft's rule). A Combine or
Subtract deletes the groups that stood in walls that are gone, in the same undo step.

The 3D walls (``rooms_solid``) are every room's wall band (shared walls once) extruded from the room's base to the
top of its walls, over a floor slab under the whole outline (its top at the base). Doors and windows are cut through
the full wall thickness with ``designs.cut_openings``: half the thickness from each face, so each side has its own
reveals; the two recess backs meet in the middle of the wall and are dropped, which leaves a hole.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from . import rectpoly as rp
from . import rooms as rm
from . import wallpull

#: metres a door or window origin may stand off a wall face and still count as in that wall
NEAR = 0.05
#: |cos| between a group's across-the-wall axis and the wall's normal for it to stand square in the wall
SQUARE = 0.9


class RoomChange(NamedTuple):
    """What add_room did: the new or changed room, and the names of the doors and windows deleted with walls that
    are gone (for the status bar)."""

    room: rm.Room
    removed: tuple


# --- doors and windows --------------------------------------------------------------------------------------------


def wall_designs(prj, only=None) -> list:
    """[(group, key, values)] of every door and window (and traced wall ornament) group, as designs.openings_on
    finds them (*only*: of the groups with these ids)."""
    from . import designs as ds

    out = []
    for g in prj.groups:
        if only is not None and g.id not in only:
            continue
        cd = prj.definition(g.definition) if g.definition else None
        opening = None if cd is None else ds.opening_of(cd.attributes)
        if opening is not None:
            out.append((g, *opening))
    return out


def _unit_xy(v) -> np.ndarray | None:
    v = np.asarray(v, float)[:2]
    n = float(np.hypot(v[0], v[1]))
    return None if n < 1e-9 else v / n


def _seg_normal(seg) -> np.ndarray:
    (x0, y0), (x1, y1) = seg
    d = _unit_xy((x1 - x0, y1 - y0))
    return np.array([d[1], -d[0]]) if d is not None else np.zeros(2)


def _wall_rows(walls) -> np.ndarray:
    """[x, y, x, y of its ends, thickness, base_z, height] of each of *walls* (:func:`room_walls`)."""
    return np.array([(*a, *b, *more) for (a, b), *more in walls], float).reshape(-1, 7)


def wall_rows(rooms) -> np.ndarray:
    """The walls of all the *rooms*, for :func:`in_walls`."""
    return _wall_rows([w for r in rooms for w in room_walls(r)])


def in_walls(rows, p, n) -> np.ndarray:
    """In which of the walls *rows* (:func:`wall_rows`) does a thing at *p* stand that looks the way *n*, or away from
    it?"""
    across, a, way = _unit_xy(n), rows[:, :2], rows[:, 2:4] - rows[:, :2]
    if across is None:
        return np.zeros(len(rows), bool)
    size = np.maximum(np.hypot(*way.T), 1e-12)
    way, d = way / size[:, None], np.asarray(p, float)[:2] - a
    along = np.clip(np.einsum("ij,ij->i", d, way), 0.0, size)
    square = np.abs(across[0] * way[:, 1] - across[1] * way[:, 0]) >= SQUARE
    level = (rows[:, 5] - NEAR <= p[2]) & (p[2] <= rows[:, 5] + rows[:, 6])
    return square & level & (np.hypot(*(d - along[:, None] * way).T) <= rows[:, 4] / 2.0 + NEAR)


def _in_room_wall(matrix, *wall) -> bool:
    m = np.asarray(matrix, float)
    return bool(in_walls(_wall_rows([wall]), m[:3, 3], m[:3, 1])[0])


def stands_in_a_room(prj, g) -> bool:
    """Does the door or window *g* stand in a wall of a room?"""
    return bool(prj.rooms) and bool(in_walls(wall_rows(prj.rooms), g.matrix[:3, 3], g.matrix[:3, 1]).any())


def groups_in_segments(prj, walls, designs=None) -> list:
    """Ids of the door and window groups standing in any of *walls* [(world segment, thickness, base_z, height)], each
    once, in the order of prj.groups."""
    designs, rows = wall_designs(prj) if designs is None else designs, _wall_rows(walls)
    return [g.id for g, _k, _v in designs if in_walls(rows, g.matrix[:3, 3], g.matrix[:3, 1]).any()]


def room_walls(room: rm.Room) -> list:
    """[(world segment, thickness, base_z, height)] of every wall of *room*."""
    return [(room.wall_segment(i), room.thickness, room.base_z, room.height) for i in range(len(room.outline))]


def room_openings(prj, room: rm.Room) -> list:
    """Ids of the door and window groups standing in *room*'s walls (a shared wall's are both rooms')."""
    return groups_in_segments(prj, room_walls(room))


def building_wall_groups(prj, b, p, q, n) -> list:
    """[(group id, key, axes, values)] of the doors and windows standing in Building *b*'s wall from *p* to *q* (plan
    points; *n* its outward normal): as stickers are found, on the edge within the design's depth, facing out, and
    between the building's base and top."""
    seg = LineString([tuple(p)[:2], tuple(q)[:2]])
    n = np.asarray(n, float)[:2]
    top = b.top_z if b.top_z is not None else b.roof_z
    out = []
    for g, key, vals in wall_designs(prj):
        m = np.asarray(g.matrix, float)
        o = m[:3, 3]
        facing = _unit_xy(-m[:3, 1])
        if facing is None or float(facing @ n) <= SQUARE:
            continue
        if seg.distance(Point(o[0], o[1])) <= float(vals["depth"]) + NEAR and b.base_z - NEAR <= o[2] <= top:
            out.append((g.id, key, m.copy(), vals))
    return out


def place_in_room_wall(prj, key: str, rid: int, edge: int, at: float, values=None, sill: float = 0.9,
                       textured: bool = True):
    """A door or window design in wall *edge* of room *rid*, its middle *at* metres along the wall's centre line from
    corner *edge*, on the wall's outside face; a door stands on the floor, a window *sill* metres above it. One undo
    step. Returns (group, model). Raises ValueError when it doesn't fit the wall."""
    from . import designs as ds

    d = ds.design(key)
    if d.place != "wall":
        raise ValueError(f"{d.name} is not a door or a window.")
    room = rm.find(prj.rooms, rid)
    if not 0 <= int(edge) < len(room.outline):
        raise ValueError(f"{room.name} has no such wall.")
    vals = d.values(values)
    seg = room.wall_segment(int(edge))
    length = math.dist(*seg)
    xs = ds.opening_shape(key, vals)
    half = room.thickness / 2.0
    z0 = room.base_z + (ds.THRESHOLD if d.category == "Doors" else float(sill))
    at = float(at)
    if (at + xs[:, 0].min() < half + ds.MARGIN - 1e-9 or at + xs[:, 0].max() > length - half - ds.MARGIN + 1e-9
            or z0 + xs[:, 1].max() > room.base_z + room.height - ds.MARGIN + 1e-9):
        raise ValueError(f"There's no room for that {d.name.lower()} there: make it smaller or move it along the "
                         "wall.")
    a = np.asarray(seg[0], float)
    u2 = (np.asarray(seg[1], float) - a) / length
    n2 = _seg_normal(seg)
    origin = np.array([*(a + at * u2 + half * n2), z0])
    axes = np.eye(4)
    axes[:3, 0], axes[:3, 1], axes[:3, 2], axes[:3, 3] = (*u2, 0.0), (*-n2, 0.0), (0.0, 0.0, 1.0), origin
    return ds._add_component(prj, d, vals, ds.build(key, vals), axes, textured=textured)


def group_pose(prj, gids) -> dict:
    """Project.item_pose of everything in groups *gids* (pass to move_groups). The pulls and stretches that use it move
    the holes in the walls themselves."""
    bids, mids = set(), set()
    for gid in gids:
        b, m = prj.group_items(gid)
        bids |= b
        mids |= m
    return prj.item_pose(bids, mids, holes=False)


def move_groups(prj, pose, vector) -> None:
    """Move what *pose* (group_pose) holds by the world *vector* (x, y[, z]) from where it was in the pose."""
    if not pose or not (pose.get("models") or pose.get("buildings") or pose.get("groups")):
        return
    a = np.eye(4)
    v = list(vector) + [0.0] * (3 - len(vector))
    a[:3, 3] = v[:3]
    prj._apply_transform(pose, a)


def deletable_groups(prj, gids) -> list:
    """The groups of *gids* that can be deleted: none of their things is locked (a locked layer or group)."""
    lb, lm = prj.locked_items()
    out = []
    for gid in gids:
        g = prj.group(gid)
        b, m = prj.group_items(gid)
        if g is not None and not g.locked and not (b & lb) and not (m & lm):
            out.append(gid)
    return out


def _delete_groups(prj, gids) -> None:
    """Delete the groups *gids* and everything in them (as Project.remove_items does) inside the undo step the
    caller already made: no undo step of its own."""
    bids, mids = set(), set()
    for gid in gids:
        b, m = prj.group_items(gid)
        bids |= b
        mids |= m
    mids = prj._with_attached(bids, mids)
    if not bids and not mids:
        return
    prj.attached = {m: b for m, b in prj.attached.items() if m not in mids and b not in bids}
    prj.buildings = [b for b in prj.buildings if b.id not in bids]
    prj.models = [m for m in prj.models if m.id not in mids]
    prj.stickers = [st for st in prj.stickers if st.building_id not in bids and st.model_id not in mids]
    for bid in bids:
        prj.building_textures.pop(bid, None)
        if hasattr(prj, "building_face_textures"):
            prj.building_face_textures.pop(bid, None)
    owned = set(prj._owned_dimensions(bids, mids))
    prj.dimensions = [d for i, d in enumerate(prj.dimensions) if i not in owned]
    prj._tidy_groups()
    if prj.building_mesh is not None:
        prj._rebuild()
    else:
        prj._refresh_stickers()


# --- Building walls: doors and windows follow Push/Pull --------------------------------------------------------------


def _recess_backs(solid, recesses, n) -> list:
    """Indices of *solid*'s vertices on the backs of the recesses of *recesses* [(key, axes, values)] (doors and
    windows pushed into a wall facing *n*)."""
    from . import designs as ds

    V = solid.vertices
    n = np.asarray(n, float)
    out = set()
    for key, axes, vals in recesses:
        o, u, z = axes[:3, 3], axes[:3, 0], axes[:3, 2]
        rel = V - o
        at = np.abs(rel @ n + float(vals["depth"])) < 1e-4
        if not at.any():
            continue
        shape = Polygon(ds.opening_shape(key, vals)).buffer(1e-3)
        for i in np.flatnonzero(at):
            if shape.covers(Point(float(rel[i] @ u), float(rel[i] @ z))):
                out.add(int(i))
    return sorted(out)


def _shifted(solid, idx, shift):
    from .solid import Solid

    V = np.array(solid.vertices, float)
    V[idx] += shift
    return Solid(V, solid.faces, solid.zones, solid.marks)


def push_wall_face(solid, f: int, distance: float, recesses):
    """*solid* with wall face *f* pushed out *distance* (in, when negative) as Solid.push_pull does, with the recesses
    of the doors and windows in it [(key, axes, values)] moving with the face whole (not stretched deeper)."""
    n = solid.normal(f)
    d = float(distance)
    if not recesses or abs(d) < 1e-9:
        return solid.push_pull(f, d)
    if d < 0:  # move the backs in first: the recess sides only ever get longer on the way
        backs = _recess_backs(solid, recesses, n)
        return _shifted(solid, backs, n * d).push_pull(f, d) if backs else solid.push_pull(f, d)
    out = solid.push_pull(f, d)
    backs = _recess_backs(out, recesses, n)
    return _shifted(out, backs, n * d) if backs else out


# --- rooms -------------------------------------------------------------------------------------------------------


def layer_block(prj, room) -> str | None:
    """"hidden" or "locked" when *room* is on a layer that is, else None."""
    lay = next((x for x in prj.layers if x.name == room.layer), None)
    if lay is None:
        return None
    if not lay.visible:
        return "hidden"
    return "locked" if lay.locked else None


def check_editable(prj, rooms, doing: str) -> None:
    """Refuse (RoomError) *doing* when one of *rooms* is on a hidden or locked layer."""
    for r in rooms:
        why = layer_block(prj, r)
        if why is not None:
            what = "show" if why == "hidden" else "unlock"
            raise rm.RoomError(f"can't {doing}: {r.name} is on the {why} layer \"{r.layer}\" ({what} it first)")


def plan_room(prj, a, b, mode: str = "new", base_z: float = 0.0, thickness: float = rm.DEFAULT_THICKNESS,
              angle: float | None = None):
    """rooms.room_plan for the project, refused when the room it adds to or cuts from is on a hidden or locked
    layer (the Room tool's preview uses it too)."""
    if angle is None:
        angle = float((prj.axes or {}).get("angle", 0.0) or 0.0)
    plan = rm.room_plan(prj.rooms, a, b, mode, thickness, angle=angle, base_z=base_z)
    if plan.target is not None:
        check_editable(prj, [rm.find(prj.rooms, plan.target)],
                       "add to that room" if plan.mode == "combine" else "cut that room")
    return plan


def add_room(prj, a, b, mode: str = "new", base_z: float = 0.0, thickness: float = rm.DEFAULT_THICKNESS,
             angle: float | None = None) -> RoomChange:
    """A room dragged from world point *a* to *b* (wall centre lines) at height *base_z*, on the current layer: new, or
    combined with / cut out of the room it overlaps (rooms.room_plan). One undo step; doors and windows in walls that
    are gone are deleted in it. Raises rooms.RoomError (a ValueError) with nothing changed."""
    plan = plan_room(prj, a, b, mode, base_z, thickness, angle)
    room = plan.room
    if plan.mode == "new":
        room = replace(room, layer=prj.current_layer)
    after = [room if r.id == room.id else r for r in plan.rooms]
    gone = []
    if plan.removed_walls:
        walls = [(seg, room.thickness, room.base_z, room.height) for seg in plan.removed_walls]
        gone = deletable_groups(prj, groups_in_segments(prj, walls))  # locked ones stay (and aren't listed)
    names = tuple(prj.group_label(gid) for gid in gone)
    prj.checkpoint()
    prj.rooms = after
    if gone:
        _delete_groups(prj, gone)
    return RoomChange(room, names)


def room_pose(prj) -> dict:
    """The rooms (and, once a wall is picked, the doors and windows in it) before a drag: pass it as *base* to
    pull_room_wall so the steps of a drag don't add up."""
    return {"rooms": tuple(prj.rooms)}


def _changed_walls_ok(prj, before, after, designs) -> None:
    """Refuse (RoomError) a pull that would leave a door or window of a shortened wall outside it: past the wall's
    inside face less the design margin at either end (the rule place_in_room_wall uses), where it couldn't be cut."""
    from . import designs as ds

    old = {r.id: r for r in before}
    for r in after:
        r0 = old.get(r.id)
        if r0 is None or r0.outline == r.outline:
            continue
        for i in range(len(r.outline)):
            s0, s1 = r0.wall_segment(i), r.wall_segment(i)
            l0, l1 = math.dist(*s0), math.dist(*s1)
            if l1 >= l0 - 1e-9:
                continue
            for g, key, vals in designs:
                if not _in_room_wall(g.matrix, s0, r0.thickness, r0.base_z, r0.height):
                    continue
                a, b = np.asarray(s1[0], float), np.asarray(s1[1], float)
                along = (b - a) / l1
                m = np.asarray(g.matrix, float)
                xs = ds.opening_shape(key, vals)[:, 0]
                u = m[:3, 0][:2]
                ends = [float((m[:3, 3][:2] + x * u - a) @ along) for x in (xs.min(), xs.max())]
                keep = r.thickness / 2.0 + ds.MARGIN
                if min(ends) < keep - 1e-6 or max(ends) > l1 - keep + 1e-6:
                    raise rm.RoomError(f"can't pull that far: a door or window in a wall of {r.name} would end up "
                                       "outside that wall")


def pull_room_wall(prj, rid: int, edge: int, distance: float, checkpoint: bool = True, base=None):
    """Pull wall *edge* of room *rid* by *distance* metres (positive: the room grows), with the walls it shares and
    the doors and windows standing in them. One undo step (none with checkpoint=False, for the steps of a drag with
    *base* from room_pose). Returns the wallpull.PullResult; raises rooms.RoomError with nothing changed."""
    base = room_pose(prj) if base is None else base
    rooms0 = list(base["rooms"])
    res = wallpull.pull(rooms0, int(rid), edge, distance)
    by_id0 = {r.id: r for r in rooms0}
    check_editable(prj, [by_id0[r_id] for r_id in dict.fromkeys(r_id for r_id, _i in res.plan.moves)],
                   "pull that wall")
    key = ("pull", int(rid), int(edge))
    if key not in base:  # the doors and windows in the moving walls, where they were when the drag started
        designs = wall_designs(prj)
        by_id = {r.id: r for r in rooms0}
        walls = [(seg, by_id[r_id].thickness, by_id[r_id].base_z, by_id[r_id].height)
                 for (r_id, _i), seg in zip(res.plan.moves, res.segments)]
        gids = groups_in_segments(prj, walls, designs)
        base[key] = (gids, group_pose(prj, gids), [d for d in designs if d[0].id not in gids])
    gids, pose, others = base[key]
    _changed_walls_ok(prj, rooms0, res.rooms, others)
    if checkpoint:
        prj.checkpoint()
    prj.rooms = list(res.rooms)
    if gids:
        move_groups(prj, pose, res.vector)
    return res


# --- 3D walls and floors --------------------------------------------------------------------------------------------


def _levels(rooms) -> list:
    """Rooms grouped by level (bases within rooms.LEVEL of the first of the group)."""
    out = []
    for r in sorted(rooms, key=lambda r: r.base_z):
        if out and abs(r.base_z - out[-1][0].base_z) < rm.LEVEL:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def _parts(geom) -> list:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and g.area > 1e-9]


def _opening_items(prj, rooms) -> list:
    """[(key, axes, values)] cutting each door and window standing in *rooms*' walls half the wall thickness in from
    each face (so it goes right through, with reveals on both sides)."""
    items = []
    for g, key, vals in wall_designs(prj):
        hit = None
        for r in rooms:
            for i in range(len(r.outline)):
                seg = r.wall_segment(i)
                if _in_room_wall(g.matrix, seg, r.thickness, r.base_z, r.height):
                    hit = (r, seg)
                    break
            if hit:
                break
        if hit is None:
            continue
        r, seg = hit
        m = np.asarray(g.matrix, float)
        nw = np.append(_seg_normal(seg), 0.0)
        c = np.array([seg[0][0], seg[0][1], 0.0])
        o = m[:3, 3]
        off = float((o - c) @ nw)
        u = m[:3, 0] / max(np.linalg.norm(m[:3, 0]), 1e-12)
        z = m[:3, 2] / max(np.linalg.norm(m[:3, 2]), 1e-12)
        half = dict(vals, depth=r.thickness / 2.0)
        for side in (1.0, -1.0):
            axes = np.eye(4)
            axes[:3, 0], axes[:3, 1], axes[:3, 2] = u, -side * nw, z
            axes[:3, 3] = o + (side * r.thickness / 2.0 - off) * nw
            items.append((key, axes, half))
    return items


def _drop_met_backs(solid):
    """*solid* without the pairs of faces that lie on each other facing opposite ways (two recess backs meeting in
    the middle of a wall): a hole through it."""
    from .solid import Solid

    seen = {}
    for k, face in enumerate(solid.faces):
        if len(face) == 1:
            seen.setdefault(frozenset(face[0]), []).append(k)
    drop = set()
    for ks in seen.values():
        for i in ks:
            for j in ks:
                if i < j and i not in drop and j not in drop and _reversed(solid.faces[i][0], solid.faces[j][0]):
                    drop |= {i, j}
    if not drop:
        return solid
    return Solid._cleaned(solid.vertices, [f for k, f in enumerate(solid.faces) if k not in drop])


def _reversed(a, b) -> bool:
    if len(a) != len(b) or a[0] not in b:
        return False
    r = list(reversed(b))
    k = r.index(a[0])
    return list(a) == r[k:] + r[:k]


def _joined(solids):
    from .solid import Solid

    V, F, at = [], [], 0
    for s in solids:
        V.append(s.vertices)
        F += [[[i + at for i in loop] for loop in face] for face in s.faces]
        at += len(s.vertices)
    return Solid(np.vstack(V) if V else np.zeros((0, 3)), F)


def rooms_solid(prj, rooms=None):
    """One Solid of every room's walls (shared walls once, doors and windows cut right through) and floor slabs, or
    None when there are no rooms."""
    from . import designs as ds
    from .solid import Solid

    if rooms is None:
        rooms = list(prj.rooms)
        hidden_storeys = [st for st in getattr(prj, "storeys", ()) if not st.visible]
        if hidden_storeys:
            from . import storeys as st_mod

            rooms = [r for r in rooms if not any(st_mod.room_on_storey(r, st) for st in hidden_storeys)]
    else:
        rooms = list(rooms)
    if not rooms:
        return None
    pieces = []
    for level in _levels(rooms):
        z0 = level[0].base_z
        floor = max(r.floor for r in level)
        slab = shapely.union_all([Polygon(r.to_world(rp.offset(list(r.outline), r.thickness / 2.0))) for r in level],
                                 grid_size=1e-7)
        if floor > 0:
            pieces += [Solid.from_prism(p, z0 - floor, z0) for p in _parts(slab)]
        by_height = {}
        for r in level:
            by_height.setdefault(round(r.height, 6), []).append(r)
        for h, rs in sorted(by_height.items()):
            walls = [Solid.from_prism(p, z0, z0 + h) for p in _parts(rm.wall_bands(rs))]
            if not walls:
                continue
            items = _opening_items(prj, rs)
            for w in walls:
                if items:
                    w = _drop_met_backs(ds.cut_openings(w, items)[0])
                pieces.append(w)
    return _joined(pieces) if pieces else None


def rooms_mesh(prj, rooms=None):
    """The rooms' walls and floors (rooms_solid) as a pyvista PolyData of triangles, or None when there are none."""
    s = rooms_solid(prj, rooms)
    if s is None or not s.faces:
        return None
    import pyvista as pv

    v, f, _owner = s.triangles()
    cells = np.column_stack([np.full(len(f), 3), f]).ravel()
    return pv.PolyData(v, cells)


# --- saving ------------------------------------------------------------------------------------------------------------


def rooms_to_doc(rooms) -> list:
    return [rm.to_dict(r) for r in rooms]


def rooms_from_doc(items) -> list:
    """Rooms from project.json's "rooms" (entries that can't be read are left out)."""
    out = []
    if not isinstance(items, list):
        return out
    ids = set()
    for d in items:
        try:
            r = rm.from_dict(d)
        except (KeyError, TypeError, ValueError, IndexError, rp.RectPolyError):
            continue
        if r.id not in ids and len(r.outline) >= 4:
            ids.add(r.id)
            out.append(r)
    return out
