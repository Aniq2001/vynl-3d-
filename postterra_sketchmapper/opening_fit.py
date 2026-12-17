"""Doors, windows and other things stretched to the opening or wall panel they go into, and things that stay on their
wall when they are moved (no Qt; the window part is ui/shape_tools.py).

Glue needs nothing new in the file: a component copy sits on a face with the side its ``glue_axis`` names. An unglued
copy has the axis (0, 0, 0): it stays where it is, moves freely and cuts no opening."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon, box

Z = np.array([0.0, 0.0, 1.0])
ON_WALL = 0.02  # m: this near a face a thing sits on it


@dataclass
class Place:
    """A rectangle on a wall: *corner* is its low left corner seen from outside."""

    bid: int
    corner: np.ndarray
    right: np.ndarray
    up: np.ndarray
    n: np.ndarray  # out of the wall
    w: float
    h: float
    kind: str  # "hole", "recess" or "panel"
    exact: bool  # is it really a rectangle? else the box round it


def wall_axes(n) -> tuple | None:
    """(right, up) on a face seen from outside; None for level faces."""
    n = np.asarray(n, float)
    up = Z - n * n[2]
    if np.linalg.norm(up) < 0.2:
        return None
    up = up / np.linalg.norm(up)
    right = np.cross(up, n)
    return right / np.linalg.norm(right), up


def _box(points, n, o, axes) -> tuple:
    d = np.asarray(points, float) - o
    q = np.column_stack([d @ axes[0], d @ axes[1]])
    poly = Polygon(q)
    lo, hi = q.min(axis=0), q.max(axis=0)
    return poly, lo, hi


def _place(bid, points, n, kind) -> Place | None:
    axes = wall_axes(n)
    if axes is None:
        return None
    o = np.asarray(points, float).mean(axis=0)
    poly, lo, hi = _box(points, n, o, axes)
    w, h = hi - lo
    if min(w, h) < 0.02:
        return None
    return Place(int(bid), o + lo[0] * axes[0] + lo[1] * axes[1], *axes, np.asarray(n, float), float(w), float(h), kind,
                 abs(poly.area - w * h) < 0.02 * w * h)


def place_under(prj, eye, way, bid=None, pos=None, normal=None, hidden=()) -> Place | None:
    """What a click means: the line of sight from *eye* along *way*, and what it hit (building *bid* at *pos*). A hole
    in a wall that the line goes through first, the back of a recess, else the flat panel hit."""
    eye, way = np.asarray(eye, float), np.asarray(way, float)
    way = way / np.linalg.norm(way)
    reach = np.inf if pos is None else float((np.asarray(pos, float) - eye) @ way)
    best = None
    for b in prj.buildings:
        if b.id in hidden:
            continue
        s = prj.view_solid(b.id)
        for f, face in enumerate(s.faces):
            if len(face) < 2:
                continue
            n = s.normal(f)
            down = float(n @ way)
            if down > -1e-6:
                continue
            at = s.vertices[face[0][0]]
            t = float((at - eye) @ n) / down
            if not 0 < t < reach - 1e-6 or (best is not None and t >= best[0]):
                continue
            axes = wall_axes(n)
            if axes is None:
                continue
            p = eye + way * t
            q = Point(float((p - at) @ axes[0]), float((p - at) @ axes[1]))
            for hole in face[1:]:
                if _box(s.vertices[list(hole)], n, at, axes)[0].buffer(1e-6).contains(q):
                    best = (t, b.id, s.vertices[list(hole)][::-1], n)
    back = None
    if bid is not None and prj.building(bid) is not None:
        s = prj.view_solid(bid)
        f = s.face_at(pos, normal, tol=0.1)
        if f is not None:
            back = _place(bid, s.vertices[list(s.faces[f][0])], s.normal(f), "panel")
    if best is None:
        return back
    hole = _place(best[1], best[2], best[3], "hole")
    if hole is None:
        return back
    if back is not None and back.bid == hole.bid and back.n @ hole.n > 0.999 and abs(back.w - hole.w) < 0.02 \
            and abs(back.h - hole.h) < 0.02:
        back.kind = "recess"
        return back
    return hole


def _frame(prj, bids, mids, group, place: Place) -> np.ndarray:
    """The thing's own axes: columns right, up, out and its origin."""
    a = np.eye(4)
    axis = None if group is None else np.asarray(group.glue_axis, float)
    if group is not None and np.linalg.norm(axis) > 1e-9:
        m = group.matrix[:3, :3]
        out = m @ axis
        out = out / np.linalg.norm(out)
        axes = wall_axes(out)
        if axes is not None:
            a[:3, 0], a[:3, 1], a[:3, 2], a[:3, 3] = axes[0], axes[1], out, group.matrix[:3, 3]
            return a
    if group is not None:
        m = group.matrix[:3, :3]
    else:
        m = prj.model(mids[0]).matrix[:3, :3] if len(mids) == 1 else np.eye(3)
    level = [v / np.linalg.norm(v) for v in m.T if np.linalg.norm(v) > 1e-9 and abs(v[2]) < 0.2 * np.linalg.norm(v)]
    level = level or [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
    P = prj._items_points(bids, mids)
    out = min(level, key=lambda v: float(np.ptp(P @ v)))  # a door is thin from front to back
    out = np.array([out[0], out[1], 0.0]) / np.linalg.norm(out[:2])
    if out @ place.n < 0:
        out = -out
    axes = wall_axes(out)
    a[:3, 0], a[:3, 1], a[:3, 2] = axes[0], axes[1], out
    deep = P @ out
    a[:3, 3] = out * (deep.max() if place.kind == "hole" else deep.min())  # flush in a hole, on top of a panel
    return a


def _pack_of(prj, bids, mids):
    """The one group the things are (or None for a single model); ValueError for anything else."""
    from . import lines3d as ln

    if not bids and len(mids) == 1 and prj.group(prj.owner_of("model", mids[0])) is None:
        if ln.is_lines(prj.model(mids[0])):
            raise ValueError("3D lines cannot be a door or a window.")
        return None
    for g in prj.groups:
        b, m = prj.group_items(g.id)
        if set(b) == set(bids) and set(m) == set(mids):
            return g
    raise ValueError("Select one door, window, model or group first, then click the opening.")


def fit(prj, bids, mids, place: Place) -> dict:
    """The thing stretched in width and height to *place* and put there (its depth stays). One undo step.
    {"w", "h", "kind", "exact"}."""
    bids, mids = sorted(bids), sorted(mids)
    if bids:
        raise ValueError("Buildings are not stretched into openings: make it into a model first (Tools › Faces and "
                         "Edges).")
    if not mids:
        raise ValueError("Select a door, a window or another model first, then click the opening.")
    if set(mids) & set(prj.locked_items()[1]):
        raise ValueError("It is locked (its tag or its group): unlock it first.")
    g = _pack_of(prj, bids, mids)
    a = _frame(prj, bids, mids, g, place)
    back = np.linalg.inv(a)
    P = prj._items_points(bids, mids, cap=2_000_000)
    q = P @ back[:3, :3].T + back[:3, 3]
    lo, hi = q.min(axis=0), q.max(axis=0)
    if min(hi[0] - lo[0], hi[1] - lo[1]) < 1e-6:
        raise ValueError("It has no width or no height to stretch.")
    k = np.diag([place.w / (hi[0] - lo[0]), place.h / (hi[1] - lo[1]), 1.0, 1.0])
    k[:2, 3] = -lo[:2] * np.diag(k)[:2]
    to = np.eye(4)
    to[:3, 0], to[:3, 1], to[:3, 2], to[:3, 3] = place.right, place.up, place.n, place.corner
    base = prj.item_pose(bids, mids)
    prj.checkpoint()
    prj._apply_transform(base, to @ k @ back)
    return {"w": place.w, "h": place.h, "kind": place.kind, "exact": place.exact}


# ---------------------------------------------------------------------------------------------- glue
def group_of(prj, bids, mids):
    """The component copy that the things are, or None."""
    for g in prj.groups:
        if g.is_component:
            b, m = prj.group_items(g.id)
            if set(b) == set(bids) and set(m) == set(mids):
                return g
    return None


def _out(g) -> np.ndarray | None:
    n = g.matrix[:3, :3] @ np.asarray(g.glue_axis, float)
    size = float(np.linalg.norm(n))
    return None if size < 1e-9 else n / size


def wall_of(prj, g, reach: float = ON_WALL) -> tuple | None:
    """(building, outward normal, how far off) of the wall or roof that group *g* sits on (within *reach*)."""
    n = _out(g)
    if n is None:
        return None
    p = np.asarray(g.matrix[:3, 3], float)
    own, mids = prj.group_items(g.id)
    P = prj._items_points(own, mids)
    P = np.vstack([P, p]) if len(P) else p[None]
    best = None
    for b in prj.buildings:
        if b.id in own:
            continue
        s = prj.view_solid(b.id)
        lo, hi = s.bounds
        if np.any(P.max(axis=0) < lo - reach - 0.1) or np.any(P.min(axis=0) > hi + reach + 0.1):
            continue
        for f in np.flatnonzero(s.normals() @ n > 0.99):
            poly, o, u, v = s.polygon2d(int(f))
            m = s.normal(int(f))
            d = p - o
            off = float(d @ m)
            if abs(off) > reach or (best is not None and abs(off) >= abs(best[2])):
                continue
            flat = np.column_stack([(P - o) @ u, (P - o) @ v])
            if Polygon(poly.exterior).buffer(0.01).intersects(box(*flat.min(axis=0), *flat.max(axis=0))):
                best = (b.id, m, off)
    return best


def glued_normal(prj, bids, mids) -> np.ndarray | None:
    """When the things are one component copy that sticks to the wall or sloping roof it sits on: its normal. (What
    stands on a flat roof or a floor goes anywhere.)"""
    g = group_of(prj, bids, mids)
    d = None if g is None else prj.definition(g.definition)
    if d is None or d.glue == "none":
        return None
    found = wall_of(prj, g)
    return None if found is None or found[1][2] > 0.95 else found[1]


def along(delta, normal) -> np.ndarray:
    """A move kept on the face with *normal*."""
    d = np.asarray(delta, float)
    return d - normal * float(d @ normal)


def unglue(prj, bids, mids) -> int:
    """The chosen component copies let go of their face. One undo step; how many."""
    rows = [g for g in _copies(prj, bids, mids) if _out(g) is not None and prj.definition(g.definition).glue != "none"]
    if not rows:
        raise ValueError("Nothing here is glued to a face. Doors, windows and components with a Glue to setting are.")
    prj.checkpoint()
    for g in rows:
        g.glue_axis = (0.0, 0.0, 0.0)
    _redo_openings(prj)
    return len(rows)


def glue(prj, bids, mids) -> int:
    """The chosen component copies stick again to the face beside them (within 1 m: they are moved onto it)."""
    rows = _copies(prj, bids, mids)
    rows = [g for g in rows if prj.definition(g.definition).glue != "none"]
    if not rows:
        raise ValueError("Select a placed door or window, or a component copy with a Glue to setting (Components "
                         "panel). A plain model or group: make it a component first.")
    done = []
    was = {g.id: g.glue_axis for g in rows}
    for g in rows:
        sides = [g.glue_axis] if _out(g) is not None else \
            [prj._glue_axis_of(prj.definition(g.definition)), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)]
        rows_of = []
        for g.glue_axis in sides:
            w = wall_of(prj, g, 1.0)
            if w is not None:
                rows_of.append((abs(w[2]), g.glue_axis, w))
        best = min(rows_of, key=lambda r: r[0], default=(0.0, was[g.id], None))
        g.glue_axis = best[1]
        done.append((g, best[2]))
    now = {g.id: g.glue_axis for g in rows}
    for g in rows:
        g.glue_axis = was[g.id]
    done = [(g, w) for g, w in done if w is not None]
    if not done:
        raise ValueError("There is no wall or face behind it within 1 m: move it nearer first.")
    prj.checkpoint()
    for g, (_bid, n, off) in done:
        g = prj.group(g.id)
        g.glue_axis = now[g.id]
        if abs(off) > 1e-9:
            b, m = prj.group_items(g.id)
            prj.move_items(b, m, *(-n * off), checkpoint=False)
    _redo_openings(prj)
    return len(done)


def _copies(prj, bids, mids) -> list:
    out = []
    for g in prj.groups:
        if g.is_component:
            b, m = prj.group_items(g.id)
            if (b or m) and set(b) <= set(bids) and set(m) <= set(mids):
                out.append(g)
    return out


def _redo_openings(prj):
    if prj.building_mesh is not None:
        prj._rebuild()
