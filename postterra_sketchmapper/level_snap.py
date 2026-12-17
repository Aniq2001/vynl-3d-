"""Level snap: SketchUp's inference along a drag line, for Push/Pull and Move (pure geometry, no Qt).

* **Point to snap**: while a face, an edge or an item is dragged along a line, the point pointed at (a corner, an
  edge's middle, an edge across the drag, a face parallel to the dragged one) gives the drag its level:
  ``level_along(pos, direction, point)``.
* **Magnet**: a parallel face near the dragged face (or the moving items) pulls it flush when it comes within a few
  pixels (``magnet_level``); only faces near it count (``near_faces``), so a whole city does not pull.
* **Flush slide**: a building slid sideways goes flush with a neighbour's parallel wall (``flush_slide``).

The window side (picking, the dotted line, the status note) is ui/level_snap_tools.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

PARALLEL_DEG = 1.0  # two faces are parallel (either way round) within this
EDGE_MIN_DEG = 60.0  # an edge counts as a target only when it crosses the drag line by more than this
MAGNET_PX = 8.0  # the magnet / flush pull, in screen pixels
NEAR_REACH_M = 1.0  # magnet / flush candidates: outlines (seen along the drag line) within this of the moving ones
SLIDE_MAX_DEG = 60.0  # a horizontal move keeps its inferred direction for a flush only within this of the wall normal
POINT_KINDS_2D = frozenset({"end", "mid", "int", "cen"})  # 2D move inferences that win over a flush slide


@dataclass(frozen=True)
class LevelTarget:
    """What the cursor points at during a line drag: its point gives the drag's level."""

    point: np.ndarray
    kind: str  # "endpoint" | "midpoint" | "intersection" | "center" | "guide" | "on_edge" | "on_face"
    label: str  # "Endpoint", "On Face", ...
    owner: str  # "Building #2", a model's name ...


@dataclass(frozen=True)
class FlushFace:
    """A flat face the magnet can pull to: a point on it, its unit normal and its outer outline (N, 3)."""

    point: np.ndarray
    normal: np.ndarray
    outline: np.ndarray
    owner: str
    name: str = ""
    key: tuple = ()


def _unit(v) -> np.ndarray | None:
    v = np.asarray(v, float).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else None


def level_along(pos, direction, point) -> float:
    """How far along *direction* (in its own units) from *pos* the point's level is."""
    d = np.asarray(direction, float)
    return float(np.dot(np.asarray(point, float) - np.asarray(pos, float), d) / np.dot(d, d))


def is_parallel(normal, direction, tol_deg: float = PARALLEL_DEG) -> bool:
    """Is *normal* along *direction*, either way round, within *tol_deg*?"""
    a, b = _unit(normal), _unit(direction)
    if a is None or b is None:
        return False
    return abs(float(np.dot(a, b))) >= math.cos(math.radians(tol_deg))


def edge_crosses(a, b, direction, min_deg: float = EDGE_MIN_DEG) -> bool:
    """Does the edge a–b cross the drag line by more than *min_deg* (so it gives a near-constant level)?"""
    e, d = _unit(np.asarray(b, float) - np.asarray(a, float)), _unit(direction)
    if e is None or d is None:
        return False
    return abs(float(np.dot(e, d))) < math.cos(math.radians(min_deg))


def _near_any(pts: np.ndarray, drop: np.ndarray) -> np.ndarray:
    if len(pts) == 0 or len(drop) == 0:
        return np.zeros(len(pts), bool)
    from scipy.spatial import cKDTree

    d, _i = cKDTree(drop).query(pts, k=1, p=np.inf, distance_upper_bound=2e-6)
    return d <= 1e-6  # (a round face has hundreds of corners and a city tens of thousands of points)


def _keep_owners(owners: tuple, keep: np.ndarray) -> tuple:
    return tuple(o for o, k in zip(owners, keep) if k) if len(owners) == len(keep) else owners


def _on_face(pts: np.ndarray, ring) -> np.ndarray:
    """Which of *pts* lie on the flat polygon *ring* (its inside or its outline)."""
    if ring is None or len(pts) == 0:
        return np.zeros(len(pts), bool)
    import shapely
    from shapely.geometry import Polygon

    from .solid import face_axes

    ring = np.asarray(ring, float).reshape(-1, 3)
    n = _unit(np.cross(ring[1] - ring[0], ring[2] - ring[0])) if len(ring) >= 3 else None
    if n is None:
        return np.zeros(len(pts), bool)
    rel = pts - ring[0]
    on_plane = np.abs(rel @ n) <= 1e-6
    u, v = face_axes(n)
    poly = Polygon(np.column_stack([(ring - ring[0]) @ u, (ring - ring[0]) @ v])).buffer(1e-6)
    inside = shapely.contains_xy(poly, rel @ u, rel @ v)
    return on_plane & np.asarray(inside, bool)


def crossing_scene(snap, direction, min_deg: float = EDGE_MIN_DEG, drop_points=(), drop_face=None):
    """A copy of the pinpoint scene (pinpoint3d.SceneSnap3D) for a drag along *direction*: only edges that cross it;
    none of *drop_points* (the points being moved, in order round), the middles of their sides, nor the edges touching them; and
    nothing on *drop_face* (the dragged face's outline: its corners, edge middles and centre move with it)."""
    drop = np.asarray(drop_points, float).reshape(-1, 3)
    pair_mids = ((drop + np.roll(drop, -1, axis=0)) / 2.0).reshape(-1, 3) if len(drop) > 1 else np.zeros((0, 3))
    ends = np.asarray(snap.endpoints, float).reshape(-1, 3)
    mids = np.asarray(snap.midpoints, float).reshape(-1, 3)
    cens = np.asarray(snap.centers, float).reshape(-1, 3)
    A = np.asarray(snap.edges_a, float).reshape(-1, 3)
    B = np.asarray(snap.edges_b, float).reshape(-1, 3)
    keep_e = ~(_near_any(ends, drop) | _on_face(ends, drop_face))
    keep_m = ~(_near_any(mids, np.vstack([drop, pair_mids])) | _on_face(mids, drop_face))
    keep_c = ~_on_face(cens, drop_face)
    d = _unit(direction)
    E = B - A
    L = np.linalg.norm(E, axis=1)
    keep_edges = L > 1e-12
    if d is not None and len(A):
        cos = np.abs(E @ d) / np.where(keep_edges, L, 1.0)
        keep_edges &= cos < math.cos(math.radians(min_deg))
    else:
        keep_edges &= False
    if len(A):
        keep_edges &= ~(_near_any(A, drop) | _near_any(B, drop) | _on_face(A, drop_face) | _on_face(B, drop_face))
    return replace(
        snap,
        endpoints=ends[keep_e], endpoint_owners=_keep_owners(snap.endpoint_owners, keep_e),
        midpoints=mids[keep_m], midpoint_owners=_keep_owners(snap.midpoint_owners, keep_m),
        centers=cens[keep_c], center_owners=_keep_owners(snap.center_owners, keep_c),
        edges_a=A[keep_edges], edges_b=B[keep_edges], edge_owners=_keep_owners(snap.edge_owners, keep_edges),
    )


def drop_owners(snap, owners):
    """A copy of the pinpoint scene without anything owned by *owners* (e.g. {("b", 3), ("m", 7)}: moving items)."""
    owners = {tuple(o) for o in owners}
    if not owners:
        return snap
    out = {}
    for pts, own in (("endpoints", "endpoint_owners"), ("midpoints", "midpoint_owners"), ("centers", "center_owners"),
                     ("guide_pts", "guide_owners")):
        arr, ow = np.asarray(getattr(snap, pts), float).reshape(-1, 3), tuple(getattr(snap, own))
        if len(ow) != len(arr):
            continue
        keep = np.array([o is None or tuple(o) not in owners for o in ow], bool)
        out[pts], out[own] = arr[keep], _keep_owners(ow, keep)
    A, B = np.asarray(snap.edges_a, float).reshape(-1, 3), np.asarray(snap.edges_b, float).reshape(-1, 3)
    ow = tuple(snap.edge_owners)
    if len(ow) == len(A):
        keep = np.array([o is None or tuple(o) not in owners for o in ow], bool)
        out["edges_a"], out["edges_b"], out["edge_owners"] = A[keep], B[keep], _keep_owners(ow, keep)
    return replace(snap, **out)


def accept_face_hit(hit_pos, hit_normal, pos, direction, t_now, tol_deg: float = PARALLEL_DEG,
                    eps: float = 1e-3) -> bool:
    """A face picked under the cursor counts as a target: parallel to the dragged face, and not the dragged face
    itself where it is now (its level along the drag is *t_now*)."""
    if not is_parallel(hit_normal, direction, tol_deg):
        return False
    return abs(level_along(pos, direction, hit_pos) - float(t_now)) > eps


def solid_faces(solid, owner: str, key_prefix: tuple = (), skip=()) -> list[FlushFace]:
    """Every face of a solid.Solid as a FlushFace (its outer loop as the outline), but those in *skip*."""
    skip = {int(i) for i in skip}
    N = solid.normals()
    out = []
    for f in range(len(solid.faces)):
        if f in skip:
            continue
        ring = np.array(solid.loop_points(f, 0), float)
        if len(ring) < 3:
            continue
        n = np.array(N[f], float)
        out.append(FlushFace(ring[0], n, ring, owner, "Roof" if n[2] > 0.99 else "", (*key_prefix, f)))
    return out


def box_faces(lo, hi, owner: str, key_prefix: tuple = ()) -> list[FlushFace]:
    """The six faces of the axis-aligned box lo–hi (a model's bounds)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    out = []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        for side, at in ((-1.0, lo[axis]), (1.0, hi[axis])):
            ring = np.zeros((4, 3))
            ring[:, axis] = at
            ring[:, a] = (lo[a], hi[a], hi[a], lo[a])
            ring[:, b] = (lo[b], lo[b], hi[b], hi[b])
            n = np.zeros(3)
            n[axis] = side
            out.append(FlushFace(ring[0], n, ring, owner, "Roof" if axis == 2 and side > 0 else "",
                                 (*key_prefix, 2 * axis + (side > 0))))
    return out


def _seen_along(outline, axes, shift=None):
    """The outline projected onto the plane across the drag line (axes u, v), as a Shapely geometry."""
    from shapely.geometry import LineString, Point, Polygon

    p = np.asarray(outline, float)
    if shift is not None:
        p = p + np.asarray(shift, float)
    u, v = axes
    xy = np.column_stack([p @ u, p @ v])
    uniq = np.unique(np.round(xy, 9), axis=0)
    if len(uniq) == 1:
        return Point(uniq[0])
    poly = Polygon(xy)
    if poly.is_valid and poly.area > 1e-9:
        return poly
    return LineString(xy).envelope if len(uniq) > 2 else LineString(uniq)


def near_faces(faces, moving, direction, reach: float = NEAR_REACH_M, tol_deg: float = PARALLEL_DEG) -> list:
    """The faces of *faces* parallel to the drag line's crossing plane (normal along *direction*) whose outlines,
    seen along *direction*, come within *reach* of the outline of any of the *moving* faces."""
    from shapely import STRtree

    from .solid import face_axes

    d = _unit(direction)
    if d is None or not moving:
        return []
    axes = face_axes(d)
    cands = [f for f in faces if is_parallel(f.normal, d, tol_deg)]
    if not cands:
        return []
    shapes = [_seen_along(f.outline, axes) for f in cands]
    tree = STRtree(shapes)
    found = set()
    for m in moving:
        g = _seen_along(m.outline, axes)
        for i in tree.query(g.buffer(reach)):
            if shapes[int(i)].distance(g) <= reach + 1e-9:
                found.add(int(i))
    return [cands[i] for i in sorted(found)]


def magnet_level(faces, pos, direction, t: float, tol_m: float, offsets=(0.0,), skip_zero: bool = True):
    """(t, face) the drag snaps to so a moving face (at *offsets* along the drag from *pos*) is flush with one of
    *faces*, the nearest to *t* within *tol_m*; None when none is near. With *skip_zero*, never where it started."""
    best = None
    for f in faces:
        lvl = level_along(pos, direction, f.point)
        for o in offsets:
            tf = lvl - float(o)
            if skip_zero and abs(tf) < 1e-6:
                continue
            gap = abs(tf - float(t))
            if gap <= tol_m and (best is None or gap < best[0]):
                best = (gap, tf, f)
    return None if best is None else (best[1], best[2])


def flush_slide(delta_xy, line_dir, moving_walls, walls, tol_for, reach: float = NEAR_REACH_M,
                max_deg: float = SLIDE_MAX_DEG):
    """A horizontal move *delta_xy* nudged so a wall of the moving items is flush with a parallel wall nearby:
    (new delta, wall) or None. Free (*line_dir* None): straight across the wall. Along an inferred *line_dir*: the
    distance along it, when it is within *max_deg* of the wall's normal. *tol_for(n)*: the pull in metres across n."""
    from .solid import face_axes

    delta = np.asarray(delta_xy, float)[:2]
    u = None if line_dir is None else _unit(np.asarray(line_dir, float)[:2])
    if line_dir is not None and u is None:
        return None
    shift = np.array([delta[0], delta[1], 0.0])
    best = None
    for w in walls:
        n = _unit(np.asarray(w.normal, float)[:2])
        if n is None or abs(float(w.normal[2])) >= 0.1:
            continue
        n3 = np.array([n[0], n[1], 0.0])
        axes = face_axes(n3)
        tol = float(tol_for(n3))
        seen_w = None
        for mw in moving_walls:
            if abs(float(mw.normal[2])) >= 0.1 or not is_parallel(mw.normal, w.normal):
                continue
            g = float(np.dot(np.asarray(w.point, float)[:2] - (np.asarray(mw.point, float)[:2] + delta), n))
            if abs(g) > tol or (best is not None and abs(g) >= best[0]):
                continue
            if u is None:
                cand = delta + g * n
            else:
                c = float(np.dot(u, n))
                if abs(c) < math.cos(math.radians(max_deg)):
                    continue
                cand = delta + (g / c) * u
            seen_w = seen_w if seen_w is not None else _seen_along(w.outline, axes)
            if _seen_along(mw.outline, axes, shift).distance(seen_w) > reach + 1e-9:
                continue
            best = (abs(g), cand, w)
    return None if best is None else (best[1], best[2])


def ray_hits_polygon(o, ray, ring) -> float | None:
    """How far (metres) along the ray from *o* it goes through the flat polygon *ring* (N, 3), or None."""
    from shapely.geometry import Point, Polygon

    from .solid import face_axes

    ring = np.asarray(ring, float).reshape(-1, 3)
    r = _unit(ray)
    if r is None or len(ring) < 3:
        return None
    n = np.cross(ring[1] - ring[0], ring[2] - ring[0])
    for i in range(2, len(ring)):  # a normal from the first corners that do not line up
        if np.linalg.norm(n) > 1e-12:
            break
        n = np.cross(ring[i] - ring[0], ring[(i + 1) % len(ring)] - ring[0])
    n = _unit(n)
    if n is None:
        return None
    denom = float(np.dot(n, r))
    if abs(denom) < 1e-9:
        return None
    s = float(np.dot(ring[0] - np.asarray(o, float), n)) / denom
    if s <= 0:
        return None
    q = np.asarray(o, float) + s * r
    u, v = face_axes(n)
    poly = Polygon(np.column_stack([(ring - ring[0]) @ u, (ring - ring[0]) @ v]))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return s if poly.buffer(1e-9).contains(Point(float((q - ring[0]) @ u), float((q - ring[0]) @ v))) else None


def with_level_note(msg: str, note: str | None) -> str:
    """*msg* with the snap's note before its typing hint (`` · type ...``), else at its end."""
    if not note:
        return msg
    i = msg.find(" · type")
    return f"{msg} · {note}" if i < 0 else f"{msg[:i]} · {note}{msg[i:]}"
