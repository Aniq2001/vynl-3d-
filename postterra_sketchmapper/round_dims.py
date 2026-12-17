"""Radius, Diameter and Angle dimensions (no Qt; ui/measure_make.py is their mouse and menu). They live in
Project.dimensions beside the straight ones (dimensions.py), so drawing, picking, erasing, undo and the project file
are the same.

- Radius: "a" the centre, "b" a point of the circle, text "R <>". Diameter: "a" and "b" across the circle,
  text "Ø <>". Both are whole straight dimensions too: a version of the app that knows nothing of them still shows
  them right. "kind" is only there so that they follow a building whose round wall changes.
- Angle: "a" and "b" the ends of its arc, "c" the corner, "sides" a point on each side, "kind" "angle". These keys
  need this module, which adds them to dimensions.py's functions (install(), run when it is imported).
"""
from __future__ import annotations

import functools
import math

import numpy as np

from . import dimensions as dims
from . import dims_follow

KINDS = ("radius", "diameter", "angle")
MAX_TURN = 46.0  # degrees between two sides of a round edge (a regular octagon is the coarsest circle)
MIN_POINTS = 4  # corners of an arc, at least
ALIKE = 1.35  # the sides of an arc differ in length by this factor at most (its two end sides may be shorter)
FIT_SHARE = 0.005  # the corners lie this close to the circle, as a share of its radius
ROUGH_SHARE = 0.06  # a whole ring this close to a circle counts as round (an outline found in a scan)
ARC_SHARE = 0.5  # the angle's arc sits this far along its shorter side
MAX_TRIANGLES = 40000  # round edges are not looked for in a model with more


# ---------------------------------------------------------------------------------------------- circles
def fit_circle(points, normal=None) -> tuple:
    """(centre, radius, unit normal, largest miss) of the circle that fits 3D *points* best (least squares)."""
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) < 3:
        raise ValueError("A circle needs three points.")
    o = P.mean(axis=0)
    Q = P - o
    _u, s, vt = np.linalg.svd(Q, full_matrices=False)
    if s[0] < 1e-9 or s[1] < 1e-7 * s[0]:
        raise ValueError("Those points are on a straight line.")
    n = vt[2] if normal is None else np.asarray(normal, float) / np.linalg.norm(normal)
    u = vt[0] - np.dot(vt[0], n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    x, y = Q @ u, Q @ v
    size = float(np.hypot(x, y).max())
    x, y = x / size, y / size
    (cx, cy, k), *_ = np.linalg.lstsq(np.column_stack([x, y, np.ones(len(x))]), (x * x + y * y), rcond=None)
    cx, cy = cx / 2.0, cy / 2.0
    r = math.sqrt(max(k + cx * cx + cy * cy, 0.0))
    if not math.isfinite(r) or r > 1e5:
        raise ValueError("Those points are on a straight line.")
    miss = float(np.abs(np.hypot(x - cx, y - cy) - r).max()) * size
    return o + (cx * u + cy * v) * size, r * size, n, max(miss, float(np.abs(Q @ n).max()))


def _turns(P, closed: bool) -> np.ndarray:
    """Signed-in-plane turn (degrees, 0..180) at each corner between the side before and the side after it."""
    d = np.roll(P, -1, axis=0) - P
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    d = d / length[:, None]
    before = np.roll(d, 1, axis=0)
    t = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", before, d), -1.0, 1.0)))
    if not closed:
        t[0] = t[-1] = 180.0
    return t


def _clean(ring) -> np.ndarray:
    """The ring's corners without repeats and without points in the middle of a straight side."""
    P = np.asarray(ring, float).reshape(-1, 3)
    if len(P) > 1 and np.linalg.norm(P[0] - P[-1]) < 1e-9:
        P = P[:-1]
    if len(P) < 3:
        return P
    P = P[np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1) > 1e-7]
    return P[_turns(P, True) > 0.05] if len(P) >= 3 else P


def arcs_of_ring(ring) -> list:
    """The round parts of a closed ring of 3D corners: [(corners in order, whole circle?)]. Round: at least
    MIN_POINTS corners, each side turning a little the same way, sides alike in length (the first and the last may
    be shorter), all on one circle."""
    P = _clean(ring)
    n = len(P)
    if n < MIN_POINTS:
        return []
    side = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    d = np.roll(P, -1, axis=0) - P
    up = np.cross(np.roll(d, 1, axis=0), d)
    newell = np.cross(P, np.roll(P, -1, axis=0)).sum(axis=0)
    way = np.sign(up @ newell)
    turn = _turns(P, True)
    bend = turn <= MAX_TURN

    def fits(idx) -> bool:
        pts = P[idx]
        try:
            _c, r, _n, miss = fit_circle(pts)
        except ValueError:
            return False
        return miss <= max(1e-3, FIT_SHARE * r)

    if n >= 6 and bend.all() and len(set(way.tolist())) == 1 and side.max() <= 1.6 * side.min() \
            and fits(np.arange(n)):
        return [(P, True)]
    out, used = [], set()
    for s in range(n):  # grow both ways from each side (corner s to s + 1)
        if s in used:
            continue
        idx, full = [s, (s + 1) % n], 1
        for end in (1, -1):
            while len(idx) < n:
                k = idx[-1] if end == 1 else idx[0]  # the corner the next side turns at
                new = (k + end) % n
                new_side = side[k] if end == 1 else side[new]
                if not bend[k] or (len(idx) > 2 and way[k] != way[idx[1]]) \
                        or new_side > ALIKE * side[s]:
                    break
                cand = idx + [new] if end == 1 else [new] + idx
                if not fits(cand):
                    break
                idx = cand
                if new_side < side[s] / ALIKE:  # a shorter side ends the arc
                    break
                full += 1
        if len(idx) >= MIN_POINTS and full >= 2:
            used.update(idx[:-1])
            out.append((P[idx], False))
    return out


def rough_circle(ring) -> bool:
    """A whole ring that is nearly a circle (a round building traced from a scan)."""
    P = _clean(ring)
    if len(P) < 6:
        return False
    try:
        c, r, _n, miss = fit_circle(P)
    except ValueError:
        return False
    if miss > ROUGH_SHARE * r:
        return False
    a = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    return float(a.max()) < 1.1 * r  # no side longer than a hexagon's


def rings_of_solid(s) -> list:
    return [np.asarray(s.vertices, float)[loop] for face in s.faces for loop in face if len(loop) >= MIN_POINTS]


def rings_of(prj, kind: str, iid: int) -> list:
    """Every closed edge ring of a building (walls and roof piece) or model, in world coordinates."""
    if kind == "building":
        b = prj.building(int(iid))
        if b is None:
            return []
        from .roofs import whole

        return rings_of_solid(whole(b))
    m = prj.model(int(iid))
    if m is None:
        return []
    if m.triangles > MAX_TRIANGLES:
        raise ValueError(f"'{m.name}' has too many faces to look for round edges in.")
    from .solid_ops import _flat_faces, _welded

    V, F = _welded(*m.world_mesh())
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return [V[loop] for face in _flat_faces(V, F) for loop in face if len(loop) >= MIN_POINTS]


def _edge_distance(p, P, closed: bool) -> float:
    A = P if closed else P[:-1]
    B = np.roll(P, -1, axis=0) if closed else P[1:]
    ab = B - A
    t = np.clip(np.einsum("ij,ij->i", p - A, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-24), 0.0, 1.0)
    return float(np.linalg.norm(A + ab * t[:, None] - p, axis=1).min())


def round_edge_at(rings, point, reach: float = np.inf) -> dict | None:
    """The round edge of *rings* nearest to *point*, within *reach*: {"centre", "radius", "normal", "points", "whole",
    "miss"} or None. An edge that isn't quite round (a ring traced from a scan) is fitted: "miss" says how far off."""
    p = np.asarray(point, float)
    best = None
    for ring in rings:
        arcs = arcs_of_ring(ring)
        if not (arcs and arcs[0][1]) and rough_circle(ring):  # nearly round all the way: one circle, not its bits
            arcs = [(_clean(ring), True)]
        for P, closed in arcs:
            d = _edge_distance(p, P, closed)
            if d <= reach and (best is None or d < best[0] - 1e-9):
                best = (d, P, closed)
    if best is None:
        return None
    _d, P, closed = best
    c, r, n, miss = fit_circle(P)
    return {"centre": c, "radius": r, "normal": n if n[2] >= 0 else -n, "points": P, "whole": closed, "miss": miss}


def circle_through(a, b, c) -> dict:
    """The circle through three points."""
    centre, r, n, _miss = fit_circle([a, b, c])
    return {"centre": centre, "radius": r, "normal": n if n[2] >= 0 else -n,
            "points": np.array([a, b, c], float), "whole": False, "miss": 0.0}


# ---------------------------------------------------------------------------------------------- making them
def _out_to(circle, towards) -> np.ndarray:
    """A unit vector in the circle's plane from its centre towards a point."""
    n = circle["normal"]
    d = np.asarray(towards, float) - circle["centre"]
    d = d - np.dot(d, n) * n
    if np.linalg.norm(d) < 1e-9 * max(1.0, circle["radius"]):
        d = circle["points"][0] - circle["centre"]
        d = d - np.dot(d, n) * n
    return d / np.linalg.norm(d)


def make_radius(circle, towards, owner=None) -> dict:
    c, r = circle["centre"], circle["radius"]
    return dict(dims.make_dimension(c, c + r * _out_to(circle, towards), (0, 0, 0), owner, "R <>"), kind="radius")


def make_diameter(circle, towards, owner=None) -> dict:
    c, r, u = circle["centre"], circle["radius"], _out_to(circle, towards)
    return dict(dims.make_dimension(c - r * u, c + r * u, (0, 0, 0), owner, "Ø <>"), kind="diameter")


def make_angle(corner, first, second, owner=None, text: str = "") -> dict:
    """The angle at *corner* between the sides to *first* and *second* (0 to 180 degrees)."""
    c, p, q = (np.asarray(v, float).reshape(3) for v in (corner, first, second))
    la, lb = float(np.linalg.norm(p - c)), float(np.linalg.norm(q - c))
    if la < 1e-6 or lb < 1e-6:
        raise ValueError("Click each side away from the corner.")
    ua, ub = (p - c) / la, (q - c) / lb
    if float(np.linalg.norm(ua - ub)) < 1e-4:
        raise ValueError("Both sides run the same way: there is no angle between them.")
    r = ARC_SHARE * min(la, lb)
    return dict(dims.make_dimension(c + ua * r, c + ub * r, (0, 0, 0), owner, text), kind="angle",
                c=[float(v) for v in c], sides=[[float(v) for v in p], [float(v) for v in q]])


def add(prj, d: dict) -> int:
    """Put a round or angle dimension in the project (one undo step). Returns its index."""
    prj.checkpoint()
    prj.dimensions.append(dims.copy_dimension(d))
    return len(prj.dimensions) - 1


def angle_owner(prj, corner, first, second):
    """The building or model the corner and both sides are on, else None."""
    a = dims.owner_of(prj, corner, first)
    return a if a is not None and a == dims.owner_of(prj, corner, second) else None


# ---------------------------------------------------------------------------------------------- an angle's look
def _is_angle(d) -> bool:
    return d.get("kind") == "angle" and d.get("c") is not None


def _frame(d) -> tuple:
    """(corner, unit vector to a, unit vector square to it towards b, arc radius, angle in radians)."""
    a, b, c = (np.asarray(d[k], float) for k in ("a", "b", "c"))
    r = float(np.linalg.norm(a - c))
    u = (a - c) / max(r, 1e-12)
    w = (b - c) / max(float(np.linalg.norm(b - c)), 1e-12)
    v = w - np.dot(w, u) * u
    n = float(np.linalg.norm(v))
    if n < 1e-7:  # a straight angle: the arc goes round level, or upright when the sides go straight up
        v = np.cross((0.0, 0.0, 1.0), u)
        if np.linalg.norm(v) < 1e-6:
            v = np.cross((0.0, 1.0, 0.0), u)
        n = float(np.linalg.norm(v))
    v = v / n
    return c, u, v, r, math.atan2(float(np.linalg.norm(np.cross(u, w))), float(np.dot(u, w)))


def angle_degrees(d) -> float:
    return math.degrees(_frame(d)[4])


def _angle_geometry(d) -> tuple:
    c, u, v, r, ang = _frame(d)
    n = max(4, int(math.ceil(math.degrees(ang) / 7.5)))
    t = np.linspace(0.0, ang, n + 1)
    arc = c + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
    pts = [c, c + (arc[0] - c) * 1.15, c + (arc[-1] - c) * 1.15, *arc]
    segs = [[0, 1], [0, 2]] + [[3 + k, 4 + k] for k in range(n)]
    tick = min(max(dims.TICK_SHARE * r * 2, dims.TICK_MIN), dims.TICK_MAX)
    for k, s in ((0, 1.0), (n, -1.0)):  # the same short 45° ticks as a straight dimension's
        out = (arc[k] - c) / max(r, 1e-12)
        along = -math.sin(t[k]) * u + math.cos(t[k]) * v
        w = (out + s * along) / math.sqrt(2.0) * tick / 2.0
        segs.append([len(pts), len(pts) + 1])
        pts += [arc[k] - w, arc[k] + w]
    return np.array(pts, float), np.array(segs, np.int64)


def angle_text(d, decimals: int = 1) -> str:
    shown = f"{round(angle_degrees(d), decimals):.{decimals}f}°"
    text = d.get("text") or ""
    return text.replace("<>", shown) if text else shown


# ---------------------------------------------------------------------------------------------- following
def _mapped(points, moved) -> tuple:
    """(*points* where dims_follow says each is now, whether any moved)."""
    out, any_moved = [], False
    for p in points:
        q = moved.point(p)
        any_moved |= q is not None
        out.append(np.asarray(p, float) if q is None else np.asarray(q, float))
    return np.array(out), any_moved


def followed(d: dict, old, new) -> dict | None:
    """Round or angle dimension *d* on building *old* as it is on *new* (the same building changed); None: it stays."""
    from .roofs import whole

    moved = dims_follow._Moved(old, new)
    if _is_angle(d):
        (c, p, q), any_moved = _mapped([d["c"], *d["sides"]], moved)
        if not any_moved:
            return None
        try:
            return make_angle(c, p, q, d.get("owner"), d.get("text", ""))
        except ValueError:  # the two sides fell together: as it was
            return None
    radius = d["kind"] == "radius"
    b = np.asarray(d["b"], float)
    a = np.asarray(d["a"], float)
    centre = a if radius else (a + b) / 2.0
    r = float(np.linalg.norm(b - centre))
    ring = round_edge_at(rings_of_solid(whole(old)), b, reach=max(0.02, 0.1 * r))
    if ring is None or np.linalg.norm(ring["centre"] - centre) > max(0.01, 0.02 * r):
        return None
    P, any_moved = _mapped(ring["points"], moved)
    if not any_moved:
        return None
    try:
        c, r2, n, miss = fit_circle(P)
    except ValueError:
        return None
    if miss > max(2 * ring["miss"], 0.02 * r2):  # no longer round: the old size is all there is to show
        return None
    now = {"centre": c, "radius": r2, "normal": n if n[2] >= 0 else -n, "points": P}
    out = (make_radius if radius else make_diameter)(now, c + (b - centre), d.get("owner"))
    return dict(out, text=d.get("text", ""))


def _follow_round(prj) -> None:
    """Before dims_follow.follow(): the round and angle dimensions of buildings that changed shape. Each is a new dict
    then, which the straight dimensions' follow() leaves alone."""
    seen = prj.__dict__.get("_dims_seen")
    if seen is None:
        return
    before, known = seen
    same = {id(d) for d in known}
    for i, d in enumerate(prj.dimensions):
        o = d.get("owner")
        if d.get("kind") not in KINDS or not o or o[0] != "b" or id(d) not in same or o[1] not in before:
            continue
        now = prj.building(o[1])
        if now is None or dims_follow._same(before[o[1]], now):
            continue
        try:
            new = followed(d, before[o[1]], now)
        except Exception:  # noqa: BLE001 - a shape that can't be compared: the dimension stays where it is
            new = None
        if new is not None and d.get("style"):
            new["style"] = dict(d["style"])
        prj.dimensions[i] = new if new is not None else dims.copy_dimension(d)


# ---------------------------------------------------------------------------------------------- into dimensions.py
def install() -> None:
    """Teach dimensions.py and dims_follow.py these kinds (once; run when this module is imported)."""
    if getattr(dims, "_round_dims", False):
        return
    dims._round_dims = True
    copy0, geometry0, label0, text0, moved0 = (dims.copy_dimension, dims.dimension_geometry, dims.label_point,
                                               dims.dimension_text, dims.transformed)
    follow0 = dims_follow.follow

    @functools.wraps(copy0)
    def copy_dimension(d):
        out = copy0(d)
        kind = d.get("kind")
        if kind in KINDS and (kind != "angle" or (d.get("c") is not None and len(d.get("sides") or ()) == 2)):
            out["kind"] = kind
            if kind == "angle":
                out["c"] = [float(v) for v in d["c"]]
                out["sides"] = [[float(v) for v in p] for p in d["sides"]]
        return out

    @functools.wraps(geometry0)
    def dimension_geometry(d):
        return _angle_geometry(d) if _is_angle(d) else geometry0(d)

    @functools.wraps(label0)
    def label_point(d):
        if not _is_angle(d):
            return label0(d)
        c, u, v, r, ang = _frame(d)
        return c + r * (math.cos(ang / 2) * u + math.sin(ang / 2) * v)

    @functools.wraps(text0)
    def dimension_text(d, *args, **kw):
        return angle_text(d) if _is_angle(d) else text0(d, *args, **kw)

    @functools.wraps(moved0)
    def transformed(d, a):
        if not _is_angle(d):
            return moved0(d, a)
        a = np.asarray(a, float)
        c, p, q = (a[:3, :3] @ np.asarray(v, float) + a[:3, 3] for v in (d["c"], *d["sides"]))
        try:
            return dict(d, **{k: v for k, v in make_angle(c, p, q).items() if k in ("a", "b", "c", "sides")})
        except ValueError:
            return d

    @functools.wraps(follow0)
    def follow(prj):
        _follow_round(prj)
        follow0(prj)

    dims.copy_dimension, dims.dimension_geometry, dims.label_point = copy_dimension, dimension_geometry, label_point
    dims.dimension_text, dims.transformed, dims_follow.follow = dimension_text, transformed, follow


install()
