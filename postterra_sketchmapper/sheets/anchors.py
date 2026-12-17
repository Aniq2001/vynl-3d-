"""Points of a drawing that stay on their place in the model (no Qt): the ends of dimensions drawn by hand, the middle
of a detail.

``make(prj, scene, p)`` remembers a world point as a plain dict: where it was ("at"), what it is on ("on": a building,
a model or a room) and how it sits there. ``where(prj, a)`` says where it is now: it goes along when the thing moves,
turns, is made wider or higher, or has a corner moved. A point on nothing, or on a thing that was deleted, stays where
it was. Nothing is ever written into the project to keep them right: they are worked out each time.
"""
from __future__ import annotations

import math

import numpy as np

from .drawing import Line

TOUCH = 0.01  # m: a point this close to a thing's edge is on it
MAX_RING = 60  # corners of an outline that are kept to follow its stretching
_EPS = 1e-9


def _p3(v):
    try:
        a = np.asarray(v, float).reshape(3)
    except (TypeError, ValueError):
        return None
    return a if np.isfinite(a).all() else None


def _ring(poly) -> np.ndarray:
    """Every corner of a polygon, its holes' too, without the closing ones."""
    return np.concatenate([np.asarray(r.coords, float)[:-1, :2] for r in (poly.exterior, *poly.interiors)])


def _room_of(prj, rid):
    return next((r for r in getattr(prj, "rooms", None) or [] if r.id == rid), None)


def _edge_distance(item, p) -> float:
    """How far p is from the nearest edge of an item."""
    a, b = np.asarray(item.edges.a, float), np.asarray(item.edges.b, float)
    if not len(a):
        return math.inf
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), _EPS ** 2), 0.0, 1.0)[:, None]
    return float(np.sqrt(((a + d * t - p) ** 2).sum(1).min()))


def owner(prj, scene, p):
    """["b" | "m" | "r", id] of the building, model or room the world point is on, None for none."""
    best = (TOUCH, None)
    for it in scene.items if scene is not None else ():
        if not len(it.tris):
            continue
        t = np.asarray(it.tris)
        if (t.min(axis=(0, 1)) - TOUCH > p).any() or (t.max(axis=(0, 1)) + TOUCH < p).any():
            continue
        d = _edge_distance(it, p)
        if d < best[0]:
            best = (d, it.key)
    key = best[1]
    if key is None:
        return None
    if key[0] in ("b", "m"):
        return [key[0], int(key[1])]
    if key[0] == "x" and str(key[1]).startswith("rooms:"):
        ids = {int(i) for i in str(key[1])[6:].split(",") if i.strip().isdigit()}
        near = [(np.hypot(*(np.asarray(r.to_world(r.outline), float) - p[:2]).T).min(), r.id)
                for r in getattr(prj, "rooms", None) or [] if r.id in ids]
        if near:
            return ["r", int(min(near)[1])]
    return None


def _levels(b) -> list:
    return sorted({round(float(v), 6) for v in (b.base_z, b.roof_z, b.top_z) if v is not None})


def _solid_corners(b) -> np.ndarray:
    from ..roofs import whole

    try:
        return np.asarray(whole(b).vertices, float).reshape(-1, 3)
    except Exception:  # noqa: BLE001 - a shape that cannot be read: its outline still counts
        return np.zeros((0, 3))


def make(prj, scene, p) -> dict:
    """What to keep for the world point *p*."""
    p = np.asarray(p, float).reshape(3)
    out = {"at": [round(float(v), 6) for v in p]}
    on = owner(prj, scene, p)
    if on is None:
        return out
    kind, i = on
    if kind == "m":
        m = next((m for m in prj.models if m.id == i), None)
        if m is None or abs(float(np.linalg.det(m.matrix[:3, :3]))) < 1e-12:
            return out
        q = np.linalg.solve(m.matrix, np.append(p, 1.0))[:3]
        out.update(on=on, loc=[float(v) for v in q])
    elif kind == "r":
        r = _room_of(prj, i)
        q = np.asarray(r.from_world([p[:2]]), float)[0]
        c = np.asarray(r.outline, float)
        k = int(np.argmin(np.hypot(*(c - q).T)))
        out.update(on=on, n=len(c), v=k, d=[float(v) for v in q - c[k]], loc=[float(v) for v in q],
                   dz=float(p[2] - r.base_z))
    else:
        b = prj.building(i)
        if b is None:
            return out
        c = _ring(b.polygon)
        away = np.hypot(*(c - p[:2]).T)
        out.update(on=on, n=len(c), lv=_levels(b), box=[float(v) for v in b.polygon.bounds])
        if away.min() <= TOUCH:
            out["v"] = int(np.argmin(away))
        if len(c) <= MAX_RING:
            out["ring"] = [[round(float(x), 5), round(float(y), 5)] for x, y in c]
        s = _solid_corners(b)
        if len(s):
            away = np.linalg.norm(s - p, axis=1)
            if away.min() <= TOUCH:
                out.update(s=int(np.argmin(away)), sn=len(s))
    return out


def _on_levels(z: float, old, new) -> float:
    """A height on a building whose floor, eaves and top went from *old* to *new*."""
    if len(old) != len(new) or not old:
        return z + (new[0] - old[0] if old and new else 0.0)
    if z <= old[0]:
        return z + new[0] - old[0]
    if z >= old[-1]:
        return z + new[-1] - old[-1]
    for k in range(len(old) - 1):
        if z <= old[k + 1]:
            t = (z - old[k]) / max(old[k + 1] - old[k], _EPS)
            return new[k] + t * (new[k + 1] - new[k])
    return z


def _on_building(b, a: dict, at) -> np.ndarray:
    if "s" in a:
        s = _solid_corners(b)
        if len(s) == a.get("sn") and 0 <= int(a["s"]) < len(s):
            return s[int(a["s"])].copy()
    z = _on_levels(float(at[2]), [float(v) for v in a.get("lv") or ()], _levels(b))
    c = _ring(b.polygon)
    if len(c) == a.get("n"):
        if "v" in a and 0 <= int(a["v"]) < len(c):
            return np.array([*c[int(a["v"])], z])
        old = np.asarray(a.get("ring") or np.zeros((0, 2)), float).reshape(-1, 2)
        if len(old) == len(c):  # where the stretching and turning of the whole outline takes it
            mid = old.mean(0)
            X = np.column_stack([old - mid, np.ones(len(old))])
            M, _res, rank, _sv = np.linalg.lstsq(X, c, rcond=None)
            if rank == 3:
                return np.array([*(np.append(at[:2] - mid, 1.0) @ M), z])
    if float(np.hypot(*(c - at[:2]).T).min()) <= TOUCH:  # the outline has other corners now, but still this one
        return np.array([*at[:2], z])
    box = [float(v) for v in a.get("box") or ()]
    if len(box) == 4 and box[2] - box[0] > _EPS and box[3] - box[1] > _EPS:
        n = b.polygon.bounds
        u, v = (at[0] - box[0]) / (box[2] - box[0]), (at[1] - box[1]) / (box[3] - box[1])
        return np.array([n[0] + u * (n[2] - n[0]), n[1] + v * (n[3] - n[1]), z])
    return np.array([*at[:2], z])


def where(prj, a):
    """(world point (3,), whether what it was on is still there); (None, False) for a damaged one. Never raises."""
    at = _p3(a.get("at")) if isinstance(a, dict) else None
    if at is None:
        return None, False
    on = a.get("on")
    if not on:
        return at, True
    try:
        kind, i = str(on[0]), int(on[1])
        if kind == "m":
            m = next((m for m in prj.models if m.id == i), None)
            if m is not None:
                return _p3((m.matrix @ np.append(np.asarray(a["loc"], float), 1.0))[:3]), True
        elif kind == "r":
            r = _room_of(prj, i)
            if r is not None:
                c = np.asarray(r.outline, float)
                q = c[int(a["v"])] + np.asarray(a["d"], float) if len(c) == a.get("n") else np.asarray(a["loc"], float)
                return np.array([*r.to_world([q])[0], r.base_z + float(a.get("dz", 0.0))]), True
        elif kind == "b":
            b = prj.building(i)
            if b is not None:
                got = _p3(_on_building(b, a, at))
                return (at if got is None else got), True
    except Exception:  # noqa: BLE001 - a damaged entry: where it was put
        return at, True
    return at, False


# ---- points to snap to ----------------------------------------------------------------------------------------------

def to_world(ctx, xy) -> np.ndarray:
    """A world point (3,) for a place (view mm) on a flat view: on its cut when it has one, else in its middle plane."""
    pr = ctx.proj
    p = np.asarray(pr.anchor, float) + (np.asarray(pr.right, float) * float(xy[0])
                                        + np.asarray(pr.up, float) * float(xy[1])) / float(pr.k)
    if ctx.clip is not None:
        o, n = np.asarray(ctx.clip[0], float), np.asarray(ctx.clip[1], float)
        look = np.asarray(pr.look, float)
        s = float(look @ n)
        if abs(s) > 1e-9:
            p = p + look * float((o - p) @ n) / s
    return p


def snap_points(ctx) -> tuple:
    """((N, 2) view mm, (N, 3) world) of the ends of the lines a flat view draws of the model."""
    view, world = [], []
    if ctx.segments:
        world.append(np.array([e for _c, a, b in ctx.segments for e in (a, b)], float).reshape(-1, 3))
        view.append(np.asarray(ctx.to_view(world[0]), float))
    if ctx.cut is not None and ctx.cut.lines:
        c = np.concatenate([np.asarray(ln, float).reshape(-1, 2) for ln in ctx.cut.lines])
        o = to_world(ctx, (0.0, 0.0))
        pr = ctx.proj
        view.append(c)
        world.append(o + (np.outer(c[:, 0], pr.right) + np.outer(c[:, 1], pr.up)) / float(pr.k))
    if not view:
        return np.zeros((0, 2)), np.zeros((0, 3))
    v, w = np.concatenate(view), np.concatenate(world)
    crop = getattr(ctx, "crop", None)
    if crop is not None and len(v):
        import shapely

        keep = shapely.intersects_xy(crop, v[:, 0], v[:, 1])
        v, w = v[keep], w[keep]
    _u, first = np.unique(np.round(v / 0.02).astype(np.int64), axis=0, return_index=True)
    return v[first], w[first]


def line_ends(drawing) -> np.ndarray:
    """(N, 2) ends and corners of a drawing's lines (paper mm), to put drawn lines and arrows on."""
    got = [p.pts for p in drawing.prims if isinstance(p, Line) and p.cls in ("cut", "outline", "detail", "sheet")]
    return np.concatenate(got) if got else np.zeros((0, 2))
