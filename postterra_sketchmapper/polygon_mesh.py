"""Cutting polygons with many corners into triangles, for the readers of other programs' files (IFC, FBX, USD).
No Qt. Only corners that are there are used, so each corner keeps what belongs to it (a picture's place on it)."""
from __future__ import annotations

import numpy as np

MAX_CORNERS = 20_000  # a polygon with more corners than this is cut as a fan, not properly


def newell(P) -> np.ndarray:
    """The direction (not of length 1) a polygon faces, seen with its corners counter-clockwise."""
    P = np.asarray(P, float)
    Q = np.roll(P, -1, axis=0)
    return np.array([((P[:, 1] - Q[:, 1]) * (P[:, 2] + Q[:, 2])).sum(), ((P[:, 2] - Q[:, 2]) * (P[:, 0] + Q[:, 0])).sum(),
                     ((P[:, 0] - Q[:, 0]) * (P[:, 1] + Q[:, 1])).sum()])


def _flat(P, n) -> np.ndarray:
    """The points in the plane that faces *n*, right way round."""
    k = int(np.argmax(np.abs(n)))
    if abs(n[k]) < 1e-300:
        return P[:, :2]
    a, b = [(1, 2), (2, 0), (0, 1)][k]
    q = P[:, [a, b]]
    return q if n[k] > 0 else q * (-1.0, 1.0)


def cut(P, loops=None) -> np.ndarray:
    """Triangles (n, 3) of one polygon as places in *P*, its corners (m, 3); turned as the polygon is. *loops*: how
    many corners the outline and then each hole has (default: one outline)."""
    import shapely

    P = np.asarray(P, float).reshape(-1, 3)
    m = len(P)
    if m < 3:
        return np.zeros((0, 3), np.int64)
    if not loops or len(loops) == 1:
        if m == 3:
            return np.array([[0, 1, 2]], np.int64)
        loops = [m]
    fan = np.column_stack([np.zeros(loops[0] - 2, np.int64), np.arange(1, loops[0] - 1), np.arange(2, loops[0])])
    n = newell(P[:loops[0]])
    q = _flat(P, n)
    if len(loops) == 1 and m <= 32:  # bulging out all round: a fan is right
        e = np.roll(q, -1, axis=0) - q
        f = np.roll(e, -1, axis=0)
        if np.all(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0] >= -1e-12 * max(1.0, float(np.abs(q).max()) ** 2)) and _once(e):
            return fan
    if m > MAX_CORNERS or not np.all(np.isfinite(q)):
        return fan
    q = q - q.mean(axis=0)
    at = np.cumsum([0, *loops])
    rings = [q[a:b] for a, b in zip(at[:-1], at[1:]) if b - a >= 3]
    try:
        poly = shapely.Polygon(rings[0], rings[1:])
        if not poly.is_valid or poly.area <= 0:
            return fan
        tri = shapely.get_coordinates(shapely.constrained_delaunay_triangles(poly)).reshape(-1, 4, 2)[:, :3]
    except (shapely.errors.ShapelyError, ValueError):
        return fan
    place = {}
    for i, key in enumerate(map(tuple, q.tolist())):
        place.setdefault(key, i)
    try:
        out = np.array([[place[tuple(c)] for c in t] for t in tri.tolist()], np.int64).reshape(-1, 3)
    except KeyError:
        return fan
    a, b, c = q[out[:, 0]], q[out[:, 1]], q[out[:, 2]]
    back = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    out[back] = out[back][:, ::-1]
    return out


def _once(e) -> bool:
    """Does a path with these steps turn round just once (a star turns twice)?"""
    ang = np.arctan2(e[:, 1], e[:, 0])
    d = np.diff(np.append(ang, ang[0]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return abs(float(d.sum())) < 3 * np.pi


def cut_many(V, corners, counts) -> tuple:
    """Many polygons without holes: *corners* (the vertex numbers of all, one polygon after the other) and how many
    each has. Returns (triangles (n, 3) as places in *corners*, the polygon each came from)."""
    corners, counts = np.asarray(corners, np.int64), np.asarray(counts, np.int64)
    start = np.cumsum(counts) - counts
    tri, own = [], []
    t = np.flatnonzero(counts == 3)
    tri.append(start[t][:, None] + np.arange(3))
    own.append(t)
    q = np.flatnonzero(counts == 4)
    if len(q):
        s = start[q]
        P = np.asarray(V, float)[corners[s[:, None] + np.arange(4)]]
        n1 = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])  # cut along 0-2 ...
        n2 = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0])
        other = np.einsum("ij,ij->i", n1, n2) < 0  # ... or along 1-3 when that leaves the shape
        first, second = np.array([[0, 1, 2], [0, 2, 3]]), np.array([[1, 2, 3], [1, 3, 0]])
        pick = np.where(other[:, None, None], second[None], first[None])
        tri.append((s[:, None, None] + pick).reshape(-1, 3))
        own.append(np.repeat(q, 2))
    for i in np.flatnonzero(counts > 4).tolist():
        s = int(start[i])
        got = cut(np.asarray(V, float)[corners[s:s + int(counts[i])]])
        tri.append(got + s)
        own.append(np.full(len(got), i))
    T, O = np.vstack(tri).astype(np.int64), np.concatenate(own).astype(np.int64)
    order = np.argsort(O, kind="stable")
    return T[order], O[order]
