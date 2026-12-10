"""Geometry for Pipe Along Path and Copy Along Path (ui/extension_tools.py is their mouse).

``pipe_mesh`` sweeps a round pipe along a path of points: a ring of *sides* points at every path point, the rings
at bends mitred (they lie in the plane halfway between the two directions, so the pipe keeps its radius on both
sides of the bend), flat caps on the ends of an open pipe. ``points_along`` gives evenly spaced points along a
path and the direction of travel there, for copies.
"""
from __future__ import annotations

import math

import numpy as np

MITRE_LIMIT = 4.0  # a ring at a very sharp bend grows at most this many times the radius


def _clean(path) -> np.ndarray:
    p = np.asarray(path, float).reshape(-1, 3)
    if not len(p):
        return p
    keep = [0]
    for i in range(1, len(p)):
        if np.linalg.norm(p[i] - p[keep[-1]]) > 1e-9:
            keep.append(i)
    return p[keep]


def _unit(v) -> np.ndarray:
    return v / np.linalg.norm(v)


def _first_normal(d: np.ndarray) -> np.ndarray:
    n = np.cross(d, (0.0, 0.0, 1.0))
    if np.linalg.norm(n) < 1e-6:
        n = np.cross(d, (1.0, 0.0, 0.0))
    return _unit(n)


def _carry(v: np.ndarray, d0: np.ndarray, d1: np.ndarray, n: np.ndarray) -> np.ndarray:
    """*v* turned by the rotation that takes direction d0 to d1 (n: the frame normal, the axis for a U-turn)."""
    k = np.cross(d0, d1)
    s, c = float(np.linalg.norm(k)), float(np.dot(d0, d1))
    if s < 1e-12:
        if c > 0:
            return v.copy()
        k, s, c = n, 0.0, -1.0  # a U-turn: half a turn about the frame normal
    else:
        k = k / s
    return v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1.0 - c)


def pipe_mesh(path, radius: float, sides: int = 16, closed: bool = False) -> tuple:
    """(vertices (N, 3), triangles (M, 3)) of a round pipe of *radius* along *path*; outward faces."""
    p = _clean(path)
    if closed and len(p) > 2 and np.linalg.norm(p[0] - p[-1]) < 1e-9:
        p = p[:-1]
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("The pipe needs a radius above 0.")
    if len(p) < 2 or (closed and len(p) < 3):
        raise ValueError("Pick at least two different points for the pipe's path (three to close it).")
    sides = max(3, int(sides))
    n_pts = len(p)
    n_seg = n_pts if closed else n_pts - 1
    d = np.array([_unit(p[(j + 1) % n_pts] - p[j]) for j in range(n_seg)])
    normals = [_first_normal(d[0])]
    for j in range(1, n_seg):
        normals.append(_unit(_carry(normals[-1], d[j - 1], d[j], normals[-1])))
    theta = np.arange(sides) * (2.0 * math.pi / sides)
    cos_t, sin_t = np.cos(theta)[:, None], np.sin(theta)[:, None]

    def circle(centre, j):
        n = normals[j]
        b = np.cross(d[j], n)
        return centre + radius * (cos_t * n + sin_t * b)

    rings = []
    for i in range(n_pts):
        if not closed and i == 0:
            rings.append(circle(p[0], 0))
            continue
        j_in = (i - 1) % n_seg
        ring = circle(p[i], j_in)
        if closed or i < n_pts - 1:
            d_in, d_out = d[j_in], d[i % n_seg]
            m = d_in + d_out
            if np.linalg.norm(m) > 1e-9:
                m = _unit(m)
                t = -((ring - p[i]) @ m) / float(np.dot(d_in, m))
                ring = ring + t[:, None] * d_in
                r = np.linalg.norm(ring - p[i], axis=1)
                ring = p[i] + (ring - p[i]) * np.minimum(1.0, MITRE_LIMIT * radius / r)[:, None]
        rings.append(ring)
    shift = 0
    if closed:  # going round once can leave the frame turned: line the last ring up with the first
        n_back = _carry(normals[-1], d[-1], d[0], normals[-1])
        phi = math.atan2(float(np.dot(np.cross(normals[0], n_back), d[0])), float(np.dot(normals[0], n_back)))
        shift = -int(round(phi / (2.0 * math.pi / sides)))
    V = np.vstack(rings)
    k = np.arange(sides)
    tris = []
    for j in range(n_seg):
        r0, r1 = j * sides, ((j + 1) % n_pts) * sides
        a = r0 + (k + (shift if (closed and j == 0) else 0)) % sides
        b = r0 + (k + 1 + (shift if (closed and j == 0) else 0)) % sides
        c, e = r1 + (k + 1) % sides, r1 + k
        tris += [np.stack([a, b, c], 1), np.stack([a, c, e], 1)]
    if not closed:
        s0, s1 = len(V), len(V) + 1
        V = np.vstack([V, p[0], p[-1]])
        last = (n_pts - 1) * sides
        tris += [np.stack([np.full(sides, s0), (k + 1) % sides, k], 1),
                 np.stack([np.full(sides, s1), last + k, last + (k + 1) % sides], 1)]
    F = np.vstack(tris).astype(np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0:  # a mirrored frame: turn the faces out
        F = F[:, ::-1].copy()
    return V, F


def points_along(path, count: int | None = None, spacing: float | None = None, closed: bool = False) -> tuple:
    """(positions (K, 3), headings in degrees (K,)) along *path*: *count* points from the start to the end, or one
    every *spacing* metres from the start (the end only when it falls on a step). The heading is the direction of
    travel seen from above, from +X anticlockwise (at a corner: the way out). A *closed* path (its last point is
    its first) never gets a point on its end, which is its start: *count* points go round it evenly."""
    p = _clean(path)
    if len(p) < 2:
        raise ValueError("Pick at least two different points for the path.")
    seg = np.diff(p, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if count is not None:
        count = int(count)
        if count < 1:
            raise ValueError("Type how many copies: 1 or more.")
        if closed:
            s = np.arange(count) * (total / count)
        else:
            s = np.array([0.0]) if count == 1 else np.linspace(0.0, total, count)
    elif spacing is not None:
        spacing = float(spacing)
        if not math.isfinite(spacing) or spacing <= 0:
            raise ValueError("Type a spacing above 0, like 2.5m.")
        s = np.arange(0.0, total + total * 1e-9 + 1e-12, spacing)
        s = s[s <= total + 1e-9]
        if closed:
            s = s[s < total - 1e-9]
    else:
        raise ValueError("Give a count or a spacing.")
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    t = np.clip((s - cum[j]) / lens[j], 0.0, 1.0)
    pos = p[j] + seg[j] * t[:, None]
    flat = np.hypot(seg[:, 0], seg[:, 1])
    head_seg = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
    for i in range(len(seg)):  # an upright part keeps the heading before it
        if flat[i] < 1e-9:
            head_seg[i] = head_seg[i - 1] if i else 0.0
    return pos, head_seg[j]
