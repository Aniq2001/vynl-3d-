"""Moving an edge or a corner of a solid any way, as long as its faces do not go through each other."""
from __future__ import annotations

import numpy as np

from .mesh_cross import PAIRS, _cross
from .solid import FaceError, Solid

INTO_ITSELF = "It can't go that far: the faces would pass through each other"


def crossings(s: Solid, points, pieces=None) -> int:
    """How many places the faces that have one of *points* as a corner go through the other faces of *s*. *pieces*: a
    number for each of the points, the same (0 or more) for those that move as one shape, like all the windows of a
    wall that turns. The triangles within one such shape are not compared: they can't come to cross by that."""
    from scipy.spatial import cKDTree  # (not at the start of the program: it is slow to load)

    V, F, owner = s.triangles()
    if not len(F):
        return 0
    owner, P = np.asarray(owner), np.asarray(points, float).reshape(-1, 3)
    away, at = cKDTree(P).query(V, distance_upper_bound=1e-6)
    near = away < 1e-6
    of = np.full(len(V), -1)
    if pieces is not None:
        of[near] = np.asarray(pieces, int)[at[near]]
    of = np.where((of[F] == of[F[:, :1]]).all(axis=1), of[F[:, 0]], -1)  # the shape that each triangle is all in
    moved = np.isin(owner, owner[near[F].any(axis=1)])  # (one of such a face may have other corners: put on its edges)
    T = V[F]
    lo, hi = T.min(axis=1), T.max(axis=1)
    count = 0
    for piece in np.unique(of[moved]):
        rows, others = np.flatnonzero(moved & (of == piece)), np.flatnonzero((of != piece) | (piece < 0))
        others = others[_meet(lo, hi, others, rows)]
        rows = rows[_meet(lo, hi, rows, others)]
        step = max(1, PAIRS // max(len(others), 1))
        for k in range(0, len(rows), step):
            r = rows[k:k + step]
            i, j = np.nonzero(((lo[r][:, None] <= hi[others]) & (hi[r][:, None] >= lo[others])).all(axis=2))
            i, j = r[i], others[j]
            i, j = i[owner[i] != owner[j]], j[owner[i] != owner[j]]
            apart = (F[i][:, :, None] == F[j][:, None]).sum(axis=(1, 2)) < 2  # (two with a side in common only touch)
            i, j = i[apart], j[apart]
            a, b = _cross(T[i], T[j])
            if len(a):  # a line two faces share as their edge is no crossing
                mid = (a + b) / 2.0
                count += int(np.sum(~_on_edges(s, mid)))
    return count


def _meet(lo, hi, rows, others) -> np.ndarray:
    """Which of the triangles *rows* are in the box round *others* (*lo*, *hi*: the box of each triangle)."""
    if not len(others):
        return np.zeros(len(rows), bool)
    return ((lo[rows] <= hi[others].max(axis=0)) & (hi[rows] >= lo[others].min(axis=0))).all(axis=1)


def through_itself(s: Solid) -> int:
    """How many places the faces of *s* go through each other."""
    V, F, owner = s.triangles()
    if not len(F):
        return 0
    T, owner = V[F], np.asarray(owner)
    lo, hi = T.min(axis=1), T.max(axis=1)
    i, j = np.nonzero(((lo[:, None] <= hi[None]) & (hi[:, None] >= lo[None])).all(axis=2))
    k = (i < j) & (owner[i] != owner[j])
    a, b = _cross(T[i[k]], T[j[k]])
    return int(np.sum(~_on_edges(s, (a + b) / 2.0))) if len(a) else 0


def _on_edges(s: Solid, pts) -> np.ndarray:
    E = np.array(list(s.edges()), int).reshape(-1, 2)
    A, B = s.vertices[E[:, 0]], s.vertices[E[:, 1]]
    d, pts, out = B - A, np.asarray(pts, float), np.zeros(len(pts), bool)
    long = np.maximum(np.einsum("ij,ij->i", d, d), 1e-18)
    step = max(1, PAIRS // max(len(E), 1))
    for k in range(0, len(pts), step):
        v = pts[k:k + step, None] - A
        t = np.clip(np.einsum("kij,ij->ki", v, d) / long, 0.0, 1.0)
        out[k:k + step] = np.linalg.norm(v - t[:, :, None] * d, axis=2).min(axis=1) < 1e-5
    return out


def moved(s: Solid, ids, delta) -> Solid:
    """*s* with its corners *ids* moved by *delta*; FaceError when its faces would then go through each other."""
    V = s.vertices.copy()
    V[sorted(set(ids))] += np.asarray(delta, float)
    return moved_to(s, V)


def moved_to(s: Solid, V, came: list | None = None, pieces=None) -> Solid:
    """*s* with its corners at *V*; FaceError when its faces would then go through each other, or leave it open (an edge
    taken past a hole in the wall next to it). *came*: as in Solid.at_corners; *pieces*: a number for each corner, as
    in crossings."""
    out, ids = s.at_corners(V, came), np.flatnonzero(np.any(V != s.vertices, axis=1))
    if len(ids):  # (a drag moves the same corners at each step)
        its = np.full(len(ids), -1) if pieces is None else np.asarray(pieces, int)[ids]
        before = s.kept(("crossings", ids.tobytes(), its.tobytes()), lambda: crossings(s, s.vertices[ids], its))
        if out.volume() <= 1e-9 < s.volume() or crossings(out, V[ids], its) > before or (
                s.is_closed() and not out.is_closed()):
            raise FaceError(INTO_ITSELF)
    return out
