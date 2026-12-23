"""Moving an edge or a corner of a solid any way, as long as its faces do not go through each other."""
from __future__ import annotations

import numpy as np

from .mesh_cross import PAIRS, _cross
from .solid import FaceError, Solid

INTO_ITSELF = "It can't go that far: the faces would pass through each other"


def crossings(s: Solid, points) -> int:
    """How many places the faces that have one of *points* as a corner go through the other faces of *s*."""
    V, F, _owner = s.triangles()
    if not len(F):
        return 0
    P = np.asarray(points, float).reshape(-1, 3)
    near = (np.linalg.norm(V[:, None] - P[None], axis=2) < 1e-6).any(axis=1)
    moved = near[F].any(axis=1)
    T = V[F]
    lo, hi = T.min(axis=1), T.max(axis=1)
    count = 0
    step = max(1, PAIRS // max(len(F), 1))
    rows = np.flatnonzero(moved)
    for k in range(0, len(rows), step):
        r = rows[k:k + step]
        i, j = np.nonzero(((lo[r][:, None] <= hi[None]) & (hi[r][:, None] >= lo[None])).all(axis=2))
        i = r[i]
        keep = i != j
        i, j = i[keep], j[keep]
        a, b = _cross(T[i], T[j])
        if len(a):  # a line two faces share as their edge is no crossing
            mid = (a + b) / 2.0
            count += int(np.sum(~_on_edges(s, mid)))
    return count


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
    d = B - A
    out = np.zeros(len(pts), bool)
    for k, p in enumerate(pts):
        t = np.clip(np.einsum("ij,ij->i", p - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18), 0.0, 1.0)
        out[k] = float(np.min(np.linalg.norm(p - (A + t[:, None] * d), axis=1))) < 1e-5
    return out


def moved(s: Solid, ids, delta) -> Solid:
    """*s* with its corners *ids* moved by *delta*; FaceError when its faces would then go through each other."""
    out = s.move_vertices(ids, delta)
    if not np.any(np.asarray(delta, float)):
        return out
    to = s.vertices[sorted(set(ids))] + np.asarray(delta, float)
    if out.volume() <= 1e-9 < s.volume() or crossings(out, to) > crossings(s, s.vertices[sorted(set(ids))]):
        raise FaceError(INTO_ITSELF)
    return out
