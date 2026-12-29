"""Moving an edge or a corner of a solid any way, as long as its faces do not go through each other."""
from __future__ import annotations

import numpy as np

from .mesh_cross import PAIRS, _cross
from .solid import FaceError, Solid

INTO_ITSELF = "It can't go that far: the faces would pass through each other"


def crossings(s: Solid, points) -> int:
    """How many places the faces that have one of *points* as a corner go through the other faces of *s*."""
    from scipy.spatial import cKDTree  # (not at the start of the program: it is slow to load)

    V, F, _owner = s.triangles()
    if not len(F):
        return 0
    P = np.asarray(points, float).reshape(-1, 3)
    near = cKDTree(P).query(V, distance_upper_bound=1e-6)[0] < 1e-6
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


def moved_to(s: Solid, V, came: list | None = None) -> Solid:
    """*s* with its corners at *V*; FaceError when its faces would then go through each other, or leave it open (an edge
    taken past a hole in the wall next to it). *came*: as in Solid.at_corners."""
    out, ids = s.at_corners(V, came), np.flatnonzero(np.any(V != s.vertices, axis=1))
    if len(ids):  # (a drag moves the same corners at each step)
        before = s.kept(f"crossings {ids.tolist()}", lambda: crossings(s, s.vertices[ids]))
        if out.volume() <= 1e-9 < s.volume() or crossings(out, V[ids]) > before or (
                s.is_closed() and not out.is_closed()):
            raise FaceError(INTO_ITSELF)
    return out
