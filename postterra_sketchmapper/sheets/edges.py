"""Feature edges of triangle meshes for drawing sheets (no Qt).

An edge is kept when it is a boundary or non-manifold edge ("hard") or when its two faces meet at more than
CREASE_DEG degrees. Winding is not trusted: the second face's normal is sign-matched to the first one by the
direction in which each face runs the shared edge. Ported idea from SketchCraft's edge finder (MIT).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CREASE_DEG = 20.0
WELD = 1e-5  # metres
OUTLINE, DETAIL = 1, 2


@dataclass
class EdgeSet:
    a: np.ndarray  # (E, 3) world corner
    b: np.ndarray  # (E, 3) world corner
    c1: np.ndarray  # (E, 3) third corner of the first face
    c2: np.ndarray  # (E, 3) third corner of the second face (c1 for a hard edge)
    hard: np.ndarray  # (E,) bool

    def __len__(self):
        return len(self.hard)

    @classmethod
    def empty(cls):
        z = np.zeros((0, 3))
        return cls(z, z.copy(), z.copy(), z.copy(), np.zeros(0, bool))

    @classmethod
    def concat(cls, sets):
        sets = [s for s in sets if len(s)]
        if not sets:
            return cls.empty()
        return cls(*(np.concatenate([getattr(s, k) for s in sets]) for k in ("a", "b", "c1", "c2", "hard")))


def feature_edges(V, F, crease_deg: float = CREASE_DEG) -> EdgeSet:
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if len(F) == 0 or len(V) == 0:
        return EdgeSet.empty()
    F = F[(F >= 0).all(1) & (F < len(V)).all(1)]
    F = F[np.isfinite(V[F]).all(axis=(1, 2))] if len(F) else F
    if len(F) == 0:
        return EdgeSet.empty()
    used = np.unique(F)
    q = np.round(V[used] / WELD).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    W = V[used[first]]  # welded corner positions
    remap = np.full(len(V), -1, np.int64)
    remap[used] = inv
    T = remap[F]
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    T = T[ok]
    if len(T) == 0:
        return EdgeSet.empty()
    P = W[T]
    cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(cr, axis=1)
    longest = np.maximum.reduce([np.linalg.norm(P[:, i] - P[:, (i + 1) % 3], axis=1) for i in range(3)])
    good = ln > 1e-9 * longest ** 2 + 1e-18
    T, cr, ln = T[good], cr[good], ln[good]
    if len(T) == 0:
        return EdgeSet.empty()
    N = cr / ln[:, None]
    m = len(T)
    i0 = np.concatenate([T[:, 0], T[:, 1], T[:, 2]])
    i1 = np.concatenate([T[:, 1], T[:, 2], T[:, 0]])
    ic = np.concatenate([T[:, 2], T[:, 0], T[:, 1]])
    face = np.tile(np.arange(m), 3)
    lo, hi = np.minimum(i0, i1), np.maximum(i0, i1)
    fwd = i0 < i1
    order = np.lexsort((hi, lo))
    lo, hi, fwd, ic, face = lo[order], hi[order], fwd[order], ic[order], face[order]
    new = np.ones(len(lo), bool)
    new[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, len(lo)))
    cos_lim = np.cos(np.radians(crease_deg))
    two = counts == 2
    s2 = starts[two]
    n1, n2 = N[face[s2]], N[face[s2 + 1]]
    same_way = fwd[s2] == fwd[s2 + 1]
    n2 = np.where(same_way[:, None], -n2, n2)
    crease = (n1 * n2).sum(1) < cos_lim
    sel_two = np.zeros(len(starts), bool)
    sel_two[np.flatnonzero(two)[crease]] = True
    sel_hard = counts != 2
    sel = sel_two | sel_hard
    st = starts[sel]
    nxt = np.where(two[sel], st + 1, st)
    return EdgeSet(a=W[lo[st]], b=W[hi[st]], c1=W[ic[st]], c2=W[ic[nxt]], hard=sel_hard[sel])


def edge_classes(es: EdgeSet, look) -> np.ndarray:
    """OUTLINE (1) for hard edges and silhouettes, DETAIL (2) where the surface carries on across the edge."""
    if len(es) == 0:
        return np.zeros(0, np.int8)
    d = np.asarray(look, float)
    d = d / np.linalg.norm(d)
    h = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, h)
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    pr = lambda p: np.stack([p @ u, p @ w], axis=1)  # noqa: E731
    a, b, c1, c2 = pr(es.a), pr(es.b), pr(es.c1), pr(es.c2)
    ab = b - a
    nab = np.linalg.norm(ab, axis=1)

    def side(c):
        ac = c - a
        s = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        s[np.abs(s) < 1e-9 * nab * np.linalg.norm(ac, axis=1)] = 0.0
        return s

    s1, s2 = side(c1), side(c2)
    out = es.hard | (s1 * s2 >= 0)
    return np.where(out, OUTLINE, DETAIL).astype(np.int8)
