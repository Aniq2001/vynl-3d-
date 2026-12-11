"""Contour lines of a terrain mesh (pure NumPy marching triangles, no window).

``contour_lines(V, F, interval, index_every)`` gives ``[(level, is_index, pts (N, 3)), ...]`` sorted by level.

A vertex counts as on or above level ``k * interval`` when ``floor(z / interval) >= k``; a triangle is cut by
the level when its vertices are not all on one side. Using the whole-number band of each vertex keeps the
test exact (no rounding can make two triangles disagree about a shared edge). Each cut triangle gives one
segment between two of its edges; segments are chained into polylines through the edges they share, so a
line round a hill comes back to its first point."""
from __future__ import annotations

import numpy as np

_EA = np.array([0, 1, 2])
_EB = np.array([1, 2, 0])


def is_index_level(level: float, interval: float, index_every: int) -> bool:
    return bool(index_every) and int(round(level / interval)) % int(index_every) == 0


def _chain(S0, S1, n):
    """Polylines (lists of node ids) through undirected segments S0[i]-S1[i] over nodes 0..n-1."""
    m = len(S0)
    ends = np.concatenate([S0, S1])
    seg = np.concatenate([np.arange(m), np.arange(m)])
    order = np.argsort(ends, kind="stable")
    sorted_nodes = ends[order]
    deg = np.bincount(ends, minlength=n)
    pos = np.searchsorted(sorted_nodes, np.arange(n))
    nb1 = np.full(n, -1, np.int64)
    nb2 = np.full(n, -1, np.int64)
    has1 = deg >= 1
    nb1[has1] = seg[order[pos[has1]]]
    has2 = deg >= 2
    nb2[has2] = seg[order[pos[has2] + 1]]
    s0, s1, n1, n2 = S0.tolist(), S1.tolist(), nb1.tolist(), nb2.tolist()
    seen = bytearray(m)
    out = []

    def walk(u, s):
        path = [u]
        while s >= 0:
            seen[s] = 1
            a, b = s0[s], s1[s]
            u = b if a == u else a
            path.append(u)
            c1, c2 = n1[u], n2[u]
            if c1 >= 0 and not seen[c1]:
                s = c1
            elif c2 >= 0 and not seen[c2]:
                s = c2
            else:
                s = -1
        return path

    for u in np.flatnonzero(deg == 1).tolist():  # open lines start at a loose end
        s = n1[u]
        if not seen[s]:
            out.append(walk(u, s))
    for s in range(m):  # what is left: closed loops (and branches at odd non-manifold edges)
        if not seen[s]:
            out.append(walk(s0[s], s))
    return out


def contour_lines(V, F, interval: float = 1.0, index_every: int = 5):
    """[(level, is_index, pts (N, 3)), ...] for every level ``k * interval`` that cuts the terrain (V, F)."""
    interval = float(interval)
    if not interval > 0:
        raise ValueError("The contour interval must be more than 0.")
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F) or not len(V):
        return []
    z = V[:, 2]
    q = np.floor(z / interval).astype(np.int64)
    Q = q[F]
    k0 = Q.min(1) + 1
    k1 = Q.max(1)
    cnt = np.maximum(k1 - k0 + 1, 0)
    total = int(cnt.sum())
    if not total:
        return []
    tri = np.repeat(np.arange(len(F)), cnt)
    start = np.cumsum(cnt) - cnt
    k = np.repeat(k0, cnt) + (np.arange(total) - np.repeat(start, cnt))
    order = np.argsort(k, kind="stable")
    tri, k = tri[order], k[order]

    above = Q[tri] >= k[:, None]  # (P, 3)
    cut = above[:, _EA] != above[:, _EB]  # exactly two edges per pair
    e1 = np.argmax(cut, 1)
    e2 = 2 - np.argmax(cut[:, ::-1], 1)
    Ft = F[tri]
    rows = np.arange(len(tri))
    N = np.int64(len(V))

    def key(e):
        a, b = Ft[rows, _EA[e]], Ft[rows, _EB[e]]
        return np.minimum(a, b) * N + np.maximum(a, b)

    K1, K2 = key(e1), key(e2)
    levels, first = np.unique(k, return_index=True)
    bounds = list(first) + [len(k)]
    out = []
    for li, kk in enumerate(levels.tolist()):
        lo_, hi_ = bounds[li], bounds[li + 1]
        level = kk * interval
        ukeys, inv = np.unique(np.concatenate([K1[lo_:hi_], K2[lo_:hi_]]), return_inverse=True)
        m = hi_ - lo_
        va, vb = ukeys // N, ukeys % N
        za, zb = z[va], z[vb]
        t = np.clip((level - za) / (zb - za), 0.0, 1.0)
        P = V[va] + t[:, None] * (V[vb] - V[va])
        P[:, 2] = level
        flag = is_index_level(level, interval, index_every)
        for path in _chain(inv[:m], inv[m:], len(ukeys)):
            pts = P[path]
            keep = np.ones(len(pts), bool)
            keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)  # drop repeats where a line runs through a vertex
            pts = pts[keep]
            if len(pts) >= 2:
                out.append((level, flag, pts))
    return out
