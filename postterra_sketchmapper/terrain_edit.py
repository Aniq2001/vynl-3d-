"""SketchUp's Add Detail and Flip Edge as geometry: a terrain's triangles cut finer, or the edge between two of them
turned (the tools are in ui/terrain_tools.py).

Both leave every old point where it is. Corners at the same place count as one corner, so a terrain whose parts or
pictures do not share their points is cut the same on both sides of a seam: no cracks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_FACES = 1_000_000  # triangles a terrain may have after Add Detail


def weld(V) -> np.ndarray:
    """For each point the number of its place: points within 0.01 mm of each other share one."""
    _, ids = np.unique(np.round(np.asarray(V, float) * 1e5).astype(np.int64), axis=0, return_inverse=True)
    return np.asarray(ids).reshape(-1)


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _holding(V, F, xy, eps=1e-9) -> np.ndarray:
    """Which triangles have plan point *xy* in them (or on their edge)."""
    T = np.asarray(V, float)[F][:, :, :2]
    p = np.asarray(xy, float)[:2]
    c = np.stack([_cross(T[:, i], T[:, (i + 1) % 3], p) for i in range(3)], axis=1)
    area = _cross(T[:, 0], T[:, 1], T[:, 2])
    s = np.sign(area)[:, None]
    return (np.abs(area) > 1e-12) & (c * s >= -eps * np.maximum(np.abs(area), 1.0)[:, None]).all(axis=1)


def _edge_distance(V, F, xy) -> np.ndarray:
    """(M, 3): how far plan point *xy* is from each triangle's edges 0-1, 1-2, 2-0."""
    T = np.asarray(V, float)[F][:, :, :2]
    p = np.asarray(xy, float)[:2]
    A, B = T, np.roll(T, -1, axis=1)
    d = B - A
    L = np.maximum((d ** 2).sum(axis=2), 1e-18)
    t = np.clip(((p - A) * d).sum(axis=2) / L, 0.0, 1.0)
    return np.linalg.norm(A + d * t[..., None] - p, axis=2)


def _round(V, F, xy, r: float) -> np.ndarray:
    """The triangles whose box in plan comes within *r* of *xy*: the only ones worth a closer look."""
    keep = np.arange(len(F))
    for axis in (0, 1):
        c = np.ascontiguousarray(V[:, axis])
        a, b, d = c[F[keep, 0]], c[F[keep, 1]], c[F[keep, 2]]
        p = float(xy[axis])
        keep = keep[(np.minimum(np.minimum(a, b), d) <= p + r) & (np.maximum(np.maximum(a, b), d) >= p - r)]
    return keep


def faces_near(V, F, xy, radius: float) -> np.ndarray:
    """The triangles (numbers) the circle round plan point *xy* touches: at least the one under the point, if any."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    if not len(F):
        return np.zeros(0, np.int64)
    at = _round(V, F, xy, float(radius) + 1e-6)
    return at[_holding(V, F[at], xy) | (_edge_distance(V, F[at], xy).min(axis=1) < float(radius))]


def edges_of(F) -> np.ndarray:
    """(K, 2): each edge of these triangles once."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    return np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)


def add_detail(V, F, chosen=None):
    """Cut the *chosen* triangles (numbers; None: all) into four each. Their neighbours are cut in two or four where
    needed, so no edge has a point on it that the triangle next to it does not know (no cracks).

    Returns (parents, F2, source): each new point k (numbered len(V) + k) lies halfway between the old points
    parents[k]; F2 the triangles; source[i] the old triangle that F2[i] is a piece of."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64).reshape(-1, 3)
    n = len(F)
    ids = weld(V)
    corner = np.stack([F, np.roll(F, -1, axis=1)], axis=2)  # (n, 3, 2): the points of edges 0-1, 1-2, 2-0
    place = np.sort(ids[corner], axis=2).reshape(-1, 2)
    _, edge = np.unique(place, axis=0, return_inverse=True)  # edges by place: shared across seams
    edge = np.asarray(edge).reshape(n, 3)
    full = np.zeros(n, bool)
    full[slice(None) if chosen is None else np.asarray(chosen, np.int64)] = True
    cut = np.zeros(int(edge.max()) + 1 if n else 0, bool)
    while True:
        cut[edge[full].ravel()] = True
        grown = full | (cut[edge].sum(axis=1) >= 2)  # two edges cut: cut the third as well (better triangles)
        if grown.sum() == full.sum():
            break
        full = grown
    marks = cut[edge]
    own = np.sort(corner, axis=2)  # (n, 3, 2): new points by the points they lie between, so pictures stay in place
    parents, at = np.unique(own[marks], axis=0, return_inverse=True)
    mid = np.full((n, 3), -1, np.int64)
    mid[marks] = len(V) + np.asarray(at).reshape(-1)
    out, source = [F[~marks.any(axis=1)]], [np.nonzero(~marks.any(axis=1))[0]]
    w = np.nonzero(full)[0]
    a, b, c = F[w].T
    ab, bc, ca = mid[w].T
    for tri in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
        out.append(np.column_stack(tri))
        source.append(w)
    for k in range(3):  # one edge cut: in two, from its middle to the corner opposite
        w = np.nonzero(marks[:, k] & ~full)[0]
        a, b, c = F[w, k], F[w, (k + 1) % 3], F[w, (k + 2) % 3]
        m = mid[w, k]
        out += [np.column_stack([a, m, c]), np.column_stack([m, b, c])]
        source += [w, w]
    return parents, np.vstack(out), np.concatenate(source)


@dataclass
class Edge:
    """An edge of a terrain and the two triangles at it. *why* says why it cannot be turned ("" when it can)."""

    faces: tuple  # (f, g); g None at the terrain's rim
    ends: tuple  # the points it joins now
    across: tuple  # the points it would join
    why: str = ""

    def turned(self, F) -> np.ndarray:
        """The triangles with this edge turned."""
        if self.why:
            raise ValueError(self.why)
        F = np.array(F, np.int64)
        (a, b), (c, d) = self.ends, self.across
        F[self.faces[0]], F[self.faces[1]] = (a, d, c), (d, b, c)
        return F


RIM = "That edge is on the terrain's rim: there is no second triangle to turn it into"
FOLD = "That edge can't be turned: the ground would fold over itself there"
MORE = "That edge can't be turned: more than two triangles meet there"


def edge_at(V, F, xy, ids=None) -> Edge | None:
    """The terrain's edge nearest plan point *xy*, looked for in the triangle there (None: no triangle there).
    *ids*: weld(V), when it is known already."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64).reshape(-1, 3)
    inside = _round(V, F, xy, 1e-6) if len(F) else np.zeros(0, np.int64)
    inside = inside[_holding(V, F[inside], xy)]
    if not len(inside):
        return None
    d = _edge_distance(V, F[inside], xy)
    i, k = np.unravel_index(int(np.argmin(d)), d.shape)
    f = int(inside[i])
    a, b, c = (int(F[f, (k + j) % 3]) for j in range(3))
    ids = weld(V) if ids is None else ids
    W = ids[F]
    at = np.nonzero((W == ids[a]).any(axis=1) & (W == ids[b]).any(axis=1))[0]
    others = [int(g) for g in at if g != f]
    if not others:
        return Edge((f, None), (a, b), (c, c), RIM)
    g = others[0]
    d_ = next(int(v) for v in F[g] if ids[v] not in (ids[a], ids[b]))
    if len(others) > 1:
        return Edge((f, g), (a, b), (c, d_), MORE)
    way = np.sign(_cross(V[a], V[b], V[c]))
    A = way * _cross(V[a], V[d_], V[c])
    B = way * _cross(V[d_], V[b], V[c])
    small = 1e-6 * max(float(np.ptp(V[[a, b, c, d_], :2], axis=0).max()) ** 2, 1e-9)
    return Edge((f, g), (a, b), (c, d_), "" if A > small and B > small else FOLD)
