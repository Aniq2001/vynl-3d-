"""The lines where surfaces cross each other, as free lines (lines3d.py). Open surfaces too: nothing has to be a closed
solid, and the things themselves stay as they are. (Intersect Faces, in solid.py, draws such lines into the faces of
buildings; Solid Tools > Intersect, in solid_ops.py, keeps the space two solids share.)
"""
from __future__ import annotations

import numpy as np
import shapely

from . import lines3d as ln
from .face_make import _chained, _joined

NEAR = 1e-6  # m: a corner this close to a plane lies in it
JOIN = 2e-5  # m: ends this close are one
PAIRS = 400_000  # triangle pairs worked out at once
MAX_TRIANGLES = 2_000_000


def _unit_normals(T) -> tuple:
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    size = np.linalg.norm(n, axis=1)
    ok = size > 1e-14
    n[ok] /= size[ok, None]
    return n, ok


def _on_plane(T, d) -> np.ndarray:
    """(k, 6, 3): where each triangle (corner distances *d* from a plane) meets that plane; NaN where nothing."""
    out = np.full((len(T), 6, 3), np.nan)
    for c in range(3):
        zero = d[:, c] == 0.0
        out[zero, c] = T[zero, c]
        e = (c + 1) % 3
        cut = d[:, c] * d[:, e] < 0.0
        t = d[cut, c] / (d[cut, c] - d[cut, e])
        out[cut, 3 + c] = T[cut, c] + t[:, None] * (T[cut, e] - T[cut, c])
    return out


def _cross(TA, TB) -> tuple:
    """(starts, ends) where the triangles of each pair cross. Pairs in one plane are left out."""
    na, oka = _unit_normals(TA)
    nb, okb = _unit_normals(TB)
    da = np.einsum("kij,kj->ki", TA - TB[:, :1], nb)
    db = np.einsum("kij,kj->ki", TB - TA[:, :1], na)
    da[np.abs(da) < NEAR] = 0.0
    db[np.abs(db) < NEAR] = 0.0
    line = np.cross(na, nb)
    size = np.linalg.norm(line, axis=1)
    ok = (oka & okb & (size > 1e-7) & ~(da > 0).all(1) & ~(da < 0).all(1) & ~(db > 0).all(1) & ~(db < 0).all(1)
          & ~(da == 0).all(1) & ~(db == 0).all(1))
    TA, TB, da, db, line = TA[ok], TB[ok], da[ok], db[ok], line[ok] / size[ok, None]
    if not len(TA):
        return np.zeros((0, 3)), np.zeros((0, 3))
    rows = np.arange(len(TA))
    ends = []
    for T, d in ((TA, da), (TB, db)):
        P = _on_plane(T, d)
        t = np.einsum("kij,kj->ki", P - TA[:, :1], line)
        lo, hi = np.nanargmin(t, axis=1), np.nanargmax(t, axis=1)
        ends.append((t[rows, lo], P[rows, lo], t[rows, hi], P[rows, hi]))
    (a0, A0, a1, A1), (b0, B0, b1, B1) = ends
    start = np.where((a0 >= b0)[:, None], A0, B0)
    end = np.where((a1 <= b1)[:, None], A1, B1)
    keep = np.minimum(a1, b1) - np.maximum(a0, b0) > 10 * NEAR
    return start[keep], end[keep]


def crossing_pieces(Va, Fa, Vb, Fb) -> tuple:
    """(starts, ends) of the pieces along which two meshes cross."""
    TA, TB = np.asarray(Va, float)[np.asarray(Fa, int)], np.asarray(Vb, float)[np.asarray(Fb, int)]
    none = np.zeros((0, 3)), np.zeros((0, 3))
    if not len(TA) or not len(TB):
        return none
    for _ in range(2):  # only the triangles near the other mesh's box
        lo, hi = TB.min(axis=(0, 1)) - NEAR, TB.max(axis=(0, 1)) + NEAR
        TA = TA[((TA.max(axis=1) >= lo) & (TA.min(axis=1) <= hi)).all(axis=1)]
        if not len(TA):
            return none
        TA, TB = TB, TA
    la, ha, lb, hb = TA.min(axis=1) - NEAR, TA.max(axis=1) + NEAR, TB.min(axis=1), TB.max(axis=1)
    tree = shapely.STRtree(shapely.box(la[:, 0], la[:, 1], ha[:, 0], ha[:, 1]))
    starts, ends = [none[0]], [none[1]]
    step = 20_000
    for k in range(0, len(TB), step):
        j, i = tree.query(shapely.box(lb[k:k + step, 0], lb[k:k + step, 1], hb[k:k + step, 0], hb[k:k + step, 1]))
        j = j + k
        ok = (la[i, 2] <= hb[j, 2]) & (ha[i, 2] >= lb[j, 2])
        i, j = i[ok], j[ok]
        for c in range(0, len(i), PAIRS):
            s, e = _cross(TA[i[c:c + PAIRS]], TB[j[c:c + PAIRS]])
            starts.append(s)
            ends.append(e)
    return np.vstack(starts), np.vstack(ends)


def _straightened(P, closed) -> tuple:
    """The run without corners that lie on the straight line between their neighbours."""
    P = np.asarray(P, float)
    while len(P) > 2:
        prev, nxt = np.roll(P, 1, axis=0), np.roll(P, -1, axis=0)
        d = nxt - prev
        size = np.linalg.norm(d, axis=1)
        off = np.linalg.norm(np.cross(P - prev, d), axis=1) / np.maximum(size, 1e-12)
        drop = (off < JOIN) & (size > JOIN)
        if not closed:
            drop[[0, -1]] = False
        drop[1:] &= ~drop[:-1]  # never two neighbours at once
        if closed and (len(P) - drop.sum() < 3 or (drop[0] and drop[-1])):
            drop[0] = False
        if not drop.any() or (closed and len(P) - drop.sum() < 3):
            break
        P = P[~drop]
    return P, closed


def runs_from_pieces(A, B) -> list:
    """Runs (lines3d.py) from loose pieces: each piece once, joined end to end, straight stretches in one go."""
    if not len(A):
        return []
    P, E = _joined(A, B, JOIN)
    return [_straightened(*r) for r in _chained(P, E)] if len(E) else []


def mesh_of(prj, item) -> tuple:
    """(V, F) of an item ("b" / "m" / "g", id) in the world; free lines in a group have no surface."""
    from .roofs import whole

    kind, iid = str(item[0])[:1], int(item[1])
    if kind == "b":
        V, F, _faces = whole(prj.building(iid)).triangles()
        return V, F
    if kind == "m":
        m = prj.model(iid)
        return (np.zeros((0, 3)), np.zeros((0, 3), np.int64)) if ln.is_lines(m) else m.world_mesh()
    bids, mids = prj.group_items(iid)
    Vs, Fs, k = [np.zeros((0, 3))], [np.zeros((0, 3), np.int64)], 0
    for sub in [("b", i) for i in sorted(bids)] + [("m", i) for i in sorted(mids)]:
        V, F = mesh_of(prj, sub)
        Vs.append(V)
        Fs.append(F + k)
        k += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def crossing_runs(prj, items, others=()) -> list:
    """The runs where the surfaces of *items* cross each other, and those of *others* (items as well)."""
    items = list(dict.fromkeys((str(k)[:1], int(i)) for k, i in items))
    others = [o for o in dict.fromkeys((str(k)[:1], int(i)) for k, i in others) if o not in items]
    if not items or len(items) + len(others) < 2:
        raise ValueError("Select two or more buildings or models that go through each other, or one that goes "
                         "through something else in the design.")
    meshes = [mesh_of(prj, it) for it in items + others]
    if sum(len(F) for _v, F in meshes) > MAX_TRIANGLES:
        raise ValueError("These models have too many triangles for this: select smaller ones, or Simplify them first.")
    A, B = [np.zeros((0, 3))], [np.zeros((0, 3))]
    for i in range(len(items)):
        for j in range(i + 1, len(meshes)):
            a, b = crossing_pieces(*meshes[i], *meshes[j])
            A.append(a)
            B.append(b)
    return runs_from_pieces(np.vstack(A), np.vstack(B))


def add_crossing(prj, runs, name: str = "Crossing lines") -> int:
    """The runs as one line object. One undo step. Returns its id."""
    if not runs:
        raise ValueError("These surfaces do not cross each other: no lines to draw. (Faces that only lie on each "
                         "other, in one plane, do not cross.)")
    prj.checkpoint()
    return ln.add_lines(prj, runs, name).id
