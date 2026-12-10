"""Solid Tools engine: union, subtract and intersect of two closed triangle meshes (our own code; the classic BSP-tree
polygon method). The fast engine is Rust (``_core.csg``, rust/src/csg.rs); this module is its Python twin, with the
same steps and the same tolerance, used when the fast part is not built.

A mesh is ``(V (n, 3) float, F (m, 3) int, UV (n, 2) float | None, tag (m,) int)``. Every triangle carries its tag
(which input face, which material) and every vertex its UV; where a face is split, the new corner's UV is the linear
mix of the edge's two ends. Output polygons are welded and cut into triangles (a fan; round the middle when a polygon
has a corner on a straight side, so no sliver triangle is lost).

Box guard: triangles of one input wholly outside the other's box can't touch it, so they skip the trees: kept for a
union, kept from the first for a subtract (the second's dropped), dropped for an intersect.
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-6  # how far off a plane still counts as on it
WELD = 1e-7  # output corners closer than this are one corner
TWIN_LIMIT = 20_000  # the Python twin refuses more triangles than this entering the trees
OPS = ("union", "subtract", "intersect")


class TooBig(Exception):
    """Too many triangles for the Python twin: build the fast part (tools/build_rust.py)."""


# ---------------------------------------------------------------------------------------------- small mesh helpers
def box_mesh(lo, hi, tag: int = 0) -> tuple:
    """A closed box from corner *lo* to corner *hi* (outward faces, no UV)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    return V, F, None, np.full(len(F), int(tag), np.int64)


def mesh_volume(V, F) -> float:
    V, F = np.asarray(V, float), np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return 0.0
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def open_edges(F) -> int:
    """How many edges only one triangle uses (0 for a closed mesh whose corners are shared)."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return 0
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _u, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


# ---------------------------------------------------------------------------------------------- the BSP twin
# A vertex is a tuple (x, y, z, u, v); a polygon is (vertices, plane (nx, ny, nz, w), tag).
def _plane(verts):
    ax, ay, az = verts[0][0], verts[0][1], verts[0][2]
    ux, uy, uz = verts[1][0] - ax, verts[1][1] - ay, verts[1][2] - az
    vx, vy, vz = verts[2][0] - ax, verts[2][1] - ay, verts[2][2] - az
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-15:
        return None
    nx, ny, nz = nx / length, ny / length, nz / length
    return nx, ny, nz, nx * ax + ny * ay + nz * az


def _cut(vi, vj, plane):
    """Where edge vi-vj crosses the plane, worked out from the edge's lower end so both faces of an edge agree."""
    a, b = (vi, vj) if vi[:3] <= vj[:3] else (vj, vi)
    nx, ny, nz, w = plane
    ta = nx * a[0] + ny * a[1] + nz * a[2] - w
    tb = nx * b[0] + ny * b[1] + nz * b[2] - w
    t = ta / (ta - tb)
    return tuple(a[k] + (b[k] - a[k]) * t for k in range(5))


def _split(plane, poly, cofront, coback, front, back):
    nx, ny, nz, w = plane
    verts = poly[0]
    types = []
    ptype = 0
    for v in verts:
        t = nx * v[0] + ny * v[1] + nz * v[2] - w
        ty = 2 if t < -EPS else (1 if t > EPS else 0)
        ptype |= ty
        types.append(ty)
    if ptype == 0:
        pn = poly[1]
        (cofront if nx * pn[0] + ny * pn[1] + nz * pn[2] > 0 else coback).append(poly)
    elif ptype == 1:
        front.append(poly)
    elif ptype == 2:
        back.append(poly)
    else:
        fv, bv = [], []
        n = len(verts)
        for i in range(n):
            j = (i + 1) % n
            ti, tj = types[i], types[j]
            vi = verts[i]
            if ti != 2:
                fv.append(vi)
            if ti != 1:
                bv.append(vi)
            if (ti | tj) == 3:
                v = _cut(vi, verts[j], plane)
                fv.append(v)
                bv.append(v)
        if len(fv) >= 3:
            front.append((fv, poly[1], poly[2]))
        if len(bv) >= 3:
            back.append((bv, poly[1], poly[2]))


def _flip(poly):
    nx, ny, nz, w = poly[1]
    return poly[0][::-1], (-nx, -ny, -nz, -w), poly[2]


class _Node:
    __slots__ = ("plane", "front", "back", "polygons")

    def __init__(self, polygons=None):
        self.plane = self.front = self.back = None
        self.polygons = []
        if polygons:
            self.build(polygons)

    def _nodes(self):
        out, todo = [], [self]
        while todo:
            n = todo.pop()
            out.append(n)
            todo += [c for c in (n.front, n.back) if c is not None]
        return out

    def build(self, polygons):
        todo = [(self, list(polygons))]
        while todo:
            node, polys = todo.pop()
            if not polys:
                continue
            if node.plane is None:
                node.plane = polys[0][1]
            front, back = [], []
            for p in polys:
                _split(node.plane, p, node.polygons, node.polygons, front, back)
            if front:
                node.front = node.front or _Node()
                todo.append((node.front, front))
            if back:
                node.back = node.back or _Node()
                todo.append((node.back, back))

    def invert(self):
        for n in self._nodes():
            n.polygons = [_flip(p) for p in n.polygons]
            if n.plane is not None:
                nx, ny, nz, w = n.plane
                n.plane = (-nx, -ny, -nz, -w)
            n.front, n.back = n.back, n.front

    def clip_polygons(self, polygons) -> list:
        """The parts of *polygons* outside the solid this tree holds."""
        out, todo = [], [(self, list(polygons))]
        while todo:
            node, polys = todo.pop()
            if node.plane is None:
                out += polys
                continue
            front, back = [], []
            for p in polys:
                _split(node.plane, p, front, back, front, back)
            if node.front is not None:
                todo.append((node.front, front))
            else:
                out += front
            if node.back is not None:
                todo.append((node.back, back))
        return out

    def clip_to(self, other: "_Node"):
        for n in self._nodes():
            n.polygons = other.clip_polygons(n.polygons)

    def all_polygons(self) -> list:
        out = []
        for n in self._nodes():
            out += n.polygons
        return out


def _bsp(op: str, pa: list, pb: list) -> list:
    a, b = _Node(pa), _Node(pb)
    if op == "union":
        a.clip_to(b)
        b.clip_to(a)
        b.invert()
        b.clip_to(a)
        b.invert()
        a.build(b.all_polygons())
        return a.all_polygons()
    if op == "subtract":
        a.invert()
        a.clip_to(b)
        b.clip_to(a)
        b.invert()
        b.clip_to(a)
        b.invert()
        a.build(b.all_polygons())
        a.invert()
        return a.all_polygons()
    a.invert()  # intersect
    b.clip_to(a)
    b.invert()
    a.clip_to(b)
    b.clip_to(a)
    a.build(b.all_polygons())
    a.invert()
    return a.all_polygons()


# ---------------------------------------------------------------------------------------------- in and out
def _unpack(mesh) -> tuple:
    V, F, UV, tag = mesh
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    UV = np.zeros((len(V), 2)) if UV is None else np.asarray(UV, float).reshape(-1, 2)
    tag = np.zeros(len(F), np.int64) if tag is None else np.asarray(tag, np.int64).reshape(-1)
    return V, F, UV, tag


def _near_box(V, F, lo, hi) -> np.ndarray:
    """Which triangles reach into the box lo..hi (grown by EPS)."""
    if not len(F):
        return np.zeros(0, bool)
    T = V[F]
    return np.all(T.max(axis=1) >= lo - EPS, axis=1) & np.all(T.min(axis=1) <= hi + EPS, axis=1)


def _polygons(V, F, UV, tag, keep) -> list:
    out = []
    for i in np.nonzero(keep)[0]:
        verts = [(float(V[k, 0]), float(V[k, 1]), float(V[k, 2]), float(UV[k, 0]), float(UV[k, 1])) for k in F[i]]
        plane = _plane(verts)
        if plane is not None:
            out.append((verts, plane, int(tag[i])))
    return out


def _from_triangles(V, F, UV, tag, keep) -> list:
    """Triangles that skip the trees, as polygons (no plane needed)."""
    return [([(float(V[k, 0]), float(V[k, 1]), float(V[k, 2]), float(UV[k, 0]), float(UV[k, 1])) for k in F[i]],
             None, int(tag[i])) for i in np.nonzero(keep)[0]]


def _to_mesh(polys, has_uv: bool) -> tuple:
    """Weld the polygons' corners and cut them into triangles."""
    index, V, UV, F, T = {}, [], [], [], []

    def vid(v):
        key = (round(v[0] / WELD), round(v[1] / WELD), round(v[2] / WELD))
        if has_uv:
            key += (round(v[3] / WELD), round(v[4] / WELD))
        i = index.get(key)
        if i is None:
            i = index[key] = len(V)
            V.append(v[:3])
            UV.append(v[3:5])
        return i

    loops = []
    for verts, _plane_, tag in polys:
        ids = []
        for v in verts:
            i = vid(v)
            if not ids or ids[-1] != i:
                ids.append(i)
        while len(ids) > 1 and ids[0] == ids[-1]:
            ids.pop()
        if len(ids) >= 3:
            loops.append((ids, tag))
    loops = _mend_t_junctions(loops, np.array(V, float).reshape(-1, 3))
    for ids, tag in loops:
        P = np.array([V[i] for i in ids])
        e = np.roll(P, -1, axis=0) - P
        turn = np.linalg.norm(np.cross(np.roll(e, 1, axis=0), e), axis=1)
        if len(ids) > 3 and turn.min() <= 1e-12 * max(1.0, float(np.abs(P).max())) ** 2:
            c = P.mean(axis=0)  # a corner on a straight side: round the middle keeps it
            cuv = np.array([UV[i] for i in ids]).mean(axis=0)
            m = vid((*c, *cuv))
            for k in range(len(ids)):
                F.append((m, ids[k], ids[(k + 1) % len(ids)]))
                T.append(tag)
        else:
            for k in range(1, len(ids) - 1):
                F.append((ids[0], ids[k], ids[k + 1]))
                T.append(tag)
    V = np.array(V, float).reshape(-1, 3)
    F = np.array(F, np.int64).reshape(-1, 3)
    if len(F):  # a triangle with no area (three corners in a line) adds nothing
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        ok = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-14
        F, T = F[ok], np.array(T, np.int64)[ok]
    else:
        T = np.zeros(0, np.int64)
    return V, F, (np.array(UV, float).reshape(-1, 2) if has_uv else None), np.asarray(T, np.int64)


def _mend_t_junctions(loops, V) -> list:
    """Where a corner of one face sits on the side of the next face (that face wasn't split there), put the corner
    into that side too, so every edge is shared by two faces and the result stays closed."""
    sides = {}
    for n, (ids, _tag) in enumerate(loops):
        for k in range(len(ids)):
            sides[(ids[k], ids[(k + 1) % len(ids)])] = n
    lonely = [(i, j) for (i, j) in sides if (j, i) not in sides]
    if not lonely:
        return loops
    cand = np.array(sorted({i for e in lonely for i in e}), np.int64)
    P = V[cand]
    extra = {}
    for i, j in lonely:
        a, b = V[i], V[j]
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-24:
            continue
        t = (P - a) @ ab / L2
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        on = (t > 1e-9) & (t < 1 - 1e-9) & (d < EPS) & (cand != i) & (cand != j)
        if on.any():
            order = np.argsort(t[on])
            extra[(i, j)] = [int(c) for c in cand[on][order]]
    if not extra:
        return loops
    out = []
    for ids, tag in loops:
        new = []
        for k in range(len(ids)):
            i, j = ids[k], ids[(k + 1) % len(ids)]
            new.append(i)
            new += extra.get((i, j), [])
        out.append((new, tag))
    return out


def _python_csg(op, a, b, has_uv) -> tuple:
    Va, Fa, UVa, ta = a
    Vb, Fb, UVb, tb = b
    if len(Fb):
        near_a = _near_box(Va, Fa, Vb.min(axis=0), Vb.max(axis=0))
    else:
        near_a = np.zeros(len(Fa), bool)
    if len(Fa):
        near_b = _near_box(Vb, Fb, Va.min(axis=0), Va.max(axis=0))
    else:
        near_b = np.zeros(len(Fb), bool)
    if int(near_a.sum() + near_b.sum()) > TWIN_LIMIT:
        raise TooBig("This model is too big without the fast part (tools/build_rust.py).")
    pa, pb = _polygons(Va, Fa, UVa, ta, near_a), _polygons(Vb, Fb, UVb, tb, near_b)
    polys = _bsp(op, pa, pb) if (pa and pb) or op == "union" else []
    if op == "subtract" and pa and not pb:
        polys = pa
    if op == "union":
        polys += _from_triangles(Va, Fa, UVa, ta, ~near_a) + _from_triangles(Vb, Fb, UVb, tb, ~near_b)
    elif op == "subtract":
        polys += _from_triangles(Va, Fa, UVa, ta, ~near_a)
    return _to_mesh(polys, has_uv)


def _rust():
    try:
        from . import _core
    except ImportError:
        return None
    return getattr(_core, "csg", None)


def csg(op: str, a: tuple, b: tuple, engine: str = "auto") -> tuple:
    """*a* union / subtract (a − b) / intersect *b*, as a new mesh (V, F, UV | None, tag)."""
    if op not in OPS:
        raise ValueError(f"Unknown solid operation {op!r}.")
    has_uv = a[2] is not None or b[2] is not None
    A, B = _unpack(a), _unpack(b)
    fast = _rust() if engine in ("auto", "rust") else None
    if engine == "rust" and fast is None:
        raise RuntimeError("The fast part is not built (tools/build_rust.py).")
    if fast is not None:
        V, F, UV, tag = fast(op, *A, *B)
        V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
        return V, F, (np.asarray(UV, float).reshape(-1, 2) if has_uv else None), np.asarray(tag, np.int64)
    return _python_csg(op, A, B, has_uv)
