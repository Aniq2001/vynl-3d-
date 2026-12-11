"""Hidden lines for drawing sheets: which parts of each model edge are seen and which are hidden behind faces, in a
plan (cut by a plane), a section or an elevation.

Ported from SketchCraft (MIT licence, https://github.com/jasonsutter87/sketchcraft; its licence text ships as
``LICENSE-sketchcraft.txt`` beside this package): ``core/src/draft/hidden.rs`` (sampling each edge, bisecting where it
goes from seen to hidden, cutting triangles and edges by a section plane), ``core/src/draft/project.rs`` (the parallel
projection of plans, sections and elevations) and ``core/src/draft/ir.rs`` (``clip_line``). SketchCraft casts its rays
through a BVH; here NumPy tests each sample against the triangles binned in a grid over the frame, which never changes
an answer, only how many triangles are tried.

Coordinates: world metres in, *view mm* out (the view's own paper millimetres, x right, y up, (0, 0) at the anchor).

The rules (``rust/src/draft/`` follows them word for word, and ``spans_numpy`` is the reference it is checked against):

0. Triangles and edges with any non-finite coordinate (NaN, inf) are dropped. The anchor is subtracted from every
   triangle corner, every edge end and the clip origin first, and everything below works in these anchor-relative
   coordinates (the projection's anchor is then the origin). Clipping far from the world origin would otherwise round
   the cut walls' new corners off their planes, and such nearly edge-on walls hide their own foot edges.
1. Occluders: ``tris`` clipped by ``clip`` (``clip_triangles``); those whose projected bounding box misses ``rect``
   dropped. With ``a``, ``b``, ``c`` the anchor-relative corners: ``A = a``, ``E1 = b - a``, ``E2 = c - a``.
   ``far = max(1, max |coordinate| of the three corners)`` over all kept occluders, ``reach = 4*far + 10``,
   ``tmin = max(1e-4, 2e-6*reach)``.
2. Each edge (anchor-relative ends, ``o`` the anchor-relative clip origin): plane clip - skip when both ends have
   ``da = (p-o).n < 0``; ``da < 0`` -> ``ta = da/(da-db)``, ``db < 0`` -> ``tb = da/(da-db)`` (else 0, 1); ``s``, ``e``
   the clipped ends; project; ``clip_line`` against ``rect`` -> ``(t0, t1)`` or skip; ``len`` = paper length of the
   kept part; skip ``len < MIN_LEN``.
3. Samples: ``n = clamp(ceil(len / SAMPLE_SPACING), 8, 4000)`` at ``u = i/n``, ``i = 0..n``, along the kept part
   (``p = S + (E - S)*u`` with ``S = s + (e-s)*t0``, ``E = s + (e-s)*t1``).
4. ``visible(p)`` (``p`` anchor-relative): no occluder with, for ``d = -look``: ``det = E1.(d x E2)``,
   ``|det| >= DET_MIN``; ``S = p - A``; ``u = S.(d x E2)/det`` in ``[-BARY_TOL, 1+BARY_TOL]``; ``Q = S x E1``;
   ``v = d.Q/det >= -BARY_TOL``; ``u + v <= 1 + BARY_TOL``; ``t = E2.Q/det`` with ``tmin < t < 2*reach``.
5. Where visibility changes between samples ``i`` and ``i+1``: bisect ``(lo, hi)`` while ``(hi-lo)*len > RESOLUTION``;
   ``mid``; ``visible(mid) == vis[i]`` -> ``lo = mid``, else ``hi = mid``; the change is at ``(lo+hi)/2``. At most
   ``BISECT_ROUNDS`` rounds (past about 4.5e14 mm the interval stops shrinking in float64).
6. Spans between changes, ``(u0, u1, vis)``; drop spans shorter than ``MIN_LEN`` on paper (``(u1-u0)*len``); map
   ``u`` -> ``h = t0 + (t1-t0)*u`` -> ``g = ta + (tb-ta)*h`` (a fraction along the edge, as in world coordinates).

The grid (NumPy only): each occluder's projected box, grown by ``(1e-4 + 3e-5 * longest edge) * k`` mm (rule 4's
tolerance lets a hit sit up to ``2 * BARY_TOL * longest edge`` outside the triangle), is binned into square cells over
``rect`` of ``max(1, sqrt(rect area / 65536))`` mm, doubled while there are more than 8 million (triangle, cell)
entries; a sample is tested only against its cell's triangles, at most 4 million pairs at a time, and the bisection
rounds run for all changes at once. Each cell lists its triangles nearest the viewer first, by their least corner
depth less that same pad (in metres), and a sample tries only those listed before its own depth less ``tmin``: the
others can't satisfy ``t > tmin``. Both rely on ``right``, ``up`` and ``look`` being orthonormal, which ``Projection``
checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

SAMPLE_SPACING = 0.5    # paper mm between samples along an edge
RESOLUTION = 0.05       # paper mm: how finely a change between seen and hidden is placed
MIN_LEN = 0.02          # paper mm: edges and spans shorter than this are not drawn
BARY_TOL = 1e-5         # how far outside a triangle (in its own barycentric terms) a ray still hits it
DET_MIN = 1e-12         # triangles seen edge-on (or vanishingly small) hide nothing
BISECT_ROUNDS = 64      # most bisection rounds per change (rule 5)

# the NumPy grid: a speed-up that never changes an answer
_GRID_CELLS = 65536             # about this many cells over the frame, none smaller than 1 mm
_GRID_MAX_ENTRIES = 8_000_000   # (triangle, cell) entries before the cells are made twice as large
_GRID_PAD = 1e-4                # metres added round every occluder's box ...
_GRID_PAD_PER_M = 3e-5          # ... plus this much per metre of its longest edge (>= 2 * BARY_TOL)
_DEPTH_FILTER = True            # skip a cell's triangles that lie wholly behind the sample
_CHUNK_PAIRS = 4_000_000        # (sample, triangle) pairs tested at once
_BATCH_SAMPLES = 1_000_000      # samples per batch of edges

_EMPTY = np.zeros((0, 4), dtype=np.float64)


def _vec3(v) -> np.ndarray:
    a = np.array(v, dtype=np.float64).reshape(3)
    a.setflags(write=False)
    return a


def _dot(q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Row-wise q . w for (N, 3) q and a (3,) w, always summed x, y, z in that order."""
    return q[:, 0] * w[0] + q[:, 1] * w[1] + q[:, 2] * w[2]


@dataclass(frozen=True)
class Projection:
    """A parallel projection onto a view: world point -> view mm. ``right``, ``up`` and ``look`` are unit vectors
    (``look`` points into the scene, away from the viewer), ``k`` is paper mm per metre (``1000 / scale``)."""

    anchor: np.ndarray
    right: np.ndarray
    up: np.ndarray
    look: np.ndarray
    k: float

    def __post_init__(self):
        for name in ("anchor", "right", "up", "look"):
            object.__setattr__(self, name, _vec3(getattr(self, name)))
        object.__setattr__(self, "k", float(self.k))
        # the grid and the depth filter of the NumPy engine rely on a true parallel projection
        axes = np.stack([self.right, self.up, self.look])
        if not (np.isfinite(axes).all() and np.isfinite(self.anchor).all() and self.k > 0 and math.isfinite(self.k)):
            raise ValueError("a projection needs a finite anchor and axes and a positive k")
        if np.abs(axes @ axes.T - np.eye(3)).max() > 1e-12:
            raise ValueError("a projection's right, up and look must be unit vectors at right angles")

    def __eq__(self, other):
        if not isinstance(other, Projection):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def _key(self):
        return (*map(tuple, (self.anchor.tolist(), self.right.tolist(), self.up.tolist(), self.look.tolist())), self.k)

    @classmethod
    def plan(cls, anchor, scale) -> "Projection":
        """Looking straight down: X to the right, Y up the paper."""
        return cls(anchor, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), _k(scale))

    @classmethod
    def side(cls, anchor, look_xy, scale) -> "Projection":
        """Looking level along *look_xy* (a section or an elevation): Z up the paper, right = look x Z."""
        lx, ly = float(look_xy[0]), float(look_xy[1])
        h = math.hypot(lx, ly)
        if not math.isfinite(h):
            raise ValueError(f"a side view's direction to look in must be numbers, not {tuple(look_xy)!r}")
        if h < 1e-9:
            raise ValueError(f"a side view needs a level direction to look in; {tuple(look_xy)!r} is too short "
                             f"(length {h:.3g}, under 1e-9) to tell which way that is")
        lx, ly = lx / h, ly / h
        return cls(anchor, (ly, -lx, 0.0), (0.0, 0.0, 1.0), (lx, ly, 0.0), _k(scale))

    def to_view(self, pts) -> np.ndarray:
        """(N, 3) world points -> (N, 2) view mm: ((p - anchor).right * k, (p - anchor).up * k)."""
        q = np.asarray(pts, dtype=np.float64).reshape(-1, 3) - self.anchor
        return np.stack([_dot(q, self.right) * self.k, _dot(q, self.up) * self.k], axis=1)

    def depth(self, pts) -> np.ndarray:
        """(N,) metres along ``look`` from the anchor: (p - anchor).look."""
        return _dot(np.asarray(pts, dtype=np.float64).reshape(-1, 3) - self.anchor, self.look)


def _k(scale) -> float:
    scale = float(scale)
    if not (scale > 0 and math.isfinite(scale)):
        raise ValueError(f"a drawing scale must be a positive number, not {scale!r}")
    return 1000.0 / scale


# ---------------------------------------------------------------------------------------------- clipping
def clip_triangles(tris, origin, normal) -> np.ndarray:
    """The parts of (T, 3, 3) triangles on the side of the plane through *origin* that *normal* points to
    (``normal.(p - origin) >= 0``), fan-triangulated, in input order, winding kept (SketchCraft ``clip_poly``)."""
    T = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    o, n = _vec3(origin), _vec3(normal)
    if len(T) == 0:
        return T.copy()
    d = _dot(T.reshape(-1, 3) - o, n).reshape(-1, 3)
    inside = d >= 0
    if inside.all():
        return T.copy()
    b, db = np.roll(T, -1, axis=1), np.roll(d, -1, axis=1)             # corner i+1 beside corner i
    crosses = inside != np.roll(inside, -1, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = T + (b - T) * (d / (d - db))[..., None]
    # clip_poly's order: corner 0, the crossing after it, corner 1, its crossing, corner 2, its crossing
    pts = np.empty((len(T), 6, 3))
    pts[:, 0::2], pts[:, 1::2] = T, x
    valid = np.empty((len(T), 6), dtype=bool)
    valid[:, 0::2], valid[:, 1::2] = inside, crosses
    poly = np.take_along_axis(pts, np.argsort(~valid, axis=1, kind="stable")[..., None], axis=1)
    count = valid.sum(axis=1)                                          # 0, 3 or 4 corners
    one, two = np.flatnonzero(count >= 3), np.flatnonzero(count >= 4)
    out = np.concatenate([poly[one][:, [0, 1, 2]], poly[two][:, [0, 2, 3]]])
    return out[np.argsort(np.concatenate([one * 2, two * 2 + 1]), kind="stable")]


def clip_line(a, b, rect):
    """The part of the 2D segment a->b inside *rect* (x0, y0, x1, y1), as parameters ``(t0, t1)`` along it, or None
    (Liang-Barsky, SketchCraft ``ir.rs`` ``clip_line``)."""
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    x0, y0, x1, y1 = (float(v) for v in rect)
    t0, t1 = 0.0, 1.0
    for p, q in ((-(bx - ax), ax - x0), (bx - ax, x1 - ax), (-(by - ay), ay - y0), (by - ay, y1 - ay)):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    return (t0, t1) if t0 < t1 else None


def _clip_lines(pa: np.ndarray, pb: np.ndarray, rect) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``clip_line`` for many segments at once: t0, t1 and whether anything is left."""
    x0, y0, x1, y1 = rect
    t0, t1 = np.zeros(len(pa)), np.ones(len(pa))
    ok = np.ones(len(pa), dtype=bool)
    dx, dy = pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1]
    for p, q in ((-dx, pa[:, 0] - x0), (dx, x1 - pa[:, 0]), (-dy, pa[:, 1] - y0), (dy, y1 - pa[:, 1])):
        flat = np.abs(p) < 1e-12
        ok &= ~(flat & (q < 0))
        t = q / np.where(flat, 1.0, p)
        t0 = np.where(~flat & (p < 0), np.maximum(t0, t), t0)
        t1 = np.where(~flat & (p > 0), np.minimum(t1, t), t1)
    return t0, t1, ok & (t0 < t1)


# ---------------------------------------------------------------------------------------------- occluders
class _Occluders:
    """Rule 1's triangles, ready for rule 4, binned in a grid over the frame. ``spans_numpy`` hands it anchor-relative
    triangles and a projection anchored at the origin (rule 0)."""

    def __init__(self, tris, proj: Projection, rect, clip):
        T = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
        T = T[np.isfinite(T).all(axis=(1, 2))]
        if clip is not None and len(T):
            T = clip_triangles(T, clip[0], clip[1])
        x0, y0, x1, y1 = rect
        V = proj.to_view(T.reshape(-1, 3)).reshape(-1, 3, 2)
        lo, hi = V.min(axis=1, initial=np.inf), V.max(axis=1, initial=-np.inf)
        keep = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
        T, lo, hi = T[keep], lo[keep], hi[keep]
        rel = T - proj.anchor
        far = max(1.0, float(np.abs(rel).max())) if len(T) else 1.0
        self.reach = 4.0 * far + 10.0
        self.tmin = max(1e-4, 2e-6 * self.reach)
        self.tmax = 2.0 * self.reach
        self.anchor, self.right, self.up, self.k = proj.anchor, proj.right, proj.up, proj.k
        self.d = -proj.look
        E1, E2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        P = np.cross(self.d, E2)
        det = E1[:, 0] * P[:, 0] + E1[:, 1] * P[:, 1] + E1[:, 2] * P[:, 2]
        good = np.abs(det) >= DET_MIN                       # the others can never hide anything (rule 4)
        rel, E1, E2, P, det, lo, hi = rel[good], E1[good], E2[good], P[good], det[good], lo[good], hi[good]
        longest = np.sqrt(np.max([(E1 * E1).sum(1), (E2 * E2).sum(1), ((E2 - E1) ** 2).sum(1)], axis=0)) if len(det) \
            else np.zeros(0)
        pad = _GRID_PAD + _GRID_PAD_PER_M * longest         # metres: a hit lies within 2 * BARY_TOL * longest of it
        # a hit is never nearer the viewer than this (depth along look, from the anchor): a sample whose depth less
        # tmin is not past it can't be hidden by the triangle. Triangles are kept in this order, so each cell's list
        # runs nearest first and a sample needs only the front of its list (the order changes no answer)
        key = _dot(rel.reshape(-1, 3), proj.look).reshape(-1, 3).min(axis=1, initial=np.inf) - pad
        o = np.argsort(key, kind="stable")
        rel, E1, E2, P, det, lo, hi, pad, key = rel[o], E1[o], E2[o], P[o], det[o], lo[o], hi[o], pad[o], key[o]
        A = rel[:, 0]
        self.look = proj.look
        self.count = len(det)
        # one contiguous array per component: gathers per (sample, triangle) pair stay cheap
        self.Ax, self.Ay, self.Az = (np.ascontiguousarray(A[:, i]) for i in range(3))
        self.E1x, self.E1y, self.E1z = (np.ascontiguousarray(E1[:, i]) for i in range(3))
        self.E2x, self.E2y, self.E2z = (np.ascontiguousarray(E2[:, i]) for i in range(3))
        self.Px, self.Py, self.Pz = (np.ascontiguousarray(P[:, i]) for i in range(3))
        self.det = det
        self._grid(lo, hi, pad * self.k, rect)
        self.cell_key = key[self.cell_tris]

    def _grid(self, lo, hi, grow, rect):
        x0, y0, x1, y1 = rect
        w, h = max(x1 - x0, 0.0), max(y1 - y0, 0.0)
        cell = max(1.0, math.sqrt(w * h / _GRID_CELLS))
        glo, ghi = lo - grow[:, None], hi + grow[:, None]
        while True:
            nx, ny = max(1, math.ceil(w / cell)), max(1, math.ceil(h / cell))
            i0, i1 = _cells(glo[:, 0], x0, cell, nx), _cells(ghi[:, 0], x0, cell, nx)
            j0, j1 = _cells(glo[:, 1], y0, cell, ny), _cells(ghi[:, 1], y0, cell, ny)
            wide = i1 - i0 + 1
            counts = wide * (j1 - j0 + 1)
            if int(counts.sum()) <= _GRID_MAX_ENTRIES or nx * ny == 1:
                break
            cell *= 2.0
        self.x0, self.y0, self.cell, self.nx, self.ny = x0, y0, cell, nx, ny
        total = int(counts.sum())
        tri = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        local = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        wr = np.repeat(wide, counts)
        cid = (np.repeat(j0, counts) + local // wr) * nx + np.repeat(i0, counts) + local % wr
        order = np.argsort(cid, kind="stable")
        self.cell_tris = tri[order]
        self.cell_start = np.zeros(nx * ny + 1, dtype=np.int64)
        np.cumsum(np.bincount(cid, minlength=nx * ny), out=self.cell_start[1:])

    def hidden(self, p: np.ndarray) -> np.ndarray:
        """(N,) True where something lies between the (N, 3) world point and the viewer (rule 4)."""
        out = np.zeros(len(p), dtype=bool)
        if self.count == 0 or len(p) == 0:
            return out
        q = p - self.anchor
        x, y = _dot(q, self.right) * self.k, _dot(q, self.up) * self.k
        c = _cells(y, self.y0, self.cell, self.ny) * self.nx + _cells(x, self.x0, self.cell, self.nx)
        start = self.cell_start[c]
        end = self.cell_start[c + 1]
        if _DEPTH_FILTER:
            # only the front of the cell's list, the triangles whose key is below the sample's depth less tmin
            end = _first_at_or_above(self.cell_key, start, end, _dot(q, self.look) - self.tmin)
        cnt = end - start
        cum = np.cumsum(cnt)
        before = cum - cnt
        total = int(cum[-1])
        qx, qy, qz = (np.ascontiguousarray(q[:, i]) for i in range(3))
        for p0 in range(0, total, _CHUNK_PAIRS):
            p1 = min(total, p0 + _CHUNK_PAIRS)
            first, last = np.searchsorted(cum, [p0, p1 - 1], side="right")
            ks = np.arange(first, last + 1)
            si = np.repeat(ks, np.minimum(cum[ks], p1) - np.maximum(before[ks], p0))
            tj = self.cell_tris[start[si] + (np.arange(p0, p1) - before[si])]
            out[self._hits(qx, qy, qz, si, tj)] = True
        return out

    def _hits(self, qx, qy, qz, si, tj):
        """The samples of the (sample, triangle) pairs whose ray toward the viewer hits the triangle (rule 4)."""
        Sx, Sy, Sz = qx[si] - self.Ax[tj], qy[si] - self.Ay[tj], qz[si] - self.Az[tj]
        det = self.det[tj]
        u = (Sx * self.Px[tj] + Sy * self.Py[tj] + Sz * self.Pz[tj]) / det
        m = np.flatnonzero((u >= -BARY_TOL) & (u <= 1 + BARY_TOL))
        Sx, Sy, Sz, u, det, si, tj = Sx[m], Sy[m], Sz[m], u[m], det[m], si[m], tj[m]
        e1x, e1y, e1z = self.E1x[tj], self.E1y[tj], self.E1z[tj]
        Qx, Qy, Qz = Sy * e1z - Sz * e1y, Sz * e1x - Sx * e1z, Sx * e1y - Sy * e1x
        d = self.d
        v = (d[0] * Qx + d[1] * Qy + d[2] * Qz) / det
        m = np.flatnonzero((v >= -BARY_TOL) & (u + v <= 1 + BARY_TOL))
        Qx, Qy, Qz, det, si, tj = Qx[m], Qy[m], Qz[m], det[m], si[m], tj[m]
        t = (self.E2x[tj] * Qx + self.E2y[tj] * Qy + self.E2z[tj] * Qz) / det
        return si[(t > self.tmin) & (t < self.tmax)]


def _first_at_or_above(keys: np.ndarray, lo: np.ndarray, hi: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Per row, the first index in ``keys[lo:hi]`` (ascending there) whose key is not below ``value``; hi if none."""
    lo, hi = lo.copy(), hi.copy()
    act = np.flatnonzero(lo < hi)
    while act.size:
        mid = (lo[act] + hi[act]) // 2
        below = keys[mid] < value[act]
        lo[act[below]] = mid[below] + 1
        hi[act[~below]] = mid[~below]
        act = act[lo[act] < hi[act]]
    return lo


def _cells(v: np.ndarray, origin: float, cell: float, n: int) -> np.ndarray:
    """Grid column (or row) of each view-mm coordinate, kept inside 0..n-1."""
    return np.clip(np.floor((v - origin) / cell), 0, n - 1).astype(np.int64)


# ---------------------------------------------------------------------------------------------- the NumPy engine
def spans_numpy(tris, edges, proj: Projection, rect, clip=None) -> np.ndarray:
    """``hidden_spans`` in NumPy (the reference engine): (S, 4) rows ``[edge index, g0, g1, visible 1.0|0.0]``."""
    rect = tuple(float(v) for v in rect)
    # rule 0: everything relative to the anchor before any clipping, so a design far from the origin rounds no worse
    # than one beside it (clipped in world coordinates, a cut wall's new corners leave its plane and it hides its foot)
    E = np.asarray(edges, dtype=np.float64).reshape(-1, 2, 3) - proj.anchor
    if len(E) == 0:
        return _EMPTY.copy()
    T = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3) - proj.anchor
    if clip is not None:
        clip = (_vec3(clip[0]) - proj.anchor, _vec3(clip[1]))
    proj = replace(proj, anchor=(0.0, 0.0, 0.0))
    occ = _Occluders(T, proj, rect, clip)
    a, b = E[:, 0], E[:, 1]
    ok = np.isfinite(E).all(axis=(1, 2))
    a, b = np.where(ok[:, None], a, 0.0), np.where(ok[:, None], b, 0.0)
    ta, tb = np.zeros(len(E)), np.ones(len(E))
    if clip is not None:
        o, n = _vec3(clip[0]), _vec3(clip[1])
        da, db = _dot(a - o, n), _dot(b - o, n)
        ok &= ~((da < 0) & (db < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            f = da / (da - db)
        ta = np.where(ok & (da < 0), f, 0.0)
        tb = np.where(ok & (da >= 0) & (db < 0), f, 1.0)
    s, e = a + (b - a) * ta[:, None], a + (b - a) * tb[:, None]
    pa, pb = proj.to_view(s), proj.to_view(e)
    t0, t1, inside = _clip_lines(pa, pb, rect)
    length = np.hypot(pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1]) * (t1 - t0)
    ok &= inside & (length >= MIN_LEN)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return _EMPTY.copy()
    s, e, t0, t1, ta, tb, length = s[idx], e[idx], t0[idx], t1[idx], ta[idx], tb[idx], length[idx]
    S0, S1 = s + (e - s) * t0[:, None], s + (e - s) * t1[:, None]
    n = np.clip(np.ceil(length / SAMPLE_SPACING), 8, 4000).astype(np.int64)
    out = []
    lo = 0
    cum = np.cumsum(n + 1)
    while lo < len(idx):
        # a batch of whole edges with about _BATCH_SAMPLES samples (at least one edge)
        hi = max(lo + 1, int(np.searchsorted(cum, (cum[lo - 1] if lo else 0) + _BATCH_SAMPLES, side="right")))
        sl = slice(lo, hi)
        out.append(_spans(occ, idx[sl], S0[sl], S1[sl], length[sl], n[sl], t0[sl], t1[sl], ta[sl], tb[sl]))
        lo = hi
    return np.concatenate(out)


def _spans(occ: _Occluders, idx, S0, S1, length, n, t0, t1, ta, tb) -> np.ndarray:
    """Rules 3, 5 and 6 for a batch of edges (rule 2 done): their spans as rows."""
    m = n + 1
    first = np.cumsum(m) - m                                    # each edge's first sample
    eid = np.repeat(np.arange(len(n)), m)
    i = np.arange(int(m.sum())) - first[eid]
    u = i / n[eid]
    vis = ~occ.hidden(S0[eid] + (S1[eid] - S0[eid]) * u[:, None])
    # rule 5: every change between neighbouring samples of one edge, bisected all together
    ch = np.flatnonzero((vis[:-1] != vis[1:]) & (eid[:-1] == eid[1:]))
    ce, was, now = eid[ch], vis[ch], vis[ch + 1]
    lo, hi = i[ch] / n[ce], (i[ch] + 1) / n[ce]
    active = np.flatnonzero((hi - lo) * length[ce] > RESOLUTION)
    for _ in range(BISECT_ROUNDS):                               # every change starts together: rounds per change
        if not active.size:
            break
        mid = (lo[active] + hi[active]) / 2
        k = ce[active]
        same = ~occ.hidden(S0[k] + (S1[k] - S0[k]) * mid[:, None]) == was[active]
        lo[active] = np.where(same, mid, lo[active])
        hi[active] = np.where(same, hi[active], mid)
        active = active[(hi[active] - lo[active]) * length[ce[active]] > RESOLUTION]
    # rule 6: spans from each edge's start and each change to the next one
    edge = np.concatenate([np.arange(len(n)), ce])
    order = np.argsort(edge, kind="stable")                      # starts first, changes in order along each edge
    edge = edge[order]
    u0 = np.concatenate([np.zeros(len(n)), (lo + hi) / 2])[order]
    seen = np.concatenate([vis[first], now])[order]
    u1 = np.ones(len(edge))
    more = edge[1:] == edge[:-1]
    u1[:-1][more] = u0[1:][more]
    keep = (u1 - u0) * length[edge] >= MIN_LEN
    edge, u0, u1, seen = edge[keep], u0[keep], u1[keep], seen[keep]
    span_t0, span_t1, span_ta, span_tb = t0[edge], t1[edge], ta[edge], tb[edge]
    g0 = span_ta + (span_tb - span_ta) * (span_t0 + (span_t1 - span_t0) * u0)
    g1 = span_ta + (span_tb - span_ta) * (span_t0 + (span_t1 - span_t0) * u1)
    return np.stack([idx[edge].astype(np.float64), g0, g1, seen.astype(np.float64)], axis=1)


# ---------------------------------------------------------------------------------------------- engine choice
def _rust_fn():
    """The Rust engine, ``_core.hidden_spans`` (``rust/src/draft/``), or None when this copy's ``_core`` lacks it (an
    older build) or ``POSTTERRA_NO_RUST`` is set."""
    import os

    from .. import fast

    if os.environ.get("POSTTERRA_NO_RUST"):
        return None
    return getattr(fast._core, "hidden_spans", None)


def hidden_spans(tris, edges, proj: Projection, rect, clip=None, engine: str = "auto") -> np.ndarray:
    """Which parts of each edge are seen and which hidden behind the triangles, in a view.

    *tris* (T, 3, 3) and *edges* (E, 2, 3) are world metres, *rect* the view's frame ``(x0, y0, x1, y1)`` in view mm,
    *clip* ``(origin, normal)`` keeps what is on the side the normal points to (``normal.(p - origin) >= 0``).
    Returns (S, 4) float64 rows ``[edge index, g0, g1, visible 1.0|0.0]``, ``g`` along the edge's own full length
    (0 at ``edges[i, 0]``), sorted by edge then ``g0``. *engine*: ``"auto"`` (Rust when this copy's ``_core`` has it
    and ``POSTTERRA_NO_RUST`` is unset), ``"numpy"`` or ``"rust"`` (RuntimeError when it is missing)."""
    if engine not in ("auto", "numpy", "rust"):
        raise ValueError(f"unknown hidden-line engine {engine!r}: use 'auto', 'numpy' or 'rust'")
    fn = None if engine == "numpy" else _rust_fn()
    if fn is None:
        if engine == "rust":
            raise RuntimeError("this copy's _core has no hidden-line engine (hidden_spans); rebuild it or use NumPy")
        return spans_numpy(tris, edges, proj, rect, clip)
    T = np.ascontiguousarray(np.asarray(tris, dtype=np.float64).reshape(-1, 9))
    E = np.ascontiguousarray(np.asarray(edges, dtype=np.float64).reshape(-1, 6))
    c = None if clip is None else [*map(float, np.reshape(clip[0], 3)), *map(float, np.reshape(clip[1], 3))]
    out = fn(T, E, [*map(float, proj.anchor)], [*map(float, proj.right)], [*map(float, proj.up)],
             [*map(float, proj.look)], float(proj.k), [float(v) for v in rect], clip=c, cover=True)
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)
