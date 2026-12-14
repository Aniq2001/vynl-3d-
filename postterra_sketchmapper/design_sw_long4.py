"""Longhouse pieces, part 4 of the Sarawak kinds (design_sarawak.py): the sadau loft with its notched pole ladder,
a split bamboo floor (lantai), a longhouse's stilt frame, a tibang bark rice bin, a gong ensemble with its
engkerumong trough, a floating log raft landing with its bath hut, a modern longhouse gable with motifs, a pua
backstrap loom, a pua kumbu cloth hanging and a woven rattan floor mat (tikai).

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front (into the wall for the gable and the cloth, which hang in front of it at y <= 0), z up, from the piece's
bottom middle. Every member is its own closed piece (each post, joist, slat, strip, lashing, thread), so the
models look built rather than drawn; small irregularities come from a fixed seed, so a model is the same every
time it is built."""
from __future__ import annotations

import math

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon, box

from . import design_sarawak as sw
from . import designs as ds
from .solid import _polygons

_P = ds.Param
KIND = "Longhouse"
X, Y, Z = np.eye(3)
TOL = 2e-4  # m: outlines are simplified this much before they get depth

# the colours of this module's own materials (each has a word, register(words=...))
PADI = (214, 178, 102)  # threshed rice grain
PUA = (92, 40, 30)  # the deep red-brown ground of a pua kumbu
WORDS = {PADI: "padi", PUA: "pua cloth"}


# =========================================================================== shared mesh helpers
def _fix(V, F):
    """(V, F) with the faces turned outwards (a closed piece's volume is positive)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


_CUBE_F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def _boxes(lo, hi):
    """(V, F): many separate axis-aligned boxes at once, from their low corners *lo* to high corners *hi* (n, 3)."""
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    c = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    V = lo[:, None, :] + c[None, :, :] * (hi - lo)[:, None, :]
    F = _CUBE_F[None, :, :] + 8 * np.arange(len(lo))[:, None, None]
    return V.reshape(-1, 3), F.reshape(-1, 3)


def _loft(rings, cap: str = "fan"):
    """(V, F): the closed piece through *rings* (each a loop of the same number of 3D points). Its ends are capped
    by a fan from their middle ("fan", for round or convex loops) or across (``"strip"``: loops that are a row of
    points and the same row back, a thin sheet's cross-section)."""
    R = [np.asarray(r, float) for r in rings]
    k, m = len(R[0]), len(R)
    V = np.vstack(R)
    i = np.arange(k)
    j = (i + 1) % k
    F = []
    for s in range(m - 1):
        a, b = s * k, (s + 1) * k
        F += [np.column_stack([a + i, a + j, b + j]), np.column_stack([a + i, b + j, b + i])]
    last = (m - 1) * k
    if cap == "fan":
        c0 = len(V)
        V = np.vstack([V, R[0].mean(axis=0), R[-1].mean(axis=0)])
        F += [np.column_stack([np.full(k, c0), j, i]), np.column_stack([np.full(k, c0 + 1), last + i, last + j])]
    else:
        q = np.arange(k // 2 - 1)
        T = np.vstack([np.column_stack([q, q + 1, k - 2 - q]), np.column_stack([q, k - 2 - q, k - 1 - q])])
        F += [T[:, ::-1], T + last]
    return _fix(V, np.vstack(F))


def _frames(P):
    """Tangents, normals and binormals along a path (normals carried along without twisting)."""
    P = np.asarray(P, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    up = Z if abs(T[0] @ Z) < 0.9 else X
    N = [np.cross(T[0], up)]
    N[0] /= np.linalg.norm(N[0])
    for t in T[1:]:
        n = N[-1] - (N[-1] @ t) * t
        N.append(n / np.linalg.norm(n))
    N = np.asarray(N)
    return T, N, np.cross(T, N)


def _sweep(path, r, n: int = 12, phase: float = 0.0):
    """(V, F): a round piece along *path* (radius *r*, one value or one per point), its ends capped flat."""
    P = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    _T, N, B = _frames(P)
    a = phase + np.linspace(0.0, 2.0 * math.pi, int(n), endpoint=False)
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    return _loft([P[i] + r[i] * (c * N[i] + s * B[i]) for i in range(len(P))])


def _rod(p0, p1, r, n: int = 12, r1=None, seg: float = 1.0):
    """(V, F): a round rod from p0 to p1 (tapering to *r1*), in lengths of a metre or so (so no long thin faces)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    k = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / seg)))
    f = np.linspace(0.0, 1.0, k + 1)[:, None]
    return _sweep(p0 + f * (p1 - p0), r + f[:, 0] * ((r if r1 is None else r1) - r), n)


def _section(w: float, h: float, c: float = 0.0):
    """A w x h rectangle (centred) with its corners chamfered by *c*, counter-clockwise."""
    a, b = w / 2, h / 2
    if c <= 0:
        return np.array([(-a, -b), (a, -b), (a, b), (-a, b)])
    return np.array([(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c),
                     (-a, -b + c)])


def _bar(p0, p1, w: float, h: float, c: float = 0.0, up=Z, seg: float = 1.0):
    """(V, F): a squared timber from p0 to p1 (its centre line), *w* wide, *h* tall (towards *up*), its long edges
    chamfered by *c*."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    b = np.asarray(up, float) - (np.asarray(up, float) @ t) * t
    if np.linalg.norm(b) < 1e-9:
        b = X - (X @ t) * t
    b /= np.linalg.norm(b)
    a = np.cross(b, t)
    S = _section(w, h, c)
    ring = S[:, :1] * a + S[:, 1:] * b
    k = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / seg)))
    return _loft([p0 + f * (p1 - p0) + ring for f in np.linspace(0.0, 1.0, k + 1)])


def _orient(V, axis):
    """*V* (built about the z axis) turned so its z axis points along *axis*."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.cross(z, Z)
    x = X if np.linalg.norm(x) < 1e-9 else x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.asarray(V) @ np.column_stack([x, y, z]).T


def _torus(c, axis, R: float, r: float, n: int = 16, k: int = 6):
    """(V, F): a ring (a rattan hoop or lashing turn) round *axis* through *c*, *R* to its middle, *r* thick."""
    a = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    V, F = sw.lathe(np.column_stack([R + r * np.cos(a), r * np.sin(a)]), n)
    return _orient(V, axis) + np.asarray(c, float), F


def _turned(profile, c=(0.0, 0.0, 0.0), axis=Z, n: int = 32):
    """(V, F): *profile* ((r, z) loop) turned about *axis* through *c* (a gong, a jar, a bin's lid)."""
    V, F = sw.lathe(profile, n)
    return _orient(V, axis) + np.asarray(c, float), F


def _sheet(P, t: float):
    """(V, F): a thin closed sheet *t* thick about the grid of points *P* (nu, nv, 3) (a strip, a cloth)."""
    P = np.asarray(P, float)
    du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1)
    N = np.cross(du, dv)
    N /= np.maximum(np.linalg.norm(N, axis=2), 1e-12)[..., None]
    top, bot = P + N * t / 2, P - N * t / 2
    return _loft([np.vstack([top[u], bot[u][::-1]]) for u in range(len(P))], cap="strip")


def _flat(m, colour, geom, es, et, n0: float, n1: float, origin=(0.0, 0.0, 0.0), piece=None, tol=TOL):
    """Every polygon of the 2D *geom* (in the plane of *es*, *et*) given depth from n0 to n1 along es x et."""
    geom = shapely.make_valid(geom.simplify(tol) if tol else geom).buffer(0)
    for poly in _polygons(geom, 1e-8):
        V, F = ds.extrude(poly, es, et, n0, n1)
        m.add(colour, V + np.asarray(origin, float), F, piece=piece)


def _front(m, colour, geom, y0: float, y1: float, piece=None, at=(0.0, 0.0, 0.0), tol=TOL):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1."""
    geom = shapely.make_valid(geom.simplify(tol) if tol else geom).buffer(0)
    for poly in _polygons(geom, 1e-8):
        V, F = ds.front_profile(poly, y0, y1)
        m.add(colour, V + np.asarray(at, float), F, piece=piece)


def _lash(m, c, axis, r: float, turns: int = 3, w: float = 0.006, piece: str = "lashings", colour=sw.RATTAN):
    """A rattan lashing round a member *r* thick: *turns* turns side by side along *axis* at *c*."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    for k in range(turns):
        at = np.asarray(c, float) + (k - (turns - 1) / 2) * 2.1 * w * axis
        m.add(colour, *_torus(at, axis, r + w, w, 14, 5), piece=piece)


def _bamboo(m, p0, p1, r: float, piece: str, nodes: str = "nodes", gap: float = 0.38, n: int = 14, rng=None,
            colour=sw.BAMBOO):
    """A bamboo culm from p0 to p1 with a raised node ring every *gap* or so (slightly uneven)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    m.add(colour, *_rod(p0, p1, r, n), piece=piece)
    d = (p1 - p0) / L
    s = gap * (0.3 + 0.4 * (rng.random() if rng is not None else 0.5))
    while s < L - 0.04:
        m.add(colour, *_rod(p0 + d * (s - 0.008), p0 + d * (s + 0.008), r * 1.08, n), piece=nodes)
        s += gap * (0.85 + 0.3 * (rng.random() if rng is not None else 0.5))


def _loop(path, r: float, n: int = 8):
    """(V, F): a closed round loop (a rattan binding) along the closed *path* (no ends)."""
    P = np.asarray(path, float)
    k = len(P)
    T = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    c = P.mean(axis=0)
    N = P - c
    N -= (N * T).sum(axis=1)[:, None] * T
    N /= np.linalg.norm(N, axis=1)[:, None]
    B = np.cross(T, N)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    V = np.vstack([P[i] + r * (np.cos(a)[:, None] * N[i] + np.sin(a)[:, None] * B[i]) for i in range(k)])
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k):
        a0, b0 = s * n, ((s + 1) % k) * n
        F += [np.column_stack([a0 + i, a0 + j, b0 + j]), np.column_stack([a0 + i, b0 + j, b0 + i])]
    return _fix(V, np.vstack(F))


def _tie(ac: float, bj: float, zj: float, rj: float, top, w: float, swap: bool = False, n: int = 3):
    """(V, F): one turn of a square rattan lashing tying a member down to the round joist under it. The joist runs
    along a (its middle at b = bj, z = zj, *rj* round); the member lies across it at a = ac. The turn goes over the
    member along *top* (its (offset in a, height) points, the rattan's own thickness included) on each side of the
    joist, down past the member's edges and round under the joist, so it shows on top, at the sides and below.
    *swap*: the joist runs along y (a is y, b is x)."""
    e = rj + w
    top = np.asarray(top, float)
    a0, a1 = ac + top[0, 0], ac + top[-1, 0]
    under = np.array([(bj, zj - e)])  # round under the joist
    P = [(ac + da, bj - e, z) for da, z in top] + [(a1, bj - e, zj)] + [(a1, b, z) for b, z in under] + \
        [(a1, bj + e, zj)] + [(ac + da, bj + e, z) for da, z in top[::-1]] + [(a0, bj + e, zj)] + \
        [(a0, b, z) for b, z in under[::-1]] + [(a0, bj - e, zj)]
    P = np.asarray(P, float)
    if swap:
        P = P[:, [1, 0, 2]]
    return _loop(P, w, n)


class _Shifted:
    """A mesh that puts what is added to it into *m*, moved by *off* and its pieces renamed by *names* (the rest
    prefixed by *prefix*): one piece's builder reused inside another (the sadau's rice bins are small tibangs)."""

    def __init__(self, m, off, names: dict, prefix: str):
        self.m, self.off, self.names, self.prefix = m, np.asarray(off, float), names, prefix

    def add(self, colour, V, F, piece=None):
        self.m.add(colour, np.asarray(V, float) + self.off, F, piece=self.names.get(piece, self.prefix + piece))


# --------------------------------------------------------------------------- 2D motif helpers
def _spiral(cx, cy, r0, turns, a0=0.0, sense=1.0, r1=None, n=None):
    """Points of a spiral starting at radius r0, angle a0, winding inwards (*sense* +1 counter-clockwise)."""
    r1 = 0.18 * r0 if r1 is None else r1
    n = n or max(10, int(22 * turns))
    t = np.linspace(0.0, 1.0, n)
    a = a0 + sense * 2.0 * math.pi * turns * t
    r = r0 + (r1 - r0) * t
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _ribbon(pts, w: float, cap: int = 1, res: int = 4):
    return LineString(np.asarray(pts, float)).buffer(w / 2, quad_segs=res, cap_style=cap)


def _scroll(cx, cy, size, sense=1.0, a0=0.0, w=None):
    """A fern-head scroll (pucuk paku): a stem curling into a spiral, the carvers' basic curl."""
    w = w or 0.12 * size
    sp = _spiral(cx, cy, 0.5 * size, 1.3, a0, sense, r1=0.08 * size)
    tangent = sense * np.array([-math.sin(a0), math.cos(a0)])
    stem = sp[0] - 0.55 * size * tangent  # the stem runs in along the curl's first turn
    return _ribbon(np.vstack([stem, sp]), w).union(Point(sp[-1]).buffer(0.75 * w, quad_segs=6))


def _affine(geom, ax, ay, sx, sy, mirror=False):
    """*geom* drawn in a unit box, scaled by (sx, sy) and put at (ax, ay) (mirrored left-right when asked)."""
    from shapely import affinity

    g = affinity.scale(geom, -1.0 if mirror else 1.0, 1.0, origin=(0.5, 0.5)) if mirror else geom
    return affinity.affine_transform(g, [sx, 0.0, 0.0, sy, ax, ay])


# =========================================================================== the sadau loft
def ladder_notches(h: float) -> int:
    """How many notches (or rungs) a ladder up *h* metres has: a step about every 27-30 cm, the loft's floor the
    last step."""
    return max(3, int(round(h / 0.3)))


def _notched_pole(foot, top, r: float, notches: int, h: float, n: int = 18):
    """(V, F): a notched log ladder (tangga) leaning from *foot* (on the floor) to *top*: horizontal rings, with a
    flat tread cut into its front (-y) side at each notch's height and a sloping face back out above it."""
    foot, top = np.asarray(foot, float), np.asarray(top, float)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    d = 0.75 * r  # how deep a notch is cut (a clear flat tread for the foot)
    rise = h / (notches + 1)
    slope = min(0.13, 0.55 * rise)

    def ring(z, cut):
        c = foot + (top - foot) * (z / top[2])
        P = np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)])
        P[:, 1] = np.maximum(P[:, 1], c[1] - (r - cut))  # the front side cut back to the notch's depth
        return P

    rings = [ring(0.0, 0.0)]
    for k in range(1, notches + 1):
        z = k * rise
        rings += [ring(z, 0.0), ring(z, d), ring(z + 0.6 * slope, 0.4 * d), ring(z + slope, 0.0)]
    rings.append(ring(top[2], 0.0))
    return _loft(rings)


def _sadau_loft(m, v):
    """A sadau: the loft floor over the bilik reaching out over the ruai, on round posts, squared beams and round
    joists, floored with split bamboo slats (node rings, ties at the front and back), a low edge beam along its open
    front, two tibang rice bins and rolled mats on it, and a notched pole ladder (or a two-rail rung ladder) up to
    it from the ruai floor."""
    # Ref: the sadau sits over the bilik and reaches about halfway over the ruai; reached by a notched-log ladder
    # (tangga) from the tempuan; paddy kept there in large bark bins (tibang), warmed by the hearth's smoke
    # (Sarawak Museum longhouse model; Freeman, Report on the Iban; oocities 'Longhouse physical characteristics').
    rng = np.random.default_rng(41)
    L, D, H = v["length"], v["depth"], v["height"]
    over = min(v["overhang"], D - 1.0)
    y0, y1 = -D / 2, D / 2  # the floor's open front (over the ruai) and its back (the bilik wall)
    rs = 0.04  # a slat (half a big culm) is 8 cm across
    rj = 0.05  # a joist (round pole)
    bw, bh = 0.12, 0.16  # a beam
    zj = H - rs - rj  # the joists' middle (the slats lie on them)
    zb = zj - rj - bh / 2  # the beams' middle
    rp = 0.075  # a post (15 cm round belian)
    # floor: half-round split bamboo slats along x, side by side across y
    ns = max(2, int(round(D / (2 * rs + 0.012))))
    pitch = D / ns
    w2 = (pitch - 0.012) / 2
    half = np.linspace(0.0, math.pi, 9)
    half5 = np.linspace(0.0, math.pi, 5)
    for k in range(ns):
        yc = y0 + (k + 0.5) * pitch
        if k == 0:
            yc = y0 + w2
        elif k == ns - 1:
            yc = y1 - w2
        sec = np.column_stack([w2 * np.cos(half), rs * np.sin(half)])  # the arch, then back along the flat
        sec = np.vstack([sec, [[-w2 * 0.98, 0.0], [w2 * 0.98, 0.0]]])
        xa = -L / 2 + (0.0 if k % 7 == 0 else 0.03 * rng.random())
        xb = L / 2 - (0.0 if k % 7 == 3 else 0.03 * rng.random())
        rings = [np.column_stack([np.full(len(sec), x), yc + sec[:, 0], H - rs + sec[:, 1]]) for x in (xa, xb)]
        m.add(sw.BAMBOO, *_loft(rings), piece="floor")
        x = xa + 0.1 + 0.3 * rng.random()
        while x < xb - 0.06:  # node rings, a little proud of the slat
            sec2 = np.column_stack([(w2 + 0.002) * np.cos(half5), (rs + 0.003) * np.sin(half5)])
            sec2 = np.vstack([sec2, [[-w2, 0.0005], [w2, 0.0005]]])
            rings = [np.column_stack([np.full(len(sec2), xx), yc + sec2[:, 0], H - rs + sec2[:, 1]])
                     for xx in (x - 0.007, x + 0.007)]
            m.add(sw.BAMBOO, *_loft(rings), piece="nodes")
            x += 0.38 + 0.18 * rng.random()  # nodes 38-56 cm apart (a big culm)
    # joists: round poles across the depth, about 60 cm apart
    nj = math.ceil(L / 0.6) + 1
    xs = np.linspace(-L / 2 + rj, L / 2 - rj, nj)
    for x in xs:
        m.add(sw.BELIAN, *_rod((x, y0, zj), (x, y1, zj), rj, 14), piece="joists")
    # the slats tied down to the end joists with rattan, one tie per slat at each end
    wt = 0.0025
    q = np.radians(np.linspace(180.0, 0.0, 3))
    for k in range(ns):
        yc = y0 + (k + 0.5) * pitch
        arch = np.column_stack([(w2 + wt) * np.cos(q), H - rs + (rs + wt) * np.sin(q)])
        for x in (xs[0], xs[-1]):  # a square lashing over the slat and round under the joist
            m.add(sw.RATTAN, *_tie(yc, x, zj, rj, arch, wt, swap=True), piece="floor ties")
    # rows of posts across the depth: the front row stands back from the open edge by the overhang
    rows = [y0 + over]
    gap = (y1 - rp) - rows[0]
    if gap > 0.3:
        extra = int(gap // 3.2)
        rows += [rows[0] + gap * (i + 1) / (extra + 1) for i in range(extra + 1)]
    cols = [-L / 2 + 0.15, L / 2 - 0.15]
    if L > 5.5:
        cols.insert(1, 0.0)
    for y in rows:
        m.add(sw.BELIAN, *_bar((-L / 2 - 0.15, y, zb), (L / 2 + 0.15, y, zb), bw, bh, 0.015), piece="beams")
        for x in cols:
            prof = [(0.0, 0.0), (rp, 0.0), (rp * 1.03, 0.4 * zb), (rp, zb - bh / 2 - 0.002), (0.0, zb - bh / 2)]
            m.add(sw.BELIAN, *_turned(prof, (x, y, 0.0), n=18), piece="posts")
            _lash(m, (x, y, zb - bh / 2 - 0.05), Z, rp, 3)  # the beam lashed down to its post
            for s in (-1, 1):  # and over the beam on each side of the post
                m.add(sw.RATTAN, *_bar((x + s * (rp + 0.01), y - bw / 2 - 0.008, zb - bh / 2 - 0.06),
                                       (x + s * (rp + 0.01), y - bw / 2 - 0.008, zb + bh / 2 + 0.008),
                                       0.012, 0.006), piece="lashings")
    # the low edge beam along the open front, pegged down through the slats into the end joists
    eb = 0.12
    m.add(sw.BELIAN, *_bar((-L / 2, y0 + 0.06, H + eb / 2), (L / 2, y0 + 0.06, H + eb / 2), 0.1, eb, 0.012),
          piece="edge beam")
    for x in xs[:: max(1, len(xs) // 4)]:
        m.add(sw.TIMBER_LIGHT, *_rod((x, y0 + 0.06, zj), (x, y0 + 0.06, H + eb + 0.015), 0.014, 8), piece="pegs")
    # the ladder from the ruai floor up to the open edge, a little off the middle
    lx = -0.18 * L
    run = 0.36 * H
    r = 0.09
    lean = y0 + 0.01 - r + 0.005  # the pole's top leans on the edge beam's face, over the floor's edge
    foot = np.array([lx, lean - run, 0.0])
    top = np.array([lx, lean, H + 0.25])
    nn = ladder_notches(H)
    if v["ladder"] < 0.5:
        m.add(sw.BELIAN, *_notched_pole(foot, top, r, nn, H), piece="ladder")
        head = [(0.0, 0.0), (0.06, 0.0), (0.075, 0.04), (0.05, 0.09), (0.065, 0.13), (0.03, 0.17), (0.0, 0.18)]
        m.add(sw.BELIAN, *_turned(head, top + (0.0, 0.0, -0.001), n=16), piece="ladder head")
        _lash(m, foot + (top - foot) * ((H + 0.02) / top[2]), Z, r, 4, piece="ladder lashing")
        m.add(sw.RATTAN, *_sweep([top + (0.0, -0.05, -0.23), top + (0.0, 0.02, -0.15), (lx, y0 + 0.06, H + 0.03)],
                                 0.006, 6), piece="ladder lashing")
    else:
        for s in (-1, 1):
            m.add(sw.BELIAN, *_rod(foot + (s * 0.2, 0, 0), top + (s * 0.2, 0, -0.1), 0.035, 14), piece="ladder")
        for k in range(1, nn + 1):
            z = k * H / (nn + 1)
            c = foot + (top - foot) * (z / top[2])
            m.add(sw.BELIAN, *_rod(c + (-0.25, 0, 0), c + (0.25, 0, 0), 0.02, 10), piece="ladder")
            for s in (-1, 1):
                _lash(m, c + (s * 0.2, 0, 0), top - foot, 0.035, 2, piece="ladder lashing")
    # two tibang rice bins and rolled mats stored on the loft
    R = min(0.45, 0.12 * L, 0.12 * D)
    hb = min(0.9, 1.6 * R + 0.2)
    for x in (-0.25 * L, 0.05 * L):  # small tibangs, built like the Tibang rice bin piece
        bins = _Shifted(m, (x, y1 - R - 0.3, H), {"bark": "rice bins", "hoops": "bin hoops"}, "bin ")
        _tibang(bins, 2 * R, hb, 3, False, scoop=False, fine=False)
    for k in range(3):
        x = 0.25 * L + 0.18 * k
        if x + 0.1 < L / 2:
            m.add(sw.RATTAN, *_rod((x, y1 - 1.2 * D / 8 - 0.5, H + 0.06), (x, y1 - 0.3, H + 0.06), 0.06, 16),
                  piece="rolled mats")


# =========================================================================== the split bamboo floor
def _split_bamboo_floor(m, v):
    """A lantai: whole culms split open and pressed flat (pelupuh), laid side by side over round joists and tied
    to each one with rattan; each strip slightly arched, its edges a little wavy and a node ridge every 30-50 cm;
    a batten pole across each end. Or a plain floor of round poles (for a tanju or a sadau)."""
    # Ref: pelupuh strips 10-20 cm wide from flattened culms, nodes every 30-50 cm, over round joists 0.5-0.6 m
    # apart and tied with rattan at each crossing (Sarawak Cultural Village Iban house; Batang Ai longhouses).
    rng = np.random.default_rng(7)
    L, W, s, sp = v["length"], v["width"], v["strip"], v["spacing"]
    n = max(1, int(round(L / s)))
    pitch = L / n
    nj = int(round(W / sp)) + 1
    rj = 0.05
    ys = np.linspace(-W / 2 + rj, W / 2 - rj, nj)
    for y in ys:  # joists: round poles along the length, under the strips
        m.add(sw.BELIAN, *_rod((-L / 2 - 0.15, y, rj), (L / 2 + 0.15, y, rj), rj, 12), piece="joists")
    z0 = 2 * rj  # the strips lie on the joists
    # Ref: each strip is tied down to each joist with a split rattan passed over it and round the joist (a square
    # lashing), so the ties show as cross bands on the floor and as loops under the joists (Sarawak Cultural
    # Village Iban house; Bidayuh baruk floors). The biggest floors are tied on fewer joists (the end ones always)
    # so the model stays light enough to draw.
    wt = 0.0025  # the split rattan of a tie
    cap = 1000  # ties at most
    nt = max(2, min(nj, cap // n))
    tie_joists = np.unique(np.round(np.linspace(0, nj - 1, nt)).astype(int))
    tie_strips = set(range(0, n, max(1, math.ceil(n * len(tie_joists) / cap))))
    t = 0.008 if v["poles"] < 0.5 else 0.0
    top = z0 + (0.012 + t if v["poles"] < 0.5 else 0.95 * pitch)
    if v["poles"] < 0.5:
        nv = 5
        nu = int(np.clip(110000 // (n * 4 * nv), 6, math.ceil(W / 0.1)))
        node_gap = max(0.4, n * W / 8000.0)  # node ridges every 30-50 cm (fewer on the biggest floors)
        u = np.linspace(-1.0, 1.0, nv)
        for k in range(n):
            xc = -L / 2 + (k + 0.5) * pitch
            hw = 0.48 * pitch
            if k == 0:
                xc = -L / 2 + hw
            elif k == n - 1:
                xc = L / 2 - hw
            ya = -W / 2 + (0.0 if k % 5 == 0 else 0.02 * rng.random())
            yb = W / 2 - (0.0 if k % 5 == 2 else 0.02 * rng.random())
            yy = np.linspace(ya, yb, nu + 1)
            ph = rng.random(2) * 2 * math.pi
            el = 0.0025 * np.sin(yy * 9.0 + ph[0]) + 0.0015 * np.sin(yy * 23.0 + ph[1])
            er = 0.0025 * np.sin(yy * 11.0 + ph[1]) + 0.0015 * np.sin(yy * 19.0 + ph[0])
            P = np.empty((len(yy), nv, 3))
            for i, y in enumerate(yy):
                lo, hi = xc - hw + el[i], xc + hw + er[i]
                P[i, :, 0] = lo + (u + 1) / 2 * (hi - lo)
                P[i, :, 1] = y
                P[i, :, 2] = z0 + t / 2 + 0.004 * (1 - u ** 2) + 0.0015 * math.sin(y * 3.0 + ph[0])
            m.add(sw.BAMBOO, *_sheet(P, t), piece="strips")
            y = ya + node_gap * (0.2 + 0.6 * rng.random())
            while y < yb - 0.05:  # the node ridges across the strip
                zt = z0 + t + 0.004 + 0.0015 * math.sin(y * 3.0 + ph[0])
                m.add(sw.BAMBOO, *ds.block(xc - hw + 0.002, y - 0.006, z0 + t / 2, xc + hw - 0.002, y + 0.006,
                                           zt + 0.0025), piece="nodes")
                y += node_gap * (0.75 + 0.5 * rng.random())
            if k in tie_strips:  # a rattan tie over the strip and round its joist at each crossing
                zt = z0 + t + 0.004 + 0.0015  # the strip's crown, its arch and waviness
                over = [(-hw - wt, z0 + 0.5 * t), (-0.5 * hw, zt - 0.0015 + wt), (0.0, zt + 1.2 * wt),
                        (0.5 * hw, zt - 0.0015 + wt), (hw + wt, z0 + 0.5 * t)]
                for yj in ys[tie_joists]:
                    m.add(sw.RATTAN, *_tie(xc, yj, rj, rj, over, wt), piece="ties")
    else:
        for k in range(n):
            xc = -L / 2 + (k + 0.5) * pitch
            r = 0.475 * pitch
            if 0 < k < n - 1:
                r *= 0.94 + 0.06 * rng.random()
            bend = 0.01 * (rng.random() - 0.5)
            path = [(xc, -W / 2, z0 + r), (xc + bend, -W / 6, z0 + r), (xc - bend, W / 6, z0 + r),
                    (xc, W / 2, z0 + r)]
            m.add(sw.TIMBER_LIGHT, *_sweep(path, [r, r * 0.98, r * 0.96, r * 0.94], 12), piece="poles")
            if k in tie_strips:  # a rattan tie over the pole and round its joist at each crossing
                q = np.radians(np.linspace(180.0, 0.0, 5))
                over = np.column_stack([(r + wt) * np.cos(q), z0 + r + (r + wt) * np.sin(q)])
                for yj in ys[tie_joists]:
                    m.add(sw.RATTAN, *_tie(xc, yj, rj, rj, over, wt), piece="ties")
    rb = 0.025  # a batten pole across each end, over the strips
    for y in (-W / 2 + 0.06, W / 2 - 0.06):
        m.add(sw.BAMBOO, *_rod((-L / 2, y, top + rb), (L / 2, y, top + rb), rb, 12), piece="battens")


# =========================================================================== the stilt frame
def _stilt_frame(m, v):
    """The raised under-structure of a longhouse: four rows of round belian posts (the tanju edge, the ruai's outer
    wall, the tiang pemun line between ruai and bilik, the bilik's back wall), one at every bay line; each post's
    top forked round a squared beam (rasuk) across the house and pegged through; round joists 55 cm apart along
    the house on the beams; tie beams along each row and knee braces (optional) to stiffen it."""
    # Ref: posts of belian (tiang), the tiang pemun first; house 12-20 m deep (bilik ~6 m, ruai ~5 m, tanju
    # 3-4 m), raised 2-4 m (older up to 6 m); bays (one per family bilik) 3.5-6 m (Sather, The Iban longhouse as
    # a ritual structure, ANU Press; JKKN 'Adat mendirikan rumah').
    H, nb, bay, D, P = v["height"], int(round(v["bays"])), v["bay"], v["depth"], v["post"]
    rp = P / 2
    xs = (np.arange(nb + 1) - nb / 2) * bay
    ys = np.array([0.0, 0.23, 0.56, 1.0]) * D - D / 2
    rj = 0.25 * P
    bw, bh = 0.7 * P, 1.1 * P
    zb = H - 2 * rj - bh / 2
    zs = zb - bh / 2  # the post's shaft ends under the beam
    rng = np.random.default_rng(5)
    for x in xs:
        m.add(sw.BELIAN, *_bar((x, -D / 2 - rp, zb), (x, D / 2 + rp, zb), bw, bh, 0.12 * bw), piece="beams")
        for y in ys:
            a = np.linspace(0.0, 2 * math.pi, 9, endpoint=False) + rng.random()
            rad = 1.2 * rp * (0.88 + 0.12 * rng.random(9))  # a rough footing stone under each post
            stone = Polygon(np.column_stack([x + rad * np.cos(a), y + rad * np.sin(a)]))
            _flat(m, sw.GRANITE, stone, X, Y, 0.0, 0.05 + 0.02 * rng.random(), piece="footing stones", tol=0)
            prof = [(0.0, 0.04), (rp * 1.06, 0.04), (rp * 1.02, 0.25), (rp, 0.45 * zs), (rp * 0.97, zs), (0.0, zs)]
            m.add(sw.BELIAN, *_turned(prof, (x, y, 0.0), n=16), piece="posts")
            for sgn in (-1, 1):  # the fork round the beam
                m.add(sw.BELIAN, *ds.block(x + sgn * (bw / 2 + 0.004), y - 0.6 * rp, zs - 0.01, x + sgn * 0.9 * rp,
                                           y + 0.6 * rp, zb + 0.3 * bh), piece="post forks")
            m.add(sw.TIMBER_LIGHT, *_rod((x - 0.92 * rp, y, zb + 0.05 * bh), (x + 0.92 * rp, y, zb + 0.05 * bh),
                                         0.09 * P, 12), piece="pegs")
    for y in ys:  # tie beams along each row, through the posts
        zt = 0.45 * zs
        m.add(sw.BELIAN, *_bar((xs[0] - 0.9 * rp, y, zt), (xs[-1] + 0.9 * rp, y, zt), 0.45 * P, 0.6 * P,
                               0.05 * P), piece="tie beams")
        for x in xs:
            _lash(m, (x, y, zt + 0.3 * P + 0.03), Z, rp, 3, w=0.008)
    nj = math.ceil(D / 0.55) + 1
    yj = np.linspace(-D / 2, D / 2, nj)
    seg = 1.0 if nb * nj < 400 else 4.0  # (a big frame's joists in fewer, longer lengths)
    for i in range(nb):  # joists along the house, a length per bay, butted on the beams
        xa = xs[i] - (0.45 * bw if i == 0 else -0.004)
        xb = xs[i + 1] + (0.45 * bw if i == nb - 1 else -0.004)
        for y in yj:
            m.add(sw.BELIAN, *_rod((xa, y, H - rj), (xb, y, H - rj), rj, 12, seg=seg), piece="joists")
    for x in (xs[0], xs[-1]):  # the joists lashed down to the end beams
        for y in yj:
            path = np.column_stack([np.full(10, x), y + 1.15 * rj * np.cos(np.linspace(0, 2 * math.pi, 10,
                                                                                         endpoint=False)),
                                    (H - rj - 0.5 * bh) + (rj + 0.5 * bh + 0.004) * np.sin(
                                        np.linspace(0, 2 * math.pi, 10, endpoint=False))])
            m.add(sw.RATTAN, *_loop(path, 0.005, 6), piece="joist lashings")
    if v["braces"] >= 0.5:
        bs = 0.4 * P
        k = min(0.9, 0.3 * zs)
        for x in xs:
            for a, b in zip(ys[:-1], ys[1:]):  # knee braces from each post up to the beam, both ways
                m.add(sw.BELIAN, *_bar((x, a, zs - k), (x, a + k, zs - 0.02), bs, bs, 0.1 * bs, up=X),
                      piece="braces")
                m.add(sw.BELIAN, *_bar((x, b, zs - k), (x, b - k, zs - 0.02), bs, bs, 0.1 * bs, up=X),
                      piece="braces")
        for i in (0, nb - 1) if nb > 1 else (0,):  # cross braces in the end bays of each row
            for y in ys:
                m.add(sw.BELIAN, *_bar((xs[i], y, 0.2), (xs[i + 1], y, zs - 0.1), bs, bs, 0.1 * bs, up=Y),
                      piece="braces")


# =========================================================================== the tibang rice bin
TIBANG_SEAM_DEG = -100.0  # where round the bin its seam is: at the front, seen in the tile and the 3/4 view


def _tibang_rice_bin(m, v):
    """A tibang: a sheet of tree bark rolled into a round bin, its two ends overlapping where a split bamboo batten
    is sewn over the seam with rattan stitches; rattan hoops (bound at intervals) round its rims and between, on a
    low timber base ring with a plank bottom; filled with padi, a coconut-shell scoop on top; a woven rattan lid."""
    _tibang(m, v["diameter"], v["height"], int(round(v["hoops"])), v["lid"] >= 0.5)


def _tibang(m, D: float, Hh: float, nh: int, lid: bool, scoop: bool = True, fine: bool = True):
    """A tibang *D* across and *Hh* tall at the origin (see _tibang_rice_bin); *fine* False draws the bark's
    ridges and rim with fewer points (the small bins on a sadau loft)."""
    # Ref: bark bins (tibang) hold the family's padi in the sadau; bark sheets sewn together with rattan, hoops at
    # the rims (Sarawak Museum; Field Museum bark-sided rice bin, 'bark of a large tree forming the side'; a Dayak
    # box 'of strips of tree bark stitched together with rattan strips', roots.gov.sg); thick bark of a big tree
    # has ridges and fissures 3-8 mm deep running up and down.
    rr = 0.016  # a hoop's rattan
    t = 0.008  # the bark's sheet under its ridges
    R0 = D / 2 - 2 * rr - t - 0.005  # the bark's inside, so the hoops press on its ridges
    phi = 0.6  # how far the bark's ends overlap (radians)
    ramp = 0.35  # over this the bark's end rises to lie over its start
    ts = 2 * math.pi + 0.5 * phi  # the seam's middle, in the bark's own angle
    rot = math.radians(TIBANG_SEAM_DEG) - ts  # turned so the seam faces the front
    npts = 540 if fine else 300
    th = np.linspace(0.0, 2 * math.pi + phi, npts)
    lift = np.clip((th - (2 * math.pi - ramp)) / ramp, 0.0, 1.0)
    lift = (3 * lift ** 2 - 2 * lift ** 3) * (t + 0.0005)
    r_in = R0 + lift
    ridge = 0.004 + 0.0022 * np.sin(th * 43 + 1.7 * np.sin(th * 5)) + 0.0013 * np.sin(th * 61 + 0.3)
    ridge -= 0.003 * (np.sin(th * 13 + 0.8) > 0.93)  # a deeper fissure here and there
    ridge *= np.clip((th - phi + 0.05) / 0.12, 0.0, 1.0) * 0.85 + 0.15  # the start, under the end, lies flat
    r_out = r_in + t + np.maximum(ridge, 0.0005)
    a = th + rot
    ring = np.vstack([np.column_stack([r_out * np.cos(a), r_out * np.sin(a)]),
                      np.column_stack([r_in * np.cos(a), r_in * np.sin(a)])[::-1]])
    zb = 0.07
    ztop = Hh - 0.02
    # in bands about 10 cm tall (its faces short, so the flat-shaded tile draws the hoops in front of it)
    zs = np.linspace(zb, ztop, max(2, int(math.ceil((ztop - zb) / 0.1))) + 1) if fine else np.array([zb, ztop])
    m.add(sw.BARK, *_loft([np.column_stack([ring, np.full(len(ring), z)]) for z in zs], cap="strip"), piece="bark")
    # the rolled top edge: the bark's rim curled over a little, uneven
    k = npts // 4
    tr = np.linspace(0.0, 2 * math.pi + phi, k)
    rm = np.interp(tr, th, r_in) + t / 2 + 0.002
    zr = ztop + 0.002 + 0.004 * np.sin(tr * 9 + 0.4) + 0.0025 * np.sin(tr * 23 + 1.0)
    m.add(sw.BARK, *_sweep(np.column_stack([rm * np.cos(tr + rot), rm * np.sin(tr + rot), zr]), 0.0075,
                           8 if fine else 6), piece="rim")
    # the seam: a split bamboo batten over the overlap, sewn through both layers with X stitches
    radial = np.array([math.cos(ts + rot), math.sin(ts + rot), 0.0])
    tang = np.array([-radial[1], radial[0], 0.0])
    rb = R0 + 2 * t + 0.0005 + 0.003  # the batten's back, on the overlap's ridges
    bw, bt = 0.03, 0.01
    m.add(sw.BAMBOO, *_bar(radial * (rb + bt / 2) + (0, 0, zb + 0.02), radial * (rb + bt / 2) + (0, 0, Hh - 0.03),
                           bw, bt, 0.003, up=radial, seg=0.1), piece="seam")
    ws = 0.0022  # the stitching rattan
    z = zb + 0.06
    while z < Hh - 0.07:
        for sense in (1.0, -1.0):  # two strands crossing over the batten, through the bark at each side
            za, zc = z - sense * 0.022, z + sense * 0.022
            loc = [(-bw / 2 - 0.004, rb - 0.001, za), (-bw / 2 + 0.002, rb + bt + ws, za + sense * 0.006),
                   (0.0, rb + bt + ws + (0.0025 if sense > 0 else 0.0005), z),  # one strand over the other
                   (bw / 2 - 0.002, rb + bt + ws, zc - sense * 0.006),
                   (bw / 2 + 0.004, rb - 0.001, zc), (bw / 2 + 0.004, rb - 0.014, zc),
                   (0.0, rb - 0.018 - 0.002 * sense, z),
                   (-bw / 2 - 0.004, rb - 0.014, za)]
            P = np.array([tang * u + radial * r + Z * zz for u, r, zz in loc])
            m.add(sw.RATTAN, *_loop(P, ws, 5), piece="stitches")
        z += 0.07
    # the hoops, pressing on the bark's ridges, each bound to the bark at six places
    Rh = D / 2 - rr
    for z in np.linspace(zb + rr + 0.01, Hh - rr, nh):
        m.add(sw.RATTAN, *_torus((0, 0, z), Z, Rh, rr, 64 if fine else 48, 8 if fine else 6), piece="hoops")
        nb = 6 if fine else 3
        for kk in range(nb):
            q = 2 * math.pi * (kk + 0.3) / nb + rot
            c = np.array([Rh * math.cos(q), Rh * math.sin(q), z])
            m.add(sw.RATTAN, *_torus(c, (-math.sin(q), math.cos(q), 0.0), rr + 0.003, 0.0025, 10, 5),
                  piece="bindings")
    # the base: a timber ring with a plank bottom inside it
    m.add(sw.BELIAN, *_turned([(R0 - 0.045, 0.0), (R0 + 0.012, 0.0), (R0 + 0.012, zb), (R0 - 0.045, zb)],
                              n=48), piece="base")
    for k, x in enumerate(np.arange(-R0 + 0.06, R0 - 0.04, 0.13)):
        plank = box(x, -R0, x + 0.12, R0).intersection(ds.circle(0, 0, R0 - 0.04, 48))
        _flat(m, sw.TIMBER_LIGHT, plank, X, Y, 0.03, 0.058 + 0.003 * (k % 2), piece="base planks")
    # the padi, heaped a little, and a coconut-shell scoop on it
    zf = 0.78 * Hh
    m.add(PADI, *_turned([(0.0, zf - 0.02), (R0 - 0.003, zf - 0.02), (R0 - 0.003, zf), (0.75 * R0, zf + 0.03),
                          (0.4 * R0, zf + 0.05), (0.0, zf + 0.06)], n=48), piece="padi")  # (its top: the rest unseen)
    a = np.radians(np.linspace(-90, 0, 7))
    shell = [(0.0, -0.065)] + [(0.065 * math.cos(q), 0.065 * math.sin(q)) for q in a[1:]] + \
            [(0.059 * math.cos(q), 0.059 * math.sin(q)) for q in a[::-1][:-1]] + [(0.0, -0.059)]
    if scoop:
        sc = np.array([0.3 * R0, -0.15 * R0, zf + 0.045 + 0.065])
        m.add(ds.WOOD_DARK, *_turned(shell, sc, n=20), piece="scoop")
        m.add(ds.WOOD_DARK, *_rod(sc + (0.06, 0, -0.005), sc + (0.06 + 0.22, 0.03, 0.12), 0.009, 8), piece="scoop")
    if lid:
        Rl = D / 2 - 0.005
        m.add(sw.RATTAN, *_turned([(0.0, Hh + 0.12), (Rl, Hh + 0.004), (Rl, Hh - 0.03), (Rl - 0.008, Hh - 0.03),
                                   (Rl - 0.008, Hh - 0.004), (0.0, Hh + 0.112)], n=64), piece="lid")
        for f in np.arange(0.15, 0.95, 0.12):  # the plaited rings of the lid
            rad = f * Rl
            m.add(sw.RATTAN, *_torus((0, 0, Hh + 0.12 - 0.116 * f + 0.004), Z, rad, 0.004, 48, 5), piece="lid")
        m.add(sw.RATTAN, *_torus((0, 0, Hh + 0.165), Y, 0.045, 0.007, 20, 6), piece="lid")


# =========================================================================== the gong ensemble
def _gong(R: float, depth: float, boss_r: float, boss_h: float, t: float):
    """(r, z) loop of a bossed gong, its rim's edge at z = 0 and its face at z = depth: the raised boss, the face,
    the rounded shoulder and the deep rim, as a shell *t* thick."""
    f = min(0.25 * depth, 0.2 * R)
    out = [(0.0, depth + boss_h)]
    for q in np.radians(np.linspace(80, 0, 6)):
        out.append((boss_r * math.cos(q) * 1.0, depth + boss_h * math.sin(q) ** 0.8))
    out += [(boss_r * 1.15, depth), (R - f, depth)]
    for q in np.radians((30.0, 60.0)):  # the rounded shoulder (a quarter round of radius f)
        out.append((R - f + f * math.sin(q), depth - f + f * math.cos(q)))
    out += [(R, 0.0), (R - t, 0.0)]
    inner = [(r - t if r > boss_r else r, z - t) for r, z in out[1:-3]]
    out += [(R - t, depth - f)] + inner[::-1][1:] + [(0.0, depth + boss_h - t)]
    return out


def _gong_set(m, v):
    """A gong ensemble: the engkerumong (a row of small bossed gongs resting on two cords along a carved wooden
    trough) with its pair of padded beaters, and behind it one to three big tawak gongs hung by rattan cords in a
    timber frame with carved scroll ends."""
    # Ref: engkerumong: a set of five to eight small knobbed gongs on cords in a wooden rack, struck with a pair of
    # light sticks; tawak and bebendai hung from a wooden frame (JKKN 'Taboh Iban'; Sketchfab 'Engkerumong
    # ensemble' description); tawak 0.5-0.8 m across with a raised boss and deep rim.
    ns, bd, nb, Rk = int(round(v["small"])), v["big_d"], int(round(v["big"])), v["rack"]
    yt = -0.35 if nb else 0.0  # the trough in front, the frame behind
    tw, e = 0.32, 0.1
    # the trough: two side boards rising into scroll prows at the ends, the bottom, end boards and runners
    for sgn in (-1, 1):
        side = box(-Rk / 2 + e, 0.06, Rk / 2 - e, 0.24)
        for sx in (-1, 1):
            prow = Polygon([(sx * (Rk / 2 - e - 0.01), 0.06), (sx * (Rk / 2 - 0.03), 0.15), (sx * Rk / 2, 0.29),
                            (sx * (Rk / 2 - 0.045), 0.33), (sx * (Rk / 2 - 0.08), 0.29), (sx * (Rk / 2 - e - 0.01),
                                                                                         0.24)])
            side = side.union(prow)
        y0, y1 = (yt - tw / 2, yt - tw / 2 + 0.025) if sgn < 0 else (yt + tw / 2 - 0.025, yt + tw / 2)
        _front(m, sw.BELIAN, side, y0, y1, piece="trough")
        # carved relief on the outer face: a running chain of fern scrolls and a curl at each prow
        yo = (y0 - 0.008, y0) if sgn < 0 else (y1, y1 + 0.008)
        k = max(2, int((Rk - 2 * e) / 0.16))
        rel = []
        for i in range(k):
            cx = -Rk / 2 + e + (i + 0.5) * (Rk - 2 * e) / k
            rel.append(_scroll(cx, 0.15, 0.11, 1.0 if i % 2 else -1.0, math.pi / 2 if i % 2 else -math.pi / 2,
                               w=0.012))
        rel.append(_ribbon([(-Rk / 2 + e, 0.075), (Rk / 2 - e, 0.075)], 0.01))
        rel.append(_ribbon([(-Rk / 2 + e, 0.225), (Rk / 2 - e, 0.225)], 0.01))
        for sx in (-1, 1):
            rel.append(_ribbon(_spiral(sx * (Rk / 2 - 0.045), 0.27, 0.035, 1.2, 0.0, sx), 0.009))
        relief = shapely.unary_union(rel).intersection(side.buffer(-0.004))
        _front(m, sw.BELIAN, relief, *yo, piece="carving")
    m.add(sw.BELIAN, *ds.block(-Rk / 2 + e, yt - tw / 2, 0.04, Rk / 2 - e, yt + tw / 2, 0.07), piece="trough")
    for sx in (-1, 1):
        m.add(sw.BELIAN, *ds.block(sx * (Rk / 2 - e) - 0.0125, yt - tw / 2 + 0.025, 0.07, sx * (Rk / 2 - e) + 0.0125,
                                   yt + tw / 2 - 0.025, 0.225), piece="trough")
    for sy in (-1, 1):
        m.add(sw.BELIAN, *_bar((-Rk / 2 + e + 0.02, yt + sy * 0.1, 0.02), (Rk / 2 - e - 0.02, yt + sy * 0.1, 0.02),
                               0.05, 0.04, 0.008), piece="trough")
    # the small gongs, resting rim-down on two cords
    d = min(0.22, 0.92 * (Rk - 2 * e - 0.04) / ns)
    R = d / 2
    yc = min(0.07, 0.6 * R)
    zc = 0.232
    for sy in (-1, 1):
        m.add(sw.RATTAN, *_rod((-Rk / 2 + e, yt + sy * yc, zc), (Rk / 2 - e, yt + sy * yc, zc), 0.004, 8),
              piece="cords")
        for sx in (-1, 1):
            m.add(sw.TIMBER_LIGHT, *_rod((sx * (Rk / 2 - e), yt + sy * yc, 0.2), (sx * (Rk / 2 - e), yt + sy * yc,
                                                                                     0.26), 0.008, 8), piece="cord pegs")
    prof = _gong(R, 0.45 * R, 0.32 * R, 0.35 * R, 0.004)
    for x in np.linspace(-(Rk / 2 - e - 0.02 - R), Rk / 2 - e - 0.02 - R, ns) if ns > 1 else [0.0]:
        m.add(ds.BRASS, *_turned(prof, (x, yt, zc + 0.004), n=36), piece="small gongs")
    # the pair of beaters lying in front of the trough: sticks with padded heads
    for k in range(2):
        a = np.array([-0.15 + 0.12 * k, yt - tw / 2 - 0.1 - 0.05 * k, 0.012])
        b = a + (0.32, -0.05, 0.0)
        m.add(sw.TIMBER_LIGHT, *_rod(a, b, 0.009, 8), piece="beaters")
        m.add(sw.RATTAN, *ds._ellipsoid(b[0] + 0.02, b[1], 0.024, 0.035, 0.024, 0.024, 12, 6), piece="beater pads")
    if nb < 1:
        return
    # the frame for the big gongs
    yf = 0.3
    zt = min(1.6, max(1.2, bd + 0.75))
    Wf = nb * (bd + 0.22) + 0.2
    for sx in (-1, 1):
        x = sx * Wf / 2
        m.add(sw.BELIAN, *_bar((x, yf - 0.3, 0.04), (x, yf + 0.3, 0.04), 0.1, 0.08, 0.01), piece="frame")
        m.add(sw.BELIAN, *_bar((x, yf, 0.08), (x, yf, zt - 0.1), 0.09, 0.09, 0.01, up=Y), piece="frame")
        for sy in (-1, 1):  # knee braces to the runners
            m.add(sw.BELIAN, *_bar((x, yf + sy * 0.25, 0.08), (x, yf + sy * 0.03, 0.42), 0.04, 0.04, 0.005, up=X),
                  piece="frame")
        # the carved scroll end standing on the crossbar's end
        fin = _scroll(x + sx * 0.22, zt + 0.1, 0.16, -sx, math.pi, w=0.03).union(
            _ribbon([(x + sx * 0.08, zt), (x + sx * 0.22, zt + 0.02)], 0.04))
        _front(m, sw.BELIAN, fin, yf - 0.03, yf + 0.03, piece="carving")
        _front(m, sw.MOTIF_RED, _ribbon(_spiral(x + sx * 0.22, zt + 0.1, 0.05, 1.0, math.pi, -sx), 0.008),
               yf - 0.034, yf - 0.03, piece="carving paint")
    m.add(sw.BELIAN, *_bar((-Wf / 2 - 0.12, yf, zt - 0.05), (Wf / 2 + 0.12, yf, zt - 0.05), 0.1, 0.1, 0.012),
          piece="frame")
    m.add(sw.BELIAN, *_bar((-Wf / 2, yf, 0.3), (Wf / 2, yf, 0.3), 0.06, 0.06, 0.008), piece="frame")
    # the big gongs, hung face to the front by two rattan cords each, a padded mallet on the frame
    Rb = bd / 2
    prof = _gong(Rb, 0.2 * Rb, 0.17 * Rb, 0.14 * Rb, 0.006)
    zc = zt - 0.1 - 0.12 - Rb
    for k in range(nb):
        x = (k - (nb - 1) / 2) * (bd + 0.22)
        c = np.array([x, yf + 0.06, zc])
        m.add(ds.BRASS, *_turned(prof, c, -Y, n=56), piece="big gongs")
        for sx in (-1, 1):
            a = math.radians(35)
            rim = c + (sx * Rb * 0.97 * math.sin(a), -0.03, Rb * 0.97 * math.cos(a))
            m.add(sw.RATTAN, *_sweep([(x + sx * 0.12, yf, zt - 0.1), rim + (0, 0, 0.012)], 0.004, 6), piece="hangers")
            m.add(sw.RATTAN, *_torus(rim, X, 0.012, 0.003, 10, 5), piece="hangers")
    x = Wf / 2 - 0.06
    m.add(sw.TIMBER_LIGHT, *_rod((x, yf - 0.06, zt - 0.4), (x, yf - 0.06, zt - 0.1), 0.01, 8), piece="beaters")
    m.add(sw.RATTAN, *ds._ellipsoid(x, yf - 0.06, zt - 0.42, 0.04, 0.04, 0.05, 12, 6), piece="beater pads")


# =========================================================================== the log raft landing
def _thatch_rows(m, x0, x1, y_hi, z_hi, y_lo, z_lo, rng, piece="hut roof", row=0.24, lap=0.16, butt=0.075,
                 battens="hut battens"):
    """Atap thatch on a roof slope from (y_hi, z_hi) down to (y_lo, z_lo), across x0..x1: overlapping courses of
    palm-leaf panels laid from the eave up, each a wedge thick at its butt (*butt*, 6-10 cm) and thin where the next
    course covers it, with a ragged fringe of leaf tips hanging past its butt; the eave course doubled, and a
    bamboo batten under each course (the panels are tied to them), seen under the eave."""
    # Ref: atap (nipah or sago leaf) panels are folded over a lath and tied in courses 15-25 cm apart, so the roof
    # is 3-4 panels thick, 8-15 cm at the eave; the leaf tips hang ragged along each course (Sarawak Cultural
    # Village longhouses; Bidayuh and Iban huts).
    d = np.array([0.0, y_lo - y_hi, z_lo - z_hi])
    S = float(np.linalg.norm(d))
    d /= S
    up = np.cross(d, X)  # the roof's outward normal
    nrows = max(1, math.ceil((S - lap) / row))
    o = np.array([0.0, y_hi, z_hi])
    rb = 0.014
    for k in range(nrows + 1):  # from the ridge down; the last one is the doubled eave course
        eave2 = k == nrows
        s1 = min(S, (k + 1) * row + lap) if not eave2 else S + 0.04
        s0 = max(0.0, s1 - row - lap)
        n0 = 0.022 * (nrows - k) + (0.0 if not eave2 else -0.012)  # each course lies on the one below it
        tb = butt * (0.85 + 0.3 * rng.random()) * (0.8 if eave2 else 1.0)
        wedge = Polygon([(s0, n0), (s1, n0), (s1 - 0.02, n0 + tb), (s0, n0 + 0.012)])
        V, F = ds.extrude(wedge, d, up, -x1, -x0)  # d x up is -x
        m.add(sw.ATAP, V + o, F, piece=piece)
        # the ragged leaf tips past the butt: a comb of narrow tips of uneven length
        xs = np.arange(x0, x1, 0.03)
        tips = []
        for xv in xs:
            ln = 0.04 + 0.07 * rng.random()
            wv = 0.018 + 0.012 * rng.random()
            sk = 0.012 * (rng.random() - 0.5)
            tips.append(Polygon([(s1 - 0.03, xv), (s1 - 0.03, min(x1, xv + wv)), (s1 + ln, xv + wv / 2 + sk)]))
        comb = shapely.unary_union(tips).union(box(s1 - 0.04, x0, s1 - 0.01, x1))
        _flat(m, sw.ATAP, comb, d, X, n0 + 0.2 * tb, n0 + 0.2 * tb + 0.014, origin=o, piece=piece)
        if not eave2 and battens:  # the batten this course is tied to, on the rafters
            c = o + d * (s0 + 0.04) + up * (-rb + 0.002)
            m.add(sw.BAMBOO, *_rod(c + (x0 + 0.08, 0, 0), c + (x1 - 0.08, 0, 0), rb, 10), piece=battens)
    return up


def _river_bank(m, rng, L: float, W: float, B: float, y_e: float, wx: float, walk):
    """The river bank behind the raft, from its foot at the water to its top at the walkway's end: soil in uneven
    terraces with an irregular top edge, a worn path to one side of the walkway with notched log steps pegged into
    it, roots washed out of the face, stones set in it and along its foot, and tufts of grass along the top."""
    # Ref: Iban river banks at a pengkalan are steep clay with steps cut into them and logs or notched poles laid
    # as treads, held by stakes; tree roots show where floods have cut the bank (Batang Ai and Lemanak landings).
    y_f = W / 2 + 0.3  # the foot, just behind the raft
    y_b = y_e + 1.0  # the back of the strip of top shown
    xa, xb = -L / 2 - 0.4, L / 2 + 0.4
    px = wx - 1.1  # the worn path with its log steps, beside the walkway
    ph = rng.random(6) * 2 * math.pi

    def zf(x, y):
        """The bank's surface height at (x, y)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        sl = np.clip((y - y_f) / (y_e - y_f), 0.0, 1.0)
        terr = sl - 0.75 * np.sin(2 * math.pi * 3 * sl) / (2 * math.pi * 3)  # three soft terraces
        z = B * terr
        rough = 0.05 * np.sin(1.3 * x + ph[0]) * np.sin(2.1 * y + ph[1]) + 0.03 * np.sin(3.7 * x + 1.9 * y + ph[2])
        edge = 0.06 * np.sin(0.9 * x + ph[3]) + 0.035 * np.sin(2.6 * x + ph[4])  # the uneven top edge
        z = z + rough * np.sin(math.pi * sl) + edge * np.clip((sl - 0.8) / 0.2, 0.0, 1.0)
        z -= 0.08 * np.exp(-((x - px) / 0.45) ** 2) * np.sin(math.pi * np.clip(sl, 0.0, 1.0))  # the worn path
        under = walk(y) - 0.2 + 0.17 * np.clip((y - (y_e - 0.5)) / 0.5, 0.0, 1.0)  # clear of the walkway
        g = np.exp(-((x - wx) / 0.5) ** 4)
        z = np.where(y <= y_e, z - g * np.maximum(z - under, 0.0), z)
        return np.maximum(z, 0.02)

    ys = np.concatenate([np.linspace(y_f, y_e, 26), np.linspace(y_e, y_b, 6)[1:]])
    rings = []
    for x in np.linspace(xa, xb, max(8, int((xb - xa) / 0.25)) + 1):
        zt = zf(x, ys)
        rings.append(np.vstack([np.column_stack([np.full(len(ys), x), ys, zt]),
                                np.column_stack([np.full(len(ys), x), ys[::-1], np.zeros(len(ys))])]))
    m.add(ds.SOIL, *_loft(rings, cap="strip"), piece="bank")
    # notched log steps up the worn path, each held by two stakes on its low side
    nsteps = max(1, int(B / 0.32))
    for i in range(nsteps):
        sl = (i + 0.5) / nsteps
        y = y_f + sl * (y_e - y_f)
        r = 0.055 + 0.01 * rng.random()
        z = max(float(zf(px, y)), 0.9 * r)
        a, b = np.array([px - 0.38, y, z - 0.2 * r]), np.array([px + 0.38, y + 0.03 * (rng.random() - 0.5), z - 0.2 * r])
        m.add(sw.BELIAN, *_rod(a, b, r, 12), piece="bank steps")
        m.add(sw.BELIAN, *ds.block(px - 0.2, y - 0.35 * r, z + 0.6 * r, px + 0.2, y + 0.35 * r, z + 0.75 * r),
              piece="bank steps")  # the tread cut flat on its top
        for sx in (-0.28, 0.28):
            m.add(sw.TIMBER_LIGHT, *_rod((px + sx, y - r - 0.02, max(0.0, z - 0.25)), (px + sx, y - r - 0.02, z + 0.5 * r),
                                         0.018, 8), piece="stakes")
    # roots washed out of the face, from the top edge down the slope, half sunk in it
    for i in range(max(3, int(L / 1.4))):
        x0 = xa + 0.5 + (xb - xa - 1.0) * rng.random()
        if abs(x0 - px) < 0.6 or abs(x0 - wx) < 0.6:
            continue
        pts = []
        y = y_e + 0.1
        x = x0
        for k in range(8):
            pts.append((x, y, float(zf(x, y)) + 0.005))
            y -= (y_e - y_f) * (0.06 + 0.04 * rng.random())
            x += 0.12 * (rng.random() - 0.5)
            if y < y_f + 0.2:
                break
        if len(pts) >= 3:
            m.add(sw.BARK, *_sweep(pts, np.linspace(0.04, 0.012, len(pts)), 8), piece="roots")
    # stones set in the face and along the foot
    for k in range(int(L * 1.5)):
        r = 0.08 + 0.12 * rng.random()
        m.add(sw.GRANITE, *ds._ellipsoid(-L / 2 + L * rng.random(), y_f + 0.4 * rng.random(), 0.5 * r,
                                         r, 0.8 * r, 0.5 * r, 10, 5), piece="stones")
    for k in range(int(L * 0.8)):
        x, sl = xa + (xb - xa) * rng.random(), 0.2 + 0.6 * rng.random()
        y = y_f + sl * (y_e - y_f)
        r = 0.07 + 0.1 * rng.random()
        m.add(sw.GRANITE, *ds._ellipsoid(x, y, float(zf(x, y)) - 0.2 * r, r, 0.7 * r, 0.45 * r, 10, 5),
              piece="stones")
    # tufts of grass along the top and on the terraces: thin blades leaning out
    blades = []
    for k in range(int((xb - xa) * 9)):
        x = xa + 0.1 + (xb - xa - 0.2) * rng.random()
        if abs(x - wx) < 0.45:
            continue
        y = y_e - 0.15 + (y_b - y_e) * rng.random() if rng.random() < 0.7 else y_f + (y_e - y_f) * rng.random()
        z = float(zf(x, y)) - 0.01
        for j in range(5):
            a = rng.random() * 2 * math.pi
            hgt = 0.12 + 0.18 * rng.random()
            bx, by = x + 0.02 * math.cos(a), y + 0.02 * math.sin(a)
            tip = (bx + 0.08 * math.cos(a), by + 0.08 * math.sin(a), z + hgt)
            blades.append([(bx - 0.006, by, z), (bx + 0.006, by, z), (bx, by + 0.004, z), tip])
    if blades:
        T = np.asarray(blades, float)
        F = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        V, FF = T.reshape(-1, 3), (F[None] + 4 * np.arange(len(T))[:, None, None]).reshape(-1, 3)
        m.add(ds.LEAF, *_fix_each(V, FF, 4), piece="grass")


def _fix_each(V, F, per: int):
    """(V, F) of many small closed pieces of *per* vertices each (4 faces each), each turned to face outwards."""
    t = V[F]
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    k = len(F) // 4
    sign = vol.reshape(k, 4).sum(axis=1)
    F = F.reshape(k, 4, 3).copy()
    F[sign < 0] = F[sign < 0][:, :, ::-1]
    return V, F.reshape(-1, 3)


def _pengkalan_landing(m, v):
    """A pengkalan: a raft of big round logs side by side, lashed with rattan to cross poles and decked with planks
    for washing and boats; a small bath hut on it (four posts, a half-height plank screen with a doorway, a slatted
    floor, a lean-to atap roof and a water jar inside); a sloping plank walkway with cleats and a pole handrail up
    to the top of the bank; two mooring posts and a dugout boat tied alongside."""
    # Ref: riverside longhouses keep a log or bamboo raft landing for bathing, washing and boats, its bath hut
    # screened to half height, a walkway or notched log up the bank (Batang Ai and Lemanak longhouses; Rumah
    # Nanga Sumpa on the Delok); raft logs 0.4-0.6 m thick, 3-14 m long.
    rng = np.random.default_rng(23)
    L, W, B, ws = v["length"], v["width"], v["bank"], v["walkway"]
    nl = max(3, int(round(W / 0.5)))
    pitch = W / nl
    top = pitch  # the logs' tops (the biggest ones)
    logs = []  # each log's middle line (x, y, z = its radius)
    for k in range(nl):
        yc = -W / 2 + (k + 0.5) * pitch
        r = pitch / 2 * (1.0 if k in (0, nl - 1) else 0.9 + 0.1 * rng.random())
        xa = -L / 2 + (0.0 if k in (0, nl - 1) else 0.08 * rng.random())
        xb = L / 2 - (0.0 if k in (0, nl - 1) else 0.08 * rng.random())
        bend = 0.03 * (rng.random(2) - 0.5)
        xs = np.linspace(xa, xb, 6)
        path = np.column_stack([xs, yc + np.array([0, bend[0], bend[1], -bend[1], bend[0], 0]) * (k not in (0, nl - 1)),
                                np.zeros(6)])
        radii = r * np.linspace(1.0, 0.88, 6) if k % 2 else r * np.linspace(0.88, 1.0, 6)
        path[:, 2] = radii
        m.add(sw.BARK, *_sweep(path, radii, 20), piece="logs")
        logs.append(path)
    rc = 0.06
    zc = top + rc
    cx = np.linspace(-L / 2 + 0.35, L / 2 - 0.35, max(2, int(round(L / 2.0)) + 1))
    # Ref: each log is bound to each cross pole by a rattan lashing passed over the pole and right round the log,
    # two or three turns side by side (log rafts on the Rajang and Batang Ai; a bamboo raft's lashings likewise).
    wl = 0.006
    turns = (-0.035, 0.0, 0.035) if len(cx) * nl <= 64 else (-0.025, 0.025)
    for x in cx:  # cross poles over the logs, each lashed to every log
        m.add(sw.BELIAN, *_rod((x, -W / 2 - 0.12, zc), (x, W / 2 + 0.12, zc), rc, 12), piece="cross poles")
        for path in logs:
            for dx in turns:  # a turn over the pole, down past the log and round under it
                xq = x + dx
                yl, rl = float(np.interp(xq, path[:, 0], path[:, 1])), float(np.interp(xq, path[:, 0], path[:, 2]))
                ztop = zc + math.sqrt(rc ** 2 - dx ** 2) + wl
                R = rl + wl
                q = np.radians(np.linspace(0.0, -180.0, 9))
                loop = [(yl - R, ztop - 0.01), (yl - 0.5 * R, ztop), (yl, ztop + 0.002), (yl + 0.5 * R, ztop),
                        (yl + R, ztop - 0.01)] + [(yl + R * math.cos(t), rl + R * math.sin(t)) for t in q]
                P = np.array([(xq, yy, zz) for yy, zz in loop])
                m.add(sw.RATTAN, *_loop(P, wl, 6), piece="lashings")
    # the deck: planks along the raft on the cross poles, small gaps, slightly uneven ends
    zd0 = zc + rc
    pw, pg = 0.2, 0.015
    npk = max(1, int((W - 0.2) // (pw + pg)))
    for k in range(npk):
        y = -W / 2 + 0.1 + k * (pw + pg)
        th = 0.032 + 0.006 * rng.random()
        m.add(sw.TIMBER_LIGHT, *ds.block(-L / 2 + 0.2 + 0.08 * rng.random(), y, zd0, L / 2 - 0.2 - 0.08 * rng.random(),
                                         y + pw, zd0 + th), piece="deck")
    zd = zd0 + 0.038  # the deck's top
    # the walkway from the deck up the bank
    y_s, y_e = W / 2 - 0.3, W / 2 - 0.3 + ws
    z_s, z_e = zd, max(B, 0.3)
    wx = max(-L / 2 + 0.5, -L / 2 + 0.25 * L)
    rs = 0.05
    alpha = math.atan2(z_e - z_s, ws)
    nrm = np.array([0.0, -math.sin(alpha), math.cos(alpha)])

    def zw(y):
        return z_s + (z_e - z_s) * (y - y_s) / ws

    for sx in (-0.25, 0.25):
        m.add(sw.BELIAN, *_rod((wx + sx, y_s, zw(y_s) - 0.035 - rs), (wx + sx, y_e, z_e - 0.035 - rs), rs, 12),
              piece="stringers")
    y = y_s + 0.12
    k = 0
    while y < y_e - 0.1:
        c = np.array([wx, y, zw(y) - 0.0175 * math.cos(alpha)])
        m.add(sw.TIMBER_LIGHT, *_bar(c - (0.32, 0, 0), c + (0.32, 0, 0), 0.2, 0.035, 0.004, up=nrm), piece="walkway")
        if k % 2 == 0 and y < y_e - 0.5 and alpha > 0.12:  # a cleat (a step) on every other plank
            cc = c + nrm * 0.03
            m.add(sw.BELIAN, *_bar(cc - (0.3, 0, 0), cc + (0.3, 0, 0), 0.035, 0.025, 0.003, up=nrm), piece="cleats")
        y += 0.215
        k += 1
    c = np.array([wx, y_e - 0.1, z_e - 0.0175])  # a level landing board at the top, flush with the bank
    m.add(sw.TIMBER_LIGHT, *_bar(c - (0.34, 0, 0), c + (0.34, 0, 0), 0.2, 0.035, 0.004), piece="walkway")
    hx = wx + 0.36  # the handrail: posts and a pole rail, lashed
    npost = max(2, int(math.ceil(ws / 1.3)) + 1)
    tops = []
    for yp in np.linspace(y_s + 0.1, y_e - 0.05, npost):
        z0 = zw(yp) - 0.06
        m.add(sw.BELIAN, *_rod((hx, yp, z0), (hx, yp, zw(yp) + 0.95), 0.035, 12), piece="rail posts")
        tops.append((hx, yp, zw(yp) + 0.9))
        _lash(m, (hx, yp, zw(yp) + 0.9), Z, 0.035, 3, w=0.005, piece="rail lashings")
    m.add(sw.BAMBOO, *_sweep(np.asarray(tops) + (-0.06, 0, 0), 0.03, 12), piece="handrail")
    if B > 0.01:
        _river_bank(m, rng, L, W, B, y_e, wx, zw)
    # two mooring posts at the river corners, the raft tied to them
    for sx in (-1, 1):
        x = sx * (L / 2 - 0.45)
        m.add(sw.BELIAN, *_turned([(0.0, 0.0), (0.075, 0.0), (0.07, 1.8), (0.05, 2.0), (0.0, 2.02)],
                                  (x, -W / 2 - 0.15, 0.0), n=16), piece="mooring posts")
        _lash(m, (x, -W / 2 - 0.15, top * 0.8), Z, 0.072, 4, w=0.008, piece="mooring lashings")
    # a dugout boat tied alongside
    bl = min(7.0, max(2.5, 0.7 * L))
    nu = 9
    th = np.linspace(math.pi, 2 * math.pi, nu)
    rings = []
    for xq in np.linspace(-bl / 2, bl / 2, 25):
        f = 1.0 - (2 * xq / bl) ** 2
        hw = max(0.02, 0.3 * f ** 0.45)
        dd = max(0.04, 0.3 * f ** 0.3)
        lift = 0.18 * (2 * xq / bl) ** 4
        t = min(0.025, 0.4 * hw)
        outer = np.column_stack([hw * np.cos(th), dd * (1 + np.sin(th))])
        inner = np.column_stack([(hw - t) * np.cos(th), t + (dd - t) * (1 + np.sin(th))])[::-1]
        U = np.vstack([outer, inner])
        rings.append(np.column_stack([np.full(len(U), xq), -W / 2 - 0.75 + U[:, 0], U[:, 1] + lift]))
    m.add(sw.TIMBER_LIGHT, *_loft(rings, cap="strip"), piece="boat")
    for xq in (-0.25 * bl, 0.2 * bl):
        m.add(sw.TIMBER_LIGHT, *ds.block(xq - 0.05, -W / 2 - 1.03, 0.22, xq + 0.05, -W / 2 - 0.47, 0.25), piece="boat")
    m.add(sw.BELIAN, *_rod((-0.3 * bl, -W / 2 - 0.8, 0.06), (0.15 * bl, -W / 2 - 0.7, 0.24), 0.015, 8),
          piece="paddle")
    blade = Polygon([(0, -0.07), (0.35, -0.08), (0.45, 0.0), (0.35, 0.08), (0, 0.07)])
    _flat(m, sw.BELIAN, blade, X, Y, 0.05, 0.065, origin=(-0.3 * bl - 0.44, -W / 2 - 0.8, 0.0), piece="paddle")
    m.add(sw.RATTAN, *_sweep([(-bl / 2 + 0.1, -W / 2 - 0.75, 0.25), (-L / 2 + 0.45, -W / 2 - 0.2, top * 0.8)],
                             0.008, 6), piece="mooring rope")
    if v["hut"] < 0.5 or L < 1.9:
        return
    # the bath hut at the downstream end of the raft
    hs = min(1.3, L - 0.6, W - 0.3)
    hx0, hx1 = L / 2 - 0.25 - hs, L / 2 - 0.25
    hy0, hy1 = -W / 2 + 0.15, -W / 2 + 0.15 + hs
    zlo, zhi = zd + 1.95, zd + 2.2  # the roof falls towards the river
    for x in (hx0, hx1):
        for y in (hy0, hy1):
            h = zlo if y == hy0 else zhi
            m.add(sw.BELIAN, *_rod((x, y, zd - 0.03), (x, y, h), 0.04, 12), piece="hut posts")
    for k, x in enumerate(np.arange(hx0 + 0.06, hx1 - 0.04, 0.07)):  # the slatted floor
        m.add(sw.BAMBOO, *_rod((x, hy0 + 0.05, zd + 0.02), (x, hy1 - 0.05, zd + 0.02), 0.02, 10), piece="hut floor")
    m.add(sw.TIMBER_LIGHT, *ds.block(hx0 + 0.04, hy0 + 0.02, zd - 0.002, hx0 + 0.08, hy1 - 0.02, zd + 0.003),
          piece="hut sill")
    hh = 1.2  # the plank screen, half height, a doorway on the walkway's side
    sides = [((hx0, hy0), (hx1, hy0)), ((hx1, hy0), (hx1, hy1)), ((hx1, hy1), (hx0, hy1)), ((hx0, hy1), (hx0, hy0))]
    for i, (a, b) in enumerate(sides):
        a, b = np.array(a), np.array(b)
        Ls = float(np.linalg.norm(b - a))
        dvec = (b - a) / Ls
        out = np.array([dvec[1], -dvec[0]])
        s = 0.06
        while s < Ls - 0.08:
            if i == 3 and abs(s - Ls / 2) < 0.32:
                s += 0.135
                continue
            c = a + dvec * s + out * 0.05
            hp = hh + 0.04 * rng.random()
            m.add(sw.TIMBER_LIGHT, *_bar((c[0], c[1], zd), (c[0], c[1], zd + hp), 0.12, 0.018, 0.003,
                                         up=(out[0], out[1], 0.0)), piece="hut screen")
            s += 0.135
        for z in (zd + 0.25, zd + hh - 0.1):  # the rails the planks are nailed to
            p0, p1 = a + out * 0.025, b + out * 0.025
            m.add(sw.BELIAN, *_bar((p0[0], p0[1], z), (p1[0], p1[1], z), 0.035, 0.06, 0.005), piece="hut rails")
    for y, h in ((hy0, zlo), (hy1, zhi)):  # the roof: plates, rafters and atap rows
        m.add(sw.BELIAN, *_bar((hx0 - 0.1, y, h + 0.03), (hx1 + 0.1, y, h + 0.03), 0.06, 0.06, 0.006),
              piece="hut rafters")
    ov = 0.3
    yl, zl = hy0 - ov, zlo + 0.06 - ov * (zhi - zlo) / hs
    yh, zh = hy1 + 0.1, zhi + 0.06 + 0.1 * (zhi - zlo) / hs
    for x in np.linspace(hx0 - 0.05, hx1 + 0.05, 4):
        m.add(sw.BELIAN, *_bar((x, yh, zh + 0.03), (x, yl, zl + 0.03), 0.045, 0.06, 0.005), piece="hut rafters")
    _thatch_rows(m, hx0 - 0.25, hx1 + 0.25, yh, zh + 0.06 + 0.028, yl, zl + 0.06 + 0.028, rng)
    jar = [(0.0, 0.0), (0.12, 0.0), (0.2, 0.12), (0.24, 0.3), (0.2, 0.48), (0.12, 0.56), (0.13, 0.6), (0.11, 0.6),
           (0.1, 0.55), (0.0, 0.55)]
    jc = np.array([hx1 - 0.35, hy1 - 0.35, zd + 0.04])
    m.add(sw.TERRACOTTA, *_turned(jar, jc, n=36), piece="jar")
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        m.add(sw.TERRACOTTA, *_torus(jc + (0.2 * math.cos(a), 0.2 * math.sin(a), 0.47), (-math.sin(a), math.cos(a), 0),
                                     0.025, 0.008, 10, 5), piece="jar")
    m.add(sw.BAMBOO, *_turned([(0.0, 0.0), (0.05, 0.0), (0.05, 0.12), (0.043, 0.12), (0.043, 0.01), (0.0, 0.01)],
                              jc + (0.0, 0.0, 0.56), n=16), piece="dipper")
    m.add(sw.BAMBOO, *_rod(jc + (0.04, 0.0, 0.64), jc + (0.3, 0.05, 0.7), 0.01, 8), piece="dipper")


# =========================================================================== the gable with motifs
def _taper(pts, w0: float, w1: float) -> Polygon:
    """A shape along the line *pts* tapering from *w0* wide to *w1* (a bill, a feather)."""
    P = np.asarray(pts, float)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    w = np.linspace(w0, w1, len(P))[:, None] / 2
    return Polygon(np.vstack([P + nrm * w, (P - nrm * w)[::-1]])).buffer(0)


def _bezier(p0, p1, p2, n: int = 14):
    t = np.linspace(0.0, 1.0, n)[:, None]
    p0, p1, p2 = (np.asarray(q, float) for q in (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def hornbill_shapes() -> dict:
    """The parts of a kenyalang (a carved rhinoceros hornbill) in profile, facing +x, standing on a pedestal at
    (0, 0), about 1 tall: "body" (its body, neck, head, wings, three tail feathers, legs and the pedestal), "bill",
    "casque" (the horn curling up into an open spiral over the bill), "lines" (the carved feather lines, the
    wing's coverts and the eye ring) and "eye"."""
    body = shapely.affinity.scale(Point(0.0, 0.38).buffer(1.0, quad_segs=16), 0.27, 0.15)
    body = shapely.affinity.rotate(body, 14, origin=(0.0, 0.38))
    neck = _taper(_bezier((0.12, 0.44), (0.26, 0.5), (0.31, 0.64)), 0.15, 0.11)
    head = shapely.affinity.scale(Point(0.35, 0.67).buffer(1.0, quad_segs=12), 0.09, 0.075)
    tail = [_taper(_bezier((-0.18, 0.34 - 0.05 * k), (-0.42, 0.36 - 0.06 * k), (-0.62, 0.48 - 0.11 * k)), 0.09,
                   0.06).union(Point(_bezier((-0.18, 0.34 - 0.05 * k), (-0.42, 0.36 - 0.06 * k),
                                             (-0.62, 0.48 - 0.11 * k))[-1]).buffer(0.03, quad_segs=6))
            for k in range(3)]
    wing = Polygon([(0.17, 0.48), (0.02, 0.56), (-0.2, 0.55), (-0.4, 0.5), (-0.3, 0.42), (-0.1, 0.36),
                    (0.1, 0.38)])
    legs = [_ribbon([(-0.05, 0.07), (-0.04, 0.26)], 0.04), _ribbon([(0.05, 0.07), (0.05, 0.26)], 0.04)]
    feet = [_ribbon([(-0.09, 0.075), (0.0, 0.075)], 0.025), _ribbon([(0.01, 0.075), (0.1, 0.075)], 0.025)]
    pedestal = Polygon([(-0.14, 0.0), (0.14, 0.0), (0.11, 0.065), (-0.11, 0.065)])
    whole = shapely.unary_union([body, neck, head, wing, pedestal] + tail + legs + feet)
    bill = _taper(_bezier((0.38, 0.69), (0.62, 0.7), (0.8, 0.5)), 0.085, 0.012)
    casque_line = np.vstack([_bezier((0.4, 0.74), (0.52, 0.8), (0.6, 0.83), 8),
                             _spiral(0.63, 0.92, 0.09, 1.25, -math.pi / 2 - 0.3, 1.0, r1=0.02)])
    casque = _ribbon(casque_line, 0.045).union(_taper(_bezier((0.39, 0.72), (0.5, 0.76), (0.58, 0.79)), 0.05,
                                                     0.02))
    lines = []
    for k in range(3):  # the wing's three flight feathers and its coverts
        lines.append(_ribbon(_bezier((0.12 - 0.05 * k, 0.47 - 0.025 * k), (-0.1, 0.5 - 0.03 * k),
                                     (-0.34 + 0.04 * k, 0.48 - 0.03 * k), 10), 0.012))
    for x in (0.08, -0.02, -0.12):
        lines.append(_ribbon(_spiral(x, 0.5, 0.03, 0.9, 0.0, 1.0), 0.008))
    for k in range(3):  # a quill line down each tail feather
        c = _bezier((-0.2, 0.34 - 0.05 * k), (-0.42, 0.36 - 0.06 * k), (-0.58, 0.47 - 0.105 * k), 10)
        lines.append(_ribbon(c, 0.01))
    eye_ring = Point(0.36, 0.68).buffer(0.028, quad_segs=8).difference(Point(0.36, 0.68).buffer(0.016))
    lines.append(eye_ring)
    lines.append(_ribbon(_bezier((0.18, 0.33), (0.0, 0.27), (-0.16, 0.3), 10), 0.01))  # the belly line
    return {"body": whole.difference(bill).difference(casque), "bill": bill, "casque": casque,
            "lines": shapely.unary_union(lines).intersection(whole.buffer(0.004)),
            "eye": Point(0.36, 0.68).buffer(0.012, quad_segs=6)}


def _hornbill(m, size: float, at, y0: float, y1: float, sense: float = 1.0):
    """A kenyalang *size* tall standing at *at* (x, z), carved *y1 - y0* thick: a black body, a yellow bill, a red
    casque and white carved feather lines raised on its face."""
    sh = hornbill_shapes()
    from shapely import affinity

    def put(colour, g, a, b, piece):
        g = affinity.scale(g, size * sense, size, origin=(0, 0))
        _front(m, colour, affinity.translate(g, at[0], at[1]), a, b, piece=piece)

    put(sw.MOTIF_BLACK, sh["body"], y0, y1, "hornbill")
    put(sw.MOTIF_YELLOW, sh["bill"], y0 + 0.15 * (y1 - y0), y1 - 0.15 * (y1 - y0), "hornbill bill")
    put(sw.MOTIF_RED, sh["casque"], y0 + 0.1 * (y1 - y0), y1 - 0.1 * (y1 - y0), "hornbill casque")
    put(sw.MOTIF_WHITE, sh["lines"], y0 - 0.008, y0, "hornbill feathers")
    put(sw.MOTIF_YELLOW, sh["eye"], y0 - 0.012, y0, "hornbill eye")


def _gable_front(m, v):
    """The gable end of a modern Iban longhouse, hung on the wall's top: vertical infill planks painted with an
    Iban mural (a ranyai tree with scroll branches, fern scroll clusters, a band of bamboo-shoot teeth), a pierced
    diamond lattice vent, a tie beam and king post, and wide bargeboards following the pitch: carved with a running
    S-scroll (grooves cut in), pierced with shoot-tooth openings, painted with border lines, teeth and spiral eyes,
    their tops crossing past the apex into curled horns; a kenyalang (hornbill) on the apex (optional)."""
    # Ref: modern Iban longhouses (Sri Aman, Betong, Kapit; Tatai Emas) paint their gables and bargeboards with
    # pua-style scrolls; kenyalang carvings painted red, yellow, black and white, the casque a spiral, the tail of
    # three feathers and the wings of three (Horniman gable ornament 5.498; Penn Museum hornbill; The Met 2007.359).
    W, pitch, bd = v["width"], math.radians(v["pitch"]), v["board"]
    tp = math.tan(pitch)
    Hg = W / 2 * tp
    tri = Polygon([(-W / 2, 0.0), (W / 2, 0.0), (0.0, Hg)])
    # the vent: a diamond of lattice openwork two thirds up the gable
    vz, vr = 0.6 * Hg, 0.13 * Hg
    vent = Polygon([(0, vz - vr), (vr * 1.2, vz), (0, vz + vr), (-vr * 1.2, vz)])
    k = 0
    x0 = -W / 2
    while x0 < W / 2 - 1e-6:  # the infill planks, 18 cm wide with a hairline gap
        plank = box(x0, 0.0, min(W / 2, x0 + 0.18), Hg + 1.0).intersection(tri).difference(vent)
        _front(m, sw.TIMBER_LIGHT, plank, 0.0 - 0.03 - 0.002 * (k % 3) / 2, 0.0, piece="infill")
        x0 += 0.192
        k += 1
    _front(m, sw.BELIAN, tri.difference(vent), -0.012, -0.001, piece="backing")  # seen through the plank gaps
    holes = []
    step = vr / 3.5
    for i in range(-4, 5):
        for j in range(-4, 5):
            c = Point(i * step * 1.2, vz + j * step)
            holes.append(Polygon([(c.x, c.y - 0.36 * step), (c.x + 0.43 * step, c.y), (c.x, c.y + 0.36 * step),
                                  (c.x - 0.43 * step, c.y)]))
    lattice = vent.buffer(0.03, join_style=2).difference(shapely.unary_union(holes).intersection(vent.buffer(-0.025)))
    _front(m, sw.BELIAN, lattice, -0.05, -0.028, piece="vent")
    # the tie beam along the base and the king post up the middle
    m.add(sw.BELIAN, *_bar((-W / 2, -0.07, 0.12), (W / 2, -0.07, 0.12), 0.14, 0.24, 0.02), piece="tie beam")
    m.add(sw.BELIAN, *_bar((0.0, -0.05, 0.24), (0.0, -0.05, vz - vr - 0.04), 0.16, 0.04, 0.008, up=Y),
          piece="king post")
    # the painted mural on the infill (raised paint, one part per colour)
    paint = {sw.MOTIF_WHITE: [], sw.MOTIF_RED: [], sw.MOTIF_YELLOW: [], sw.MOTIF_BLACK: []}
    inner = tri.buffer(-0.12)
    band0, band1 = 0.34, 0.34 + min(0.32, 0.12 * Hg)
    tw = band1 - band0
    nt = int(W / tw)
    for i in range(nt):  # the band of bamboo-shoot teeth, red and black by turns, white lines above and below
        x = -W / 2 + (i + 0.5) * W / nt
        t = Polygon([(x - 0.45 * W / nt, band0), (x + 0.45 * W / nt, band0), (x, band1)])
        paint[sw.MOTIF_RED if i % 2 else sw.MOTIF_BLACK].append(t.intersection(inner))
    paint[sw.MOTIF_WHITE].append(box(-W / 2, band0 - 0.05, W / 2, band0 - 0.02).intersection(inner))
    paint[sw.MOTIF_WHITE].append(box(-W / 2, band1 + 0.02, W / 2, band1 + 0.05).intersection(inner))
    # the ranyai tree up the middle under the vent
    t0, t1 = band1 + 0.1, vz - vr - 0.08
    if t1 - t0 > 0.3:
        sc = t1 - t0
        lw = max(0.02, 0.035 * sc)
        tree = [_ribbon([(0.0, t0), (0.0, t1)], 1.6 * lw)]
        for j in range(3):
            zb = t0 + sc * (0.25 + 0.25 * j)
            span = sc * (0.42 - 0.1 * j)
            for sx in (-1, 1):
                tree.append(_ribbon(np.vstack([[(0.0, zb)], _bezier((0.0, zb), (sx * span * 0.5, zb + 0.1 * sc),
                                                                     (sx * span, zb + 0.05 * sc), 8),
                                               _spiral(sx * span, zb + 0.05 * sc - 0.08 * sc, 0.08 * sc, 1.2,
                                                       math.pi / 2, -sx)]), lw))
                paint[sw.MOTIF_RED].append(Point(sx * span * 0.55, zb + 0.16 * sc).buffer(0.035 * sc, quad_segs=6))
        tree.append(_ribbon(_spiral(0.0, t1 - 0.06 * sc, 0.06 * sc, 1.0, -math.pi / 2, 1.0), lw))
        paint[sw.MOTIF_WHITE].append(shapely.unary_union(tree).intersection(inner))
    # Ref: modern Iban gables are painted all over in the pua manner: big interlocking fern-head scrolls (pucuk
    # paku) and hooks climbing the sides, teeth (tumpal) under the rakes and round the base, the motifs sized to the
    # gable so a big one is as full as a small one (Rumah Nanga Ukom, Sri Aman; Sarawak Cultural Village).
    from shapely import affinity

    d0, rk = 0.16, min(0.34, 0.1 * Hg)  # the teeth under the rakes: from the rake line in, and how deep
    rakes = []
    for sx in (-1, 1):  # a band of teeth and a white line under each rake
        E = np.array([sx * W / 2, 0.0])
        u = np.array([-sx * math.cos(pitch), math.sin(pitch)])
        nin = np.array([-sx * math.sin(pitch), -math.cos(pitch)])
        Lr = W / 2 / math.cos(pitch)
        nt2 = max(3, int(Lr / (0.9 * rk)))
        for i2 in range(nt2):
            c = (i2 + 0.5) * Lr / nt2
            tw2 = 0.45 * Lr / nt2
            tooth = Polygon([E + u * (c - tw2) + nin * d0, E + u * (c + tw2) + nin * d0, E + u * c + nin * (d0 + rk)])
            paint[sw.MOTIF_RED if i2 % 2 else sw.MOTIF_BLACK].append(tooth.intersection(inner))
        a1, a2 = d0 + rk + 0.03, d0 + rk + 0.06
        paint[sw.MOTIF_WHITE].append(Polygon([E + nin * a1, E + u * Lr + nin * a1, E + u * Lr + nin * a2,
                                              E + nin * a2]).intersection(inner))
        rakes.append(LineString([E, E + u * Lr]))
    # the scroll field: big fern scrolls with red eyes, black hooks between them and yellow seeds, mirrored about
    # the middle, filling all the infill left between the bands, the tree and the vent
    cs = min(1.4, max(0.45, 0.075 * W))  # one scroll's room, bigger on a bigger gable
    keep = inner.difference(box(-W, -1.0, W, band1 + 0.08))
    for r in rakes:
        keep = keep.difference(r.buffer(d0 + rk + 0.08))
    keep = keep.difference(vent.buffer(0.1 + 0.7 * vr))
    if t1 - t0 > 0.3:
        keep = keep.difference(box(-0.5 * (t1 - t0) - 0.1, t0 - 0.05, 0.5 * (t1 - t0) + 0.1, t1 + 0.1))
    units = {sw.MOTIF_WHITE: [], sw.MOTIF_RED: [], sw.MOTIF_YELLOW: [], sw.MOTIF_BLACK: []}
    for j2, z in enumerate(np.arange(band1 + 0.08 + 0.5 * cs, Hg, 0.82 * cs)):
        for i2, x in enumerate(np.arange(-W / 2 + (0.5 if j2 % 2 else 1.0) * cs, 0.0, cs)):
            if keep.distance(Point(x, z)) > 0.25 * cs:
                continue
            sense = 1.0 if (i2 + j2) % 2 else -1.0
            a0 = (j2 * 1.3 + i2 * 0.7) % (2 * math.pi)
            sc0 = _scroll(x, z, 0.78 * cs, sense, a0, w=0.1 * cs)
            eye = Point(x, z).buffer(0.1 * cs, quad_segs=6)
            hx, hz = x + 0.42 * cs * math.cos(a0 + math.pi), z + 0.42 * cs * math.sin(a0 + math.pi)
            hook = _ribbon(_spiral(hx, hz, 0.16 * cs, 1.1, a0, -sense, r1=0.04 * cs), 0.06 * cs)
            seed = Point(x + 0.4 * cs * math.cos(a0 + 1.9), z + 0.4 * cs * math.sin(a0 + 1.9)).buffer(0.05 * cs,
                                                                                                     quad_segs=5)
            units[sw.MOTIF_WHITE].append(sc0.difference(eye.buffer(0.02 * cs)))
            units[sw.MOTIF_RED].append(eye)
            units[sw.MOTIF_BLACK].append(hook.difference(sc0.buffer(0.02 * cs)))
            units[sw.MOTIF_YELLOW].append(seed.difference(sc0.buffer(0.02 * cs)))
    for colour, gs in units.items():
        if gs:
            g = shapely.unary_union(gs)
            g = shapely.unary_union([g, affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0))]).intersection(keep)
            paint[colour].append(g)
    # scrolls curling round the vent, one off each side of its diamond
    ring = inner.difference(vent.buffer(0.06))
    for sx, sz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        nrm = np.array([sx * 1.0, sz * 1.2]) / math.hypot(1.0, 1.2)
        c = np.array([sx * 0.6 * vr, vz + sz * 0.5 * vr]) + nrm * (0.35 * vr + 0.08)
        g = _scroll(c[0], c[1], 0.55 * vr, -sx * sz, math.atan2(nrm[1], nrm[0]), w=0.07 * vr)
        paint[sw.MOTIF_WHITE].append(g.intersection(ring))
        paint[sw.MOTIF_RED].append(Point(c).buffer(0.07 * vr, quad_segs=6).intersection(ring))
    words = {sw.MOTIF_WHITE: "motifs", sw.MOTIF_RED: "red motifs", sw.MOTIF_YELLOW: "yellow motifs",
             sw.MOTIF_BLACK: "black motifs"}
    for colour, gs in paint.items():
        if gs:
            _front(m, colour, shapely.unary_union(gs), -0.036, -0.032, piece=words[colour])
    # the bargeboards: a back board, a front board with the scrolls cut in, paint on it
    ov = 0.45  # past the wall at the eaves
    U = max(0.6, 1.6 * bd)
    bpaint = {sw.MOTIF_WHITE: [], sw.MOTIF_RED: [], sw.MOTIF_YELLOW: []}
    clip = box(-W / 2, 0.0, W / 2, Hg + 10.0)  # the boards' eave tails cut plumb and level with the gable's foot
    for sx in (-1, 1):
        E = np.array([sx * (W / 2 + ov), -ov * tp])
        A = np.array([0.0, Hg])
        u = (A - E) / np.linalg.norm(A - E)
        n = np.array([u[1], -u[0]]) if -u[0] > 0 else np.array([-u[1], u[0]])  # across the board, upwards
        S = float(np.linalg.norm(A - E)) + bd * tp + 0.6 * bd  # past where the boards' tops cross
        board = box(0.0, 0.0, S - 0.45 * bd, bd)
        # the horn: past the crossing the board narrows and curls up and outwards into a spiral
        r = 0.55 * bd
        curl = np.vstack([[(S - 0.9 * bd, 0.5 * bd)], _spiral(S, 0.5 * bd + r, r, 1.05, -math.pi / 2, 1.0,
                                                               r1=0.2 * bd)])
        horn = _taper(curl, 0.5 * bd, 0.1 * bd).union(Point(curl[-1]).buffer(0.08 * bd, quad_segs=6))
        board = board.union(horn)
        teeth, pierce, grooves = [], [], []
        nu = max(1, int((S - 1.2 * bd) // U))
        for i in range(int(S // 0.22)):  # hanging teeth along the lower edge
            c = 0.11 + 0.22 * i
            if c > S - 1.2 * bd:
                break
            teeth.append(Polygon([(c - 0.08, 0.001), (c + 0.08, 0.001), (c, -0.12 * bd - 0.04)]))
        board = board.union(shapely.unary_union(teeth))
        for i in range(nu):
            c = (i + 0.5) * U
            a = _spiral(c - 0.22 * U, bd / 2, 0.3 * bd, 1.3, math.pi / 2, 1.0, r1=0.06 * bd)
            b = _spiral(c + 0.22 * U, bd / 2, 0.3 * bd, 1.3, -math.pi / 2, 1.0, r1=0.06 * bd)
            grooves.append(_ribbon(np.vstack([a[::-1], b]), 0.07 * bd))
            for q in (a[-1], b[-1]):
                bpaint[sw.MOTIF_YELLOW].append(affinity.affine_transform(
                    Point(q).buffer(0.045 * bd, quad_segs=6), [u[0], n[0], u[1], n[1], E[0], E[1]]))
            for q in (i * U, (i + 1) * U):  # pierced shoot-teeth at each unit's ends
                pierce.append(Polygon([(q - 0.1 * bd, 0.25 * bd), (q + 0.1 * bd, 0.25 * bd), (q, 0.5 * bd)]))
                pierce.append(Polygon([(q - 0.1 * bd, 0.75 * bd), (q + 0.1 * bd, 0.75 * bd), (q, 0.5 * bd)]))
            for kk in range(3):  # red teeth along the top edge
                q = i * U + (kk + 0.5) * U / 3
                bpaint[sw.MOTIF_RED].append(affinity.affine_transform(
                    Polygon([(q - 0.07 * U, 0.86 * bd), (q + 0.07 * U, 0.86 * bd), (q, 0.72 * bd)]),
                    [u[0], n[0], u[1], n[1], E[0], E[1]]))
        holes = shapely.unary_union(pierce)
        full = board.difference(holes)
        lines = shapely.unary_union([box(0.0, 0.05 * bd, S - 0.6 * bd, 0.11 * bd),
                                     box(0.0, 0.89 * bd, S - 0.6 * bd, 0.95 * bd)])
        bpaint[sw.MOTIF_WHITE].append(affinity.affine_transform(lines, [u[0], n[0], u[1], n[1], E[0], E[1]]))
        T = [u[0], n[0], u[1], n[1], E[0], E[1]]
        y_off = 0.0 if sx < 0 else -0.028  # the two boards cross at the top, one in front of the other
        _front(m, sw.BELIAN, affinity.affine_transform(full, T).intersection(clip), 0.052 - 0.1 + y_off,
               0.075 - 0.1 + y_off + 0.002, piece="bargeboards")
        _front(m, sw.BELIAN, affinity.affine_transform(full.difference(shapely.unary_union(grooves)), T).intersection(
            clip), 0.032 - 0.1 + y_off, 0.052 - 0.1 + y_off, piece="board relief")
        for colour in bpaint:
            g = shapely.unary_union(bpaint[colour]).intersection(affinity.affine_transform(full, T)).intersection(clip)
            if not g.is_empty:
                _front(m, colour, g, 0.029 - 0.1 + y_off, 0.032 - 0.1 + y_off,
                       piece={sw.MOTIF_WHITE: "board paint", sw.MOTIF_RED: "board red paint",
                              sw.MOTIF_YELLOW: "board yellow paint"}[colour])
            bpaint[colour] = []
    if v["hornbill"] >= 0.5:
        size = min(1.6, max(0.7, 0.1 * W))
        top = Hg + bd / math.cos(pitch) - 0.04 * bd
        _hornbill(m, size, (0.0, top), -0.16, -0.08)


# =========================================================================== the pua kumbu motifs (shared by the loom)
def _body(spine, widths) -> Polygon:
    """A shape along *spine* with its own width at each point (a crocodile's body, a feather)."""
    P = np.asarray(spine, float)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    w = np.asarray(widths, float)[:, None] / 2
    return Polygon(np.vstack([P + nrm * w, (P - nrm * w)[::-1]])).buffer(0)


def crocodile_parts(wings: bool = False) -> dict:
    """A baya (crocodile) as the pua weavers draw it, in a unit box facing +x, by parts: "body" (body, head and the
    long tail ending in a curl), "legs" (four bent legs, each a filled thigh and shin, a paw and three curled
    claws), "wings" (a flying crocodile's two fans of four feathers springing from its back between the legs, clear
    of them; empty without *wings*) and "lines" (the spine line, scale diamonds and the feathers' quills)."""
    zc = 0.42 if wings else 0.5
    spine = _bezier((0.04, zc + 0.12), (0.3, zc - 0.06), (0.62, zc), 14)
    spine = np.vstack([spine, _bezier((0.62, zc), (0.8, zc + 0.03), (0.97, zc + 0.05), 8)[1:]])
    t = np.linspace(0.0, 1.0, len(spine))
    widths = np.interp(t, [0.0, 0.3, 0.55, 0.7, 0.78, 0.9, 1.0], [0.015, 0.09, 0.19, 0.17, 0.1, 0.1, 0.035])
    body = _body(spine, widths).union(_ribbon(_spiral(0.075, zc + 0.2, 0.065, 1.3, -math.pi * 0.85, -1.0,
                                                      r1=0.015), 0.026))
    lines = [_ribbon(spine[3:-5], 0.012)]
    legs = []
    for x0, up in ((0.38, 1), (0.38, -1), (0.66, 1), (0.66, -1)):  # the four legs, filled shapes
        z0 = zc + up * 0.05
        knee = np.array([x0 + 0.08, zc + up * 0.16])
        foot = np.array([x0 + 0.02, zc + up * 0.24])
        thigh = _body(_bezier((x0, z0), (x0 + 0.05, z0 + up * 0.04), knee, 6), np.linspace(0.075, 0.05, 6))
        shin = _body(_bezier(knee, knee + (0.0, up * 0.05), foot, 6), np.linspace(0.05, 0.04, 6))
        paw = shapely.affinity.scale(Point(foot).buffer(1.0, quad_segs=8), 0.032, 0.026)
        leg = [thigh, shin, paw, Point(knee).buffer(0.025, quad_segs=6)]
        for a in (-0.65, 0.0, 0.65):  # three claws, each curling at its tip
            tip = foot + (0.05 * math.sin(a), up * 0.05 * math.cos(a))
            leg.append(_taper(_bezier(foot, (foot + tip) / 2 + (0.006 * math.sin(a), 0.0), tip, 5), 0.02, 0.008))
            leg.append(_ribbon(_spiral(tip[0], tip[1] + up * 0.01, 0.011, 0.8, -up * math.pi / 2, up, r1=0.004),
                               0.007))
        legs.append(shapely.unary_union(leg))
    feathers = []
    if wings:  # two fans of feathers rising from the back between the upper legs, opening above them
        for x0, angles in ((0.55, (112, 132, 152, 170)), (0.57, (10, 28, 48, 68))):
            for a in np.radians(angles):
                top = np.array([0.56, zc + 0.34])
                tip = top + (0.3 * math.cos(a), 0.24 * math.sin(a))
                path = np.vstack([np.linspace((x0, zc + 0.07), top, 4)[:-1],
                                  _bezier(top, top + (0.1 * math.cos(a), 0.1 * math.sin(a) + 0.05), tip, 9)])
                tt = np.linspace(0.0, 1.0, len(path))
                feathers.append(_body(path, np.interp(tt, [0.0, 0.3, 0.75, 1.0], [0.018, 0.024, 0.055, 0.012])))
                lines.append(_ribbon(path[3:-1], 0.007))
    for x in np.arange(0.3, 0.72, 0.06):  # scale diamonds along the back
        zz = np.interp(x, spine[:, 0], spine[:, 1]) + 0.045
        lines.append(Polygon([(x - 0.018, zz), (x, zz + 0.016), (x + 0.018, zz), (x, zz - 0.016)]))
    return {"body": body, "legs": shapely.unary_union(legs),
            "wings": shapely.unary_union(feathers) if feathers else Polygon(), "lines": shapely.unary_union(lines),
            "zc": zc}


def crocodile_shape(wings: bool = False) -> tuple:
    """A baya (crocodile) as the pua weavers draw it, in a unit box facing +x: (its shape, its inner detail
    lines). Body, a long tail ending in a curl, four bent legs with three curled claws each, open jaws with teeth,
    a pierced eye, a spine line and scale diamonds; with *wings*, a flying crocodile with two feathered wings."""
    p = crocodile_parts(wings)
    zc = p["zc"]
    shape = shapely.unary_union([p["body"], p["legs"], p["wings"]])
    mouth = Polygon([(0.83, zc + 0.04), (1.0, zc + 0.1), (1.0, zc + 0.01)])
    teeth = [Polygon([(x, zc + 0.04 + (x - 0.83) * 0.35), (x + 0.012, zc + 0.04 + (x - 0.83) * 0.35 - 0.025),
                      (x + 0.024, zc + 0.04 + (x - 0.83) * 0.35)]) for x in np.arange(0.85, 0.96, 0.025)]
    shape = shape.difference(mouth).union(shapely.unary_union(teeth)).difference(
        Point(0.8, zc + 0.07).buffer(0.012, quad_segs=5))
    lines = shapely.unary_union([p["lines"], Point(0.8, zc + 0.07).buffer(0.022, quad_segs=6).difference(
        Point(0.8, zc + 0.07).buffer(0.012))])
    return shape, lines.intersection(shape)


def tree_shape() -> tuple:
    """A ranyai (tree of life) in a unit box: a trunk, three pairs of branches ending in spirals with leaves on
    them, a crown curling both ways and roots curling out: (its shape, its inner lines)."""
    parts = [_body([(0.5, 0.04), (0.5, 0.5), (0.5, 0.88)], [0.07, 0.05, 0.03])]
    lines = [_ribbon([(0.5, 0.1), (0.5, 0.82)], 0.01)]
    for j, z in enumerate((0.3, 0.5, 0.68)):
        span = 0.4 - 0.08 * j
        for sx in (-1, 1):
            pts = np.vstack([_bezier((0.5, z), (0.5 + sx * span * 0.5, z + 0.12), (0.5 + sx * span, z + 0.06), 8),
                             _spiral(0.5 + sx * span, z - 0.01, 0.07 - 0.01 * j, 1.2, math.pi / 2, -sx,
                                     r1=0.012)])
            parts.append(_ribbon(pts, 0.03))
            for q in (0.35, 0.65):  # leaves along the branch
                c = _bezier((0.5, z), (0.5 + sx * span * 0.5, z + 0.12), (0.5 + sx * span, z + 0.06), 8)[
                    int(q * 7)]
                parts.append(shapely.affinity.rotate(shapely.affinity.scale(Point(c[0], c[1] + 0.04).buffer(
                    1.0, quad_segs=6), 0.018, 0.04), -sx * 25, origin=(c[0], c[1] + 0.04)))
    for sx in (-1, 1):
        parts.append(_ribbon(np.vstack([[(0.5, 0.06)], _spiral(0.5 + sx * 0.14, 0.09, 0.05, 1.1, math.pi, sx,
                                                                 r1=0.01)]), 0.03))
        parts.append(_ribbon(_spiral(0.5 + sx * 0.06, 0.93, 0.05, 1.1, math.pi if sx > 0 else 0.0, -sx, r1=0.01),
                             0.025))
    shape = shapely.unary_union(parts)
    return shape, shapely.unary_union(lines).intersection(shape)


def vine_shape() -> tuple:
    """Interlocking vine scrolls in a unit box: two rows of S-scrolls joined by a wavy stem, with tendrils and
    buds: (its shape, its inner lines)."""
    parts, lines = [], []
    for row, z in enumerate((0.28, 0.72)):
        xs = np.linspace(0.0, 1.0, 40)
        wave = np.column_stack([xs, z + 0.06 * np.sin(xs * 4 * math.pi + row * math.pi)])
        parts.append(_ribbon(wave, 0.03))
        for k in range(4):
            x = 0.125 + 0.25 * k
            up = 1 if (k + row) % 2 else -1
            c = (x, z + up * 0.12)
            parts.append(_ribbon(np.vstack([[(x, z + up * 0.03)], _spiral(c[0], c[1], 0.09, 1.4, -up * math.pi / 2,
                                                                          up, r1=0.015)]), 0.03))
            parts.append(_ribbon(_spiral(x + 0.1, z - up * 0.1, 0.04, 1.0, up * math.pi / 2, -up, r1=0.008), 0.014))
            parts.append(Point(x - 0.09, z - up * 0.1).buffer(0.025, quad_segs=6))
            lines.append(Point(x - 0.09, z - up * 0.1).buffer(0.012, quad_segs=5))
    shape = shapely.unary_union(parts).intersection(box(0, 0, 1, 1))
    return shape, shapely.unary_union(lines).intersection(shape)


def pua_motif(motif: int) -> tuple:
    """(shape, inner lines) of a pua kumbu motif in a unit box: 1 crocodile, 2 tree of life, 3 vine scroll,
    4 flying crocodile."""
    return {1: lambda: crocodile_shape(False), 2: tree_shape, 3: vine_shape,
            4: lambda: crocodile_shape(True)}[int(motif)]()


def _pua_field(w: float, h: float, motif: int, repeats: int, x0: float, z0: float) -> tuple:
    """(outlines, fill, inner lines, fillers) of a pua's motif field *w* x *h* with its bottom-left at (x0, z0):
    *repeats* rows, the crocodiles in facing pairs (baya belanggar), the trees and vines one to a row. Each figure
    has a cream outline with the ragged weft-wise edge of ikat (the dye bleeds a little along the weft), hooks
    sprouting from it into the ground, and the ground left round the figures is packed with interlocking cream
    hooks and small red lozenges outlined in cream, touching the figures, as the weavers fill every space."""
    # Ref: pua kumbu fields are dense: the main figures are surrounded by small hooks, spirals and lozenges that
    # fill the ground, all outlined in cream, and the tied-and-dyed edges are slightly stepped and blurred along
    # the weft (Cornell eMuseum pua kumbu; WovenSouls guide to Iban motifs; Penn Museum 'Ibanic textile weaving').
    from shapely import affinity

    rng = np.random.default_rng(motif * 31 + repeats)
    shape, lines = pua_motif(motif)
    ch = h / repeats
    outs, fills, inner, fillers, figs = [], [], [], [], []
    # every figure is the same shape at the same size, moved (and mirrored): drawn once, then placed
    cw0 = w / 2 if motif in (1, 4) else w
    if motif in (1, 4):  # a crocodile keeps its proportions, centred in its cell
        k = min(cw0, ch)
        kz = min(ch, 1.25 * k)
        dx, dz, sx_, sz_ = (cw0 - k) / 2, (ch - kz) / 2, k, kz
    else:
        dx, dz, sx_, sz_ = 0.0, 0.0, cw0, ch
    g = _affine(shape, 0.0, 0.0, sx_, sz_)
    li = _affine(lines, 0.0, 0.0, sx_, sz_)
    ow = 0.006 + 0.004 * min(cw0, ch)
    ring = g.boundary.buffer(ow / 2, quad_segs=2).intersection(g.buffer(ow / 2))
    # the ikat bleed: the figure's outer outline stepped along the weft rows, a little uneven
    big = max(getattr(g, "geoms", [g]), key=lambda q: q.area)
    ext = big.exterior
    P = np.asarray(shapely.segmentize(ext, 0.012).coords)[:-1]
    xq = P[:, 0] + 0.0025 * (rng.random(len(P)) - 0.5)
    zq = np.round(P[:, 1] / 0.005) * 0.005  # the weft rows the dye steps along
    stairs = np.column_stack([np.repeat(xq, 2), np.roll(np.repeat(zq, 2), -1)])
    jag = shapely.make_valid(Polygon(stairs)).buffer(0)
    bleed = jag.symmetric_difference(big).intersection(big.buffer(0.006, quad_segs=2))
    # hooks sprouting from the outline into the ground
    spurs = []
    gb = g.buffer(0.002)
    shapely.prepare(gb)
    shapely.prepare(g)
    for d in np.arange(0.03, ext.length, 0.07):
        p0 = np.asarray(ext.interpolate(d).coords[0])
        p1 = np.asarray(ext.interpolate(d + 0.005).coords[0])
        tng = (p1 - p0) / max(1e-9, np.linalg.norm(p1 - p0))
        nrm = np.array([tng[1], -tng[0]])
        if g.contains(Point(p0 + nrm * 0.01)):
            nrm = -nrm
        tip = p0 + nrm * 0.032
        sense = 1.0 if int(d / 0.07) % 2 else -1.0
        hook = _ribbon(np.vstack([[p0], _spiral(tip[0] + 0.012 * nrm[0], tip[1] + 0.012 * nrm[1], 0.012, 0.9,
                                               math.atan2(-nrm[1], -nrm[0]), sense, r1=0.004)]), 0.006, res=2)
        if not hook.difference(Point(p0).buffer(0.01)).intersects(gb):
            spurs.append(hook)
    one = {"out": shapely.unary_union([ring, bleed] + spurs), "fill": g.buffer(-ow / 2), "lines": li,
           "fig": shapely.unary_union([g] + spurs)}
    for r in range(repeats):
        z = z0 + r * ch
        cells = [(x0, False), (x0 + w / 2, True)] if motif in (1, 4) else [(x0, False)]
        for cx, mirror in cells:
            def put(q):
                if mirror:
                    q = affinity.scale(q, -1.0, 1.0, origin=(sx_ / 2, 0.0))
                return affinity.translate(q, cx + dx, z + dz)

            outs.append(put(one["out"]))
            fills.append(put(one["fill"]))
            inner.append(put(one["lines"]))
            figs.append(put(one["fig"]))
    # the ground packed with interlocking cream hooks and small red lozenges outlined in cream
    fx0, fz0, fx1, fz1 = x0 + 0.01, z0 + 0.01, x0 + w - 0.01, z0 + h - 0.01
    taken = shapely.unary_union(figs).buffer(0.004, quad_segs=2)
    shapely.prepare(taken)
    c = min(0.09, max(0.05, min(w, ch) / 7))
    lozf = []

    def unit_at(xx, zz, c, kind, sense, a0):
        if kind:  # a hook: a stem curling into a spiral
            return _ribbon(np.vstack([[(xx - 0.38 * c * math.cos(a0), zz - 0.38 * c * math.sin(a0))],
                                      _spiral(xx, zz, 0.36 * c, 1.05, a0, sense, r1=0.13 * c, n=11)]), 0.13 * c,
                           res=2), None
        # a red lozenge with a cream outline and a hook at each end
        loz = Polygon([(xx - 0.45 * c, zz), (xx, zz + 0.33 * c), (xx + 0.45 * c, zz), (xx, zz - 0.33 * c)])
        core = loz.buffer(-0.08 * c, join_style=2)
        return loz.difference(core).union(
            _ribbon(_spiral(xx - 0.45 * c, zz + 0.13 * c, 0.11 * c, 0.9, -math.pi / 2, sense, n=8), 0.09 * c,
                    res=1)).union(
            _ribbon(_spiral(xx + 0.45 * c, zz - 0.13 * c, 0.11 * c, 0.9, math.pi / 2, sense, n=8), 0.09 * c,
                    res=1)), core

    drawn = {}
    for j2, zz in enumerate(np.arange(z0 + 0.45 * c, z0 + h, 0.76 * c)):
        for i2, xx in enumerate(np.arange(x0 + (0.5 if j2 % 2 else 1.0) * c, x0 + w, 0.96 * c)):
            sense = 1.0 if (i2 + j2) % 2 else -1.0
            turn = (i2 * 3 + j2 * 5) % 8
            kind = 1 if (i2 + 2 * j2) % 5 in (0, 2) else 0
            for size in (c, 0.6 * c, 0.4 * c):  # where a whole one does not fit against a figure, a smaller one
                key = (kind, sense, turn, size)
                if key not in drawn:
                    drawn[key] = unit_at(0.0, 0.0, size, kind, sense, turn * math.pi / 4)
                unit, fill = (q if q is None else affinity.translate(q, xx, zz) for q in drawn[key])
                b = unit.bounds
                if b[0] >= fx0 and b[1] >= fz0 and b[2] <= fx1 and b[3] <= fz1 and not taken.intersects(unit):
                    fillers.append(unit)
                    if fill is not None:
                        lozf.append(fill)
                    break
    fills += lozf
    return (shapely.unary_union(outs), shapely.unary_union(fills), shapely.unary_union(inner),
            shapely.unary_union(fillers) if fillers else Polygon())


# =========================================================================== the backstrap loom
def _backstrap_loom(m, v):
    """A pua backstrap loom on the ruai floor: the warp tied to a post at a warp beam and running down to the
    weaver's lap at the breast beam (two sticks clamping the cloth), with the empty strap behind; the part-woven
    cloth with its ikat motif, then the beater sword in the open shed, the heddle rod with a string loop round
    every other thread, the bamboo shed stick and two lease sticks; a weft stick on the cloth."""
    # Ref: Iban/Borneo backstrap loom parts: breast beam (rakup) on the backstrap, warp beam (tendai), lease rods
    # (lidi), heddle (benang karap), shed stick (karap), beater (belia, a sword-shaped piece of wood), shuttle
    # (ripang) (National Museums Scotland weaving tools 809687; Horniman backstrap looms).
    Lw, w, wov, dens = v["warp"], v["width"], v["woven"], v["density"]
    zb, zw = 0.38, 0.62

    def zl(y):
        return zb + (zw - zb) * y / Lw

    nw = max(2, int(round(dens * w / 0.1)))
    rw = 0.0012
    xs = np.linspace(-w / 2 + rw, w / 2 - rw, nw)
    yf = 0.06 + wov * 0.7 * Lw  # the fell: where the weaving has got to
    rem = Lw - yf
    yb, yh, ys = yf + min(0.1, 0.12 * rem), yf + 0.35 * rem, yf + 0.55 * rem
    yl1, yl2 = yf + 0.75 * rem, yf + 0.82 * rem
    for i, x in enumerate(xs):  # the warp threads: two sets, opened into a shed by the shed stick and heddle
        s = 1.0 if i % 2 == 0 else -1.0
        ys_ = [0.0, yf, yb, yh, ys, yl1, yl2, Lw]
        dz = [0.022, 0.0, 0.022 * s, 0.018 * s, 0.03 * s, 0.01 * s, -0.01 * s, 0.026]
        path = np.column_stack([np.full(8, x), ys_, [zl(y) + d for y, d in zip(ys_, dz)]])
        if yf < 0.02 + 1e-9:
            path = path[[0, 2, 3, 4, 5, 6, 7]]
        m.add(PUA, *_sweep(path, rw, 4), piece="warps")
    if wov > 0.0:  # the cloth woven so far, and its ikat motif
        nu, nv = 24, 20
        yy = np.linspace(0.03, yf, nu)
        xx = np.linspace(-0.49 * w, 0.49 * w, nv)
        P = np.empty((nu, nv, 3))
        P[..., 0] = xx[None, :]
        P[..., 1] = yy[:, None]
        P[..., 2] = zl(yy)[:, None] + 0.0015 * np.sin(xx[None, :] * 60.0)
        m.add(PUA, *_sheet(P, 0.003), piece="cloth")
        et = np.array([0.0, Lw, zw - zb]) / math.hypot(Lw, zw - zb)
        clen = (yf - 0.06) * math.hypot(Lw, zw - zb) / Lw
        if clen > 0.08:
            rows = max(1, int(round(clen / (0.45 * w))))
            outs, fills, inner, _fill = _pua_field(0.84 * w, clen, 1, rows, -0.42 * w, 0.04)
            for colour, g, piece in ((sw.MOTIF_WHITE, outs, "cloth motif"), (sw.MOTIF_RED, fills, "cloth fill")):
                _flat(m, colour, g, X, et, 0.0016, 0.0028, origin=(0.0, 0.0, zb), piece=piece)
        # the weft stick lying on the cloth
        c = np.array([0.0, 0.5 * yf, zl(0.5 * yf) + 0.012])
        m.add(sw.BAMBOO, *_rod(c - (0.3 * w, 0, 0), c + (0.3 * w, 0, 0), 0.006, 8), piece="shuttle")
        m.add(sw.MOTIF_WHITE, *ds._ellipsoid(c[0], c[1], c[2], 0.12 * w, 0.012, 0.012, 12, 6), piece="weft")
    else:
        c = np.array([0.0, -0.08, 0.008])
        m.add(sw.BAMBOO, *_rod(c - (0.3 * w, 0, 0), c + (0.3 * w, 0, 0), 0.006, 8), piece="shuttle")
    # the breast beam: two sticks clamping the cloth's end, the strap tied to their ends
    for dz in (0.024, -0.02):
        m.add(sw.BELIAN, *_rod((-w / 2 - 0.12, 0.02, zb + dz), (w / 2 + 0.12, 0.02, zb + dz), 0.018, 12),
              piece="breast beam")
    th = np.linspace(0.0, math.pi, 24)
    path = np.column_stack([(w / 2 + 0.1) * np.cos(th), -0.42 * np.sin(th), np.full(24, zb - 0.02)])
    rings = []
    for i, p in enumerate(path):
        d = path[min(i + 1, 23)] - path[max(i - 1, 0)]
        nh = np.array([d[1], -d[0], 0.0]) / np.linalg.norm(d[:2])
        rings.append([p + nh * a + Z * b for a, b in ((-0.006, -0.05), (0.006, -0.05), (0.006, 0.05),
                                                       (-0.006, 0.05))])
    m.add(sw.BARK, *_loft(rings), piece="backstrap")
    for sx in (-1, 1):
        m.add(sw.RATTAN, *_sweep([(sx * (w / 2 + 0.1), 0.0, zb - 0.02), (sx * (w / 2 + 0.1), 0.02, zb + 0.002)],
                                 0.005, 6), piece="ties")
        _lash(m, (sx * (w / 2 + 0.1), 0.02, zb + 0.002), X, 0.03, 2, w=0.004, piece="ties")
    # the beater sword standing on edge in the shed
    # Ref: the beater (belia) is a long flat sword of hardwood, thick along its back and bevelled to a beating edge,
    # pointed at one end and cut to a round grip at the other (National Museums Scotland weaving tools).
    zc = zl(yb)
    xs_b = np.concatenate([[-w / 2 - 0.16], np.linspace(-w / 2 - 0.1, w / 2 + 0.06, 9), [w / 2 + 0.1]])
    hs = np.concatenate([[0.012], np.full(9, 1.0), [0.75]])  # pointed at the far end, narrowing to the grip
    hs[1] = 0.7
    rings = []
    for x, f in zip(xs_b, hs):
        hh, t2 = 0.034 * f, 0.008 * max(f, 0.3)
        sec = [(0.0, -hh), (t2, -hh + 0.012 * f), (t2, hh - 0.016 * f), (0.0, hh), (-t2, hh - 0.016 * f),
               (-t2, -hh + 0.012 * f)]  # bevelled to the beating edge below and the back above
        rings.append([(x, yb + a2, zc + b2) for a2, b2 in sec])
    m.add(sw.BELIAN, *_loft(rings), piece="beater sword")
    m.add(sw.BELIAN, *_turned([(0.0, 0.0), (0.016, 0.0), (0.018, 0.012), (0.014, 0.03), (0.015, 0.11), (0.017, 0.13),
                               (0.0, 0.135)], (w / 2 + 0.095, yb, zc), X, n=14), piece="beater sword")
    # the heddle rod above the shed with a string loop down to every other thread
    zr = zl(yh) + 0.07
    m.add(sw.BAMBOO, *_rod((-w / 2 - 0.06, yh, zr), (w / 2 + 0.06, yh, zr), 0.009, 10), piece="heddle rod")
    for x in xs[1::2]:
        m.add(sw.MOTIF_WHITE, *_sweep([(x, yh, zr), (x, yh, zl(yh) - 0.026)], 0.0008, 4), piece="heddle loops")
    # the shed stick (a bamboo) and the two lease sticks
    _bamboo(m, (-w / 2 - 0.08, ys, zl(ys)), (w / 2 + 0.08, ys, zl(ys)), 0.022, "shed stick", "shed stick", 0.3)
    for y, s in ((yl1, 1.0), (yl2, -1.0)):
        m.add(sw.TIMBER_LIGHT, *_rod((-w / 2 - 0.05, y, zl(y) + 0.004 * s), (w / 2 + 0.05, y, zl(y) + 0.004 * s), 0.007, 8),
              piece="lease sticks")
    # the warp beam, tied to the post with two cords and a lashing
    m.add(sw.BELIAN, *_rod((-w / 2 - 0.14, Lw, zw), (w / 2 + 0.14, Lw, zw), 0.024, 12), piece="warp beam")
    post = np.array([0.0, Lw + 0.28, 0.0])
    m.add(sw.BELIAN, *_turned([(0.0, 0.0), (0.075, 0.0), (0.07, 1.3), (0.0, 1.3)], post, n=18), piece="post")
    for sx in (-1, 1):
        m.add(sw.RATTAN, *_sweep([(sx * (w / 2 + 0.1), Lw, zw), post + (0.0, -0.075, zw + 0.06)], 0.005, 6),
              piece="ties")
    _lash(m, post + (0, 0, zw + 0.06), Z, 0.072, 4, w=0.006, piece="ties")


# =========================================================================== the pua kumbu hanging
def _pua_kumbu_hanging(m, v):
    """A pua kumbu hung on the wall from a bamboo pole on two pegs: the ikat cloth sagging with the pole, its
    ground deep red-brown, its motif field (crocodiles in facing pairs, a tree of life, vine scrolls or flying
    crocodiles) in raised cream outlines filled with red and drawn inside with fine lines, cream-and-black
    side borders with shoot teeth, end bands, and a twisted fringe along the bottom."""
    # Ref: pua kumbu motifs: baya (crocodile) often in facing pairs (baya belanggar), ranyai (tree of life),
    # scrolls; borders of light and dark triangles; colours rust-red, brown, black and cream (Cornell eMuseum pua
    # kumbu with crocodile pattern; ikat.us Pusaka collection; WovenSouls guide to Iban motifs).
    w, ln, motif, reps, sag = v["width"], v["length"], int(round(v["motif"])), int(round(v["repeats"])), v["sag"]
    fl = 0.085  # the fringe's length
    zp = 0.012 + ln + sag + fl  # the pole's middle line: the fringe's ends touch z = 0 at the middle
    rp, yp = 0.022, -0.065

    def drop(x):
        return -sag * np.maximum(0.0, 1.0 - (2.0 * np.asarray(x) / w) ** 2)

    def fold(x, z):
        return 0.003 * np.sin(np.asarray(x) * 17.0 + 0.5) * np.clip((zp - np.asarray(z)) / ln, 0.0, 1.0)

    # the pole, its node rings and the two pegs it rests on
    xs = np.linspace(-w / 2 - 0.14, w / 2 + 0.14, 41)
    m.add(sw.BAMBOO, *_sweep(np.column_stack([xs, np.full(41, yp), zp + drop(xs)]), rp, 16), piece="pole")
    for x in np.arange(-w / 2 - 0.05, w / 2 + 0.1, 0.36):
        c = np.array([x, yp, zp + float(drop(x))])
        m.add(sw.BAMBOO, *_sweep([c - (0.008, 0, 0), c + (0.008, 0, 0)], rp * 1.12, 16), piece="nodes")
    for sx in (-1, 1):
        x = sx * (w / 2 + 0.07)
        m.add(sw.BELIAN, *_rod((x, 0.0, zp - rp - 0.012), (x, yp - 0.04, zp - rp - 0.012), 0.012, 12), piece="pegs")
        m.add(sw.BELIAN, *_turned([(0.0, 0.0), (0.02, 0.0), (0.02, 0.012), (0.0, 0.016)],
                                  (x, yp - 0.04, zp - rp - 0.012), -Y, 12), piece="pegs")
    # the cloth: a thin sheet hanging from just under the pole
    top = zp - 0.012
    nx, nz = 36, 40
    gx = np.linspace(-w / 2, w / 2, nx)
    gz = np.linspace(top - ln, top, nz)
    P = np.empty((nz, nx, 3))
    P[..., 0] = gx[None, :]
    P[..., 2] = gz[:, None] + drop(gx)[None, :]
    P[..., 1] = yp + 0.008 + fold(P[..., 0], P[..., 2])
    m.add(PUA, *_sheet(P, 0.004), piece="cloth")
    yf = yp + 0.008 - 0.002  # the cloth's front face

    def warped(colour, geom, d0, d1, piece, tol=TOL):
        """*geom* (drawn flat on the cloth) raised d0..d1 off its front and hung with it (sag and folds)."""
        geom = shapely.make_valid(geom.simplify(tol)).buffer(0)
        for poly in _polygons(geom, 1e-8):
            V, F = ds.front_profile(shapely.segmentize(poly, 0.05), -d1, -d0)
            x, z = V[:, 0], V[:, 2]
            V = np.column_stack([x, V[:, 1] + yf + fold(x, z), z + drop(x)])
            m.add(colour, V, F, piece=piece)

    # the borders: cream lines and black shoot teeth down each side, end bands across
    bw = 0.09 * w
    z0, z1 = top - ln, top
    lines, teeth = [], []
    for sx in (-1, 1):
        xo = sx * w / 2
        xi = xo - sx * bw
        for f in (0.12, 0.88):
            xl = xo - sx * f * bw
            lines.append(box(min(xl, xl - sx * 0.012), z0 + 0.04, max(xl, xl - sx * 0.012), z1 - 0.04))
        n = max(4, int((z1 - z0 - 0.1) / (0.7 * bw)))
        for i in range(n):
            zz = z0 + 0.05 + (i + 0.5) * (z1 - z0 - 0.1) / n
            hh = 0.4 * (z1 - z0 - 0.1) / n
            a, b = xo - sx * 0.2 * bw, xi + sx * 0.2 * bw
            teeth.append(Polygon([(a, zz - hh), (a, zz + hh), (b, zz)]))
    for zz in (z0 + 0.05, z1 - 0.06):
        lines.append(box(-w / 2 + 0.01, zz, w / 2 - 0.01, zz + 0.012))
        lines.append(box(-w / 2 + bw, zz + 0.03 if zz < 0.5 * (z0 + z1) else zz - 0.03,
                         w / 2 - bw, (zz + 0.042) if zz < 0.5 * (z0 + z1) else zz - 0.018))
    warped(sw.MOTIF_WHITE, shapely.unary_union(lines), 0.0, 0.0022, "borders")
    warped(sw.MOTIF_BLACK, shapely.unary_union(teeth), 0.0, 0.002, "border teeth")
    outs, fills, inner, fillers = _pua_field(w - 2 * bw - 0.04, (z1 - z0) - 0.22, motif, reps, -w / 2 + bw + 0.02,
                                    z0 + 0.11)
    warped(sw.MOTIF_RED, fills, 0.0, 0.0015, "motif fill")
    warped(sw.MOTIF_WHITE, outs, 0.0, 0.0028, "outlines", tol=0.0011)
    warped(sw.MOTIF_BLACK, inner, 0.0015, 0.0026, "motif lines")
    if not fillers.is_empty:
        warped(sw.MOTIF_WHITE, fillers, 0.0, 0.0024, "fillers", tol=0.0015)
    # the twisted fringe along the bottom, and the tabs round the pole
    for x in np.arange(-w / 2 + 0.01, w / 2 - 0.005, 0.02):
        zb = z0 + float(drop(x))
        yy = yp + 0.008 + float(fold(x, z0))
        path = [(x, yy, zb + 0.01), (x + 0.003, yy, zb - 0.04), (x - 0.002, yy, zb - fl)]
        m.add(PUA, *_sweep(path, 0.0028, 5), piece="fringe")
    for x in np.arange(-w / 2 + 0.06, w / 2 - 0.03, 0.15):
        c = np.array([x, yp, zp + float(drop(x))])
        m.add(PUA, *_torus(c, X, rp + 0.007, 0.004, 14, 5), piece="hanging loops")


# =========================================================================== the tikai mat
_HOOK_TILE = 24  # cells in one repeat of the hooked diamond pattern


def _hook_tile():
    """The hooked diamond (kait) in one 24-cell repeat, centred on (0, 0): a diamond outline with a dot in it and a
    hook off each of its sides, a stem running out towards the repeat's corner and curling into a square-ish
    spiral, the four hooks round each corner turning the same way like a pinwheel."""
    dia = Polygon([(11, 0), (0, 11), (-11, 0), (0, -11)]).difference(Polygon([(8, 0), (0, 8), (-8, 0), (0, -8)]))
    parts = [dia, Polygon([(2.6, 0), (0, 2.6), (-2.6, 0), (0, -2.6)])]
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        d = np.array([sx, sy]) / math.sqrt(2)
        side = np.array([sx, sy]) * 4.75  # the middle of the diamond's side
        c = side + d * 6.2
        a0 = math.atan2(-d[1], -d[0])
        stem = [side + d * 1.5, c - d * 3.0]
        curl = _spiral(c[0], c[1], 3.0, 1.15, a0, 1.0, r1=1.2, n=30)
        parts.append(_ribbon(np.vstack([stem, curl]), 1.35, res=2))
    return shapely.unary_union(parts)


def tikai_pattern(pattern: int, i, j, ni: int, nj: int):
    """Where a tikai's black strips show (True) in a field of ni x nj cells: 1 nested diamonds, 2 zigzag bands,
    3 hooked diamonds (kait: diamonds with spiral hooks between them), 4 plain."""
    i, j = np.asarray(i), np.asarray(j)
    di, dj = np.abs(i - (ni - 1) / 2), np.abs(j - (nj - 1) / 2)
    if pattern == 1:
        return ((di + dj) // 4) % 3 == 0
    if pattern == 2:
        return ((j + np.abs((i % 24) - 12)) // 4) % 3 == 0
    if pattern == 3:
        T = _HOOK_TILE
        ti = (i - (ni - 1) / 2 + T / 2) % T - T / 2
        tj = (j - (nj - 1) / 2 + T / 2) % T - T / 2
        return shapely.contains_xy(_hook_tile(), ti.ravel(), tj.ravel()).reshape(np.shape(ti))
    return np.zeros(np.broadcast(i, j).shape, bool)


def _floats(centres, dirs, c: float, z0, th: float):
    """(V, F): plaited floats, each a strip running over two cells: 2*c long along its direction *dirs* (n, 2),
    a little under c wide, lying from z0 (one per float) and *th* thick, its ends dipping where it goes under."""
    n = len(centres)
    d = np.asarray(dirs, float)
    p = np.column_stack([-d[:, 1], d[:, 0]])
    hl, hw = c - 0.0015, c / 2 - 0.0012
    along = np.array([-hl, 0.0, hl])
    lift = np.array([0.35, 1.0, 0.35]) * th  # the float's middle stands proud, its ends dip under the next strip
    V = np.empty((n, 3, 4, 3))
    for a in range(3):
        for k, (sw_, top) in enumerate(((-1, 0), (1, 0), (1, 1), (-1, 1))):
            xy = centres + d * along[a] + p * (sw_ * hw)
            V[:, a, k, :2] = xy
            V[:, a, k, 2] = z0 + top * lift[a]
    q = np.arange(4)
    r = (q + 1) % 4
    F = []
    for a in range(2):
        F += [np.column_stack([a * 4 + q, a * 4 + r, (a + 1) * 4 + r]),
              np.column_stack([a * 4 + q, (a + 1) * 4 + r, (a + 1) * 4 + q])]
    F += [np.array([[0, 2, 1], [0, 3, 2]]), np.array([[8, 9, 10], [8, 10, 11]])]
    F = np.vstack(F)
    VV = V.reshape(n, 12, 3)
    t = VV[0][F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return VV.reshape(-1, 3), (F[None] + 12 * np.arange(n)[:, None, None]).reshape(-1, 3)


def _tikai_mat(m, v):
    """A tikai: a floor mat plaited of rattan (or bemban) strips on the bias in 2/2 twill, natural and black: the
    strips run at 45 degrees both ways, each passing over two and under two, so the twill's diagonal steps show;
    the pattern (nested diamonds, zigzags or hooked diamonds) and two border stripes are where black floats show.
    The mat lies a little unevenly on the floor, its edges folded into a bound hem; optionally one end rolled up."""
    # Ref: Sarawak mats are plaited diagonally (on the bias) in basic 2/2 twill, designs made by varying it, with
    # black-dyed and natural strips; bemban the standard mat material, strips 5-10 mm; the edges folded back and
    # bound (Dayak Daily 'Plaiting basic necessities'; Cambridge MAA sitting mat 'basic 2/2 twill ... black and
    # natural lines, checks, meanders'; Sarawak Museum basketry; Sellato, Basketry of Borneo).
    L, W, pat, rl = v["length"], v["width"], int(round(v["pattern"])), min(v["rolled"], v["length"] - 0.3)
    t = 0.004  # the core sheet (the strips' under layer)
    th = 0.0022  # a float's rise
    xe = L / 2 - rl  # where the flat part ends (the roll starts)

    def h(x, y):
        return 0.0015 * np.sin(x * 2.3 + 0.4) * np.sin(y * 1.7 + 1.1) + 0.0015

    nx, ny = max(8, int((xe + L / 2) / 0.05)), max(8, int(W / 0.05))
    gx, gy = np.linspace(-L / 2, xe, nx), np.linspace(-W / 2, W / 2, ny)
    P = np.empty((ny, nx, 3))
    P[..., 0], P[..., 1] = gx[None, :], gy[:, None]
    P[..., 2] = t / 2 + h(P[..., 0], P[..., 1])
    m.add(sw.BARK, *_sheet(P, t), piece="mat")  # dark between the strips
    # the floats: cells of a grid turned 45 degrees; a float covers two cells along its strip
    area = (xe + L / 2) * W
    nfl = min(12000, int(5000 * area / 4.32))
    c = max(0.012, math.sqrt(area / (2 * nfl)))
    s2 = math.sqrt(0.5)
    hem = 0.016
    x0, x1, y0, y1 = -L / 2 + hem * 0.6, xe - (hem * 0.6 if rl < 0.01 else 0.004), -W / 2 + hem * 0.6, W / 2 - hem * 0.6
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    us, vs = (corners[:, 0] + corners[:, 1]) * s2, (corners[:, 0] - corners[:, 1]) * s2
    I = np.arange(math.floor(us.min() / c) - 1, math.ceil(us.max() / c) + 1)
    J = np.arange(math.floor(vs.min() / c) - 1, math.ceil(vs.max() / c) + 1)
    I, J = np.meshgrid(I, J, indexing="ij")
    k4 = (I + J) % 4
    cen, dirs = [], []
    for start, du, dv, dv_ in ((0, 1.0, 0.5, (s2, s2)), (2, 0.5, 1.0, (s2, -s2))):  # a strips along u, b along v
        sel = k4 == start
        u = (I[sel] + du) * c
        vv = (J[sel] + dv) * c
        cen.append(np.column_stack([(u + vv) * s2, (u - vv) * s2]))
        dirs.append(np.tile(dv_, (len(u), 1)))
    cen, dirs = np.vstack(cen), np.vstack(dirs)
    ins = (cen[:, 0] > x0 + 0.7 * c) & (cen[:, 0] < x1 - 0.7 * c) & (cen[:, 1] > y0 + 0.7 * c) & \
          (cen[:, 1] < y1 - 0.7 * c)
    cen, dirs = cen[ins], dirs[ins]
    # which floats are black: the pattern in the field, two stripes round it
    edge = 0.09
    fx0, fx1, fy0, fy1 = -L / 2 + edge, xe - (edge if rl < 0.01 else 0.02), -W / 2 + edge, W / 2 - edge
    ni, nj = max(1, int((fx1 - fx0) // c)), max(1, int((fy1 - fy0) // c))
    ci = np.floor((cen[:, 0] - fx0) / c).astype(int)
    cj = np.floor((cen[:, 1] - fy0) / c).astype(int)
    infield = (ci >= 0) & (ci < ni) & (cj >= 0) & (cj < nj)
    black = np.zeros(len(cen), bool)
    if pat != 4:
        black[infield] = tikai_pattern(pat, ci[infield], cj[infield], ni, nj)
    dedge = np.minimum.reduce([cen[:, 0] + L / 2, (xe - cen[:, 0]) if rl < 0.01 else np.full(len(cen), 9.0),
                               cen[:, 1] + W / 2, W / 2 - cen[:, 1]])
    stripe = ((dedge > 0.03) & (dedge < 0.03 + 1.2 * c)) | ((dedge > 0.05 + 1.2 * c) & (dedge < 0.05 + 2.4 * c))
    z0 = t + h(cen[:, 0], cen[:, 1]) - 0.0004
    for mask, colour, piece in ((~black & ~stripe, sw.RATTAN, "strips"), (black & ~stripe, sw.MOTIF_BLACK, "pattern"),
                                (stripe, sw.MOTIF_BLACK, "border")):
        if mask.any():
            m.add(colour, *_floats(cen[mask], dirs[mask], c, z0[mask], th), piece=piece)
    # the hem: the strips' ends folded back over the edge in a band, bound by a rattan rod at the very edge
    rb = 0.0045
    ends = [((-L / 2, -W / 2), (xe, -W / 2), (0.0, 1.0)), ((xe, W / 2), (-L / 2, W / 2), (0.0, -1.0)),
            ((-L / 2, W / 2), (-L / 2, -W / 2), (1.0, 0.0)), ((xe, -W / 2), (xe, W / 2), (-1.0, 0.0))]
    for k, (a, b, inw) in enumerate(ends):
        if rl >= 0.01 and k == 3:
            continue
        a, b, inw = np.array(a), np.array(b), np.array(inw)
        d = (b - a) / np.linalg.norm(b - a)
        pa, pb = a + inw * hem / 2 + d * 0.004, b + inw * hem / 2 - d * 0.004
        zc = t + 0.003 + 0.0035
        m.add(sw.RATTAN, *_bar((pa[0], pa[1], zc), (pb[0], pb[1], zc), hem, 0.007, 0.002, seg=0.5), piece="hem")
        ea, eb = a + inw * rb, b + inw * rb
        m.add(sw.RATTAN, *_rod((ea[0], ea[1], rb + 0.0005), (eb[0], eb[1], rb + 0.0005), rb, 8),
              piece="edge binding")
        for q in np.arange(0.03, np.linalg.norm(b - a) - 0.02, 0.06):  # the binding's stitches over the hem
            sp = a + d * q
            P = np.array([[*(sp - inw * 0.001), 0.0005], [*(sp - inw * 0.002), rb + 0.004],
                          [*(sp + inw * (hem - 0.002) + d * 0.008), zc + 0.0045],
                          [*(sp + inw * (hem - 0.002) + d * 0.008), zc - 0.004]])
            m.add(sw.RATTAN, *_loop(P, 0.0012, 4), piece="hem stitches")
    if rl >= 0.01:  # the rolled end: the mat wound into a spiral
        pitch = t + 0.0045
        r_min = 0.02
        R = math.sqrt(r_min ** 2 + rl * pitch / math.pi)
        turns = (R - r_min) / pitch
        n = max(24, int(48 * turns))
        a = np.linspace(0.0, 2 * math.pi * turns, n)
        r = R - t / 2 - pitch * a / (2 * math.pi)
        path = np.column_stack([xe + r * np.cos(-math.pi / 2 + a), R + r * np.sin(-math.pi / 2 + a)])
        path = np.vstack([[(xe - 0.01, t / 2 + 0.0)], path])
        roll = LineString(path).buffer(t / 2 + 0.001, quad_segs=2, cap_style=2)
        _front(m, sw.RATTAN, roll, -W / 2, W / 2, piece="roll", tol=1e-4)


DESIGNS = (
    ds.Design("iban_sadau_loft", KIND, "Sadau loft", "ground",
              "A sadau: the Iban loft over the bilik reaching out over the ruai, on posts, beams and joists with a "
              "split bamboo floor, rice bins on it and a notched pole ladder (tangga) up.",
              (_P("length", "Length", 5.0, 3.0, 8.0), _P("depth", "Depth", 8.0, 4.0, 12.0),
               _P("height", "Height", 2.4, 2.0, 3.2), _P("overhang", "Over the ruai", 2.5, 0.0, 5.0),
               _P("ladder", "Ladder (0 pole, 1 rungs)", 0, 0, 1, 1, "", 0))),
    ds.Design("iban_split_bamboo_floor", KIND, "Split bamboo floor", "ground",
              "A lantai: split and flattened bamboo culms (pelupuh) side by side over round joists, tied with "
              "rattan at every crossing, or a floor of round poles for a tanju or a sadau.",
              (_P("length", "Length", 5.0, 1.0, 30.0), _P("width", "Width", 4.0, 1.0, 12.0),
               _P("strip", "Strip width", 0.12, 0.06, 0.2, 0.01), _P("spacing", "Joist spacing", 0.6, 0.3, 1.0, 0.05),
               _P("poles", "Floor (0 split, 1 poles)", 0, 0, 1, 1, "", 0))),
    ds.Design("iban_stilt_frame", KIND, "Stilt frame", "ground",
              "The raised frame under an Iban longhouse: rows of belian posts (tiang), notched beams (rasuk) across "
              "each bay line and joists along the house.",
              (_P("height", "Height", 3.0, 1.5, 6.0), _P("bays", "Bays", 4, 1, 40, 1, "", 0),
               _P("bay", "Bay length", 5.0, 3.0, 8.0), _P("depth", "Depth", 15.0, 8.0, 22.0, 0.5),
               _P("post", "Post thickness", 0.2, 0.12, 0.35, 0.01),
               _P("braces", "Braces", 1, 0, 1, 1, "", 0))),
    ds.Design("iban_tibang_rice_bin", KIND, "Tibang bark rice bin", "ground",
              "A tibang: the Iban bark rice bin, a bark sheet rolled round and sewn up its seam with rattan, hooped "
              "with rattan on a low timber base, full of padi.",
              (_P("diameter", "Diameter", 1.2, 0.6, 2.0), _P("height", "Height", 1.2, 0.6, 1.8),
               _P("hoops", "Hoops", 3, 2, 6, 1, "", 0), _P("lid", "Lid", 0, 0, 1, 1, "", 0))),
    ds.Design("iban_gong_set", KIND, "Gong ensemble", "ground",
              "An Iban gong ensemble: the engkerumong, a row of small bossed gongs on cords in a carved trough, "
              "and big tawak gongs hung in a timber frame.",
              (_P("small", "Small gongs", 6, 3, 10, 1, "", 0), _P("big_d", "Big gong size", 0.6, 0.4, 0.9, 0.05),
               _P("big", "Big gongs", 1, 0, 3, 1, "", 0), _P("rack", "Rack length", 1.5, 1.0, 2.5))),
    ds.Design("iban_pengkalan_landing", KIND, "Log raft river landing", "ground",
              "A pengkalan: a floating raft of big logs lashed with rattan and decked with planks, with a small "
              "bath hut and a plank walkway up the river bank.",
              (_P("length", "Raft length", 8.0, 2.0, 14.0, 0.5), _P("width", "Raft width", 3.0, 1.5, 6.0),
               _P("bank", "Bank height", 3.0, 0.0, 8.0), _P("walkway", "Walkway length", 4.0, 1.0, 10.0),
               _P("hut", "Bath hut", 1, 0, 1, 1, "", 0))),
    ds.Design("iban_longhouse_gable_front", KIND, "Gable with motifs", "facade",
              "The gable end of a modern Iban longhouse: carved and painted bargeboards with Iban scrolls on any "
              "pitch, a painted infill with a vent and a kenyalang hornbill on the apex.",
              (_P("width", "Gable width", 12.0, 6.0, 20.0, 0.5), _P("pitch", "Pitch", 35, 20, 50, 0.5, "deg", 1),
               _P("board", "Board depth", 0.4, 0.2, 0.6, 0.05), _P("hornbill", "Hornbill", 1, 0, 1, 1, "", 0))),
    ds.Design("iban_backstrap_loom", KIND, "Backstrap loom", "ground",
              "An Iban backstrap loom for weaving a pua: the warp tied to a post, the breast beam and strap at the "
              "weaver's lap, shed stick, heddle, beater sword and the cloth woven so far.",
              (_P("warp", "Warp length", 2.4, 1.2, 3.5), _P("width", "Width", 1.0, 0.5, 1.4),
               _P("woven", "Woven share", 0.4, 0.0, 1.0, 0.05), _P("density", "Threads per 10 cm", 6, 2, 12, 1, "", 0))),
    ds.Design("iban_pua_kumbu_hanging", KIND, "Pua kumbu hanging", "facade",
              "A pua kumbu: an Iban ikat cloth hung on the wall from a bamboo pole, with crocodile, tree of life, "
              "vine scroll or flying crocodile motifs, borders and a fringe.",
              (_P("width", "Width", 1.2, 0.6, 2.0), _P("length", "Length", 2.2, 1.0, 3.0),
               _P("motif", "Motif (1-4)", 1, 1, 4, 1, "", 0), _P("repeats", "Motif rows", 2, 1, 6, 1, "", 0),
               _P("sag", "Sag", 0.05, 0.0, 0.2, 0.01))),
    ds.Design("iban_tikai_mat", KIND, "Tikai rattan floor mat", "ground",
              "A tikai: an Iban floor mat plaited of rattan strips in black and natural, with diamond, zigzag or "
              "hook patterns, a plain border and one end rolled up if you like.",
              (_P("length", "Length", 2.4, 1.0, 4.0), _P("width", "Width", 1.8, 0.8, 3.0),
               _P("pattern", "Pattern (1-4)", 1, 1, 4, 1, "", 0), _P("rolled", "Rolled up", 0.0, 0.0, 1.5))),
)
BUILDERS: dict = {"iban_sadau_loft": _sadau_loft, "iban_split_bamboo_floor": _split_bamboo_floor,
                  "iban_stilt_frame": _stilt_frame, "iban_tibang_rice_bin": _tibang_rice_bin,
                  "iban_gong_set": _gong_set, "iban_pengkalan_landing": _pengkalan_landing,
                  "iban_longhouse_gable_front": _gable_front, "iban_backstrap_loom": _backstrap_loom,
                  "iban_pua_kumbu_hanging": _pua_kumbu_hanging, "iban_tikai_mat": _tikai_mat}

sw.register(DESIGNS, BUILDERS, words=WORDS)
