"""Longhouse pieces, part 6 of the Sarawak kinds (design_sarawak.py): Nabang / kawang ridge cutting, Perupun stone
mound, Kelabit open longhouse with hearth row, Highland salt-boiling hut, Wet padi field with bunds and channels,
Stone jar urn-dolmen, Kayu pengudip tree-of-life mural, Belawing ceremonial hornbill pole, Twin-aso roof finial,
Carved chief's apartment door.

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front (into the wall for the door), z up, from the piece's bottom (front-bottom) middle. Every post, plank, slat,
shingle, stone and lashing is its own closed piece; small irregularities come from fixed seeds, so a piece is the
same every time it is built."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from . import design_church as dc
from . import design_sarawak as sw
from . import designs as ds
from .solid import _polygons

_P = ds.Param
KIND = "Longhouse"

# colours of our own (each gets a word below, so its part is named for what it is)
WATER = (104, 142, 150)  # muddy padi and spring water
ZINC = (168, 172, 172)  # corrugated zinc roof sheets
CLAY = (150, 104, 74)  # fired clay of hearths
ASH = (96, 92, 88)  # ash and soot in a hearth
EMBER = (226, 96, 40)  # glowing embers
SALT = (236, 234, 226)
GRASS = (104, 140, 66)
MOSS = (84, 110, 56)
WORDS = {WATER: "water", ZINC: "zinc", CLAY: "clay", ASH: "ash", EMBER: "embers", SALT: "salt", GRASS: "grass",
         MOSS: "moss"}


# =========================================================================== shared helpers
class _Acc:
    """Pieces gathered like designs._Mesh, but joined only once at the end (flush): these pieces are made of
    thousands of small pieces, and _Mesh counts its points again on every add."""

    def __init__(self):
        self.groups = {}

    def add(self, colour, V, F, piece: str | None = None):
        vs, fs = self.groups.setdefault((tuple(colour), piece), ([], []))
        vs.append(np.asarray(V, float))
        fs.append(np.asarray(F, np.int64))

    def flush(self, m):
        for (colour, piece), (vs, fs) in self.groups.items():
            offs = np.cumsum([0] + [len(v) for v in vs[:-1]])
            m.add(colour, np.vstack(vs), np.vstack([f + o for f, o in zip(fs, offs)]), piece=piece)


def _built(fn):
    """A builder drawing into an _Acc, handed on to the design's mesh at the end."""
    def builder(m, v):
        acc = _Acc()
        fn(acc, v)
        acc.flush(m)

    builder.__doc__ = fn.__doc__
    return builder


def _cross3(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


_BOX_F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7],
                   [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
_UNIT = np.array([[(i & 1) * 2 - 1, ((i >> 1) & 1) * 2 - 1, ((i >> 2) & 1) * 2 - 1] for i in range(8)], float)


def _box(x0, y0, z0, x1, y1, z1):
    """(V, F): an upright box (fast: no triangulation), closed and facing outwards."""
    xa, xb = sorted((x0, x1))
    ya, yb = sorted((y0, y1))
    za, zb = sorted((z0, z1))
    V = np.array([[(xa, xb)[i & 1], (ya, yb)[(i >> 1) & 1], (za, zb)[(i >> 2) & 1]] for i in range(8)], float)
    return V, _BOX_F.copy()


def _frame_of(d):
    """A turning (3 x 3, columns a, b, d) whose third axis is along *d*; a and b level-ish (a x b = d)."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    a = np.array([d[1], -d[0], 0.0])  # d x Z
    na = math.hypot(d[0], d[1])
    a = a / na if na > 1e-9 else np.array([1.0, 0.0, 0.0])
    return np.column_stack([a, _cross3(d, a), d])


def _obox(c, R, hx, hy, hz):
    """(V, F): a box centred at *c*, its sides along the columns of the turning *R*, half sizes hx, hy, hz."""
    V = np.asarray(c, float) + (_UNIT * (hx, hy, hz)) @ np.asarray(R, float).T
    return V, _BOX_F.copy()


def _stick(p0, p1, w, t=None, up=None):
    """(V, F): a squared timber from p0 to p1, *w* wide and *t* deep (*t* along *up* when given)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    d /= L
    if up is None:
        R = _frame_of(d)
        a, b = R[:, 0], R[:, 1]
    else:
        b = np.asarray(up, float) - np.dot(up, d) * d
        b /= np.linalg.norm(b)
        a = _cross3(b, d)
    R = np.column_stack([a, b, d])
    return _obox((p0 + p1) / 2, R, w / 2, (w if t is None else t) / 2, L / 2)


def _bar(p0, p1, w, t=None, up=None, seg=1.2):
    """(V, F): like _stick, but cut into lengths of about *seg* (rings of points along it), so a long timber is drawn
    in the right order against what lies over it in the Designs panel's flat pictures."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    k = max(1, int(math.ceil(L / seg)))
    V0, _ = _stick(p0, p1, w, t, up)  # corners: index i & 4 says which end
    lo, hi = V0[[0, 1, 3, 2]], V0[[4, 5, 7, 6]]  # each end's four corners, round the same way
    t = np.linspace(0.0, 1.0, k + 1)[:, None, None]
    V = (lo[None] + (hi - lo)[None] * t).reshape(-1, 3)
    return V, _bar_faces(k)


_BAR_F: dict = {}


def _bar_faces(k: int) -> np.ndarray:
    """The faces of a _bar of *k* lengths (rings of four corners counter-clockwise about its length)."""
    if k not in _BAR_F:
        F = []
        for j in range(k):
            a, b = 4 * j, 4 * (j + 1)
            for q in range(4):
                q1 = (q + 1) % 4
                F += [(a + q, a + q1, b + q1), (a + q, b + q1, b + q)]
        F += [(0, 2, 1), (0, 3, 2), (4 * k, 4 * k + 1, 4 * k + 2), (4 * k, 4 * k + 2, 4 * k + 3)]
        _BAR_F[k] = np.asarray(F, np.int64)
    return _BAR_F[k].copy()


def _xbar(x0, y0, z0, x1, y1, z1, seg=1.2):
    """A long upright-sided timber between two corners, cut into lengths along its longest side (see _bar)."""
    lo, hi = np.array([x0, y0, z0], float), np.array([x1, y1, z1], float)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    size = hi - lo
    ax = int(np.argmax(size))
    c = (lo + hi) / 2
    p0, p1 = c.copy(), c.copy()
    p0[ax], p1[ax] = lo[ax], hi[ax]
    other = [i for i in range(3) if i != ax]
    upv = np.zeros(3)
    upv[other[1]] = 1.0
    # _stick's width runs along up x direction, its depth along up
    w = size[other[0]]
    return _bar(p0, p1, w, size[other[1]], up=upv, seg=seg)


_ROUND: dict = {}


def _round_of(n: int):
    """(cos, sin, faces) of an n-sided round piece (ds.frustum's layout: two rings, then the two end middles)."""
    if n not in _ROUND:
        V, F = ds.frustum(1.0, 1.0, 0.0, 1.0, n)
        _ROUND[n] = (V[:n, 0].copy(), V[:n, 1].copy(), F)
    return _ROUND[n]


def _cyl(p0, p1, r0, r1=None, n=16):
    """(V, F): a round member from p0 (radius r0) to p1 (radius r1), closed."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    r1 = r0 if r1 is None else r1
    c, s_, F = _round_of(n)
    V = np.empty((2 * n + 2, 3))
    V[:n, 0], V[:n, 1], V[:n, 2] = r0 * c, r0 * s_, 0.0
    V[n:2 * n, 0], V[n:2 * n, 1], V[n:2 * n, 2] = r1 * c, r1 * s_, L
    V[2 * n] = (0.0, 0.0, 0.0)
    V[2 * n + 1] = (0.0, 0.0, L)
    return p0 + V @ _frame_of(d).T, F.copy()


def _lathe_at(profile, p0, d, n=16):
    """sw.lathe(*profile*) stood at p0 with its axis along *d*."""
    V, F = sw.lathe(profile, n)
    return np.asarray(p0, float) + V @ _frame_of(d).T, F


def _rock(c, rx, ry, rz, rng, n_lon=8, n_lat=5, rough=0.22, yaw=None):
    """(V, F): a rough stone round *c*: an ellipsoid with each point pushed in or out a little (star-shaped round
    its middle, so still closed and facing outwards), turned about the upright."""
    V, F = ds._ellipsoid(0.0, 0.0, 0.0, rx, ry, rz, n_lon, n_lat)
    V = V * (1.0 + rough * (rng.random(len(V)) - 0.5))[:, None]
    a = rng.random() * 2 * math.pi if yaw is None else yaw
    V, F = ds._turned((V, F), a)
    return V + np.asarray(c, float), F


def _compact(V, F):
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def _field(xs, ys, top, bot, mask):
    """(V, F): the closed solid over the grid cells *mask* (nx-1, ny-1) between heights *bot* and *top* (nx, ny)
    at the grid's points (a piece of ground, a skin of grass over it). *xs*, *ys*: the grid's lines, or (nx, ny)
    arrays of its points for a bent grid."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if xs.ndim == 2:  # a bent grid: the points themselves (x growing with the first index, y with the second)
        X, Y = xs, ys
        nx, ny = X.shape
    else:
        nx, ny = len(xs), len(ys)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.vstack([np.column_stack([X.ravel(), Y.ravel(), np.asarray(top, float).ravel()]),
                   np.column_stack([X.ravel(), Y.ravel(), np.asarray(bot, float).ravel()])])
    N = nx * ny
    ii, jj = np.nonzero(mask)
    a, b, c, d = ii * ny + jj, (ii + 1) * ny + jj, (ii + 1) * ny + jj + 1, ii * ny + jj + 1
    F = [np.column_stack([a, b, c]), np.column_stack([a, c, d]),
         np.column_stack([a + N, c + N, b + N]), np.column_stack([a + N, d + N, c + N])]
    M = np.zeros((nx + 1, ny + 1), bool)
    M[1:-1, 1:-1] = mask
    for (di, dj), (p, q) in (((0, -1), (a, b)), ((1, 0), (b, c)), ((0, 1), (c, d)), ((-1, 0), (d, a))):
        open_ = ~M[ii + 1 + di, jj + 1 + dj]  # no cell across this edge: a side wall
        p, q = p[open_], q[open_]
        F += [np.column_stack([q, p, p + N]), np.column_stack([q, p + N, q + N])]
    return _compact(V, np.vstack(F))


def _sheet(m, colour, geom, origin, es, et, n0, n1, piece):
    """Every polygon of *geom* (drawn in the plane of es, et) given depth from n0 to n1 along es x et, at *origin*."""
    geom = shapely.make_valid(geom.simplify(dc.TOL)).buffer(0)
    for poly in _polygons(geom, 1e-7):
        V, F = ds.extrude(poly, es, et, n0, n1)
        m.add(colour, V + np.asarray(origin, float), F, piece=piece)


def _culm(p0, p1, r, every=0.38, n=12, taper=0.94):
    """(V, F): a bamboo culm from p0 to p1 as one closed piece: slightly tapering, a swollen node ring every
    *every* metres (the ring's lip and the groove above it)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    k = int(L / every)
    prof = [(0.0, 0.0), (r, 0.0)]
    for i in range(1, k + 1):
        t = i * L / (k + 1)
        rr = r * (1.0 - (1.0 - taper) * t / L)
        h = 0.2 * r
        prof += [(rr, t - h), (rr * 1.1, t - 0.3 * h), (rr * 1.1, t + 0.3 * h), (rr * 0.98, t + h)]
    prof += [(r * taper, L), (0.0, L)]
    return _lathe_at(prof, p0, p1 - p0, n)


def _bamboo(m, p0, p1, r, piece="bamboo", n=12, every=0.38, colour=sw.BAMBOO):
    """A bamboo pole from p0 to p1: its culm with a swollen node ring every *every* metres."""
    m.add(colour, *_culm(p0, p1, r, every, n), piece=piece)


def _lashing(m, p, d, r, turns=3, piece="lashings", n=12):
    """Rattan lashing round a member *r* in radius at *p* (axis *d*): *turns* rounded bands side by side."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    w = 0.012 + 0.08 * r  # a strip's width
    for k in range(turns):
        c = np.asarray(p, float) + d * (k - (turns - 1) / 2) * w * 1.05
        prof = [(r * 1.01, -w / 2), (r * 1.01 + 0.45 * w, -w / 3), (r * 1.01 + 0.45 * w, w / 3), (r * 1.01, w / 2)]
        m.add(sw.RATTAN, *_lathe_at(prof, c, d, n), piece=piece)


def _shift_all(m, d):
    """Move everything drawn so far by *d*."""
    for vs, _f in m.groups.values():
        for i, v in enumerate(vs):
            vs[i] = v + np.asarray(d, float)


def _turn_all(m, angle):
    """Turn everything drawn so far *angle* about the upright through the origin."""
    c, s_ = math.cos(angle), math.sin(angle)
    for vs, _f in m.groups.values():
        for i, v in enumerate(vs):
            vs[i] = np.column_stack([c * v[:, 0] - s_ * v[:, 1], s_ * v[:, 0] + c * v[:, 1], v[:, 2]])


def _tree(m, x, y, z, h, rng):
    """A hill-forest tree: a leaning trunk flaring into plank buttresses at its foot, five or six branches forking
    up and out from its upper third, each ending in a layered crown of leaf clusters (shaded under, sunlit on top),
    and a cluster on the leader."""
    lean = (rng.random() - 0.5) * 0.08 * h
    zs = np.linspace(0.0, 0.72 * h, 7)
    rt = 0.045 * h

    def axis(t):  # the trunk's middle at height t over its foot
        return np.array([x + lean * (t / h), y, z - 0.05 + t])

    m.add(sw.BARK, *ds._tube([tuple(axis(t)) for t in zs], [rt * (1.0 - 0.5 * t / h) for t in zs], 14),
          piece="trunks")
    for k in range(4):  # plank buttresses: thin fins running out from the trunk's foot
        a = 2 * math.pi * (k + 0.3 * rng.random()) / 4
        d = np.array([math.cos(a), math.sin(a)])
        reach, high = (2.2 + 0.8 * rng.random()) * rt, (2.5 + 1.0 * rng.random()) * rt
        fin = Polygon([(0.0, -0.05), (reach, -0.05), (0.35 * reach, 0.25 * high), (0.0, high)])
        V, F = ds.extrude(fin, np.array([d[0], d[1], 0.0]), np.array([0.0, 0.0, 1.0]), -0.22 * rt, 0.22 * rt)
        m.add(sw.BARK, V + axis(0.0) + (0.0, 0.0, 0.05), F, piece="buttress roots")
    nb = 5 + int(rng.random() < 0.5)
    top = axis(0.72 * h)
    tips = [top + np.array([0.0, 0.0, 0.14 * h])]
    for k in range(nb):  # branches forking up and out, each ending in a crown cluster
        a = 2 * math.pi * (k + 0.4 * rng.random()) / nb
        z0 = 0.5 * h + 0.2 * h * k / nb
        p0 = axis(z0)
        out = (0.22 + 0.1 * rng.random()) * h
        p1 = p0 + np.array([out * math.cos(a), out * math.sin(a), (0.2 + 0.12 * rng.random()) * h])
        m.add(sw.BARK, *_cyl(p0, p1, 0.4 * rt, 0.15 * rt, 8), piece="branches")
        tips.append(p1)
    for k, c in enumerate(tips):  # each crown: a shaded underlayer, a mass of clusters, sunlit tops
        d = (0.2 + 0.05 * rng.random()) * h
        m.add(ds.LEAF_DARK, *ds._ellipsoid(c[0], c[1], c[2] - 0.15 * d, 1.1 * d, 1.1 * d, 0.32 * d, 12, 6),
              piece="shaded leaves")
        for q in range(3):
            a = 2 * math.pi * (q + rng.random() * 0.5) / 3
            m.add(ds.LEAF, *ds._ellipsoid(c[0] + 0.55 * d * math.cos(a), c[1] + 0.55 * d * math.sin(a),
                                          c[2] + 0.12 * d * rng.random(), 0.62 * d, 0.58 * d, 0.38 * d, 10, 6),
                  piece="crowns")
        m.add(ds.LEAF_LIGHT, *ds._ellipsoid(c[0], c[1], c[2] + 0.28 * d, 0.6 * d, 0.6 * d, 0.3 * d, 10, 6),
              piece="sunlit leaves")


def _fit(m, axis, lo, hi):
    """Stretch everything along *axis* so it runs exactly from *lo* to *hi* (irregular stones' ends)."""
    allv = np.vstack([v for vs, _f in m.groups.values() for v in vs])
    a, b = allv[:, axis].min(), allv[:, axis].max()
    k = (hi - lo) / (b - a)
    for vs, _f in m.groups.values():
        for v in vs:
            v[:, axis] = lo + (v[:, axis] - a) * k


def _tuft(m, x, y, z, h, rng, colour=GRASS, piece="grass tufts", blades=5):
    """A tuft of grass: thin three-sided blades leaning out from (x, y, z)."""
    for k in range(blades):
        a = 2 * math.pi * (k + rng.random() * 0.6) / blades
        lean = 0.25 + 0.35 * rng.random()
        hh = h * (0.7 + 0.5 * rng.random())
        top = (x + lean * hh * math.cos(a), y + lean * hh * math.sin(a), z + hh)
        m.add(colour, *_cyl((x, y, z - 0.01), top, 0.012 + 0.04 * h, 0.002, 3), piece=piece)


def _fern(m, x, y, z, size, rng, piece="ferns", fronds=7):
    """A fern clump: fronds arching out and down from a tight crown, each a midrib of six lengths with a pair of
    leaflets (pinnae) off every length, long near the frond's base and shortening to its tip, each pinna tapering
    and angled forward along the frond."""
    for k in range(fronds):
        a = 2 * math.pi * (k + 0.4 * rng.random()) / fronds
        L = size * (0.7 + 0.5 * rng.random())
        c, s = math.cos(a), math.sin(a)
        pts = [np.array([x, y, z])]
        for i in range(1, 7):  # rises, then arches over
            t = i / 6
            pts.append(np.array([x + c * L * t, y + s * L * t, z + L * (0.75 * t - 0.65 * t * t)]))
        for i in range(6):
            w = 0.05 * size * (1.0 - 0.12 * i)
            m.add(ds.LEAF_DARK, *_stick(pts[i], pts[i + 1], w, 0.006, up=(0.0, 0.0, 1.0)), piece="fern stems")
            if i == 0:
                continue
            mid = (pts[i] + pts[i + 1]) / 2
            along = (pts[i + 1] - pts[i]) / np.linalg.norm(pts[i + 1] - pts[i])
            for side in (-1.0, 1.0):  # a tapering pinna each side, swept forward
                ln = 0.2 * size * (1.0 - 0.13 * i)
                tip = mid + np.array([-s * side, c * side, 0.0]) * ln + along * 0.45 * ln + (0.0, 0.0, -0.1 * ln)
                V, F = _stick(mid, tip, 0.06 * size * (1.0 - 0.1 * i), 0.004, up=(0.0, 0.0, 1.0))
                V[4:] = tip + (V[4:] - tip) * 0.25  # narrowing to its point
                m.add(ds.LEAF, V, F, piece=piece)


# =========================================================================== the nabang ridge cutting
# Ref: kawang / nabang are Kelabit feast monuments cut into the land, not built of stone: a trench across a ridge
# crest, seen against the skyline, made for a big irau (funeral feast) of an elite family; cuttings recorded by
# Harrisson and by Janowski round Bario and Pa' Dalih are 1-8 m wide at the top and up to 5 m deep, the sides
# grassed over at 30-60 degrees, a footpath along the ridge running through (Journal of Borneo-Kalimantan; Borneo
# Languages "Marking the landscape" recordings; Sarawak Museum Kelabit megalith pages).
CUT_GRASS = (78, 104, 52)  # the short dark turf grown over a cutting's faces
CUT_STEEP = math.radians(72.0)  # the steepest the upper faces of a deep narrow cutting stand
WORDS[CUT_GRASS] = "short grass"


def cut_section(W: float, depth: float, slope: float) -> list:
    """(y, z) up one side of a cutting from the middle of its floor (0, 0) to its lip (W / 2, depth): its faces rise
    at *slope* (degrees) from the floor. When a face at that slope would not reach the lip, the lower part of the
    face keeps the slope and its upper part stands steeper (up to CUT_STEEP; steeper only if even that is too
    shallow), as a deep cut through a narrow crest is dug: so the floor's width, and the whole section, still
    follow the slope."""
    a = depth / math.tan(math.radians(slope))  # the face's run at the slider's slope
    if W / 2 - a >= 0.15:
        return [(0.0, 0.0), (W / 2 - a, 0.0), (W / 2, depth)]
    b = depth / math.tan(CUT_STEEP)
    f = 0.5  # the share of the depth the lower face climbs
    hb = W / 2 - f * a - (1.0 - f) * b
    if hb < 0.15:
        hb = 0.15
        f = (W / 2 - hb - b) / max(a - b, 1e-9)
    f = max(1e-3, min(f, 0.5, (W / 2 - 0.05 - hb) / a))
    return [(0.0, 0.0), (hb, 0.0), (hb + f * a, f * depth), (W / 2, depth)]


def _ridge_ground(x, L, depth, M):
    """The ridge's height along its fall (x): a round crest at x = 0 falling *depth* at the cutting's ends (L), then
    on down the flanks to the model's ends (M beyond)."""
    g = min(4.0 * depth / L, 0.7)
    Hc = depth + g * M + 0.8
    u = np.abs(2.0 * np.asarray(x, float) / L)
    within = Hc - depth * u * u
    beyond = Hc - depth - g * (np.abs(x) - L / 2)
    return np.where(u <= 1.0, within, beyond), Hc


# Ref: a nabang is "a cutting through a ridge" seen from far off on the skyline (Janowski, Pa' Dalih; Harrisson's
# 1958 notes): its faces grass over in short dark turf with bare earth showing where it slumps; old cuttings are
# lined by the hill forest left standing on the ridge (buttressed dipterocarps and oaks of the Kelabit highlands).
def _nabang_ridge_cut(m, v):
    """A grassed trench (nabang) across a ridge crest: its floor level at the crest less *depth*, its faces rising
    at *slope* (a deep cutting through a narrow crest steepens near its lips, see cut_section), running *length*
    through the crest (front to back, y); the ridge falls away either side of it. Short dark turf with patches of
    bare earth on its faces, tufts of grass along its lips, ferns on the flanks, the buttressed hill forest left
    standing along the ridge and the ridge's footpath running through it."""
    W, depth, L = v["top_w"], v["depth"], v["length"]
    sec = np.asarray(cut_section(W, depth, v["slope"]))
    hb = float(sec[1, 0])  # half the floor's width
    M = max(3.0, 0.25 * L)
    Y = W / 2 + max(6.0, 1.5 * W)
    side = np.concatenate([np.linspace(sec[i, 0], sec[i + 1, 0], 6) for i in range(1, len(sec) - 1)])
    xs = np.unique(np.concatenate([np.linspace(-L / 2 - M, L / 2 + M, 73), [-L / 2, 0.0, L / 2, -0.35, 0.35]]))
    ys = np.unique(np.round(np.concatenate([np.linspace(-Y, Y, 41), side, -side, np.linspace(-hb, hb, 5)]), 9))
    rng = np.random.default_rng(61)
    G, Hc = _ridge_ground(xs, L, depth, M)
    u = np.clip(np.abs(2 * xs / L) - 1.0, 0.0, 1.0)  # beyond the cutting's ends the flanks are a little uneven
    G = G[:, None] + (u[:, None] * 0.08 * depth) * np.sin(ys[None, :] * 0.9 + 1.3)
    F = Hc - depth

    def trench(y):
        return F + np.interp(np.abs(y), sec[:, 0], sec[:, 1], right=1e9)

    T = trench(ys)
    S = np.minimum(G, T[None, :])
    cx, cy = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
    Gc, _ = _ridge_ground(cx, L, depth, M)
    cut = (Gc[:, None] > trench(cy)[None, :] + 0.02) & (np.abs(cx)[:, None] < L / 2)  # cells dug out
    floor = (np.abs(cx)[:, None] < L / 2) & (np.abs(cy)[None, :] < hb)
    faces = cut & ~floor
    cut = cut | floor
    bare = faces & (np.sin(3.1 * cx[:, None] + 1.7 * np.abs(cy)[None, :]) * np.cos(1.3 * cx[:, None]) > 0.45)
    every = np.ones_like(floor)
    m.add(ds.SOIL, *_field(xs, ys, S - 0.03, np.zeros_like(S), every), piece="soil")
    m.add(GRASS, *_field(xs, ys, S, S - 0.06, ~cut), piece="grass")
    m.add(CUT_GRASS, *_field(xs, ys, S, S - 0.06, faces & ~bare), piece="cut faces")
    m.add(ds.SOIL, *_field(xs, ys, S + 0.01, S - 0.06, bare), piece="bare earth")
    m.add(ds.SOIL, *_field(xs, ys, S + 0.03, S, floor), piece="trench floor")
    path = (np.abs(cx)[:, None] < 0.35) & np.ones((1, len(cy)), bool) & ~floor
    m.add(ds.SOIL, *_field(xs, ys, S + 0.025, S - 0.01, path), piece="path")

    def height(x, y):
        g, _ = _ridge_ground(np.array([x]), L, depth, M)
        return float(min(g[0], trench(np.array([y]))[0]))

    for _ in range(260):  # tufts: most along the cutting's lips and faces
        x = (rng.random() - 0.5) * (L + 2 * M) * 0.96
        y = (rng.random() - 0.5) * 2 * Y * 0.96 if rng.random() < 0.4 else \
            (1 if rng.random() < 0.5 else -1) * (hb + rng.random() * (W / 2 - hb + 0.8))
        if abs(x) < 0.4:
            continue
        _tuft(m, x, y, height(x, y), 0.25 + 0.2 * rng.random(), rng)
    for _ in range(12):  # ferns on the flanks beyond the cutting
        x = (1 if rng.random() < 0.5 else -1) * (L / 2 + rng.random() * M * 0.9)
        y = (rng.random() - 0.5) * 2 * Y * 0.9
        _fern(m, x, y, height(x, y), 0.6 + 0.4 * rng.random(), rng)
    for k in range(8):  # the forest left standing along the ridge either side of the cutting
        y = (1 if k % 2 else -1) * (W / 2 + 2.0 + (Y - W / 2 - 3.0) * rng.random())
        x = (rng.random() - 0.5) * (L + M)
        _tree(m, x, y, height(x, y), 5.0 + 4.0 * rng.random(), rng)
    _turn_all(m, math.pi / 2)  # the cutting runs away from the front, so its notch shows on the skyline


# =========================================================================== the perupun stone mound
# Ref: perupun are heaped stone mounds, seventeen recorded from Long Repun to Batu Patong (Lloyd-Smith 2012,
# Sarawak Museum Journal), some about 2,500 years old; 3-15 m across, 1-3.5 m high, of river and field stones
# 0.15-0.7 m, often with a low kerb of bigger stones round the foot; memorials and stores of an heirless elite's
# wealth (Janowski, Pa' Dalih; Archaeology "The Landscape of Memory").
MAX_STONES = 2600


def _mound_profile(Rc, Hc, flat, k=14):
    """(r, z) up the mound's core from its foot to its middle: a dome, flat on top over *flat* of its radius."""
    rf = flat * 0.42 * Rc
    pts = [(Rc, 0.0)]
    for i in range(1, k):
        t = i / k
        r = Rc - t * (Rc - rf)
        q = (r - rf) / (Rc - rf)
        pts.append((r, Hc * (1.0 - q ** 2.2) ** 0.8))
    pts.append((rf, Hc))
    return pts, rf


def _mound_plan(D, H, stone, flat):
    """(core profile, kerb stones [(x, y, z, size, yaw)]) of a mound *D* across and *H* high."""
    R = D / 2
    ks = 1.25 * stone
    Rc, Hc = R - 0.9 * ks, max(0.4 * H, H - 0.35 * stone)
    prof, _rf = _mound_profile(Rc, Hc, flat)
    nk = max(12, int(round(2 * math.pi * (R - 0.55 * ks) / (1.05 * ks))))
    kerb = [((R - 0.55 * ks) * math.cos(2 * math.pi * q / nk), (R - 0.55 * ks) * math.sin(2 * math.pi * q / nk),
             0.5 * ks, ks, 2 * math.pi * q / nk) for q in range(nk)]
    return prof, kerb


def mound_stones(D, H, stone, flat) -> list:
    """The stones heaped over a perupun's core: [(x, y, z, size, tilt, layer)], *tilt* how far (radians) a stone's
    flat face is tipped from level, *layer* 0 for the stones bedded on the core and 1 for those piled into the gaps
    between them. Scattered (from a fixed seed) rather than set in rows: each stone jostled along and round the
    mound, sizes from half to one and a half *stone*, tipped to lie on the slope and then a little every way.
    MAX_STONES at most (smaller stones then spread out)."""
    prof, _kerb = _mound_plan(D, H, stone, flat)
    Hc = prof[-1][1]
    P = np.array(prof + ([(0.0, Hc)] if prof[-1][0] > 1e-9 else []))
    seg = np.hypot(*np.diff(P, axis=0).T)
    s_all = np.concatenate([[0.0], np.cumsum(seg)])

    def at(s):  # (r, z, outward normal) on the core's profile *s* along it from the foot
        i = min(max(np.searchsorted(s_all, s, side="right") - 1, 0), len(seg) - 1)
        t = (s - s_all[i]) / max(seg[i], 1e-12)
        r, z = P[i] + t * (P[i + 1] - P[i])
        tang = (P[i + 1] - P[i]) / max(seg[i], 1e-12)
        nrm = np.array([-tang[1], tang[0]])
        if nrm[0] < 0 and nrm[1] < 0:
            nrm = -nrm
        if nrm[1] < 0:
            nrm = -nrm
        return r, z, nrm

    f = 1.0
    while True:
        rng = np.random.default_rng(620)
        gap = 0.78 * stone * f
        out = []
        for layer, (s0, lift) in enumerate(((0.45 * gap, 0.18), (0.95 * gap, 0.5))):
            for j, s in enumerate(np.arange(s0, s_all[-1] + 1e-9, gap)):
                n_ring = max(1, int(round(2 * math.pi * at(s)[0] / (0.85 * stone * f))))
                off = rng.random() * 2 * math.pi
                for q in range(n_ring):
                    if layer == 1 and rng.random() < 0.25:
                        continue  # the upper layer leaves some of the gaps open
                    sj = min(max(s + (rng.random() - 0.5) * 0.7 * gap, 0.2 * gap), s_all[-1])
                    r, z, nrm = at(sj)
                    size = stone * f * (0.5 + rng.random())
                    a = off + 2 * math.pi * (q + (rng.random() - 0.5) * 0.7 + 0.5 * layer) / n_ring
                    rr = r + lift * size * nrm[0]
                    zz = z + lift * size * nrm[1]
                    if rr < 0.3 * stone:
                        rr = 0.0
                    tilt = math.atan2(abs(nrm[0]), nrm[1]) + (rng.random() - 0.5) * 0.7
                    out.append((rr * math.cos(a), rr * math.sin(a), zz, size, tilt, layer))
        if len(out) <= MAX_STONES:
            return out
        f *= max(1.02, 1.01 * math.sqrt(len(out) / MAX_STONES))


def mound_stone_count(D, H, stone, flat) -> int:
    """How many stones lie over a perupun's core (MAX_STONES at most: smaller stones then spread out)."""
    return len(mound_stones(D, H, stone, flat))


def _tipped(VF, tilt, toward):
    """A piece turned *tilt* (radians) about the level line at right angles to the direction *toward* (radians):
    its top leans that way."""
    V, F = VF
    c, s_ = math.cos(tilt), math.sin(tilt)
    ux, uy = math.cos(toward), math.sin(toward)
    a = V[:, 0] * ux + V[:, 1] * uy  # along *toward*
    b = -V[:, 0] * uy + V[:, 1] * ux
    a2, z2 = c * a + s_ * V[:, 2], -s_ * a + c * V[:, 2]
    return np.column_stack([a2 * ux - b * uy, a2 * uy + b * ux, z2]), F


# Ref: Bario's perupun (Lloyd-Smith, Sarawak Museum Journal 2012; Janowski "Stones alive!"): river cobbles and
# field stones piled loose by the hundred into a rough dome, no rows or coursing, the gaps between them dark with
# soil and moss; a ring of bigger stones set upright round the foot.
def _perupun_stone_mound(m, v):
    """A jumbled heap of river and field stones over a dark earth-and-stone core: a first layer bedded on it, a
    second piled into its gaps, each stone tipped and turned its own way; a kerb of bigger upright stones round
    its foot, moss on the stones and ferns growing out between them; *diameter* across the kerb, *height* to the
    top stone, *flat* how wide its top is flattened."""
    D, H, stone, flat = v["diameter"], v["height"], v["stone"], v["flat"]
    prof, kerb = _mound_plan(D, H, stone, flat)
    stones = mound_stones(D, H, stone, flat)
    rng = np.random.default_rng(62)
    core = [(0.0, 0.0)] + prof + ([(0.0, prof[-1][1])] if prof[-1][0] > 1e-9 else [])
    m.add(ASH, *sw.lathe(core, 40), piece="mound")
    for x, y, z, sz, tilt, _layer in stones:
        rx, ry = sz / 2 * (0.75 + 0.45 * rng.random()), sz / 2 * (0.6 + 0.35 * rng.random())
        rz = sz * (0.22 + 0.16 * rng.random())
        V, F = _rock((0.0, 0.0, 0.0), rx, ry, rz, rng, 7, 5)
        V, F = _tipped((V, F), tilt, math.atan2(y, x) if x or y else rng.random() * 6.3)
        m.add(sw.GRANITE, V + (x, y, z), F, piece="stones")
        if rng.random() < 0.08:  # a patch of moss on its top
            m.add(MOSS, *_rock((x, y, z + 0.6 * rz), 0.6 * rx, 0.6 * ry, 0.1 * sz, rng, 6, 3, 0.1), piece="moss")
    for x, y, z, s_, a in kerb:
        m.add(sw.GRANITE, *_rock((x, y, z), 0.3 * s_, 0.55 * s_, 0.5 * s_, rng, 7, 4, 0.18, yaw=a), piece="kerb")
    R = D / 2
    for k in range(9):  # ferns between the stones on the lower slopes
        a = 2 * math.pi * (k + rng.random() * 0.5) / 9
        r = R * (0.62 + 0.12 * rng.random())
        z = float(np.interp(r, [p[0] for p in prof[::-1]], [p[1] for p in prof[::-1]]))
        _fern(m, r * math.cos(a), r * math.sin(a), z + 0.05, 0.45 + 0.25 * rng.random(), rng)
    _fit(m, 0, -R, R)  # the rough kerb stones' outer ends exactly on the diameter
    _fit(m, 1, -R, R)
    _fit(m, 2, 0.0, H)


# =========================================================================== the Kelabit open longhouse
# Ref: Bario Asal Lemba'a (Kelabit): all timber under a zinc roof, about 300 ft (90 m) long, 22-29 doors; no walls
# between families inside: along the front the dapur, where each family has its own square clay hearth with a
# drying rack and firewood above it, and the tawa', a wide gallery running the whole length for feasts (kelabit.net
# "Longhouse"; Lonely Planet Bario Asal; Wikipedia Kelabit); raised on stout belian stilts; roof hatches opened over
# the hearths for light and smoke; notched-log ladders up to the floor (Borneo Languages "Longhouses").
LH_WALL = 2.3  # m from the floor up to the wall plates
LH_PITCH = math.radians(28.0)
LH_EAVE, LH_END = 0.8, 0.6  # the roof's overhang over the long walls and the gable ends
# from the wall plates' foot up to the roof over the wall line: the tie beams (18 cm) under the rafters (10 cm deep
# square to the slope, 16 cm under the zinc with the purlins), so nothing of the frame pokes through the roof
LH_SEAT = 0.18 + 0.16 / math.cos(LH_PITCH) + 0.004


def roof_at_walls(stilt: float) -> float:
    """The height of a longhouse's roof (the underside of its zinc) over its long walls: the rafters sit on the
    tie beams' ends over the wall plates, so the roof clears every timber of the frame."""
    return stilt + 0.035 + LH_WALL + LH_SEAT


def floor_planks(L) -> int:
    """How many floor planks (each running across the house, about 25 cm wide) a longhouse *L* long has."""
    return max(4, int(round(L / 0.25)))


def rafter_count(L) -> int:
    """Rafters down each side of a longhouse *L* long (about 60 cm apart, one at each gable)."""
    return int(round((L + 2 * LH_END) / 0.6)) + 1


def _minus(a, b, cuts):
    """The pieces of [a, b] left when the (c0, c1) *cuts* are taken out."""
    out = [(a, b)]
    for c0, c1 in sorted(cuts):
        nxt = []
        for p, q in out:
            if c1 <= p or c0 >= q:
                nxt.append((p, q))
                continue
            if c0 > p:
                nxt.append((p, c0))
            if c1 < q:
                nxt.append((c1, q))
        out = nxt
    return [(p, q) for p, q in out if q - p > 0.02]


def _notched_log(m, foot, top, steps, colour=sw.BELIAN, piece="ladder", w=0.22):
    """A notched-log ladder from *foot* to *top* (points; it climbs in their vertical plane): a log with *steps*
    notches adzed into its upper face, the log rounded off by a narrower core standing proud at its sides."""
    foot, top = np.asarray(foot, float), np.asarray(top, float)
    h = w / 2
    u = (top - foot) / np.linalg.norm(top - foot)
    side = _cross3(u, (0.0, 0.0, 1.0))
    side /= np.linalg.norm(side)
    foot = foot + (0.0, 0.0, h * _cross3(side, u)[2])  # its foot's lower edge, not its middle, on the ground
    d = top - foot
    L = float(np.linalg.norm(d))
    u = d / L
    side = _cross3(u, (0.0, 0.0, 1.0))
    side /= np.linalg.norm(side)
    up = _cross3(side, u)
    pts = [(0.0, -h)]
    pts.append((L, -h))
    pts.append((L, h))
    for k in range(steps, 0, -1):  # down the top face: each notch a flat tread and a back cut
        uk = L * k / (steps + 1)
        pts += [(uk + 0.02, h), (uk, 0.15 * h), (uk - 0.13, h)]
    pts.append((0.0, h))
    prof = Polygon(pts).buffer(0)
    for poly, half in ((prof, 0.42 * w), (prof.buffer(-0.025, join_style=2), 0.62 * w)):
        for pp in _polygons(poly, 1e-8):
            V, F = ds.extrude(pp, u, up, -half, half)
            m.add(colour, V + foot, F, piece=piece)


def _rack(m, x, y, z, w, d, h, rng, tiers=(0.95, 1.55)):
    """A hearth's drying rack: four bamboo posts, rails and bamboo slats lashed on at each tier, split firewood
    piled on the top tier."""
    r = 0.03
    corners = [(x - w / 2, y - d / 2), (x + w / 2, y - d / 2), (x + w / 2, y + d / 2), (x - w / 2, y + d / 2)]
    for cx, cy in corners:
        _bamboo(m, (cx, cy, z), (cx, cy, z + h), r, piece="racks", n=7, every=0.5)
    for t in tiers:
        zt = z + t
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
            m.add(sw.BAMBOO, *_cyl((ax, ay, zt), (bx, by, zt), 0.022, 0.022, 6), piece="racks")
        for cx, cy in corners:
            _lashing(m, (cx, cy, zt), (0.0, 0.0, 1.0), r, turns=1, n=6)
        k = max(3, int(w / 0.15))
        for i in range(k):  # slats across, lying on the rails
            sx = x - w / 2 + (i + 0.5) * w / k
            m.add(sw.BAMBOO, *_cyl((sx, y - d / 2, zt + 0.035), (sx, y + d / 2, zt + 0.035), 0.014, 0.014, 5),
                  piece="racks")
    zt = z + tiers[-1] + 0.05
    for i in range(6):  # split firewood across the top tier
        yy = y - d / 2 + 0.12 + (d - 0.24) * (i % 3) / 2
        zz = zt + 0.04 + 0.07 * (i // 3)
        L = w * (0.85 + 0.2 * rng.random())
        m.add(sw.TIMBER_LIGHT, *_cyl((x - L / 2, yy, zz), (x + L / 2, yy + 0.03 * (rng.random() - 0.5), zz),
                                     0.035, 0.032, 7), piece="firewood")


def _kelabit_longhouse(m, v):
    """A Kelabit longhouse: a long timber house raised on belian stilts, open inside with no walls between the
    families; along the front gallery (dapur) a row of square clay hearths, one for each family, each with its
    hearth stones, a cooking pot, a bamboo drying rack and firewood, and a roof hatch above it propped open for
    light and smoke; behind them the wide gallery (tawa') with benches along its low back wall; a zinc gable roof
    on rafters and purlins; notched-log ladders up to a landing at each door. The floor (plank by plank) is
    *length* x *width*, *stilt* above the ground."""
    L, W, S, n = v["length"], v["width"], v["stilt"], int(v["families"])
    rng = np.random.default_rng(63)
    Sf = S + 0.035  # the floor's top
    zp = Sf + LH_WALL  # the wall plates
    zw = roof_at_walls(S)  # the roof over the wall lines
    zr = zw + (W / 2) * math.tan(LH_PITCH)  # the ridge
    nb = max(2, int(round(L / 2.7)))  # bays along the house
    rp = 0.12  # a stilt's radius
    xs = np.linspace(-L / 2 + rp, L / 2 - rp, nb + 1)
    ys = np.linspace(rp, W - rp, 5)
    # ---- stilts, footing stones, bearers, joists and the floor
    for x in xs:
        for y in ys:
            m.add(sw.BELIAN, *_cyl((x, y, 0.0), (x, y, S), rp, rp * 0.92, 14), piece="stilts")
            m.add(sw.GRANITE, *_rock((x, y, 0.04), 0.24, 0.22, 0.06, rng, 7, 3, 0.15), piece="footings")
        m.add(sw.BELIAN, *_xbar(x - 0.08, 0.0, S - 0.32, x + 0.08, W, S - 0.12), piece="bearers")
    nj = max(3, int(round(W / 0.6)))
    for j in range(nj + 1):
        y = 0.04 + j * (W - 0.08) / nj
        m.add(sw.BELIAN, *_xbar(-L / 2, y - 0.04, S - 0.12, L / 2, y + 0.04, S, seg=2.5), piece="joists")
    N = floor_planks(L)
    pw = L / N
    for i in range(N):
        x0 = -L / 2 + i * pw + (0.005 if i else 0.0)
        x1 = -L / 2 + (i + 1) * pw - (0.005 if i < N - 1 else 0.0)
        m.add(sw.TIMBER_LIGHT, *_box(x0, 0.0, S, x1, W, Sf - 0.004 * rng.random()), piece="floor")
    # ---- the frame above the floor: wall posts, king posts, tie beams, wall plates, ridge beam, purlins, rafters
    for x in xs:
        for y in (0.08, W - 0.08):
            m.add(sw.BELIAN, *_box(x - 0.07, y - 0.07, Sf, x + 0.07, y + 0.07, zp), piece="posts")
        m.add(sw.BELIAN, *_box(x - 0.08, W / 2 - 0.08, Sf, x + 0.08, W / 2 + 0.08, zr - 0.12), piece="posts")
        m.add(sw.BELIAN, *_xbar(x - 0.06, 0.0, zp, x + 0.06, W, zp + 0.18), piece="tie beams")
    for y in (0.08, W - 0.08):
        m.add(sw.BELIAN, *_xbar(-L / 2, y - 0.08, zp - 0.02, L / 2, y + 0.08, zp + 0.14), piece="wall plates")
    m.add(sw.BELIAN, *_xbar(-L / 2 - LH_END, W / 2 - 0.08, zr - 0.3, L / 2 + LH_END, W / 2 + 0.08, zr - 0.12),
          piece="ridge beam")
    t = math.tan(LH_PITCH)
    ze = zw - LH_EAVE * t  # the eaves
    nr = rafter_count(L)
    for side in (-1.0, 1.0):
        y_eave = W / 2 + side * (W / 2 + LH_EAVE)
        normal = np.array([0.0, side * math.sin(LH_PITCH), math.cos(LH_PITCH)])
        for i in range(nr):
            x = -L / 2 - LH_END + 0.04 + i * (L + 2 * LH_END - 0.08) / (nr - 1)
            a = np.array([x, y_eave, ze]) - 0.11 * normal
            b = np.array([x, W / 2, zr]) - 0.11 * normal
            m.add(sw.BELIAN, *_bar(a, b, 0.06, 0.1, up=normal, seg=1.6), piece="rafters")
        for k in range(5):
            f = (k + 0.3) / 5.3
            y = y_eave + (W / 2 - y_eave) * f
            z = ze + (zr - ze) * f
            c = np.array([0.0, y, z]) - 0.035 * normal
            m.add(sw.BELIAN, *_bar(c - (L / 2 + LH_END, 0, 0), c + (L / 2 + LH_END, 0, 0), 0.06, 0.05, up=normal),
                  piece="purlins")
        # zinc sheets, 76 cm wide with four ribs each, in rows overlapping down the slope
        Ls = (W / 2 + LH_EAVE) / math.cos(LH_PITCH)
        rows = max(1, math.ceil((Ls - 0.15) / 2.85))
        sl_len = (Ls + 0.15 * (rows - 1)) / rows
        down = np.array([0.0, side * math.cos(LH_PITCH), -math.sin(LH_PITCH)])  # down the slope
        top = np.array([0.0, W / 2, zr])
        ns = int(math.ceil((L + 2 * LH_END) / 0.76))
        sw_ = (L + 2 * LH_END) / ns
        R = np.column_stack([[1.0, 0.0, 0.0], down, normal]) if side > 0 else \
            np.column_stack([[-1.0, 0.0, 0.0], down, normal])
        rib = Polygon([(-0.022, 0.0), (0.022, 0.0), (0.0, 0.02)])
        for rrow in range(rows):
            s0 = rrow * (sl_len - 0.15)
            lift = 0.006 * rrow  # each row lies over the one above it
            for i in range(ns):
                x = -L / 2 - LH_END + (i + 0.5) * sw_
                c = top + down * (s0 + sl_len / 2) + normal * (0.003 + lift) + np.array([x, 0.0, 0.0])
                m.add(ZINC, *_bar(c - down * sl_len / 2, c + down * sl_len / 2, sw_ - 0.008, 0.006, up=normal,
                                  seg=1.0), piece="roof")
                for q in range(4):  # its ribs: pressed-up ridges of trapezoid section
                    cq = c + np.array([(q - 1.5) * sw_ / 4, 0.0, 0.0]) + normal * 0.002
                    V, F = ds.extrude(rib, R[:, 0], R[:, 2], -sl_len / 2, sl_len / 2)
                    m.add(ZINC, V + cq, F, piece="roof")
        # fascia board along the eave
        m.add(sw.TIMBER_LIGHT, *_bar((-L / 2 - LH_END, y_eave + side * 0.02, ze - 0.1),
                                     (L / 2 + LH_END, y_eave + side * 0.02, ze - 0.1), 0.03, 0.2,
                                     up=(0.0, 0.0, 1.0)), piece="fascia")
    for sgn in (-1.0, 1.0):  # the ridge cap: two bent strips meeting over the ridge
        a = np.array([-L / 2 - LH_END, W / 2 + sgn * 0.14, zr - 0.14 * t + 0.02])
        m.add(ZINC, *_bar(a, a + (L + 2 * LH_END, 0, 0), 0.02, 0.3,
                            up=(0.0, -sgn * math.cos(LH_PITCH), math.sin(LH_PITCH))), piece="ridge cap")
    for xg in (-L / 2 - LH_END, L / 2 + LH_END):  # barge boards up each gable
        for side in (-1.0, 1.0):
            a = (xg, W / 2 + side * (W / 2 + LH_EAVE), ze - 0.05)
            b = (xg, W / 2, zr + 0.02)
            m.add(sw.TIMBER_LIGHT, *_stick(a, b, 0.03, 0.22, up=(0.0, side * math.sin(LH_PITCH),
                                                                 math.cos(LH_PITCH))), piece="fascia")
    # ---- walls: weatherboards on the front and the gable ends; a low parapet along the back (the tawa')
    seg = L / n
    fam = [-L / 2 + (k + 0.5) * seg for k in range(n)]
    hw = min(2.4, 0.6 * seg)  # a wide window by each hearth, so the hearth row shows from outside
    doors = [0.0] if L < 30 else [-L / 4, L / 4]
    dw = min(0.9, 0.6 * seg)
    rows_h = 0.24
    nrow = int(LH_WALL / rows_h)
    for r in range(nrow):
        z0, z1 = Sf + r * rows_h + 0.005, Sf + (r + 1) * rows_h - 0.005
        cuts = [(x - 0.07, x + 0.07) for x in xs]
        if z1 > Sf + 0.85 and z0 < Sf + 1.95:
            cuts += [(x - hw / 2, x + hw / 2) for x in fam]  # a window by each hearth
        cuts += [(x - dw / 2, x + dw / 2) for x in doors]
        for a, b in _minus(-L / 2, L / 2, cuts):
            m.add(sw.TIMBER_LIGHT, *_box(a, -0.025 - 0.006 * (r % 2), z0, b, 0.005, z1), piece="walls")
    for x in fam:  # window sills, heads and a shutter propped open below each
        m.add(sw.BELIAN, *_box(x - hw / 2 - 0.05, -0.08, Sf + 0.80, x + hw / 2 + 0.05, 0.05, Sf + 0.86), piece="windows")
        m.add(sw.BELIAN, *_box(x - hw / 2 - 0.05, -0.06, Sf + 1.94, x + hw / 2 + 0.05, 0.05, Sf + 2.0), piece="windows")
        m.add(sw.BELIAN, *_box(x - 0.03, -0.05, Sf + 0.86, x + 0.03, 0.04, Sf + 1.94), piece="windows")  # mullion
        for sx in (-1.0, 1.0):  # two shutters, each propped open on a stick from its foot
            c = np.array([x + sx * hw / 4, -0.30, Sf + 2.08])
            m.add(sw.TIMBER_LIGHT, *_obox(c, np.column_stack([[1, 0, 0], [0, math.cos(1.1), math.sin(1.1)],
                                                              [0, -math.sin(1.1), math.cos(1.1)]]),
                                          hw / 4 - 0.02, 0.36, 0.015), piece="shutters")
            m.add(sw.BAMBOO, *_cyl((x + sx * hw / 4, -0.04, Sf + 1.96), (x + sx * hw / 4, -0.6, Sf + 2.2), 0.012,
                                   0.012, 6), piece="shutter props")
    for x in doors:  # door frames and the leaf standing open inside
        for sx in (-1, 1):
            m.add(sw.BELIAN, *_box(x + sx * dw / 2 - 0.05, -0.06, Sf, x + sx * dw / 2 + 0.05, 0.06, Sf + 2.0),
                  piece="door frames")
        m.add(sw.BELIAN, *_box(x - dw / 2 - 0.05, -0.06, Sf + 2.0, x + dw / 2 + 0.05, 0.06, Sf + 2.1),
              piece="door frames")
        m.add(sw.BELIAN, *_box(x - 0.04, 0.06 + 0.02, Sf + 0.02, x + 0.0, 0.06 + dw - 0.04, Sf + 1.95),
              piece="doors")
    for xg in (-L / 2, L / 2):  # gable ends: boards up to the roof line
        inward = 1.0 if xg < 0 else -1.0
        r = 0
        z = Sf
        while z < zr - 0.3:
            z0, z1 = z + 0.005, z + rows_h - 0.005
            half = min(W / 2, (zr - z1) / t - 0.02)
            if half > 0.1:
                m.add(sw.TIMBER_LIGHT, *_box(xg, W / 2 - half, z0, xg + inward * (0.025 + 0.006 * (r % 2)),
                                             W / 2 + half, z1), piece="walls")
            z += rows_h
            r += 1
    # back parapet of the tawa', its rail, balusters and benches inside
    m.add(sw.TIMBER_LIGHT, *_box(-L / 2, W - 0.03, Sf, L / 2, W, Sf + 0.55), piece="parapet")
    m.add(sw.BELIAN, *_box(-L / 2, W - 0.07, Sf + 0.88, L / 2, W + 0.01, Sf + 0.95), piece="verandah")
    nbal = int(L / 0.3)
    for i in range(nbal + 1):
        x = -L / 2 + 0.05 + i * (L - 0.1) / nbal
        m.add(sw.BELIAN, *_box(x - 0.02, W - 0.05, Sf + 0.55, x + 0.02, W - 0.01, Sf + 0.88), piece="verandah")
    for x0 in np.arange(-L / 2 + 0.3, L / 2 - 2.89, 3.2):  # (each bench 2.6 m, kept inside the house)
        m.add(sw.BELIAN, *_box(x0, W - 0.5, Sf + 0.38, x0 + 2.6, W - 0.1, Sf + 0.44), piece="benches")
        for xl in (x0 + 0.15, x0 + 2.45):
            m.add(sw.BELIAN, *_box(xl - 0.04, W - 0.45, Sf, xl + 0.04, W - 0.15, Sf + 0.38), piece="benches")
    # ---- a hearth for each family along the dapur, a rack and a roof hatch above it
    hs = min(1.2, 0.55 * seg)
    yh = 0.28 * W
    for k, x in enumerate(fam):
        e = 0.06
        for (a0, b0, a1, b1) in ((x - hs / 2, yh - hs / 2, x + hs / 2, yh - hs / 2 + e),
                                 (x - hs / 2, yh + hs / 2 - e, x + hs / 2, yh + hs / 2),
                                 (x - hs / 2, yh - hs / 2 + e, x - hs / 2 + e, yh + hs / 2 - e),
                                 (x + hs / 2 - e, yh - hs / 2 + e, x + hs / 2, yh + hs / 2 - e)):
            m.add(sw.BELIAN, *_box(a0, b0, Sf, a1, b1, Sf + 0.16), piece="hearth frames")
        m.add(CLAY, *_box(x - hs / 2 + e, yh - hs / 2 + e, Sf, x + hs / 2 - e, yh + hs / 2 - e, Sf + 0.13),
              piece="hearths")
        m.add(ASH, *_rock((x, yh, Sf + 0.13), 0.3 * hs, 0.28 * hs, 0.03, rng, 8, 3, 0.2), piece="ash")
        for q in range(3):  # three hearth stones, the pot on them
            a = 2 * math.pi * q / 3 + 0.3
            m.add(sw.GRANITE, *_rock((x + 0.14 * hs * math.cos(a), yh + 0.14 * hs * math.sin(a), Sf + 0.18),
                                     0.06, 0.05, 0.07, rng, 7, 4), piece="hearth stones")
            m.add(EMBER, *_rock((x + 0.07 * hs * math.cos(a + 1.0), yh + 0.07 * hs * math.sin(a + 1.0), Sf + 0.145),
                                0.035, 0.03, 0.02, rng, 6, 3), piece="embers")
        pr = min(0.16, 0.2 * hs)
        m.add(sw.CAST_IRON, *_lathe_at([(0.6 * pr, 0.0), (pr, 0.35 * pr), (pr, 0.9 * pr), (0.85 * pr, 1.1 * pr),
                                        (0.92 * pr, 1.18 * pr), (0.75 * pr, 1.18 * pr), (0.75 * pr, 0.4 * pr),
                                        (0.5 * pr, 0.12 * pr)], (x, yh, Sf + 0.245), (0, 0, 1), 12), piece="pots")
        _rack(m, x, yh, Sf + 0.16, hs, hs, 1.95, rng)
        m.add(sw.RATTAN, *_box(x - 0.45 * min(seg, 2.2) + 0.05, yh + hs / 2 + 0.2, Sf, x + 0.45 * min(seg, 2.2) - 0.05,
                               yh + hs / 2 + 1.1, Sf + 0.012), piece="mats")
        # the hatch: a panel of the roof over the hearth, hinged at its top and propped open
        normal = np.array([0.0, -math.sin(LH_PITCH), math.cos(LH_PITCH)])
        up_slope = np.array([0.0, math.cos(LH_PITCH), math.sin(LH_PITCH)])
        hl, hwid = 1.0, min(1.0, 0.7 * seg)
        f = (yh - (-LH_EAVE)) / (W / 2 + LH_EAVE)
        on_roof = np.array([x, yh, ze + (zr - ze) * f]) + normal * 0.03
        hinge = on_roof + up_slope * hl / 2
        op = math.radians(28.0)
        dirn = -up_slope * math.cos(op) + normal * math.sin(op)  # from the hinge down to the lifted lower edge
        nrm = _cross3((-1.0, 0.0, 0.0), dirn)  # out of the roof
        R = np.column_stack([[-1.0, 0.0, 0.0], dirn, nrm / np.linalg.norm(nrm)])
        m.add(ZINC, *_obox(hinge + dirn * hl / 2 + R[:, 2] * 0.02, R, hwid / 2, hl / 2, 0.012), piece="hatches")
        for sx in (-1, 1):
            m.add(sw.BELIAN, *_obox(on_roof + np.array([sx * (hwid / 2 + 0.03), 0, 0]),
                                    np.column_stack([[1, 0, 0], up_slope, normal]), 0.03, hl / 2, 0.04),
                  piece="hatch frames")
        low = hinge + dirn * hl * 0.95
        m.add(sw.BAMBOO, *_cyl(on_roof - up_slope * hl * 0.45 + normal * 0.03, low, 0.015, 0.015, 6),
              piece="hatch props")
    # ---- ladders up to a plank landing at each door, firewood stacked under the house
    for x in doors:
        m.add(sw.BELIAN, *_box(x - 0.9, -1.3, S - 0.15, x + 0.9, -0.0, S), piece="landing")
        for i in range(8):
            m.add(sw.TIMBER_LIGHT, *_box(x - 0.9 + i * 0.225 + 0.004, -1.3, S, x - 0.9 + (i + 1) * 0.225 - 0.004, 0.0, Sf),
                  piece="landing planks")
        for px in (x - 0.85, x + 0.85):
            m.add(sw.BELIAN, *_cyl((px, -1.25, 0.0), (px, -1.25, S), 0.08, 0.075, 12), piece="landing")
        steps = max(3, int(S / 0.3))
        foot = (x, -1.3 - 0.45 * S, 0.0)
        _notched_log(m, foot, (x, -1.25, S + 0.02), steps)
        _bamboo(m, (x + 0.35, foot[1] + 0.05, 0.0), (x + 0.35, -1.2, S + 0.95), 0.03, piece="handrail", n=10)
        _lashing(m, (x + 0.35, -1.2, S + 0.9), (0, 0, 1), 0.03, turns=3, n=8)
    for x0 in fam[:: max(1, n // 4)]:
        for i in range(10):
            zz = 0.06 + 0.11 * (i // 4)
            yy = W * 0.35 + 0.11 * (i % 4)
            m.add(sw.TIMBER_LIGHT, *_cyl((x0 - 0.45, yy, zz), (x0 + 0.45, yy + 0.02, zz + 0.01), 0.05, 0.05, 8),
                  piece="firewood")
    _shift_all(m, (0.0, -W / 2, 0.0))  # its floor centred on the origin, so it turns and snaps about its middle


# =========================================================================== the highland salt-boiling hut
# Ref: Kelabit and Lun Bawang salt (Bario, Pa' Umor, Buduk Bui at Ba Kelalan, Long Midang in Krayan): spring water
# is boiled for three to four days in oil drums cut in half lengthwise, set over a long wood-fired hearth of stones
# and clay under an open-sided shelter; the drums rust through in about three months; the wet salt is packed into
# bamboo tubes and dried and smoked over the fire, then wrapped in leaves (The Borneo Post "The Lun Bawangs are
# certainly worth their salt"; Kajo "A visit to a salt production house in Long Midang"; Slow Food "Krayan Highlands
# Mountain Salt"). A 200 L drum is 58 cm across and 88 cm long.
TUBES_PER_RACK = 10
SH_EAVE = 2.0  # m up to the hut's eaves
SH_PITCH = math.radians(24.0)


def _trough(c, l, R, t, n=16, turn=0.0):
    """(V, F): half an oil drum cut lengthwise, as one closed piece: its curved shell, both its ends and the cut rim,
    *l* long (along x before *turn*), *R* in radius and *t* thick, its rim's middle at *c*."""
    th = np.linspace(math.pi, 2 * math.pi, n + 1)
    Ri, li = R - t, l / 2 - t

    def ring(x, r):
        return np.column_stack([np.full(n + 1, x), r * np.cos(th), r * np.sin(th)])

    V = np.vstack([ring(-l / 2, R), ring(l / 2, R), ring(-li, Ri), ring(li, Ri)])
    Oa, Ob, Ia, Ib = (np.arange(n + 1) + k * (n + 1) for k in range(4))
    F = []
    for i in range(n):
        F += [(Oa[i], Oa[i + 1], Ob[i + 1]), (Oa[i], Ob[i + 1], Ob[i])]
        F += [(Ia[i], Ib[i], Ib[i + 1]), (Ia[i], Ib[i + 1], Ia[i + 1])]
    for i in range(1, n):
        F += [(Oa[0], Oa[i + 1], Oa[i]), (Ob[0], Ob[i], Ob[i + 1]), (Ia[0], Ia[i], Ia[i + 1]),
              (Ib[0], Ib[i + 1], Ib[i])]
    for a, b, cc, d in ((Oa[0], Ob[0], Ib[0], Ia[0]), (Ia[n], Ib[n], Ob[n], Oa[n]), (Oa[0], Ia[0], Ia[n], Oa[n]),
                        (Ib[0], Ob[0], Ob[n], Ib[n])):
        F += [(a, b, cc), (a, cc, d)]
    V, F = ds._turned((V, np.asarray(F, np.int64)), turn)
    return V + np.asarray(c, float), F


def _pipe_trough(p0, p1, R, t, n=10):
    """(V, F): a split-bamboo half pipe from p0 to p1 (open side up), one closed piece with a node at each end."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    l = float(np.linalg.norm(d))
    V, F = _trough((0.0, 0.0, 0.0), l, R, t, n)
    pitch = math.atan2(d[2], math.hypot(d[0], d[1]))
    c, s_ = math.cos(pitch), math.sin(pitch)
    V = np.column_stack([c * V[:, 0] - s_ * V[:, 2], V[:, 1], s_ * V[:, 0] + c * V[:, 2]])  # tilt about y
    V, F = ds._turned((V, F), math.atan2(d[1], d[0]))
    return V + (p0 + p1) / 2, F


def _shingle_roof(m, x0, x1, y_ridge, z_ridge, half_span, pitch, rng, length=0.42, expo=0.16, width=0.12,
                  colour=sw.BELIAN, piece="shingles"):
    """Belian shingles nailed in courses down both slopes of a gable from its ridge (along x) to its eaves *half_span*
    out: each course's joints staggered over the one below, each shingle a little different in length, width and
    lie, the lowest course doubled at the eave."""
    for side in (-1.0, 1.0):
        normal = np.array([0.0, side * math.sin(pitch), math.cos(pitch)])
        down = np.array([0.0, side * math.cos(pitch), -math.sin(pitch)])
        xa = np.array([1.0, 0.0, 0.0]) if side > 0 else np.array([-1.0, 0.0, 0.0])
        R = np.column_stack([xa, down, normal])
        slope = half_span / math.cos(pitch)
        courses = int(math.ceil((slope - length) / expo)) + 1
        top = np.array([0.0, y_ridge, z_ridge])
        for k in range(courses + 1):
            s_end = min(slope, length + k * expo) if k < courses else slope  # the course's lower edge
            lift = 0.012 + 0.009 * ((courses - k) % 2) + 0.004 * k / courses
            off = 0.5 * width * (k % 2)
            x = x0 - off
            while x < x1 - 0.02:
                w = width * (0.8 + 0.4 * rng.random())
                xe = min(x + w, x1)
                ln = length * (0.92 + 0.12 * rng.random())
                ctr = top + down * (s_end - ln / 2) + normal * lift + np.array([(x + xe) / 2, 0.0, 0.0])
                tw = (rng.random() - 0.5) * 0.04  # a little twist in its lie
                Rt = R @ np.array([[math.cos(tw), -math.sin(tw), 0.0], [math.sin(tw), math.cos(tw), 0.0],
                                   [0.0, 0.0, 1.0]])
                m.add(colour, *_obox(ctr, Rt, (xe - x) / 2 - 0.005, ln / 2, 0.006), piece=piece)
                x = xe


def _salt_hut(m, v):
    """An open-sided salt-boiling hut: belian posts under a low shingled gable; a long clay hearth with an arched
    fire tunnel, a chimney at its far end and halved oil drums of brine set in holes in its clay top, their shells
    standing proud and brimming, a salt crust forming; a split-bamboo pipe line on lashed crutches falling *pipe*
    metres from a log-lined spring well up on its bank to a board trough on legs, a bamboo spout from it to the
    pans; bamboo racks of salt tubes smoking over the fire, firewood stacked by the hut and rattan baskets of salt."""
    L, W, n, P, nr = v["length"], v["width"], int(v["pans"]), v["pipe"], int(v["racks"])
    rng = np.random.default_rng(64)
    rp = 0.09
    # ---- posts, plates, tie beams, rafters, battens and the shingle roof
    nx = 3 if L > 4.5 else 2
    xs = np.linspace(-L / 2 + rp, L / 2 - rp, nx)
    for x in xs:
        for y in (-W / 2 + rp, W / 2 - rp):
            m.add(sw.BELIAN, *_cyl((x, y, 0.0), (x, y, SH_EAVE + 0.05), rp, rp * 0.9, 14), piece="posts")
            m.add(sw.GRANITE, *_rock((x, y, 0.03), 0.17, 0.16, 0.05, rng, 7, 3, 0.15), piece="footings")
        m.add(sw.BELIAN, *_xbar(x - 0.05, -W / 2, SH_EAVE, x + 0.05, W / 2, SH_EAVE + 0.14), piece="tie beams")
    ridge = SH_EAVE + (W / 2) * math.tan(SH_PITCH)
    m.add(sw.BELIAN, *_cyl((xs[0], 0.0, SH_EAVE + 0.14), (xs[0], 0.0, ridge - 0.1), 0.06, 0.06, 10), piece="posts")
    m.add(sw.BELIAN, *_cyl((xs[-1], 0.0, SH_EAVE + 0.14), (xs[-1], 0.0, ridge - 0.1), 0.06, 0.06, 10), piece="posts")
    eave, gab = 0.5, 0.4
    for y in (-W / 2 + rp, W / 2 - rp):
        m.add(sw.BELIAN, *_xbar(-L / 2 - gab, y - 0.06, SH_EAVE - 0.02, L / 2 + gab, y + 0.06, SH_EAVE + 0.1),
              piece="wall plates")
    m.add(sw.BELIAN, *_xbar(-L / 2 - gab, -0.06, ridge - 0.22, L / 2 + gab, 0.06, ridge - 0.1), piece="ridge beam")
    half = W / 2 + eave
    ze = SH_EAVE - eave * math.tan(SH_PITCH)
    nraf = int(round((L + 2 * gab) / 0.6)) + 1
    for side in (-1.0, 1.0):
        normal = np.array([0.0, side * math.sin(SH_PITCH), math.cos(SH_PITCH)])
        for i in range(nraf):
            x = -L / 2 - gab + 0.03 + i * (L + 2 * gab - 0.06) / (nraf - 1)
            m.add(sw.BELIAN, *_bar(np.array([x, side * half, ze]) - 0.07 * normal,
                                   np.array([x, 0.0, ridge]) - 0.07 * normal, 0.05, 0.08, up=normal, seg=0.8),
                  piece="rafters")
        nbat = int(half / math.cos(SH_PITCH) / 0.3)
        for k in range(nbat):
            f = (k + 0.4) / nbat
            c = np.array([0.0, side * half * (1 - f), ze + (ridge - ze) * f]) - 0.015 * normal
            m.add(sw.BELIAN, *_bar(c - (L / 2 + gab, 0, 0), c + (L / 2 + gab, 0, 0), 0.05, 0.025, up=normal),
                  piece="battens")
    _shingle_roof(m, -L / 2 - gab, L / 2 + gab, 0.0, ridge, half, SH_PITCH, rng)
    for sgn in (-1.0, 1.0):
        a = np.array([-L / 2 - gab - 0.03, sgn * 0.08, ridge + 0.035])
        m.add(sw.BELIAN, *_bar(a, a + (L + 2 * gab + 0.06, 0, 0), 0.025, 0.2,
                               up=(0.0, -sgn * math.cos(SH_PITCH), math.sin(SH_PITCH))), piece="ridge boards")
    # ---- the hearth: pans in one row, or two when they do not fit
    # Ref: "iron drums are placed over wood encased in clay" (The Borneo Post, Ba Kelalan): each halved drum sits in a
    # hole in the clay top over the fire tunnel, its shell standing a hand or two proud, clay packed round its rim.
    rows = 1 if n * 0.68 <= L - 0.8 else 2
    cols = int(math.ceil(n / rows))
    pitch = min(0.68, (L - 0.8) / cols)
    Rp = min(0.29, (pitch - 0.08) / 2)  # a pan's radius (half a drum's width)
    lp = 0.86  # its length, across the hearth
    Lh, Wh, Hh = cols * pitch + 0.45, rows * (lp + 0.12) + 0.22, 0.55
    Ht = Hh + 0.06  # the clay top
    rise = min(0.2, 0.75 * Rp)  # how far the drums' rims stand over the clay top
    zt = Ht + rise  # the rims
    yrow = [0.0] if rows == 1 else [-(lp + 0.12) / 2, (lp + 0.12) / 2]
    arc = np.linspace(0.0, math.pi, 13)
    hole = shapely.unary_union([Polygon([(y - 0.24, 0.04), (y + 0.24, 0.04)] + list(zip(
        y + 0.24 * np.cos(arc), 0.3 + 0.2 * np.sin(arc)))) for y in yrow])  # the arched fire tunnels under the drums
    body = box(-Wh / 2, 0.0, Wh / 2, Hh).difference(hole)
    for poly in _polygons(body, 1e-8):
        m.add(CLAY, *ds.side_profile(poly, -Lh / 2, Lh / 2), piece="hearth")
    seats = []
    k = 0
    for c in range(cols):
        for y in yrow:
            if k < n:
                seats.append((-Lh / 2 + 0.22 + (c + 0.5) * pitch, y))
            k += 1
    hw_ = math.sqrt(max(Rp * Rp - rise * rise, 1e-6)) - 0.004  # the drum's half width where it meets the clay top
    holes = shapely.unary_union([box(x - hw_, y - lp / 2 + 0.01, x + hw_, y + lp / 2 - 0.01) for x, y in seats])
    top = box(-Lh / 2 - 0.05, -Wh / 2 - 0.05, Lh / 2 + 0.05, Wh / 2 + 0.05).difference(holes)
    for poly in _polygons(top, 1e-8):
        m.add(CLAY, *ds.prism(poly, Hh, Ht), piece="hearth")
    collars = holes.buffer(0.05, join_style=2).difference(holes).intersection(top)
    for poly in _polygons(collars, 1e-8):  # clay packed round each drum's rim
        m.add(CLAY, *ds.prism(poly, Ht - 0.001, Ht + 0.04), piece="hearth")
    for y in yrow:  # the stoking mouth: embers, flames and logs pushed in
        m.add(ASH, *_box(-Lh / 2 + 0.02, y - 0.2, 0.04, Lh / 2 - 0.02, y + 0.2, 0.07), piece="ash")
        for q in range(5):
            x = -Lh / 2 + 0.15 + q * (Lh - 0.3) / 4
            m.add(EMBER, *_rock((x, y + 0.08 * (rng.random() - 0.5), 0.09), 0.08, 0.06, 0.035, rng, 6, 3), piece="fire")
            m.add(EMBER, *_cyl((x, y, 0.08), (x + 0.03, y, 0.24 + 0.08 * rng.random()), 0.05, 0.008, 6), piece="fire")
        for q in range(3):
            yy = y + (q - 1) * 0.09
            m.add(sw.TIMBER_LIGHT, *_cyl((-Lh / 2 - 0.7, yy, 0.12), (-Lh / 2 + 0.6, yy + 0.02, 0.1), 0.045, 0.04, 8),
                  piece="firewood")
    m.add(ZINC, *_cyl((Lh / 2 - 0.2, 0.0, Ht), (Lh / 2 - 0.2, 0.0, ridge + 0.6), 0.11, 0.11, 14),
          piece="chimney")
    m.add(ZINC, *_cyl((Lh / 2 - 0.2, 0.0, ridge + 0.6), (Lh / 2 - 0.2, 0.0, ridge + 0.68), 0.2, 0.05, 14),
          piece="chimney")
    ri = Rp - 0.008
    fill = Point(0.0, 0.0).buffer(ri, 32).intersection(box(-ri, -ri, ri, -0.025))  # brimming a little under the rim
    for x, y in seats:
        m.add(sw.CAST_IRON, *_trough((x, y, zt), lp, Rp, 0.006, 16, turn=math.pi / 2), piece="pans")
        V, F = ds.side_profile(fill, -(lp / 2 - 0.012), lp / 2 - 0.012)
        V = np.column_stack([-V[:, 1], V[:, 0], V[:, 2]])  # the brine's length along y
        m.add(WATER, V + (x, y, zt), F, piece="brine")
        for q in range(4):  # a crust of salt crystals forming on the brine
            m.add(SALT, *_rock((x + (rng.random() - 0.5) * 0.9 * hw_, y + (rng.random() - 0.5) * 0.6 * lp,
                                zt - 0.026), 0.05 + 0.03 * rng.random(), 0.04 + 0.02 * rng.random(), 0.008, rng, 6, 3),
                  piece="salt crust")
    # ---- smoking racks of salt tubes over the hearth's ends
    for r in range(nr):
        xc = (Lh / 2 - 0.65) if r == 0 else (-Lh / 2 + 0.65)
        yw = Wh / 2 + 0.18
        for sx in (-0.5, 0.5):
            for sy in (-1, 1):
                m.add(sw.BELIAN, *_cyl((xc + sx, sy * yw, 0.0), (xc + sx, sy * yw, 1.75), 0.04, 0.035, 10),
                      piece="rack posts")
        for sy in (-1, 1):
            m.add(sw.BAMBOO, *_culm((xc - 0.55, sy * yw, 1.55), (xc + 0.55, sy * yw, 1.55), 0.025, 0.4, 8),
                  piece="rack rails")
            for sx in (-0.5, 0.5):
                _lashing(m, (xc + sx, sy * yw, 1.55), (1, 0, 0), 0.03, turns=2, n=8)
        for q in range(TUBES_PER_RACK):
            x = xc - 0.45 + q * 0.9 / (TUBES_PER_RACK - 1)
            m.add(sw.BAMBOO, *_culm((x, -yw - 0.05, 1.6), (x, yw + 0.05, 1.6), 0.035, 0.45, 10), piece="salt tubes")
    # ---- the spring well up on its bank, the bamboo pipe line falling from it to a header trough by the hearth
    x_end = -Lh / 2 - 0.4  # the trough stands on its legs past the hearth's stoking end
    x_start = x_end - P
    zT = Ht + 0.45  # the trough's top
    z_end = zT + 0.06  # the pipe pours in over its rim
    z_start = z_end + max(0.25, 0.03 * P)  # falling steadily all the way from the spring
    tl, tw = 0.6, 0.36
    for sx in (-1, 1):  # the trough: a bottom, two sides and two ends of belian boards on four legs
        xe = x_end + sx * tl / 2
        m.add(sw.BELIAN, *_box(xe, -tw / 2, zT - 0.32, xe - sx * 0.025, tw / 2, zT), piece="header tank")
        m.add(sw.BELIAN, *_box(x_end - tl / 2 + 0.02, sx * tw / 2, zT - 0.32, x_end + tl / 2 - 0.02,
                               sx * (tw / 2 - 0.025), zT - 0.01), piece="header tank")
        for sy in (-1, 1):
            m.add(sw.BELIAN, *_box(x_end + sx * (tl / 2 - 0.05) - 0.03, sy * (tw / 2 - 0.05) - 0.03, 0.0,
                                   x_end + sx * (tl / 2 - 0.05) + 0.03, sy * (tw / 2 - 0.05) + 0.03, zT - 0.33),
                  piece="trough legs")
    m.add(sw.BELIAN, *_box(x_end - tl / 2 - 0.01, -tw / 2 - 0.01, zT - 0.345, x_end + tl / 2 + 0.01, tw / 2 + 0.01,
                           zT - 0.31), piece="header tank")
    m.add(WATER, *_box(x_end - tl / 2 + 0.025, -tw / 2 + 0.025, zT - 0.3, x_end + tl / 2 - 0.025, tw / 2 - 0.025,
                       zT - 0.06), piece="tank water")
    xp = seats[0][0]  # a split-bamboo spout from the trough over the first pan
    m.add(sw.BAMBOO, *_pipe_trough((x_end + tl / 2 - 0.05, 0.0, zT - 0.08), (xp, seats[0][1] * 0.5, zt + 0.08),
                                   0.03, 0.006, 8), piece="spout")
    nseg = max(1, int(math.ceil(P / 3.0)))
    for i in range(nseg):
        a, b = x_start + P * i / nseg, x_start + P * (i + 1) / nseg
        za = z_start + (z_end - z_start) * (a - x_start) / P
        zb = z_start + (z_end - z_start) * (b - x_start) / P
        m.add(sw.BAMBOO, *_pipe_trough((a, 0.0, za), (b, 0.0, zb), 0.055, 0.009, 10), piece="bamboo pipe")
        if i:  # each length lashed to the next
            _lashing(m, (a, 0.0, za), (b - a, 0.0, zb - za), 0.055, turns=3, n=10)
    nsup = max(1, int(P / 1.5))
    for i in range(nsup):
        x = x_start + P * (i + 0.5) / nsup
        z = z_start + (z_end - z_start) * (x - x_start) / P - 0.06
        if -L / 2 < x < L / 2:
            continue
        for sy in (-1, 1):  # an X-crutch: two sticks crossing under the pipe
            m.add(sw.TIMBER_LIGHT, *_cyl((x, sy * 0.35, 0.0), (x, -sy * 0.1, z + 0.12), 0.025, 0.02, 8),
                  piece="pipe supports")
        zc = (z + 0.12) * 0.35 / 0.45
        _lashing(m, (x, 0.0, z - 0.02), (0, 0, 1), 0.03, turns=2, n=8)
        m.add(sw.TIMBER_LIGHT, *_cyl((x, 0.0, zc - 0.05), (x, 0.0, z - 0.06), 0.012, 0.012, 6), piece="pipe supports")
    zw = z_start + 0.08  # the spring's water stands over the pipe's mouth
    zb = zw - 0.52  # the bank the log-lined well is dug into
    wx = x_start - 0.7
    bank = np.array([[wx + (-1.6, 1.6)[i & 1] - (0.0, 0.0)[0], (-1.4, 1.4)[(i >> 1) & 1], 0.0] for i in range(4)] +
                    [[wx + (-0.95, 0.95)[i & 1], (-0.85, 0.85)[(i >> 1) & 1], zb] for i in range(4)])
    bank[:4, :2] += np.sign(bank[:4, :2]) * zb * 0.9  # its sides falling at about 48 degrees
    m.add(ds.SOIL, bank, _BOX_F.copy(), piece="spring bank")
    for q in range(14):  # grass on the bank
        a = 2 * math.pi * q / 14
        _tuft(m, wx + 1.15 * math.cos(a), 1.05 * math.sin(a), zb - 0.04, 0.22, rng, piece="grass tufts", blades=4)
    for c in range(4):  # the log-lined spring well, notched at its corners
        z0 = zb + c * 0.16
        for sy in (-1, 1):
            m.add(sw.BELIAN, *_cyl((wx - 0.75, sy * 0.62, z0 + 0.08), (wx + 0.75, sy * 0.62, z0 + 0.08), 0.08, 0.08, 10),
                  piece="spring well")
            m.add(sw.BELIAN, *_cyl((wx + sy * 0.62, -0.75, z0 + 0.16), (wx + sy * 0.62, 0.75, z0 + 0.16), 0.08, 0.08,
                                   10), piece="spring well")
    m.add(WATER, *_box(wx - 0.54, -0.54, zb - 0.3, wx + 0.54, 0.54, zw), piece="water")
    m.add(sw.BAMBOO, *_pipe_trough((wx + 0.2, 0.0, zw - 0.03), (x_start, 0.0, z_start), 0.05, 0.008, 8),
          piece="intake")
    # ---- firewood stacked in a crib, baskets of salt
    fx = L / 2 + 0.5
    for layer in range(4):
        for q in range(7):
            if layer % 2 == 0:
                a, b = (fx, -0.6 + q * 0.2, 0.06 + layer * 0.12), (fx + 1.0, -0.6 + q * 0.2, 0.06 + layer * 0.12)
            else:
                a, b = (fx + 0.05 + q * 0.15, -0.65, 0.06 + layer * 0.12), (fx + 0.05 + q * 0.15, 0.65, 0.06 + layer * 0.12)
            m.add(sw.TIMBER_LIGHT, *_cyl(a, b, 0.055 * (0.85 + 0.3 * rng.random()), 0.05, 8), piece="firewood")
    for q in range(2):
        bx, by = L / 2 - 0.5 - 0.5 * q, W / 2 - 0.45
        prof = [(0.12, 0.0), (0.2, 0.05), (0.24, 0.3), (0.26, 0.42), (0.24, 0.42), (0.22, 0.3), (0.18, 0.06),
                (0.0, 0.06)]
        m.add(sw.RATTAN, *_lathe_at([(0.0, 0.0)] + prof, (bx, by, 0.0), (0, 0, 1), 18), piece="baskets")
        m.add(SALT, *_lathe_at([(0.0, 0.3), (0.23, 0.3), (0.15, 0.4), (0.0, 0.46)], (bx, by, 0.0), (0, 0, 1), 14),
              piece="salt")


# =========================================================================== the wet padi field
# Ref: Bario's wet padi (the Kelabit "slow rice", grown in permanent flooded fields since the 1950s-60s): plots
# divided by narrow earth bunds that follow the ground in curves and step down in terraces, water led in by
# channels from dams through bamboo or log gates, single planks across the channels and a small field hut on posts
# (NPR "Mechanization brings quick change to Borneo region known for slow rice"; Janowski "The wet and the dry";
# Sarawak government Bario padi project news). Bunds 0.3-0.6 m wide and 0.2-0.5 m high, water a hand below their
# tops, seedlings planted in rows about 25-30 cm apart.
BUND_H = 0.35  # m from a plot's floor to the top of its bunds
WATER_D = 0.1  # m of water in a plot
RICE_CLUMPS = 1200  # the most seedling clumps planted out (a strip of the plot by the hut's corner, being planted)


MAX_PLOTS = 20  # plots each way at most (a very big field of small plots gets fewer, bigger ones)


def plots_across(area, plot) -> int:
    """How many plots each way a field *area* across with plots about *plot* across has (MAX_PLOTS at most)."""
    return max(1, min(MAX_PLOTS, int(round(area / plot))))


def _thatch_roof(m, x0, x1, y_ridge, z_ridge, half, pitch, rng, rows=None, piece="hut roof", colour=sw.ATAP):
    """Atap thatch on both slopes of a gable (ridge along x): overlapping rows of sewn palm-leaf panels, each row a
    thick slab with a ragged lower edge, lying over the row below; a thick bundle along the ridge."""
    slope = half / math.cos(pitch)
    rows = rows or max(3, int(slope / 0.2))
    step = slope / rows
    for side in (-1.0, 1.0):
        down = np.array([0.0, side * math.cos(pitch), -math.sin(pitch)])
        xa = np.array([1.0, 0.0, 0.0]) if side > 0 else np.array([-1.0, 0.0, 0.0])
        top = np.array([0.0, y_ridge, z_ridge])
        for k in range(rows):
            s0, s1 = max(0.0, k * step - 1.6 * step), (k + 1) * step  # each row lies over the one above it
            n = max(6, int((x1 - x0) / 0.08))
            xs = np.linspace(x0 - 0.03, x1 + 0.03, n + 1)
            rag = s1 + 0.035 * (rng.random(n + 1) - 0.3)  # the leaf tips' ragged edge
            if side < 0:
                xs = -xs[::-1]
                rag = rag[::-1]
            poly = Polygon([(xs[0], s0), (xs[-1], s0)] + list(zip(xs[::-1], rag[::-1])))
            lift = 0.03 + 0.045 * (k % 2) + 0.01 * k / rows
            for pp in _polygons(poly.buffer(0), 1e-8):  # given depth out of the slope (xa x down is its normal)
                V, F = ds.extrude(pp, xa, down, lift, lift + 0.05)
                m.add(colour, V + top, F, piece=piece)
    m.add(colour, *_cyl((x0 - 0.05, y_ridge, z_ridge + 0.03), (x1 + 0.05, y_ridge, z_ridge + 0.03), 0.09, 0.09, 10),
          piece=piece)


def bund_section(w: float, h: float) -> list:
    """(offset across, height) round a bund *w* wide at its foot and *h* high over the plots: earth banked up with
    rounded shoulders, its crown about a third of its foot's width (counter-clockwise from its foot)."""
    return [(-w / 2, 0.0), (w / 2, 0.0), (0.44 * w, 0.35 * h), (0.34 * w, 0.7 * h), (0.2 * w, 0.92 * h),
            (0.07 * w, h), (-0.07 * w, h), (-0.2 * w, 0.92 * h), (-0.34 * w, 0.7 * h), (-0.44 * w, 0.35 * h)]


def _sweep(pts, section, n_min=2):
    """(V, F): the closed solid swept along the level line *pts* (k, 2) by *section* [(offset left of the line,
    z)], a convex outline; capped at both ends."""
    pts = np.asarray(pts, float)
    d = np.gradient(pts, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    S = np.asarray(section, float)
    m_, k = len(S), len(pts)
    V = np.empty((k * m_ + 2, 3))
    for i in range(k):
        V[i * m_:(i + 1) * m_, :2] = pts[i] + np.outer(S[:, 0], nrm[i])
        V[i * m_:(i + 1) * m_, 2] = S[:, 1]
    c = S.mean(axis=0)
    V[k * m_] = (*(pts[0] + c[0] * nrm[0]), c[1])
    V[k * m_ + 1] = (*(pts[-1] + c[0] * nrm[-1]), c[1])
    j = np.arange(m_)
    j1 = (j + 1) % m_
    F = [np.column_stack([i * m_ + j, i * m_ + j1, (i + 1) * m_ + j1]) for i in range(k - 1)]
    F += [np.column_stack([i * m_ + j, (i + 1) * m_ + j1, (i + 1) * m_ + j]) for i in range(k - 1)]
    F += [np.column_stack([np.full(m_, k * m_), j1, j]),
          np.column_stack([np.full(m_, k * m_ + 1), (k - 1) * m_ + j, (k - 1) * m_ + j1])]
    F = np.vstack(F)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _clump(x, y, z, h, rng):
    """(V, F): a clump of rice seedlings standing in the water at (x, y, z): its blades fanning out from one
    foot, every other point of its top a blade's tip, the rest the notches between them."""
    n = 8
    V, F = ds.frustum(1.0, 1.0, 0.0, 1.0, n)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + rng.random() * 6.3
    tip = np.arange(n) % 2 == 0
    r = np.where(tip, 0.07 + 0.04 * rng.random(n), 0.02)
    hz = np.where(tip, h * (0.8 + 0.35 * rng.random(n)), 0.45 * h)
    V = V.copy()
    V[:n] = np.column_stack([0.018 * np.cos(a), 0.018 * np.sin(a), np.zeros(n)])
    V[n:2 * n] = np.column_stack([r * np.cos(a + 0.15), r * np.sin(a + 0.15), hz])
    V[2 * n] = (0.0, 0.0, 0.0)
    V[2 * n + 1] = (0.0, 0.0, 0.5 * h)
    return V + (x, y, z), F


def _padi_field(m, v):
    """Flooded padi plots in a patchwork *area* across: earth bunds *bund* wide following the ground in curves and
    stepping down *step* from terrace to terrace towards the front, a hand of water in each plot with rows of rice
    seedlings, grass along the bunds; an irrigation channel down the left side, a bamboo gate into each terrace,
    planks across the channel, and (with *hut*) a little field hut on posts under atap thatch."""
    A, pl, w, st, hut = v["area"], v["plot"], v["bund"], v["step"], int(v["hut"])
    n = plots_across(A, pl)
    p = A / n
    rng = np.random.default_rng(65)
    K = int(np.clip(160 / n, 8, 40))
    amp = 0.12 * p
    phase = rng.random(n + 1) * 2 * math.pi
    lam = A / (1.0 + rng.random(n + 1))
    base = [j * st for j in range(n)]  # row j's floor (row 0 at the front)

    def yb(j, x):  # the boundary between rows j - 1 and j (j = 0: the front, j = n: the back)
        y0 = -A / 2 + j * p
        return y0 if j in (0, n) else y0 + amp * np.sin(2 * math.pi * np.asarray(x) / lam[j] + phase[j])

    def xc(i, y):
        x0 = -A / 2 + i * p
        return x0 if i in (0, n) else x0 + 0.06 * p * np.sin(2 * math.pi * np.asarray(y) / (0.8 * A) + phase[i])

    xs = np.linspace(-A / 2, A / 2, K * n + 1)
    ys = np.linspace(-A / 2, A / 2, K * n + 1)
    big = box(-A / 2, -A / 2, A / 2, A / 2)

    def row_strip(j):
        lo = np.column_stack([xs, np.broadcast_to(yb(j, xs), xs.shape)])
        hi = np.column_stack([xs, np.broadcast_to(yb(j + 1, xs), xs.shape)])
        return Polygon(np.vstack([lo, hi[::-1]])).buffer(0)

    def col_strip(i):
        lo = np.column_stack([np.broadcast_to(xc(i, ys), ys.shape), ys])
        hi = np.column_stack([np.broadcast_to(xc(i + 1, ys), ys.shape), ys])
        return Polygon(np.vstack([lo, hi[::-1]])).buffer(0)

    rows_ = [row_strip(j) for j in range(n)]
    cols_ = [col_strip(i) for i in range(n)]

    def bund(line, top):
        sec = [(o, z + top - BUND_H) for o, z in bund_section(w, BUND_H)]
        if top - BUND_H > 0.01:  # standing on the lower terrace: its foot goes down to the ground
            sec = [(-w / 2, 0.0), (w / 2, 0.0)] + sec[1:] + [(-w / 2, top - BUND_H)]
        for g in getattr(line, "geoms", [line]):
            pts = np.asarray(g.coords)[:, :2]
            pts = np.vstack([pts[:-1:2], pts[-1:]])  # (every other point: the curve stays smooth)
            if len(pts) < 2 or LineString(pts).length < 0.05:
                continue
            pts = np.clip(pts, -A / 2 + w / 2 - 1e-6, A / 2 - w / 2 + 1e-6)
            m.add(ds.SOIL, *_sweep(pts, sec), piece="bunds")

    # ---- terraces, bunds, water and rice
    kg = int(np.clip(48 / n, 3, 8))

    def plot_grid(i, j, inset):
        """(X, Y) a kg x kg grid of points over plot (i, j), *inset* in from its bunds' middles."""
        u = np.linspace(0.0, 1.0, kg + 1)
        yv = -A / 2 + (j + u) * p
        xl, xr = np.broadcast_to(xc(i, yv), yv.shape) + inset, np.broadcast_to(xc(i + 1, yv), yv.shape) - inset
        X = xl[None, :] + u[:, None] * (xr - xl)[None, :]
        lo = np.broadcast_to(yb(j, X), X.shape) + inset
        hi = np.broadcast_to(yb(j + 1, X), X.shape) - inset
        return X, lo + u[None, :] * (hi - lo)

    every = np.ones((kg, kg), bool)
    for j in range(n):  # the terraces' earth, plot by plot
        if base[j] > 1e-6:
            for i in range(n):
                X, Y = plot_grid(i, j, 0.0)
                m.add(ds.SOIL, *_field(X, Y, np.full(X.shape, base[j]), np.zeros(X.shape), every), piece="terraces")
    for j in range(n + 1):  # bunds across the field, each as high as the higher terrace beside it
        top = base[min(j, n - 1)] + BUND_H
        y = yb(j, xs)
        if j == 0:
            y = y + w / 2
        elif j == n:
            y = y - w / 2
        line = np.column_stack([xs, np.broadcast_to(y, xs.shape)])
        for i in range(n):  # in lengths of one plot
            bund(LineString(line[i * K: (i + 1) * K + 1]), top)
    wide = [r.buffer(w / 2, join_style=2) for r in rows_]
    for i in range(n + 1):  # bunds along the field, row by row
        for j in range(n):
            yy = np.linspace(-A / 2 + j * p - amp, -A / 2 + (j + 1) * p + amp, K + 1)
            x = np.broadcast_to(xc(i, yy), yy.shape) + (w / 2 if i == 0 else -w / 2 if i == n else 0.0)
            seg = LineString(np.column_stack([x, yy])).intersection(wide[j])
            if not seg.is_empty:
                bund(seg, base[j] + BUND_H)
    # Ref: Bario wet rice is transplanted by hand in rows about 25-30 cm apart, three to five seedlings to a clump;
    # plots are planted a week or two apart, so the field shows every stage (NPR "slow rice"; Janowski).
    planted = [(i, j) for j in range(n) for i in range(n) if not ((i * 7 + j * 3) % 5 == 4 and n > 1)]
    young = min(planted, key=lambda ij: (ij[1], ij[0]))  # the front-left plot is being planted now
    for i, j in ((i, j) for j in range(n) for i in range(n)):
        X, Y = plot_grid(i, j, 0.3 * w)
        m.add(WATER, *_field(X, Y, np.full(X.shape, base[j] + WATER_D), np.full(X.shape, base[j]), every),
              piece="water")
        if (i, j) not in planted or (i, j) == young:
            continue
        # grown rice: a carpet of plants in rows, a furrow of water-shadow between each row, tufted on top
        grown = 0.22 + 0.16 * ((i * 5 + j * 11) % 4) / 3  # planted a week or two apart
        nu = int(np.clip(p / 0.5, 8, 48))
        nv = int(np.clip(p / 3.0, 4, 10))
        u = np.linspace(0.0, 1.0, nu + 1)
        vv = np.linspace(0.0, 1.0, nv + 1)
        ins = 0.3 * w + 0.12
        yv = -A / 2 + (j + vv) * p
        xl = np.broadcast_to(xc(i, yv), yv.shape) + ins
        xr = np.broadcast_to(xc(i + 1, yv), yv.shape) - ins
        X = xl[None, :] + u[:, None] * (xr - xl)[None, :]
        lo = np.broadcast_to(yb(j, X), X.shape) + ins
        hi = np.broadcast_to(yb(j + 1, X), X.shape) - ins
        Y = lo + vv[None, :] * (hi - lo)
        ridge = np.where(np.arange(nu + 1) % 2 == 0, 1.0, 0.72)[:, None]
        top = base[j] + WATER_D + grown * ridge * (0.9 + 0.2 * rng.random(X.shape))
        m.add(GRASS, *_field(X, Y, top, np.full(X.shape, base[j] + 0.03), np.ones((nu, nv), bool)), piece="rice")
    # seedlings planted out in rows across the front of the young plot, clump by clump, from its front bund back
    i, j = young
    x0, x1 = xc(i, -A / 2 + j * p) + 0.3 * w + 0.15, xc(i + 1, -A / 2 + j * p) - 0.3 * w - 0.15
    per_row = max(1, int((x1 - x0) / 0.25))
    rows_ = max(1, min(int((p - 0.6 * w - 0.4) / 0.3), RICE_CLUMPS // per_row))
    for r in range(rows_):
        for q in range(per_row):
            x = x0 + (q + 0.5) * (x1 - x0) / per_row + 0.03 * (rng.random() - 0.5)
            y = float(yb(j, x)) + 0.3 * w + 0.25 + r * 0.3 + 0.03 * (rng.random() - 0.5)
            m.add(ds.LEAF_LIGHT, *_clump(x, y, base[j] + 0.02, 0.16 + 0.06 * rng.random(), rng), piece="seedlings")
    for q in range(6):  # bundles of seedlings waiting on the bund
        x = x0 + 0.5 + q * 0.5
        y = float(yb(j, x)) + 0.02
        m.add(ds.LEAF_LIGHT, *_clump(x, y, BUND_H + base[j] - 0.02, 0.22, rng), piece="seedlings")
    ntuft = min(500, int(4 * n * A / 10))
    for _ in range(ntuft):  # grass along the bunds across the field
        j = int(rng.integers(1, n)) if n > 1 else 0
        x = (rng.random() - 0.5) * A * 0.98
        _tuft(m, x, float(yb(j, x)) + (rng.random() - 0.5) * 0.3 * w, base[min(j, n - 1)] + BUND_H - 0.02, 0.2, rng,
              piece="grass", blades=4)
    # ---- the channel down the left side, a gate into each terrace, planks across it
    cx0, cx1 = -A / 2 - 1.5, -A / 2 - 0.05
    for j in range(n):
        y0, y1 = (-A / 2 + j * p, -A / 2 + (j + 1) * p)
        top = base[j] + 0.4
        m.add(ds.SOIL, *_box(cx0 - 0.4, y0, 0.0, cx0, y1, top), piece="channel")
        m.add(ds.SOIL, *_box(cx1 - 0.35, y0, 0.0, cx1, y1, top), piece="channel")
        if base[j] > 1e-6:
            m.add(ds.SOIL, *_box(cx0, y0, 0.0, cx1 - 0.35, y1, base[j]), piece="channel")
        m.add(WATER, *_box(cx0 + 0.01, y0 + 0.01, base[j], cx1 - 0.36, y1 - 0.01, base[j] + 0.22), piece="channel water")
        if j:  # a little log weir where the channel steps down
            m.add(sw.BELIAN, *_cyl((cx0, y0, base[j - 1] + 0.1), (cx1 - 0.35, y0, base[j - 1] + 0.1), 0.08, 0.08, 10),
                  piece="weirs")
        yg = -A / 2 + (j + 0.5) * p
        m.add(sw.BAMBOO, *_culm((cx1 - 0.45, yg, base[j] + 0.12), (-A / 2 + w + 0.25, yg, base[j] + 0.12), 0.06, 0.35,
                                10), piece="water gates")
        if j % 2 == 0:
            for q in range(2):  # two planks across the channel
                yq = yg + 0.9 + q * 0.27
                m.add(sw.TIMBER_LIGHT, *_box(cx0 - 0.45, yq, base[j] + 0.4, cx1 + 0.05, yq + 0.25, base[j] + 0.45),
                      piece="planks")
    # ---- the field hut
    if hut:
        hx, hy = -A / 2 - 4.5, -A / 2 + 2.5
        hw, hd, hf = 2.6, 2.2, 1.2
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.add(sw.BELIAN, *_cyl((hx + sx * hw / 2, hy + sy * hd / 2, 0.0), (hx + sx * hw / 2, hy + sy * hd / 2,
                                                                                hf + 1.9), 0.07, 0.065, 12),
                      piece="hut posts")
        for sy in (-1, 1):
            m.add(sw.BELIAN, *_box(hx - hw / 2 - 0.1, hy + sy * hd / 2 - 0.05, hf - 0.15, hx + hw / 2 + 0.1,
                                   hy + sy * hd / 2 + 0.05, hf - 0.03), piece="hut bearers")
        for k in range(int(hw / 0.09)):  # a split-bamboo floor
            x = hx - hw / 2 + 0.05 + k * 0.09
            m.add(sw.BAMBOO, *_cyl((x, hy - hd / 2 - 0.05, hf - 0.0), (x, hy + hd / 2 + 0.05, hf), 0.035, 0.035, 8),
                  piece="hut floor")
        ze, pitch = hf + 1.75, math.radians(35)
        half = hd / 2 + 0.5
        ridge = ze + half * math.tan(pitch)
        m.add(sw.BELIAN, *_cyl((hx - hw / 2 - 0.4, hy, ridge - 0.12), (hx + hw / 2 + 0.4, hy, ridge - 0.12), 0.05,
                               0.05, 10), piece="hut posts")
        for sx in (-1, 1):
            m.add(sw.BELIAN, *_cyl((hx + sx * hw / 2, hy, hf), (hx + sx * hw / 2, hy, ridge - 0.12), 0.05, 0.05, 10),
                  piece="hut posts")
        _thatch_roof(m, hx - hw / 2 - 0.4, hx + hw / 2 + 0.4, hy, ridge, half, pitch, rng)
        _notched_log(m, (hx + 0.6, hy - hd / 2 - 0.9, 0.0), (hx + 0.6, hy - hd / 2 - 0.05, hf), 3, piece="hut ladder")


# =========================================================================== the stone jar urn-dolmen
# Ref: urn-dolmens of the Ngorek and the Kelabit-Kerayan borderland (Sellato's survey of about 70 urn-dolmen sites
# round Pujungan; Punang Kelapang): a big rough-hewn stone jar for secondary burial, resting on four river stones
# (or two slabs), covered by a large flat slab (BRIN "Batu Pun"; Sellato, "The Ngorek of the central highlands";
# Jurnal Arkeologi Malaysia on stone jars of the Sarawak-Kalimantan border). Jars 0.6-1.6 m tall, 0.5-1.2 m across,
# a thick rolled rim and often a raised band round the shoulder; lids 1-2 m across.
def jar_profile(H, D) -> list:
    """(r, z) round a stone jar *H* tall and *D* across from its foot's middle, up its outside to the thick rim and
    down inside to the floor of its hollow."""
    R = D / 2
    return [(0.0, 0.0), (0.42 * R, 0.0), (0.5 * R, 0.035 * H), (0.78 * R, 0.16 * H), (0.95 * R, 0.33 * H),
            (R, 0.47 * H), (0.97 * R, 0.6 * H), (0.9 * R, 0.7 * H), (0.93 * R, 0.72 * H), (0.93 * R, 0.76 * H),
            (0.85 * R, 0.79 * H), (0.78 * R, 0.86 * H), (0.76 * R, 0.9 * H), (0.84 * R, 0.93 * H),
            (0.86 * R, 0.97 * H), (0.82 * R, H), (0.62 * R, H), (0.58 * R, 0.96 * H), (0.6 * R, 0.86 * H),
            (0.72 * R, 0.66 * H), (0.78 * R, 0.47 * H), (0.7 * R, 0.3 * H), (0.48 * R, 0.19 * H), (0.0, 0.16 * H)]


def _urn_dolmen(m, v):
    """A rough-hewn stone burial jar with a thick rim and a raised band round its shoulder, up on *stones* river
    stones, a broad uneven lid slab *lid_w* across lying on its rim; moss on the lid, pebbles round its foot and
    ferns growing beside it."""
    H, D, lw, ns = v["jar_h"], v["jar_d"], v["lid_w"], int(v["stones"])
    rng = np.random.default_rng(66)
    z0 = 0.16  # the jar's foot, pressed onto its stones' tops
    V, F = sw.lathe(jar_profile(H, D), 56)
    ang = np.arctan2(V[:, 1], V[:, 0])
    zr = V[:, 2] / H
    # Ref: the Kelabit-Kerayan jars are pecked out of sandstone and conglomerate with stone and iron tools (Sellato;
    # Jurnal Arkeologi Malaysia): out of round, chisel facets showing, the rim thicker on one side and not level.
    facets = 0.025 * np.abs(np.sin(7 * ang + 2.1 * zr)) + 0.015 * np.abs(np.sin(13 * ang - 5.0 * zr + 0.7))
    bump = 1.0 + 0.03 * np.sin(3 * ang + 1.1) + facets + 0.025 * (rng.random(len(V)) - 0.5)
    V[:, 0], V[:, 1] = V[:, 0] * bump, V[:, 1] * bump  # pecked by hand: out of round, faceted
    V[:, 2] += 0.04 * H * np.clip(zr - 0.75, 0.0, None) / 0.25 * (np.cos(ang - 0.6) + 0.3 * (rng.random(len(V)) - 0.5))
    V[:, 2] -= V[:, 2].min()
    V[:, 2] *= H / np.ptp(V[:, 2])
    V[:, 0] *= D / np.ptp(V[:, 0])
    V[:, 1] *= D / np.ptp(V[:, 1]) * 0.98
    V[:, 2] += z0
    m.add(sw.GRANITE, V, F, piece="jar")
    for q in range(7):  # dark weathering streaks and lichen on its sides
        a = 2 * math.pi * q / 7 + rng.random()
        zz = z0 + H * (0.25 + 0.5 * rng.random())
        near = (np.abs(np.angle(np.exp(1j * (np.arctan2(V[:, 1], V[:, 0]) - a)))) < 0.12) & \
            (np.abs(V[:, 2] - zz) < 0.06 * H)
        rr = float(np.hypot(V[near, 0], V[near, 1]).max()) - 0.002 if near.any() else 0.47 * D
        P = _rock((0.0, 0.0, 0.0), 0.008, 0.04 + 0.05 * rng.random(), 0.05 + 0.1 * rng.random(), rng, 8, 4, 0.3,
                  yaw=0.0)
        Vp, Fp = ds._turned(P, a)
        m.add(ASH, Vp + (rr * math.cos(a), rr * math.sin(a), zz), Fp, piece="weathering")
    R = D / 2
    for q in range(4):  # four lugs on the shoulder
        a = math.pi / 4 + q * math.pi / 2
        c = (0.96 * R * math.cos(a), 0.96 * R * math.sin(a), z0 + 0.66 * H)
        m.add(sw.GRANITE, *_rock(c, 0.06 * D + 0.02, 0.05 * D + 0.02, 0.05 * H, rng, 8, 5, 0.1, yaw=a), piece="lugs")
    for q in range(ns):  # the river stones it stands on
        a = 2 * math.pi * q / ns + (math.pi / 4 if ns == 4 else 0.0)
        c = (0.33 * R * math.cos(a) * 1.2, 0.33 * R * math.sin(a) * 1.2, 0.1)
        m.add(sw.GRANITE, *_rock(c, 0.16 + 0.06 * D, 0.12 + 0.05 * D, 0.1, rng, 10, 6, 0.18), piece="stones")
    zl = z0 + H
    k = 30  # the slab's broken, chipped edge
    a = np.linspace(0, 2 * math.pi, k, endpoint=False) + 0.1 * rng.random(k)
    rr = 1.0 + 0.1 * np.sin(3 * a + 0.5) + 0.07 * (rng.random(k) - 0.5)
    shape = Polygon(np.column_stack([rr * np.cos(a), 0.78 * rr * np.sin(a)]))
    x0, _, x1, _ = shape.bounds
    shape = affinity.scale(affinity.translate(shape, -(x0 + x1) / 2, 0.0), lw / (x1 - x0), lw / (x1 - x0), origin=(0, 0))
    t = 0.12 + 0.06 * lw
    m.add(sw.GRANITE, *ds.prism(shape, zl, zl + 0.7 * t), piece="lid")
    m.add(sw.GRANITE, *ds.prism(shape.buffer(-0.07 * lw, join_style=2).simplify(0.01), zl + 0.7 * t - 1e-3, zl + t),
          piece="lid")
    for q in range(9):  # moss patches on the lid
        pa = rng.random() * 2 * math.pi
        pr = 0.25 * lw * rng.random()
        m.add(MOSS, *_rock((pr * math.cos(pa), pr * math.sin(pa), zl + t), 0.08 + 0.1 * rng.random(),
                           0.07 + 0.08 * rng.random(), 0.015, rng, 8, 3, 0.25), piece="moss")
    for q in range(22):  # pebbles scattered round its foot
        pa = rng.random() * 2 * math.pi
        pr = R * (0.9 + 0.5 * rng.random())
        sz = 0.04 + 0.05 * rng.random()
        m.add(sw.GRANITE, *_rock((pr * math.cos(pa), pr * math.sin(pa), 0.4 * sz), sz, 0.8 * sz, 0.5 * sz, rng, 7, 4),
              piece="pebbles")
    for q in range(3):
        pa = 2 * math.pi * q / 3 + 0.7
        _fern(m, (R + 0.35) * math.cos(pa), (R + 0.35) * math.sin(pa), 0.0, 0.45, rng)
    for q in range(10):
        pa = rng.random() * 2 * math.pi
        pr = R * (0.8 + 0.8 * rng.random())
        _tuft(m, pr * math.cos(pa), pr * math.sin(pa), 0.0, 0.18, rng)


# =========================================================================== the tree-of-life mural
# Ref: the Kayu Pengudip murals painted in the Sarawak Museum in 1960 by Lepo' Tau Kenyah men from Long Nawang
# (commissioned by Tom Harrisson after the originals in a Long Nawang longhouse): a central trunk standing for the
# chief's line, branches and leaves for the villages and people, the rhinoceros hornbill (the bird of the upper
# world) at the top, and the gaps filled with kelawit hook-and-spiral tendrils (decorative only, Mashman 1989),
# small aso and hornbill figures; flat black, white, red and yellow on plank boards (DayakDaily "The murals of the
# Sarawak Museum: luar biasa"; The Borneo Post "Nature in art"; Ding Explore "Long Nawang Kenyah murals").
def _bezier(p0, p1, p2, p3, k=24):
    t = np.linspace(0.0, 1.0, k)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def _hook(start, d, r0, turns, cw=True, k=None):
    """Points of a kelawit spiral from *start* heading along *d*, curling *turns* times (clockwise or not) as its
    radius closes from *r0* to a quarter of it."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    th0 = math.atan2(d[0], -d[1]) if cw else math.atan2(-d[0], d[1])
    c = np.asarray(start, float) - r0 * np.array([math.cos(th0), math.sin(th0)])
    k = k or max(8, int(36 * turns))
    t = np.linspace(0.0, 1.0, k)
    th = th0 + (-1 if cw else 1) * turns * 2 * math.pi * t
    r = r0 * (1.0 - 0.75 * t)
    return c + np.column_stack([r * np.cos(th), r * np.sin(th)])


def _ribbon(pts, w0, w1, dot=0.0):
    """A band along *pts* tapering from *w0* to *w1* wide, as the union of its short lengths (it may wind round on
    itself in a spiral without folding), a round dot of *dot* radius at its end."""
    pts = np.asarray(pts, float)
    d = np.gradient(pts, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    w = np.linspace(w0, w1, len(pts))[:, None] / 2
    L, R = pts + nrm * w, pts - nrm * w
    geom = Polygon(np.vstack([L, R[::-1]]))
    if not geom.is_valid:  # folded on itself in a tight curl: join a few round-ended lengths instead, each a
        # little narrower than the last (the taper in steps too small to see)
        k = len(pts)
        cuts = np.unique(np.linspace(0, k - 1, min(7, k)).round().astype(int))
        lines = [pts[a:b + 1] for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        widths = [float(w[(a + b) // 2, 0]) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        geom = shapely.union_all(shapely.buffer(shapely.linestrings(lines) if len({len(x) for x in lines}) == 1
                                                else np.array([LineString(x) for x in lines], dtype=object),
                                                np.asarray(widths), quad_segs=4))
    if dot > 0:
        geom = geom.union(Point(pts[-1]).buffer(dot, 12))
    return geom


def hornbill_shape(h: float, facing: float = -1.0) -> dict:
    """A stylised rhinoceros hornbill seen from the side, *h* tall, its feet at (0, 0), facing left (-1) or right
    (+1): "body" (body, head, tail, legs), "casque" (its upturned horn), "beak", "details" (feather scallops on the
    wing, the tail bands and the eye ring) and "eye"."""
    def P(pts):
        return affinity.scale(Polygon(np.asarray(pts, float)), h * -facing, h, origin=(0, 0))

    def S(g):
        return affinity.scale(g, h * -facing, h, origin=(0, 0))

    body = affinity.scale(Point(0.0, 0.0).buffer(1.0, 24), 0.4 * h, 0.22 * h, origin=(0, 0))
    body = affinity.translate(affinity.rotate(body, 14 * facing, origin=(0, 0)), 0.1 * h * -facing, 0.48 * h)
    head = S(Point(-0.32, 0.76).buffer(0.13, 18))
    neck = P([(-0.2, 0.5), (-0.38, 0.7), (-0.22, 0.86), (-0.05, 0.6)])
    tail = P([(0.38, 0.52), (0.98, 0.36), (1.06, 0.28), (1.0, 0.22), (0.4, 0.38)])
    legs = S(shapely.unary_union([LineString([(0.0, 0.3), (-0.04, 0.02)]).buffer(0.025),
                                  LineString([(0.14, 0.3), (0.16, 0.02)]).buffer(0.025),
                                  box(-0.12, 0.0, 0.26, 0.035)]))
    beak = P([(-0.4, 0.8), (-0.62, 0.76), (-0.82, 0.66), (-0.96, 0.5), (-0.84, 0.58), (-0.64, 0.66), (-0.43, 0.7)])
    casque = P([(-0.36, 0.86), (-0.56, 0.86), (-0.76, 0.8), (-0.9, 0.86), (-0.96, 0.98), (-0.84, 0.96),
                (-0.7, 0.94), (-0.5, 0.95), (-0.38, 0.92)])
    eye = S(Point(-0.33, 0.78).buffer(0.035, 12))
    scal = []
    for i in range(5):  # feather scallops across the wing
        cx = -0.12 + 0.11 * i
        scal.append(S(Point(cx, 0.44 - 0.02 * i).buffer(0.06, 10).difference(Point(cx, 0.47 - 0.02 * i).buffer(0.05, 10))))
    for i in range(3):  # bands across the tail
        x = 0.6 + 0.14 * i
        scal.append(P([(x, 0.47 - 0.16 * (x - 0.4)), (x + 0.04, 0.46 - 0.16 * (x - 0.4)),
                       (x + 0.04, 0.33 - 0.1 * (x - 0.4)), (x, 0.34 - 0.1 * (x - 0.4))]))
    scal.append(S(Point(-0.33, 0.78).buffer(0.06, 12).difference(Point(-0.33, 0.78).buffer(0.045, 12))))
    return {"body": shapely.unary_union([body, head, neck, tail, legs]).difference(eye), "casque": casque,
            "beak": beak, "details": shapely.unary_union(scal), "eye": eye}


def aso_shape(s: float, facing: float = 1.0) -> dict:
    """A stylised aso (the Orang Ulu dragon-dog) head and curling neck *s* across, facing right (+1) or left (-1):
    "head" (head with its upturned spiral snout, curled-back lower jaw, crest curls and neck tendril), "teeth",
    "eye"."""
    def S(g):
        return affinity.scale(g, s * facing, s, origin=(0, 0))

    w = 0.07
    parts = [Point(0.0, 0.0).buffer(0.22, 16),
             _ribbon(np.vstack([[[0.1, 0.08]], _hook((0.38, 0.14), (1.0, 0.2), 0.12, 1.1, cw=False)]), 2 * w, 0.03, 0.03),
             _ribbon(np.vstack([[[0.1, -0.1]], _hook((0.36, -0.2), (1.0, -0.3), 0.1, 1.0, cw=True)]), 1.6 * w, 0.03, 0.03)]
    for i, (sx, sy) in enumerate(((-0.05, 0.2), (-0.15, 0.15), (-0.19, 0.07))):  # crest curls sweeping back
        parts.append(_ribbon(np.vstack([[[sx, sy]], _hook((sx - 0.1, sy + 0.16 - 0.05 * i), (-0.6, 1.0), 0.07, 0.9,
                                                         cw=False)]), w, 0.02, 0.02))
    parts.append(_ribbon(np.vstack([[[-0.1, -0.15]], _hook((-0.3, -0.38), (-0.5, -1.0), 0.12, 1.2, cw=True)]),
                         1.8 * w, 0.025, 0.03))  # the neck winding down into a tendril
    teeth = [Polygon([(0.2 + 0.05 * i, 0.0), (0.23 + 0.05 * i, -0.05), (0.26 + 0.05 * i, 0.0)]) for i in range(3)]
    eye = Point(0.02, 0.05).buffer(0.06, 12)
    head = shapely.unary_union(parts).difference(eye.buffer(0.02))
    return {"head": S(head), "teeth": S(shapely.unary_union(teeth)), "eye": S(eye)}


def tree_shapes(W: float, H: float, levels: int, curl: float) -> dict:
    """The tree of life of a mural *W* x *H* in its own (x, z) from its bottom middle: "trunk" (with its curling
    roots and the perch at its top), "branches" (a list, two a level: each a branch curving out and up into a
    kelawit spiral, with a hook up and a hook down from its middle; the left ones mirror the right), "hornbill" (the
    bird at the top, a dict of hornbill_shape), "aso" (a list of aso_shape dicts placed in the gaps), "birds" (small
    hornbills, the same way), "ends" (the spirals' eyes, for red dots), "field" (the painted field inside the
    border) and "border" (its width)."""
    levels = int(levels)
    bw = min(0.08 * min(W, H), 0.22)  # the border
    base, top = bw + 0.04 * H, 0.72 * H
    gap = (top - base) / levels
    wb = 0.085 * W if W < 5 else 0.07 * W
    zz = np.linspace(base, top, 12)
    hw = wb / 2 * (1.0 - 0.55 * (zz - base) / (top - base))
    trunk = Polygon(np.vstack([np.column_stack([hw, zz]), np.column_stack([-hw[::-1], zz[::-1]])]))
    reach0 = W / 2 - bw - 0.04 * W
    turns = 0.3 + 1.5 * curl
    parts = [trunk, box(-0.12 * W, top - 0.02 * H, 0.12 * W, top + 0.008 * H)]
    root = _ribbon(np.vstack([[[0.3 * wb, base + 0.12 * H]], _bezier(
        np.array([0.4 * wb, base + 0.08 * H]), np.array([0.9 * wb, base + 0.02 * H]),
        np.array([1.6 * wb, base + 0.0 * H]), np.array([2.2 * wb, base + 0.03 * H]), 10)[1:],
        _hook((2.25 * wb, base + 0.035 * H), (1.0, 0.3), 0.03 * H, 0.5 + 0.8 * curl, cw=False)[1:]]),
        0.25 * wb, 0.012 * H, 0.012 * H)
    parts += [root, affinity.scale(root, -1.0, 1.0, origin=(0, 0))]
    trunk_all = shapely.unary_union(parts)
    branches, ends, tendrils = [], [], []
    w0 = min(0.32 * wb, 0.04 * H)
    for k in range(levels):
        z = base + (k + 0.45) * gap
        reach = reach0 * (1.0 - 0.38 * k / max(1, levels - 1)) if levels > 1 else reach0
        r0 = min(0.09 * H, 0.42 * gap, 0.3 * reach)
        end = np.array([reach - r0, z + 0.5 * gap])
        p0 = np.array([0.2 * wb, z])
        main = _bezier(p0, p0 + (0.3 * reach, 0.05 * gap), end - (0.35 * reach, 0.35 * gap), end, 22)
        d_end = main[-1] - main[-2]
        spiral = _hook(end, d_end, r0, turns, cw=True)
        path = np.vstack([main, spiral[1:]])
        b = _ribbon(path, w0, 0.18 * w0, 0.3 * w0)
        mid = main[11]
        up = _ribbon(np.vstack([[mid], _hook(mid + (0.04 * reach, 0.3 * gap), (0.5, 1.0), 0.32 * r0, turns, cw=False)]),
                     0.55 * w0, 0.12 * w0, 0.2 * w0)
        lo = main[16]
        down = _ribbon(np.vstack([[lo], _hook(lo + (0.06 * reach, -0.22 * gap), (0.6, -1.0), 0.28 * r0, turns,
                                              cw=True)]), 0.5 * w0, 0.12 * w0, 0.2 * w0)
        near = main[6]  # a small hook up near the trunk
        up2 = _ribbon(np.vstack([[near], _hook(near + (0.02 * reach, 0.22 * gap), (0.3, 1.0), 0.22 * r0, turns,
                                               cw=True)]), 0.45 * w0, 0.1 * w0, 0.16 * w0)
        right = shapely.unary_union([b, up, down, up2])
        branches += [right, affinity.scale(right, -1.0, 1.0, origin=(0, 0))]
        ends += [tuple(spiral[-1]), (-spiral[-1][0], spiral[-1][1])]
        for t_i, sgn in ((3, 1.0), (9, -1.0), (14, 1.0), (19, -1.0)):  # secondary tendrils off the branch
            st = main[t_i]
            hk = _hook(st + (0.05 * reach, sgn * 0.2 * gap), (0.4, sgn), 0.2 * r0, turns + 0.3, cw=sgn < 0)
            t_ = _ribbon(np.vstack([[st], hk]), 0.4 * w0, 0.1 * w0, 0.14 * w0)
            tendrils += [t_, affinity.scale(t_, -1.0, 1.0, origin=(0, 0))]
    hb = H - bw - 0.03 * H - top
    hs = min(hb, 0.42 * W / 1.06)
    bird = {k: affinity.translate(g, 0.12 * hs, top + 0.008 * H) for k, g in hornbill_shape(hs, -1.0).items()}
    aso, birds = [], []
    for k in range(min(levels - 1, 3)):
        z = base + (k + 1.05) * gap
        reach = reach0 * (1.0 - 0.38 * (k + 0.5) / max(1, levels - 1))
        sz = min(1.05 * gap, 0.4 * reach)
        for f in (1.0, -1.0):
            a = aso_shape(sz, -f)  # facing in, towards the trunk
            aso.append({n: affinity.translate(g, f * 0.52 * reach, z) for n, g in a.items()})
    bs = min(0.45 * gap, 0.16 * W)
    for f in (1.0, -1.0):
        b = hornbill_shape(bs, f)
        birds.append({n: affinity.translate(g, f * 0.62 * reach0 * 0.7, top - 0.1 * gap) for n, g in b.items()})
    # kelawit hooks filling what black ground is left: a small curl wherever there is room for one
    field = box(-W / 2 + bw, bw, W / 2 - bw, H - bw)
    taken = shapely.unary_union([trunk_all, *branches, *tendrils] + [g for a_ in aso for g in a_.values()] +
                                [g for b_ in [bird, *birds] for g in b_.values()])
    cell = max(0.06 * H, 0.14)
    room = field.buffer(-0.5 * cell).difference(taken.buffer(0.42 * cell))
    rng = np.random.default_rng(67)
    gx, gz = np.meshgrid(np.arange(0.5 * cell, W / 2 - bw, 0.8 * cell), np.arange(bw + 0.5 * cell, H - bw, 0.8 * cell))
    cand = np.column_stack([gx.ravel() + 0.15 * cell * (rng.random(gx.size) - 0.5), gz.ravel()])
    cand = cand[shapely.contains_xy(room, cand[:, 0], cand[:, 1])]
    paths = []
    for c in cand:
        if any(np.hypot(*(c - q)) < 0.75 * cell for q in paths[-40:]):
            continue
        paths.append(c)
    hooks = []
    for c in paths:
        sg = 1.0 if rng.random() < 0.5 else -1.0
        hk = _hook(c + (0.18 * cell, 0.0), (sg * 0.3, 1.0), 0.17 * cell, turns + 0.2, cw=sg > 0, k=24)
        hooks.append(np.vstack([[c - (0.2 * cell, 0.1 * cell * sg)], [c], hk]))
    if hooks:
        g = shapely.union_all(shapely.buffer(shapely.linestrings(hooks), 0.07 * w0, quad_segs=3))
        tendrils += [g, affinity.scale(g, -1.0, 1.0, origin=(0, 0))]
    return {"trunk": trunk_all, "branches": branches, "hornbill": bird, "aso": aso, "birds": birds,
            "field": field, "border": bw, "ends": ends, "w0": w0, "tendrils": tendrils}


def _kelawit_border(W, H, bw):
    """The painted border: a running row of linked kelawit hooks all round the frame's face."""
    out = []
    for (x0, z0, x1, z1) in ((-W / 2, 0, W / 2, bw), (-W / 2, H - bw, W / 2, H), (-W / 2, bw, -W / 2 + bw, H - bw),
                             (W / 2 - bw, bw, W / 2, H - bw)):
        horiz = (x1 - x0) > (z1 - z0)
        L = (x1 - x0) if horiz else (z1 - z0)
        k = max(2, int(L / (1.6 * bw)))
        u = L / k
        for i in range(k):
            a = (x0 + (i + 0.5) * u, (z0 + z1) / 2) if horiz else ((x0 + x1) / 2, z0 + (i + 0.5) * u)
            d = (1.0, 0.0) if horiz else (0.0, 1.0)
            st = np.array(a) - np.array(d) * 0.4 * u
            hk = _hook(st + np.array(d) * 0.3 * u, d, 0.22 * bw, 0.9, cw=bool(i % 2))
            out.append(_ribbon(np.vstack([[st], hk]), 0.12 * bw, 0.06 * bw, 0.07 * bw))
    return shapely.unary_union(out).intersection(box(-W / 2 + 0.01, 0.01, W / 2 - 0.01, H - 0.01))


def _inlay(m, layers, strips, gap=0.003, tol=dc.TOL, base=0.0):
    """Paint layers [(colour, piece, geom, out)] laid on plank *strips* (x0, x1), topmost first: each layer keeps
    only what the layers above it leave uncovered, and each is cut at the planks' joints, so no face hides behind
    another (the Designs panel's flat pictures draw them in the right order) and the joints show through the paint.
    Each piece stands from the wall (y = *base*) out to its own *out* beyond it (out < 0)."""
    taken = None
    for colour, piece, geom, out in layers:
        geom = geom.simplify(tol)
        g = geom.difference(taken) if taken is not None else geom
        taken = geom if taken is None else taken.union(geom)
        if not g.is_valid:
            g = shapely.make_valid(g).buffer(0)
        if g.is_empty:
            continue
        x0, z0, x1, z1 = g.bounds
        cut = [box(a + gap / 2, z0 - 1, b - gap / 2, z1 + 1) for a, b in strips if b >= x0 and a <= x1]
        shapely.prepare(g)
        for part in shapely.intersection(g, np.array(cut, dtype=object)):
            for poly in _polygons(part, 1e-7):  # (already valid: given depth straight away)
                m.add(colour, *ds.front_profile(poly, base + out, base), piece=piece)


MURAL_OFF = 0.13  # m the painted boards stand off the wall on their battens (a deep frame boxes them in)


def _tree_of_life_mural(m, v):
    """A Kenyah tree-of-life mural hung on a wall (all of it in front, y < 0): painted plank boards in a raised
    belian frame with a running red kelawit pattern, a black ground, the white tree with a yellow line down the
    middle of its trunk and branches and red dots in its spirals' eyes, the hornbill on top (red casque, yellow
    beak, black feather marks), aso and small hornbills in the gaps, secondary tendrils off every branch and
    kelawit hooks filling the ground. The colours stand a few millimetres proud of each other like a lightly cut
    relief, the plank joints show through the paint, and the boards stand on battens off the wall, boxed in by a
    deep frame."""
    W, H, levels, curl = v["width"], v["height"], int(v["levels"]), v["curl"]
    s = tree_shapes(W, H, levels, curl)
    bw = s["border"]
    nb = max(4, int(round(W / 0.3)))
    strips = [(-W / 2 + i * W / nb, -W / 2 + (i + 1) * W / nb) for i in range(nb)]
    strips[0] = (-W / 2 - 0.01, strips[0][1])
    strips[-1] = (strips[-1][0], W / 2 + 0.01)
    F = s["field"]
    whole = box(-W / 2, 0.0, W / 2, H)
    frame = whole.difference(box(-W / 2 + 0.7 * bw, 0.7 * bw, W / 2 - 0.7 * bw, H - 0.7 * bw))
    hb, aso, birds = s["hornbill"], s["aso"], s["birds"]
    tree = shapely.unary_union([s["trunk"], *s["branches"], *s["tendrils"]]).intersection(F)
    inlay = shapely.unary_union([s["trunk"], *s["branches"]]).intersection(F).buffer(-s["w0"] * 0.3, join_style=1)
    dots = shapely.unary_union([Point(p).buffer(0.014 * H, 12) for p in s["ends"]] +
                               [g["eye"] for g in aso] + [hb["eye"]] + [g["eye"] for g in birds])
    white = shapely.unary_union([tree, hb["body"]] + [g["head"] for g in aso] + [g["body"] for g in birds])
    # each paint stands 6-7 mm over the one under it (they sort cleanly in the panel's flat pictures)
    layers = [
        (sw.MOTIF_RED, "border paint", _kelawit_border(W, H, 0.7 * bw), -0.072),
        (sw.BELIAN, "border", frame, -0.066),
        (sw.MOTIF_RED, "accents", dots.intersection(F), -0.052),
        (sw.MOTIF_BLACK, "hornbill marks", hb["details"].intersection(hb["body"]), -0.046),
        (sw.MOTIF_YELLOW, "tree inlay", inlay, -0.046),
        (sw.MOTIF_RED, "casque", hb["casque"].intersection(F), -0.046),
        (sw.MOTIF_YELLOW, "beak", hb["beak"].intersection(F), -0.046),
        (sw.MOTIF_YELLOW, "aso teeth", shapely.unary_union([g["teeth"] for g in aso]).intersection(F), -0.046),
        (sw.MOTIF_RED, "small hornbill beaks", shapely.unary_union([g["casque"] for g in birds] +
                                                                   [g["beak"] for g in birds]).intersection(F), -0.046),
        (sw.MOTIF_WHITE, "hornbill", hb["body"].intersection(F), -0.04),
        (sw.MOTIF_WHITE, "aso figures", shapely.unary_union([g["head"] for g in aso]).intersection(F), -0.04),
        (sw.MOTIF_WHITE, "small hornbills", shapely.unary_union([g["body"] for g in birds]).intersection(F), -0.04),
        (sw.MOTIF_WHITE, "tree", white.intersection(F), -0.04),
        (sw.MOTIF_BLACK, "ground paint", F, -0.034),
        (sw.TIMBER_LIGHT, "boards", whole, -0.028),  # the bare planks between the frame and the painted field
    ]
    _inlay(m, layers, strips, tol=max(dc.TOL, 0.0015 * H), base=-MURAL_OFF)
    # Ref: museum murals are painted on boards fixed to battens off the wall, a frame boxing their edges in
    for z in np.linspace(0.12 * H, 0.88 * H, 4):  # the battens behind the boards (in short lengths: see _bar)
        m.add(sw.BELIAN, *_xbar(-W / 2 + 0.06, -MURAL_OFF, z - 0.04, W / 2 - 0.06, -0.001, z + 0.04, seg=0.3),
              piece="battens")
    fb = 0.6 * bw  # the frame boxed back to the wall round all four sides
    for x0, z0, x1, z1 in ((-W / 2, 0.0, W / 2, fb), (-W / 2, H - fb, W / 2, H), (-W / 2, fb, -W / 2 + fb, H - fb),
                           (W / 2 - fb, fb, W / 2, H - fb)):
        m.add(sw.BELIAN, *_xbar(x0, -MURAL_OFF - 0.002, z0, x1, 0.0, z1, seg=0.3), piece="frame sides")


# =========================================================================== the belawing hornbill pole
# Ref: Kenyah and Kayan hornbill figures raised on tall poles at great feasts (Met Museum hornbill figure 2007.359
# and Kenyah-Kayan carvings; Penn Museum and Cambridge MAA photographs of carved posts with a hornbill on top,
# painted red, white, yellow and blue-black); Kenyah poles 6-18 m tall, 25-60 cm thick, carved in stacked bands
# of aso heads, kelawit spirals and small hornbills between raised rings, kelawit hooks branching out under the
# bird; the rhinoceros hornbill with its upturned red casque, yellow beak, white tail barred black and wings
# spread 1-2.5 m.
def _wrap(VF, r, th0, z0):
    """A relief drawn flat (front_profile: x across, y out of the surface negative, z up) bent round a pole of
    radius *r*: x runs round it from the angle *th0*, its back y = 0 lies on the pole."""
    V, F = VF
    rad = r - V[:, 1]
    th = th0 + V[:, 0] / r
    return np.column_stack([rad * np.cos(th), rad * np.sin(th), z0 + V[:, 2]]), F


def _flat_relief(geom, r, depth, tol=0.002):
    """[(V, F)] of *geom* (x, z drawn flat) given *depth* out of its back (front_profile), ready to bend round a pole
    of radius *r* with _wrap (its edges cut into short lengths so they follow the round)."""
    geom = shapely.segmentize(shapely.make_valid(geom.simplify(tol)).buffer(0), 0.05)
    return [ds.front_profile(poly, -depth, 0.01 * r) for poly in _polygons(geom, 1e-7)]


def _relief_on_pole(m, colour, flat, r, th0, z0, piece):
    """The flat relief pieces *flat* (_flat_relief) carved standing out of a pole of radius *r* from the angle
    *th0*, their foot at *z0*."""
    for VF in flat:
        m.add(colour, *_wrap(VF, r, th0, z0), piece=piece)


def _fit_box(g, w, h, z0=0.0):
    """*g* scaled evenly to fill a box *w* x *h* (less a margin), its middle at x = 0, its box's bottom at *z0*."""
    x0, a0, x1, a1 = g.bounds
    k = min(0.9 * w / max(x1 - x0, 1e-9), 0.88 * h / max(a1 - a0, 1e-9))
    g = affinity.scale(g, k, k, origin=((x0 + x1) / 2, (a0 + a1) / 2))
    x0, a0, x1, a1 = g.bounds
    return affinity.translate(g, -(x0 + x1) / 2, z0 + h / 2 - (a0 + a1) / 2)


def _pole_motif(kind: int):
    """One carved motif of a pole band, drawn at about a metre: an aso head, a kelawit S-scroll, a small hornbill or
    a lozenge with its eye."""
    if kind == 0:
        a = aso_shape(1.0, 1.0)
        return shapely.unary_union([a["head"], a["teeth"]])
    if kind == 1:
        s1 = _hook((0.0, 0.0), (1.0, 0.6), 0.3, 1.3, cw=True)
        s2 = _hook((0.0, 0.0), (-1.0, -0.6), 0.3, 1.3, cw=True)
        return _ribbon(np.vstack([s2[::-1], s1[1:]]), 0.09, 0.05, 0.06)
    if kind == 2:
        b = hornbill_shape(1.0, -1.0)
        return shapely.unary_union([b["body"], b["casque"], b["beak"]])
    q = Polygon([(0.0, -0.5), (0.35, 0.0), (0.0, 0.5), (-0.35, 0.0)])
    return shapely.unary_union([q.difference(q.buffer(-0.07)), Point(0.0, 0.0).buffer(0.1, 10),
                                LineString([(-0.35, 0.0), (-0.5, 0.0)]).buffer(0.03),
                                LineString([(0.35, 0.0), (0.5, 0.0)]).buffer(0.03)])


def _pole_band(kind: int, w: float, h: float):
    """The carving on one face of one band of the pole, *w* wide and *h* tall from its bottom middle: its motif
    repeated up the band, every other one mirrored."""
    rows = max(1, int(round(h / (1.15 * w))))
    cell = h / rows
    motif = _pole_motif(kind)
    out = []
    for i in range(rows):
        g = motif if i % 2 == 0 else affinity.scale(motif, -1.0, 1.0, origin=(0, 0))
        out.append(_fit_box(g, w, cell, i * cell))
    return shapely.unary_union(out)


def _hornbill_3d(m, span):
    """A carved and painted rhinoceros hornbill, its wings spread *span* across, standing on its perch at the
    origin and facing the front (-y): a black body with white eye rings and red eyes, the yellow beak curving down
    and the red casque curving up over it, rolled at its front into a carved yellow scroll with ridges along it;
    the wings in layers (a covert board striped white, a scalloped row of feathers over its edge, five long
    primaries fanned out to the tip); a fan of seven white tail feathers barred black near their tips."""
    b = span
    zb = 0.16 * b  # the body's middle
    m.add(sw.MOTIF_BLACK, *ds._ellipsoid(0.0, 0.0, zb, 0.12 * b, 0.25 * b, 0.12 * b, 18, 10), piece="hornbill")
    m.add(sw.MOTIF_BLACK, *_cyl((0.0, -0.18 * b, zb + 0.05 * b), (0.0, -0.27 * b, zb + 0.19 * b), 0.06 * b,
                                0.05 * b, 14), piece="hornbill")
    m.add(sw.MOTIF_BLACK, *ds._ellipsoid(0.0, -0.29 * b, zb + 0.22 * b, 0.07 * b, 0.08 * b, 0.07 * b, 16, 9),
          piece="hornbill")
    for sx in (-1.0, 1.0):  # white eye rings and red eyes
        m.add(sw.MOTIF_WHITE, *ds._ellipsoid(sx * 0.062 * b, -0.31 * b, zb + 0.235 * b, 0.012 * b, 0.022 * b,
                                             0.022 * b, 10, 6), piece="eye rings")
        m.add(sw.MOTIF_RED, *ds._ellipsoid(sx * 0.07 * b, -0.31 * b, zb + 0.235 * b, 0.008 * b, 0.011 * b,
                                           0.011 * b, 8, 5), piece="eyes")
    t = np.linspace(0.0, 1.0, 9)  # the beak curving down, the casque curving up over it
    beak = [(0.0, -0.33 * b - 0.32 * b * u, zb + 0.2 * b - 0.12 * b * u * u) for u in t]
    m.add(sw.MOTIF_YELLOW, *_curved(beak, [0.045 * b * (1 - u) + 0.006 * b for u in t]), piece="beak")
    casque = [(0.0, -0.33 * b - 0.26 * b * u, zb + 0.26 * b + 0.02 * b * u + 0.1 * b * u ** 3) for u in t]
    m.add(sw.MOTIF_RED, *_curved(casque, [0.035 * b * (1 - 0.6 * u) + 0.006 * b for u in t]), piece="casque")
    for i in range(3):  # its yellow ridges
        u0 = 0.2 + 0.25 * i
        c = casque[int(u0 * 8)]
        m.add(sw.MOTIF_YELLOW, *_cyl((c[0] - 0.035 * b, c[1], c[2]), (c[0] + 0.035 * b, c[1], c[2]), 0.012 * b,
                                     0.012 * b, 10), piece="casque ridges")
    # the casque's front rolled up into a carved scroll (Kenyah hornbills curl it into a kelawit spiral)
    tip = np.array(casque[-1][1:])
    roll = _hook(tip, tip - np.array(casque[-2][1:]), 0.07 * b, 1.3, cw=False)
    scroll = _ribbon(np.vstack([[casque[-3][1:]], roll]), 0.05 * b, 0.012 * b, 0.016 * b)
    for poly in _polygons(scroll.simplify(1e-4), 1e-9):
        m.add(sw.MOTIF_YELLOW, *ds.extrude(poly, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), -0.022 * b,
                                           0.022 * b), piece="casque scroll")
    # the wings, spread up and out in a shallow V, carved in layers
    half = span / 2
    covert = Polygon([(0.06 * b, -0.07 * b), (0.06 * b, 0.0), (0.25 * half, 0.05 * b), (0.45 * half, 0.1 * b),
                      (0.62 * half, 0.15 * b), (0.66 * half, 0.04 * b), (0.55 * half, -0.02 * b),
                      (0.4 * half, -0.06 * b), (0.2 * half, -0.08 * b)])
    scallops = shapely.unary_union([Point(f * half, -0.045 * b + 0.12 * b * (f - 0.15)).buffer(0.055 * b, 10)
                                    for f in np.linspace(0.15, 0.6, 6)]).intersection(covert.buffer(0.03 * b))
    stripes = shapely.unary_union([box(f * half, -0.2 * b, (f + 0.04) * half, 0.4 * b) for f in (0.3, 0.42, 0.54)]
                                  ).intersection(covert.buffer(-0.01 * b))
    primaries = []
    for k in range(5):  # long primaries fanned out to the wing's tip
        p0 = np.array([0.5 * half, (0.0 + 0.035 * k) * b])
        p1 = np.array([half * (0.84 + 0.04 * k) - 0.024 * b, (0.06 + 0.06 * k) * b])
        primaries.append(_ribbon(np.vstack([p0, (p0 + p1) / 2 + (0.0, 0.01 * b), p1]), 0.07 * b, 0.045 * b,
                                 0.022 * b))
    at = (0.0, 0.02 * b, zb + 0.02 * b)
    for sx in (-1.0, 1.0):
        def side(g):
            return g if sx > 0 else affinity.scale(g, -1, 1, origin=(0, 0))
        _put_at(m, sw.MOTIF_BLACK, side(covert.difference(stripes)), -0.02 * b, 0.02 * b, "wings", at)
        _put_at(m, sw.MOTIF_WHITE, side(stripes), -0.024 * b, 0.024 * b, "feather paint", at)
        for k, g in enumerate(primaries):  # each its own board, alternately a little in front and behind
            off = (0.008 if k % 2 else -0.008) * b
            _put_at(m, sw.MOTIF_BLACK, side(g), -0.012 * b + off, 0.012 * b + off, "wings", at)
        _put_at(m, sw.MOTIF_BLACK, side(scallops.difference(stripes.buffer(0.004 * b))), -0.034 * b, -0.016 * b,
                "wings", at)
    # the tail: a fan of seven feathers from the rump, white, a black bar near each tip
    rump = np.array([0.0, 0.2 * b, zb - 0.02 * b])
    for k in range(7):
        a = math.radians(-36 + 12 * k)
        d = np.array([math.sin(a), math.cos(a), -0.28])
        d /= np.linalg.norm(d)
        L = 0.5 * b * (1.0 - 0.04 * abs(k - 3))
        p = [rump + d * L * f for f in (0.0, 0.72, 0.84, 1.0)]
        up = np.array([0.0, 0.28, 1.0])
        m.add(sw.MOTIF_WHITE, *_stick(p[0], p[1], 0.06 * b, 0.012 * b, up=up), piece="tail")
        m.add(sw.MOTIF_BLACK, *_stick(p[1], p[2], 0.062 * b, 0.013 * b, up=up), piece="tail bars")
        m.add(sw.MOTIF_WHITE, *_stick(p[2], p[3], 0.058 * b, 0.012 * b, up=up), piece="tail")
    for sx in (-1.0, 1.0):  # legs gripping the perch
        m.add(sw.MOTIF_YELLOW, *_cyl((sx * 0.05 * b, 0.0, zb - 0.08 * b), (sx * 0.05 * b, -0.01 * b, 0.02 * b),
                                     0.014 * b, 0.012 * b, 8), piece="legs")


def _curved(centres, radii, n=12):
    """A round piece along a curved line of *centres* (any direction), its radius going through *radii*: rings
    turned to follow the line, closed at both ends."""
    C = np.asarray(centres, float)
    k = len(C)
    d = np.gradient(C, axis=0)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rings = []
    for i in range(k):
        R = _frame_of(d[i])
        rings.append(C[i] + radii[i] * (np.outer(np.cos(a), R[:, 0]) + np.outer(np.sin(a), R[:, 1])))
    V = np.vstack(rings + [C[:1], C[-1:]])
    i_ = np.arange(n)
    j_ = (i_ + 1) % n
    F = []
    for s_ in range(k - 1):
        lo, hi = s_ * n, (s_ + 1) * n
        F += [np.column_stack([lo + i_, lo + j_, hi + j_]), np.column_stack([lo + i_, hi + j_, hi + i_])]
    c0, c1 = k * n, k * n + 1
    F += [np.column_stack([np.full(n, c0), j_, i_]), np.column_stack([np.full(n, c1), (k - 1) * n + i_,
                                                                       (k - 1) * n + j_])]
    F = np.vstack(F)
    t_ = V[F]
    if np.einsum("ij,ij->i", t_[:, 0], np.cross(t_[:, 1], t_[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _put_at(m, colour, geom, y0, y1, piece, at):
    """dc._put with the shape moved to *at*."""
    dc._put(m, colour, geom, y0, y1, piece, 0.0, at)


def _belawing_pole(m, v):
    """A belawing: a tall belian pole carved over most of its height in stacked bands (aso heads, kelawit
    S-scrolls, small hornbills and lozenge lattices, four faces round each band) between raised red rings: the
    figures stand at the pole's full round, the ground between them is cut back, and low kelawit hooks fill the
    ground between the figures (three depths); kelawit hooks branching out under the bird, a carved and painted
    rhinoceros hornbill with spread wings on top, stones packed round its foot. *height* to the top of the bird;
    *segments* bands share the carved height between them."""
    H, D, n, span = v["height"], v["diameter"], int(v["segments"]), v["wingspan"]
    rng = np.random.default_rng(68)
    bird = _Acc()
    _hornbill_3d(bird, span)
    zl = max(float(vv[:, 2].max()) for vs, _f in bird.groups.values() for vv in vs)
    zt = H - zl - 0.12  # the pole's top (a perch block stands on it)
    R = D / 2

    def radius(z):
        return R * (1.0 - 0.2 * z / zt)

    zc0 = max(0.6, 0.1 * zt)  # the carving starts a little over head height off the ground ...
    zc1 = zt - 0.5  # ... and runs up to the collar under the hooks
    seg = (zc1 - zc0) / n
    cut = 0.8  # the carved zone is cut back to this share of the pole's radius; the figures stand out of it
    m.add(sw.BELIAN, *sw.lathe([(0.0, 0.0), (R, 0.0), (radius(0.5 * zc0), 0.5 * zc0), (radius(zc0), zc0),
                                (0.0, zc0)], 24), piece="pole")
    m.add(sw.BELIAN, *sw.lathe([(0.0, zc1), (radius(zc1), zc1), (radius(zt), zt), (0.0, zt)], 24), piece="pole")
    zs = np.linspace(zc0, zc1, 2 * n + 1)
    m.add(sw.BELIAN, *sw.lathe([(0.0, zc0 - 0.01)] + [(cut * radius(z), z) for z in zs] + [(0.0, zc1 + 0.01)], 24),
          piece="sunk ground")
    for k in range(n + 1):  # raised rings between the bands
        z = zc0 + k * seg
        r = radius(z)
        m.add(sw.MOTIF_RED, *_lathe_at([(0.97 * r, -0.045), (1.1 * r, -0.03), (1.13 * r, 0.0), (1.1 * r, 0.03),
                                        (0.97 * r, 0.045)], (0.0, 0.0, z), (0, 0, 1), 32), piece="rings")
    for k in range(n):
        z0 = zc0 + k * seg + 0.06
        h = seg - 0.12
        r = cut * radius(z0 + h / 2)
        w = 0.92 * r * math.pi / 2  # each face nearly a quarter of the way round
        g = _pole_band(k % 4, w, h)
        fill = _scroll_fill(-w / 2, 0.0, w / 2, h, max(0.09, w / 2.5), max(0.014, 0.05 * w), 1.2).difference(
            g.buffer(max(0.008, 0.03 * w)))
        depth = (1.02 - cut) / cut * r
        figures, low = _flat_relief(g, r, depth, 0.003), _flat_relief(fill, r, 0.45 * depth, 0.006)
        for q in range(4):  # four faces round the band
            th = q * math.pi / 2 + (math.pi / 4 if k % 2 else 0.0)
            _relief_on_pole(m, sw.BELIAN, figures, r, th, z0, "carving")
            _relief_on_pole(m, sw.BELIAN, low, r, th, z0, "carving fill")
    zh = zt - 0.35  # kelawit hooks branching out under the bird
    for q in range(4):
        L = 0.9 * span / 2
        path = np.vstack([[[radius(zh) * 0.6, 0.0]], _bezier(np.array([radius(zh), 0.0]), np.array([0.4 * L, 0.05]),
                                                           np.array([0.75 * L, 0.25]), np.array([0.85 * L, 0.3]), 10)[1:]])
        hook = _hook(path[-1], path[-1] - path[-2], 0.12 * L, 1.2, cw=True)
        g = _ribbon(np.vstack([path, hook[1:]]), 0.09, 0.025, 0.03)
        for poly in _polygons(g.simplify(0.003), 1e-8):
            V, F = ds.extrude(poly, ds.X, ds.Z, -0.02, 0.02)
            V, F = ds._turned((V, F), math.pi / 4 + q * math.pi / 2)
            m.add(sw.BELIAN, V + (0.0, 0.0, zh), F, piece="hooks")
    rt = radius(zt)
    m.add(sw.BELIAN, *_box(-0.8 * rt, -0.8 * rt, zt - 0.02, 0.8 * rt, 0.8 * rt, zt + 0.12), piece="perch")
    for (colour, piece), (vs, fs) in bird.groups.items():
        for V, F in zip(vs, fs):
            m.add(colour, V + (0.0, 0.0, zt + 0.12), F, piece=piece)
    for q in range(11):  # stones packed round its foot
        a = 2 * math.pi * q / 11
        rr = R + 0.12
        m.add(sw.GRANITE, *_rock((rr * math.cos(a), rr * math.sin(a), 0.06), 0.11, 0.09, 0.08, rng, 8, 4),
              piece="base stones")


# =========================================================================== the twin-aso roof finial
# Ref: Met Museum 318911, an architectural carving (probably a roof finial) from a Kenyah-Kayan longhouse, 76 cm
# high: two stylised aso locked together, one's forelimbs round the other's neck, its hind limbs gripping the
# other's tail, the interlocking repeated at the base and tip of the tail; aso are dragon-dogs that keep disease and
# evil away from the longhouse (Met "Guardians of the Longhouse: Art in Borneo"; Google Arts & Culture "Mythical
# aso"; Horniman gable ornaments 5.497 / 5.498). Cut from a plank 5-20 cm thick in openwork, slotted over the
# ridge beam at the gable peak.
FIN_BAR_H, FIN_BAR_X = 0.12, 0.42  # the base bar's height and half length in _finial_half's units


def _finial_half(curl: float):
    """(shape, grooves) of the right-hand aso in unit (x, z) (x about 0..0.55, z 0..1.25, a tall finial's
    proportions), facing the middle: its thick body coiling up the outside in an S from the base bar, its tail
    rolled into a spiral at its foot, its head with an upturned spiral snout, open jaws and crest curls; a forelimb
    reaching across to grip the other's neck and a hind limb gripping the middle stem, both ending in hooked claws;
    the middle stem the two share, kelawit hooks curling off it and off the body to fill the openwork, tendrils
    down its back. Everything reaching the middle runs a little past x = 0, so the two mirrored halves are one
    plank. *grooves* are the cut lines along its body, round its eye, across its belly scales and limbs."""
    turns = 0.35 + 1.4 * curl
    body_path = np.vstack([_bezier(np.array([0.27, 0.1]), np.array([0.5, 0.2]), np.array([0.48, 0.42]),
                                   np.array([0.3, 0.52]), 14),
                           _bezier(np.array([0.3, 0.52]), np.array([0.14, 0.6]), np.array([0.16, 0.78]),
                                   np.array([0.28, 0.88]), 12)[1:]])
    body = _ribbon(body_path, 0.16, 0.11)
    head_c = np.array([0.24, 1.03])
    hs = 0.5
    a = aso_shape(hs, -1.0)
    head = affinity.translate(a["head"], *head_c)
    teeth = affinity.translate(a["teeth"], *head_c)
    neck = _ribbon(np.array([[0.29, 0.84], [0.28, 0.94], [0.24, 1.0]]), 0.14, 0.13)
    tail_turns = 1.0 + 0.5 * curl  # its tail rolled up into a spiral of 1 to 1.5 turns
    tail = _ribbon(np.vstack([[[0.36, 0.11], [0.46, 0.14]], _hook((0.5, 0.17), (1.0, 0.5), 0.085, tail_turns,
                                                                   cw=False)[1:]]), 0.09, 0.03, 0.03)
    limb = _ribbon(_bezier(np.array([0.24, 0.74]), np.array([0.16, 0.84]), np.array([0.06, 0.8]),
                           np.array([-0.03, 0.82]), 10), 0.085, 0.065)
    claw = _ribbon(np.vstack([[[0.0, 0.82]], _hook((0.02, 0.86), (0.3, 1.0), 0.04, 0.7 + 0.6 * curl, cw=True)]),
                   0.04, 0.012, 0.014)
    hind = _ribbon(_bezier(np.array([0.36, 0.34]), np.array([0.24, 0.36]), np.array([0.12, 0.28]),
                           np.array([-0.03, 0.3]), 10), 0.085, 0.07)
    hclaw = _ribbon(np.vstack([[[0.0, 0.3]], _hook((0.02, 0.25), (0.4, -1.0), 0.04, 0.7 + 0.6 * curl, cw=False)]),
                    0.04, 0.012, 0.014)
    stem = box(-0.03, 0.05, 0.035, 0.9)
    fill = []
    for i, z in enumerate((0.17, 0.42, 0.56, 0.68)):  # kelawit hooks off the stem into the openwork
        up = i % 2 == 0
        st = np.array([0.03, z])
        hk = _hook(st + (0.08, 0.03 if up else -0.03), (1.0, 0.5 if up else -0.5), 0.045, turns + 0.4, cw=not up)
        fill.append(_ribbon(np.vstack([[st], hk]), 0.04, 0.012, 0.014))
    for t0, d in ((0.2, (-1.0, 0.6)), (0.45, (-1.0, -0.4)), (0.7, (-1.0, 0.3))):  # and hooks off the body, inwards
        p0 = body_path[int(t0 * (len(body_path) - 1))]
        st = p0 + np.array([-0.08, 0.0])
        fill.append(_ribbon(np.vstack([[p0], _hook(st, d, 0.04, turns + 0.3, cw=d[1] > 0)]), 0.038, 0.01, 0.013))
    tendrils = []
    for i, t0 in enumerate((0.3, 0.5, 0.85)):  # tendrils curling off its back
        p0 = body_path[int(t0 * (len(body_path) - 1))]
        d = (1.0, 0.3 + 0.3 * i)
        st = p0 + np.array([0.09, 0.015])
        tendrils.append(_ribbon(np.vstack([[p0], _hook(st, d, 0.05, turns, cw=bool(i % 2))]), 0.045, 0.01, 0.014))
    bar = box(-0.03, 0.0, FIN_BAR_X, FIN_BAR_H)
    shape = shapely.unary_union([body, head, teeth, neck, tail, limb, claw, hind, hclaw, stem, bar] + fill + tendrils)
    grooves = [_ribbon(body_path[2:-2], 0.03, 0.02), _ribbon(np.array([[0.29, 0.86], [0.26, 0.97]]), 0.02, 0.02),
               _ribbon(_bezier(np.array([0.17, 0.81]), np.array([0.12, 0.83]), np.array([0.07, 0.8]),
                               np.array([0.02, 0.82]), 8), 0.018, 0.014),
               _ribbon(_bezier(np.array([0.34, 0.33]), np.array([0.24, 0.35]), np.array([0.12, 0.28]),
                               np.array([0.02, 0.3]), 8), 0.018, 0.014),
               box(-0.0, 0.14, 0.012, 0.86)]  # the stem's middle line
    eye_c = head_c + np.array([0.02, 0.05]) * hs * np.array([-1.0, 1.0])
    rh = 0.08 * hs  # the eye's hole (aso_shape cuts it through)
    grooves.append(Point(eye_c).buffer(rh + 0.03).difference(Point(eye_c).buffer(rh + 0.014)))
    for i in range(7):  # scale arcs along the belly
        c = body_path[2 + 3 * i]
        grooves.append(Point(c).buffer(0.042, 10).difference(Point(c).buffer(0.03, 10)).intersection(
            Point(c + (0.0, -0.025)).buffer(0.042, 10)))
    return shape, shapely.unary_union(grooves).intersection(shape.buffer(-0.008))


def _fit_finial(g, W, H):
    x0, z0, x1, z1 = g.bounds
    return affinity.affine_transform(g, [W / (x1 - x0), 0, 0, H / (z1 - z0), -W * (x0 + x1) / 2 / (x1 - x0),
                                         -H * z0 / (z1 - z0)])


def finial_parts(W: float, H: float, curl: float) -> tuple:
    """(shape, grooves) of a twin-aso finial *W* wide and *H* tall from its bottom middle: the two aso mirrored
    face to face, joined where their forelimbs meet and by the base bar, the notch that slots over the ridge cut
    from the bar's middle; *grooves* the cut lines on its faces."""
    half, gr = _finial_half(curl)
    shape = shapely.unary_union([half, affinity.scale(half, -1.0, 1.0, origin=(0, 0))])
    grooves = shapely.unary_union([gr, affinity.scale(gr, -1.0, 1.0, origin=(0, 0))])
    x0, z0, x1, z1 = shape.bounds
    shape, grooves = _fit_finial(shape, W, H), affinity.affine_transform(
        grooves, [W / (x1 - x0), 0, 0, H / (z1 - z0), -W * (x0 + x1) / 2 / (x1 - x0), -H * z0 / (z1 - z0)])
    nw, nh = min(0.16, 0.22 * W), min(0.1, 0.07 * H)
    notch = box(-nw / 2, -1.0, nw / 2, nh)
    return shape.difference(notch), grooves.difference(notch)


def finial_shape(W: float, H: float, curl: float):
    """The outline of a twin-aso finial (finial_parts' shape)."""
    return finial_parts(W, H, curl)[0]


def _aso_finial(m, v):
    """A Kenyah twin-aso roof finial: a belian plank *thick* cut in openwork into two aso coiling up face to face,
    the carving's raised faces standing proud of cut-in grooves along their bodies, round their eyes and in the
    scales of their backs; two pegs through the base bar where it slots over the ridge beam. Click a pitched roof
    and it sits on the ridge."""
    W, H, t, curl = v["width"], v["height"], v["thick"], v["curl"]
    shape, grooves = finial_parts(W, H, curl)
    dc._put(m, sw.BELIAN, shape.difference(grooves), -t / 2, t / 2, "relief")
    dc._put(m, sw.BELIAN, grooves, -0.32 * t, 0.32 * t, "grooves")
    nw = min(0.16, 0.22 * W)
    hx0, hz0, hx1, hz1 = _finial_half(curl)[0].bounds
    bar_h, bar_w = H * FIN_BAR_H / (hz1 - hz0), W * FIN_BAR_X / (2 * hx1)  # the base bar's height, half length
    for sx in (-1.0, 1.0):  # a peg through each foot of the bar
        x = sx * (nw / 2 + bar_w) / 2
        rp = min(0.012 + 0.08 * t, 0.3 * bar_h, 0.25 * (bar_w - nw / 2))
        m.add(sw.BELIAN, *_cyl((x, -t / 2, 0.5 * bar_h), (x, t / 2, 0.5 * bar_h), rp, rp, 14), piece="pegs")


# =========================================================================== the carved chief's door
# Ref: carved doors marked the apartment of the chief or aristocrats in Kayan and Kenyah longhouses, the chief's
# section in the middle of the house; their patterns showed rank, ordinary people did not use them (Smithsonian
# Folklife 1991 "Longhouses of East Kalimantan"; Art of the Ancestors "Kayanic art" and "Gateways of entrance and
# egress"; Met door board (jovo) 757056); a heavy single belian leaf turning on wooden pivot pins top and bottom,
# a raised threshold, the face carved in a symmetrical aso face (great spiral eyes, fangs, curling snout and
# crown) wrapped in kelawit tendrils, the jambs carved with running hooks, a projecting lintel with scroll ends.
GAP = 0.01  # m round the leaf in its opening
# The opening (and all of the door with it) starts this high over the bottom of the wall, as a door does: a wall
# piece outside the Doors kind has its height snapped to 5 cm when it is placed, which would put a plain opening's
# foot on the very bottom of the wall, where it cannot be cut.
SILL = ds.THRESHOLD


def _door_outline(w: float, h: float) -> np.ndarray:
    """The chief's door's opening: a *w* x *h* rectangle from SILL up (x across, z up from the wall's bottom)."""
    return np.array([[-w / 2, SILL], [w / 2, SILL], [w / 2, SILL + h], [-w / 2, SILL + h]])


def _scroll_fill(x0, z0, x1, z1, cell, wd, turns=1.25):
    """Kelawit S-scrolls packed in a grid over the box (x0, z0)-(x1, z1), *cell* apart: each a stem with a hook
    curling off each end the other way, the next one turned over, so the ground is filled with interlocking curls."""
    out = []
    nx, nz = max(1, int(round((x1 - x0) / cell))), max(1, int(round((z1 - z0) / cell)))
    cx, cz = (x1 - x0) / nx, (z1 - z0) / nz
    for i in range(nx):
        for j in range(nz):
            c = np.array([x0 + (i + 0.5) * cx, z0 + (j + 0.5) * cz])
            sg = 1.0 if (i + j) % 2 else -1.0
            r = 0.24 * min(cx, cz)
            k = max(10, int(22 * turns))
            a_ = _hook(c + (0.3 * cx, sg * 0.12 * cz), (0.2, sg), r, turns, cw=sg > 0, k=k)
            b_ = _hook(c - (0.3 * cx, sg * 0.12 * cz), (-0.2, -sg), r, turns, cw=sg > 0, k=k)
            out.append(np.vstack([b_[::-1], [c], a_]))
    lines = shapely.buffer(shapely.linestrings(out), wd / 2, quad_segs=3)
    return shapely.union_all(lines).intersection(box(x0, z0, x1, z1))


def aso_face(w: float, h: float) -> dict:
    """The carving that covers a chief's door leaf *w* x *h* (x across from its middle, z up from its foot), every
    part mirrored about the middle: a raised border; a great aso face, its big eyes rings with a spiral curling
    in to the pupil, brows sweeping out into spirals, scrolls off the eyes' sides and cheeks, a ridged snout ending
    in nostril spirals, a mouth band with tusks curling up; its forelimbs reaching out from under the jaw and ending
    in hooked claws; over the brows a crown of interlocking kelawit hooks up to the top, and below the limbs the
    lower leaf packed with S-scrolls. "raised" is the carving's body, "rims" the raised rims standing a little
    prouder round every motif (the outline the carver leaves sharp), "white" the white-painted eye rings and fangs,
    "eyes" the red pupils."""
    b = 0.05 * w
    u = min(w, 0.55 * h)  # the face's size
    cz = 0.6 * h  # the eyes' height
    wd = 0.032 * w  # a scroll's width
    right = [box(-w / 2, 0.0, w / 2, h).difference(box(-w / 2 + b, b, w / 2 - b, h - b))]
    ex, er = 0.21 * u, 0.13 * u
    ring = Point(ex, cz).buffer(er, 32).difference(Point(ex, cz).buffer(0.74 * er, 32))
    right.append(ring)
    right.append(_ribbon(_hook((ex, cz + 0.74 * er), (1.0, 0.0), 0.5 * er, 1.1, cw=True), 0.13 * er, 0.05 * er))
    right.append(_ribbon(np.vstack([[[0.03 * u, cz + 1.2 * er]], _hook((0.22 * u, cz + 1.5 * er), (1.0, 0.25),
                                                                        0.1 * u, 1.4, cw=True)]), 0.06 * u,
                         0.018 * u, 0.022 * u))  # the brow sweeping out into a spiral
    right.append(_ribbon(np.vstack([[[ex + 0.9 * er, cz]], _hook((ex + 1.35 * er, cz - 0.02 * u), (0.6, -1.0),
                                                                0.075 * u, 1.3, cw=True)]), 0.05 * u, 0.015 * u,
                         0.02 * u))  # a scroll off the eye's side
    right.append(_ribbon(np.vstack([[[ex, cz - 0.95 * er]], _hook((ex + 0.05 * u, cz - 0.24 * u), (1.0, -0.3),
                                                                 0.06 * u, 1.2, cw=False)]), 0.045 * u, 0.014 * u,
                         0.018 * u))  # a cheek scroll
    right.append(_ribbon(np.array([[0.0, cz + 0.12 * u], [0.035 * u, cz - 0.15 * u], [0.06 * u, cz - 0.27 * u]]),
                         0.07 * u, 0.075 * u))  # the snout ridge
    right.append(_ribbon(_hook((0.07 * u, cz - 0.28 * u), (1.0, 0.3), 0.06 * u, 1.4, cw=False), 0.04 * u,
                         0.012 * u, 0.016 * u))  # a nostril spiral
    mz = cz - 0.42 * u  # the mouth
    right.append(box(0.0, mz - 0.035 * u, 0.34 * u, mz + 0.035 * u))
    right.append(_ribbon(np.vstack([[[0.32 * u, mz]], _hook((0.4 * u, mz + 0.08 * u), (0.6, 1.0), 0.075 * u, 1.3,
                                                          cw=True)]), 0.055 * u, 0.016 * u, 0.02 * u))  # a tusk
    zl = mz - 0.12 * u  # the forelimbs, from under the jaw out to hooked claws
    xl = w / 2 - b - 0.1 * w
    right.append(_ribbon(_bezier(np.array([0.05 * u, mz - 0.03 * u]), np.array([0.2 * u, zl]),
                                 np.array([0.6 * xl, zl - 0.02 * u]), np.array([xl, zl + 0.02 * u]), 14),
                         0.07 * u, 0.05 * u))
    for k in range(3):  # three claws
        st = np.array([xl, zl + 0.02 * u]) + (0.0, (k - 1) * 0.035 * u)
        right.append(_ribbon(np.vstack([[st], _hook(st + (0.03 * u, 0.0), (1.0, -0.2 * (k - 1)), 0.03 * u, 0.9,
                                                    cw=k != 2)]), 0.025 * u, 0.008 * u))
    top0 = cz + 1.5 * er + 0.12 * u  # the crown of hooks over the brows, up to the border
    if h - b - top0 > 0.08 * w:
        right.append(_scroll_fill(0.0, top0, w / 2 - b, h - b, max(0.15 * w, (h - b - top0) / 3), wd, 1.5))
    right.append(_ribbon(np.array([[0.0, top0 - 0.13 * u], [0.12 * u, top0 - 0.02 * u], [0.3 * u, top0 - 0.04 * u]]),
                         0.04 * u, 0.03 * u))  # a band tying the crown to the brows
    low1 = zl - 0.12 * u  # the lower leaf packed with S-scrolls
    if low1 - b > 0.08 * w:
        right.append(_scroll_fill(0.0, b, w / 2 - b, low1, 0.16 * w, wd, 1.5))
        right.append(box(0.0, b, 0.02 * w, low1 + 0.04 * u))  # the stem up the middle the scrolls grow from
    for sz in np.linspace(cz - 0.1 * u, cz + 0.2 * u, 3):  # hooks filling the cheeks' outer edge
        st = np.array([w / 2 - b, sz])
        right.append(_ribbon(np.vstack([[st], _hook(st + (-0.05 * w, 0.02 * w), (-1.0, 0.4), 0.04 * w, 1.2,
                                                    cw=False)]), wd, 0.3 * wd, 0.4 * wd))
    half = shapely.unary_union(right).intersection(box(0.0, 0.0, w / 2, h))
    motif = shapely.unary_union([half, affinity.scale(half, -1.0, 1.0, origin=(0, 0))])
    eyes = shapely.unary_union([Point(sx * ex, cz).buffer(0.3 * er, 18) for sx in (-1, 1)])
    fangs = shapely.unary_union([Polygon([(sx * (0.06 + 0.08 * i) * u, mz - 0.035 * u),
                                          (sx * (0.1 + 0.08 * i) * u, mz - 0.035 * u),
                                          (sx * (0.08 + 0.08 * i) * u, mz - 0.12 * u)])
                                 for sx in (-1, 1) for i in range(3)])
    white = shapely.unary_union([ring, affinity.scale(ring, -1.0, 1.0, origin=(0, 0)), fangs])
    motif = motif.difference(eyes)
    rw = 0.012 * w
    body = motif.buffer(-rw, join_style=2)
    rims = motif.difference(body)
    return {"raised": body, "rims": rims, "white": white, "eyes": eyes, "fangs": fangs, "motif": motif}


def _jamb_hooks(fw: float, h: float):
    """The carving up a jamb *fw* wide and *h* tall (x across its middle): a running column of hooks, each curling
    the other way, on a stem."""
    out = [box(-0.06 * fw, 0.05 * h, 0.06 * fw, 0.95 * h)]
    k = max(3, int(h / (1.3 * fw)))
    for i in range(k):
        z = 0.05 * h + (i + 0.5) * 0.9 * h / k
        sx = 1.0 if i % 2 else -1.0
        st = np.array([0.0, z])
        hk = _hook(st + (sx * 0.2 * fw, 0.1 * fw), (sx, 0.5), 0.15 * fw, 1.3, cw=sx > 0)
        out.append(_ribbon(np.vstack([[st], hk]), 0.12 * fw, 0.04 * fw, 0.05 * fw))
    return shapely.unary_union(out).intersection(box(-0.45 * fw, 0.0, 0.45 * fw, h))


def _lintel_shape(L: float, lh: float):
    """The lintel's outline (x across its middle, z up from its foot), *L* long and *lh* deep, each end rolled up into
    a scroll."""
    core = box(-L / 2 + 0.6 * lh, 0.0, L / 2 - 0.6 * lh, lh)
    ends = []
    for sx in (-1.0, 1.0):
        st = np.array([sx * (L / 2 - 0.6 * lh), 0.5 * lh])
        hk = _hook(st + (0.0, 0.2 * lh), (sx, 0.0), 0.42 * lh, 1.25, cw=sx < 0)
        ends.append(_ribbon(np.vstack([[st - (sx * 0.1 * lh, 0.2 * lh)], hk]), 0.5 * lh, 0.1 * lh, 0.09 * lh))
    g = shapely.unary_union([core] + ends)
    x0, z0, x1, z1 = g.bounds
    return affinity.affine_transform(g, [L / (x1 - x0), 0, 0, 1.0, -L * (x0 + x1) / 2 / (x1 - x0), -z0])


def _chief_door(m, v):
    """The chief's door (_chief_door_at) raised to its opening's sill, its jambs carried down to the wall's foot."""
    acc = _Acc()
    _chief_door_at(acc, v)
    for (colour, piece), (vs, fs) in acc.groups.items():
        for V, F in zip(vs, fs):
            m.add(colour, V + (0.0, 0.0, SILL), F, piece=piece)


def _chief_door_at(m, v):
    """A Kenyah chief's apartment door pushed into a wall: a raised belian threshold, one heavy belian leaf turning
    on wooden pivot pins, its whole face carved (aso_face) in relief at three depths: sharp raised rims round every
    motif, the motifs' bodies, and the blackened ground cut back between them; white eye rings and fangs, red
    eyes; a bar latch on its inside face; wide jambs on the wall face carved with running hooks, and a projecting
    lintel with scroll ends carved along its face."""
    w, h, fw, th, d = v["width"], v["height"], v["frame"], v["threshold"], v["depth"]
    th = max(th, 0.0)
    if th > 0.01:  # the threshold: a belian sill, its outer edge chamfered
        prof = Polygon([(0.0, 0.0), (d, 0.0), (d, th), (0.03, th), (0.0, th - 0.03)] if th > 0.04 else
                       [(0.0, 0.0), (d, 0.0), (d, th), (0.0, th)])
        m.add(sw.BELIAN, *ds.side_profile(prof, -w / 2, w / 2), piece="threshold")
    lw, lh_ = w - 2 * GAP, h - th - 2 * GAP  # the leaf
    z0 = th + GAP
    y0, y1 = max(0.02, 0.25 * d - 0.03), max(0.02, 0.25 * d - 0.03) + 0.07
    face = aso_face(lw, lh_)
    leaf = box(-lw / 2, 0.0, lw / 2, lh_)
    nb = 3
    strips = [(-lw / 2 + i * lw / nb, -lw / 2 + (i + 1) * lw / nb) for i in range(nb)]
    strips[0], strips[-1] = (-lw / 2 - 0.01, strips[0][1]), (strips[-1][0], lw / 2 + 0.01)
    # Ref: Kayan and Kenyah chief's doors (Art of the Ancestors "Gateways of entrance and egress"; Sarawak Museum
    # Berawan and Kejaman chief's doors): the whole leaf carved in low relief, a symmetrical aso face among
    # interlocking kelawit scrolls, the outlines left sharp and proud, the ground cut back and blackened, eye rings
    # and fangs picked out in white, red eyes.
    layers = [(sw.MOTIF_RED, "eye paint", face["eyes"], -0.036), (sw.MOTIF_WHITE, "white paint", face["white"], -0.04),
              (sw.BELIAN, "carving rims", face["rims"], -0.04), (sw.BELIAN, "carving", face["raised"], -0.03)]
    acc = _Acc()
    _inlay(acc, layers, strips, gap=0.0)
    for (colour, piece), (vs, fs) in acc.groups.items():  # the relief stands out of the leaf's face
        for V, F in zip(vs, fs):
            m.add(colour, V + (0.0, y0 + 0.03, z0), F, piece=piece)
    rest = leaf.difference(shapely.unary_union([face["motif"], face["eyes"], face["white"]]))
    for poly in _polygons(rest.simplify(dc.TOL), 1e-7):  # the sunk ground between the carving, blackened
        V, F = ds.front_profile(poly, 0.0, 0.012)
        m.add(sw.MOTIF_BLACK, V + (0.0, y0 + 0.03, z0), F, piece="black paint")
    m.add(sw.BELIAN, *_box(-lw / 2, y0 + 0.03 + 0.012, z0, lw / 2, y1, z0 + lh_), piece="leaf")  # its body
    xp = -w / 2 + GAP + 0.05  # the pivot pins on the hinge side, top and bottom
    yp = (y0 + y1) / 2
    m.add(sw.BELIAN, *_cyl((xp, yp, h - GAP - 0.04), (xp, yp, h + 0.06), 0.022, 0.02, 12), piece="pivot pins")
    m.add(sw.BELIAN, *_cyl((xp, yp, max(0.0, th - 0.05)), (xp, yp, z0 + 0.04), 0.022, 0.02, 12), piece="pivot pins")
    xl = w / 2 - GAP - 0.14  # the latch, on the leaf's inside face: a bar sliding in two staples
    zl = z0 + 0.5 * lh_
    tk = max(0.006, min(0.025, d - y1 - 0.004))
    m.add(sw.BELIAN, *_box(xl - 0.2, y1, zl - 0.025, xl + 0.12, y1 + tk, zl + 0.025), piece="latch")
    for xs_ in (xl - 0.12, xl + 0.04):
        m.add(sw.BELIAN, *_box(xs_ - 0.02, y1, zl - 0.04, xs_ + 0.02, y1 + tk + 0.006, zl + 0.04), piece="latch")
    # the jambs on the wall's face, carved (the carving and the jamb side by side, so no face hides behind another)
    hooks = _jamb_hooks(fw, h)
    for sx in (-1.0, 1.0):
        xc = sx * (w / 2 + fw / 2)
        jamb = box(-fw / 2, -SILL, fw / 2, h)
        dc._put(m, sw.BELIAN, affinity.translate(jamb.difference(hooks), xc, 0.0), -0.06, 0.0, "frame")
        dc._put(m, sw.BELIAN, affinity.translate(hooks, xc, 0.0), -0.085, 0.0, "frame carving")
    L = w + 2 * fw + 0.3
    lh = 0.12 + 0.5 * fw
    lint = _lintel_shape(L, lh)
    band = shapely.unary_union([_ribbon(np.vstack([[(x, 0.5 * lh)], _hook((x + 0.06, 0.5 * lh + 0.02), (1.0, 0.4),
                                                                          0.18 * lh, 1.1, cw=bool(i % 2))]),
                                        0.08 * lh, 0.03 * lh, 0.04 * lh)
                                for i, x in enumerate(np.arange(-L / 2 + 0.9 * lh, L / 2 - 1.1 * lh, 0.7 * lh))])
    band = band.intersection(lint.buffer(-0.12 * lh))
    dc._put(m, sw.BELIAN, affinity.translate(lint.difference(band), 0.0, h), -0.14, 0.0, "lintel")
    dc._put(m, sw.BELIAN, affinity.translate(band, 0.0, h), -0.165, 0.0, "lintel carving")


# =========================================================================== the catalogue
DESIGNS = (
    ds.Design("kelabit_nabang_ridge_cut", KIND, "Ridge cutting", "ground",
              "Kelabit nabang or kawang: a grassed trench cut across a ridge crest as a memorial of a great feast, "
              "seen against the sky from far off.",
              (_P("top_w", "Top width", 4.0, 1.0, 8.0), _P("depth", "Depth", 2.5, 0.5, 5.0),
               _P("length", "Length", 20.0, 5.0, 50.0, step=1.0, decimals=1),
               _P("slope", "Side slope", 45.0, 30.0, 60.0, step=1.0, unit="deg", decimals=0))),
    ds.Design("kelabit_perupun_stone_mound", KIND, "Stone mound", "ground",
              "Kelabit perupun: a great heap of hundreds of river stones with a kerb round its foot, a memorial "
              "and store of an elite family's wealth.",
              (_P("diameter", "Diameter", 8.0, 3.0, 15.0, step=0.5), _P("height", "Height", 2.0, 1.0, 3.5),
               _P("stone", "Stone size", 0.35, 0.15, 0.7, step=0.05),
               _P("flat", "Top flatness", 0.3, 0.0, 1.0, step=0.1, unit="x", decimals=1))),
    ds.Design("kelabit_ruma_kadang_gallery", KIND, "Kelabit longhouse", "ground",
              "Kelabit longhouse (ruma kadang): a long house on stilts, open inside with no family walls, a row of "
              "family hearths with drying racks along the front gallery and a wide tawa' gallery behind.",
              (_P("length", "Length", 34.0, 10.0, 80.0, step=1.0, decimals=1), _P("width", "Width", 12.0, 8.0, 18.0),
               _P("stilt", "Stilt height", 2.0, 1.0, 3.0),
               _P("families", "Families", 10, 2, 30, step=1, unit="", decimals=0))),
    ds.Design("kelabit_salt_spring_hut", KIND, "Salt-boiling shed", "ground",
              "Kelabit and Lun Bawang salt hut: halved oil drums of spring water boiling on a long clay hearth "
              "under an open shingled shelter, with its bamboo pipe line, spring well and racks of salt tubes.",
              (_P("length", "Length", 5.0, 3.0, 8.0), _P("width", "Width", 4.0, 3.0, 6.0),
               _P("pans", "Pans", 4, 2, 8, step=1, unit="", decimals=0),
               _P("pipe", "Pipe length", 10.0, 2.0, 40.0, step=1.0, decimals=1),
               _P("racks", "Smoking racks", 1, 0, 2, step=1, unit="", decimals=0))),
    ds.Design("kelabit_padi_field_bunds", KIND, "Wet padi field", "ground",
              "Kelabit highland wet padi: flooded rice plots between curving earth bunds stepping down in "
              "terraces, with their irrigation channel, bamboo water gates, plank crossings and a field hut.",
              (_P("area", "Area", 100.0, 30.0, 400.0, step=5.0, decimals=0),
               _P("plot", "Plot size", 25.0, 10.0, 60.0, step=1.0, decimals=0),
               _P("bund", "Bund width", 0.45, 0.3, 0.6, step=0.05), _P("step", "Terrace step", 0.3, 0.0, 1.5),
               _P("hut", "Field hut", 0, 0, 1, step=1, unit="", decimals=0))),
    ds.Design("kelabit_stone_urn_dolmen", KIND, "Jar burial dolmen", "ground",
              "Kelabit and Ngorek urn-dolmen: a rough-hewn stone burial jar up on river stones under a broad flat "
              "lid slab, from the central Borneo highlands.",
              (_P("jar_h", "Jar height", 1.1, 0.6, 1.6), _P("jar_d", "Jar diameter", 0.8, 0.5, 1.2),
               _P("lid_w", "Lid width", 1.5, 1.0, 2.0),
               _P("stones", "Support stones", 4, 2, 4, step=1, unit="", decimals=0))),
    ds.Design("kenyah_tree_of_life_mural", KIND, "Tree of life mural", "facade",
              "Kenyah kayu pengudip mural: a symmetrical tree of curling kelawit branches with the rhinoceros "
              "hornbill on top and aso and hornbills in the gaps, painted black, white, red and yellow on boards.",
              (_P("width", "Width", 4.0, 2.0, 8.0), _P("height", "Height", 3.0, 2.0, 4.0),
               _P("levels", "Branch levels", 4, 2, 7, step=1, unit="", decimals=0),
               _P("curl", "Tendril curl", 0.6, 0.0, 1.0, step=0.1, unit="x", decimals=1))),
    ds.Design("kenyah_belawing_pole", KIND, "Hornbill pole", "ground",
              "Kenyah belawing: a very tall ceremonial pole carved in stacked bands of aso, spirals and small "
              "hornbills between raised rings, topped by a painted rhinoceros hornbill with spread wings.",
              (_P("height", "Height", 12.0, 6.0, 18.0, step=0.5), _P("diameter", "Pole diameter", 0.4, 0.25, 0.6,
                                                                       step=0.05),
               _P("segments", "Carved segments", 4, 1, 8, step=1, unit="", decimals=0),
               _P("wingspan", "Hornbill wingspan", 1.5, 0.8, 2.5))),
    ds.Design("kenyah_aso_roof_finial", KIND, "Twin-aso roof finial", "ground",
              "Kenyah and Kayan roof finial: two aso dragon-dogs coiling up face to face in carved openwork, cut "
              "from one belian plank; click a pitched roof and it slots over the ridge.",
              (_P("width", "Width", 0.8, 0.4, 1.5, step=0.05), _P("height", "Height", 1.4, 0.6, 2.5, step=0.05),
               _P("thick", "Thickness", 0.1, 0.05, 0.2, step=0.01),
               _P("curl", "Curl", 0.6, 0.0, 1.0, step=0.1, unit="x", decimals=1))),
    ds.Design("kenyah_chief_door", KIND, "Chief's carved door", "wall",
              "Kenyah and Kayan chief's apartment door: a heavy belian leaf carved with a symmetrical aso face and "
              "kelawit tendrils, on pivot pins over a raised threshold, in carved jambs under a scrolled lintel.",
              (_P("width", "Width", 0.9, 0.7, 1.2, step=0.05), _P("height", "Height", 1.9, 1.6, 2.3, step=0.05),
               _P("frame", "Frame width", 0.2, 0.1, 0.4, step=0.02),
               _P("threshold", "Threshold height", 0.25, 0.0, 0.5, step=0.05),
               _P("depth", "Push in", 0.3, 0.1, 0.6, step=0.05))),
)
BUILDERS = {k: _built(f) for k, f in {
    "kelabit_nabang_ridge_cut": _nabang_ridge_cut, "kelabit_perupun_stone_mound": _perupun_stone_mound,
    "kelabit_ruma_kadang_gallery": _kelabit_longhouse, "kelabit_salt_spring_hut": _salt_hut,
    "kelabit_padi_field_bunds": _padi_field, "kelabit_stone_urn_dolmen": _urn_dolmen,
    "kenyah_tree_of_life_mural": _tree_of_life_mural, "kenyah_belawing_pole": _belawing_pole,
    "kenyah_aso_roof_finial": _aso_finial, "kenyah_chief_door": _chief_door,
}.items()}

sw.register(DESIGNS, BUILDERS, outlines={"kenyah_chief_door": _door_outline}, doorlike=("kenyah_chief_door",), on_ridge=("kenyah_aso_roof_finial",), words=WORDS)
