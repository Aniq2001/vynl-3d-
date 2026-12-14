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


def _turn_all(m, angle):
    """Turn everything drawn so far *angle* about the upright through the origin."""
    c, s_ = math.cos(angle), math.sin(angle)
    for vs, _f in m.groups.values():
        for i, v in enumerate(vs):
            vs[i] = np.column_stack([c * v[:, 0] - s_ * v[:, 1], s_ * v[:, 0] + c * v[:, 1], v[:, 2]])


def _tree(m, x, y, z, h, rng):
    """A forest tree: a leaning trunk with buttress flare and a crown of three leafy masses."""
    lean = (rng.random() - 0.5) * 0.08 * h
    zs = np.linspace(0.0, 0.72 * h, 6)
    m.add(sw.BARK, *ds._tube([(x + lean * (t / h), y, z - 0.05 + t) for t in zs],
                             [0.05 * h * (1.0 - 0.5 * t / h) + (0.04 * h if t == 0 else 0.0) for t in zs], 12),
          piece="trunks")
    d = 0.42 * h
    top = (x + 0.72 * lean, y, z + 0.72 * h)
    for k, colour in enumerate((ds.LEAF, ds.LEAF_DARK, ds.LEAF_LIGHT)):
        a = 2 * math.pi * k / 3 + rng.random()
        m.add(colour, *ds._ellipsoid(top[0] + 0.22 * d * math.cos(a), top[1] + 0.22 * d * math.sin(a),
                                     top[2] + 0.1 * d * k, 0.45 * d, 0.45 * d, 0.32 * d, 14, 7), piece="crowns")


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
    """A fern clump: fronds arching out and down, each a chain of thin blades with leaflets along it."""
    for k in range(fronds):
        a = 2 * math.pi * (k + 0.4 * rng.random()) / fronds
        L = size * (0.7 + 0.5 * rng.random())
        c, s = math.cos(a), math.sin(a)
        pts = [np.array([x, y, z])]
        for i in range(1, 5):  # rises, then arches over
            t = i / 4
            pts.append(np.array([x + c * L * t, y + s * L * t, z + L * (0.75 * t - 0.65 * t * t)]))
        for i in range(4):
            w = 0.09 * size * (1.0 - 0.18 * i)
            m.add(ds.LEAF_DARK, *_stick(pts[i], pts[i + 1], w, 0.006, up=(0.0, 0.0, 1.0)), piece=piece)
            mid = (pts[i] + pts[i + 1]) / 2
            for side in (-1.0, 1.0):  # a leaflet each side
                tip = mid + np.array([-s * side, c * side, 0.1]) * 0.16 * size * (1.0 - 0.2 * i)
                m.add(ds.LEAF, *_stick(mid, tip, 0.05 * size, 0.004, up=(0.0, 0.0, 1.0)), piece=piece)


# =========================================================================== the nabang ridge cutting
# Ref: kawang / nabang are Kelabit feast monuments cut into the land, not built of stone: a trench across a ridge
# crest, seen against the skyline, made for a big irau (funeral feast) of an elite family; cuttings recorded by
# Harrisson and by Janowski round Bario and Pa' Dalih are 1-8 m wide at the top and up to 5 m deep, the sides
# grassed over at 30-60 degrees, a footpath along the ridge running through (Journal of Borneo-Kalimantan; Borneo
# Languages "Marking the landscape" recordings; Sarawak Museum Kelabit megalith pages).
def _ridge_ground(x, L, depth, M):
    """The ridge's height along its fall (x): a round crest at x = 0 falling *depth* at the cutting's ends (L), then
    on down the flanks to the model's ends (M beyond)."""
    g = min(4.0 * depth / L, 0.7)
    Hc = depth + g * M + 0.8
    u = np.abs(2.0 * np.asarray(x, float) / L)
    within = Hc - depth * u * u
    beyond = Hc - depth - g * (np.abs(x) - L / 2)
    return np.where(u <= 1.0, within, beyond), Hc


def _nabang_ridge_cut(m, v):
    """A grassed trench (nabang) across a ridge crest: its floor level at the crest less *depth*, its sides sloping
    up at *slope* (steeper when a narrow deep cutting has no room for a floor: then a V), running *length* through
    the crest (front to back, y); the ridge falls away either side of it. Tufts of grass along its lips, ferns on
    the flanks, the forest left standing along the ridge and the ridge's footpath running through it."""
    W, depth, L, slope = v["top_w"], v["depth"], v["length"], math.radians(v["slope"])
    hb = max(0.15, W / 2 - depth / math.tan(slope))  # half the floor's width
    M = max(3.0, 0.25 * L)
    Y = W / 2 + max(6.0, 1.5 * W)
    xs = np.unique(np.concatenate([np.linspace(-L / 2 - M, L / 2 + M, 73), [-L / 2, 0.0, L / 2, -0.35, 0.35]]))
    ys = np.unique(np.concatenate([np.linspace(-Y, Y, 41), np.linspace(hb, W / 2, 7), -np.linspace(hb, W / 2, 7),
                                   np.linspace(-hb, hb, 5)]))
    rng = np.random.default_rng(61)
    G, Hc = _ridge_ground(xs, L, depth, M)
    u = np.clip(np.abs(2 * xs / L) - 1.0, 0.0, 1.0)  # beyond the cutting's ends the flanks are a little uneven
    G = G[:, None] + (u[:, None] * 0.08 * depth) * np.sin(ys[None, :] * 0.9 + 1.3)
    F = Hc - depth
    T = F + np.clip(np.abs(ys) - hb, 0.0, None) * depth / (W / 2 - hb)
    S = np.minimum(G, T[None, :])
    cx, cy = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
    floor = (np.abs(cx)[:, None] < L / 2) & (np.abs(cy)[None, :] < hb)
    every = np.ones_like(floor)
    m.add(ds.SOIL, *_field(xs, ys, S - 0.03, np.zeros_like(S), every), piece="soil")
    m.add(GRASS, *_field(xs, ys, S, S - 0.06, ~floor), piece="grass")
    m.add(ds.SOIL, *_field(xs, ys, S + 0.03, S, floor), piece="trench floor")
    path = (np.abs(cx)[:, None] < 0.35) & np.ones((1, len(cy)), bool) & ~floor
    m.add(ds.SOIL, *_field(xs, ys, S + 0.025, S - 0.01, path), piece="path")

    def height(x, y):
        g, _ = _ridge_ground(np.array([x]), L, depth, M)
        return float(min(g[0], F + max(0.0, abs(y) - hb) * depth / (W / 2 - hb)))

    for _ in range(260):  # tufts: most along the cutting's lips and sides
        x = (rng.random() - 0.5) * (L + 2 * M) * 0.96
        y = (rng.random() - 0.5) * 2 * Y * 0.96 if rng.random() < 0.4 else \
            (1 if rng.random() < 0.5 else -1) * (hb + rng.random() * (W / 2 - hb + 0.8))
        if abs(x) < 0.4:
            continue
        _tuft(m, x, y, height(x, y), 0.25 + 0.2 * rng.random(), rng)
    for _ in range(18):  # ferns on the flanks beyond the cutting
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
    """(core profile, stones [(x, y, z, size)], kerb stones [(x, y, z, size, yaw)]) of a mound."""
    R = D / 2
    ks = 1.25 * stone
    Rc, Hc = R - 0.9 * ks, max(0.4 * H, H - 0.35 * stone)
    prof, rf = _mound_profile(Rc, Hc, flat)
    P = np.array(prof + ([(0.0, Hc)] if rf > 1e-9 else []))
    seg = np.hypot(*np.diff(P, axis=0).T)
    s_all = np.concatenate([[0.0], np.cumsum(seg)])
    f = 1.0
    while True:
        gap = 0.85 * stone * f
        rings = np.arange(0.5 * gap, s_all[-1] + 1e-9, gap)
        stones = []
        for j, s in enumerate(rings):
            i = min(np.searchsorted(s_all, s, side="right") - 1, len(seg) - 1)
            t = (s - s_all[i]) / max(seg[i], 1e-12)
            r, z = P[i] + t * (P[i + 1] - P[i])
            tang = (P[i + 1] - P[i]) / max(seg[i], 1e-12)
            nrm = np.array([-tang[1], tang[0]])  # out of the mound (the profile runs foot to top)
            if nrm[0] < 0 and nrm[1] < 0:
                nrm = -nrm
            r, z = r + 0.22 * stone * nrm[0], z + 0.22 * stone * nrm[1]
            if r < 0.5 * stone * f:
                stones.append((0.0, 0.0, z, stone))
                continue
            n = max(3, int(round(2 * math.pi * r / (0.92 * stone * f))))
            off = 0.37 * j
            for q in range(n):
                h = ((j * 7 + q * 13) % 10) / 10, ((j * 3 + q * 11) % 7) / 7  # a fixed, uneven scatter
                a = off + 2 * math.pi * (q + 0.35 * (h[1] - 0.5)) / n
                rr = r + 0.18 * stone * (h[0] - 0.5)
                stones.append((rr * math.cos(a), rr * math.sin(a), z + 0.1 * stone * (h[1] - 0.5),
                               stone * (0.75 + 0.5 * h[0])))
        if len(stones) <= MAX_STONES:
            break
        f *= 1.08
    nk = max(12, int(round(2 * math.pi * (R - 0.55 * ks) / (1.05 * ks))))
    kerb = [((R - 0.55 * ks) * math.cos(2 * math.pi * q / nk), (R - 0.55 * ks) * math.sin(2 * math.pi * q / nk),
             0.5 * ks, ks, 2 * math.pi * q / nk) for q in range(nk)]
    return prof, stones, kerb


def mound_stone_count(D, H, stone, flat) -> int:
    """How many stones lie over a perupun's core (MAX_STONES at most: smaller stones then spread out)."""
    return len(_mound_plan(D, H, stone, flat)[1])


def _perupun_stone_mound(m, v):
    """A heap of river and field stones over an earth-and-stone core, a kerb of bigger upright stones round its
    foot, moss on the stones and ferns growing out between them; *diameter* across the kerb, *height* to the top
    stone, *flat* how wide its top is flattened."""
    D, H, stone, flat = v["diameter"], v["height"], v["stone"], v["flat"]
    prof, stones, kerb = _mound_plan(D, H, stone, flat)
    rng = np.random.default_rng(62)
    core = [(0.0, 0.0)] + prof + ([(0.0, prof[-1][1])] if prof[-1][0] > 1e-9 else [])
    m.add(sw.GRANITE, *sw.lathe(core, 40), piece="mound")
    for x, y, z, s in stones:
        rx, ry = s / 2 * (0.8 + 0.4 * rng.random()), s / 2 * (0.7 + 0.3 * rng.random())
        m.add(sw.GRANITE, *_rock((x, y, z), rx, ry, s * (0.26 + 0.1 * rng.random()), rng), piece="stones")
        if rng.random() < 0.08:  # a patch of moss on its top
            m.add(MOSS, *_rock((x, y, z + 0.2 * s), 0.6 * rx, 0.6 * ry, 0.1 * s, rng, 6, 3, 0.1), piece="moss")
    for x, y, z, s, a in kerb:
        m.add(sw.GRANITE, *_rock((x, y, z), 0.3 * s, 0.55 * s, 0.5 * s, rng, 7, 4, 0.18, yaw=a), piece="kerb")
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
    d = top - foot
    L = float(np.linalg.norm(d))
    u = d / L
    side = _cross3(u, (0.0, 0.0, 1.0))
    side /= np.linalg.norm(side)
    up = _cross3(side, u)
    h = w / 2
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
        _bamboo(m, (cx, cy, z), (cx, cy, z + h), r, piece="racks", n=8, every=0.5)
    for t in tiers:
        zt = z + t
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
            m.add(sw.BAMBOO, *_cyl((ax, ay, zt), (bx, by, zt), 0.022, 0.022, 8), piece="racks")
        for cx, cy in corners:
            _lashing(m, (cx, cy, zt), (0.0, 0.0, 1.0), r, turns=1, n=8)
        k = max(3, int(w / 0.15))
        for i in range(k):  # slats across, lying on the rails
            sx = x - w / 2 + (i + 0.5) * w / k
            m.add(sw.BAMBOO, *_cyl((sx, y - d / 2, zt + 0.035), (sx, y + d / 2, zt + 0.035), 0.014, 0.014, 6),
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
    zr = zp + (W / 2) * math.tan(LH_PITCH)  # the ridge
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
    ze = zp - LH_EAVE * t  # the eaves
    nr = rafter_count(L)
    for side in (-1.0, 1.0):
        y_eave = W / 2 + side * (W / 2 + LH_EAVE)
        normal = np.array([0.0, side * math.sin(LH_PITCH), math.cos(LH_PITCH)])
        for i in range(nr):
            x = -L / 2 - LH_END + 0.04 + i * (L + 2 * LH_END - 0.08) / (nr - 1)
            a = np.array([x, y_eave, ze]) - 0.11 * normal
            b = np.array([x, W / 2, zr]) - 0.11 * normal
            m.add(sw.BELIAN, *_bar(a, b, 0.06, 0.1, up=normal, seg=0.9), piece="rafters")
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
        for rrow in range(rows):
            s0 = rrow * (sl_len - 0.15)
            lift = 0.006 * rrow  # each row lies over the one above it
            for i in range(ns):
                x = -L / 2 - LH_END + (i + 0.5) * sw_
                c = top + down * (s0 + sl_len / 2) + normal * (0.003 + lift) + np.array([x, 0.0, 0.0])
                m.add(ZINC, *_bar(c - down * sl_len / 2, c + down * sl_len / 2, sw_ - 0.008, 0.006, up=normal,
                                  seg=1.0), piece="roof")
                for q in range(4):  # its ribs
                    cq = c + np.array([(q - 1.5) * sw_ / 4, 0.0, 0.0]) + normal * 0.012
                    m.add(ZINC, *_obox(cq, R, 0.012, sl_len / 2, 0.009), piece="roof")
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
    hw = min(0.8, 0.5 * seg)
    doors = [0.0] if L < 30 else [-L / 4, L / 4]
    dw = min(0.9, 0.6 * seg)
    rows_h = 0.24
    nrow = int(LH_WALL / rows_h)
    for r in range(nrow):
        z0, z1 = Sf + r * rows_h + 0.005, Sf + (r + 1) * rows_h - 0.005
        cuts = [(x - 0.07, x + 0.07) for x in xs]
        if z1 > Sf + 0.85 and z0 < Sf + 1.65:
            cuts += [(x - hw / 2, x + hw / 2) for x in fam]  # a window by each hearth
        cuts += [(x - dw / 2, x + dw / 2) for x in doors]
        for a, b in _minus(-L / 2, L / 2, cuts):
            m.add(sw.TIMBER_LIGHT, *_box(a, -0.025 - 0.006 * (r % 2), z0, b, 0.005, z1), piece="walls")
    for x in fam:  # window sills, heads and a shutter propped open below each
        m.add(sw.BELIAN, *_box(x - hw / 2 - 0.05, -0.08, Sf + 0.80, x + hw / 2 + 0.05, 0.05, Sf + 0.86), piece="windows")
        m.add(sw.BELIAN, *_box(x - hw / 2 - 0.05, -0.06, Sf + 1.64, x + hw / 2 + 0.05, 0.05, Sf + 1.70), piece="windows")
        m.add(sw.TIMBER_LIGHT, *_obox((x, -0.30, Sf + 1.78), np.column_stack([[1, 0, 0], [0, math.cos(1.1), math.sin(1.1)],
                                                                              [0, -math.sin(1.1), math.cos(1.1)]]),
                                      hw / 2, 0.36, 0.015), piece="shutters")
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
            half = W / 2 if z1 <= zp else (zr - z1) / t - 0.02
            if half > 0.1:
                m.add(sw.TIMBER_LIGHT, *_box(xg, W / 2 - half, z0, xg + inward * (0.025 + 0.006 * (r % 2)),
                                             W / 2 + half, z1), piece="walls")
            z += rows_h
            r += 1
    # back parapet of the tawa', its rail, balusters and benches inside
    m.add(sw.TIMBER_LIGHT, *_box(-L / 2, W - 0.03, Sf, L / 2, W, Sf + 0.55), piece="verandah")
    m.add(sw.BELIAN, *_box(-L / 2, W - 0.07, Sf + 0.88, L / 2, W + 0.01, Sf + 0.95), piece="verandah")
    nbal = int(L / 0.3)
    for i in range(nbal + 1):
        x = -L / 2 + 0.05 + i * (L - 0.1) / nbal
        m.add(sw.BELIAN, *_box(x - 0.02, W - 0.05, Sf + 0.55, x + 0.02, W - 0.01, Sf + 0.88), piece="verandah")
    for x0 in np.arange(-L / 2 + 0.3, L / 2 - 1.5, 3.2):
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
                                        (0.5 * pr, 0.12 * pr)], (x, yh, Sf + 0.245), (0, 0, 1), 16), piece="pots")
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
                  piece="landing")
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
    fire tunnel, a chimney at its far end and halved oil drums of brine set in a row on top; a split-bamboo pipe line
    on lashed crutches bringing spring water *pipe* metres from a log-lined spring well; bamboo racks of salt tubes
    smoking over the fire, firewood stacked by the hut and rattan baskets of salt."""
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
    rows = 1 if n * 0.68 <= L - 0.8 else 2
    cols = int(math.ceil(n / rows))
    pitch = min(0.68, (L - 0.8) / cols)
    Rp = min(0.29, (pitch - 0.08) / 2)  # a pan's radius (half a drum's width)
    lp = 0.86  # its length, across the hearth
    Lh, Wh, Hh = cols * pitch + 0.45, rows * (lp + 0.12) + 0.22, 0.55
    yrow = [0.0] if rows == 1 else [-(lp + 0.12) / 2, (lp + 0.12) / 2]
    arc = np.linspace(0.0, math.pi, 11)
    hole = shapely.unary_union([Polygon([(y - 0.2, 0.04), (y + 0.2, 0.04)] + list(zip(
        y + 0.2 * np.cos(arc), 0.24 + 0.14 * np.sin(arc)))) for y in yrow])  # the arched fire tunnels
    body = box(-Wh / 2, 0.0, Wh / 2, Hh).difference(hole)
    for poly in _polygons(body, 1e-8):
        m.add(CLAY, *ds.side_profile(poly, -Lh / 2, Lh / 2), piece="hearth")
    m.add(CLAY, *_box(-Lh / 2 - 0.05, -Wh / 2 - 0.05, Hh, Lh / 2 + 0.05, Wh / 2 + 0.05, Hh + 0.06), piece="hearth")
    for y in yrow:  # the stoking mouth: embers, flames and logs pushed in
        m.add(ASH, *_box(-Lh / 2 + 0.02, y - 0.18, 0.04, Lh / 2 - 0.02, y + 0.18, 0.07), piece="ash")
        for q in range(5):
            x = -Lh / 2 + 0.15 + q * (Lh - 0.3) / 4
            m.add(EMBER, *_rock((x, y + 0.08 * (rng.random() - 0.5), 0.09), 0.08, 0.06, 0.035, rng, 6, 3), piece="fire")
            m.add(EMBER, *_cyl((x, y, 0.08), (x + 0.03, y, 0.2 + 0.06 * rng.random()), 0.05, 0.008, 6), piece="fire")
        for q in range(3):
            yy = y + (q - 1) * 0.09
            m.add(sw.TIMBER_LIGHT, *_cyl((-Lh / 2 - 0.7, yy, 0.12), (-Lh / 2 + 0.6, yy + 0.02, 0.1), 0.045, 0.04, 8),
                  piece="firewood")
    m.add(ZINC, *_cyl((Lh / 2 - 0.2, 0.0, Hh + 0.06), (Lh / 2 - 0.2, 0.0, ridge + 0.6), 0.11, 0.11, 14),
          piece="chimney")
    m.add(ZINC, *_cyl((Lh / 2 - 0.2, 0.0, ridge + 0.6), (Lh / 2 - 0.2, 0.0, ridge + 0.68), 0.2, 0.05, 14),
          piece="chimney")
    zt = Hh + 0.06 + 0.012
    k = 0
    for c in range(cols):
        for y in yrow:
            if k >= n:
                break
            x = -Lh / 2 + 0.22 + (c + 0.5) * pitch
            m.add(sw.CAST_IRON, *_trough((x, y, zt), lp, Rp, 0.006, 16, turn=math.pi / 2), piece="pans")
            fill = np.linspace(math.pi + 0.45, 2 * math.pi - 0.45, 12)
            ri = Rp - 0.008
            seg_ = Polygon(np.column_stack([ri * np.cos(fill), ri * np.sin(fill)]))
            V, F = ds.side_profile(seg_, -(lp / 2 - 0.012), lp / 2 - 0.012)
            V = np.column_stack([-V[:, 1], V[:, 0], V[:, 2]])  # the brine's length along y
            m.add(WATER, V + (x, y, zt), F, piece="brine")
            for q in range(2):  # a crust of salt crystals forming on the brine
                m.add(SALT, *_rock((x + (q - 0.5) * 0.2 * Rp, y + (q - 0.5) * 0.3, zt + ri * math.sin(math.pi + 0.45)),
                                   0.06, 0.05, 0.012, rng, 6, 3), piece="salt")
            k += 1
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
    # ---- the spring well and the bamboo pipe line
    x_end = -L / 2 + 0.25
    x_start = x_end - P
    z_end, z_start = Hh + 0.55, Hh + 0.55 + min(0.8, 0.02 * P)
    m.add(sw.BELIAN, *_box(x_end - 0.1, -0.25, Hh + 0.06, x_end + 0.45, 0.25, Hh + 0.4), piece="header tank")
    nseg = max(1, int(math.ceil(P / 3.0)))
    for i in range(nseg):
        a, b = x_start + P * i / nseg, x_start + P * (i + 1) / nseg
        za = z_start + (z_end - z_start) * (a - x_start) / P
        zb = z_start + (z_end - z_start) * (b - x_start) / P
        m.add(sw.BAMBOO, *_pipe_trough((a, 0.0, za), (b, 0.0, zb), 0.055, 0.009, 10), piece="bamboo pipe")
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
    wx = x_start - 0.7
    for c in range(4):  # the log-lined spring well, notched at its corners
        z0 = c * 0.16
        for sy in (-1, 1):
            m.add(sw.BELIAN, *_cyl((wx - 0.75, sy * 0.62, z0 + 0.08), (wx + 0.75, sy * 0.62, z0 + 0.08), 0.08, 0.08, 10),
                  piece="spring well")
            m.add(sw.BELIAN, *_cyl((wx + sy * 0.62, -0.75, z0 + 0.16), (wx + sy * 0.62, 0.75, z0 + 0.16), 0.08, 0.08,
                                   10), piece="spring well")
    m.add(WATER, *_box(wx - 0.54, -0.54, 0.0, wx + 0.54, 0.54, 0.52), piece="water")
    m.add(sw.BAMBOO, *_pipe_trough((wx + 0.2, 0.0, 0.55), (x_start, 0.0, z_start), 0.05, 0.008, 8), piece="intake")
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
RICE_ROWS = 4000  # the most seedling rows over the whole field (rows spread out on a very big field)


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
        g = line.buffer(w / 2, cap_style=2).intersection(big)
        for poly in _polygons(g, 1e-7):
            m.add(ds.SOIL, *ds.prism(poly, 0.0, top - 0.07), piece="bunds")
        g2 = line.buffer(0.36 * w, cap_style=2).intersection(big)
        for poly in _polygons(g2, 1e-7):
            m.add(ds.SOIL, *ds.prism(poly, top - 0.07 - 1e-3, top), piece="bunds")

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
    spacing = max(0.3, n * n * p / RICE_ROWS)
    for j in range(n):
        for i in range(n):
            X, Y = plot_grid(i, j, 0.3 * w)
            m.add(WATER, *_field(X, Y, np.full(X.shape, base[j] + WATER_D), np.full(X.shape, base[j]), every),
                  piece="water")
            if (i * 7 + j * 3) % 5 == 4 and n > 1:
                continue  # one plot in five just flooded, not planted yet
            x0, x1 = -A / 2 + i * p + 0.06 * p + w, -A / 2 + (i + 1) * p - 0.06 * p - w
            grown = 0.14 + 0.1 * ((i * 5 + j * 11) % 4) / 3  # planted a week or two apart
            for x in np.arange(x0 + spacing / 2, x1, spacing):
                ya, yb_ = float(yb(j, x)) + w, float(yb(j + 1, x)) - w
                if yb_ - ya > 0.3:
                    h = grown + 0.03 * math.sin(3.1 * x + j)
                    zc = base[j] + 0.03 + (WATER_D + h - 0.03) / 2
                    m.add(GRASS, *_bar((x, ya, zc), (x, yb_, zc), 0.04, WATER_D + h - 0.03, up=(0.0, 0.0, 1.0),
                                       seg=max(2.5, p / 6)), piece="rice")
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
                                   hy + sy * hd / 2 + 0.05, hf - 0.03), piece="hut floor")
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
    r = np.hypot(V[:, 0], V[:, 1])
    ang = np.arctan2(V[:, 1], V[:, 0])
    bump = 1.0 + 0.02 * np.sin(5 * ang + 3 * V[:, 2]) + 0.012 * np.sin(11 * ang + 1.7) + 0.01 * (rng.random(len(V)) - 0.5)
    V[:, 0], V[:, 1] = V[:, 0] * bump, V[:, 1] * bump  # hewn by hand: not quite round
    V[:, 0] *= D / np.ptp(V[:, 0])
    V[:, 1] *= D / np.ptp(V[:, 1]) * 0.98
    V[:, 2] += z0
    m.add(sw.GRANITE, V, F, piece="jar")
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
    if not geom.is_valid:  # folded on itself in a tight curl: join its short lengths instead
        rings = np.stack([L[:-1], L[1:], R[1:], R[:-1], L[:-1]], axis=1)
        quads = shapely.make_valid(shapely.polygons(rings))
        joints = shapely.buffer(shapely.points(pts[1:-1:3]), w[1:-1:3, 0], quad_segs=4)
        geom = shapely.union_all(np.concatenate([quads, joints]))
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
    for i, (sx, sy) in enumerate(((-0.05, 0.2), (-0.18, 0.16), (-0.28, 0.06))):  # crest curls sweeping back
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
    branches, ends = [], []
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
    hb = H - bw - 0.03 * H - top
    hs = min(hb, 0.42 * W / 1.06)
    bird = {k: affinity.translate(g, 0.12 * hs, top + 0.008 * H) for k, g in hornbill_shape(hs, -1.0).items()}
    aso, birds = [], []
    for k in range(min(levels - 1, 3)):
        z = base + (k + 1.05) * gap
        reach = reach0 * (1.0 - 0.38 * (k + 0.5) / max(1, levels - 1))
        sz = min(0.85 * gap, 0.32 * reach)
        for f in (1.0, -1.0):
            a = aso_shape(sz, -f)  # facing in, towards the trunk
            aso.append({n: affinity.translate(g, f * 0.52 * reach, z) for n, g in a.items()})
    bs = min(0.45 * gap, 0.16 * W)
    for f in (1.0, -1.0):
        b = hornbill_shape(bs, f)
        birds.append({n: affinity.translate(g, f * 0.62 * reach0 * 0.7, top - 0.1 * gap) for n, g in b.items()})
    return {"trunk": trunk_all, "branches": branches, "hornbill": bird, "aso": aso, "birds": birds,
            "field": box(-W / 2 + bw, bw, W / 2 - bw, H - bw), "border": bw, "ends": ends, "w0": w0}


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


def _inlay(m, layers, strips, gap=0.003, tol=dc.TOL):
    """Paint layers [(colour, piece, geom, out)] laid on plank *strips* (x0, x1), topmost first: each layer keeps
    only what the layers above it leave uncovered, and each is cut at the planks' joints, so no face hides behind
    another (the Designs panel's flat pictures draw them in the right order) and the joints show through the paint.
    Each piece stands from the wall (y = 0) out to its own *out* (y < 0)."""
    taken = None
    for colour, piece, geom, out in layers:
        g = geom if taken is None else geom.difference(taken)
        taken = geom if taken is None else taken.union(geom)
        g = shapely.make_valid(g.simplify(tol)).buffer(0)
        if g.is_empty:
            continue
        x0, z0, x1, z1 = g.bounds
        cut = [box(a + gap / 2, z0 - 1, b - gap / 2, z1 + 1) for a, b in strips if b >= x0 and a <= x1]
        shapely.prepare(g)
        for part in shapely.intersection(g, np.array(cut, dtype=object)):
            if not part.is_empty:
                dc._put(m, colour, part, out, 0.0, piece)


def _tree_of_life_mural(m, v):
    """A Kenyah tree-of-life mural hung on a wall (all of it in front, y < 0): painted plank boards in a raised
    belian frame with a running red kelawit pattern, a black ground, the white tree with a yellow line down the
    middle of its trunk and branches and red dots in its spirals' eyes, the hornbill on top (red casque, yellow
    beak, black feather marks), aso and small hornbills in the gaps. The colours stand a few millimetres proud of
    each other like a lightly cut relief, and the plank joints show through the paint."""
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
    tree = shapely.unary_union([s["trunk"], *s["branches"]]).intersection(F)
    inlay = tree.buffer(-s["w0"] * 0.3, join_style=1)
    dots = shapely.unary_union([Point(p).buffer(0.014 * H, 12) for p in s["ends"]] +
                               [g["eye"] for g in aso] + [hb["eye"]] + [g["eye"] for g in birds])
    white = shapely.unary_union([tree, hb["body"]] + [g["head"] for g in aso] + [g["body"] for g in birds])
    layers = [
        (sw.MOTIF_RED, "border paint", _kelawit_border(W, H, 0.7 * bw), -0.054),
        (sw.BELIAN, "border", frame, -0.05),
        (sw.MOTIF_RED, "accents", dots.intersection(F), -0.039),
        (sw.MOTIF_BLACK, "hornbill marks", hb["details"].intersection(hb["body"]), -0.037),
        (sw.MOTIF_YELLOW, "tree inlay", inlay, -0.037),
        (sw.MOTIF_RED, "casque", hb["casque"].intersection(F), -0.037),
        (sw.MOTIF_YELLOW, "beak", hb["beak"].intersection(F), -0.035),
        (sw.MOTIF_YELLOW, "aso teeth", shapely.unary_union([g["teeth"] for g in aso]).intersection(F), -0.036),
        (sw.MOTIF_RED, "small hornbills", shapely.unary_union([g["casque"] for g in birds] +
                                                              [g["beak"] for g in birds]).intersection(F), -0.036),
        (sw.MOTIF_WHITE, "hornbill", hb["body"].intersection(F), -0.034),
        (sw.MOTIF_WHITE, "aso figures", shapely.unary_union([g["head"] for g in aso]).intersection(F), -0.034),
        (sw.MOTIF_WHITE, "small hornbills", shapely.unary_union([g["body"] for g in birds]).intersection(F), -0.034),
        (sw.MOTIF_WHITE, "tree", white.intersection(F), -0.034),
        (sw.MOTIF_BLACK, "ground paint", F, -0.03),
        (sw.TIMBER_LIGHT, "boards", whole, -0.028),  # the bare planks between the frame and the painted field
    ]
    _inlay(m, layers, strips, tol=max(dc.TOL, 0.0005 * H))  # a millimetre or so: finer than the paint's edge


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


def _relief_on_pole(m, colour, geom, r, th0, z0, depth, piece):
    """*geom* (x, z drawn flat, its middle at x = 0) carved standing *depth* proud of a pole of radius *r*."""
    geom = shapely.segmentize(shapely.make_valid(geom.simplify(0.002)).buffer(0), 0.03)
    for poly in _polygons(geom, 1e-7):
        m.add(colour, *_wrap(ds.front_profile(poly, -depth, 0.01 * r), r, th0, z0), piece=piece)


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
    origin and facing the front (-y)."""
    b = span
    zb = 0.16 * b  # the body's middle
    m.add(sw.MOTIF_BLACK, *ds._ellipsoid(0.0, 0.0, zb, 0.12 * b, 0.25 * b, 0.12 * b, 18, 10), piece="hornbill")
    m.add(sw.MOTIF_BLACK, *_cyl((0.0, -0.18 * b, zb + 0.05 * b), (0.0, -0.27 * b, zb + 0.19 * b), 0.06 * b,
                                0.05 * b, 14), piece="hornbill")
    m.add(sw.MOTIF_BLACK, *ds._ellipsoid(0.0, -0.29 * b, zb + 0.22 * b, 0.07 * b, 0.08 * b, 0.07 * b, 16, 9),
          piece="hornbill")
    for sx in (-1.0, 1.0):  # white eye rings and red eyes
        m.add(sw.MOTIF_WHITE, *ds._ellipsoid(sx * 0.062 * b, -0.31 * b, zb + 0.235 * b, 0.012 * b, 0.022 * b,
                                             0.022 * b, 10, 6), piece="feather paint")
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
                                     0.012 * b, 10), piece="casque")
    # wings spread up and out in a shallow V, each a carved board with fingered tip feathers
    half = span / 2
    wing = Polygon([(0.06 * b, 0.0), (0.25 * half, 0.05 * b), (0.55 * half, 0.12 * b), (0.8 * half, 0.2 * b),
                    (half, 0.3 * b), (0.97 * half, 0.24 * b), (0.9 * half, 0.25 * b), (0.88 * half, 0.17 * b),
                    (0.8 * half, 0.18 * b), (0.78 * half, 0.1 * b), (0.68 * half, 0.1 * b), (0.66 * half, 0.03 * b),
                    (0.55 * half, 0.02 * b), (0.4 * half, -0.06 * b), (0.2 * half, -0.08 * b), (0.06 * b, -0.07 * b)])
    stripes = shapely.unary_union([box(f * half, -0.2 * b, (f + 0.05) * half, 0.4 * b) for f in (0.5, 0.62, 0.74)]
                                  ).intersection(wing.buffer(-0.01 * b))
    for sx in (-1.0, 1.0):
        g, st = (wing, stripes) if sx > 0 else (affinity.scale(wing, -1, 1, origin=(0, 0)),
                                                 affinity.scale(stripes, -1, 1, origin=(0, 0)))
        _put_at(m, sw.MOTIF_BLACK, g.difference(st), -0.02 * b, 0.02 * b, "wings", (0.0, 0.02 * b, zb + 0.02 * b))
        _put_at(m, sw.MOTIF_WHITE, st, -0.024 * b, 0.024 * b, "feather paint", (0.0, 0.02 * b, zb + 0.02 * b))
    # the long tail: white, barred black, drooping behind
    tail = Polygon([(0.15 * b, 0.05 * b), (0.62 * b, -0.06 * b), (0.66 * b, -0.02 * b), (0.68 * b, -0.1 * b),
                    (0.6 * b, -0.13 * b), (0.14 * b, -0.04 * b)])
    cuts = [0.0, 0.35, 0.39, 0.47, 0.51, 2.0]  # white, black bar, white, black bar, white (along the tail)
    bands = [tail.intersection(box(cuts[i] * b, -0.3 * b, cuts[i + 1] * b, 0.3 * b)) for i in range(5)]
    for g, colour, th, piece in ((shapely.unary_union(bands[0::2]), sw.MOTIF_WHITE, 0.035, "tail"),
                                 (shapely.unary_union(bands[1::2]), sw.MOTIF_BLACK, 0.04, "feather paint")):
        for poly in _polygons(g.simplify(1e-5), 1e-8):  # (no points left in the middle of a straight edge)
            m.add(colour, *ds._moved(ds.side_profile(poly, -th * b / 2, th * b / 2), 0.0, 0.0, zb), piece=piece)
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
    """A belawing: a tall belian pole carved near its top in stacked bands (aso heads, kelawit S-scrolls, small
    hornbills and lozenge lattices, four round each band) between raised red rings, kelawit hooks branching out
    under the bird, a carved and painted rhinoceros hornbill with spread wings on top, stones packed round its
    foot. *height* to the top of the bird."""
    H, D, n, span = v["height"], v["diameter"], int(v["segments"]), v["wingspan"]
    rng = np.random.default_rng(68)
    bird = _Acc()
    _hornbill_3d(bird, span)
    zl = max(float(vv[:, 2].max()) for vs, _f in bird.groups.values() for vv in vs)
    zt = H - zl - 0.12  # the pole's top (a perch block stands on it)
    R = D / 2

    def radius(z):
        return R * (1.0 - 0.2 * z / zt)

    seg = min(1.3, 0.5 * zt / n)
    zc0 = zt - 0.5 - n * seg
    cut = 0.8  # the carved zone is cut back to this share of the pole's radius; the figures stand out of it
    m.add(sw.BELIAN, *sw.lathe([(0.0, 0.0), (R, 0.0), (radius(0.3 * zt), 0.3 * zt), (radius(zc0), zc0),
                                (cut * radius(zc0), zc0 + 0.02), (cut * radius(zt - 0.5), zt - 0.52),
                                (radius(zt - 0.5), zt - 0.5), (radius(zt), zt), (0.0, zt)], 24), piece="pole")
    for k in range(n + 1):  # raised rings between the bands
        z = zc0 + k * seg
        r = radius(z)
        m.add(sw.MOTIF_RED, *_lathe_at([(0.97 * r, -0.045), (1.1 * r, -0.03), (1.13 * r, 0.0), (1.1 * r, 0.03),
                                        (0.97 * r, 0.045)], (0.0, 0.0, z), (0, 0, 1), 32), piece="rings")
    for k in range(n):
        z0 = zc0 + k * seg + 0.06
        h = seg - 0.12
        r = cut * radius(z0 + h / 2)
        w = min(0.9 * r * math.pi / 2, 1.2 * h)
        g = _pole_band(k % 4, w, h)
        for q in range(4):  # four faces round the band
            _relief_on_pole(m, sw.BELIAN, g, r, q * math.pi / 2 + (math.pi / 4 if k % 2 else 0.0), z0,
                            (1.02 - cut) / cut * r, "carving")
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
def _finial_half(curl: float):
    """(shape, grooves) of the right-hand aso in unit (x, z) (x 0..0.5, z 0..1.2, about a tall finial's
    proportions), facing the middle: its body rising in an S up the outside, its head with an upturned spiral snout
    and open jaws, a forelimb reaching across to hold the other's neck, a hind limb on the base bar, a kelawit tail
    curling at its foot and tendrils down its back; *grooves* are the cut lines along its body, round its eye and
    in the scales of its back."""
    turns = 0.35 + 1.4 * curl
    body_path = np.vstack([_bezier(np.array([0.24, 0.08]), np.array([0.46, 0.16]), np.array([0.48, 0.4]),
                                   np.array([0.3, 0.5]), 12),
                           _bezier(np.array([0.3, 0.5]), np.array([0.16, 0.58]), np.array([0.18, 0.76]),
                                   np.array([0.3, 0.86]), 10)[1:]])
    body = _ribbon(body_path, 0.1, 0.075)
    head_c = np.array([0.25, 1.02])
    hs = 0.44
    a = aso_shape(hs, -1.0)
    head = affinity.translate(a["head"], *head_c)
    teeth = affinity.translate(a["teeth"], *head_c)
    neck = _ribbon(np.array([[0.3, 0.84], [0.29, 0.93], [0.24, 0.99]]), 0.09, 0.09)
    tail = _ribbon(np.vstack([[[0.4, 0.13], [0.47, 0.09]], _hook((0.5, 0.085), (1.0, 0.1), 0.065, turns, cw=False)[1:]]),
                   0.045, 0.008, 0.012)
    limb = _ribbon(_bezier(np.array([0.24, 0.72]), np.array([0.16, 0.8]), np.array([0.08, 0.78]),
                           np.array([0.0, 0.8]), 10), 0.05, 0.04)
    claw = _ribbon(_hook((0.0, 0.8), (-1.0, -0.4), 0.035, 0.6 + 0.5 * curl, cw=False), 0.03, 0.008)
    hind = _ribbon(np.array([[0.4, 0.3], [0.28, 0.26], [0.16, 0.18], [0.1, 0.08]]), 0.05, 0.045)
    tendrils = []
    for i, t0 in enumerate((0.25, 0.45, 0.8)):  # tendrils curling off its back
        p0 = body_path[int(t0 * (len(body_path) - 1))]
        d = (1.0, 0.3 + 0.3 * i)
        st = p0 + np.array([0.07, 0.015])
        tendrils.append(_ribbon(np.vstack([[p0], _hook(st, d, 0.045, turns, cw=bool(i % 2))]), 0.03, 0.006, 0.009))
    bar = box(0.0, 0.0, 0.3, 0.08)
    shape = shapely.unary_union([body, head, teeth, neck, tail, limb, claw, hind, bar] + tendrils)
    grooves = [_ribbon(body_path[2:-2], 0.022, 0.016), _ribbon(np.array([[0.3, 0.85], [0.26, 0.96]]), 0.016, 0.016)]
    eye = Point(head_c[0] - 0.02 * hs, head_c[1] + 0.05 * hs)
    grooves.append(eye.buffer(0.06 * hs + 0.024).difference(eye.buffer(0.06 * hs + 0.012)))
    for i in range(5):  # scale arcs along the body
        c = body_path[2 + 4 * i]
        grooves.append(Point(c).buffer(0.032, 10).difference(Point(c).buffer(0.022, 10)).intersection(
            Point(c + (0.0, -0.02)).buffer(0.032, 10)))
    return shape, shapely.unary_union(grooves).intersection(shape)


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
    bar_h, bar_w = H * 0.08 / (hz1 - hz0), W * 0.3 / (2 * hx1)  # the base bar's height and half length, as fitted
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


def aso_face(w: float, h: float) -> dict:
    """A symmetrical aso face filling a door leaf *w* x *h* (x across from its middle, z up from its foot):
    "raised" (the relief: a border band, the eyes' rings and brows curling out, the snout and nostril spirals, the
    mouth band with fangs and up-curling tusks, a crown of hooks, kelawit tendrils filling the lower half), "eyes"
    (their round pupils) and "fangs" (the teeth), every part mirrored about the middle."""
    b = 0.06 * w
    border = box(-w / 2, 0, w / 2, h).difference(box(-w / 2 + b, b, w / 2 - b, h - b))
    u = min(w, 0.55 * h)  # the face's size
    cz = 0.62 * h  # the eyes' height
    right = []
    ex, er = 0.2 * u, 0.12 * u
    right.append(Point(ex, cz).buffer(er, 24).difference(Point(ex, cz).buffer(0.7 * er, 24)))  # the eye's ring
    right.append(_ribbon(np.vstack([[[0.04 * u, cz + 1.25 * er]], _hook((0.2 * u, cz + 1.45 * er), (1.0, 0.2),
                                                                         0.09 * u, 1.3, cw=True)]), 0.05 * u,
                         0.015 * u, 0.02 * u))  # the brow sweeping out into a spiral
    right.append(_ribbon(np.array([[0.0, cz + 0.1 * u], [0.03 * u, cz - 0.15 * u], [0.06 * u, cz - 0.26 * u]]),
                         0.05 * u, 0.06 * u))  # the snout ridge
    right.append(_ribbon(_hook((0.06 * u, cz - 0.27 * u), (1.0, 0.3), 0.05 * u, 1.2, cw=False), 0.035 * u,
                         0.012 * u, 0.015 * u))  # a nostril spiral
    mz = cz - 0.42 * u  # the mouth
    right.append(box(0.0, mz - 0.03 * u, 0.32 * u, mz + 0.03 * u))
    right.append(_ribbon(np.vstack([[[0.3 * u, mz]], _hook((0.38 * u, mz + 0.08 * u), (0.6, 1.0), 0.07 * u, 1.1,
                                                          cw=True)]), 0.05 * u, 0.015 * u, 0.02 * u))  # tusk
    for i in range(3):  # a crown of hooks over the brows
        x0 = 0.05 * u + 0.12 * u * i
        right.append(_ribbon(np.vstack([[[x0, cz + 0.3 * u]], _hook((x0 + 0.03 * u, cz + 0.42 * u + 0.03 * u * i),
                                                                     (0.3, 1.0), 0.05 * u, 1.1, cw=True)]),
                             0.035 * u, 0.012 * u, 0.015 * u))
    zt = mz - 0.12 * u  # kelawit tendrils filling the lower half: a column of S-scrolls each side
    rows = max(2, int((zt - b) / (0.22 * u)))
    for i in range(rows):
        z = b + (i + 0.5) * (zt - b) / rows
        st = np.array([0.08 * w, z])
        hk = _hook(st + (0.12 * w, 0.0), (1.0, 0.6 if i % 2 else -0.6), 0.07 * min(w, (zt - b) / rows * 2.5),
                   1.2, cw=bool(i % 2))
        right.append(_ribbon(np.vstack([[st], hk]), 0.035 * w, 0.012 * w, 0.015 * w))
        right.append(box(0.0, z - 0.012 * w, 0.09 * w, z + 0.012 * w))
    right.append(box(0.0, b, 0.02 * w, zt))  # the stem the tendrils grow from
    half = shapely.unary_union(right).intersection(box(0.0, b, w / 2 - b, h - b))
    raised = shapely.unary_union([half, affinity.scale(half, -1.0, 1.0, origin=(0, 0)), border])
    eyes = shapely.unary_union([Point(sx * ex, cz).buffer(0.45 * er, 18) for sx in (-1, 1)])
    fangs = shapely.unary_union([Polygon([(sx * (0.06 + 0.08 * i) * u, mz - 0.03 * u),
                                          (sx * (0.1 + 0.08 * i) * u, mz - 0.03 * u),
                                          (sx * (0.08 + 0.08 * i) * u, mz - 0.11 * u)])
                                 for sx in (-1, 1) for i in range(3)])
    return {"raised": raised, "eyes": eyes, "fangs": fangs}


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
    on wooden pivot pins, its face carved in a symmetrical aso face wrapped in kelawit tendrils inside a raised
    border (red eyes, white fangs), a bar latch; wide jambs on the wall face carved with running hooks, and a
    projecting lintel with scroll ends carved along its face."""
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
    layers = [(sw.MOTIF_RED, "eye paint", face["eyes"], -0.034), (sw.MOTIF_WHITE, "fangs", face["fangs"], -0.034),
              (sw.BELIAN, "carving", face["raised"], -0.03), (sw.BELIAN, "leaf", leaf, -0.0)]
    acc = _Acc()
    _inlay(acc, layers[:3], strips, gap=0.0)
    for (colour, piece), (vs, fs) in acc.groups.items():  # the relief stands out of the leaf's face
        for V, F in zip(vs, fs):
            m.add(colour, V + (0.0, y0 + 0.03, z0), F, piece=piece)
    rest = leaf.difference(shapely.unary_union([face["eyes"], face["fangs"], face["raised"]]))
    for poly in _polygons(rest.simplify(dc.TOL), 1e-7):  # the leaf's sunk ground between the carving
        V, F = ds.front_profile(poly, 0.0, y1 - y0 - 0.03)
        m.add(sw.BELIAN, V + (0.0, y0 + 0.03, z0), F, piece="leaf")
    m.add(sw.BELIAN, *_box(-lw / 2, y0 + 0.03 + 0.012, z0, lw / 2, y1, z0 + lh_), piece="leaf")  # its back
    xp = -w / 2 + GAP + 0.05  # the pivot pins on the hinge side, top and bottom
    yp = (y0 + y1) / 2
    m.add(sw.BELIAN, *_cyl((xp, yp, h - GAP - 0.04), (xp, yp, h + 0.06), 0.022, 0.02, 12), piece="pivot pins")
    m.add(sw.BELIAN, *_cyl((xp, yp, max(0.0, th - 0.05)), (xp, yp, z0 + 0.04), 0.022, 0.02, 12), piece="pivot pins")
    xl = w / 2 - GAP - 0.14  # the latch: a bar sliding in two staples
    zl = z0 + 0.5 * lh_
    m.add(sw.BELIAN, *_box(xl - 0.2, y0 - 0.025, zl - 0.025, xl + 0.12, y0 - 0.0 + 0.001, zl + 0.025), piece="latch")
    for xs_ in (xl - 0.12, xl + 0.04):
        m.add(sw.BELIAN, *_box(xs_ - 0.02, y0 - 0.04, zl - 0.04, xs_ + 0.02, y0 + 0.002, zl + 0.04), piece="latch")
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
              (_P("length", "Length", 40.0, 10.0, 80.0, step=1.0, decimals=1), _P("width", "Width", 12.0, 8.0, 18.0),
               _P("stilt", "Stilt height", 2.0, 1.0, 3.0),
               _P("families", "Families", 12, 2, 30, step=1, unit="", decimals=0))),
    ds.Design("kelabit_salt_spring_hut", KIND, "Salt-boiling hut", "ground",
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
    ds.Design("kelabit_stone_urn_dolmen", KIND, "Stone jar dolmen", "ground",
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
    ds.Design("kenyah_aso_roof_finial", KIND, "Twin-aso finial", "ground",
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
