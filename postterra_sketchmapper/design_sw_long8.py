"""Longhouse pieces, part 8 of the Sarawak kinds (design_sarawak.py): the Melanau pieces of the sago country round
Mukah, Dalat, Matu and the Oya river. A crisscross nibong floor, a sago-trunk plank wall, a floating raft of sago
logs, a riverside sago mill shed, a sago pearl roasting stove, a sago log rasping cradle, a sago trampling (menyak)
platform, a tall braced stilt frame, a whole Melanau tall house (rumah tinggi) and its tall two-rail entry ladder.

Each is built the way a careful modeller would build it by hand: every post, beam, joist, rafter, purlin, plank,
strip, slat, thatch row and rattan lashing is its own closed piece, round members are truly round, planks have small
gaps and differ a little from each other (from a fixed seed, so a piece is the same every time it is built).

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front (into the wall for the wall piece), z up, from the piece's bottom middle."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import box

from . import design_sarawak as sw
from . import designs as ds
from .solid import _polygons

_P = ds.Param
KIND = "Longhouse"
X, Y, Z = np.eye(3)

# colours of our own (they have words below, so their parts are named for what they are)
SAGO_PITH = (226, 214, 186)  # the white pith of a sago trunk, and rasped pith
SAGO_PEARL = (236, 222, 176)  # roasted sago pearls
EMBER = (214, 86, 34)  # glowing embers in a firebox
WORDS = {SAGO_PITH: "sago pith", SAGO_PEARL: "sago pearls", EMBER: "embers"}

SPIKES_PER_ROW = 22  # nails along one row of the rasp board (marut)
THATCH_PIECE = 1.2  # no face of a roof's thatch, purlins or ridge members is longer than this along the roof (the
# panel's tile picture sorts faces far to near by their middles: long faces would be drawn over the thatch)


# =========================================================================== shared pieces
def _unit(v):
    v = np.asarray(v, float)
    return v / math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cross(a, b):
    """a x b of two 3-vectors (np.cross is slow on one pair)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _norm(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _fix(V, F):
    """(V, F) with F turned, if need be, so the closed piece faces outwards."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = (a[:, 0] * (b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1]) + a[:, 1] * (b[:, 2] * c[:, 0] - b[:, 0] * c[:, 2])
           + a[:, 2] * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])).sum()
    return (V, F[:, ::-1].copy()) if vol < 0 else (V, F)


class _Batch:
    """Gathers a builder's pieces by (colour, piece) and hands each group to the mesh in one go (the mesh re-counts
    its earlier pieces on every add, which is slow for parts of thousands of pieces)."""

    def __init__(self, m):
        self.m, self.groups = m, {}

    def add(self, colour, V, F, piece: str | None = None):
        vs, fs, n = self.groups.setdefault((tuple(colour), piece), ([], [], [0]))
        V = np.asarray(V, float)
        vs.append(V)
        fs.append(np.asarray(F, np.int64) + n[0])
        n[0] += len(V)

    def flush(self):
        for (colour, piece), (vs, fs, _) in self.groups.items():
            self.m.add(colour, np.vstack(vs), np.vstack(fs), piece=piece)


def _batched(fn):
    """A builder that gathers its pieces in a _Batch."""
    def build(m, v):
        b = _Batch(m)
        fn(b, v)
        b.flush()
    build.__doc__, build.__name__ = fn.__doc__, fn.__name__
    return build


@lru_cache(maxsize=512)
def _loft_faces(m: int, k: int, ring: bool = False):
    """The faces joining *m* sections of *k* points each (and closing both ends with fans unless *ring*)."""
    rows = m if ring else m - 1
    i = np.arange(rows)[:, None]
    j = np.arange(k)[None, :]
    a, b = i * k + j, i * k + (j + 1) % k
    c, d = ((i + 1) % m) * k + (j + 1) % k, ((i + 1) % m) * k + j
    F = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    if not ring:
        jj = np.arange(1, k - 1)
        F.append(np.column_stack([np.zeros_like(jj), jj + 1, jj]))
        last = (m - 1) * k
        F.append(np.column_stack([np.full_like(jj, last), last + jj, last + jj + 1]))
    return np.vstack(F).astype(np.int64)


def _loft(S, ring: bool = False):
    """(V, F): a closed solid through *S* (m sections of k points, each a convex loop, in the same turning order);
    its ends closed with flat fans (or the last section joined to the first when *ring*). Faces outwards."""
    S = np.asarray(S, float)
    m, k = S.shape[:2]
    return _fix(S.reshape(-1, 3), _loft_faces(m, k, ring))


def _frames(path, ref=None):
    """Unit (u, w) across a path at each of its points (carried along it so they don't twist)."""
    path = np.asarray(path, float)
    t = np.gradient(path, axis=0) if len(path) > 2 else np.repeat([path[-1] - path[0]], len(path), 0)
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    r = np.asarray(ref, float) if ref is not None else (Z if abs(t[0][2]) < 0.9 else X)
    u = _cross(r, t[0])
    if _norm(u) < 1e-9:
        u = _cross(X, t[0])
    us = [_unit(u)]
    for i in range(1, len(path)):
        u = us[-1] - np.dot(us[-1], t[i]) * t[i]
        us.append(_unit(u))
    us = np.array(us)
    return us, np.cross(t, us)


def _pipe(path, radii, n: int = 12, ref=None):
    """(V, F): a round piece along *path* (its radius at each point *radii*), its ends flat."""
    path = np.asarray(path, float)
    radii = np.broadcast_to(np.asarray(radii, float), (len(path),))
    u, w = _frames(path, ref)
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    S = path[:, None, :] + radii[:, None, None] * (np.cos(a)[None, :, None] * u[:, None, :]
                                                   + np.sin(a)[None, :, None] * w[:, None, :])
    return _loft(S)


def _rod(p0, p1, r: float, n: int = 12, r1: float | None = None, seg: float | None = None):
    """(V, F): a round member from p0 to p1 (tapering to *r1* at p1), in lengths of at most *seg*."""
    k = 1 if not seg else max(1, int(math.ceil(_norm(np.asarray(p1, float) - p0) / seg)))
    f = np.linspace(0.0, 1.0, k + 1)
    r1 = r if r1 is None else r1
    return _pipe(np.asarray(p0, float) + f[:, None] * (np.asarray(p1, float) - p0), r + f * (r1 - r), n)


def _ring(c, axis, R: float, rr: float, n: int = 14, k: int = 5):
    """(V, F): a ring (a turn of rattan) of radius *R* about *axis* through *c*, its cane *rr* thick (radius)."""
    d = _unit(axis)
    u = _unit(_cross(Z if abs(d[2]) < 0.9 else X, d))
    w = _cross(d, u)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)[:, None, None]
    ph = np.linspace(0, 2 * math.pi, k, endpoint=False)[None, :, None]
    e = np.cos(th) * u + np.sin(th) * w
    S = np.asarray(c, float) + R * e + rr * (np.cos(ph) * e + np.sin(ph) * d)
    return _loft(S, ring=True)


def _loop(points, nrm, rr: float, k: int = 5):
    """(V, F): a closed loop of cane *rr* thick (radius) along the closed polyline *points* lying in the plane
    with normal *nrm* (a lashing passing round two members)."""
    P = np.asarray(points, float)
    nrm = _unit(nrm)
    t = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(t, nrm)
    ph = np.linspace(0, 2 * math.pi, k, endpoint=False)[None, :, None]
    S = P[:, None, :] + rr * (np.cos(ph) * b[:, None, :] + np.sin(ph) * nrm)
    return _loft(S, ring=True)


def _rounded_rect(c, e1, e2, a: float, b: float, rad: float, per: int = 3):
    """Points round a rectangle 2a x 2b (half sizes) in the plane (e1, e2) about c, its corners rounded *rad*."""
    c, e1, e2 = (np.asarray(v, float) for v in (c, e1, e2))
    rad = min(rad, 0.95 * a, 0.95 * b)
    out = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        t0 = k * math.pi / 2
        for t in np.linspace(t0, t0 + math.pi / 2, per):
            out.append(c + (sx * (a - rad) + rad * math.cos(t)) * e1 + (sy * (b - rad) + rad * math.sin(t)) * e2)
    return np.array(out)


def _lash_cross(m, c, d1, d2, r1: float, r2: float, rr: float = 0.007, turns: int = 2, ways: int = 2):
    """A rattan lashing where a member along *d1* (radius r1) crosses one along *d2* (radius r2), *c* the middle of
    the two stacked (or the point where they pass through each other): *turns* loops each way round both, crossing
    diagonally like a square lashing (*ways* 1: one way only, a single diagonal binding)."""
    d1, d2 = _unit(d1), _unit(d2)
    nrm = np.cross(d1, d2)
    if np.linalg.norm(nrm) < 1e-6:
        return
    nrm = _unit(nrm)
    for s in (1.0, -1.0)[:ways]:
        e1 = _unit(d1 + s * d2)  # the loop's plane holds the diagonal and the line between the members
        pn = _unit(np.cross(e1, nrm))
        for t in range(turns):
            off = (t - (turns - 1) / 2) * 2.4 * rr
            cc = np.asarray(c, float) + off * pn
            pts = _rounded_rect(cc, e1, nrm, 0.75 * (r1 + r2) + rr, r1 + r2 + rr, 0.6 * min(r1, r2) + rr, 2)
            m.add(sw.RATTAN, *_loop(pts, pn, rr, 4), piece="rattan lashing")


def _wrap(m, c, axis, r: float, turns: int = 3, rr: float = 0.007, n: int = 10, piece="rattan lashing"):
    """*turns* rings of rattan wound tight round a member (radius *r*) about *c*, side by side along it."""
    d = _unit(axis)
    for t in range(turns):
        cc = np.asarray(c, float) + (t - (turns - 1) / 2) * 2.3 * rr * d
        m.add(sw.RATTAN, *_ring(cc, d, r + rr * 0.8, rr, n, 4), piece=piece)


def _cbeam(p0, p1, w: float, h: float, nrm=Z, c: float | None = None, seg: float | None = None):
    """(V, F): a sawn timber from p0 to p1, *w* wide and *h* deep (deep along *nrm*), its long edges chamfered (or
    square when *c* is 0), in lengths of at most *seg*."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = _unit(p1 - p0)
    side = _cross(nrm, d)
    if _norm(side) < 1e-9:
        side = _cross(Y, d)
    side = _unit(side)
    up = _cross(d, side)
    c = min(w, h) * 0.12 if c is None else c
    a, b = w / 2, h / 2
    k = 1 if not seg else max(1, int(math.ceil(_norm(p1 - p0) / seg)))
    along = p0 + np.linspace(0.0, 1.0, k + 1)[:, None] * (p1 - p0)
    if c <= 0:  # square-edged (a thin batten seen from afar)
        sec = np.array([(a, -b), (a, b), (-a, b), (-a, -b)])
        ring = sec[:, :1] * side + sec[:, 1:] * up
        return _loft(along[:, None, :] + ring[None])
    sec = [(a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c), (-a + c, -b), (a - c, -b)]
    sec = np.array(sec)
    ring = sec[:, :1] * side + sec[:, 1:] * up
    return _loft(along[:, None, :] + ring[None])


def _batch(V, F, offsets):
    """(V, F): copies of the piece (V, F) moved by each of *offsets*."""
    offsets = np.asarray(offsets, float).reshape(-1, 3)
    n = len(V)
    VV = (V[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
    FF = (F[None, :, :] + (np.arange(len(offsets)) * n)[:, None, None]).reshape(-1, 3)
    return VV, FF


def _cone(r: float, h: float, n: int = 6, axis=Z):
    """(V, F): a pointed nail tip: a cone *r* across (radius) and *h* long along *axis* from the origin."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    d = _unit(axis)
    u = _unit(np.cross(Z if abs(d[2]) < 0.9 else X, d))
    w = np.cross(d, u)
    V = np.vstack([r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w), [h * d]])
    j = np.arange(n)
    F = np.vstack([np.column_stack([j, (j + 1) % n, np.full(n, n)]),
                   np.column_stack([np.zeros(n - 2, int), np.arange(2, n), np.arange(1, n - 1)])])
    return _fix(V, F)


def _bamboo(m, p0, p1, r: float, node: float = 0.32, colour=sw.BAMBOO, piece="bamboo", nodes="bamboo nodes",
            n: int = 12, rng=None, seg: float | None = None):
    """A bamboo pole from p0 to p1 with its node rings (a little proud) every *node* metres (the pole in lengths
    of at most *seg*)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m.add(colour, *_rod(p0, p1, r, n, seg=seg), piece=piece)
    L = float(np.linalg.norm(p1 - p0))
    k = int(L / node)
    off = 0.0 if rng is None else float(rng.uniform(0.0, 0.5))
    for i in range(k):
        t = (i + 0.5 + off * 0.5) / max(k, 1)
        if 0.03 < t * L < L - 0.03:
            m.add(colour, *_rod(p0 + (p1 - p0) * (t - 0.008 / L), p0 + (p1 - p0) * (t + 0.008 / L), r * 1.09, n),
                  piece=nodes)


def _put(m, colour, geom, y0: float, y1: float, piece: str, at=(0.0, 0.0, 0.0)):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1 at *at*."""
    geom = shapely.make_valid(geom.simplify(2e-4)).buffer(0)
    for poly in _polygons(geom, 1e-7):
        m.add(colour, *ds._moved(ds.front_profile(poly, y0, y1), *at), piece=piece)


def _plan(m, colour, geom, z0: float, z1: float, piece: str):
    """Every polygon of *geom* (drawn in plan) given height from z0 to z1."""
    geom = shapely.make_valid(geom).buffer(0)
    for poly in _polygons(geom, 1e-7):
        m.add(colour, *ds.prism(poly, z0, z1), piece=piece)


def _odd(n: float) -> int:
    """The odd whole number nearest *n* (at least 1): Melanau ladders always have an odd number of rungs."""
    k = max(1, int(round(n)))
    if k % 2:
        return k
    return k + 1 if n >= k else max(1, k - 1)


# =========================================================================== the crisscross nibong floor
def _chords(c, d, rect):
    """(t0, t1) of the lines c + t d (c: (N, 2)) inside the rectangle (x0, y0, x1, y1); t1 < t0 if they miss it."""
    lo = np.full(len(c), -np.inf)
    hi = np.full(len(c), np.inf)
    for ax, (a, b) in enumerate(((rect[0], rect[2]), (rect[1], rect[3]))):
        if abs(d[ax]) < 1e-12:
            out = (c[:, ax] < a) | (c[:, ax] > b)
            hi[out] = -np.inf
            continue
        t1, t2 = (a - c[:, ax]) / d[ax], (b - c[:, ax]) / d[ax]
        lo = np.maximum(lo, np.minimum(t1, t2))
        hi = np.minimum(hi, np.maximum(t1, t2))
    return lo, hi


def _strip_layer(rect, z0: float, w: float, gap: float, angle: float, thick: float, rng, seg: float):
    """[(V, F)]: one layer of split nibong strips *w* wide, *gap* apart, running at *angle* (radians) across the
    rectangle, square-cut inside it: flat below, rounded over the top as the split palm trunk is, never quite
    straight (each in pieces at most *seg* long)."""
    d = np.array([math.cos(angle), math.sin(angle)])
    nn = np.array([-d[1], d[0]])
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    E = abs(nn[0]) * (x1 - x0) / 2 + abs(nn[1]) * (y1 - y0) / 2
    p = w + gap
    offs = np.arange(-E + p / 2, E - p / 2 + 1e-9, p)
    if not len(offs):
        offs = np.array([0.0])
    ww = w * (1 + rng.uniform(-0.06, 0.06, len(offs)))
    tt = thick * (1 + rng.uniform(-0.12, 0.12, len(offs)))
    centre = np.array([cx, cy])
    lo = np.full(len(offs), -np.inf)
    hi = np.full(len(offs), np.inf)
    wave = min(0.004, 0.45 * gap + 0.001)  # how far a strip wanders sideways (never onto its neighbour)
    for sgn in (-0.5, 0.5):
        c = centre + (offs + sgn * ww + np.sign(sgn) * wave)[:, None] * nn
        a, b = _chords(c, d, rect)
        lo, hi = np.maximum(lo, a), np.minimum(hi, b)
    keep = hi - lo > max(2.5 * w, 0.06)
    sec = np.array([(-0.5, 0.0), (0.5, 0.0), (0.5, 0.55), (0.3, 1.0), (-0.3, 1.0), (-0.5, 0.55)])
    n3 = np.array([nn[0], nn[1], 0.0])
    d3 = np.array([d[0], d[1], 0.0])
    out = []
    for o, wd, th, a, b in zip(offs[keep], ww[keep], tt[keep], lo[keep], hi[keep]):
        k = max(1, int(math.ceil((b - a) / seg)))
        ts = np.linspace(a, b, k + 1)
        ph = rng.uniform(0, 2 * math.pi, 2)
        f = np.linspace(0.0, 1.0, k + 1)
        side = wave * np.sin(2 * math.pi * f * rng.uniform(0.5, 1.5) + ph[0]) * np.sin(math.pi * f)
        lift = 0.002 * np.sin(2 * math.pi * f * rng.uniform(0.5, 2.0) + ph[1]) * np.sin(math.pi * f)
        base = np.array([cx, cy, z0]) + o * n3
        S = (base + ts[:, None] * d3 + side[:, None] * n3 + lift[:, None] * Z)[:, None, :] \
            + (sec[:, 0] * wd)[None, :, None] * n3 + (sec[:, 1] * th)[None, :, None] * Z
        out.append(_loft(S))
    return out


def _lattice(m, rect, z0: float, w: float, gap: float, angle_deg: float, thick: float, rng, piece="strips",
             colour=sw.BELIAN, seg: float = 1e9):
    """Two crossing layers of nibong strips (the crisscross floor): the lower at the angle, the upper square to it."""
    a = math.radians(angle_deg)
    for k, ang in enumerate((a, a + math.pi / 2)):
        for VF in _strip_layer(rect, z0 + k * thick * 1.15, w, gap, ang, thick, rng, seg):
            m.add(colour, *VF, piece=piece)


# Ref: Melanau tall-house floors were nibong (Oncosperma) trunks split into strips laid crisscross with small gaps
# "to watch below" (Kajomag; Gapor et al., The Traditional Architecture of the Melanau Tall Longhouse); strips
# 3-10 cm wide, 2-3 cm thick on round nibong joists about 0.45 m apart, belian bearers, tied with rattan (SCV).
def _nibong_floor(m, v):
    L, W, w, gap, ang = v["length"], v["width"], v["strip"], v["gap"], v["angle"]
    rng = np.random.default_rng(801)
    seg = 0.08 * max(L, W)  # long members in short lengths (so the tile draws them far to near properly)
    rb, rj, t = 0.075, 0.05, 0.022  # bearer and joist radii, strip thickness
    zb, zj = rb, 2 * rb + rj  # their centres
    zs = 2 * rb + 2 * rj  # the strips' underside
    # bearers along x, about 1.8 m apart
    nb = max(2, int(math.ceil((W - 0.3) / 1.8)) + 1)
    for y in np.linspace(-W / 2 + 0.15, W / 2 - 0.15, nb):
        m.add(sw.BELIAN, *_rod((-L / 2 + 0.04, y, zb), (L / 2 - 0.04, y, zb), rb * (1 + rng.uniform(-0.05, 0.05)), 14,
                               seg=seg), piece="bearers")
    # round nibong joists along y, about 0.45 m apart
    nj = max(2, int(math.ceil((L - 0.12) / 0.45)) + 1)
    xs = np.linspace(-L / 2 + 0.06, L / 2 - 0.06, nj)
    for x in xs:
        m.add(sw.BARK, *_rod((x, -W / 2 + 0.02, zj), (x, W / 2 - 0.02, zj), rj * (1 + rng.uniform(-0.08, 0.08)), 12,
                             seg=seg), piece="joists")
    for x in xs:  # lashed where they cross the bearers
        for y in np.linspace(-W / 2 + 0.15, W / 2 - 0.15, nb):
            _lash_cross(m, (x, y, zb + rj), X, Y, rb, rj, 0.006, 1)
    _lattice(m, (-L / 2 + 0.012, -W / 2 + 0.012, L / 2 - 0.012, W / 2 - 0.012), zs, w, gap, ang, t, rng, seg=seg)
    # edge battens hold the strip ends down, lashed through to the joists
    bw, bh, rr = 0.07, 0.04, 0.006
    zt = zs + 2.3 * t
    yb = W / 2 - bw / 2 - 2 * rr
    for s in (-1, 1):
        m.add(sw.BELIAN, *_cbeam((-L / 2, s * yb, zt + bh / 2), (L / 2, s * yb, zt + bh / 2), bw, bh, Z, seg=seg),
              piece="edge battens")
        xb = L / 2 - bw / 2 - 2 * rr
        m.add(sw.BELIAN, *_cbeam((s * xb, -yb + bw / 2, zt + bh / 2), (s * xb, yb - bw / 2, zt + bh / 2), bw, bh, Z,
                                 seg=seg),
              piece="edge battens")
    # each inner joist end bound to the batten over it: a diagonal X of cane over the batten's top, down past the
    # strips and round under the joist (it goes round both members, never through them)
    top, bot = zt + bh, zj - rj
    for x in xs[1:-1]:
        for s in (-1, 1):
            c = np.array([x, s * yb, (top + bot) / 2])
            for e1 in (_unit((1.0, 1.0, 0.0)), _unit((1.0, -1.0, 0.0))):
                pn = _unit(np.cross(e1, Z))
                a = max(rj * math.sqrt(2.0), bw / math.sqrt(2.0)) + rr
                pts = _rounded_rect(c, e1, Z, a, (top - bot) / 2 + rr, 0.6 * rj, 4)
                m.add(sw.RATTAN, *_loop(pts, pn, rr, 4), piece="rattan lashing")
    for sx in (-1, 1):  # belian pegs pin the batten corners
        for sy in (-1, 1):
            m.add(sw.BELIAN, *_rod((sx * (L / 2 - 0.05), sy * yb, zs - 0.01),
                                   (sx * (L / 2 - 0.05), sy * yb, zt + bh + 0.008),
                                   0.012, 8), piece="pegs")


# =========================================================================== the sago-trunk plank wall
def _plank_widths(span: float, pw: float, seed: int) -> list:
    """The widths of boards sliced from sago trunks filling *span*: about *pw* each, every one different, 6 mm
    apart."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(span / pw)))
    step = min(0.001, 0.44 * pw / (n + 1))  # widths at least this far apart, so no two boards are alike
    k = int(0.22 * pw / step)
    raw = pw + step * rng.choice(np.arange(-k, k + 1), n, replace=n > 2 * k + 1) + rng.uniform(0, 0.1 * step, n)
    gap = 0.006
    raw *= (span - gap * (n - 1)) / raw.sum()
    return [float(x) for x in raw]


def _wall_span(v) -> float:
    return (v["width"] - 0.02) if v["direction"] < 0.5 else (v["height"] - 0.06)


def sago_planks(v) -> list:
    """The board widths of the sago-trunk plank wall at sizes *v* (across for upright boards, up for lying ones)."""
    return _plank_widths(_wall_span(v), v["plank"], 802)


def _planks(m, widths, start: float, z0: float, z1, vertical: bool, yb: float, rng, t: float = 0.028,
            bow: float = 0.016, k: int = 7, windows=(), place=None, piece="planks", colour=sw.BARK,
            ridges: float = 0.0):
    """Boards sliced from a sago trunk (bark out, so a little bowed outwards), *widths* side by side from *start*
    (across x if *vertical*, else up z), their backs at y = *yb* (y negative is out). Upright boards stand from
    z0 to z1 (a number or a function of x: a gable's slope), with small irregular ends; *windows* (x0, x1, z0, z1)
    cut them; with *ridges*, the sago bark's leaf-scar rings stand out across each board about that far apart.
    Returns the joints between boards (x or z)."""
    joints, a = [], start
    for i, wd in enumerate(widths):
        b = a + wd
        f = np.linspace(0.0, 1.0, k)
        sag = bow * np.sin(math.pi * f) * (1 + 0.3 * rng.uniform(-1, 1))
        if vertical:
            xs = a + f * wd
            top = np.array([z1(x) if callable(z1) else z1 for x in xs]) - rng.uniform(0.0, 0.025)
            lo = z0 + rng.uniform(0.0, 0.015)
            spans = [(lo, top)]
            for wx0, wx1, wz0, wz1 in windows:
                if b > wx0 and a < wx1:
                    spans = [s for sp in spans for s in ((sp[0], np.minimum(sp[1], wz0)),
                                                         (np.maximum(sp[0], wz1), sp[1]))]
            for s0, s1 in spans:
                s0a = np.broadcast_to(s0, xs.shape)
                s1a = np.broadcast_to(s1, xs.shape)
                if (s1a - s0a).min() < 0.05:
                    continue
                S = [[(x, yb - g, za), (x, yb - g - t, za), (x, yb - g - t, zb), (x, yb - g, zb)]
                     for x, g, za, zb in zip(xs, sag, s0a, s1a)]
                VF = _loft(S)
                m.add(colour, *(place(VF) if place else VF), piece=piece)
                if ridges:
                    _ridges(m, xs, sag, yb - t, float(s0a.min()) + 0.08, float(s1a.min()) - 0.08, ridges, rng,
                            True, place)
        else:
            zs = a + f * wd
            xa, xb = z0 + rng.uniform(0.0, 0.02), (z1 if not callable(z1) else z1(0)) - rng.uniform(0.0, 0.02)
            S = [[(xa, yb - g, z), (xa, yb - g - t, z), (xb, yb - g - t, z), (xb, yb - g, z)] for z, g in zip(zs, sag)]
            VF = _loft(S)
            m.add(colour, *(place(VF) if place else VF), piece=piece)
            if ridges:
                _ridges(m, zs, sag, yb - t, xa + 0.08, xb - 0.08, ridges, rng, False, place)
        if i < len(widths) - 1:
            joints.append(b + 0.003)
        a = b + 0.006
    return joints


def _ridges(m, across, sag, yo: float, a: float, b: float, step: float, rng, vertical: bool, place):
    """The leaf-scar rings of a sago trunk standing out of a board's bark face (at y = yo - sag across it): thin
    raised bands about *step* apart between a and b along the board."""
    if b - a < 0.05:
        return
    pos, q = [], a + rng.uniform(0.0, step)
    while q < b:
        pos.append(q)
        q += step * rng.uniform(0.7, 1.3)
    for q in pos:
        h = 0.01 * rng.uniform(0.7, 1.4)
        e = 0.005 * rng.uniform(0.7, 1.3)
        if vertical:
            S = [[(x, yo - g + 0.003, q),
                  (x, yo - g - e, q + 0.002), (x, yo - g - e, q + h), (x, yo - g + 0.003, q + h + 0.002)]
                 for x, g in zip(across[1:-1], sag[1:-1])]
        else:
            S = [[(q, yo - g + 0.003, z),
                  (q + 0.002, yo - g - e, z), (q + h, yo - g - e, z), (q + h + 0.002, yo - g + 0.003, z)]
                 for z, g in zip(across[1:-1], sag[1:-1])]
        VF = _loft(S)
        m.add(sw.BARK, *(place(VF) if place else VF), piece="bark ridges")


def _placer(origin, angle: float):
    """A function moving a piece drawn in a wall's own axes (x along it, y out of it negative) to *origin*, turned
    *angle* about the upright."""
    def place(VF):
        return ds._moved(ds._turned(VF, angle), *origin)
    return place


def _sago_wall(m, x0: float, x1: float, z0: float, z1, pw: float, vertical: bool, rng, widths=None,
               windows=(), place=None, rails=(), names=("planks", "battens", "pegs"), t: float = 0.028,
               ridges: float = 0.0, k: int = 7, plain: bool = False):
    """Sago-trunk boards from x0 to x1 in front of y = -0.17 (or the given widths), every joint covered by a thin
    batten pegged through to the *rails* (z for upright boards, x for lying ones)."""
    yb = -0.17
    span0 = x0 if vertical else z0
    if widths is None:
        widths = _plank_widths((x1 - x0) if vertical else ((z1 if not callable(z1) else z1(0)) - z0), pw,
                               int(rng.integers(1 << 30)))
    joints = _planks(m, widths, span0, z0 if vertical else x0, z1 if vertical else x1, vertical, yb, rng,
                     t=t, k=k, windows=windows, place=place, piece=names[0], ridges=ridges)
    bw, bh = 0.045, 0.022
    yf = yb - t - bh / 2 + 0.004
    for j in joints:
        if vertical:
            top = (z1(j) if callable(z1) else z1) - 0.04
            spans = [(z0 + 0.03, top)]
            for wx0, wx1, wz0, wz1 in windows:
                if wx0 - 0.03 < j < wx1 + 0.03:
                    spans = [s for sp in spans for s in ((sp[0], min(sp[1], wz0)), (max(sp[0], wz1), sp[1]))]
            for a, b in spans:
                if b - a < 0.06:
                    continue
                VF = _cbeam((j, yf, a), (j, yf, b), bw, bh, -Y, 0.0 if plain else None)
                m.add(sw.BELIAN, *(place(VF) if place else VF), piece=names[1])
                for r in rails:
                    if a + 0.03 < r < b - 0.03:
                        VF = _rod((j, yf - bh / 2 - 0.007, r), (j, yb + 0.02, r), 0.011, 8)
                        m.add(sw.BELIAN, *(place(VF) if place else VF), piece=names[2])
        else:
            VF = _cbeam((x0 + 0.03, yf, j), (x1 - 0.03, yf, j), bw, bh, -Y)
            m.add(sw.BELIAN, *(place(VF) if place else VF), piece=names[1])
            for r in rails:
                if x0 + 0.03 < r < x1 - 0.03:
                    VF = _rod((r, yf - bh / 2 - 0.007, j), (r, yb + 0.02, j), 0.011, 8)
                    m.add(sw.BELIAN, *(place(VF) if place else VF), piece=names[2])
    return widths


# Ref: Melanau tall-house walls are "sago tree trunk that had been sliced into planks" (Gapor et al.), bark out,
# fixed between belian posts; joints covered by thin battens pegged to rails (Lamin Dana, SCV tall house).
def _sago_bark_wall(m, v):
    W, H, pw = v["width"], v["height"], v["plank"]
    vertical = v["direction"] < 0.5
    rng = np.random.default_rng(803)
    # belian posts against the wall, at the ends and at most 1.8 m apart
    n = max(2, int(math.ceil((W - 0.12) / 1.8)) + 1)
    posts = np.linspace(-W / 2 + 0.06, W / 2 - 0.06, n)
    for x in posts:
        m.add(sw.BELIAN, *_cbeam((x, -0.06, 0.0), (x, -0.06, H), 0.12, 0.12, -Y), piece="posts")
    # sill and top plates across the whole width (long members in short lengths, so the tile draws them in turn
    # behind the boards)
    for z in (0.05, H - 0.05):
        m.add(sw.BELIAN, *_cbeam((-W / 2, -0.145, z), (W / 2, -0.145, z), 0.1, 0.05, -Y, 0.0, seg=0.5),
              piece="plates")
    if vertical:
        rails = [z for z in np.linspace(0.1, H - 0.1, max(3, int(H / 0.9)) + 1)[1:-1]]
        for z in rails:  # girts the upright boards are pegged to
            m.add(sw.BELIAN, *_cbeam((-W / 2 + 0.01, -0.145, z), (W / 2 - 0.01, -0.145, z), 0.05, 0.08, -Y,
                                     seg=0.5), piece="rails")
        _sago_wall(m, -W / 2 + 0.01, W / 2 - 0.01, 0.03, H - 0.03, pw, True, rng, widths=sago_planks(v), rails=rails,
                   ridges=0.28)
    else:
        rails = list(posts)
        for x in rails:  # nailing strips on the posts for the lying boards
            m.add(sw.BELIAN, *_cbeam((x, -0.145, 0.1), (x, -0.145, H - 0.1), 0.06, 0.05, -Y, seg=0.5),
                  piece="rails")
        _sago_wall(m, -W / 2 + 0.005, W / 2 - 0.005, 0.03, H - 0.03, pw, False, rng, widths=sago_planks(v),
                   rails=rails, ridges=0.28)


# =========================================================================== the floating sago log raft
def _sago_log(m, c, length: float, r: float, yaw: float, rng, scars: bool = True, n: int = 16,
              piece="logs", pith="pith"):
    """A cut length of sago trunk (tual) lying along *yaw* centred at *c*: bark a little lumpy, leaf-scar rings,
    the white pith showing at both cut ends."""
    d = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    c = np.asarray(c, float)
    k = 7
    s = np.linspace(-length / 2, length / 2, k)
    radii = r * (1 + 0.035 * np.sin(np.linspace(0, math.pi, k) * rng.uniform(1.5, 3)) + rng.uniform(-0.02, 0.02, k))
    radii[0] = radii[-1] = r * 0.985
    c = c + (0.0, 0.0, radii.max() + 0.016 - r)  # its lowest point (a leaf-scar ring) on c's level less r
    path = c + s[:, None] * d
    m.add(sw.BARK, *_pipe(path, radii, n, ref=Z), piece=piece)
    for e in (-1, 1):  # the pith, a disc just proud of each cut end
        p = c + e * (length / 2) * d
        m.add(SAGO_PITH, *_rod(p - e * 0.004 * d, p + e * 0.006 * d, r * 0.84, n), piece=pith)
    if scars:
        for x in np.sort(rng.uniform(-length / 2 + 0.08, length / 2 - 0.08, max(2, int(length / 0.22)))):
            m.add(sw.BELIAN, *_ring(c + x * d, d, float(np.interp(x, s, radii)), 0.007, n, 4), piece="leaf scars")


# Ref: sago trunks are cut into tual about 1 m long, 0.3-0.6 m across and floated down the Mukah, Oya and Dalat
# rivers to the mills, tied in chains with rattan (The Star, "Sago - from palm to pellets"; Sarawak Museum).
def _sago_log_raft(m, v):
    N, R, Ln, D = int(round(v["logs"])), int(round(v["rows"])), v["length"], v["diameter"]
    R = min(R, N)
    rng = np.random.default_rng(804)
    per = [N // R + (1 if i < N % R else 0) for i in range(R)]
    pitch = D * 1.18
    ends = []
    for i, k in enumerate(per):
        y = (i - (R - 1) / 2) * pitch
        x = -(max(per) * (Ln + 0.14)) / 2
        row = []
        for j in range(k):
            ln = Ln * (1 + rng.uniform(-0.08, 0.08))
            r = D / 2 * (1 + rng.uniform(-0.1, 0.1))
            yaw = rng.uniform(-0.07, 0.07)
            cx, cy = x + ln / 2, y + rng.uniform(-0.04, 0.04)
            _sago_log(m, (cx, cy, r), ln, r, yaw, rng)
            row.append((cx, cy, r, ln, yaw))
            x += ln + 0.14
        ends.append(row)
        for (ax, ay, ar, al, _), (bx, by, br, bl, _) in zip(row, row[1:]):  # rattan ties along the chain
            x0, x1 = ax + al / 2 - 0.1, bx - bl / 2 + 0.1
            zt = min(ar, br) * 1.55
            pts = _rounded_rect(((x0 + x1) / 2, (ay + by) / 2, zt), X, Z, (x1 - x0) / 2, min(ar, br) * 0.6, 0.06, 3)
            m.add(sw.RATTAN, *_loop(pts, Y, 0.011, 5), piece="rattan ties")
    # bamboo cross poles over the rows near both ends, tied to every log they cross
    xs = sorted({ends[0][0][0] - ends[0][0][3] * 0.2, min(r[-1][0] for r in ends) + ends[0][-1][3] * 0.2})
    ys = [r[0][1] for r in ends]
    for xp in xs[: 1 if max(per) == 1 else 2]:
        top = D * 1.1 + 0.035
        _bamboo(m, (xp, ys[0] - D * 0.45, top), (xp, ys[-1] + D * 0.45, top), 0.035, 0.38, piece="cross poles",
                nodes="cross poles", rng=rng)
        for row in ends:
            cx, cy, r, ln, _ = min(row, key=lambda e: abs(e[0] - xp))
            _wrap(m, (xp, cy, top), Y, 0.035, 3, 0.008, 10, piece="rattan ties")
            hh = (top + 0.035 - 2 * r + 0.06) / 2 + 0.01  # down round the pole and over the log's top
            pts = _rounded_rect((xp, cy, (top + 2 * r) / 2), Y, Z, 0.05, hh, 0.02, 3)
            m.add(sw.RATTAN, *_loop(pts, X, 0.008, 4), piece="rattan ties")


# =========================================================================== thatch and roofs
def _thatch_row(m, O, es, en, x0: float, x1: float, s0: float, s1: float, lift: float, thick: float, rng,
                jag: float, piece="atap thatch", colour=sw.ATAP, eave: bool = False):
    """One row of atap (sago-leaf) thatch from s0 to s1 down a roof slope (from O along *es*, *en* out of the
    roof), x0 to x1 along it: tucked in at its top, lifted *lift* at its ragged lower edge, which steps about
    every *jag* (so no face of it is longer than that along the roof: the tile draws it in turn with the purlins
    under it; split into separate panels its butt ends showed as bright stripes in the tile)."""
    K = max(2, int(math.ceil((x1 - x0) / jag)))
    xs = np.linspace(x0, x1, K + 1)
    rag = rng.uniform(-0.05, 0.035, K + 1)
    rag[[0, -1]] *= 0.3
    th = thick * (1 + rng.uniform(-0.25, 0.35, K + 1)) * (1.9 if eave else 1.0)
    sb = s1 + rag
    nb = lift * (sb - s0) / max(s1 - s0, 1e-6)
    O = np.asarray(O, float)
    S = []
    for x, s, n, h in zip(xs, sb, nb, th):
        p = O + x * X
        S.append([p + s0 * es, p + s * es + n * en, p + s * es + (n + h) * en, p + s0 * es + thick * 0.8 * en])
    m.add(colour, *_loft(S), piece=piece)


def _gable_roof(m, x0: float, x1: float, yc: float, b: float, z_ridge: float, pitch_deg: float, rng,
                rafter_step: float = 0.6, purlin_step: float = 0.38, expose: float = 0.3, jag: float = 0.12,
                lash: bool = True, rr: float = 0.045, rp: float = 0.03, barge: bool = True, bind: float = 0.9,
                pn: int = 10, rafter_seg: float | None = None, jag_eave: float | None = None, eave: int = 3,
                rn: int = 10):
    """A Melanau atap gable roof along x from x0 to x1: crossed round rafters (their tops at z_ridge over y = yc,
    reaching *b* out each side), bamboo purlins, layered rows of sago-leaf thatch with a thick ragged eave, a
    folded ridge cap with its bamboo ridge pole, barge boards at both gables. Returns the thatch's top at the
    ridge."""
    p = math.radians(pitch_deg)
    cp, sp = math.cos(p), math.sin(p)
    S = b / cp
    nr = max(2, int(math.ceil((x1 - x0 - 0.3) / rafter_step)) + 1)
    rx = np.linspace(x0 + 0.15, x1 - 0.15, nr)
    top_ridge = None
    cut = THATCH_PIECE
    m.add(sw.BELIAN, *_rod((x0 + 0.1, yc, z_ridge - rr / cp - 0.1), (x1 - 0.1, yc, z_ridge - rr / cp - 0.1), 0.07, 12,
                           seg=cut), piece="ridge beam")
    for side in (-1, 1):
        es = np.array([0.0, side * cp, -sp])
        en = np.array([0.0, side * sp, cp])
        R0 = np.array([0.0, yc, z_ridge])
        for x in rx:  # rafters cross a little over the ridge
            a = R0 + x * X - 0.18 * es - rr * en
            e = R0 + x * X + S * es - rr * en
            m.add(sw.BARK, *_rod(a, e, rr * (1 + rng.uniform(-0.08, 0.08)), rn, seg=rafter_seg), piece="rafters")
        ps = np.arange(0.22, S - 0.05, purlin_step)
        for s in ps:
            c = R0 + s * es + (rp - 0.012) * en  # sits a little into the rafters, well under the thatch
            m.add(sw.BAMBOO, *_rod(c + (x0 + 0.04) * X, c + (x1 - 0.04) * X, rp, pn, seg=cut), piece="purlins")
            if lash:  # every other purlin tied to every other rafter, staggered (the rest are tied on the inside)
                for j, x in enumerate(rx):
                    if int(round(s / purlin_step)) % 2 == 0 and (j + int(round(s / purlin_step)) // 2) % 2 == 0:
                        _lash_cross(m, R0 + x * X + s * es + (rp - 0.012 - rr) * en, X, es, rp, rr, 0.005, 1, 1)
        O = R0 + 2 * rp * en
        k = int(math.ceil((S + 0.05) / expose))
        for i in range(k):
            s1 = S - i * expose
            s0 = max(-0.04, s1 - 0.95)
            if s1 - s0 < 0.2:
                s1 = s0 + 0.2
            if i == 0:  # the eave course: rows laid one over the other, each a little shorter, so the eave
                for j in range(eave):  # shows a thick (15-20 cm) ragged, layered edge
                    _thatch_row(m, O, es, en, x0, x1, s0, s1 - 0.035 * j, 0.06 + 0.09 * j / (eave - 1),
                                0.045 if eave > 2 else 0.055, rng, jag_eave or jag)
            else:
                _thatch_row(m, O, es, en, x0, x1, s0, s1, 0.075, 0.03, rng, jag)
        # the ridge cap: sago leaves folded over the ridge and tied down
        Oc = O + 0.1 * en
        _thatch_row(m, Oc - 0.08 * es, es, en, x0 + 0.02, x1 - 0.02, 0.0, 0.5, 0.05, 0.035, rng, jag,
                    piece="ridge cap")
        top_ridge = float((Oc + 0.035 * 0.8 * en)[2])
        if barge:
            for xb in (x0 + 0.03, x1 - 0.03):
                a = R0 + xb * X - 0.05 * es + 0.16 * en
                e = R0 + xb * X + (S + 0.02) * es + 0.16 * en
                m.add(sw.BELIAN, *_cbeam(a, e, 0.035, 0.2, en, seg=cut), piece="barge boards")
    zr = top_ridge + 0.06
    _bamboo(m, (x0 + 0.05, yc, zr), (x1 - 0.05, yc, zr), 0.045, max(0.4, bind * 0.45), piece="ridge pole",
            nodes="ridge pole", seg=cut)
    for x in np.arange(x0 + 0.4, x1 - 0.3, bind):
        _wrap(m, (x, yc, zr), X, 0.045, 3 if bind < 2 else 2, 0.008, 12)
    return zr + 0.045


# =========================================================================== the sago rasp and its bits
def _rasp_board(m, c, length: float, width: float, rows: int, yaw: float = 0.0, tilt: float = 0.0,
                board="rasp board", spikes="rasp spikes"):
    """The marut: a hardwood board *length* x *width* studded with *rows* rows of SPIKES_PER_ROW nails (their
    points up), two grips at its ends; centred at *c*, turned *yaw* and tipped *tilt* about its length."""
    c = np.asarray(c, float)
    th = 0.03
    cy, sy = math.cos(yaw), math.sin(yaw)
    ct, st = math.cos(tilt), math.sin(tilt)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])

    def put(VF):
        V, F = VF
        return V @ R.T + c, F

    m.add(sw.BELIAN, *put(_cbeam((-length / 2, 0, -th / 2), (length / 2, 0, -th / 2), width, th, Z)), piece=board)
    for s in (-1, 1):  # grips
        m.add(sw.BELIAN, *put(_rod((s * length / 2 - s * 0.02, 0, -th / 2), (s * (length / 2 + 0.16), 0, -th / 2),
                                   0.022, 10)), piece=board)
    xs = np.linspace(-length / 2 + 0.05, length / 2 - 0.05, SPIKES_PER_ROW)
    ys = np.linspace(-width / 2 + 0.012, width / 2 - 0.012, rows) if rows > 1 else np.array([0.0])
    pts = np.array([(x + (0.5 * (length - 0.1) / SPIKES_PER_ROW if i % 2 else 0.0) * 0.5, y, 0.0)
                    for i, y in enumerate(ys) for x in xs])
    V, F = _cone(0.0035, 0.018, 5)
    V, F = _batch(V, F, pts)
    m.add(sw.CAST_IRON, *put((V, F)), piece=spikes)


def _woven_mat(m, x0, y0, x1, y1, z: float, step: float = 0.045, piece="catch mat", colour=sw.RATTAN):
    """A mat of rattan strips woven over and under (each strip waves up and down past the ones it crosses)."""
    w, t, amp = step * 0.82, 0.004, 0.0035
    for ax in (0, 1):
        a0, a1, b0, b1 = (x0, x1, y0, y1) if ax == 0 else (y0, y1, x0, x1)
        nb = max(1, int((b1 - b0) / step))
        na = max(2, int((a1 - a0) / step))
        for i in range(nb):
            bc = b0 + (i + 0.5) * (b1 - b0) / nb
            S = []
            for j in range(na + 1):
                a = a0 + j * (a1 - a0) / na
                zz = z + amp * (1 + (1 if (i + j + ax) % 2 else -1)) + (t if ax else 0.0)
                pts = [(a, bc - w / 2, zz), (a, bc + w / 2, zz), (a, bc + w / 2, zz + t), (a, bc - w / 2, zz + t)]
                S.append([(p[0], p[1], p[2]) if ax == 0 else (p[1], p[0], p[2]) for p in pts])
            m.add(colour, *_loft(S), piece=piece)


def _lumps(m, c, spread: float, size: float, n: int, rng, colour=SAGO_PITH, piece="rasped pith", z0: float = 0.0):
    """A heap of *n* soft lumps (rasped pith) about *c*."""
    for _ in range(n):
        a, r = rng.uniform(0, 2 * math.pi), spread * math.sqrt(rng.uniform())
        s = size * rng.uniform(0.6, 1.2)
        m.add(colour, *ds._ellipsoid(c[0] + r * math.cos(a), c[1] + r * math.sin(a), z0 + s * 0.4,
                                     s, s * rng.uniform(0.7, 1.1), s * 0.45, 10, 6), piece=piece)


def _shreds(m, c, spread: float, peak: float, n: int, rng, colour=SAGO_PITH, piece="rasped pith"):
    """A soft heap of rasped sago pith (pou) about *c*: a low mound *spread* across (radius) and *peak* high,
    *n* thin curled slivers 3-8 cm long lying every one its own way on and over it."""
    c = np.asarray(c, float)

    def height(r):
        return peak * max(0.0, 1.0 - (r / spread) ** 2) ** 1.5

    rs = np.linspace(spread, 0.0, 9)[1:-1]
    prof = [(0.0, 0.0), (spread, 0.0)] + [(float(r), height(r) * 0.8) for r in rs] + [(0.0, peak * 0.8)]
    m.add(colour, *ds._moved(sw.lathe(prof, 20), *c), piece=piece)
    for _ in range(n):
        a, r = rng.uniform(0, 2 * math.pi), spread * 1.1 * math.sqrt(rng.uniform())
        p = c + (r * math.cos(a), r * math.sin(a), height(r) * 0.8 + rng.uniform(0.0, 0.012))
        ln, yaw, tilt = rng.uniform(0.03, 0.08), rng.uniform(0, math.pi), rng.uniform(-0.4, 0.4)
        d = np.array([math.cos(yaw) * math.cos(tilt), math.sin(yaw) * math.cos(tilt), math.sin(tilt)])
        q0, q2 = p - ln / 2 * d, p + ln / 2 * d
        q0[2], q2[2] = max(q0[2], c[2] + 0.004), max(q2[2], c[2] + 0.004)
        q1 = (q0 + q2) / 2 + (0.0, 0.0, 0.2 * ln * rng.uniform(0.2, 1.0))  # curled up a little
        w = rng.uniform(0.008, 0.016)
        for a_, b_ in ((q0, q1), (q1, q2)):
            m.add(colour, *_cbeam(a_, b_, w, 0.003, Z, 0.0), piece=piece)


# Ref: the log (tual) is split, then its pith rasped with a marut, a board studded with rows of nails, while it lies
# in a cradle of crossed stakes; the shredded pith falls on a mat (Sibu Melanau Association demonstration, Borneo
# Post 2016; Naim et al., The Sago Terminology among the Melanau of Sarawak).
def _rasping(m, x: float, y: float, Ln: float, D: float, H: float, rows: int, rng, mat: bool = True):
    r = D / 2
    zc = H + r
    rs = 0.035
    phi = math.radians(35)
    zx = H + r - (r + rs) / math.sin(phi)
    # the split log: the debarked trunk's outer rind an open half-round shell (no lid), the white pith filling it
    # a little proud of the rind's rim at the ends and scooped out where it has been rasped (Ref: the bark is
    # taken off before the log is split and rasped: Sibu Melanau Association demonstration, Borneo Post 2016)
    rind = 0.022
    _arc_board(m, (x - Ln / 2, y, zc), X, Y, -Z, r - rind, 0.0, math.pi, rind, Ln, sw.TIMBER_LIGHT, "split log", 17)
    for e in (-1, 1):  # the cut ends' rind a little darker and rough: rings of the rind's fibres
        _arc_board(m, (x + e * (Ln / 2 - 0.035) - 0.012, y, zc), X, Y, -Z, r - 0.004, 0.08, math.pi - 0.08, 0.006,
                   0.024, sw.BARK, "split log", 15)
    ri = r - rind
    k = 13
    xs = np.linspace(-Ln / 2 + 0.004, Ln / 2 - 0.004, 11)
    scoop = 0.25 * r * np.sin(np.linspace(0, math.pi, len(xs))) ** 2
    S = []
    for xx, sc in zip(xs, scoop):
        top = zc + 0.008 - sc
        if top >= zc:  # full lower half, its top a little crowned above the rim
            arc = [(y + ri * math.cos(t), zc - ri * math.sin(t)) for t in np.linspace(0.0, math.pi, k)]
            sec = arc + [(y - 0.97 * ri, top), (y + 0.97 * ri, top)]
        else:  # the circle's segment below the scooped surface
            h = (zc - top) / ri
            t0 = math.asin(min(h, 0.999))
            arc = [(y + ri * math.cos(t), zc - ri * math.sin(t)) for t in np.linspace(t0, math.pi - t0, k)]
            yl, yr = arc[-1][0], arc[0][0]
            sec = arc + [(yl + (yr - yl) / 3, top), (yl + 2 * (yr - yl) / 3, top)]
        S.append([(x + xx, a_, b_) for a_, b_ in sec])
    m.add(SAGO_PITH, *_loft(S), piece="pith")
    # crossed stakes at both ends, lashed where they cross, joined by a rail
    for sx in (-1, 1):
        xx = x + sx * (Ln / 2 - 0.12)
        top = zc + 0.18
        for sy in (-1, 1):
            b = (xx, y - sy * math.tan(phi) * zx, 0.0)
            t = (xx, y + sy * math.tan(phi) * (top - zx), top)
            m.add(sw.BELIAN, *_rod(b, t, rs, 10, rs * 0.85), piece="stakes")
        _lash_cross(m, (xx, y, zx), _unit((0, math.tan(phi), 1)), _unit((0, -math.tan(phi), 1)), rs, rs, 0.006, 2)
    for sy in (-1, 1):
        yy = y + sy * math.tan(phi) * (zx * 0.5)
        m.add(sw.BELIAN, *_rod((x - Ln / 2 + 0.04, yy, zx * 0.5), (x + Ln / 2 - 0.04, yy, zx * 0.5), 0.025, 10),
              piece="stakes")
        for sx in (-1, 1):
            _wrap(m, (x + sx * (Ln / 2 - 0.12), yy, zx * 0.5), X, 0.025, 3, 0.006, 10)
    # the marut put down on the mat in front of the log between strokes, its nails up
    bw_ = max(0.14, rows * 0.013 + 0.03)
    if mat:
        _woven_mat(m, x - Ln / 2 - 0.15, y - r - 0.45, x + Ln / 2 + 0.15, y + r + 0.45, 0.0)
        _shreds(m, (x, y + 0.05, 0.012), r + 0.05, 0.13, 220, rng)
        _rasp_board(m, (x + 0.05 * Ln, y - r - 0.3, 0.012 + 0.03), min(0.9, Ln * 0.85), bw_, rows, yaw=0.18)
    else:
        _rasp_board(m, (x + 0.04 * Ln, y - r - 0.06, zc - 0.02), min(0.9, Ln * 0.85), bw_, rows, yaw=0.0,
                    tilt=math.radians(62))


def _sago_rasping_cradle(m, v):
    _rasping(m, 0.0, 0.0, v["length"], v["diameter"], v["height"], int(round(v["rows"])),
             np.random.default_rng(806))
    # a rattan basket for the rasped pith
    rng = np.random.default_rng(8061)
    bx, by = v["length"] / 2 + 0.45, 0.25
    prof = [(0.0, 0.0), (0.2, 0.0), (0.25, 0.32), (0.27, 0.32), (0.27, 0.34), (0.235, 0.34), (0.185, 0.02), (0.0, 0.02)]
    m.add(sw.RATTAN, *ds._moved(sw.lathe(prof, 24), bx, by, 0.0), piece="basket")
    for z in (0.08, 0.16, 0.24):
        m.add(sw.BAMBOO, *_ring((bx, by, z), Z, 0.2 + 0.05 * z / 0.32 + 0.006, 0.006, 24, 4), piece="basket hoops")
    _shreds(m, (bx, by, 0.22), 0.215, 0.12, 60, rng)


# =========================================================================== the sago pearl roasting stove
# Ref: sago pearls (sagu) are sieved then roasted over a wood fire for half an hour to an hour (The Star 2023) on a
# belanga, a traditional wood-fired clay oven, in shallow iron pans (Borneo Post 2019; Kampung Tellian demos).
def _sago_pearl_stove(m, v):
    n, Dw, L, H = int(round(v["woks"])), v["diameter"], v["length"], v["height"]
    rng = np.random.default_rng(805)
    d = min(Dw, (L - 0.2) / n - 0.08)
    Dp = max(d + 0.32, 0.75)  # the body's depth
    y0 = -Dp / 2
    foot = box(-L / 2, -Dp / 2, L / 2, Dp / 2).buffer(-0.14).buffer(0.14, 12)  # rounded corners
    zp = 0.12  # brick plinth
    zm = zp + 0.45 * (H - zp)  # the top of the firing mouths
    cx = [(-L / 2 + (i + 0.5) * L / n) for i in range(n)]
    holes, chambers = [], []
    for x in cx:
        chambers.append(ds.circle(x, 0.0, 0.4 * d, 32).union(box(x - 0.15 * d - 0.04, -Dp, x + 0.15 * d + 0.04, 0.0)))
        holes.append(ds.circle(x, 0.0, 0.47 * d, 40))
    # plinth: two courses of bricks under the clay body
    for c, z in enumerate((0.0, 0.06)):
        ring = foot.buffer(-0.01, 8).exterior
        per = ring.length
        nbk = max(8, int(per / 0.23))
        for i in range(nbk):
            s0, s1 = (i + 0.5 * (c % 2)) * per / nbk, (i + 0.5 * (c % 2) + 0.94) * per / nbk
            p0, p1 = ring.interpolate(s0 % per), ring.interpolate(min(s1, per) if s1 <= per else s1 - per)
            if s1 > per and s0 < per:
                continue
            a, b = np.array([p0.x, p0.y, z + 0.028]), np.array([p1.x, p1.y, z + 0.028])
            m.add(sw.TERRACOTTA, *_cbeam(a, b, 0.1, 0.054, Z, 0.006),
                  piece="brick plinth")
    _plan(m, sw.TERRACOTTA, foot.buffer(-0.1), 0.0, zp, "brick plinth")
    # the clay body: the lower part open for the fireboxes, the upper with the woks' holes, a rounded rim
    _plan(m, sw.TERRACOTTA, foot.difference(shapely.unary_union(chambers)), zp, zm, "clay body")
    _plan(m, sw.TERRACOTTA, foot.difference(shapely.unary_union(holes)), zm, H - 0.03, "clay body")
    rim = np.array(foot.buffer(-0.03, 6).exterior.coords)[:-1]
    rim = rim[np.r_[True, np.linalg.norm(np.diff(rim, axis=0), axis=1) > 0.01]]
    m.add(sw.TERRACOTTA, *_loop(np.column_stack([rim, np.full(len(rim), H - 0.03)]), Z, 0.03, 6), piece="clay body")
    for x in cx:
        # the firing mouth: an arched ring of bricks round the opening at the front
        wm = 0.3 * d + 0.08
        hm = zm - zp
        arch = box(-wm / 2 - 0.07, 0, wm / 2 + 0.07, hm - wm / 2).union(ds.circle(0, hm - wm / 2, wm / 2 + 0.07, 32))
        hole = box(-wm / 2, 0, wm / 2, hm - wm / 2).union(ds.circle(0, hm - wm / 2, wm / 2, 32))
        ring = arch.difference(hole).intersection(box(-1, 0.01, 1, hm + 0.2))
        geom = shapely.affinity.translate(ring, x, zp)
        _put(m, sw.TERRACOTTA, geom.union(box(x - wm / 2 - 0.09, zp, x + wm / 2 + 0.09, zp + 0.035)),
             y0 - 0.035, y0 + 0.02, "firing mouths")
        # firewood poking out and the embers inside
        for k in range(3):
            a = (x + (k - 1) * 0.07, y0 - 0.35, zp + 0.05 + 0.05 * (k % 2))
            b = (x + (k - 1) * 0.04, 0.0 - 0.1 * d, zp + 0.06 + 0.03 * (k % 2))
            m.add(sw.BARK, *_rod(a, b, 0.032 * (1 + rng.uniform(-0.2, 0.2)), 9), piece="firewood")
        for k in range(10):
            ex, ey = x + rng.uniform(-0.25, 0.25) * d, rng.uniform(-0.3, 0.2) * d
            s = rng.uniform(0.03, 0.06)
            m.add(EMBER, *ds._ellipsoid(ex, ey, zp + 0.015, s, s * 0.8, s * 0.4, 8, 4), piece="embers")
        # the wok: a shallow iron pan with a rolled rim, its rim's outside *d* across
        R, depth, t = d / 2, 0.19 * d, 0.006
        zb = H + 0.015 - depth
        out = [(R * math.sin(q), zb + depth * (1 - math.cos(q))) for q in np.linspace(0, math.pi / 2, 12)]
        out = [(R * (r / R) ** 1.0, z) for r, z in out]
        prof = [(0.0, zb)] + out[1:] + [(R, H + 0.022), (R - 0.012, H + 0.022)] + \
               [((r - t) * 0.985, z + t) for r, z in out[::-1][1:-1]] + [(0.0, zb + t)]
        m.add(sw.CAST_IRON, *ds._moved(sw.lathe(prof, 40), x, 0.0, 0.0), piece="woks")
        for s in (-1, 1):  # loop handles
            m.add(sw.CAST_IRON, *_ring((x + s * (R + 0.035), 0.0, H + 0.015), Y, 0.045, 0.009, 14, 5),
                  piece="wok handles")
        # roasting pearls, stirred into ripples
        fill = 0.45 * depth
        pts = [(0.0, zb + t)]
        for q in np.linspace(0, 1, 10)[1:]:
            rr_ = (R - 0.02) * math.sqrt(q) * math.sqrt(fill / depth) * 1.35
            rr_ = min(rr_, (R - 0.02) * 0.92)
            pts.append((rr_, zb + t + fill * (rr_ / R) ** 2 * 0.6))
        top = [(r, zb + t + fill + 0.006 * math.sin(r * 60)) for r, _ in pts[::-1][:-1]]
        m.add(SAGO_PEARL, *ds._moved(sw.lathe(pts + top + [(0.0, zb + t + fill)], 36), x, 0.0, 0.0),
              piece="sago pearls")
        # and the pearls themselves heaped on the bed: little granules (clumps of pearls) in a low bumpy mound,
        # thicker in the middle where they are pushed together by the paddle
        rt = top[0][0]
        G = ds._ellipsoid(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 6, 4)
        for _ in range(300):
            a, rr_ = rng.uniform(0, 2 * math.pi), rt * 0.95 * math.sqrt(rng.uniform())
            g = rng.uniform(0.008, 0.015) * d
            h = zb + t + fill + 0.006 * math.sin(rr_ * 60) + 0.012 * d * (1 - (rr_ / rt) ** 2) * rng.uniform(0.3, 1.0)
            V = G[0] * (g, g * rng.uniform(0.8, 1.2), g * 0.75) + (x + rr_ * math.cos(a), rr_ * math.sin(a), h)
            m.add(SAGO_PEARL, V, G[1], piece="sago pearls")
    # the chimney behind: a clay collar, an iron pipe with a rain cap on three stays
    xc = cx[-1] + 0.35 * d if n > 1 else 0.0
    xc = min(xc, L / 2 - 0.25)
    yc = Dp / 2 + 0.06
    m.add(sw.TERRACOTTA, *ds._moved(ds.frustum(0.2, 0.15, 0.0, H + 0.12, 24), xc, yc - 0.06, 0.0),
          piece="chimney collar")
    m.add(sw.CAST_IRON, *ds._moved(ds.frustum(0.1, 0.1, H + 0.1, H + 1.9, 24), xc, yc - 0.06, 0.0), piece="chimney")
    m.add(sw.CAST_IRON, *ds._moved(ds.frustum(0.24, 0.02, H + 2.0, H + 2.15, 24), xc, yc - 0.06, 0.0),
          piece="chimney")
    for k in range(3):
        a = 2 * math.pi * k / 3
        p = np.array([xc + 0.1 * math.cos(a), yc - 0.06 + 0.1 * math.sin(a), H + 1.86])
        q = np.array([xc + 0.18 * math.cos(a), yc - 0.06 + 0.18 * math.sin(a), H + 2.03])
        m.add(sw.CAST_IRON, *_rod(p, q, 0.008, 6), piece="chimney")
    for z in (H + 0.5, H + 1.2):
        m.add(sw.CAST_IRON, *_ring((xc, yc - 0.06, z), Z, 0.108, 0.01, 24, 4), piece="chimney")
    # a stirring paddle resting in the first wok and a round sieve leaning on the front
    x = cx[0]
    m.add(sw.TIMBER_LIGHT, *_rod((x - 0.15 * d, -0.05, H - 0.05), (x + 0.75 * d, 0.25 * d, H + 0.45), 0.018, 10),
          piece="paddle")
    m.add(sw.TIMBER_LIGHT, *_cbeam((x - 0.3 * d, -0.08, H - 0.06), (x - 0.15 * d, -0.05, H - 0.05), 0.14, 0.015,
                                   _unit((0.2, -0.5, 1))), piece="paddle")
    sv = sw.lathe([(0.0, 0.0), (0.3, 0.0), (0.32, 0.07), (0.3, 0.07), (0.28, 0.012), (0.0, 0.012)], 32)
    V, F = sv
    tilt = math.radians(70)
    Rx = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    V = V @ Rx.T + (L / 2 + 0.36, y0 + 0.35, 0.3)
    V[:, 2] -= min(0.0, V[:, 2].min())
    m.add(sw.RATTAN, V, F, piece="sieve")


# =========================================================================== posts, braces and frames
def post_grid(v) -> tuple:
    """(posts along x, posts along y) of the tall stilt frame at sizes *v*."""
    s = v["spacing"]
    return max(2, round(v["length"] / s) + 1), max(2, round(v["width"] / s) + 1)


def _stilts(m, L: float, W: float, top: float, s: float | None, tiers: int, rng, grid=None, rp: float = 0.15,
            pegs: bool = True, lash: bool = True, every: int = 2, seg: int = 16, names=None, outer: bool = False,
            cut: float | None = None, pad_c: float = 0.015):
    """A grid of round belian stilts on sole pads, tied by girts and X-braced in *tiers*, with bearers and joists
    on top: the tops of the joists at *top*, the frame exactly L x W; long members in lengths of at most *cut*.
    With *outer*, only the front and back lines are lashed (once round). Returns (xs, ys) of the post lines."""
    names = {"posts": "posts", "braces": "braces", "girts": "girts", "bearers": "bearers", "joists": "joists",
             "pads": "sole pads", "pegs": "pegs", **(names or {})}
    nx, ny = grid
    rg = 0.06  # girt radius
    pad = rp + 2 * rg + 0.01  # the outer posts' centres in from the edges: their girts and braces inside L x W
    hp = rp + 0.05  # a sole pad's half size
    xs = np.linspace(-L / 2 + pad, L / 2 - pad, nx)
    ys = np.linspace(-W / 2 + pad, W / 2 - pad, ny)
    jh, bh = 0.15, 0.25  # joist and bearer depth
    zb = top - jh - bh  # the posts' tops
    zp = 0.08
    for x in xs:
        for y in ys:
            m.add(sw.BELIAN, *_cbeam((x, y - hp, zp / 2), (x, y + hp, zp / 2), 2 * hp, zp, Z, pad_c),
                  piece=names["pads"])
            r = rp * (1 + rng.uniform(-0.06, 0.06))
            m.add(sw.BELIAN, *_rod((x + rng.uniform(-0.01, 0.01), y, zp), (x, y, zb), r, seg, r * 0.9, cut),
                  piece=names["posts"])
    # girts: one level at mid height, or one at each tier's top
    t = int(tiers)
    z_lo = zp + 0.35
    levels = [z_lo + (zb - 0.3 - z_lo) * (k + 1) / t for k in range(t)] if t else [(zp + zb) / 2]
    if t:
        levels = [z_lo] + levels
    for k, z in enumerate(levels):
        for y in ys:
            yy = y - rp - rg
            m.add(sw.BELIAN, *_rod((-L / 2 + 0.02, yy, z), (L / 2 - 0.02, yy, z), rg, 10, seg=cut),
                  piece=names["girts"])
            if lash and (not outer or (y in (ys[0], ys[-1]) and k == 0)):
                for x in xs[:: max(1, every // 2)]:
                    _wrap(m, (x, y, z - rg - 0.015), Z, rp * 0.95, 1 if outer else 2, 0.008, 10)
        for x in xs:
            xx = x + rp + rg
            m.add(sw.BELIAN, *_rod((xx, -W / 2 + 0.02, z + 2 * rg), (xx, W / 2 - 0.02, z + 2 * rg), rg, 10, seg=cut),
                  piece=names["girts"])
    # X-braces in every tier: the outer lines and every *every*-th line inside, both ways
    if t:
        rb = 0.045
        bys = [i for i in range(ny) if i in (0, ny - 1) or i % every == 0]
        bxs = [i for i in range(nx) if i in (0, nx - 1) or i % every == 0]
        for k in range(t):
            za, zc = levels[k] + 0.1, levels[k + 1] - 0.1
            for i in bys:
                sgn = -1 if i < ny / 2 else 1
                yy = ys[i] + sgn * (rp + rb)
                for j in range(nx - 1):
                    for h, (a, b) in enumerate((((xs[j], za), (xs[j + 1], zc)), ((xs[j], zc), (xs[j + 1], za)))):
                        lap = sgn * 0.006 * h  # the second brace of an X laps over the first
                        p, q = np.array([a[0], yy + lap, a[1]]), np.array([b[0], yy + lap, b[1]])
                        p, q = p + 0.04 * _unit(q - p), q - 0.04 * _unit(q - p)  # each its own lap on the post
                        m.add(sw.BELIAN, *_rod(p, q, rb, 8 if not outer else 6, seg=cut), piece=names["braces"])
                        if pegs:
                            for e in (p, q):
                                m.add(sw.BELIAN, *_rod(e + (0, sgn * (rb + 0.02), 0), e - (0, sgn * (rp * 0.6), 0),
                                                       0.014, 6), piece=names["pegs"])
            for j in bxs:
                sgn = -1 if j < nx / 2 else 1
                xx = xs[j] + sgn * (rp + rb)
                for i in range(ny - 1):
                    for h, (a, b) in enumerate((((ys[i], za), (ys[i + 1], zc)), ((ys[i], zc), (ys[i + 1], za)))):
                        lap = sgn * 0.006 * h
                        p, q = np.array([xx + lap, a[0], a[1]]), np.array([xx + lap, b[0], b[1]])
                        p, q = p + 0.04 * _unit(q - p), q - 0.04 * _unit(q - p)
                        m.add(sw.BELIAN, *_rod(p, q, rb, 8 if not outer else 6, seg=cut), piece=names["braces"])
                        if pegs:
                            for e in (p, q):
                                m.add(sw.BELIAN, *_rod(e + (sgn * (rb + 0.02), 0, 0), e - (sgn * (rp * 0.6), 0, 0),
                                                       0.014, 6), piece=names["pegs"])
    # bearers on the posts along x, joists across them
    for y in ys:
        m.add(sw.BELIAN, *_cbeam((-L / 2, y, zb + bh / 2), (L / 2, y, zb + bh / 2), 0.2, bh, Z, seg=cut),
              piece=names["bearers"])
    nj = max(2, int(math.ceil((L - 0.1) / 0.6)) + 1)
    for x in np.linspace(-L / 2 + 0.05, L / 2 - 0.05, nj):
        m.add(sw.BELIAN, *_cbeam((x, -W / 2, top - jh / 2), (x, W / 2, top - jh / 2), 0.08, jh, Z, seg=cut),
              piece=names["joists"])
    return xs, ys


# Ref: the SCV tall house stands on 49 belian stilts tied with rattan, no nails (The Star 2005, "Standing tall
# through the years"); posts 0.25-0.35 m round, 2-12 m tall (up to 40 ft), tied by girts and X-braces.
def _stilt_frame(m, v):
    L, W, H, s, t = v["length"], v["width"], v["height"], v["spacing"], int(round(v["tiers"]))
    grid = post_grid(v)
    rng = np.random.default_rng(808)
    n = grid[0] * grid[1]
    lash = n <= 260
    _stilts(m, L, W, H, s, t, rng, grid=grid, pegs=True, lash=lash, every=2, seg=16 if n <= 300 else 12,
            cut=0.09 * max(L, W, H))


# =========================================================================== the two-rail ladder
def ladder_rungs(H: float, angle_deg: float, spacing: float) -> int:
    """How many rungs a two-rail ladder *H* tall at *angle_deg* has with rungs about *spacing* apart: always odd."""
    length = H / math.sin(math.radians(angle_deg))
    return _odd(length / spacing - 0.5)


def _ladder(m, base, H: float, angle_deg: float, W: float, spacing: float, rng, handrail: bool = True,
            prefix: str = "", rope: bool = True, stones: bool = True, light: bool = False):
    """A two-rail Melanau ladder from *base* (its foot's middle) leaning up towards +y to *H* (its rails cut level
    at the bottom and the top), round rungs lashed with rattan, an odd number of them."""
    bx, by, bz = base
    A = math.radians(angle_deg)
    reach = H / math.tan(A)
    rr, rg = 0.045, 0.027
    rails = (W / 2 - 0.07)
    k = 14
    for s in (-1, 1):
        x = bx + s * rails
        S = []
        for z in (0.0, H):
            yc = by + z / math.tan(A)
            a = np.linspace(0, 2 * math.pi, k, endpoint=False)
            S.append([(x + rr * math.cos(q), yc + rr / math.sin(A) * math.sin(q), bz + z) for q in a])
        m.add(sw.BELIAN, *_loft(S), piece=prefix + "rails")
    n = ladder_rungs(H, angle_deg, spacing)
    d = np.array([0.0, math.cos(A), math.sin(A)])
    for i in range(n):
        f = (i + 1) / (n + 1)
        c = np.array([bx, by + f * reach, bz + f * H])
        _bamboo(m, c - (W / 2) * X, c + (W / 2) * X, rg * (1 + rng.uniform(-0.06, 0.06)), 0.3,
                piece=prefix + "rungs", nodes=prefix + "rung nodes", n=10)
        for s in (-1, 1):  # each joint: turns round the rail above and below the rung, and an X across it
            p = c + s * rails * X
            if light:
                _wrap(m, p, d, rr, 1, 0.009, 8)
                continue
            _wrap(m, p + 0.035 * d, d, rr, 2, 0.0065, 10)
            _wrap(m, p - 0.035 * d, d, rr, 2, 0.0065, 10)
            _lash_cross(m, p, d, X, rr, rg, 0.006, 1)
    if handrail:
        side = bx + rails + 0.22
        t0, t1 = 0.06, (H - 0.95) / H
        if t1 > t0 + 0.1:
            p0 = np.array([side, by + t0 * reach, bz + t0 * H + 0.9])
            p1 = np.array([side, by + t1 * reach, bz + H])
            S = []
            for p in (p0, p1):
                a = np.linspace(0, 2 * math.pi, 12, endpoint=False)
                S.append([(p[0] + 0.03 * math.cos(q), p[1] + 0.03 / math.sin(A) * math.sin(q), p[2]) for q in a])
            m.add(sw.BELIAN, *_loft(S), piece=prefix + "handrail")
            for f in np.linspace(t0 + 0.04, t1 - 0.05, max(2, int((t1 - t0) * H / 1.6) + 1)):
                a = np.array([bx + rails, by + f * reach, bz + f * H])
                b = np.array([side, a[1], a[2] + 0.9 - 0.02])
                m.add(sw.BELIAN, *_rod(a, b, 0.022, 8), piece=prefix + "handrail")
                _wrap(m, a + 0.03 * d, d, rr, 2, 0.006, 10)
    if rope:  # a rattan rope tied to the top rung to pull the ladder up at night
        f = n / (n + 1)
        c = np.array([bx - rails * 0.3, by + f * reach, bz + f * H])
        drop = min(H * 0.45, 3.0)
        pts = [c + (0.0, -0.04 - 0.08 * math.sin(math.pi * q), -drop * q) for q in np.linspace(0, 1, 9)]
        m.add(sw.RATTAN, *_pipe(pts, 0.011, 7, ref=X), piece=prefix + "pull rope")
        m.add(sw.RATTAN, *_ring(c, X, rg + 0.012, 0.011, 12, 5), piece=prefix + "pull rope")
    if stones:
        for s in (-1, 1):
            m.add(sw.GRANITE, *ds._ellipsoid(bx + s * rails, by + 0.02, bz, 0.16, 0.13, 0.055, 12, 6),
                  piece=prefix + "foot stones")


# Ref: Melanau tall-house ladders always have an odd number of rungs, for luck (Kajomag, "3 things you need to know
# about the Melanau tall house"); round rails, lashed rungs; pulled up at night against raiders (SCV).
def _tall_ladder(m, v):
    H, A, W = v["height"], math.radians(v["angle"]), v["width"]
    _ladder(m, (0.0, 0.0, 0.0), H, v["angle"], W, v["spacing"], np.random.default_rng(810),
            handrail=v["handrail"] >= 0.5)
    # a short belian sill the rails' tops hook over (the doorway's threshold of whatever house it is leant on):
    # no wider than the ladder, so it fits any house; the house itself is the user's
    y = H / math.tan(A) + 0.045 / math.sin(A) + 0.07
    sl = W + 0.1
    m.add(sw.BELIAN, *_cbeam((-sl / 2, y, H - 0.08), (sl / 2, y, H - 0.08), 0.14, 0.16, Z), piece="door sill")


# =========================================================================== the sago trampling platform
CHUTE_R, CHUTE_T = 0.058, 0.009  # the split bamboos of the chute: inner radius and wall


def _chute_line(v):
    """(x0, z0, slope, run, drop) of the trampling platform's chute: its bamboos' axis starts at (x0, z0), just
    inside the platform's +x edge with their undersides on the slats, and falls *drop* over *run* (its Chute
    length C along the slope, at most 28 degrees, never lower than 0.45 m off the ground)."""
    C, H, L = v["chute"], v["height"], v["length"]
    drop = min(C * math.sin(math.radians(28)), H - 0.45)
    run = math.sqrt(max(C * C - drop * drop, 1e-6))
    return L / 2 - 0.03, H + CHUTE_R + CHUTE_T, math.atan2(drop, run), run, drop


def chute_trestles(v) -> list:
    """Where (x) the trampling platform's chute rests on crossed trestles: one at its middle, two on a long chute;
    none where it runs too low for one."""
    x0, z0, _, run, drop = _chute_line(v)
    out = []
    for f in ((0.55,) if v["chute"] <= 2.5 else (0.35, 0.8)):
        if z0 - f * drop - CHUTE_R > 0.35:
            out.append(x0 + f * run)
    return out


def _arc_board(m, c, e_len, e_a, e_b, R: float, a0: float, a1: float, t: float, length: float, colour, piece,
               k: int = 9, seg: float = 0.3):
    """A board bent round an arc (a split bamboo, a dug-out trough's shell, a split log's rind): radius R about
    the line through *c* along *e_len*, angles a0..a1 in the plane (e_a, e_b), *t* thick, *length* long (in
    lengths of at most *seg*, so the tile draws it in turn with what lies in it)."""
    c, e_len, e_a, e_b = (np.asarray(q, float) for q in (c, e_len, e_a, e_b))
    q = np.linspace(a0, a1, k)
    e = np.cos(q)[:, None] * e_a + np.sin(q)[:, None] * e_b
    ring = np.vstack([R * e, (R + t) * e[::-1]])  # inner arc a0 -> a1, outer arc back
    n = max(1, int(math.ceil(length / seg)))
    along = np.linspace(0.0, length, n + 1)
    V = (c + along[:, None, None] * e_len + ring[None]).reshape(-1, 3)
    k2 = 2 * k
    F = []
    for i in range(n):
        for j in range(k2):
            a, b = i * k2 + j, i * k2 + (j + 1) % k2
            cc, d = (i + 1) * k2 + (j + 1) % k2, (i + 1) * k2 + j
            F += [(a, b, cc), (a, cc, d)]
    for off, rev in ((0, True), (n * k2, False)):  # the two ends: strips between the inner and outer arcs
        for j in range(k - 1):
            o0, o1, i1, i0 = off + j, off + j + 1, off + k2 - 2 - j, off + k2 - 1 - j
            tri = [(o0, o1, i1), (o0, i1, i0)]
            F += [x[::-1] for x in tri] if rev else tri
    m.add(colour, *_fix(V, np.array(F, np.int64)), piece=piece)


# Ref: trampling (menyak) is done on a raised platform over the river; the pith is trodden on a mat or fine sieve,
# the starch water runs down split-bamboo chutes to settling troughs (jalur); Rumah Belanga / sapan units at
# Kampung Tabo and Tellian (Naim et al.; Sarawak Museum page on sago).
def _sago_trampling_platform(m, v):
    L, W, H = v["length"], v["width"], v["height"]
    rng = np.random.default_rng(807)
    C = v["chute"]
    # stilts, bearers along x, bamboo joists across
    nx = max(2, int(math.ceil(L / 1.5)) + 1)
    xs = np.linspace(-L / 2 + 0.12, L / 2 - 0.12, nx)
    ys = (-W / 2 + 0.12, W / 2 - 0.12)
    rs, rb, rj = 0.085, 0.07, 0.04
    tsl = 0.03  # slat thickness
    zj = H - tsl - rj
    zb = zj - rj - rb
    for x in xs:
        for y in ys:
            m.add(sw.BELIAN, *_rod((x, y, 0.0), (x, y, zb + rb * 0.3), rs * (1 + rng.uniform(-0.06, 0.06)), 14),
                  piece="stilts")
            _lash_cross(m, (x, y - rb + 0.015, zb), Z, X, rs, rb, 0.007, 2)
    for y in ys:
        m.add(sw.BELIAN, *_rod((-L / 2 + 0.02, y - rs - rb + 0.03, zb), (L / 2 - 0.02, y - rs - rb + 0.03, zb), rb, 12),
              piece="bearers")
    for x in np.linspace(-L / 2 + 0.06, L / 2 - 0.06, max(2, int(L / 0.4)) + 1):
        _bamboo(m, (x, -W / 2 + 0.02, zj), (x, W / 2 - 0.02, zj), rj, 0.35, piece="joists", nodes="joists", rng=rng)
        for y in ys:
            _lash_cross(m, (x, y - rs - rb + 0.03, zj - rb), Y, X, rj, rb, 0.005, 1)
    # split-bamboo slats along x, edge to edge from -W/2 to W/2 with small gaps
    ns = max(2, int(W / 0.075))
    wsl = (W - 0.012 * (ns - 1)) / ns
    for i in range(ns):
        y = -W / 2 + wsl / 2 + i * (wsl + 0.012)
        sec = [(-0.5, 0.0), (0.5, 0.0), (0.45, 0.6), (0.25, 0.95), (0.0, 1.0), (-0.25, 0.95), (-0.45, 0.6)]
        S = [[(x, y + a * wsl, H - tsl + b * tsl) for a, b in sec] for x in (-L / 2, L / 2)]
        m.add(sw.BAMBOO, *_loft(S), piece="floor slats")
    # the sieve mat in a low rim of boards
    mx, my = 0.36 * L, 0.36 * W
    _woven_mat(m, -mx, -my, mx, my, H, 0.055, piece="sieve mat")
    gap = CHUTE_R + CHUTE_T + 0.03  # the outlet notch in the +x rim, where the spout leads out
    for s in (-1, 1):
        m.add(sw.BELIAN, *_cbeam((-mx - 0.04, s * (my + 0.02), H + 0.05), (mx + 0.04, s * (my + 0.02), H + 0.05),
                                 0.03, 0.1, Z), piece="mat rim")
        m.add(sw.BELIAN, *_cbeam((mx + 0.02, s * gap, H + 0.05), (mx + 0.02, s * my, H + 0.05), 0.03, 0.1, Z),
              piece="mat rim")
    m.add(sw.BELIAN, *_cbeam((-(mx + 0.02), -my, H + 0.05), (-(mx + 0.02), my, H + 0.05), 0.03, 0.1, Z),
          piece="mat rim")
    _lumps(m, (0.0, 0.0, 0.0), 0.25 * min(L, W), 0.08, 10, rng, z0=H + 0.012)
    # the outlet: a notch in the mat rim on the +x side, a wide split bamboo spout lying on the slats from it to
    # the platform's edge; then the chute: two split bamboos side by side sloping down to the settling trough,
    # their node ridges every 40 cm, resting on lashed cross bars of crossed trestles
    x0, z0, sl, _, _ = _chute_line(v)
    R, t = CHUTE_R, CHUTE_T
    e_len = np.array([math.cos(sl), 0.0, -math.sin(sl)])
    e_up = np.array([math.sin(sl), 0.0, math.cos(sl)])
    a0, a1 = math.radians(190), math.radians(350)
    ws = 2 * (R + t) + 0.012
    Rs = ws / 2 + 0.01  # the spout is one wide bamboo split open
    _arc_board(m, (mx - 0.06, 0.0, H + Rs + t), X, Y, Z, Rs, a0, a1, t, x0 + 0.06 - (mx - 0.06), sw.BAMBOO,
               "mat spout", 13)
    for yk in (-(R + t + 0.006), R + t + 0.006):
        c = np.array([x0, yk, z0])
        _arc_board(m, c, e_len, Y, e_up, R, a0, a1, t, C, sw.BAMBOO, "chute", 11)
        for d in np.arange(0.2, C - 0.1, 0.4):
            _arc_board(m, c + (d - 0.01) * e_len, e_len, Y, e_up, R + t, a0 + 0.05, a1 - 0.05, 0.004, 0.02, sw.BAMBOO,
                       "chute", 11, 1.0)
    for xt in chute_trestles(v):
        zl = z0 - (xt + (R + t) * math.sin(sl) - x0) * math.tan(sl) - (R + t) * math.cos(sl)  # chute's underside
        rbar, rl = 0.025, 0.03
        zb = zl - rbar - 0.002
        zt = zb + 0.15
        a, half = 0.4, 0.2
        b = (half + a) * zt / zb - a
        for sgn in (-1, 1):
            m.add(sw.BELIAN, *_rod((xt, sgn * a, 0.0), (xt, -sgn * b, zt), rl, 10), piece="chute trestle")
        m.add(sw.BELIAN, *_rod((xt, -half - 0.06, zb), (xt, half + 0.06, zb), rbar, 10, seg=0.1), piece="chute trestle")
        zx = a * zt / (a + b)  # where the legs cross
        lu, lv = _unit((0.0, -(a + b), zt)), _unit((0.0, a + b, zt))
        _lash_cross(m, (xt + 0.0, 0.0, zx), X + 0.001 * Y, lu, rl, rl, 0.006, 2, 1)
        for sgn in (-1, 1):
            _lash_cross(m, (xt, sgn * half, zb), Y, lv if sgn > 0 else lu, rbar, rl, 0.005, 1)
    # the settling trough under the chute's end: a dug-out log shell with end boards, on legs if it is high
    end = np.array([x0, 0.0, z0]) + C * e_len
    R = 0.26
    tl = 2.2
    zc = end[2] - (CHUTE_R + CHUTE_T) - 0.05
    cx = end[0] + 0.12
    _arc_board(m, (cx, -tl / 2, zc), Y, X, Z, R, math.radians(185), math.radians(355), 0.035, tl, sw.BELIAN,
               "settling trough", 11)
    for s in (-1, 1):
        half = ds.circle(0, 0, R + 0.03, 24).intersection(box(-1, -1, 1, 0))
        VF = ds.front_profile(half, -0.02, 0.02)
        V, F = VF
        V = V + (cx, s * (tl / 2 - 0.02), zc)
        m.add(sw.BELIAN, V, F, piece="settling trough")
    if zc - R > 0.12:
        for s in (-1, 1):
            for yy in (-tl / 2 + 0.3, tl / 2 - 0.3):
                m.add(sw.BELIAN, *_rod((cx + s * (R * 0.7), yy, 0.0), (cx + s * (R * 0.7), yy, zc - R * 0.6), 0.04, 10),
                      piece="trough stand")
            m.add(sw.BELIAN, *_cbeam((cx - R - 0.05, s * (tl / 2 - 0.3), zc - R * 0.85),
                                     (cx + R + 0.05, s * (tl / 2 - 0.3), zc - R * 0.85),
                                     0.08, 0.08, Z), piece="trough stand")
    # starch settling in the trough
    S = []
    for q in np.linspace(math.radians(200), math.radians(340), 7):
        e = math.cos(q) * X + math.sin(q) * Z
        S.append(np.array([cx, -tl / 2 + 0.03, zc]) + (R - 0.002) * e)
    S = np.array(S)
    S[:, 2] = np.minimum(S[:, 2], zc - R * 0.55)
    sec = np.vstack([S, S[:1]])[:-1]
    m.add(SAGO_PITH, *_loft([sec, sec + (0, tl - 0.06, 0)]), piece="starch")
    # the ladder up at the -x end
    A = math.radians(68)
    base_x = -L / 2 - H / math.tan(A)
    for s in (-1, 1):
        _bamboo(m, (base_x, s * 0.2, 0.0), (-L / 2 + 0.02, s * 0.2, H + 0.4), 0.035, 0.4, piece="ladder",
                nodes="ladder", rng=rng)
    n = _odd(H / 0.3)
    dvec = _unit((-L / 2 + 0.02 - base_x, 0.0, H + 0.4))
    for i in range(n):
        f = (i + 1) / (n + 1) * H / (H + 0.4)
        c = np.array([base_x, 0.0, 0.0]) + f * np.array([-L / 2 + 0.02 - base_x, 0.0, H + 0.4])
        m.add(sw.BAMBOO, *_rod(c + (0, -0.26, 0), c + (0, 0.26, 0), 0.02, 10),
              piece="ladder")
        for s in (-1, 1):
            _lash_cross(m, c + (0, s * 0.2, 0), dvec, Y, 0.035, 0.02, 0.005, 1)
    # the bucket hoist: a post at the back corner with a pivoted sweep, rope and bucket
    px, py = -L / 2 + 0.12, W / 2 + 0.15
    m.add(sw.BELIAN, *_rod((px, py, 0.0), (px, py, H + 2.2), 0.07, 14), piece="hoist post")
    m.add(sw.BELIAN, *_rod((px - 0.09, py, H + 2.05), (px + 0.09, py, H + 2.05), 0.02, 8), piece="hoist post")
    arm0 = np.array([px - 1.1, py, H + 1.6])
    arm1 = np.array([px + 1.9, py, H + 2.6])
    m.add(sw.BELIAN, *_rod(arm0, arm1, 0.045, 12), piece="hoist post")
    m.add(sw.GRANITE, *ds._ellipsoid(*(arm0 + (0.05, 0, -0.08)), 0.16, 0.14, 0.12, 10, 6), piece="hoist weight")
    _wrap(m, arm0 + 0.15 * _unit(arm1 - arm0), arm1 - arm0, 0.045, 3, 0.008, 12)
    rope_top = arm1 - 0.08 * _unit(arm1 - arm0)
    bz = H + 0.55
    m.add(sw.RATTAN, *_rod(rope_top, (rope_top[0], py, bz + 0.34), 0.008, 6), piece="hoist rope")
    prof = [(0.0, 0.0), (0.15, 0.0), (0.18, 0.3), (0.165, 0.3), (0.135, 0.015), (0.0, 0.015)]
    m.add(sw.TIMBER_LIGHT, *ds._moved(sw.lathe(prof, 20), rope_top[0], py, bz), piece="bucket")
    for z in (0.07, 0.24):
        m.add(sw.RATTAN, *_ring((rope_top[0], py, bz + z), Z, 0.15 + 0.03 * z / 0.3 + 0.006, 0.007, 20, 4),
              piece="bucket hoops")
    pts = [(rope_top[0] + 0.17 * math.cos(q), py, bz + 0.3 + 0.12 * math.sin(q)) for q in np.linspace(0, math.pi, 9)]
    m.add(sw.RATTAN, *_pipe(pts, 0.007, 6, ref=Y), piece="bucket hoops")


# =========================================================================== the riverside sago mill shed
# Ref: Melanau sago "Rumah Belanga" / sapan units at Kampung Tabo and Tellian stand on stilts at the river edge;
# logs are floated in and hauled up a log ramp, rasped (by hand or a motor rasper), trodden and settled in troughs
# (Naim et al.; Borneo Post 2016; Sarawak Museum). Open sides, atap gable roof on round posts.
def _sago_mill_shed(m, v):
    L, W, F, Rm = v["length"], v["width"], v["floor"], v["ramp"]
    rng = np.random.default_rng(809)
    over = 0.6
    bl = L - 2 * over  # the floor's length
    # stilts on a 2.5 m grid
    nx = max(2, int(round(bl / 2.5)) + 1)
    ny = max(2, int(round(W / 2.5)) + 1)
    xs = np.linspace(-bl / 2 + 0.12, bl / 2 - 0.12, nx)
    ys = np.linspace(-W / 2 + 0.12, W / 2 - 0.12, ny)
    rb, rj, tp = 0.09, 0.04, 0.03
    zj = F - tp - rj
    zb = zj - rj - rb
    for x in xs:
        for y in ys:
            m.add(sw.BELIAN, *_rod((x, y, 0.0), (x, y, zb - rb * 0.5), 0.1 * (1 + rng.uniform(-0.06, 0.06)), 14),
                  piece="stilts")
            m.add(sw.BELIAN, *ds.block(x - 0.16, y - 0.16, 0.0, x + 0.16, y + 0.16, 0.05), piece="sole pads")
    for y in ys:
        m.add(sw.BELIAN, *_rod((-bl / 2, y, zb), (bl / 2, y, zb), rb, 12, seg=1.0), piece="bearers")
    jx = np.linspace(-bl / 2 + 0.05, bl / 2 - 0.05, max(2, int(bl / 0.6)) + 1)
    for x in jx:
        m.add(sw.BARK, *_rod((x, -W / 2, zj), (x, W / 2, zj), rj, 10), piece="joists")
        for y in ys:
            _lash_cross(m, (x, y, zb + rj), Y, X, rj, rb, 0.006, 1)
    # floor planks along x, top at the floor height
    widths = _plank_widths(W, 0.22, 8091)
    a = -W / 2
    for wd in widths:
        x0, x1 = -bl / 2 + rng.uniform(0, 0.01), bl / 2 - rng.uniform(0, 0.01)
        m.add(sw.TIMBER_LIGHT, *_cbeam((x0, a + wd / 2, F - tp / 2), (x1, a + wd / 2, F - tp / 2), wd, tp, Z, 0.004,
                                       seg=2.0), piece="floor planks")
        a += wd + 0.006
    # roof posts on the outer lines up to the wall plates, tie beams, king posts
    ze = F + 2.5
    for x in xs:
        for y in (ys[0], ys[-1]):
            m.add(sw.BELIAN, *_cbeam((x, y, F), (x, y, ze - 0.14), 0.14, 0.14, Y), piece="roof posts")
        m.add(sw.BELIAN, *_cbeam((x, ys[0] - 0.1, ze - 0.2), (x, ys[-1] + 0.1, ze - 0.2), 0.1, 0.14, Z, seg=0.6),
              piece="tie beams")
    for y in (ys[0], ys[-1]):
        m.add(sw.BELIAN, *_cbeam((-bl / 2 - 0.2, y, ze - 0.07), (bl / 2 + 0.2, y, ze - 0.07), 0.14, 0.14, Z, seg=0.6),
              piece="wall plates")
    pitch = 35.0
    tp_ = math.tan(math.radians(pitch))
    half = W / 2 + over
    z_ridge = ze + (abs(ys[0])) * tp_
    for x in (xs[0], xs[-1]):
        m.add(sw.BELIAN, *_cbeam((x, 0.0, ze - 0.13), (x, 0.0, z_ridge - 0.12), 0.12, 0.12, Y), piece="king posts")
    _gable_roof(m, -L / 2, L / 2, 0.0, half, z_ridge, pitch, rng, rafter_step=0.6, purlin_step=0.38, expose=0.3,
                jag=0.12, lash=True, rafter_seg=1.0)
    # a low rail on the open sides (not where the ramp comes up)
    xr = -bl / 4
    for y in (ys[-1],):
        m.add(sw.BELIAN, *_rod((-bl / 2 + 0.1, y - 0.12, F + 0.75), (bl / 2 - 0.1, y - 0.12, F + 0.75), 0.04, 10,
                               seg=1.0), piece="side rail")
    for x in np.linspace(-bl / 2 + 0.12, bl / 2 - 0.12, max(2, int(bl / 1.2)) + 1):
        m.add(sw.BELIAN, *_rod((x, ys[-1] - 0.12, F), (x, ys[-1] - 0.12, F + 0.79), 0.035, 8), piece="side rail")
    # the log ramp: round runner logs from the water up to the floor edge, cross skids lashed on
    y_top, y_bot = -W / 2, -W / 2 - Rm
    rr = 0.1
    z_top = F - tp - rr
    for s in (-1, 1):
        m.add(sw.BARK, *_rod((xr + s * 0.45, y_top, z_top), (xr + s * 0.45, y_bot, rr), rr, 14), piece="log ramp")
    nk = max(3, int(Rm / 0.55))
    for i in range(nk):
        f = (i + 0.5) / nk
        p = np.array([xr, y_top + f * (y_bot - y_top), z_top + f * (rr - z_top)]) + (0, 0, rr + 0.05)
        m.add(sw.BARK, *_rod(p - (0.6, 0, 0), p + (0.6, 0, 0), 0.05, 10), piece="log ramp")
        for s in (-1, 1):
            slope = _unit(np.array([0, y_bot - y_top, rr - z_top]))
            _lash_cross(m, p + (s * 0.45, 0, -0.1), X, slope, 0.05, rr, 0.006, 1)
    # a sago log being hauled up
    _sago_log(m, (xr, y_top - 0.55 * Rm, z_top + 0.55 * (rr - z_top) + 2 * rr + 0.32), 1.0, 0.22, math.pi / 2, rng,
              piece="logs", pith="log pith")
    # the jetty: planks on posts reaching out over the water beside the ramp
    jl = min(3.0, 0.75 * Rm)
    jw = 1.2
    jx0, jx1 = bl / 2 - 2.6, bl / 2 - 2.6 + jw
    jz = max(0.45, min(F, 1.0))
    for x in (jx0 + 0.08, jx1 - 0.08):
        for y in np.linspace(-W / 2 - 0.1, -W / 2 - jl + 0.1, max(2, int(jl / 1.2)) + 1):
            m.add(sw.BELIAN, *_rod((x, y, 0.0), (x, y, jz - 0.04), 0.06, 10), piece="jetty")
        m.add(sw.BELIAN, *_cbeam((x, -W / 2, jz - 0.08), (x, -W / 2 - jl, jz - 0.08), 0.08, 0.08, Z), piece="jetty")
    for i, y in enumerate(np.arange(-W / 2 - 0.1, -W / 2 - jl, -0.21)):
        m.add(sw.TIMBER_LIGHT, *_cbeam((jx0 - 0.05, y, jz - 0.02),
                                       (jx1 + 0.05 + rng.uniform(-0.03, 0.03), y, jz - 0.02),
                                       0.19, 0.03, Z, 0.004), piece="jetty planks")
    if F - jz > 0.2:  # steps up to the floor
        ns = int((F - jz) / 0.25) + 1
        for k in range(1, ns):
            z = jz + k * (F - jz) / ns
            m.add(sw.TIMBER_LIGHT, *_cbeam((jx0, -W / 2 - 0.15 - (ns - k) * 0.22 + 0.22, z - 0.02),
                                           (jx1, -W / 2 - 0.15 - (ns - k) * 0.22 + 0.22, z - 0.02), 0.22, 0.03, Y),
                  piece="jetty planks")
    # inside: the rasping bench (a trestle with a log and its marut)
    bx = -bl / 2 + 1.6
    for s in (-1, 1):
        for t in (-1, 1):
            m.add(sw.BELIAN, *_rod((bx + s * 0.6, t * 0.3, F), (bx + s * 0.6, t * 0.3, F + 0.55), 0.04, 10),
                  piece="rasping bench")
    m.add(sw.BELIAN, *_cbeam((bx - 0.75, 0, F + 0.58), (bx + 0.75, 0, F + 0.58), 0.7, 0.06, Z), piece="rasping bench")
    _sago_log(m, (bx, 0.0, F + 0.61 + 0.21), 1.1, 0.21, 0.0, rng, scars=True, piece="logs", pith="log pith")
    _rasp_board(m, (bx + 0.05, 0.42, F + 0.64), 0.8, 0.13, 8, yaw=0.05, board="rasping bench", spikes="rasp spikes")
    # the trampling platform: a raised slatted box with a mat
    tx = 0.0 if bl > 6 else bl / 4
    th = 0.7
    for s in (-1, 1):
        for t in (-1, 1):
            m.add(sw.BELIAN, *_rod((tx + s * 0.8, 0.9 + t * 0.6, F), (tx + s * 0.8, 0.9 + t * 0.6, F + th), 0.05, 10),
                  piece="trampling platform")
    for j in range(14):
        y = 0.3 + j * 1.2 / 13
        m.add(sw.BAMBOO, *_rod((tx - 0.9, y, F + th + 0.02), (tx + 0.9, y, F + th + 0.02), 0.035, 10),
              piece="trampling slats")
    _woven_mat(m, tx - 0.7, 0.35, tx + 0.7, 1.45, F + th + 0.05, 0.06, piece="trampling mat")
    for s in (-1, 1):
        m.add(sw.BELIAN, *_cbeam((tx - 0.9, 0.9 + s * 0.6, F + th + 0.1), (tx + 0.9, 0.9 + s * 0.6, F + th + 0.1),
                                 0.04, 0.15, Z), piece="trampling platform")
    # settling troughs: dug-out shells side by side along the back, white starch in them
    for k in range(2 if W < 6 else 3):
        yy = W / 2 - 0.55 - k * 0.65
        x0 = -bl / 2 + 0.4 if bl > 6 else 0.0
        tl = min(3.0, bl * 0.4)
        _arc_board(m, (x0, yy, F + 0.3), X, Y, Z, 0.25, math.radians(190), math.radians(350), 0.03, tl, sw.BELIAN,
                   "settling troughs", 11)
        for e in (0.0, tl):
            half = ds.circle(0, 0, 0.28, 20).intersection(box(-1, -1, 1, 0))
            V, F_ = ds.side_profile(half, -0.02, 0.02)
            m.add(sw.BELIAN, V + (x0 + e, yy, F + 0.3), F_, piece="settling troughs")
        sec = []
        for q in np.linspace(math.radians(200), math.radians(340), 7):
            sec.append((x0 + 0.03, yy + 0.249 * math.cos(q), F + 0.3 + min(0.249 * math.sin(q), -0.14)))
        sec = np.array(sec)
        m.add(SAGO_PITH, *_loft([sec, sec + (tl - 0.06, 0, 0)]), piece="starch")
        for e in (0.3, tl - 0.3):  # chocks under the shell
            m.add(sw.BELIAN, *ds.block(x0 + e - 0.05, yy - 0.2, F, x0 + e + 0.05, yy + 0.2, F + 0.06),
                  piece="settling troughs")
    # the motor rasper: an engine and a drum in a box on a skid
    mx = bl / 2 - 1.2
    m.add(sw.BELIAN, *_cbeam((mx - 0.7, -0.5, F + 0.06),
                             (mx + 0.7, -0.5, F + 0.06), 0.12, 0.12, Z), piece="rasper skids")
    m.add(sw.BELIAN, *_cbeam((mx - 0.7, 0.3, F + 0.06), (mx + 0.7, 0.3, F + 0.06), 0.12, 0.12, Z), piece="rasper skids")
    m.add(sw.CAST_IRON, *ds.block(mx - 0.6, -0.6, F + 0.12, mx - 0.05, 0.4, F + 0.75), piece="motor rasper")
    m.add(sw.CAST_IRON, *ds.block(mx + 0.05, -0.45, F + 0.12, mx + 0.6, 0.25, F + 0.55), piece="motor rasper")
    m.add(sw.CAST_IRON, *_rod((mx - 0.35, -0.65, F + 0.48), (mx - 0.35, 0.45, F + 0.48), 0.2, 20), piece="motor rasper")
    for s in (-0.66, 0.46):
        m.add(sw.CAST_IRON, *_rod((mx - 0.35, s, F + 0.48),
                                  (mx - 0.35, s + 0.04, F + 0.48), 0.05, 12), piece="motor rasper")
    m.add(sw.CAST_IRON, *_rod((mx + 0.6, -0.1, F + 0.35), (mx + 0.68, -0.1, F + 0.35), 0.12, 20), piece="motor rasper")
    m.add(sw.CAST_IRON, *ds.block(mx - 0.55, -0.62, F + 0.75, mx - 0.15, -0.3, F + 0.95), piece="motor rasper")
    for k in range(6):
        m.add(sw.CAST_IRON, *ds.block(mx + 0.1 + k * 0.08, -0.44, F + 0.55, mx + 0.13 + k * 0.08, 0.24, F + 0.6),
              piece="motor rasper")


# =========================================================================== the Melanau tall house
def _tall_heights(v):
    """(wall height, eave height, ridge's top of the rafters) of the tall house at sizes *v*."""
    floors = int(round(v["floors"]))
    hw = 2.6 + 2.2 * (floors - 1)
    ze = v["stilts"] + hw
    return hw, ze, ze + v["depth"] / 2 * math.tan(math.radians(v["pitch"]))


def tall_grid(v) -> tuple:
    """(stilts along x, stilts along y) under the tall house at sizes *v*: about 3.3 m apart along it, 3 m across."""
    bl = v["length"] - 1.6
    return max(2, round(bl / 3.3) + 1), max(2, round(v["depth"] / 3.0) + 1)


DOOR_HALF = 0.45  # half the doorway's clear width (it is 0.9 m wide, 1.9 m high, over the ladder at x = 0)


def tall_windows(v) -> tuple:
    """(front, back): the tall house's windows (x0, x1, z0, z1) in world x, one in each bay of every floor on the
    front (every other bay on the upper floors and lofts), every other bay on the back; none in the doorway."""
    S, floors = v["stilts"], int(round(v["floors"]))
    bays = np.linspace(-(v["length"] - 1.6) / 2, (v["length"] - 1.6) / 2, tall_grid(v)[0])
    levels = [S] + [S + 2.6 + 2.2 * k for k in range(floors - 1)]
    front, back = [], []
    for k, z0 in enumerate(levels):
        for i, (a, b) in enumerate(zip(bays[:-1], bays[1:])):
            c = (a + b) / 2
            w = (c - 0.32, c + 0.32, z0 + 0.85, z0 + 1.6)
            if i % 2 == 0:
                back.append(w)
            if k and i % 2:
                continue  # the upper rooms and lofts have fewer windows
            if k == 0 and abs(c) < DOOR_HALF + 0.32 + 0.25:
                continue  # the doorway is here
            front.append(w)
    return front, back


def _door(m, yf: float, S: float):
    """The tall house's doorway in the front wall (its outside face at y = yf, facing -y) at x = 0: a belian
    frame, a raised threshold, a ledged and braced plank door standing ajar into the house, a wooden latch."""
    h, wj = 1.92, 0.1
    xi = DOOR_HALF
    zh = S + h + 0.21  # the head's middle
    for s in (-1, 1):  # jambs, half in the wall's boards
        xj = s * (xi + wj / 2)
        m.add(sw.BELIAN, *_cbeam((xj, yf - 0.03, S), (xj, yf - 0.03, zh + 0.06), wj, 0.14, Y), piece="door frame")
    m.add(sw.BELIAN, *_cbeam((-xi - 0.17, yf - 0.03, zh), (xi + 0.17, yf - 0.03, zh), 0.16, 0.12, Z),
          piece="door frame")  # the head, its ends run past the jambs
    for s in (-1, 1):  # pegs through the head into the jambs
        xj = s * (xi + wj / 2)
        m.add(sw.BELIAN, *_rod((xj, yf - 0.11, zh), (xj, yf + 0.03, zh), 0.013, 8), piece="door frame")
    # the raised threshold you step over (it keeps the rain blown across the gallery out of the room)
    m.add(sw.BELIAN, *_cbeam((-xi - 0.18, yf - 0.03, S + 0.075), (xi + 0.18, yf - 0.03, S + 0.075), 0.18, 0.15, Z),
          piece="threshold")
    # the leaf: four planks, two ledges and a brace on its inside, hung on the left jamb and swung in 65 degrees
    a = math.radians(65)
    u = np.array([math.cos(a), math.sin(a), 0.0])
    n = np.array([-math.sin(a), math.cos(a), 0.0])
    hinge = np.array([-xi + 0.01, yf + 0.03, 0.0])
    lw, z0, z1 = 2 * xi - 0.02, S + 0.16, S + h + 0.13
    k = 4
    pw = (lw - 0.006 * (k - 1)) / k
    for i in range(k):
        c = hinge + (i * (pw + 0.006) + pw / 2) * u
        m.add(sw.TIMBER_LIGHT, *_cbeam(c + z0 * Z, c + z1 * Z, pw, 0.03, n, 0.004), piece="door")
    for z in (z0 + 0.3, z1 - 0.3):
        p = hinge + 0.04 * u + 0.027 * n + z * Z
        q = hinge + (lw - 0.04) * u + 0.027 * n + z * Z
        m.add(sw.TIMBER_LIGHT, *_cbeam(p, q, 0.12, 0.025, n, 0.004), piece="door")
    p = hinge + 0.1 * u + 0.027 * n + (z0 + 0.36) * Z
    q = hinge + (lw - 0.1) * u + 0.027 * n + (z1 - 0.36) * Z
    m.add(sw.TIMBER_LIGHT, *_cbeam(p, q, 0.1, 0.025, n, 0.004), piece="door")
    for z in (z0 + 0.3, z1 - 0.3):  # wooden pegs through the ledges
        for f in (0.15, 0.5, 0.85):
            c = hinge + f * lw * u + z * Z
            m.add(sw.BELIAN, *_rod(c - 0.02 * n, c + 0.045 * n, 0.009, 6), piece="door pegs")
    c = hinge + (lw - 0.08) * u + (S + 1.05) * Z  # a belian turn-latch on the outside face
    m.add(sw.BELIAN, *_cbeam(c - 0.07 * Z - 0.025 * n, c + 0.07 * Z - 0.025 * n, 0.04, 0.02, n, 0.0), piece="door pegs")


def _boards_across(m, length: float, y0: float, y1: float, z: float, seed: int, piece: str, pw: float = 0.3):
    """A floor of boards about 0.3 m wide laid across from y0 to y1, side by side over *length* along x, their
    undersides at z."""
    a = -length / 2
    for wd in _plank_widths(length, pw, seed):
        m.add(sw.TIMBER_LIGHT, *_cbeam((a + wd / 2, y0, z + 0.015), (a + wd / 2, y1, z + 0.015), wd, 0.03, Z, 0.0),
              piece=piece)
        a += wd + 0.006


# Ref: Melanau tall house (rumah tinggi): up to 40 ft (12 m) above the ground on belian stilts for defence and
# soft soil; nibong-strip floors laid crisscross; walls of sago trunk sliced into planks; roof of sago leaves; a
# few levels with bedrooms; up to 50 families; the SCV replica stands on 49 belian stilts tied with rattan (Gapor
# et al.; Kajomag; The Star 2005); odd-numbered ladder rungs for luck.
def _tall_house(m, v):
    L, D, S, floors, pitch = v["length"], v["depth"], v["stilts"], int(round(v["floors"])), v["pitch"]
    rng = np.random.default_rng(812)
    over = 0.8
    bl = L - 2 * over
    hw, ze, zr = _tall_heights(v)
    g = 2.6  # the front gallery's depth
    yf = -D / 2 + g
    # the stilt frame (its joists 44 mm under the floor's top)
    grid = tall_grid(v)
    t = 1 if S < 9 else 2
    _stilts(m, bl, D, S - 0.046, None, t, rng, grid=grid, rp=0.16, pegs=False, lash=False, every=3,
            seg=12, names={"posts": "stilts", "joists": "floor joists"}, outer=True, pad_c=0.0)
    # the living floor: on the open gallery two crossing layers of split nibong strips (the rooms' floors, out
    # of sight behind the walls, are wide boards)
    _lattice(m, (-bl / 2, -D / 2, bl / 2, yf + 0.05), S - 0.046, 0.15, 0.025, 45, 0.022, rng, piece="nibong floor")
    _boards_across(m, bl - 0.4, yf + 0.05, D / 2 - 0.05, S - 0.035, 8120, "room floor", 0.5)
    cut = THATCH_PIECE
    for s in (-1, 1):
        m.add(sw.BELIAN, *_cbeam((-bl / 2, s * (D / 2 - 0.05), S + 0.02), (bl / 2, s * (D / 2 - 0.05), S + 0.02),
                                 0.1, 0.06, Z), piece="floor battens")
    # sago-plank walls round the rooms, windows along the front and the back, floor plates outside each level
    levels = [S] + [S + 2.6 + 2.2 * k for k in range(floors - 1)]
    front_win, back_win = tall_windows(v)
    wid = 0.4
    xo, yo = bl / 2 + 0.05, 0.05  # the boards' outer faces stand about 5 cm out from the frame

    def wall(x0, x1, origin, angle, windows=(), top=None, z0=S + 0.02):
        place = _placer(origin, angle)
        _sago_wall(m, x0, x1, z0, top if top is not None else ze - 0.02, wid, True, rng, windows=windows,
                   place=place, names=("sago planks", "battens", "wall pegs"), k=3, plain=True)
    # front wall (its outside faces -y), with the doorway, and back wall (faces +y); both run out to the end
    # walls' outer faces so the corners close
    door = (-DOOR_HALF - 0.05, DOOR_HALF + 0.05, S - 0.1, S + 2.07)
    wall(-xo, xo, (0.0, yf + 0.17, 0.0), 0.0, windows=list(front_win) + [door])
    wall(-xo, xo, (0.0, D / 2 - 0.17, 0.0), math.pi, windows=[(-w[1], -w[0], w[2], w[3]) for w in back_win])
    # end walls (their outsides face -x and +x, their backs on the frame's ends) from the front wall's outer face
    # to the back wall's, up to the eaves; the gables above them, from a plate over the seam up under the roof
    pr = math.tan(math.radians(pitch))
    for sgn, ang in ((-1, -math.pi / 2), (1, math.pi / 2)):
        xw = sgn * (bl / 2 - 0.17)
        # in the wall's own axes x runs along it: for -x end, x_local = -y_world; for +x end, x_local = y_world
        lo_, hi_ = (yf - yo, D / 2 + yo) if sgn > 0 else (-(D / 2 + yo), -(yf - yo))
        wall(lo_, hi_, (xw, 0.0, 0.0), ang)
        wall(-D / 2 - yo, D / 2 + yo, (xw, 0.0, 0.0), ang, top=lambda u: zr - 0.1 - abs(u) * pr, z0=ze - 0.02)
        m.add(sw.BELIAN, *_cbeam((sgn * (bl / 2 + 0.09), -D / 2 + 0.05, ze - 0.02), (sgn * (bl / 2 + 0.09), D / 2 + 0.1,
                                                                                   ze - 0.02),
                                 0.08, 0.16, Z, seg=cut), piece="wall plates")
        xc = sgn * (bl / 2 + 0.03)
        for y in (yf - 0.025, D / 2 + 0.025):  # belian corner posts over the boards' meeting
            m.add(sw.BELIAN, *_cbeam((xc, y, S), (xc, y, ze + 0.06), 0.16, 0.16, Y), piece="corner posts")
    for z in levels[1:] + [ze - 0.12]:
        m.add(sw.BELIAN, *_cbeam((-bl / 2, yf - 0.1, z), (bl / 2, yf - 0.1, z), 0.1, 0.16, Z, seg=3.0),
              piece="floor plates")
        m.add(sw.BELIAN, *_cbeam((-bl / 2, D / 2 + 0.1, z), (bl / 2, D / 2 + 0.1, z), 0.1, 0.16, Z, seg=3.0),
              piece="floor plates")
    for k, z in enumerate(levels[1:]):  # upper floors and lofts inside
        _boards_across(m, bl - 0.6, yf + 0.2, D / 2 - 0.2, z - 0.035, 8121 + k, "upper floors", 0.8)
    _door(m, yf - 0.0, S)
    # windows: belian frames on the boards' face, top-hung shutters propped open
    for side, wins in ((-1, front_win), (1, back_win)):
        ys = yf if side < 0 else D / 2
        yo_ = ys + side * 0.08
        for wx0, wx1, wz0, wz1 in wins:
            for a, b in (((wx0, wz0), (wx1, wz0)), ((wx0, wz1), (wx1, wz1))):
                m.add(sw.BELIAN, *_cbeam((a[0] - 0.06, yo_, a[1]), (b[0] + 0.06, yo_, b[1]), 0.06, 0.06, Y, 0.0),
                      piece="window frames")
            for x in (wx0, wx1):
                m.add(sw.BELIAN, *_cbeam((x, yo_, wz0), (x, yo_, wz1), 0.06, 0.06, Y, 0.0), piece="window frames")
            q = math.radians(50)
            hinge = np.array([0.0, yo_ + side * 0.03, wz1])
            dv = np.array([0.0, side * math.sin(q), -math.cos(q)])
            hs = wz1 - wz0 + 0.04
            for i in range(3):
                x0 = wx0 - 0.02 + i * (wx1 - wx0 + 0.04) / 3
                x1 = x0 + (wx1 - wx0 + 0.04) / 3 - 0.006
                c = hinge + ((x0 + x1) / 2) * X
                m.add(sw.TIMBER_LIGHT, *_cbeam(c, c + hs * dv, x1 - x0, 0.022, np.cross(X, dv), 0.0),
                      piece="window shutters")
            m.add(sw.BELIAN, *_cbeam(hinge + (wx0 - 0.02) * X + 0.3 * hs * dv,
                                     hinge + (wx1 + 0.02) * X + 0.3 * hs * dv,
                                     0.04, 0.03, np.cross(X, dv), 0.0), piece="shutter props")
            m.add(sw.BELIAN, *_rod((wx1 - 0.08, yo_, wz0 + 0.02), hinge + (wx1 - 0.08) * X + hs * dv * 0.95, 0.012, 6),
                  piece="shutter props")
    # the open gallery in front: posts to the eave plate, a railing with nibong balusters
    ngp = grid[0]
    xl = 0.9  # the ladder's landing: a gap in the railing, a gallery post either side of it
    gxs = [x for x in np.linspace(-bl / 2 + 0.1, bl / 2 - 0.1, ngp) if abs(x) > xl + 0.3] + [-xl - 0.07, xl + 0.07]
    for x in gxs:
        m.add(sw.BELIAN, *_cbeam((x, -D / 2 + 0.12, S + 0.03), (x, -D / 2 + 0.12, ze - 0.1), 0.14, 0.14, Y),
              piece="gallery posts")
    m.add(sw.BELIAN, *_cbeam((-bl / 2, -D / 2 + 0.12, ze - 0.05), (bl / 2, -D / 2 + 0.12, ze - 0.05), 0.14, 0.14, Z,
                             seg=cut), piece="gallery posts")
    for z in (S + 0.95, S + 0.5):
        for a, b in ((-bl / 2 + 0.1, -xl), (xl, bl / 2 - 0.1)):
            m.add(sw.BELIAN, *_rod((a, -D / 2 + 0.22, z), (b, -D / 2 + 0.22, z), 0.035, 10), piece="gallery rail")
    for x in np.arange(-bl / 2 + 0.2, bl / 2 - 0.1, 0.45):
        if abs(x) > xl:
            m.add(sw.BARK, *_rod((x, -D / 2 + 0.22, S + 0.03), (x, -D / 2 + 0.22, S + 0.93), 0.018, 6),
                  piece="balusters")
    # the roof
    # the ragged lower edges of the thatch rows step every 50 cm, the thick eave's every 30 cm, however long the
    # house is (finer, or closer rows, would take the house's tile picture past its 3 s)
    jag = 0.5
    _gable_roof(m, -L / 2, L / 2, 0.0, D / 2 + over, zr + 0.06, pitch, rng, rafter_step=1.0 if L < 50 else 1.1,
                purlin_step=2.0, expose=0.7, jag=jag, lash=False, rr=0.05, rp=0.035,
                bind=6.0, pn=6, jag_eave=0.3, rafter_seg=4.5, eave=2, rn=8)
    # the tall entry ladder up to the gallery, and the hearth inside on the main floor
    _ladder(m, (0.0, -D / 2 - S / math.tan(math.radians(68)) + 0.02, 0.0), S, 68, 0.7, 0.36, rng, handrail=False,
            prefix="ladder ", rope=True, stones=True, light=True)
    hx, hy = bl / 4, (yf + D / 2) / 2
    m.add(sw.BELIAN, *ds.block(hx - 0.8, hy - 0.6, S, hx + 0.8, hy + 0.6, S + 0.12), piece="hearth tray")
    m.add(sw.TERRACOTTA, *ds.block(hx - 0.72, hy - 0.52, S + 0.12, hx + 0.72, hy + 0.52, S + 0.3), piece="hearth")
    for k in range(3):
        a = 2 * math.pi * k / 3
        m.add(sw.GRANITE, *ds._ellipsoid(hx + 0.18 * math.cos(a), hy + 0.18 * math.sin(a), S + 0.36, 0.09, 0.08, 0.08,
                                         10, 6), piece="hearth stones")
    for s in (-1, 1):  # the firewood rack hung above it
        m.add(sw.RATTAN, *_rod((hx + s * 0.6, hy, S + 1.9),
                               (hx + s * 0.6, hy, S + 2.58), 0.008, 6), piece="rack hangers")
    for k in range(7):
        y = hy - 0.45 + k * 0.15
        _bamboo(m, (hx - 0.75, y, S + 1.88), (hx + 0.75, y, S + 1.88), 0.02, 0.35, piece="drying rack",
                nodes="drying rack")


# =========================================================================== the designs
DESIGNS = (
    ds.Design("melanau_nibong_lattice_floor", KIND, "Crisscross nibong floor", "ground",
              "A Melanau tall-house floor of split nibong palm strips laid crisscross with small gaps (to watch "
              "below) on round nibong joists and belian bearers, its edges battened and lashed with rattan.",
              (_P("length", "Length", 6.0, 1.0, 20.0, 0.1), _P("width", "Width", 4.0, 1.0, 12.0, 0.1),
               _P("strip", "Strip width", 0.05, 0.03, 0.1, 0.005, "m", 3),
               _P("gap", "Gap", 0.015, 0.0, 0.04, 0.005, "m", 3), _P("angle", "Angle", 45, 0, 90, 5, "°", 0))),
    ds.Design("melanau_sago_bark_wall", KIND, "Sago-palm plank wall", "facade",
              "A Melanau wall of planks sliced from sago trunks, bark out, every board a little different, the "
              "joints covered by thin battens pegged to the rails between belian posts.",
              (_P("width", "Width", 4.0, 1.0, 12.0, 0.1), _P("height", "Height", 2.8, 1.5, 4.0, 0.1),
               _P("plank", "Plank width", 0.22, 0.12, 0.35, 0.01),
               _P("direction", "Direction (0 upright, 1 lying)", 0, 0, 1, 1, "", 0))),
    ds.Design("melanau_sago_log_raft", KIND, "Sago log raft", "ground",
              "Cut sago logs (tual) tied in chains with rattan and to bamboo cross poles, floated down the Mukah "
              "and Oya rivers to the mill; set it half into the water.",
              (_P("logs", "Logs", 30, 5, 120, 1, "", 0), _P("rows", "Rows", 5, 1, 12, 1, "", 0),
               _P("length", "Log length", 1.0, 0.6, 1.5, 0.05), _P("diameter", "Log diameter", 0.45, 0.3, 0.6, 0.01))),
    ds.Design("melanau_sago_mill_shed", KIND, "Sago mill shed", "ground",
              "A Melanau riverside sago mill (rumah belanga) on stilts under an atap roof, with its log ramp from "
              "the water, rasping bench, trampling platform, settling troughs, motor rasper and jetty.",
              (_P("length", "Length", 10.0, 5.0, 16.0, 0.5), _P("width", "Width", 5.5, 4.0, 8.0, 0.1),
               _P("floor", "Floor height", 1.5, 0.5, 3.0, 0.1), _P("ramp", "Ramp length", 6.0, 3.0, 10.0, 0.5))),
    ds.Design("melanau_sago_pearl_stove", KIND, "Sago roasting stove", "ground",
              "A Melanau clay stove (belanga) for roasting sago pearls: shallow iron woks set in a rounded clay "
              "body on bricks, a firing mouth under each, a chimney behind.",
              (_P("woks", "Woks", 2, 1, 3, 1, "", 0), _P("diameter", "Wok diameter", 1.0, 0.6, 1.4, 0.05),
               _P("length", "Stove length", 2.2, 1.2, 4.0, 0.1), _P("height", "Height", 0.8, 0.6, 1.0, 0.05))),
    ds.Design("melanau_sago_rasping_cradle", KIND, "Sago rasping cradle", "ground",
              "A split sago log (tual) lying in a cradle of crossed stakes lashed with rattan, its pith rasped with "
              "a marut (a board studded with rows of nails) onto a woven mat.",
              (_P("length", "Log length", 1.0, 0.6, 1.5, 0.05), _P("diameter", "Log diameter", 0.45, 0.3, 0.6, 0.01),
               _P("height", "Cradle height", 0.6, 0.3, 1.0, 0.05), _P("rows", "Spike rows", 8, 4, 16, 1, "", 0))),
    ds.Design("melanau_sago_trampling_platform", KIND, "Sago trampling platform", "ground",
              "A Melanau menyak platform on stilts where sago pith is trodden on a sieve mat, the starch water "
              "running down split-bamboo chutes to a settling trough, with its ladder and bucket hoist.",
              (_P("length", "Length", 3.0, 2.0, 5.0, 0.1), _P("width", "Width", 2.0, 1.5, 3.0, 0.1),
               _P("height", "Height", 1.8, 1.0, 3.0, 0.1), _P("chute", "Chute length", 2.0, 1.0, 4.0, 0.1))),
    ds.Design("melanau_stilt_frame", KIND, "Tall-house stilt frame", "ground",
              "The tall braced frame under a Melanau house: round belian stilts on sole pads tied by girts and "
              "X-braces in tiers, with bearers and joists on top for any house or platform.",
              (_P("length", "Length", 20.0, 4.0, 80.0, 0.5), _P("width", "Width", 10.0, 3.0, 16.0, 0.5),
               _P("height", "Height", 8.0, 2.0, 12.0, 0.1), _P("spacing", "Post spacing", 2.5, 1.5, 4.0, 0.1),
               _P("tiers", "Brace tiers", 2, 0, 4, 1, "", 0))),
    ds.Design("melanau_tall_house", KIND, "Melanau tall house", "ground",
              "A whole Melanau tall house (rumah tinggi) high on belian stilts: crisscross nibong floors, sago-plank "
              "walls with shuttered windows, a front gallery, a steep sago-thatch gable roof and a tall ladder.",
              (_P("length", "Length", 40.0, 15.0, 80.0, 1.0), _P("depth", "Depth", 12.0, 8.0, 16.0, 0.5),
               _P("stilts", "Stilt height", 8.0, 4.0, 12.0, 0.1), _P("floors", "Floors", 3, 1, 3, 1, "", 0),
               _P("pitch", "Roof pitch", 40, 30, 55, 1, "°", 0))),
    ds.Design("melanau_tall_ladder", KIND, "Tall entry ladder", "ground",
              "The tall two-rail ladder up to a Melanau tall house's door: round rails, round rungs lashed with "
              "rattan, always an odd number of them, a rope to pull it up at night.",
              (_P("height", "Height", 8.0, 3.0, 12.0, 0.1), _P("angle", "Angle", 70, 55, 80, 1, "°", 0),
               _P("width", "Width", 0.6, 0.4, 0.9, 0.05), _P("spacing", "Rung spacing", 0.35, 0.25, 0.5, 0.01),
               _P("handrail", "Handrail (0 none, 1 pole)", 1, 0, 1, 1, "", 0))),
)
BUILDERS = {k: _batched(f) for k, f in {
    "melanau_nibong_lattice_floor": _nibong_floor,
    "melanau_sago_bark_wall": _sago_bark_wall,
    "melanau_sago_log_raft": _sago_log_raft,
    "melanau_sago_mill_shed": _sago_mill_shed,
    "melanau_sago_pearl_stove": _sago_pearl_stove,
    "melanau_sago_rasping_cradle": _sago_rasping_cradle,
    "melanau_sago_trampling_platform": _sago_trampling_platform,
    "melanau_stilt_frame": _stilt_frame,
    "melanau_tall_house": _tall_house,
    "melanau_tall_ladder": _tall_ladder,
}.items()}

sw.register(DESIGNS, BUILDERS, words=WORDS)
