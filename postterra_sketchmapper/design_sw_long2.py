"""Longhouse pieces, part 2 of the Sarawak kinds (design_sarawak.py): a Dayak bamboo fence (pagar buluh), a single
log footbridge (titi), the tanju open drying deck, a notched entry ladder (tangga) with a carved head, a floor
hearth (bedilang) with smoking racks, a pantar sleeping platform, a painted terabai shield, a prop-up roof hatch, a
sungkup memorial hut and a ranyai festive pole.

Built the way the real ones are: every post, rail, joist, slat, culm, lashing and notch is its own closed piece;
bamboo has its node rings, thatch lies in overlapping rows with a ragged edge, carvings are outlines given depth in
several layers (a raised rim, cut-in grooves, pierced holes). Small irregularities come from a fixed seed, so a
piece is the same every time. x across, y away from the front, z up, from the piece's bottom middle (for the shield,
where its bottom middle meets the wall)."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from . import design_sarawak as sw
from . import designs as ds
from .solid import _polygons

_P = ds.Param
KIND = "Longhouse"
X, Y, Z = np.eye(3)
TOL = 2e-4  # m: outlines are simplified this much before they get depth

# colours of this group's own (each named by a word in register())
HAIR = (46, 38, 33)  # dyed goat-hair tufts on a shield
ASH = (166, 162, 154)  # the ash bed of a hearth
CAKE = (198, 142, 66)  # Gawai cakes (penganan)
PALM = (202, 198, 120)  # young palm leaf, shredded or woven
MOTIF_BLUE = (36, 78, 158)  # the blue of painted sungkup boards
CORD = (120, 96, 66)  # plaited cord
WORDS = {HAIR: "hair tufts", ASH: "ash", CAKE: "cakes", PALM: "palm leaf", MOTIF_BLUE: "blue paint", CORD: "cord"}


# =========================================================================== shared helpers
def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _basis(axis, up=Z):
    """(es, et, a): a right-handed frame with a along *axis* and et as near *up* as it can be."""
    a = _unit(axis)
    up = np.asarray(up, float)
    u = up - a * float(np.dot(up, a))
    if np.linalg.norm(u) < 1e-6:
        u = X - a * a[0] if abs(a[0]) < 0.9 else Y - a * a[1]
    et = _unit(u)
    return np.cross(et, a), et, a


def _place(V, p0, axis, up=Z) -> np.ndarray:
    """Points drawn with local z along *axis* (local y towards *up*) moved to start at *p0*."""
    es, et, a = _basis(axis, up)
    V = np.asarray(V, float)
    return V[:, :1] * es + V[:, 1:2] * et + V[:, 2:3] * a + np.asarray(p0, float)


def _outward(V, F):
    """(V, F) with the faces turned to face outwards (by the sign of the volume)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _loft(rings):
    """(V, F): the closed piece through *rings* (each k points, in order round it), its two ends capped."""
    R = [np.asarray(r, float) for r in rings]
    k, n = len(R[0]), len(R)
    V = np.vstack(R + [R[0].mean(axis=0)[None], R[-1].mean(axis=0)[None]])
    i = np.arange(k)
    j = (i + 1) % k
    F = []
    for s in range(n - 1):
        lo, hi = s * k, (s + 1) * k
        F += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
    c0, c1 = n * k, n * k + 1
    F += [np.column_stack([np.full(k, c0), j, i]), np.column_stack([np.full(k, c1), (n - 1) * k + i, (n - 1) * k + j])]
    return _outward(V, np.vstack(F))


def _rod(p0, p1, r, r1=None, n=12, up=Z):
    """A round member from p0 to p1 (radius r, r1 at p1)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    V, F = ds.frustum(r, r if r1 is None else r1, 0.0, float(np.linalg.norm(p1 - p0)), n)
    return _place(V, p0, p1 - p0, up), F


def _stake(p0, p1, r0: float, r1: float, n: int = 10):
    """A leaning round post from p0 (below) to p1 with level ends (so it stands flat on the ground)."""
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    c = np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
    return _loft([np.asarray(p0, float) + r0 * c, np.asarray(p1, float) + r1 * c])


def _bar(p0, p1, sec, up=Z):
    """A member of cross-section *sec* ((k, 2) points round it: local x across, local y towards *up*) from p0 to
    p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    S = np.asarray(sec, float)
    L = float(np.linalg.norm(p1 - p0))
    V, F = _loft([np.column_stack([S, np.zeros(len(S))]), np.column_stack([S, np.full(len(S), L)])])
    return _place(V, p0, p1 - p0, up), F


def _chamfered(w: float, t: float, c: float | None = None) -> list:
    """A sawn timber's section, *w* across and *t* high, its edges bevelled by *c*."""
    c = 0.16 * min(w, t) if c is None else min(c, 0.45 * min(w, t))
    a, b = w / 2, t / 2
    return [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]


def _half_round(w: float, t: float, n: int = 7) -> list:
    """A split bamboo strip's section: flat below, round on top, *w* across, *t* thick."""
    a = np.linspace(0.0, math.pi, n)
    return [(0.5 * w * math.cos(q), -0.5 * t + t * math.sin(q)) for q in a]


def _lathe_at(profile, p0, axis, n=12):
    V, F = sw.lathe(profile, n)
    return _place(V, p0, axis), F


def _loop(c, u, v, ru: float, rv: float, th: float, n: int = 10, k: int = 4):
    """A closed ring (a rattan turn) round the oval of radii ru along u and rv along v about *c*, *th* thick."""
    c, u, v = np.asarray(c, float), _unit(u), _unit(v)
    w = _unit(np.cross(u, v))
    t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    phi = np.linspace(0.0, 2 * math.pi, k, endpoint=False) + math.pi / k
    rings = []
    for q in t:
        rad = ru * math.cos(q) * u + rv * math.sin(q) * v
        N = _unit(rad)
        rings.append(c + rad + th * (np.cos(phi)[:, None] * N + np.sin(phi)[:, None] * w))
    V = np.vstack(rings)
    i = np.arange(k)
    j = (i + 1) % k
    F = []
    for s in range(n):
        lo, hi = s * k, ((s + 1) % n) * k
        F += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
    return _outward(V, np.vstack(F))


def _wrap(m, p, axis, r: float, piece: str = "lashings", turns: int = 3, th: float = 0.004, colour=sw.RATTAN):
    """A rattan binding of *turns* turns round a member of radius *r* at *p*."""
    es, et, a = _basis(axis)
    for i in range(turns):
        c = np.asarray(p, float) + a * (i - (turns - 1) / 2) * 2.3 * th
        m.add(colour, *_loop(c, es, et, r + th, r + th, th, 10, 4), piece=piece)


def _xlash(m, pa, a, ra: float, pb, b, rb: float, piece: str = "lashings", th: float = 0.004, colour=sw.RATTAN):
    """A crossed rattan lashing tying member A (through *pa* along *a*, radius *ra*) to member B where they cross:
    two turns round both, one along each diagonal."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    a, b = _unit(a), _unit(b)
    gap = pb - pa
    gl = float(np.linalg.norm(gap))
    nrm = gap / gl if gl > 1e-9 else _unit(np.cross(a, b))
    c = (pa + pb) / 2
    rv = gl / 2 + max(ra, rb) + th
    for d in (a + b, a - b):
        d = d - nrm * float(np.dot(d, nrm))
        if np.linalg.norm(d) < 1e-6:
            continue
        m.add(colour, *_loop(c, _unit(d), nrm, 1.25 * max(ra, rb) + th, rv, th, 10, 4), piece=piece)


def _culm(m, p0, p1, r: float, piece: str, rng, colour=sw.BAMBOO, n: int = 10, node: float = 0.38):
    """A bamboo culm from p0 to p1 with its node rings."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m.add(colour, *_rod(p0, p1, r, 0.95 * r, n), piece=piece)
    _nodes(m, p0, p1, r, piece, rng, colour, n, node)


def _nodes(m, p0, p1, r, piece, rng, colour=sw.BAMBOO, n=10, node=0.38):
    a = p1 - p0
    L = float(np.linalg.norm(a))
    a = a / L
    h = max(0.006, 0.3 * r)
    prof = [(0.88 * r, -h), (1.1 * r, 0.0), (0.88 * r, h)]
    s = float(rng.uniform(0.25, 0.75)) * node
    while s < L - 0.06:  # as many sides as the culm, lined up with its facets, so the ring stays a smooth band
        m.add(colour, *_lathe_at(prof, p0 + a * s, a, n), piece=piece)
        s += node * float(rng.uniform(0.85, 1.15))


def _put(m, colour, geom, origin, es, et, n0: float, n1: float, piece: str):
    """Every polygon of *geom* (drawn in (s, t) along unit *es*, *et*) given depth from n0 to n1 along es x et, then
    moved by *origin*."""
    geom = shapely.make_valid(geom.simplify(TOL)).buffer(0)
    for poly in _polygons(geom, 1e-8):
        V, F = ds.extrude(poly, es, et, n0, n1)
        m.add(colour, V + np.asarray(origin, float), F, piece=piece)


def _spiral(cx, cy, r0, r1, turns, start=0.0, n=40, sense=1.0) -> np.ndarray:
    """Points of a spiral round (cx, cy) from radius r0 to r1 over *turns* turns."""
    t = np.linspace(0.0, 1.0, n)
    a = start + sense * 2 * math.pi * turns * t
    r = r0 + (r1 - r0) * t
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


# =========================================================================== the bamboo fence
def fence_posts(length: float, spacing: float) -> int:
    """How many forked posts carry a fence *length* long with posts about *spacing* apart."""
    return max(2, math.ceil(length / spacing - 1e-9) + 1)


# Ref: pagar buluh round Bidayuh and Iban gardens and pens (Annah Rais, Kampung Benuk): forked sapling posts every
# 1.5-3 m, 2-3 round bamboo rails, close-set culms 5-12 cm held between a rail and a split-bamboo batten, tied with
# rattan (bamboo strips are "tied down firmly with rattan", Borneo Post 2014); picket, criss-cross or woven styles,
# culm tops cut on the slant.
def _bamboo_fence(m, v):
    L, H, S, d = v["length"], v["height"], v["spacing"], v["stem"]
    style = int(round(v["style"]))
    rng = np.random.default_rng(11)
    rp, rr, sr = 0.055, 0.032, d / 2
    n = fence_posts(L, S)
    xs = np.linspace(-L / 2 + rp, L / 2 - rp, n)
    nr = 2 if H < 1.1 else 3
    zr = np.linspace(0.2, H - 0.16, nr)  # the rails' middles
    yr = -(rp + rr)  # rails in front of the posts
    ys = yr - rr - sr  # the uprights in front of the rails
    zt = zr[-1] - 0.06  # where a post forks
    for i, x in enumerate(xs):  # forked posts, each a little off upright
        lean = rng.uniform(-0.02, 0.02, 2)
        top = np.array([x + lean[0], lean[1], zt])
        m.add(sw.BARK, *_stake((x, 0.0, 0.0), top, rp, 0.85 * rp, 10), piece="posts")
        for sgn in (-1.0, 1.0):
            m.add(sw.BARK, *_rod(top - (0, -sgn * 0.004, 0.03), top + (0.0, sgn * 0.05, 0.2), 0.6 * rp, 0.4 * rp, 8),
                  piece="posts")
        for z in zr:
            _xlash(m, (x, 0.0, z), Z, rp, (x, yr, z), X, rr)
    # a capping pole in the forks
    m.add(sw.BAMBOO, *_rod((xs[0], 0.0, zt + 0.07), (xs[-1], 0.0, zt + 0.07), 0.8 * rr, n=10), piece="rails")
    for z in zr:  # the rails, in lengths from post to post with a little overlap
        for i in range(n - 1):
            dz = 0.004 * (1 if i % 2 else -1)
            a, b = (xs[i] - (0.06 if i else rp), yr, z + dz), (xs[i + 1] + (0.06 if i < n - 2 else rp), yr, z + dz)
            _culm(m, a, b, rr, "rails", rng, n=10, node=0.45)
    if style == 0:
        _fence_picket(m, L, H, d, ys, yr, rr, zr, rng)
    elif style == 1:
        _fence_lattice(m, L, H, d, ys, yr, rr, zr, rng)
    else:
        _fence_woven(m, L, H, d, ys, yr, rr, zr, rng)


def _slanted_culm(m, x, y, z1, r, piece, rng, n=10):
    """An upright culm from the ground to *z1* (its tip), its top cut on the slant, with node rings."""
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    es, et, _a = _basis(Z)  # the same frame the node rings are turned in, so their facets line up
    ring = np.array([x, y]) + r * (np.cos(a)[:, None] * es[:2] + np.sin(a)[:, None] * et[:2])
    k = 1.1  # the cut's slope
    top = np.column_stack([ring, z1 - k * (r + (ring[:, 1] - y))])  # the tip at the back, the cut facing out
    bot = np.column_stack([ring, np.zeros(n)])
    m.add(sw.BAMBOO, *_loft([bot, top]), piece=piece)
    _nodes(m, np.array([x, y, 0.0]), np.array([x, y, z1 - 2.2 * k * r]), r, piece, rng, n=n, node=0.36)


def _fence_picket(m, L, H, d, ys, yr, rr, zr, rng):
    pitch = max(1.12 * d, L / 750)  # at most about 750 culms, so a long fence stays within the drawing budget
    count = max(2, int((L - d) / pitch) + 1)
    xs = np.linspace(-L / 2 + d / 2, L / 2 - d / 2, count)
    bt, bw = 0.02, 0.05
    yb = ys - d / 2 * 1.08 - bt / 2
    for i, x in enumerate(xs):
        r = d / 2 * float(rng.uniform(0.92, 1.06))
        top = H if i == 0 else H - float(rng.uniform(0.0, 0.035))
        _slanted_culm(m, x, ys, top, r, "stems", rng)
    for z in zr:  # split-bamboo battens clamping the culms to the rails, tied every few culms
        m.add(sw.BAMBOO, *_bar((-L / 2 + 0.02, yb, z), (L / 2 - 0.02, yb, z), _half_round(bw, bt), up=-Y),
              piece="battens")
        for x in xs[1:-1:4] + pitch / 2:
            c = (x, (yr + yb) / 2, z)
            m.add(sw.RATTAN, *_loop(c, Y, Z, (yr - yb) / 2 + rr + 0.004, rr + 0.004, 0.004), piece="lashings")


def _fence_lattice(m, L, H, d, ys, yr, rr, zr, rng):
    sr = d / 2
    p = max(0.25, 4.0 * d, L / 250)
    z0, z1 = 0.06, H - sr * 0.8
    span = z1 - z0
    for sgn, y in ((1.0, ys), (-1.0, ys - 2 * sr)):
        k = 0
        x0 = -L / 2 - span
        while x0 < L / 2:
            a = np.array([x0, y, z0]) if sgn > 0 else np.array([x0 + span, y, z0])
            b = a + np.array([sgn * span, 0.0, span])
            ta, tb = sorted(((-L / 2 + sr - a[0]) / (b[0] - a[0]), (L / 2 - sr - a[0]) / (b[0] - a[0])))
            t0, t1 = max(0.0, ta), min(1.0, tb)  # the part of it inside the fence's ends
            if t1 - t0 > 0.12:
                pa, pb = a + t0 * (b - a), a + t1 * (b - a)
                _culm(m, pa, pb, sr * float(rng.uniform(0.92, 1.05)), "lattice", rng, n=10, node=0.4)
                if k % 2 == 0:
                    for z in zr:
                        t = (z - pa[2]) / (pb[2] - pa[2])
                        if 0.0 < t < 1.0:
                            q = pa + t * (pb - pa)
                            _xlash(m, (q[0], yr, z), X, rr, q, pb - pa, sr)
            k += 1
            x0 += p


def _fence_woven(m, L, H, d, ys, yr, rr, zr, rng):
    sr = d / 2
    ps = max(0.3, 5.0 * d, L / 300)
    count = max(2, int(round((L - d) / ps)) + 1)
    xs = np.linspace(-L / 2 + sr, L / 2 - sr, count)
    for i, x in enumerate(xs):
        m.add(sw.BAMBOO, *_rod((x, ys, 0.0), (x, ys, H), sr, n=10), piece="stakes")
        _nodes(m, np.array([x, ys, 0.0]), np.array([x, ys, H]), sr, "stakes", rng, n=10, node=0.4)
        if i % 3 == 0:
            for z in zr:
                _xlash(m, (x, yr, z), X, rr, (x, ys, z), Z, sr)
    w, t = 0.04, 0.007
    rows = max(2, int((H - 0.15) / 0.05))
    sec = [(-w / 2, -t / 2), (w / 2, -t / 2), (w / 2, t / 2), (-w / 2, t / 2)]
    for r in range(rows):
        z = 0.1 + r * 0.05
        for k in range(count - 1):
            s0 = 1.0 if (k + r) % 2 == 0 else -1.0
            a = (xs[k] - (sr if k == 0 else 0.0), ys + s0 * (sr + t / 2), z)
            b = (xs[k + 1] + (sr if k == count - 2 else 0.0), ys - s0 * (sr + t / 2), z)
            m.add(sw.BAMBOO, *_bar(a, b, sec, up=Y), piece="woven strips")


# =========================================================================== notched logs
def ladder_treads(height: float, step: float) -> list:
    """The heights of a notched log's treads: every *step* from the ground up to *height*."""
    n = int(math.floor(height / step + 1e-9))
    return [k * step for k in range(1, n + 1)]


def _ring_pts(r: float, n: int = 20) -> np.ndarray:
    a = np.linspace(-math.pi / 2, 1.5 * math.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def _notched_log(m, foot, heading, top: float, angle: float, r: float, step: float, piece: str,
                 colour=sw.BELIAN, extra: float = 0.25, n: int = 20):
    """A log leaning from *foot* (its level-cut bottom on the ground) towards *heading* at *angle* (degrees) up to
    *top* + *extra* (heights from the foot), with a level tread cut into its upper face every *step* up to *top*.
    Returns (the middle of its top end, its axis, its face's outward direction, its across direction)."""
    th = math.radians(angle)
    h = _unit([heading[0], heading[1], 0.0])
    a = math.cos(th) * h + math.sin(th) * Z  # up the log
    w = -math.sin(th) * h + math.cos(th) * Z  # out of its upper face, towards the climber
    v = np.cross(a, w)
    foot = np.asarray(foot, float)
    dep = min(0.6 * step * math.cos(th), 0.45 * r)
    ring = _ring_pts(r, n)
    u_end = (top + extra) / math.sin(th)
    cuts = {}  # u -> how far out of the middle the face is cut there (on the tread's level plane)
    low = r * math.cos(th) / math.sin(th) + 0.01  # rings below this would dip under the level-cut foot
    for zk in ladder_treads(top, step):
        un = (zk - r * math.cos(th)) / math.sin(th)  # the tread's nose on the face
        if un < low:
            continue  # the ground is the first step
        ub = un + dep * math.cos(th) / math.sin(th)  # its back
        for f in (0.0, 1 / 3, 2 / 3, 1.0):
            u = un + f * (ub - un)
            cuts[round(u, 9)] = (zk - u * math.sin(th)) / math.cos(th)
        cuts[round(ub + dep * math.tan(th), 9)] = r  # the riser back up to the face
    us = sorted({0.0} | {round(u, 9) for u in np.arange(0.3, u_end, 0.3) if u > low} | {u_end} | set(cuts))
    rings = []
    for i, u in enumerate(us):
        taper = 1.0 - 0.06 * u / u_end
        pts = ring * taper
        c = cuts.get(round(u, 9), r)
        pts = np.column_stack([pts[:, 0], np.minimum(pts[:, 1], c)])
        if i == 0:  # the foot cut level: each point slides along the log to the ground
            uu = -pts[:, 1] * math.cos(th) / math.sin(th)
        else:
            uu = np.full(len(pts), u)
        rings.append(foot + uu[:, None] * a + pts[:, :1] * v + pts[:, 1:2] * w)
    m.add(colour, *_loft(rings), piece=piece)
    return foot + a * u_end, a, w, v


# =========================================================================== the log footbridge
def log_notches(length: float) -> np.ndarray:
    """Where foot notches are cut along a log bridge's flattened top (from its low end)."""
    return np.arange(0.5, length - 0.4, 0.4)


# Ref: titi on Batang Ai, Skrang and Bario trails: one or two felled logs 25-60 cm thick laid across a stream, the
# top adzed flat and notched for grip; a sapling handrail about 0.9 m up resting in crossed stakes driven into the
# bed and tied with rattan; notched steps at the banks (log bridges "use logs ... felled or placed across streams",
# Wikipedia; Sarawak village bridges of bamboo and logs, Borneo Post).
def _log_bridge(m, v):
    L, D, slope = v["length"], v["log"], math.radians(v["slope"])
    nlogs, sides = int(round(v["logs"])), int(round(v["rails"]))
    rng = np.random.default_rng(23)
    r = D / 2
    rs = 0.11  # the sills' radius
    W = 2 * r * 0.95 * nlogs  # the logs' width together
    sag = 0.004 * L
    xl = -L / 2 + 0.4  # where the low sill is
    zc0 = 2 * rs + r - 0.04 * r  # the log's middle over the low sill (bedded a little in)

    def zc(x):
        t = (x + L / 2) / L
        return zc0 + (x - xl) * math.tan(slope) - sag * math.sin(math.pi * t)

    notches = log_notches(L)
    dn = 0.022
    base = set(np.round(np.linspace(-L / 2, L / 2, max(8, int(L / 0.25)) + 1), 9))
    for s in notches:
        base |= {round(-L / 2 + s, 9), round(-L / 2 + s + 0.014, 9), round(-L / 2 + s + 0.1, 9)}
    xs = np.array(sorted(base))

    def flat(x, rad):
        s = x + L / 2
        f = 0.62 * rad
        for k in notches:
            if k + 0.014 - 1e-9 <= s <= k + 0.1 + 1e-9:
                return f - dn * (1 - (s - k - 0.014) / 0.086)
        return f

    ring = _ring_pts(1.0, 28)
    q = np.arctan2(ring[:, 1], ring[:, 0])
    for j in range(nlogs):
        y0 = 0.0 if nlogs == 1 else (j - 0.5) * 2 * r * 0.95
        bumps = rng.normal(0.0, 0.015, len(xs))
        swell = 0.03 * np.sin(2 * math.pi * xs / float(rng.uniform(1.6, 2.4)) + float(rng.uniform(0, 6)))  # bulges
        ridges = 1.0 + 0.022 * np.cos(7 * q + float(rng.uniform(0, 6)))  # the bark's long ridges
        rings, top = [], []
        for x, bmp, sw_ in zip(xs, bumps, swell):
            rad = r * (1.0 - 0.15 * (x + L / 2) / L) * (1.0 + bmp + sw_)
            P = ring * ridges[:, None] * rad
            f = flat(x, rad)
            P = np.column_stack([P[:, 0], np.minimum(P[:, 1], f)])
            rings.append(np.column_stack([np.full(len(P), x), y0 + P[:, 0], zc(x) + P[:, 1]]))
            half = 0.97 * math.sqrt(max(rad ** 2 * 0.95 - f ** 2, 1e-6))  # the flat's half width (inside the bark)
            z = zc(x) + f
            top.append([(x, y0 - half, z - 0.006), (x, y0 + half, z - 0.006), (x, y0 + half, z + 0.002),
                        (x, y0 - half, z + 0.002)])
        m.add(sw.BARK, *_loft(rings), piece="log")
        m.add(sw.TIMBER_LIGHT, *_loft(top), piece="adzed top")  # the bare wood the adze has cut, notches and all
        for x in np.arange(-L / 2 + 0.7, L / 2 - 0.5, 1.3):  # the stubs of lopped branches on its sides
            x += float(rng.uniform(-0.3, 0.3))
            side = 1.0 if rng.random() < 0.5 else -1.0
            rad = r * (1.0 - 0.15 * (x + L / 2) / L)
            tilt = float(rng.uniform(-0.6, 0.2))
            d = np.array([float(rng.uniform(-0.3, 0.3)), side * math.cos(tilt), math.sin(tilt)])
            c = np.array([x, y0, zc(x)])
            m.add(sw.BARK, *_rod(c + d * 0.6 * rad, c + d * (rad + 0.06), 0.045, 0.035, 10), piece="branch stubs")
    if nlogs == 2:
        for x in np.arange(-L / 2 + 0.9, L / 2 - 0.5, 1.5):
            for dx in (0.0, 0.012):
                m.add(sw.RATTAN, *_loop((x + dx, 0.0, zc(x)), Y, Z, 2 * r * 0.95 + 0.006, r + 0.006, 0.005),
                      piece="lashings")
    # the sills: a cross log at each end, pinned by stakes; the high end on a forked trestle when it is up
    xh = L / 2 - 0.4
    for x, zs in ((xl, rs), (xh, zc(xh) - 0.96 * r * (0.85 + 0.15 * 0.04) - rs)):
        zs = max(zs, rs)
        half = W / 2 + 0.45
        m.add(sw.BARK, *_rod((x, -half, zs), (x, half, zs), rs, 0.9 * rs, 12), piece="sills")
        for sgn in (-1.0, 1.0):
            yy = sgn * (W / 2 + 0.25)
            if zs - rs > 0.05:  # a forked trestle post
                m.add(sw.BARK, *_stake((x, yy, 0.0), (x + 0.02, yy, zs - rs * 0.6), 0.07, 0.06, 10),
                      piece="trestle")
                for dx in (-1.0, 1.0):
                    m.add(sw.BARK, *_rod((x, yy, zs - rs), (x + dx * 0.12, yy, zs + 0.5 * rs), 0.035, 0.025, 8),
                          piece="trestle")
                _wrap(m, (x, yy, zs - rs * 1.3), Z, 0.07)
            for dx in (-1.0, 1.0):
                m.add(sw.BARK, *_stake((x + dx * (rs + 0.03), yy, 0.0 if zs - rs <= 0.05 else zs - rs),
                                       (x + dx * (rs + 0.02), yy, zs + rs + 0.08), 0.025, 0.02, 8), piece="stakes")
        if zs - rs > 0.6:  # cross braces on a tall trestle
            yy = W / 2 + 0.25
            m.add(sw.BARK, *_rod((x, -yy, 0.1), (x, yy, zs - rs - 0.1), 0.035, 0.03, 8), piece="trestle")
            m.add(sw.BARK, *_rod((x + 0.07, yy, 0.1), (x + 0.07, -yy, zs - rs - 0.1), 0.035, 0.03, 8),
                  piece="trestle")
    for x in (xl, xh):  # river stones bedded round the sill ends
        for k in range(5):
            q = rng.uniform(-1.0, 1.0, 2)
            m.add(sw.GRANITE, *ds._ellipsoid(x + 0.35 * q[0], (W / 2 + 0.5) * q[1], 0.05, 0.12 + 0.05 * abs(q[0]),
                                            0.09, 0.07, 12, 6), piece="stones")
    # the handrails: a crooked sapling on crossed stakes, tied at each crossing
    for side in ((1.0,) if sides == 1 else (1.0, -1.0) if sides == 2 else ()):
        yr = side * (W / 2 + 0.3)
        xr = np.linspace(-L / 2 + 0.15, L / 2 - 0.15, max(6, int(L / 0.5)))
        wob = rng.normal(0.0, 0.01, (len(xr), 2))
        rings = []
        a = np.linspace(0.0, 2 * math.pi, 10, endpoint=False)
        for (x, (dy, dz)) in zip(xr, wob):
            zt = zc(x) + 0.62 * r + 0.9 + dz
            rings.append(np.column_stack([np.full(10, x), yr + dy + 0.03 * np.cos(a), zt + 0.03 * np.sin(a)]))
        m.add(sw.BARK, *_loft(rings), piece="handrail")
        for x in np.linspace(-L / 2 + 0.5, L / 2 - 0.5, max(2, int(math.ceil((L - 1.0) / 1.8)) + 1)):
            zt = zc(x) + 0.62 * r + 0.9
            for sgn in (-1.0, 1.0):
                p0 = np.array([x, yr + sgn * 0.28, 0.0])
                p1 = np.array([x, yr - sgn * 0.08, zt + 0.12])
                m.add(sw.BARK, *_stake(p0, p1, 0.028, 0.022, 8), piece="rail posts")
            _xlash(m, (x, yr, zt), X, 0.03, (x, yr, zt - 0.06), Z, 0.028)
    # notched steps up from each bank (the high end only when it is near the ground)
    for x_end, heading, ztop in ((-L / 2, X, zc(-L / 2) + 0.62 * r), (L / 2, -X, zc(L / 2) + 0.62 * r * 0.85)):
        if ztop > 0.9 and heading[0] < 0:
            continue
        ang = 35.0
        run = ztop / math.tan(math.radians(ang))
        foot = np.array([x_end - heading[0] * (run - 0.05), 0.0 if nlogs == 1 else -r * 0.95, 0.0])
        _notched_log(m, foot, heading, ztop - 0.02, ang, 0.13, 0.2, "steps", sw.BELIAN, extra=0.0, n=16)



# =========================================================================== the notched ladder with its carved head
def _mapped(VF, O, ex, ey, ez):
    """A piece drawn in local (x, y, z) put in the frame (O; ex, ey, ez), facing outwards."""
    V, F = VF
    V = np.asarray(V, float)
    return _outward(O + V[:, :1] * ex + V[:, 1:2] * ey + V[:, 2:3] * ez, F)


def _quad(p0, c, p1, n=12) -> np.ndarray:
    """Points of the curve from p0 bending towards c to p1."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    p0, c, p1 = (np.asarray(q, float) for q in (p0, c, p1))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


def _layers(m, O, es, et, full, grooves, rims, d: float, piece="carving", colour=sw.BELIAN, holes=None):
    """A relief carving drawn in (s, t) at *O*: *full* given depth +-d, less the cut-in *grooves* (whose floors are
    left +-0.78 d), with the raised *rims* standing out to +-1.14 d; *holes* are pierced right through."""
    if holes is not None:
        full = full.difference(holes)
    g = grooves.intersection(full.buffer(-0.005)) if grooves is not None else None
    body = full.difference(g) if g is not None and not g.is_empty else full
    _put(m, colour, body, O, es, et, -d, d, piece)
    if g is not None and not g.is_empty:
        _put(m, colour, g.buffer(0.002).intersection(full), O, es, et, -0.78 * d, 0.78 * d, piece)
    if rims is not None:
        _put(m, colour, rims.intersection(full.buffer(0.01)), O, es, et, -1.14 * d, 1.14 * d, piece)


def _line(pts, w) -> Polygon:
    return LineString(np.asarray(pts, float)).buffer(w / 2, 6)


def _head_hornbill(m, O, es, et, r):
    """A kenyalang head: a feathered neck, the head with a pierced eye, the long down-curved beak and the casque
    curling up into a scroll at its front, three plumes swept back; grooves for the mouth and the neck feathers,
    raised rims round the eye, along the casque scroll and the plumes' ribs."""
    k = lambda pts: np.asarray(pts, float) * r  # noqa: E731
    neck = Polygon(k([(-0.85, -0.1), (0.85, -0.1), (0.7, 1.6), (-0.6, 1.7)]))
    head = Point(0.1 * r, 2.1 * r).buffer(0.75 * r, 24)
    up = _quad((0.45, 2.55), (2.3, 2.75), (3.3, 1.15), 16)
    lo = _quad((0.6, 1.55), (2.0, 1.85), (3.3, 1.15), 16)
    beak = Polygon(k(np.vstack([up, lo[::-1]])))
    top = _quad((0.3, 2.75), (1.4, 3.45), (2.55, 3.3), 14)
    casque = Polygon(k(np.vstack([top, _quad((2.55, 3.0), (1.8, 2.75), (0.6, 2.45), 10)])))
    scroll = _spiral(2.7, 3.75, 0.62, 0.1, 1.25, start=-math.pi / 2, n=44, sense=1.0)
    casque = casque.union(_line(k(scroll), 0.15 * r))
    plumes = [_line(k(_quad((-0.4, 2.4 + 0.25 * i), (-1.0, 2.8 + 0.35 * i), (-1.5 + 0.15 * i, 3.4 + 0.4 * i), 10)),
                    (0.3 - 0.05 * i) * r) for i in range(3)]
    full = shapely.unary_union([neck, head, beak, casque] + plumes)
    eye = Point(0.3 * r, 2.25 * r)
    mouth = _line(k(_quad((0.55, 1.95), (1.9, 2.15), (3.1, 1.3), 14)), 0.07 * r)
    feathers = shapely.unary_union([_line(k([(-0.7, z - 0.15), (0.05, z + 0.08), (0.65, z - 0.15)]), 0.06 * r)
                                    for z in (0.35, 0.75, 1.15)])
    rims = shapely.unary_union([eye.buffer(0.3 * r, 20).difference(eye.buffer(0.18 * r, 20)),
                                _line(k(scroll[4:]), 0.05 * r), _line(k(top), 0.06 * r)]
                               + [_line(k(_quad((-0.45, 2.45 + 0.25 * i), (-1.0, 2.85 + 0.35 * i),
                                                (-1.4 + 0.15 * i, 3.35 + 0.4 * i), 8)), 0.05 * r) for i in range(3)])
    _layers(m, O, es, et, full, shapely.unary_union([mouth, feathers]), rims, 0.6 * r, holes=eye.buffer(0.15 * r, 16))


def _head_aso(m, O, es, et, r):
    """An aso (dragon-dog) head: a long snout with the upper lip curling up and the jaw curling down into scrolls,
    a pierced open mouth with rows of teeth, a big spiral eye and three tendril curls rising behind; grooves round
    the cheek, raised rims on every curl."""
    k = lambda pts: np.asarray(pts, float) * r  # noqa: E731
    neck = Polygon(k([(-0.85, -0.1), (0.85, -0.1), (0.75, 1.5), (-0.65, 1.6)]))
    head = Polygon(k(np.column_stack([0.3 + 0.95 * np.cos(np.linspace(0, 2 * math.pi, 32, endpoint=False)),
                                      2.0 + 0.72 * np.sin(np.linspace(0, 2 * math.pi, 32, endpoint=False))])))
    snout = Polygon(k([(0.6, 2.45), (1.8, 2.5), (2.85, 2.3), (2.85, 1.95), (1.0, 1.95)]))
    jaw = Polygon(k([(0.7, 1.45), (1.9, 1.55), (2.65, 1.65), (2.65, 1.85), (1.0, 1.82)]))
    lip = _spiral(3.0, 2.85, 0.5, 0.08, 1.25, start=-math.pi / 2 - 0.4, n=40, sense=1.0)
    chin = _spiral(2.85, 1.15, 0.5, 0.08, 1.25, start=math.pi / 2 + 0.4, n=40, sense=-1.0)
    curls = [np.vstack([_quad(b, c, e, 8), _spiral(e[0] + 0.36, e[1], 0.36, 0.05, 1.2, start=math.pi, n=32,
                                                   sense=-1.0)])
             for b, c, e in (((-0.3, 2.5), (-1.0, 2.8), (-1.2, 3.5)), ((0.0, 2.65), (-0.3, 3.5), (-0.1, 4.2)),
                             ((0.45, 2.7), (0.7, 3.3), (0.9, 3.7)))]
    full = shapely.unary_union([neck, head, snout, jaw, _line(k(lip), 0.15 * r), _line(k(chin), 0.15 * r)]
                               + [_line(k(c), 0.12 * r) for c in curls])
    mouth = Polygon(k([(0.95, 1.9), (2.9, 1.98), (2.9, 1.86), (1.0, 1.84)]))
    eye = Point(0.55 * r, 2.2 * r)
    teeth = shapely.unary_union([Polygon(k([(x, 1.98), (x + 0.16, 1.98), (x + 0.08, 1.86)])) for x in
                                 np.arange(1.15, 2.7, 0.22)] +
                                [Polygon(k([(x, 1.82), (x + 0.16, 1.82), (x + 0.08, 1.92)]))
                                 for x in np.arange(1.25, 2.6, 0.22)])
    cheek = _line(k(_spiral(0.1, 1.75, 0.38, 0.1, 1.0, start=0.0, n=24)), 0.06 * r)
    nostril = _line(k(_quad((2.2, 2.42), (2.5, 2.5), (2.6, 2.3), 8)), 0.05 * r)
    rims = shapely.unary_union([_line(k(_spiral(0.55, 2.2, 0.3, 0.05, 1.6, n=36)), 0.06 * r),
                                _line(k(lip[3:]), 0.05 * r), _line(k(chin[3:]), 0.05 * r)]
                               + [_line(k(c[2:]), 0.04 * r) for c in curls])
    _layers(m, O, es, et, full.difference(mouth), shapely.unary_union([cheek, nostril]), rims, 0.6 * r,
            holes=eye.buffer(0.08 * r, 12))
    _put(m, sw.BELIAN, teeth.difference(full.difference(mouth).buffer(-0.02 * r)), O, es, et, -0.5 * r, 0.5 * r,
         "carving")


def _head_spiral(m, O, es, et, r):
    """A fiddlehead scroll: the neck rising into a broad band rolled up in a spiral, a cut-in groove along the
    band's middle and a raised bead round its outer edge."""
    k = lambda pts: np.asarray(pts, float) * r  # noqa: E731
    neck = Polygon(k([(-0.85, -0.1), (0.85, -0.1), (0.7, 1.3), (-0.75, 1.3)]))
    path = np.vstack([[(-0.45, 0.9)], _spiral(0.35, 2.25, 1.2, 0.2, 1.55, start=math.pi * 1.05, n=60, sense=-1.0)])
    band = _line(k(path), 0.5 * r)
    full = neck.union(band)
    groove = _line(k(path[3:-2]), 0.08 * r)
    bead = band.exterior.buffer(0.045 * r, 4) if isinstance(band, Polygon) else None
    _layers(m, O, es, et, full, groove, bead, 0.6 * r)


def _head_knob(m, O, a, w, r):
    """A turned knob: a neck with two collars, a ribbed bulb and a small finial."""
    prof = [(0.0, -0.05 * r), (0.8 * r, -0.05 * r), (0.8 * r, 0.35 * r), (0.62 * r, 0.45 * r)]
    for q in np.radians(np.linspace(-70.0, 80.0, 12)):
        prof.append((0.95 * r * math.cos(q), 1.35 * r + 0.85 * r * math.sin(q)))
    prof += [(0.18 * r, 2.25 * r), (0.22 * r, 2.4 * r), (0.0, 2.55 * r)]
    m.add(sw.BELIAN, *_lathe_at(prof, O, a, 24), piece="carving")
    for z in (0.12 * r, 0.32 * r):
        ring = [(0.78 * r, z - 0.05 * r), (0.95 * r, z), (0.78 * r, z + 0.05 * r)]
        m.add(sw.BELIAN, *_lathe_at(ring, O, a, 24), piece="carving")
    es, et, ax = _basis(a, w)
    for i in range(8):  # raised ribs round the bulb
        q = 2 * math.pi * i / 8
        d = math.cos(q) * es + math.sin(q) * et
        pts = [O + ax * (1.35 * r + 0.85 * r * math.sin(t)) + d * (0.95 * r * math.cos(t) + 0.02 * r)
               for t in np.radians(np.linspace(-55.0, 60.0, 9))]
        side = np.cross(ax, d)
        f = np.linspace(0.0, 2 * math.pi, 6, endpoint=False)
        rings = [p + 0.05 * r * (np.cos(f)[:, None] * side + np.sin(f)[:, None] * d) for p in pts]
        m.add(sw.BELIAN, *_loft(rings), piece="carving")


def _head_figure(m, O, es, et, r):
    """A squatting guardian (a stylised figure, carved in relief like the other heads, seen from the front): on a
    pedestal, knees drawn up wide with spiral knee bosses, hands resting on the knees, the arms standing free of the
    body (pierced through between them), a girdle, a round head with no real face (only stylised spiral eyes), spiral
    ear ornaments, a raised headdress band and a fan of five plumes. Grooves part the limbs from the body; rims stand
    out along the band, the ear spirals, the knee bosses and the plumes' ribs."""
    k = lambda pts: np.asarray(pts, float) * r  # noqa: E731
    parts = [Polygon(k([(-0.85, -0.1), (0.85, -0.1), (0.8, 0.28), (-0.8, 0.28)])),  # the pedestal
             Polygon(k([(-0.45, 0.25), (0.45, 0.25), (0.6, 1.75), (-0.6, 1.75)])),  # the body
             Point(0.0, 2.2 * r).buffer(0.5 * r, 32),  # the head
             Polygon(k([(-0.14, 1.7), (0.14, 1.7), (0.16, 1.8), (-0.16, 1.8)]))]  # the neck
    for sx in (-1.0, 1.0):
        parts.append(_line(k([(sx * 0.4, 0.3), (sx * 0.62, 0.28), (sx * 0.85, 0.95), (sx * 0.4, 0.95)]), 0.3 * r))
        parts.append(Point(sx * 0.78 * r, 0.95 * r).buffer(0.24 * r, 20))  # the knee
        parts.append(_line(k(_quad((sx * 0.6, 1.68), (sx * 1.02, 1.5), (sx * 0.86, 1.08), 10)), 0.24 * r))  # arm
        parts.append(affinity.scale(Point(sx * 0.82 * r, 1.0 * r).buffer(0.15 * r, 16), 1.2, 0.8))  # the hand
        parts.append(Point(sx * 0.56 * r, 2.12 * r).buffer(0.2 * r, 20))  # the ear ornament's disc
    plumes = []
    for i in range(5):
        q = math.radians(-44 + 22 * i)
        p0 = (0.0, 2.6)
        p1 = (1.05 * math.sin(q), 2.6 + 1.05 * math.cos(q))
        mid = (0.5 * p1[0] + 0.12 * math.sin(q), 2.6 + 0.62 * math.cos(q))
        plumes.append((p0, mid, p1))
        parts.append(_line(k(_quad(p0, mid, p1, 10)), 0.2 * r))
    full = shapely.unary_union(parts)
    grooves = [_line(k([(-0.52, 0.85), (0.52, 0.85)]), 0.06 * r), _line(k([(-0.5, 0.72), (0.5, 0.72)]), 0.04 * r),
               _line(k([(-0.2, 2.0), (0.2, 2.0)]), 0.05 * r)]  # the girdle, its lower edge, the mouth line
    rims = [box(-0.5 * r, 2.48 * r, 0.5 * r, 2.62 * r).intersection(Point(0.0, 2.2 * r).buffer(0.53 * r, 32))]
    for sx in (-1.0, 1.0):
        grooves.append(_line(k([(sx * 0.44, 0.95), (sx * 0.56, 1.7)]), 0.05 * r))  # the arm's inner edge
        grooves.append(_line(k([(sx * 0.38, 0.32), (sx * 0.5, 0.88)]), 0.05 * r))  # the thigh
        for j in range(3):  # fingers over the knee
            x = sx * (0.72 + 0.08 * j) * r
            grooves.append(_line([(x, 0.93 * r), (x + sx * 0.02 * r, 0.86 * r)], 0.025 * r))
        rims.append(_line(k(_spiral(sx * 0.18, 2.24, 0.12, 0.02, 1.4, start=0.0, n=24, sense=sx)), 0.04 * r))  # eye
        rims.append(_line(k(_spiral(sx * 0.56, 2.12, 0.17, 0.03, 1.5, start=math.pi / 2, n=28, sense=-sx)),
                          0.045 * r))  # the ear spiral
        rims.append(_line(k(_spiral(sx * 0.78, 0.95, 0.19, 0.03, 1.4, start=-math.pi / 2, n=28, sense=sx)),
                          0.045 * r))  # the knee boss
    for p0, mid, p1 in plumes:
        rims.append(_line(k(_quad(p0, mid, p1, 10)[2:]), 0.045 * r))  # the plume's rib
        for f in (0.45, 0.65, 0.85):  # its barbs, cut in
            c = _quad(p0, mid, p1, 21)[int(f * 20)]
            grooves.append(_line(k([(c[0] - 0.07, c[1] - 0.06), (c[0], c[1]), (c[0] + 0.07, c[1] - 0.06)]),
                                 0.025 * r))
    _layers(m, O, es, et, full, shapely.unary_union(grooves), shapely.unary_union(rims), 0.6 * r)


# Ref: tangga of Iban, Kayan and Kenyah houses (Sarawak Cultural Village, Rumah Nanga Sumpa, Sarawak Museum ladder
# tops): one belian log 20-45 cm thick leaning 50-75 deg, a level tread notched every 20-40 cm, the top carved as a
# knob, a hornbill (kenyalang, "the largest sculptures of the Iban", Met Museum), a squatting figure, an aso head or
# a spiral; a pole handrail lashed with rattan to stakes beside it; the foot on a flat stone.
def _carved_ladder(m, v):
    H, ang, T, step = v["height"], v["angle"], v["thick"], v["step"]
    head, rail = int(round(v["head"])), int(round(v["rail"]))
    rng = np.random.default_rng(31)
    r = T / 2
    q = np.linspace(0.0, 2 * math.pi, 11, endpoint=False)
    rad = r * rng.uniform(1.6, 2.0, len(q))
    stone = Polygon(np.column_stack([rad * np.cos(q), rad * np.sin(q)]))
    m.add(sw.GRANITE, *ds.prism(stone, -0.05, -0.012), piece="stone")
    m.add(sw.GRANITE, *ds.prism(affinity.scale(stone, 0.88, 0.88), -0.012, 0.0), piece="stone")
    top, a, w, across = _notched_log(m, (0.0, 0.0, 0.0), Y, H, ang, r, step, "log", extra=0.22, n=20)
    O = top - a * 0.005
    rh = 1.25 * r  # the head's own scale
    for u in (0.12, 0.2):  # carved collars below the head and a rattan binding
        m.add(sw.BELIAN, *_lathe_at([(0.92 * r, -0.03 * r), (1.06 * r, 0.0), (0.92 * r, 0.03 * r)],
                                    top - a * u, a, 24), piece="carving")
    _wrap(m, top - a * 0.32, a, r * 0.95, turns=4, th=0.005)
    es, et = w, a  # carvings drawn with s out of the face, t up the log
    if head == 1:
        _head_knob(m, O, a, w, rh)
    elif head == 2:
        _head_hornbill(m, O, es, et, rh)
    elif head == 3:
        _head_figure(m, O, across, et, rh)
    elif head == 4:
        _head_aso(m, O, es, et, rh)
    else:
        _head_spiral(m, O, es, et, rh)
    if rail:
        side = X * (r + 0.22)
        pa = np.array([0.0, 0.0, 0.0]) + a * 0.35 + side + Z * 0.85
        pb = top - a * 0.15 + side + Z * 0.85
        _culm(m, pa, pb, 0.022, "handrail", rng, n=10, node=0.4)
        for t in (0.12, 0.55, 0.92):
            p = pa + t * (pb - pa)
            m.add(sw.BARK, *_stake((p[0] + 0.03, p[1], 0.0), (p[0] + 0.03, p[1], p[2] + 0.1), 0.03, 0.025, 10),
                  piece="rail posts")
            _xlash(m, p, pb - pa, 0.022, (p[0] + 0.03, p[1], p[2]), Z, 0.03)



# =========================================================================== slatted floors: the tanju and the pantar
def slat_rows(depth: float, slat: float, gap: float) -> int:
    """How many rows of slats *slat* wide with *gap* between them cover *depth*."""
    return max(1, int(math.floor((depth + gap) / (slat + gap) + 1e-9)))


def _slat_rows(m, x0, x1, y0, y1, top, w, gap, t, supports, rng, colour, piece, sec="plank", most=4000,
               lengths=(2.5, 4.5)):
    """Rows of slats along x from x0 to x1 covering y0..y1, their tops at *top*; each row in lengths of about
    *lengths* metres jointed over one of the *supports* (x of the joists), a few mm apart at each joint. Returns the
    rows' middles."""
    n = slat_rows(y1 - y0, w, gap)
    pitch = w + gap
    span = n * pitch - gap
    ys = y0 + (y1 - y0 - span) / 2 + w / 2 + pitch * np.arange(n)
    sup = np.sort(np.asarray(supports, float))
    budget = max(1, most // max(1, n))
    for y in ys:
        x = x0
        cuts = [x0]
        while x1 - x > lengths[1] and len(cuts) < budget:
            want = x + float(rng.uniform(*lengths))
            j = sup[(sup > x + 0.5) & (sup < x1 - 0.5)]
            if not len(j):
                break
            x = float(j[np.argmin(np.abs(j - want))])
            cuts.append(x)
        cuts.append(x1)
        for a, b in zip(cuts[:-1], cuts[1:]):
            ti = t * float(rng.uniform(0.85, 1.0))
            if sec == "plank":
                S = np.asarray(_chamfered(w * float(rng.uniform(0.94, 1.0)), ti, 0.18 * ti)) - (0.0, ti / 2)
            else:
                S = np.asarray(_half_round(w * float(rng.uniform(0.92, 1.0)), ti, 7))
                S = S - (0.0, S[:, 1].max())
            ga = 0.003 if a > x0 else 0.0
            gb = 0.003 if b < x1 else 0.0
            m.add(colour, *_bar((a + ga, y, top), (b - gb, y, top), S, up=Z), piece=piece)
    return ys


def tanju_grid(length: float, depth: float) -> tuple:
    """(posts along, rows of posts across) under a tanju."""
    return max(2, math.ceil(length / 2.0 - 1e-9) + 1), max(2, math.ceil(depth / 2.0 - 1e-9) + 1)


# Ref: the tanju of Iban and Bidayuh longhouses (Rumah Nanga Sumpa, Annah Rais, Sarawak Cultural Village): an
# uncovered platform of hardwood "to withstand the weather" (oocities longhouse notes), slats or 7-8 cm split bamboo
# strips laid with gaps so rain drains, "tied down firmly with rattan" to the joists (Borneo Post 2014), on joists
# about 0.6 m apart over beams on round belian stilts about 2 m apart, 1.5-4 m up; a low edge beam and rail with a
# gap where the notched ladder arrives.
def _tanju(m, v):
    L, D, Hd, w, gap = v["length"], v["depth"], v["height"], v["slat"], v["gap"]
    floor = int(round(v["floor"]))
    rng = np.random.default_rng(41)
    nx, ny = tanju_grid(L, D)
    ts = 0.025 if floor == 0 else 0.014
    jt, jw, bt, bw = 0.1, 0.07, 0.18, 0.12  # the joists' and beams' sizes
    xs = np.linspace(-L / 2 + 0.1, L / 2 - 0.1, nx)
    yp = np.linspace(-D / 2 + 0.15, D / 2 - 0.15, ny)
    zj = Hd - ts - jt / 2  # the joists' middle
    zb = Hd - ts - jt - bt / 2  # the beams' middle
    rp = 0.08
    st = 0.06  # the flat footing stones' thickness
    for x in xs:
        for y in yp:
            m.add(sw.BELIAN, *_rod((x, y, st), (x, y, zb), rp, 0.07, 14), piece="posts")
            q = np.linspace(0.0, 2 * math.pi, 9, endpoint=False)
            rad = rp * rng.uniform(1.8, 2.4, len(q))
            stone = Polygon(np.column_stack([x + rad * np.cos(q), y + rad * np.sin(q)]))
            m.add(sw.GRANITE, *ds.prism(stone, 0.0, st), piece="footing stones")
    for y in yp:  # beams along the house on each row of posts, jointed over posts
        for i in range(0, nx - 1, 3):
            a, b = xs[i] - (0.12 if i == 0 else 0.0), xs[min(i + 3, nx - 1)] + (0.12 if i + 3 >= nx - 1 else 0.0)
            m.add(sw.BELIAN, *_bar((a + 0.002, y, zb), (b - 0.002, y, zb), _chamfered(bw, bt), up=Z), piece="beams")
    jx = np.linspace(-L / 2 + 0.035, L / 2 - 0.035, max(2, math.ceil(L / 0.6) + 1))
    for x in jx:  # joists across, 0.6 m apart
        m.add(sw.BELIAN, *_bar((x, -D / 2, zj), (x, D / 2, zj), _chamfered(jw, jt), up=Z), piece="joists")
    if floor == 0:
        ys = _slat_rows(m, -L / 2, L / 2, -D / 2, D / 2, Hd, w, gap, ts, jx, rng, sw.BELIAN, "slats")
        stride = max(2, int(math.ceil(len(ys) * len(jx) / 2500)))
        for k, x in enumerate(jx[1:-1:2]):  # belian pegs through the slats into the joists
            for y in ys[k % stride::stride]:
                m.add(sw.BELIAN, *ds._moved(ds.frustum(0.009, 0.008, Hd - 0.01, Hd + 0.003, 8), x, y),
                      piece="pegs")
    else:  # split bamboo strips, with belian planks along the house side where people walk
        yp0 = D / 2 - min(1.2, 0.3 * D)
        ys = _slat_rows(m, -L / 2, L / 2, -D / 2, yp0 - 0.01, Hd, max(w, 0.07), gap, ts, jx, rng, sw.BAMBOO,
                        "bamboo strips", sec="half")
        _slat_rows(m, -L / 2, L / 2, yp0, D / 2, Hd, 0.2, 0.006, 0.03, jx, rng, sw.BELIAN, "planks")
        for x in jx[1:-1:3]:  # binding battens over the strips above the joists, tied through
            m.add(sw.BAMBOO, *_rod((x, -D / 2 + 0.05, Hd + 0.014), (x, yp0 - 0.02, Hd + 0.014), 0.014, n=8),
                  piece="binders")
            for y in ys[2::max(3, len(ys) // 6)]:
                c = (x, y, (Hd + 0.014 + zj) / 2)
                m.add(sw.RATTAN, *_loop(c, X, Z, 0.05, (Hd + 0.014 - zj) / 2 + 0.02, 0.003, 8, 4), piece="lashings")
    # the edge beam (a kerb along the open sides) and a low rail with the gap for the ladder
    ke, kh = 0.1, 0.18
    zk = Hd + 0.06 - kh / 2
    sec = _chamfered(ke, kh)
    m.add(sw.BELIAN, *_bar((-L / 2 - ke, -D / 2 - ke / 2, zk), (L / 2 + ke, -D / 2 - ke / 2, zk), sec),
          piece="edge beam")
    for sx in (-1.0, 1.0):
        m.add(sw.BELIAN, *_bar((sx * (L / 2 + ke / 2), -D / 2, zk), (sx * (L / 2 + ke / 2), D / 2, zk), sec),
              piece="edge beam")
    door = 0.55
    even = np.linspace(-L / 2 - ke / 2, L / 2 + ke / 2, max(2, math.ceil(L / 1.5) + 1))
    sp = even[1] - even[0]  # no evenly spaced post within most of a spacing of a doorway post
    rx = [x for i, x in enumerate(even) if abs(x) > door + 0.04 + 0.6 * sp or i in (0, len(even) - 1)]
    rx = sorted(set(rx) | {-door - 0.04, door + 0.04})
    yr = -D / 2 - ke / 2
    zr = Hd + 0.5
    for x in rx:
        m.add(sw.BELIAN, *_bar((x, yr, Hd + 0.06), (x, yr, zr + 0.04), _chamfered(0.07, 0.07), up=Y),
              piece="rail posts")
    for a_, b_ in ((min(rx), -door - 0.04), (door + 0.04, max(rx))):
        if b_ - a_ > 0.1:
            m.add(sw.BELIAN, *_rod((a_ - 0.04, yr, zr), (b_ + 0.04, yr, zr), 0.035, n=12), piece="rail")
            for x in [x for x in rx if a_ - 1e-9 <= x <= b_ + 1e-9]:
                _xlash(m, (x, yr, zr - 0.07), Z, 0.035, (x, yr, zr), X, 0.035)
    # diagonal braces in every other bay of the outer rows, and across the end frames
    for y in (yp[0], yp[-1]):
        for i in range(0, nx - 1, 2):
            a = np.array([xs[i] + rp, y, 0.35])
            b = np.array([xs[i + 1] - rp, y, zb - bt / 2 - 0.05])
            m.add(sw.BELIAN, *_rod(a, b, 0.04, n=10), piece="braces")
            _wrap(m, a + 0.12 * (b - a), b - a, 0.04, turns=2)
            _wrap(m, b - 0.12 * (b - a), b - a, 0.04, turns=2)
    for x in (xs[0], xs[-1]):
        for j in range(ny - 1):
            a = np.array([x, yp[j] + rp, 0.35])
            b = np.array([x, yp[j + 1] - rp, zb - bt / 2 - 0.05])
            m.add(sw.BELIAN, *_rod(a, b, 0.04, n=10), piece="braces")


def pantar_posts(length: float) -> int:
    """How many posts carry each long side of a pantar."""
    return max(2, math.ceil(length / 1.5 - 1e-9) + 1)


# Ref: the panggau / pantar of the Iban ruai ("usually covered by a raised platform", Sather; the unmarried men's
# sleeping place) and the Kelabit tawa' bench: a raised plank or split-bamboo top 0.2-0.7 m up and 0.8-3 m deep on
# cross bearers over short posts, a front edge beam, a backrest rail on the posts along the wall, a rattan mat
# (tikai) spread on it and another rolled up.
def _pantar(m, v):
    L, D, Hs, back, w = v["length"], v["depth"], v["height"], v["back"], v["slat"]
    rng = np.random.default_rng(53)
    n = pantar_posts(L)
    xs = np.linspace(-L / 2 + 0.04, L / 2 - 0.04, n)
    ts, bh = 0.025, 0.08
    zb = Hs - ts - bh / 2
    yf, yb = -D / 2 + 0.04, D / 2 - 0.04
    for x in xs:
        for y in (yf, yb):
            m.add(sw.BELIAN, *_bar((x, y, 0.0), (x, y, Hs - ts - bh), _chamfered(0.08, 0.08), up=Y), piece="posts")
        m.add(sw.BELIAN, *_bar((x, -D / 2 + 0.01, zb), (x, D / 2 - 0.01, zb), _chamfered(0.06, bh), up=Z),
              piece="bearers")
    mid = [x for x in np.arange(-L / 2 + 0.75, L / 2 - 0.3, 0.75)]  # extra bearers between the posts
    for x in mid:
        if min(abs(x - xs)) > 0.2:
            m.add(sw.BELIAN, *_bar((x, -D / 2 + 0.09, zb), (x, D / 2 - 0.09, zb), _chamfered(0.05, bh), up=Z),
                  piece="bearers")
    sup = np.sort(np.concatenate([xs, mid]))
    sec = "half" if w < 0.06 else "plank"
    ys = _slat_rows(m, -L / 2, L / 2, -D / 2 + 0.085, D / 2, Hs, w, 0.008, ts if sec == "plank" else 0.016, sup,
                    rng, sw.BELIAN if sec == "plank" else sw.BAMBOO, "slats", sec=sec)
    zf = Hs + 0.025 - 0.06  # the front edge beam stands a little proud as a lip
    m.add(sw.BELIAN, *_bar((-L / 2, yf, zf), (L / 2, yf, zf), _chamfered(0.08, 0.12), up=Z), piece="edge beam")
    # its lip, rebated over the first slat so no gap shows between them
    l0, l1 = yf + 0.02, ys[0] - w / 2 + 0.015
    m.add(sw.BELIAN, *_bar((-L / 2, (l0 + l1) / 2, Hs + 0.012), (L / 2, (l0 + l1) / 2, Hs + 0.012),
                           _chamfered(l1 - l0, 0.026), up=Z), piece="edge beam")
    for x in xs:
        _wrap(m, (x, yf, zf - 0.08), Z, 0.05, turns=3)
    if back > 0.01:
        for x in xs:
            m.add(sw.BELIAN, *_bar((x, yb, Hs - ts), (x, yb, Hs + back), _chamfered(0.07, 0.07), up=Y),
                  piece="backrest")
        for zz, rr in ((Hs + back - 0.04, 0.032), (Hs + 0.5 * back, 0.026)):
            m.add(sw.BELIAN, *_rod((-L / 2, yb - 0.035 - rr, zz), (L / 2, yb - 0.035 - rr, zz), rr, n=12),
                  piece="backrest")
            for x in xs:
                _xlash(m, (x, yb, zz), Z, 0.04, (x, yb - 0.035 - rr, zz), X, rr)
    # a rattan mat spread out, its edges bound, and another rolled up at the far end
    mx0, mx1 = -L / 2 + 0.25, min(L / 2 - 1.0, -L / 2 + 0.25 + 2.2)
    my0, my1 = -D / 2 + 0.2, min(D / 2 - 0.15, -D / 2 + 0.2 + 1.9)
    if mx1 - mx0 > 0.4 and my1 - my0 > 0.4:
        m.add(sw.RATTAN, *ds.block(mx0, my0, Hs + 0.001, mx1, my1, Hs + 0.004), piece="mat")
        # plaited strips: the long ones, and every other cross strip riding over them
        for y in np.arange(my0 + 0.03, my1 - 0.02, 0.06):
            m.add(sw.RATTAN, *ds.block(mx0 + 0.02, y - 0.013, Hs + 0.003, mx1 - 0.02, y + 0.013, Hs + 0.0065),
                  piece="mat")
        for x in np.arange(mx0 + 0.06, mx1 - 0.04, 0.12):
            m.add(sw.RATTAN, *ds.block(x - 0.013, my0 + 0.02, Hs + 0.005, x + 0.013, my1 - 0.02, Hs + 0.0085),
                  piece="mat")
        for a_, b_ in (((mx0, my0), (mx1, my0)), ((mx0, my1), (mx1, my1)), ((mx0, my0), (mx0, my1)),
                       ((mx1, my0), (mx1, my1))):
            m.add(sw.RATTAN, *_rod((*a_, Hs + 0.005), (*b_, Hs + 0.005), 0.006, n=6), piece="mat")
    xr = L / 2 - 0.45
    rl = min(0.9, D * 0.6)
    roll = [(0.03, -rl / 2), (0.075, -rl / 2), (0.075, rl / 2), (0.03, rl / 2)]
    m.add(sw.RATTAN, *_lathe_at(roll, (xr, 0.0, Hs + 0.075), Y, 18), piece="mat")
    for f in (-0.3, 0.3):
        m.add(sw.RATTAN, *_lathe_at([(0.074, -0.01), (0.082, 0.0), (0.074, 0.01)], (xr, f * rl, Hs + 0.075), Y, 18),
              piece="lashings")



# =========================================================================== the hearth with its smoking racks
HEARTH_GAP = 0.6  # m between hearths in a row


def _rough(VF, rng, amount: float):
    """A closed piece with its points pushed in or out a little (a rough stone), still closed."""
    V, F = VF
    c = V.mean(axis=0)
    d = V - c
    k = 1.0 + rng.uniform(-amount, amount, len(V))
    return _outward(c + d * k[:, None], F)


# Ref: the Iban bilik hearth and the Kelabit dapur (Bario Asal Lembaa, 22 doors, "each family has a hearth"): an
# earth-filled firebox (entilang) in a timber frame, 0.8-2.5 m by 0.6-2 m and 0.2-0.4 m deep; three hearth stones
# (batuh tetel) hold the pot ("the stones prevent fire spreading ... to the floorboard", Dayak Daily); above it 1-3
# tiers of slatted bamboo racks (para) on corner posts, the upper "stacked with firewood", the lower for smoking.
def _hearth(m, v):
    W, Dp, tiers, top, count = v["width"], v["depth"], int(round(v["tiers"])), v["top"], int(round(v["count"]))
    rng = np.random.default_rng(61)
    total = count * W + (count - 1) * HEARTH_GAP
    hb, pt = 0.3, 0.05  # the box's height and its planks' thickness
    for i in range(count):
        cx = -total / 2 + W / 2 + i * (W + HEARTH_GAP)
        # the box: base board, four planks with bevelled top edges and cleats in the corners
        m.add(sw.BELIAN, *ds.block(cx - W / 2 + pt, -Dp / 2 + pt, 0.0, cx + W / 2 - pt, Dp / 2 - pt, 0.03),
              piece="box")
        sec = np.asarray(_chamfered(pt, hb, 0.012))
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *_bar((cx - W / 2, sy * (Dp / 2 - pt / 2), hb / 2), (cx + W / 2, sy * (Dp / 2 - pt / 2),
                                                                             hb / 2), sec, up=Z), piece="box")
        for sx in (-1.0, 1.0):
            m.add(sw.BELIAN, *_bar((cx + sx * (W / 2 - pt / 2), -Dp / 2 + pt + 0.002, hb / 2),
                                   (cx + sx * (W / 2 - pt / 2), Dp / 2 - pt - 0.002, hb / 2), sec, up=Z), piece="box")
            for sy in (-1.0, 1.0):
                x0, y0 = cx + sx * (W / 2 - pt), sy * (Dp / 2 - pt)
                m.add(sw.BELIAN, *ds.block(x0, y0, 0.03, x0 - sx * 0.05, y0 - sy * 0.05, hb - 0.04), piece="box")
        # packed clay with the ash bed, three stones, firewood pushed in and the pot
        zc = hb - 0.03
        m.add(ds.SOIL, *ds.block(cx - W / 2 + pt + 0.001, -Dp / 2 + pt + 0.001, 0.03, cx + W / 2 - pt - 0.001,
                                 Dp / 2 - pt - 0.001, zc), piece="clay")
        m.add(ASH, *ds._ellipsoid(cx, 0.0, zc, 0.3 * W, 0.3 * Dp, 0.022, 20, 6), piece="ash")
        rs = min(0.2, 0.14 * min(W, Dp) + 0.05)
        for k in range(3):
            q = math.pi / 2 + 2 * math.pi * k / 3
            st = ds._ellipsoid(cx + rs * math.cos(q), rs * math.sin(q), zc + 0.05, 0.08, 0.07, 0.085, 14, 8)
            m.add(sw.GRANITE, *_rough(st, rng, 0.12), piece="stones")
        for k in range(4):
            q = math.pi / 6 + 2 * math.pi * k / 3.6 + float(rng.uniform(-0.2, 0.2))
            d = np.array([math.cos(q), math.sin(q), 0.0])
            a = np.array([cx, 0.0, zc + 0.03]) + d * min(0.45 * W, 0.45 * Dp)
            b = np.array([cx, 0.0, zc + 0.04]) + d * 0.07
            m.add(sw.BARK, *_rod(a, b + d * 0.04, 0.03, 0.028, 10), piece="firewood")
            m.add(sw.MOTIF_BLACK, *_rod(b + d * 0.045, b, 0.027, 0.02, 10), piece="embers")
        pr = min(0.17, 0.08 * W + 0.06)
        zp = zc + 0.11
        prof = [(0.0, 0.0), (0.55 * pr, 0.005), (0.9 * pr, 0.04 * pr / 0.15), (pr, 0.4 * pr), (0.97 * pr, 0.75 * pr),
                (0.85 * pr, 0.88 * pr), (0.9 * pr, 0.95 * pr), (0.92 * pr, pr), (0.0, pr)]
        m.add(sw.CAST_IRON, *ds._moved(sw.lathe(prof, 28), cx, 0.0, zp), piece="pot")
        for sx in (-1.0, 1.0):
            m.add(sw.CAST_IRON, *_loop((cx + sx * 0.97 * pr, 0.0, zp + 0.8 * pr), X, Z, 0.03, 0.025, 0.006, 10, 4),
                  piece="pot")
        lid = [(0.0, pr), (0.88 * pr, pr), (0.88 * pr, pr + 0.012), (0.3 * pr, pr + 0.04), (0.0, pr + 0.04)]
        m.add(sw.BELIAN, *ds._moved(sw.lathe(lid, 24), cx, 0.0, zp + 0.001), piece="lid")
        m.add(sw.BELIAN, *ds._moved(sw.lathe([(0.0, 0.0), (0.03, 0.0), (0.035, 0.03), (0.0, 0.035)], 12), cx, 0.0,
                                    zp + pr + 0.039), piece="lid")
        # a low back board against the wall
        m.add(sw.BELIAN, *_bar((cx - W / 2, Dp / 2 + 0.09, 0.0), (cx - W / 2, Dp / 2 + 0.09, 0.55),
                               _chamfered(0.04, 0.12), up=Y), piece="back board")
        m.add(sw.BELIAN, *_bar((cx + W / 2, Dp / 2 + 0.09, 0.0), (cx + W / 2, Dp / 2 + 0.09, 0.55),
                               _chamfered(0.04, 0.12), up=Y), piece="back board")
        m.add(sw.BELIAN, *ds.block(cx - W / 2 + 0.06, Dp / 2 + 0.07, 0.0, cx + W / 2 - 0.06, Dp / 2 + 0.1, 0.5),
              piece="back board")
        if tiers <= 0:
            continue
        # the racks: corner posts, two rails a tier, split bamboo slats on them, all tied with rattan
        px, py = W / 2 + 0.045, Dp / 2 + 0.045
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                m.add(sw.BELIAN, *_bar((cx + sx * px, sy * py, 0.0), (cx + sx * px, sy * py, top + 0.12),
                                       _chamfered(0.07, 0.07), up=Y), piece="posts")
        gapz = min(0.45, (top - 0.85) / max(1, tiers - 1))
        st, sw_ = 0.012, 0.04
        for k in range(tiers):
            zt = top - k * gapz
            zr = zt - st - 0.025
            for sy in (-1.0, 1.0):
                m.add(sw.BAMBOO, *_rod((cx - px - 0.06, sy * (py - 0.06), zr), (cx + px + 0.06, sy * (py - 0.06), zr),
                                       0.025, n=10), piece="rack rails")
                for sx in (-1.0, 1.0):
                    _xlash(m, (cx + sx * px, sy * py, zr), Z, 0.035, (cx + sx * px, sy * (py - 0.06), zr), X, 0.025)
            sx_ = np.arange(cx - W / 2 + 0.03, cx + W / 2 - 0.01, 0.06)
            for j, x in enumerate(sx_):
                S = np.asarray(_half_round(sw_, st, 7))
                S = S - (0.0, S[:, 1].max())
                m.add(sw.BAMBOO, *_bar((x, -py + 0.02, zt), (x, py - 0.02, zt), S, up=Z), piece="rack slats")
                if j % 8 == 0:
                    for sy in (-1.0, 1.0):
                        c = (x, sy * (py - 0.06), zr + 0.012)
                        m.add(sw.RATTAN, *_loop(c, Y, Z, 0.033, 0.04, 0.003, 8, 4), piece="lashings")
            if k == 0:  # split firewood stacked on the top rack
                for j in range(min(9, int(Dp / 0.12))):
                    y = -py + 0.12 + j * (2 * py - 0.24) / max(1, min(9, int(Dp / 0.12)) - 1)
                    ln = W * float(rng.uniform(0.7, 0.95))
                    x0 = cx - ln / 2 + float(rng.uniform(-0.05, 0.05))
                    m.add(sw.BARK, *_rod((x0, y, zt + 0.035), (x0 + ln, y + float(rng.uniform(-0.03, 0.03)),
                                                                 zt + 0.035), 0.035, 0.032, 7), piece="firewood")
            if k == tiers - 1 and zt > 1.1:  # smoked things hung under the lowest rack in rattan baskets
                for f in (-0.25, 0.25):
                    bx = cx + f * W
                    m.add(sw.RATTAN, *_rod((bx, 0.0, zr - 0.4), (bx, 0.0, zr), 0.004, n=6), piece="lashings")
                    prof = [(0.03, zr - 0.62), (0.11, zr - 0.6), (0.13, zr - 0.5), (0.12, zr - 0.42), (0.1, zr - 0.42),
                            (0.11, zr - 0.5), (0.095, zr - 0.585), (0.03, zr - 0.6)]
                    m.add(sw.RATTAN, *ds._moved(sw.lathe(prof, 16), bx, 0.0), piece="baskets")



# =========================================================================== the painted shield
SHIELD_T = 0.022  # m: the shield board's thickness


def shield_outline(H: float, W: float) -> Polygon:
    """A terabai's outline in (x, z): long, slightly bulging sides, pointed at both ends with a short tongue."""
    zs = np.linspace(0.2 * H, 0.8 * H, 9)
    side = 0.5 * W * (1.0 - 0.04 * ((zs - 0.5 * H) / (0.3 * H)) ** 2)
    right = [(0.0, 0.0), (0.05 * W, 0.035 * H), (0.08 * W, 0.04 * H)] + list(zip(side, zs)) + \
        [(0.08 * W, 0.96 * H), (0.05 * W, 0.965 * H), (0.0, H)]
    left = [(-x, z) for x, z in reversed(right[1:-1])]
    return Polygon(right + left)


SHIELD_RIDGE = 0.012  # m: how far the middle ridge, carved from the board, stands proud of its facets
SHIELD_RELIEF = 0.005  # m: how far the carved eyes, fangs, nose and brows stand out under the paint


def _ridge_w(W: float) -> float:
    return 0.03 * W  # half the width of the middle ridge


def _shield_breaks(W: float) -> list:
    r = _ridge_w(W)
    return [-W / 2 - 0.01, -W / 4, -r, 0.0, r, W / 4, W / 2 + 0.01]


def _shield_back(W: float, c: float):
    """The back face's y at x (the front is SHIELD_T further out): four flat facets bowed out by *c* in the middle
    (the flat planes "meet to form a longitudinal median ridge", Penn Museum), the ridge itself a crease carved
    from the board standing SHIELD_RIDGE proud of them."""
    r = _ridge_w(W)
    on = -c + 0.45 * c * r / (W / 4)  # the facets' y at the ridge's edges
    xs = np.array([-W / 2, -W / 4, -r, 0.0, r, W / 4, W / 2])
    ys = np.array([0.0, -0.55 * c, on, -c - SHIELD_RIDGE, on, -0.55 * c, 0.0])
    return lambda x: np.interp(x, xs, ys)


def _on_shield(m, colour, geom, W, c, d0, d1, piece):
    """*geom* (in (x, z)) laid on the shield's facets from d0 to d1 out of its front face."""
    back = _shield_back(W, c)
    br = _shield_breaks(W)
    geom = shapely.make_valid(geom.simplify(TOL)).buffer(0)
    if geom.is_empty:
        return
    lo, hi = geom.bounds[1], geom.bounds[3]
    zs = np.linspace(lo - 1e-3, hi + 1e-3, max(2, int((hi - lo) / 0.05) + 2))  # small cells: drawn in order
    for xa, xb in zip(br[:-1], br[1:]):
        cells = [geom.intersection(box(xa, za, xb, zb)) for za, zb in zip(zs[:-1], zs[1:])]
        for poly in [q for c in cells for q in _polygons(c, 1e-8)]:
            V, F = ds.front_profile(poly, -(SHIELD_T + d1), -(SHIELD_T + d0))
            V = V.copy()
            V[:, 1] += back(V[:, 0])
            m.add(colour, V, F, piece=piece)


def _fang(p0, c, p1, w0: float, n: int = 16) -> Polygon:
    """A tusk from its root p0 (w0 wide) bending towards c to its point p1."""
    P = _quad(p0, c, p1, n)
    d = np.gradient(P, axis=0)
    N = np.column_stack([-d[:, 1], d[:, 0]]) / np.linalg.norm(d, axis=1)[:, None]
    hw = 0.5 * w0 * (1.0 - np.linspace(0.0, 1.0, n)) ** 0.8
    return Polygon(np.vstack([P + N * hw[:, None], (P - N * hw[:, None])[::-1]])).buffer(0)


def _curl(cx, cz, r, turns, start, sense, w, n=36) -> Polygon:
    """A spiral line (an aso curl) of radius r round (cx, cz) winding inwards."""
    return _line(_spiral(cx, cz, r, 0.12 * r, turns, start=start, n=n, sense=sense), w)


def _shield_face(H, W) -> dict:
    """The fanged spirit face (udo') of a Kenyah / Kayan kelebit, colour by colour, drawn in (x, z): huge round
    eyes in black and red rings with spiral pupils and curled corners, scroll brows, a nose ending in two spiral
    nostrils, a wide red mouth with a double row of teeth and four long tusks reaching past the lips (two down, two
    up), red cheek curls, a dotted border; mirrored aso scroll fields fill the board above and below. Also gives the
    parts carved in relief under the paint ("relief") and the mouth, fangs and eyes on their own."""
    a, zc, hh = W / 2, 0.5 * H, 0.2 * H  # half the width, the face's middle and half its height
    t = np.linspace(0.0, 2 * math.pi, 72, endpoint=False)
    e = 2 / 2.6
    face = Polygon(np.column_stack([0.92 * a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e,
                                    zc + hh * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e]))
    black, red, yellow, white_top, relief, eyes, fangs = [face.exterior.buffer(0.022 * a, 4)], [], [], [], [], [], []
    for k in range(18):  # the dotted border round the face
        q = 2 * math.pi * (k + 0.5) / 18
        yellow.append(Point(1.06 * 0.92 * a * np.sign(math.cos(q)) * abs(math.cos(q)) ** e,
                            zc + 1.07 * hh * np.sign(math.sin(q)) * abs(math.sin(q)) ** e).buffer(0.026 * a, 10))
    for sx in (-1.0, 1.0):
        # the eye: black rim, red ring, a thin black ring, white, a spiral pupil
        ex, ez, R = sx * 0.42 * a, zc + 0.22 * hh, 0.36 * a
        disc = Point(ex, ez).buffer(R, 48)
        eyes.append(disc)
        relief.append(disc)
        black.append(disc.difference(Point(ex, ez).buffer(0.85 * R, 48)))
        red.append(Point(ex, ez).buffer(0.85 * R, 48).difference(Point(ex, ez).buffer(0.66 * R, 48)))
        black.append(Point(ex, ez).buffer(0.66 * R, 48).difference(Point(ex, ez).buffer(0.6 * R, 48)))
        black.append(_line(_spiral(ex, ez, 0.5 * R, 0.05 * R, 2.25, start=math.pi / 2, n=60, sense=sx), 0.075 * R))
        red.append(Point(ex, ez).buffer(0.09 * R, 12))
        # the curled outer corner of the eye
        corner = _quad((ex + sx * 0.8 * R, ez - 0.55 * R), (sx * 0.86 * a, ez - 0.75 * R), (sx * 0.8 * a, zc - 0.1 * hh), 10)
        black.append(_line(corner, 0.035 * a))
        black.append(_curl(sx * 0.74 * a, zc - 0.16 * hh, 0.09 * a, 1.3, 0.0 if sx > 0 else math.pi, sx, 0.03 * a))
        # the brow: a thick scroll from the middle over the eye, ending in a curl
        brow = np.vstack([_quad((sx * 0.06 * a, zc + 0.5 * hh), (sx * 0.4 * a, zc + 0.9 * hh),
                                (sx * 0.74 * a, zc + 0.58 * hh), 14),
                          _spiral(sx * 0.6 * a, zc + 0.56 * hh, 0.14 * a, 0.02 * a, 1.25,
                                  start=0.0 if sx > 0 else math.pi, n=34, sense=-sx)])
        b_line = _line(brow, 0.05 * a)
        black.append(b_line)
        relief.append(b_line.buffer(0.01 * a))
        # the nostril: the nose's side line ending in a spiral, red inside
        nose = np.vstack([[(sx * 0.05 * a, zc + 0.08 * hh)],
                          _spiral(sx * 0.14 * a, zc - 0.13 * hh, 0.09 * a, 0.012 * a, 1.5, start=math.pi / 2, n=32,
                                  sense=-sx)])
        black.append(_line(nose, 0.035 * a))
        red.append(Point(sx * 0.14 * a, zc - 0.13 * hh).buffer(0.05 * a, 16))
        # the cheek curl, red filled
        red.append(Point(sx * 0.78 * a, zc - 0.48 * hh).buffer(0.1 * a, 20))
        black.append(_curl(sx * 0.78 * a, zc - 0.48 * hh, 0.13 * a, 1.6, math.pi / 2, sx, 0.03 * a))
        # the chin scrolls
        black.append(_curl(sx * 0.16 * a, zc - 0.86 * hh, 0.08 * a, 1.3, 0.0 if sx > 0 else math.pi, -sx, 0.028 * a))
    relief.append(Polygon([(-0.08 * a, zc + 0.1 * hh), (0.08 * a, zc + 0.1 * hh), (0.26 * a, zc - 0.22 * hh),
                           (-0.26 * a, zc - 0.22 * hh)]))
    # the mouth with its double row of teeth and four tusks
    mz0, mz1, mw = zc - 0.69 * hh, zc - 0.35 * hh, 0.6 * a
    rr = 0.4 * (mz1 - mz0)
    mouth = box(-mw + rr, mz0 + rr, mw - rr, mz1 - rr).buffer(rr, 8)
    red.append(mouth)
    black.append(mouth.exterior.buffer(0.025 * a, 4))
    relief.append(mouth.buffer(0.03 * a))
    for x in np.linspace(-0.5 * mw, 0.5 * mw, 8):
        tw, th_ = 0.07 * a, 0.08 * hh
        white_top.append(Polygon([(x - tw, mz1), (x + tw, mz1), (x, mz1 - th_)]))
        white_top.append(Polygon([(x - tw, mz0), (x + tw, mz0), (x, mz0 + th_)]))
    for sx in (-1.0, 1.0):
        fangs.append(_fang((sx * 0.42 * a, mz1 + 0.02 * hh), (sx * 0.38 * a, mz0 - 0.05 * hh),
                           (sx * 0.62 * a, zc - 0.94 * hh), 0.17 * a))
        fangs.append(_fang((sx * 0.2 * a, mz0 - 0.02 * hh), (sx * 0.2 * a, mz1 + 0.05 * hh),
                           (sx * 0.34 * a, zc - 0.17 * hh), 0.15 * a))
    for f in fangs:
        white_top.append(f)
        black.append(f.exterior.buffer(0.011 * a, 3))
        relief.append(f.buffer(0.012 * a))
    fields = [_shield_scrolls(H, W, (0.05 * H, zc - hh - 0.02 * H)),
              _shield_scrolls(H, W, (zc + hh + 0.02 * H, 0.95 * H))]
    return {"ground": face, "black": black + [g for f in fields for g in f["black"]],
            "white": [g for f in fields for g in f["white"]], "white_top": white_top,
            "red": red + [g for f in fields for g in f["red"]], "yellow": yellow + [g for f in fields for g in f["yellow"]],
            "relief": relief + [g for f in fields for g in f["relief"]], "mouth": mouth, "fangs": fangs, "eyes": eyes}


def _half_width(H, W, z) -> float:
    """Half the shield's width at height z."""
    cut = shield_outline(H, W).intersection(LineString([(-W, z), (W, z)]))
    return 0.0 if cut.is_empty else cut.bounds[2]


def _shield_scrolls(H, W, span) -> dict:
    """Mirrored, interlocking aso scrolls filling the board between z0 and z1, row by row (each row turned over from
    the last): a big spiral eye with a sweeping tail to the middle line, three hook-and-eye spurs on its back and a
    small kelawit curl at the edge; red in the spiral eyes, yellow at the spurs' tips, a white line down the middle.
    Lists of shapes by colour ("black", "white", "red", "yellow") and the spirals carved in relief ("relief")."""
    z0, z1 = span
    out = {"black": [], "white": [], "red": [], "yellow": [], "relief": []}
    rows = max(1, int(round((z1 - z0) / (0.13 * H))))
    hz = (z1 - z0) / rows
    for k in range(rows):
        zm = z0 + (k + 0.5) * hz
        hw = 0.86 * min(_half_width(H, W, zm - 0.3 * hz), _half_width(H, W, zm + 0.3 * hz))
        if hw < 0.04:
            continue
        fl = 1.0 if k % 2 == 0 else -1.0  # every other row turned over, so the scrolls interlock
        r = min(0.4 * hw, 0.42 * hz)
        for sx in (-1.0, 1.0):
            cx, cz = sx * 0.52 * hw, zm + fl * 0.08 * hz
            eye = _spiral(cx, cz, r, 0.12 * r, 1.7, start=-fl * math.pi / 2, n=48, sense=sx * fl)
            tail = _quad((sx * 0.03 * hw, zm - fl * 0.46 * hz), (sx * 0.1 * hw, zm - fl * 0.05 * hz), eye[0], 12)
            out["black"].append(_line(np.vstack([tail, eye[1:]]), 0.13 * r))
            out["red"].append(Point(cx, cz).buffer(0.95 * r, 32))  # the spiral eye filled red between its lines
            out["relief"].append(Point(cx, cz).buffer(1.06 * r, 32))
            for q in (0.15, 0.85, 1.55):  # the spurs along its back
                ang = fl * (math.pi / 2 - sx * q)
                px, pz = cx + 1.25 * r * math.cos(ang), cz + 1.25 * r * math.sin(ang)
                out["black"].append(_curl(px, pz, 0.24 * r, 1.0, ang + math.pi, sx * fl, 0.07 * r, 18))
                out["yellow"].append(Point(cx + 1.55 * r * math.cos(ang), cz + 1.55 * r * math.sin(ang))
                                     .buffer(0.07 * r, 8))
            out["black"].append(_curl(sx * 0.9 * hw, zm - fl * 0.32 * hz, 0.12 * hw, 1.1, math.pi / 2, -sx * fl,
                                      0.025 * hw, 20))
            out["red"].append(Point(sx * 0.9 * hw, zm + fl * 0.34 * hz).buffer(0.035 * hw, 10))
        out["white"].append(box(-0.012 * W, zm - 0.48 * hz, 0.012 * W, zm + 0.48 * hz))
    return out


def _one_shield(m, H, W, c, motif, tufts, rng):
    outline = shield_outline(H, W)
    back = _shield_back(W, c)
    _on_shield(m, sw.TIMBER_LIGHT, outline, W, c, -SHIELD_T, 0.0, "shield")  # its middle ridge carved in the board
    inner = outline.buffer(-0.012 * W)
    bands = (0.13 * H, 0.28 * H, 0.72 * H, 0.87 * H)
    for zb in bands:  # rattan bands bound across against splitting
        band = box(-W, zb - 0.008, W, zb + 0.008).intersection(outline.buffer(0.002))
        _on_shield(m, sw.RATTAN, band, W, c, -0.001, 0.006, "rattan bands")
        for x in np.linspace(-0.4 * W, 0.4 * W, 9):  # the stitches where the rattan passes through
            st = box(x - 0.006, zb - 0.012, x + 0.006, zb + 0.012).intersection(outline)
            _on_shield(m, sw.RATTAN, st, W, c, 0.005, 0.008, "rattan bands")
    if motif == 1:
        f = _shield_face(H, W)
    elif motif == 2:
        f = _shield_scrolls(H, W, (0.06 * H, 0.94 * H))
        f["white_top"] = []
    else:
        f = None
    if f is not None:
        used = shapely.unary_union([box(-W, zb - 0.013, W, zb + 0.013) for zb in bands])
        relief = shapely.unary_union(f["relief"]).intersection(inner).difference(used)
        _on_shield(m, sw.TIMBER_LIGHT, relief, W, c, 0.0, SHIELD_RELIEF, "carved relief")
        rim = inner.difference(inner.buffer(-0.02 * W))  # a black border round the painted board
        # fills first, then the black outlines laid over them, all on the relief where it stands proud
        layers = [("white", sw.MOTIF_WHITE, [inner], 0.0, 0.0012),
                  ("red", sw.MOTIF_RED, f["red"], 0.0006, 0.0022),
                  ("yellow", sw.MOTIF_YELLOW, f["yellow"], 0.0006, 0.0022),
                  ("white", sw.MOTIF_WHITE, f["white"] + f["white_top"], 0.0006, 0.0026),
                  ("black", sw.MOTIF_BLACK, f["black"] + [rim], 0.0006, 0.0034)]
        for word, colour, geoms, d0, d1 in layers:
            g = shapely.unary_union(geoms).intersection(inner).difference(used)
            _on_shield(m, colour, g.difference(relief), W, c, d0, d1, f"{word} paint")
            _on_shield(m, colour, g.intersection(relief), W, c, SHIELD_RELIEF + d0, SHIELD_RELIEF + d1,
                       f"{word} paint")
    if tufts:  # dyed hair tufts in rows down both sides and across the ends
        spots = [(sx * 0.34 * W, z) for z in np.arange(0.12 * H, 0.89 * H, 0.06 * H) for sx in (-1.0, 1.0)]
        spots += [(x, z) for z in (0.06 * H, 0.94 * H) for x in (-0.05 * W, 0.05 * W)]
        for x, z in spots:
            y = float(back(x)) - SHIELD_T
            for k in range(3):
                dx = float(rng.uniform(-0.012, 0.012))
                L = float(rng.uniform(0.06, 0.09))
                m.add(HAIR, *_rod((x + (k - 1) * 0.006, y + 0.002, z), (x + dx + (k - 1) * 0.01, y - 0.012, z - L),
                                  0.007, 0.0015, 6), piece="tufts")


# Ref: Iban terabai / Kenyah-Kayan kelebit shields (Pitt Rivers 1934.25.9: 1370 x 469 mm, 103 mm deep, a face design
# in the centre; 1884.30.36: 1185 x 400 mm; Penn Museum: "a face with large fangs done in red and black", flat planes
# meeting in "a longitudinal median ridge"; Horniman: "pointed at both ends"; rattan bands bound across; rows of
# hair tufts on the kelebit bok; Vatican Anima Mundi Kenyah shield: a central face with "huge circular eyes and a
# double row of fang-like teeth", aso at apex and base; V&A: "tusked masks set within scrolls in black and red";
# Pitt Rivers: Kenyah shields painted "usually in white, red and black"): pointed both ends, bowed across, a middle
# ridge carved from the board with the paint running over it, painted. Its sizes start at a Kenyah shield's
# (1.3 x 0.52 m).
def _shield(m, v):
    H, W, c, motif = v["height"], v["width"], v["curve"], int(round(v["motif"]))
    ang, tufts = math.radians(v["angle"]), int(round(v["tufts"]))
    rng = np.random.default_rng(71)
    if ang < math.radians(0.5):
        _one_shield(m, H, W, c, motif, tufts, rng)
        return
    out = []
    for turn, dy in ((ang / 2, 0.0), (-ang / 2, -(c + SHIELD_T + 0.01))):
        mm = ds._Mesh()
        _one_shield(mm, H, W, c, motif, tufts, rng)
        cs, sn = math.cos(turn), math.sin(turn)
        for (colour, piece), (vs, fs) in mm.groups.items():
            V, F = np.vstack(vs), np.vstack(fs)
            x, z = V[:, 0].copy(), V[:, 2] - H / 2
            V[:, 0], V[:, 2] = cs * x - sn * z, sn * x + cs * z + H / 2
            V[:, 1] += dy
            out.append((colour, V, F, piece))
    lift = -min(V[:, 2].min() for _c, V, _F, _p in out)
    for colour, V, F, piece in out:
        m.add(colour, V + (0.0, 0.0, lift), F, piece=piece)



# =========================================================================== the prop-up roof hatch
def _moved_mesh(m, mm, fn):
    """Every part of the mesh *mm* put into *m* with its points mapped by *fn* (which must keep closed pieces facing
    out: a turn, a shift)."""
    for (colour, piece), (vs, fs) in mm.groups.items():
        m.add(colour, fn(np.vstack(vs)), np.vstack(fs), piece=piece)


def hatch_lift(length: float, open_deg: float) -> float:
    """How far a hatch *length* long, opened *open_deg* on its hinge, lifts its lower edge off the roof."""
    return length * math.sin(math.radians(open_deg))


HATCH_S0 = 0.8  # m of roof below the opening
HATCH_FR = 0.022  # m: the radius of the hatch frame's poles


def _hatch_frame(length: float):
    """(hy, hz, foot): the hinge line's (s, n) and the prop's foot (s, n) on the lower trimmer's top, in the roof's
    own frame (s up the slope, n out of the roof) of a hatch *length* long."""
    sh = HATCH_S0 + length
    return sh - HATCH_FR, -0.03 - 2 * HATCH_FR + 0.004, np.array([HATCH_S0 - 0.07, -0.04])


def _side_pole(length: float, th: float, u):
    """(s, n) of the underside of the hatch's side pole *u* down from the hinge, the hatch opened *th* radians."""
    hy, hz, _f = _hatch_frame(length)
    dn = (-0.03 - HATCH_FR) - hz
    u = np.asarray(u, float)
    return np.stack([hy - u * math.cos(th) + dn * math.sin(th), hz + u * math.sin(th) + dn * math.cos(th)], -1)


def _hatch_prop(length: float, open_deg: float, prop: float) -> tuple:
    """(angle, prop length, u): how far the hatch opens, how long its prop is and how far down from the hinge it
    meets the side pole. The prop stands on the lower trimmer and holds the side pole as near its lower end as its
    length allows; a prop too short for *open_deg* holds the hatch lower, one longer than the hatch can take (only on
    a short hatch at a small angle) is cut to the longest that fits."""
    if open_deg < 2.0:
        return float(open_deg), float(prop), 0.0
    _hy, _hz, foot = _hatch_frame(length)
    us = np.linspace(0.3 * length, length - HATCH_FR - 0.05, 300)

    def dist(th):
        return np.linalg.norm(_side_pole(length, th, us) - foot, axis=1)

    th = math.radians(open_deg)
    D = dist(th)
    if D.min() > prop:  # too short to hold it this high: it opens only as far as the prop reaches
        lo, hi = 0.0, th
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if dist(mid).min() <= prop else (lo, mid)
        th = lo
        D = dist(th)
    if D.max() < prop:
        i = int(np.argmax(D))
        return math.degrees(th), float(D[i]), float(us[i])
    k = np.nonzero((D[:-1] - prop) * (D[1:] - prop) <= 0)[0][-1]  # the crossing nearest the lower end
    f = (prop - D[k]) / (D[k + 1] - D[k]) if D[k + 1] != D[k] else 0.0
    return math.degrees(th), float(prop), float(us[k] + f * (us[k + 1] - us[k]))


def hatch_prop(length: float, open_deg: float, prop: float) -> tuple:
    """(angle, prop length): how far a hatch *length* long, asked to open *open_deg*, opens on a prop *prop* long,
    and how long the prop is drawn (the slider's length unless the hatch is too short to take it)."""
    angle, plen, _u = _hatch_prop(length, open_deg, prop)
    return angle, plen


def _thatch_rows(m, x0, x1, s_lo, s_hi, T, rng, piece, colour=sw.ATAP, cut=None, pl=0.55):
    """Rows of atap panels (nipa leaves folded over a lath) in the roof's own (x, s up the slope, n out of it):
    laths every so often from s_lo to s_hi (the last right at s_hi), each panel a wedge hanging *pl* down the slope,
    thin at its lath and thick at its butt, lying on the rows below so the layers build up to *T*; its butt ends in
    two staggered fringes of ragged leaf tips. The bottom (eave) row lies flat on the laths and is the full *T* thick
    at its butt. *cut*: (xa, xb, sa, sb) leaves the rows whose laths fall in sa..sb open between xa and xb."""
    layers = min(8.0, max(2.0, T / 0.02))
    rs = pl / layers
    base, t0, tb = 0.016, 0.006, 0.5 * T
    alpha = (T - tb) / pl  # how far a row tilts out of the roof down its length
    out = ([], [], [0])  # gathered and added at once (many small pieces)
    rows = list(np.arange(s_lo + 0.6 * pl, s_hi + 1e-9, rs))
    if not rows or rows[-1] < s_hi - 0.005:
        rows.append(s_hi)  # the top row runs right up to the ridge (or the hinge)
    for i, s in enumerate(rows):
        if i == 0:
            def lower(d): return 0.0 * d
            def thick(d): return t0 + (T - t0) * d / pl
        else:
            def lower(d): return alpha * d
            def thick(d): return t0 + (tb - t0) * d / pl

        def wedge(poly, k0, k1, s=s, lower=lower, thick=thick):
            V, F = ds.extrude(poly, X, Y, k0, k1)  # (x, d down from the lath, k through the panel)
            d, k = V[:, 1].copy(), V[:, 2].copy()
            V, F = _outward(np.column_stack([V[:, 0], s - d, base + lower(d) + k * thick(d)]), F)
            out[0].append(V)
            out[1].append(F + out[2][0])
            out[2][0] += len(V)

        spans = [(x0, x1)]
        if cut is not None and cut[2] < s <= cut[3]:
            spans = [(x0, cut[0]), (cut[1], x1)]
        for a, b in spans:
            if b - a < 0.05:
                continue
            xs = np.append(np.arange(a, b, 0.035), b)
            bottom = [(x, pl + float(rng.uniform(-0.03, 0.01))) for x in xs[::-1]]
            wedge(Polygon([(a, 0.0), (b, 0.0)] + bottom), 0.0, 1.0)
            # the leaf tips: a long lower fringe and a shorter upper one, staggered
            for k0, k1, l0, l1, off in ((0.0, 0.55, 0.03, 0.08, 0.0), (0.45, 1.0, 0.01, 0.05, 0.5)):
                tips = []
                for x in np.arange(a + 0.02 + off * 0.04, b - 0.015, 0.04):
                    hw = 0.021 * float(rng.uniform(1.0, 1.25))  # wide enough to join at their bases
                    tip = pl + float(rng.uniform(l0, l1))
                    tips.append(Polygon([(x - hw, pl - 0.04), (x + hw, pl - 0.04),
                                         (x + float(rng.uniform(-0.01, 0.01)), tip)]))
                if tips:
                    for poly in _polygons(shapely.unary_union(tips).simplify(TOL), 1e-8):
                        wedge(poly, k0, k1)
            m.add(sw.BAMBOO, *_rod((a, s, 0.008), (b, s, 0.008), 0.008, n=6), piece=piece.replace("thatch", "laths"))
    if out[0]:
        m.add(colour, np.vstack(out[0]), np.vstack(out[1]), piece=piece)


# Ref: prop-up roof hatches of older Iban houses on the Skrang and Lemanak, Kelabit (Bario Asal Lembaa) and Kayan
# longhouses: a 0.6-2.5 m section of the roof in a light pole frame hinged with rattan at its top edge and propped
# open with a pole to let light and smoke out ("smoke ... filtering through the centre of the loft", Sather; Brusu
# longhouses "have no windows" and rely on roof openings that "can be opened and closed", Borneo Engineering 2018);
# it carries the same atap thatch (nipa palm-leaf panels folded over laths, layered thick, over battens and rafters)
# as the roof round it. The prop stands on the trimmer across the foot of the opening.
def _roof_hatch(m, v):
    w, ln, pitch, prop, T = v["width"], v["length"], v["pitch"], v["prop"], v["thatch"]
    angle, plen, u = _hatch_prop(ln, v["open"], prop)
    rng = np.random.default_rng(83)
    phi, th = math.radians(pitch), math.radians(angle)
    PW, PL = w + 1.6, ln + 1.8
    s0, fr = HATCH_S0, HATCH_FR
    sh = s0 + ln  # the hinge line
    mm = ds._Mesh()  # drawn in the roof's own (x, s up the slope, n out of the roof)
    # rafters (cut and trimmed round the opening), battens and the headers
    xr = [x for x in np.arange(-PW / 2 + 0.05, PW / 2, 0.55) if abs(x) > w / 2 + 0.12]
    for x in sorted(set(xr) | {-w / 2 - 0.06, w / 2 + 0.06}):
        mm.add(sw.BELIAN, *_rod((x, 0.0, -0.08), (x, PL, -0.08), 0.04, n=12), piece="rafters")
    for x in [x for x in np.arange(-PW / 2 + 0.05, PW / 2, 0.55) if abs(x) <= w / 2 + 0.12]:
        for a, b in ((0.0, s0 - 0.1), (sh + 0.1, PL)):
            mm.add(sw.BELIAN, *_rod((x, a, -0.08), (x, b, -0.08), 0.04, n=12), piece="rafters")
    for sz in (s0 - 0.07, sh + 0.07):
        mm.add(sw.BELIAN, *_bar((-w / 2 - 0.1, sz, -0.08), (w / 2 + 0.1, sz, -0.08), _chamfered(0.06, 0.08)),
               piece="trimmers")
    for sb in np.arange(0.12, PL, 0.25):
        spans = [(-PW / 2, PW / 2)] if not (s0 - 0.02 < sb < sh + 0.02) else [(-PW / 2, -w / 2 - 0.02),
                                                                               (w / 2 + 0.02, PW / 2)]
        for a, b in spans:
            mm.add(sw.BAMBOO, *_rod((a, sb, -0.02), (b, sb, -0.02), 0.018, n=8), piece="battens")
            for x in xr[::2]:
                if a < x < b:
                    _xlash(mm, (x, sb, -0.08), Y, 0.04, (x, sb, -0.02), X, 0.018)
    _thatch_rows(mm, -PW / 2, PW / 2, 0.0, PL, T, rng, "thatch", cut=(-w / 2 - 0.01, w / 2 + 0.01, s0 - 0.05, sh))
    # the hatch: a pole frame with its own battens and thatch, turned up on its hinge
    hm = ds._Mesh()
    for x in (-w / 2 + fr, 0.0, w / 2 - fr):
        hm.add(sw.BAMBOO, *_rod((x, s0, -0.03), (x, sh - fr, -0.03), fr, n=10), piece="hatch frame")
    for sz in (s0 + fr, sh - fr):
        hm.add(sw.BAMBOO, *_rod((-w / 2, sz, -0.03 - 2 * fr + 0.004), (w / 2, sz, -0.03 - 2 * fr + 0.004), fr, n=10),
               piece="hatch frame")
    for sb in np.arange(s0 + 0.12, sh - 0.05, 0.22):
        hm.add(sw.BAMBOO, *_rod((-w / 2 + 0.01, sb, -0.008 + 0.0), (w / 2 - 0.01, sb, -0.008), 0.014, n=8),
               piece="hatch battens")
        for x in (-w / 2 + fr, w / 2 - fr):
            _xlash(hm, (x, sb, -0.03), Y, fr, (x, sb, -0.008), X, 0.014)
    _thatch_rows(hm, -w / 2 - 0.02, w / 2 + 0.02, s0 + 0.1, sh - 0.01, T, rng, "hatch thatch")
    cs, sn = math.cos(th), math.sin(th)
    hy, hz, foot = _hatch_frame(ln)

    def hinge(V):
        V = V.copy()
        ds_, dn = V[:, 1] - hy, V[:, 2] - hz
        V[:, 1], V[:, 2] = hy + ds_ * cs + dn * sn, hz - ds_ * sn + dn * cs
        return V

    _moved_mesh(mm, hm, hinge)
    for x in (-w / 3, w / 3):  # the rattan hinges round the hatch's top pole and the header
        mm.add(sw.RATTAN, *_loop((x, (hy + sh + 0.07) / 2, -0.07), Y, Z, (sh + 0.07 - hy) / 2 + 0.05, 0.05, 0.005),
               piece="lashings")
    xp = w / 2 - fr  # the prop stands under the side pole
    if th > math.radians(2.0) - 1e-9:
        # from the lower trimmer's top up to the underside of the side pole, lashed at both ends
        p0 = np.array([xp, foot[0], foot[1]])
        q = _side_pole(ln, th, u)
        p1 = np.array([xp, q[0], q[1]])
        d = _unit(p1 - p0)
        mm.add(sw.BELIAN, *_rod(p0, p1, 0.02, 0.018, 10), piece="prop")
        pole = np.array([0.0, -cs, sn])  # down the side pole
        _xlash(mm, (xp, s0 - 0.07, -0.08), X, 0.04, p0 + 0.03 * d, d, 0.02)
        _xlash(mm, p1 + np.array([0.0, sn, cs]) * fr, pole, fr, p1 - 0.03 * d, d, 0.019)
    else:  # shut: the prop lies along the hatch
        mm.add(sw.BELIAN, *_rod((w / 2 - 0.12, s0 + 0.1, T + 0.05), (w / 2 - 0.12, s0 + 0.1 + plen, T + 0.05), 0.02,
                                0.018, 10), piece="prop")
    R = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(phi), -math.sin(phi)], [0.0, math.sin(phi), math.cos(phi)]])
    lift = -min((np.vstack(vs) @ R.T)[:, 2].min() for vs, _fs in mm.groups.values())
    _moved_mesh(m, mm, lambda V: V @ R.T + (0.0, -PL * math.cos(phi) / 2, lift))



# =========================================================================== the sungkup memorial hut
def _pierced_panel(pl: float, ph: float, openwork: bool):
    """(the panel, its raised frame, its cut-in grooves) drawn in (s along it, t up), *pl* long and *ph* high:
    pierced through with paired fern spirals and lozenges in a border, or plain."""
    panel = box(-pl / 2, 0.0, pl / 2, ph)
    frame = panel.difference(box(-pl / 2 + 0.025, 0.025, pl / 2 - 0.025, ph - 0.025))
    if not openwork:
        return panel, frame, None
    holes, grooves = [], []
    n = max(1, int(round((pl - 0.05) / max(0.12, ph - 0.05))))
    mw = (pl - 0.05) / n
    r = 0.23 * min(mw, ph - 0.05)
    for k in range(n):
        cx = -pl / 2 + 0.025 + (k + 0.5) * mw
        cz = ph / 2
        holes.append(Polygon([(cx, cz - 1.3 * r), (cx + 0.4 * r, cz), (cx, cz + 1.3 * r), (cx - 0.4 * r, cz)]))
        for sx in (-1.0, 1.0):
            sp = _spiral(cx + sx * 1.05 * r, cz, r, 0.15 * r, 1.2, start=math.pi / 2, n=30, sense=sx)
            holes.append(_line(sp, 0.3 * r))
            grooves.append(_line(_spiral(cx + sx * 1.05 * r, cz, 1.25 * r, 1.0 * r, 0.6, start=-math.pi / 2, n=16,
                                         sense=sx), 0.06 * r))
    inner = box(-pl / 2 + 0.03, 0.03, pl / 2 - 0.03, ph - 0.03)
    return panel.difference(shapely.unary_union(holes).intersection(inner)), frame, \
        shapely.unary_union(grooves).intersection(inner)


def _horn(apex_s, apex_t, sgn, size):
    """One crossed barge board's carved end above a sungkup's apex: a horn curving out and up into a fern scroll,
    drawn in (s across the gable, t up)."""
    stem = _quad((apex_s - sgn * 0.25 * size, apex_t - 0.2 * size), (apex_s + sgn * 0.45 * size, apex_t + 0.4 * size),
                 (apex_s + sgn * 0.6 * size, apex_t + 0.95 * size), 12)
    curl = _spiral(stem[-1][0] - sgn * 0.18 * size, stem[-1][1], 0.18 * size, 0.03 * size, 1.25, start=0.0 if sgn > 0
                   else math.pi, n=30, sense=sgn)
    path = np.vstack([stem, curl])
    return _line(path, 0.1 * size), _line(path[4:-3], 0.025 * size), _line(stem[2:], 0.03 * size)


# Ref: sungkup of the Iban Gawai Antu (Betong, Saratok; UMS "Monumen sungkup"; Penn Museum Saribas roof piece
# "carved with floral designs and painted in yellow, red and blue"): a small ironwood hut over the grave built as
# "a simplified miniature dwelling" on the longhouse plan: four corner posts, sills and plates, carved openwork side
# panels, a little gable roof of belian shingles with crossed carved barge boards; shown empty.
def _sungkup(m, v):
    L, Wd, H, ow = v["length"], v["width"], v["height"], int(round(v["openwork"]))
    rng = np.random.default_rng(97)
    ps = 0.07
    zp = 0.55 * H  # the plates' top
    zr = 0.84 * H  # the ridge's top
    ov, oe = 0.12, 0.1  # the roof's overhang at the gables and the eaves
    px, py = L / 2 - ps / 2, Wd / 2 - ps / 2
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *_bar((sx * px, sy * py, 0.0), (sx * px, sy * py, zp - 0.06), _chamfered(ps, ps, 0.012),
                                   up=Y), piece="posts")
    zs, zm = 0.1, 0.1 + 0.04 + 0.62 * (zp - 0.2)  # the sills' and the mid rails' middles
    sec = _chamfered(0.05, 0.07, 0.01)
    for z, piece in ((zs, "sills"), (zm, "rails")):
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *_bar((-px + ps / 2, sy * py, z), (px - ps / 2, sy * py, z), sec), piece=piece)
        for sx in (-1.0, 1.0):
            m.add(sw.BELIAN, *_bar((sx * px, -py + ps / 2, z), (sx * px, py - ps / 2, z), sec), piece=piece)
    zpl = zp - 0.03
    for sy in (-1.0, 1.0):
        m.add(sw.BELIAN, *_bar((-L / 2 - ov + 0.02, sy * py, zpl), (L / 2 + ov - 0.02, sy * py, zpl),
                               _chamfered(0.07, 0.06, 0.01)), piece="plates")
    for sx in (-1.0, 1.0):
        m.add(sw.BELIAN, *_bar((sx * px, -py - 0.035, zpl - 0.061), (sx * px, py + 0.035, zpl - 0.061),
                               _chamfered(0.07, 0.06, 0.01)), piece="plates")
    # the side panels between sill and mid rail
    ph = zm - zs - 0.07
    z0 = zs + 0.035
    for (o, es, ln) in [((0.0, sy * py, z0), X, 2 * px - ps) for sy in (-1.0, 1.0)] + \
                       [((sx * px, 0.0, z0), Y, 2 * py - ps) for sx in (-1.0, 1.0)]:
        panel, frame, grooves = _pierced_panel(ln, ph, bool(ow))
        _layers(m, np.asarray(o, float), es, Z, panel, grooves, frame, 0.012, piece="openwork" if ow else "planks")
    # the roof: rafters, ridge beam and cap, belian shingles in staggered rows
    yE = Wd / 2 + oe
    zE = zp + 0.01
    slope = math.atan2(zr - 0.03 - zE, yE)
    for x in np.arange(-L / 2 - ov + 0.03, L / 2 + ov - 0.02, 0.25):
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *_bar((x, sy * yE, zE), (x, 0.0, zr - 0.03), _chamfered(0.03, 0.04, 0.006),
                                   up=Z), piece="rafters")
    m.add(sw.BELIAN, *_bar((-L / 2 - ov, 0.0, zr - 0.05), (L / 2 + ov, 0.0, zr - 0.05), _chamfered(0.05, 0.06)),
          piece="ridge")
    run = math.hypot(yE, zr - 0.03 - zE)
    t = 0.008
    for sy in (-1.0, 1.0):
        u = np.array([0.0, -sy * math.cos(slope), math.sin(slope)])  # up the slope
        nrm = np.array([0.0, sy * math.sin(slope), math.cos(slope)])  # out of the roof
        base = np.array([0.0, sy * yE, zE]) + nrm * 0.022
        rows = max(3, int((run - 0.05) / 0.09))
        for r_ in range(rows):
            d = 0.02 + r_ * (run - 0.08) / rows - 0.03
            x = -L / 2 - ov - (0.04 if r_ % 2 else 0.0)
            while x < L / 2 + ov - 0.02:
                wi = float(rng.uniform(0.07, 0.1))
                xa, xb = max(x, -L / 2 - ov), min(x + wi - 0.004, L / 2 + ov)
                if xb - xa > 0.02:
                    ln = 0.22 * float(rng.uniform(0.92, 1.05))
                    db = d + float(rng.uniform(-0.01, 0.004))  # each butt a little up or down the row
                    p0 = base + u * db + nrm * 2 * t + X * (xa + xb) / 2
                    p1 = base + u * min(d + ln, run - 0.02) + X * (xa + xb) / 2
                    m.add(sw.BELIAN, *_bar(p0, p1, [(-(xb - xa) / 2, -t / 2), ((xb - xa) / 2, -t / 2),
                                                    ((xb - xa) / 2, t / 2), (-(xb - xa) / 2, t / 2)], up=nrm),
                          piece="shingles")
                x += wi
        m.add(sw.BELIAN, *_bar((-L / 2 - ov, sy * 0.035, zr - 0.012), (L / 2 + ov, sy * 0.035, zr - 0.012),
                               [(-0.04, -0.008), (0.04, -0.008), (0.04, 0.008), (-0.04, 0.008)], up=nrm),
              piece="ridge")
    # each gable: crossed barge boards running up into carved horns, painted, and a pierced gable board
    size = H - zr + 0.04
    for sx in (-1.0, 1.0):
        x0, x1 = sx * (L / 2 + ov), sx * (L / 2 + ov + 0.022)
        o = np.array([min(x0, x1), 0.0, 0.0])
        boards, rims, grooves = [], [], []
        for sgn in (-1.0, 1.0):
            e = np.array([sgn * (yE + 0.03), zE - 0.02])
            a_ = np.array([-sgn * 0.06, zr + 0.06])
            d = _unit(a_ - e)
            nn = np.array([-d[1], d[0]]) * 0.03
            boards.append(Polygon([e - nn, a_ - nn, a_ + nn, e + nn]))
            horn, rim, groove = _horn(-sgn * 0.02, zr + 0.02, -sgn, size)
            boards.append(horn)
            rims.append(rim)
            grooves.append(groove)
        g = shapely.unary_union(boards)
        top = g.bounds[3]
        g = affinity.translate(g, 0.0, H - top)
        rims = affinity.translate(shapely.unary_union(rims), 0.0, H - top)
        grooves = affinity.translate(shapely.unary_union(grooves), 0.0, H - top)
        bb = shapely.unary_union(boards[0::2])
        bb = affinity.translate(bb, 0.0, H - top)
        _put(m, sw.BELIAN, bb, o, Y, Z, 0.0, 0.022, "barge boards")
        horns = g.difference(bb.buffer(-0.001))
        _layers(m, o + (0.011, 0.0, 0.0), Y, Z, horns, grooves, rims, 0.011, piece="finials")
        # the painted flowers along the boards: yellow lozenges, red hearts, blue triangles between
        out = max(x0, x1) if sx > 0 else min(x0, x1)
        n0, n1 = (out - o[0] - 0.0005, out - o[0] + 0.0025) if sx > 0 else (out - o[0] - 0.0025, out - o[0] + 0.0005)
        for sgn in (-1.0, 1.0):
            e = np.array([sgn * (yE + 0.03), zE - 0.02 + H - top])
            a_ = np.array([-sgn * 0.06, zr + 0.06 + H - top])
            for k, f in enumerate(np.linspace(0.12, 0.85, 6)):
                c = e + f * (a_ - e)
                loz = Polygon([(c[0], c[1] - 0.018), (c[0] + 0.012, c[1]), (c[0], c[1] + 0.018), (c[0] - 0.012, c[1])])
                _put(m, sw.MOTIF_YELLOW, loz, o, Y, Z, n0, n1, "yellow paint")
                _put(m, sw.MOTIF_RED, Point(*c).buffer(0.005, 8), o, Y, Z, n0 + (0.001 if sx > 0 else -0.001),
                     n1 + (0.001 if sx > 0 else -0.001), "red paint")
                c2 = e + (f + 0.06) * (a_ - e)
                tri = Polygon([(c2[0] - 0.01, c2[1] - 0.008), (c2[0] + 0.01, c2[1] - 0.008), (c2[0], c2[1] + 0.01)])
                _put(m, MOTIF_BLUE, tri, o, Y, Z, n0, n1, "blue paint")
        # the pierced gable board under the barge boards, set back a little
        gx = sx * (L / 2 + ov - 0.03)
        tri = Polygon([(-yE + 0.12, zE + 0.02), (yE - 0.12, zE + 0.02), (0.0, zr - 0.08)])
        cut = shapely.unary_union([_line(_spiral(sy * 0.15 * Wd, zE + 0.08 + 0.1 * (zr - zE), 0.05 * Wd + 0.01,
                                                 0.008, 1.1, start=math.pi / 2, n=24, sense=sy), 0.012)
                                   for sy in (-1.0, 1.0)])
        board = tri.difference(cut) if ow else tri
        _put(m, sw.BELIAN, board, (gx - 0.008, 0.0, 0.0), Y, Z, 0.0, 0.016, "openwork" if ow else "planks")



# =========================================================================== the ranyai festive pole
def _hang(m, kind: int, p, rng):
    """One Gawai gift hanging with its top at *p*: a tuak bottle, a ring cake, a woven palm-leaf ornament, a
    tassel or a strip of cloth."""
    x, y, z = p
    if kind == 0:  # a tuak bottle, tied by its neck
        prof = [(0.0, -0.2), (0.032, -0.2), (0.036, -0.19), (0.036, -0.085), (0.03, -0.065), (0.012, -0.04),
                (0.012, -0.008), (0.015, -0.004), (0.015, 0.0), (0.0, 0.0)]
        m.add(ds.GLASS, *ds._moved(sw.lathe(prof, 18), x, y, z), piece="bottles")
        m.add(CORD, *ds._moved(sw.lathe([(0.012, -0.03), (0.016, -0.025), (0.012, -0.02)], 10), x, y, z),
              piece="bottle ties")
    elif kind == 1:  # a penganan ring cake hung through its hole
        ring = [(0.025 + 0.022 * (1 + math.cos(q)), 0.022 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 10,
                                                                                               endpoint=False)]
        V, F = sw.lathe(ring, 18)
        V = V[:, [0, 2, 1]]  # stood on its edge
        m.add(CAKE, *_outward(V + (x, y, z - 0.072), F), piece="cakes")
    elif kind == 2:  # a woven palm-leaf diamond (like a ketupat) with two tails
        m.add(PALM, *ds._moved(sw.lathe([(0.0, -0.16), (0.06, -0.08), (0.0, 0.0)], 4), x, y, z), piece="ornaments")
        c = np.array([x, y, z])
        apex = [c, c + (0.0, 0.0, -0.16)]
        eq = [c + (0.06 * math.cos(q), 0.06 * math.sin(q), -0.08) for q in np.arange(4) * math.pi / 2]
        for A in apex:  # the plaited strips crossing each face, over and under
            for j in range(4):
                B, C = eq[j], eq[(j + 1) % 4]
                nrm = _unit(np.cross(B - A, C - A))
                nrm = nrm if float(np.dot(nrm, (A + B + C) / 3 - (c + (0, 0, -0.08)))) > 0 else -nrm
                for i, f in enumerate((0.3, 0.5, 0.7)):
                    for P, Q in ((A + f * (C - A), B + f * (C - B)), (A + f * (B - A), C + f * (B - C))):
                        off = nrm * (0.0015 + 0.001 * ((i + j) % 2))
                        m.add(PALM, *_bar(P + off + 0.08 * (Q - P), Q + off - 0.08 * (Q - P),
                                          [(-0.005, -0.0008), (0.005, -0.0008), (0.005, 0.0008), (-0.005, 0.0008)],
                                          up=nrm), piece="ornaments")
        for sx in (-1.0, 1.0):
            m.add(PALM, *ds._beam((x + sx * 0.01, y, z - 0.15), (x + sx * 0.04, y + 0.01, z - 0.3), 0.012, 0.002),
                  piece="ornaments")
    elif kind == 3:  # a tassel of red threads under a yellow knot
        m.add(sw.MOTIF_YELLOW, *ds._moved(sw.lathe([(0.0, -0.03), (0.018, -0.02), (0.014, 0.0), (0.0, 0.0)], 10),
                                          x, y, z), piece="tassel knots")
        for k in range(7):
            q = 2 * math.pi * k / 7
            m.add(sw.MOTIF_RED, *_rod((x + 0.008 * math.cos(q), y + 0.008 * math.sin(q), z - 0.025),
                                      (x + 0.022 * math.cos(q), y + 0.022 * math.sin(q), z - 0.15), 0.003, 0.002, 5),
                  piece="tassels")
    else:  # a strip of woven cloth with bands across it
        a = float(rng.uniform(0, math.pi))
        d = np.array([math.cos(a), math.sin(a), 0.0])
        n = np.array([-d[1], d[0], 0.0])
        c = np.array([x, y, z])
        m.add(sw.MOTIF_RED, *_bar(c, c - (0, 0, 0.28), [(-0.04, -0.002), (0.04, -0.002), (0.04, 0.002), (-0.04, 0.002)],
                                  up=n), piece="cloth")
        for f in (0.06, 0.14, 0.22):
            m.add(sw.MOTIF_YELLOW, *_bar(c - (0, 0, f), c - (0, 0, f + 0.018),
                                         [(-0.041, -0.003), (0.041, -0.003), (0.041, 0.003), (-0.041, 0.003)], up=n),
                  piece="cloth bands")
        for k in range(9):  # the fringe of loose threads at its end
            p = c - (0, 0, 0.278) + d * (-0.036 + 0.009 * k)
            m.add(sw.MOTIF_RED, *_rod(p, p - (0, 0, 0.035 + 0.015 * float(rng.random())), 0.0016, 0.0012, 5),
                  piece="cloth fringe")


# Ref: the pun ranyai of Gawai on the Iban ruai (Asian J. of Arts and Culture 2026: "built from areca or palm trunks,
# coconut leaves, cloth, food and ritual items", the "tree of life"; Malaysia Airlines Going Places: branches "loaded
# with items", hardy enough for "a one-kilogram tuak bottle"): a pole 2-4 m on a crossed foot, tiers of cross-sticks
# hung on cords with tuak bottles, cakes, woven palm-leaf ornaments, tassels and cloth, shredded palm-leaf fringes
# round the pole and a spray of young leaves on top.
RANYAI_CLEAR = 0.18  # m: the nearest a gift hangs to the pole (its fringe reaches about 0.15 m out)


def _ranyai(m, v):
    H, tiers, items, fringe = v["height"], int(round(v["tiers"])), int(round(v["items"])), int(round(v["fringe"]))
    rng = np.random.default_rng(101)
    rp = 0.045
    zt = H - 0.45  # the pole's top; the leaf spray reaches H
    # the foot: two crossed planks, a socket block and four struts
    m.add(sw.BELIAN, *_bar((-0.45, 0.0, 0.03), (0.45, 0.0, 0.03), _chamfered(0.12, 0.06)), piece="foot")
    m.add(sw.BELIAN, *_bar((0.0, -0.45, 0.09), (0.0, 0.45, 0.09), _chamfered(0.12, 0.06)), piece="foot")
    m.add(sw.BELIAN, *ds.block(-0.08, -0.08, 0.12, 0.08, 0.08, 0.3), piece="foot")
    for q in range(4):
        d = np.array([math.cos(q * math.pi / 2), math.sin(q * math.pi / 2), 0.0])
        a = d * 0.4 + (0.0, 0.0, 0.06 + 0.06 * (q % 2))
        b = d * (rp + 0.02) + (0.0, 0.0, 0.62)
        m.add(sw.BELIAN, *_rod(a, b, 0.022, 0.02, 8), piece="foot")
        _wrap(m, b - (0, 0, 0.02), Z, rp, turns=2)
    _culm(m, (0.0, 0.0, 0.12), (0.0, 0.0, zt), rp, "pole", rng, n=14, node=0.42)
    # the crown: a spray of young palm leaves
    m.add(PALM, *ds._beam((0.0, 0.0, zt - 0.05), (0.0, 0.0, H), 0.035, 0.004), piece="crown")
    for k in range(11):
        q = 2 * math.pi * k / 11
        reach = float(rng.uniform(0.25, 0.4))
        tip = (reach * math.cos(q), reach * math.sin(q), H - float(rng.uniform(0.05, 0.25)))
        mid = (0.4 * tip[0], 0.4 * tip[1], zt + 0.3)
        m.add(PALM, *ds._beam((0.0, 0.0, zt - 0.03), mid, 0.03, 0.004), piece="crown")
        m.add(PALM, *ds._beam(mid, tip, 0.024, 0.003), piece="crown")
    _wrap(m, (0.0, 0.0, zt - 0.06), Z, rp, turns=4)
    # the tiers of cross-sticks, each hung with gifts on cords
    zs = np.linspace(0.95, zt - 0.3, tiers) if tiers > 1 else np.array([0.5 * (0.95 + zt - 0.3)])
    kind = 0
    for k, z in enumerate(zs):
        arm = 0.32 + 0.22 * (len(zs) - 1 - k) / max(1, len(zs) - 1)  # longer below, like a tree
        turn = k * math.pi / 4
        rs = 0.015
        ends = []
        for j in range(2):
            d = np.array([math.cos(turn + j * math.pi / 2), math.sin(turn + j * math.pi / 2), 0.0])
            zz = z + j * 2 * rs
            m.add(sw.BARK, *_rod(-d * arm + (0, 0, zz), d * arm + (0, 0, zz), rs, 0.012, 8), piece="arms")
            _xlash(m, (0.0, 0.0, zz), Z, rp, d * (rp + rs) + (0, 0, zz), d, rs)
            ends += [(d, zz), (-d, zz)]
        per = max(1, math.ceil(items / 4))  # items on each arm end, spread out from the tip but clear of the fringe
        for i in range(items):
            d, zz = ends[i % 4]
            reach = arm - 0.03 - (i // 4) * (arm - 0.03 - RANYAI_CLEAR) / max(1, per - 1)
            p = d * reach + (0.0, 0.0, zz - rs)
            cl = 0.12 + 0.08 * ((i + k) % 3)
            m.add(CORD, *_rod(p, p - (0, 0, cl), 0.0025, 0.0025, 5), piece="cords")
            _hang(m, kind % 5, p - (0, 0, cl), rng)
            kind += 1
    if fringe:  # skirts of shredded palm leaf tied round the pole
        for z in [0.75] + [0.5 * (a + b) for a, b in zip(zs[:-1], zs[1:])][:3] + [zt - 0.12]:
            m.add(PALM, *ds._moved(sw.lathe([(rp, -0.03), (rp + 0.012, -0.02), (rp + 0.012, 0.02), (rp, 0.03)], 16),
                                   0.0, 0.0, z), piece="fringe")
            for j in range(22):
                q = 2 * math.pi * j / 22 + float(rng.uniform(-0.05, 0.05))
                d = np.array([math.cos(q), math.sin(q), 0.0])
                ln = float(rng.uniform(0.22, 0.32))
                a = d * (rp + 0.008) + (0, 0, z + 0.01)
                b = d * (rp + 0.06 + 0.04 * float(rng.random())) + (0, 0, z - ln)
                m.add(PALM, *ds._beam(a, b, 0.012, 0.0015), piece="fringe")


# =========================================================================== the catalogue
DESIGNS = (
    ds.Design("dayak_bamboo_fence", KIND, "Bamboo fence", "ground",
              "Dayak bamboo fence (pagar buluh): close-set bamboo culms, a criss-cross lattice or woven split "
              "bamboo, tied with rattan to round rails on forked posts, as round Bidayuh and Iban gardens",
              (_P("length", "Length", 5.0, 2.0, 80.0, 0.5), _P("height", "Height", 1.2, 0.8, 2.0, 0.05),
               _P("style", "Style (0 picket, 1 criss-cross, 2 woven)", 0, 0, 2, 1, "", 0),
               _P("spacing", "Post spacing", 2.0, 1.5, 3.0, 0.1),
               _P("stem", "Stem diameter", 0.07, 0.05, 0.12, 0.01))),
    ds.Design("iban_titi_log_bridge", KIND, "Log footbridge", "ground",
              "Single log footbridge (titi): one or two felled logs across a stream, the top adzed flat and notched "
              "for grip, a sapling handrail on crossed stakes and notched steps at the banks",
              (_P("length", "Length", 8.0, 4.0, 20.0, 0.5), _P("log", "Log diameter", 0.4, 0.25, 0.6, 0.05),
               _P("logs", "Logs", 1, 1, 2, 1, "", 0), _P("rails", "Handrail sides", 1, 0, 2, 1, "", 0),
               _P("slope", "Slope", 5.0, 0.0, 25.0, 1.0, "°", 0))),
    ds.Design("iban_tanju_platform", KIND, "Tanju drying deck", "ground",
              "Tanju: the open drying deck along the front of an Iban longhouse, gapped belian slats (or split "
              "bamboo strips and planks) on joists, beams and a forest of belian stilts, with a low edge rail",
              (_P("length", "Length", 10.0, 2.0, 200.0, 0.5), _P("depth", "Depth", 4.0, 2.0, 10.0, 0.1),
               _P("height", "Height above ground", 3.0, 1.0, 6.0, 0.1),
               _P("slat", "Slat width", 0.08, 0.05, 0.15, 0.01), _P("gap", "Slat gap", 0.02, 0.0, 0.05, 0.005, "m", 3),
               _P("floor", "Floor (0 slats, 1 bamboo strips + planks)", 0, 0, 1, 1, "", 0))),
    ds.Design("iban_tangga_carved_ladder", KIND, "Carved notched ladder", "ground",
              "Notched entry ladder (tangga): one belian log with level treads cut into it, leaning up to the "
              "tanju, its top carved as a knob, a hornbill, a squatting figure, an aso head or a spiral",
              (_P("height", "Height reached", 3.0, 1.5, 9.0, 0.1), _P("angle", "Angle", 60.0, 50.0, 75.0, 1.0, "°", 0),
               _P("thick", "Log thickness", 0.3, 0.2, 0.45, 0.01), _P("step", "Step spacing", 0.28, 0.2, 0.4, 0.01),
               _P("head", "Head (1 knob, 2 hornbill, 3 figure, 4 aso, 5 spiral)", 1, 1, 5, 1, "", 0),
               _P("rail", "Handrail", 1, 0, 1, 1, "", 0))),
    ds.Design("iban_bedilang_hearth", KIND, "Hearth with racks", "ground",
              "Floor hearth (bedilang / dapur): a timber firebox packed with clay, three hearth stones under an "
              "iron pot and tiers of slatted bamboo smoking racks above; repeat it in a row like a Kelabit dapur",
              (_P("width", "Width", 1.2, 0.8, 2.5, 0.05), _P("depth", "Depth", 1.0, 0.6, 2.0, 0.05),
               _P("tiers", "Rack tiers", 2, 0, 3, 1, "", 0), _P("top", "Top rack height", 1.8, 1.0, 2.5, 0.05),
               _P("count", "Hearths in a row", 1, 1, 30, 1, "", 0))),
    ds.Design("iban_pantar_platform", KIND, "Pantar sleeping platform", "ground",
              "Pantar (panggau): the raised plank platform along the ruai for sitting, sleeping and guests, with a "
              "front edge beam, a backrest rail and rattan mats",
              (_P("length", "Length", 5.0, 2.0, 200.0, 0.5), _P("depth", "Depth", 1.8, 0.8, 3.0, 0.1),
               _P("height", "Height", 0.4, 0.2, 0.7, 0.05), _P("back", "Backrest height", 0.6, 0.0, 1.0, 0.05),
               _P("slat", "Slat width", 0.08, 0.04, 0.15, 0.01))),
    ds.Design("iban_terabai_shield", KIND, "Painted shield", "facade",
              "Painted longhouse shield (terabai / kelebit): a long wooden shield pointed at both ends, bowed with "
              "a middle ridge, painted with a spirit face or aso scrolls; hang one, or a crossed pair, on the ruai",
              (_P("height", "Height", 1.3, 0.8, 1.5, 0.05), _P("width", "Width", 0.52, 0.25, 0.6, 0.01),
               _P("curve", "Curve", 0.06, 0.0, 0.12, 0.01), _P("motif", "Motif (1 spirit face, 2 aso scroll, 3 plain)",
                                                              1, 1, 3, 1, "", 0),
               _P("angle", "Pair cross angle", 0.0, 0.0, 60.0, 1.0, "°", 0), _P("tufts", "Tufts", 0, 0, 1, 1, "", 0))),
    ds.Design("iban_roof_hatch", KIND, "Prop-up roof hatch", "ground",
              "Prop-up roof hatch: a piece of the thatched longhouse roof in a pole frame, hinged with rattan at "
              "its top and propped open with a pole (a short one holds it lower) to let light and smoke out over the ruai",
              (_P("width", "Width", 1.2, 0.6, 2.5, 0.05), _P("length", "Length", 1.5, 0.6, 2.5, 0.05),
               _P("open", "Open angle", 30.0, 0.0, 60.0, 1.0, "°", 0),
               _P("pitch", "Roof pitch", 35.0, 25.0, 50.0, 1.0, "°", 0),
               _P("prop", "Prop length", 0.8, 0.3, 1.0, 0.05),
               _P("thatch", "Thatch thickness", 0.1, 0.02, 0.3, 0.01))),
    ds.Design("iban_sungkup_memorial_hut", KIND, "Sungkup memorial hut", "ground",
              "Sungkup: the small carved ironwood hut the Iban raise over a grave at the Gawai Antu, on four posts "
              "with pierced side panels, a shingled gable roof and painted carved barge boards; shown empty",
              (_P("length", "Length", 1.5, 1.0, 2.0, 0.05), _P("width", "Width", 0.8, 0.5, 1.2, 0.05),
               _P("height", "Height", 1.2, 0.8, 1.8, 0.05), _P("openwork", "Openwork panels", 1, 0, 1, 1, "", 0))),
    ds.Design("iban_ranyai_pole", KIND, "Ranyai festive pole", "ground",
              "Ranyai: the Gawai festive tree pole set up on the ruai, tiers of cross-sticks hung with tuak "
              "bottles, cakes, woven palm-leaf ornaments, tassels and cloth, wrapped in shredded palm-leaf fringes",
              (_P("height", "Height", 3.0, 2.0, 4.0, 0.1), _P("tiers", "Branch tiers", 4, 1, 8, 1, "", 0),
               _P("items", "Items per tier", 6, 2, 12, 1, "", 0), _P("fringe", "Fringe", 1, 0, 1, 1, "", 0))),
)
BUILDERS = {
    "dayak_bamboo_fence": _bamboo_fence, "iban_titi_log_bridge": _log_bridge,
    "iban_tangga_carved_ladder": _carved_ladder, "iban_tanju_platform": _tanju, "iban_pantar_platform": _pantar,
    "iban_bedilang_hearth": _hearth, "iban_terabai_shield": _shield,
    "iban_roof_hatch": _roof_hatch, "iban_sungkup_memorial_hut": _sungkup,
    "iban_ranyai_pole": _ranyai,
}

sw.register(DESIGNS, BUILDERS, words=WORDS)
