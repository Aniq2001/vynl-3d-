"""Longhouse pieces, part 9 of the Sarawak kinds (design_sarawak.py): Seraheng offering stand, Tibou giant swing,
Terendak hat roof, Plaza paving medallion, Lamp post with Dayak motif, Gong rack with hanging gongs, Penan forest hut
(lamin), Kelirieng with capstone slab, Sarawak longboat, Longboat shed and slipway.

Each is drawn the way it is really built: every pole, beam, slat, leaf, tassel, rope strand and lashing its own
closed piece, round members truly round, carvings as raised curls with their eyes, teeth and grooves. Built like the
rest of designs.py: closed pieces gathered by colour into named parts; x across (along a boat or shed), y away from
the front, z up, from the piece's bottom middle."""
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
TOL = 2e-4  # m: outlines are simplified this much before they get depth
PAVE_TOP = 0.03  # m: the top of the paving medallion's stones (slightly raised above the plaza)

# colours of our own (each with its word, register(words=...))
CREAM_STONE = (222, 210, 182)
BASALT = (58, 58, 62)
WATER = (70, 112, 122)
ZINC = (170, 174, 178)
WORDS = {CREAM_STONE: "sandstone", BASALT: "basalt", WATER: "water", ZINC: "zinc"}


# =========================================================================== shared helpers
def _orient(V, F):
    """(V, F) with its faces turned outwards (a closed mesh's volume is positive)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _loft(rings, closed: bool = False):
    """A closed tube through *rings* (k, n, 3) of n points each; capped at both ends (fans from each end ring's
    middle) unless *closed* (a loop: the last ring joins the first)."""
    R = np.asarray(rings, float)
    k, n = R.shape[:2]
    V = R.reshape(-1, 3)
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k if closed else k - 1):
        a, b = s * n, ((s + 1) % k) * n
        F += [np.column_stack([a + i, a + j, b + j]), np.column_stack([a + i, b + j, b + i])]
    if not closed:
        c0 = len(V)
        V = np.vstack([V, R[0].mean(axis=0), R[-1].mean(axis=0)])
        F += [np.column_stack([np.full(n, c0), j, i]), np.column_stack([np.full(n, c0 + 1), (k - 1) * n + i,
                                                                         (k - 1) * n + j])]
    return _orient(V, np.vstack(F))


def _frames(P):
    """(T, N, B): tangents and two normals along the path *P* (parallel transported, so a tube does not twist)."""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    T = d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.cross(T[0], a)
    N /= np.linalg.norm(N)
    out = [N]
    for t in T[1:]:
        N = N - (N @ t) * t
        size = np.linalg.norm(N)
        N = N / size if size > 1e-9 else out[-1]
        out.append(N)
    N = np.asarray(out)
    return T, N, np.cross(T, N)


def _pipe(P, r, n: int = 8, squash: float = 1.0, phase: float = 0.0):
    """A closed round (or, with *squash*, flattened) tube of radius *r* (one, or one a point) along the path *P*."""
    P = np.asarray(P, float)
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    T, N, B = _frames(P)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + phase
    ring = np.cos(a)[None, :, None] * N[:, None, :] + squash * np.sin(a)[None, :, None] * B[:, None, :]
    return _loft(P[:, None, :] + r[:, None, None] * ring)


def _rod(p0, p1, r, n: int = 8, seg: float = 0.45):
    """A straight round rod from p0 to p1 (in lengths of at most *seg*, so its faces stay small)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    k = int(min(40, max(2, math.ceil(np.linalg.norm(p1 - p0) / seg) + 1)))
    return _pipe(np.linspace(p0, p1, k), r, n)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _perp(u):
    u = _unit(u)
    e = np.cross(u, (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0))
    return e / np.linalg.norm(e)


def _torus(c, axis, R: float, r: float, n1: int = 20, n2: int = 6):
    """A closed ring (a rattan wrap, a node of bamboo) of radius *R* about *axis* through *c*, *r* thick."""
    u = _unit(axis)
    e1 = _perp(u)
    e2 = np.cross(u, e1)
    t = np.linspace(0.0, 2.0 * math.pi, n1, endpoint=False)
    a = np.linspace(0.0, 2.0 * math.pi, n2, endpoint=False)
    radial = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
    P = np.asarray(c, float) + R * radial
    ring = (np.cos(a)[None, :, None] * radial[:, None, :] + np.sin(a)[None, :, None] * u[None, None, :])
    return _loft(P[:, None, :] + r * ring, closed=True)


def _hoop(P, r: float, n: int = 6):
    """A closed level loop of cord *r* thick along the closed path *P* (a lashing drawn tight round two poles)."""
    P = np.asarray(P, float)
    T = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.cross(T, (0.0, 0.0, 1.0))
    N /= np.linalg.norm(N, axis=1)[:, None]
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    rings = P[:, None, :] + r * (np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] *
                                 np.array([0.0, 0.0, 1.0]))
    return _loft(rings, closed=True)


def _rot(axis, angle: float):
    """The 3 x 3 turn by *angle* about *axis*."""
    k = _unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _xf(VF, R=None, t=(0.0, 0.0, 0.0)):
    V, F = VF
    V = np.asarray(V, float)
    if R is not None:
        V = V @ np.asarray(R).T
    return V + np.asarray(t, float), F


def _grid_solid(A, B):
    """A closed sheet between two grids of points: *A* (nu, nv, 3) one face, *B* the other (a hull's skin and its
    inside, a curved panel)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    nu, nv = A.shape[:2]
    off = nu * nv
    V = np.vstack([A.reshape(-1, 3), B.reshape(-1, 3)])
    idx = np.arange(off).reshape(nu, nv)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    FA = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    loop = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    k1 = np.roll(loop, -1)
    walls = np.vstack([np.column_stack([k1, loop, loop + off]), np.column_stack([k1, loop + off, k1 + off])])
    return _orient(V, np.vstack([FA, FA[:, ::-1] + off, walls]))


def _clean(geom, tol: float = TOL):
    return shapely.make_valid(geom.simplify(tol)).buffer(0)


def _flat(m, colour, geom, z0: float, z1: float, piece: str, tol: float = TOL):
    """Every polygon of *geom* (drawn in plan) given height from z0 to z1."""
    for poly in _polygons(_clean(geom, tol), 1e-8):
        m.add(colour, *ds.prism(poly, z0, z1), piece=piece)


def _put(m, colour, geom, y0: float, y1: float, piece: str, R=None, at=(0.0, 0.0, 0.0), tol: float = TOL):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1, then turned by
    the matrix *R* and moved to *at*."""
    for poly in _polygons(_clean(geom, tol), 1e-8):
        m.add(colour, *_xf(ds.front_profile(poly, y0, y1), R, at), piece=piece)


def _mapped_meshes(geom, fn, n0: float, n1: float, strip: float = 0.05, tol: float = TOL, seg=None) -> list:
    """[(V, F)]: *geom* drawn in a surface's own (s, t) given depth from n0 to n1 and laid on the surface by
    fn(s, t, n) -> (x, y, z) (a carving wrapped round a trunk, a painted band on a cone). Cut into strips *strip*
    wide, its edges split every *seg* (default *strip*), so it follows the curve."""
    out = []
    for poly in _polygons(_clean(geom, tol), 1e-8):
        x0, y0, x1, y1 = poly.bounds
        k = max(1, int(math.ceil((x1 - x0) / strip)))
        cuts = np.linspace(x0, x1, k + 1)
        for a, b in zip(cuts[:-1], cuts[1:]):
            part = poly if k == 1 else poly.intersection(box(a, y0 - 1.0, b, y1 + 1.0))
            for q in _polygons(_clean(part, tol * 0.5), 1e-8):
                q = shapely.segmentize(q, seg or strip)
                V, F = ds.extrude(q, ds.X, ds.Y, n0, n1)
                out.append(_orient(np.column_stack(fn(V[:, 0], V[:, 1], V[:, 2])), F))
    return out


def _mapped(m, colour, geom, fn, n0: float, n1: float, piece: str, strip: float = 0.05, tol: float = TOL, seg=None):
    """_mapped_meshes put in *m* as *piece*."""
    for V, F in _mapped_meshes(geom, fn, n0, n1, strip, tol, seg):
        m.add(colour, V, F, piece=piece)


def _round_copies(m, colour, meshes, count: int, piece: str, step: float):
    """*meshes* (drawn for the first of *count* units round the upright axis) and their copies turned *step*
    radians apart."""
    for j in range(count):
        R = _rot(ds.Z, j * step)
        for V, F in meshes:
            m.add(colour, V @ R.T, F, piece=piece)


def _on_cylinder(r_ref: float, phase: float = 0.0, z0: float = 0.0, radius=None):
    """fn(s, t, n) for _mapped: s round a cylinder (arc length at *r_ref*), t up from z0, n the distance from the
    axis (or, with *radius* (a function of z), out from that tapered surface)."""
    def fn(s, t, n):
        a = s / r_ref + phase
        z = z0 + t
        rr = n if radius is None else radius(z) + n
        return rr * np.cos(a), rr * np.sin(a), z
    return fn


def _spiral(cx, cy, r0, r1, turns, a0=0.0, sense=1.0, n=40):
    """Points of a spiral from radius r0 to r1 round (cx, cy), *turns* times, starting at angle a0."""
    t = np.linspace(0.0, 1.0, n)
    a = a0 + sense * 2.0 * math.pi * turns * t
    r = r0 + (r1 - r0) * t
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def aso_unit(w: float, h: float) -> dict:
    """One unit of the Orang Ulu / Kajang aso curl carving, *w* wide and *h* tall, centred on (0, 0) in its own
    (s, z): "body" (a double spiral S-scroll with a groove down it), "hooks" (curled tendrils off its ends),
    "teeth" (a row of fangs along the jaw), "eyes" (a ring at each spiral's heart) and "detail" (the eye pupils and
    scale dots: the second, higher level of the relief; laid from the carved surface up, so they sit on it)."""
    lw = 0.085 * min(w, h)  # the carved line's width
    rr = 0.24 * min(w, 1.6 * h)  # a spiral's outer radius
    c1, c2 = (-0.24 * w, 0.06 * h), (0.24 * w, -0.06 * h)
    s1 = _spiral(*c1, 0.32 * rr, rr, 1.35, a0=math.pi, sense=-1.0, n=30)
    s2 = _spiral(*c2, 0.32 * rr, rr, 1.35, a0=0.0, sense=-1.0, n=30)
    path = np.vstack([s1, s2[::-1]])
    body = LineString(path).buffer(lw / 2, 6)
    groove = LineString(path[6:-6]).buffer(lw * 0.14, 4)
    body = body.difference(groove)
    hooks = []
    for (cx, cy), sgn in ((c1, 1.0), (c2, -1.0)):
        for k, ang in enumerate((0.6, 2.2)):
            bx, by = cx + rr * math.cos(ang * sgn), cy + rr * math.sin(ang * sgn) * sgn
            tip = _spiral(bx + 0.11 * rr * sgn, by + 0.2 * rr * sgn, 0.05 * rr, 0.22 * rr, 0.9, a0=math.pi,
                          sense=sgn, n=18)
            hooks.append(LineString(np.vstack([[[bx, by]], tip[::-1]])).buffer(lw * 0.32, 6))
    teeth = []
    zt = -0.42 * h
    nt = 7
    for k in range(nt):
        x = -0.36 * w + 0.72 * w * k / (nt - 1)
        teeth.append(Polygon([(x - 0.035 * w, zt), (x + 0.035 * w, zt), (x, zt + 0.11 * h)]))
    jaw = box(-0.4 * w, zt - 0.03 * h, 0.4 * w, zt)
    eyes = [Point(c).buffer(0.24 * rr, 10).difference(Point(c).buffer(0.13 * rr, 8)) for c in (c1, c2)]
    detail = [Point(c).buffer(0.155 * rr, 6) for c in (c1, c2)]  # the pupils, overlapping their rings' inner edge
    for k in range(5):
        x = -0.3 * w + 0.6 * w * k / 4
        detail.append(Point(x, 0.4 * h).buffer(0.035 * min(w, h), 3))
    lim = box(-w / 2, -h / 2, w / 2, h / 2)
    return {"body": body.intersection(lim), "hooks": shapely.unary_union(hooks).difference(body).intersection(lim),
            "teeth": shapely.unary_union(teeth + [jaw]).intersection(lim),
            "eyes": shapely.unary_union(eyes).intersection(lim), "detail": shapely.unary_union(detail).intersection(lim)}


def _rng(seed: int):
    return np.random.default_rng(seed)


# =========================================================================== the Seraheng offering stand
# Ref: the seraheng is a round basket woven of sago / nipa leaf (bulok tedieng, semat, daun iseng) on a bamboo frame,
# raised on a bamboo pole about 7 ft (2.1 m) and planted on the river bank at the Kaul in Mukah; food offerings for
# the ipok are put in it and left there (learn-melanau.blogspot "sacred objects of Kaul"; Kaul festival, Wikipedia;
# Sarawak Tourism visitor guide p. 70-71). Woven red / yellow / black panels and a fringe of tassels round the rim.
def _seraheng(m, v):
    H, D, nt, dep = v["height"], v["diameter"], int(round(v["tassels"])), v["depth"]
    R = D / 2
    top = H + dep  # the rim's top
    rp = 0.032  # the bamboo pole's radius

    def r_pole(z):
        return rp * (1.08 - 0.16 * z / H)

    m.add(sw.BAMBOO, *sw.lathe([(0.0, 0.0), (r_pole(0.0), 0.0), (r_pole(H / 2), H / 2), (r_pole(H), H),
                                (0.0, H)], 20), piece="pole")
    for z in np.arange(0.3, H - 0.12, 0.35):  # the bamboo's node rings
        m.add(sw.BAMBOO, *_torus((0, 0, z), ds.Z, r_pole(z) + 0.001, 0.006, 20, 6), piece="pole")
    # three bamboo braces planted round its foot, lashed to it
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        foot = np.array([0.42 * math.cos(a), 0.42 * math.sin(a), 0.0])
        head = np.array([0.045 * math.cos(a), 0.045 * math.sin(a), 0.62])
        m.add(sw.BAMBOO, *_rod(foot + (0, 0, 0.006), head, 0.012, 8), piece="braces")  # its foot in the ground
    for z in (0.56, 0.6, 0.64):
        m.add(sw.RATTAN, *_torus((0, 0, z), ds.Z, r_pole(z) + 0.004, 0.005, 20, 5), piece="lashing")

    Ri = R - 0.03  # the woven shell reaches in under the stepped rim

    def zs(r):  # the tray's underside: an upside-down hat, steep at the pole, flattening to the rim
        return H + (dep - 0.05) * (np.asarray(r) / Ri) ** 1.35

    th = 0.012
    k = 28
    outer = [(Ri * i / k, float(zs(Ri * i / k))) for i in range(k + 1)]
    inner = [(Ri * i / k, float(zs(Ri * i / k)) + th) for i in range(k, -1, -2)]
    m.add(sw.ATAP, *sw.lathe(outer + inner, 56), piece="tray")
    for r in np.arange(0.06, Ri - 0.02, 0.045):  # the woven rounds standing up on its inside (under the panels)
        m.add(sw.ATAP, *_torus((0, 0, float(zs(r)) + th), ds.Z, r, 0.003, 48, 4), piece="tray")
    # split-bamboo spokes under the shell, from the pole's split top out to the rim hoop
    ns = 16
    for i in range(ns):
        a = 2 * math.pi * (i + 0.5) / ns
        rr = np.linspace(0.03, Ri - 0.005, 12)
        P = np.column_stack([rr * math.cos(a), rr * math.sin(a), zs(rr) - 0.008])
        m.add(sw.BAMBOO, *_pipe(P, 0.008, 4, squash=0.5), piece="spokes")
        e = P[-1]
        m.add(sw.RATTAN, *_torus(e + (0, 0, 0.01), (-math.sin(a), math.cos(a), 0.0), 0.016, 0.004, 10, 4),
              piece="lashing")
    for z in (H - 0.04, H - 0.08, H - 0.12):  # the pole's top bound where the spokes spread
        m.add(sw.RATTAN, *_torus((0, 0, z), ds.Z, r_pole(z) + 0.005, 0.0055, 20, 5), piece="lashing")
    # the stepped rim: a hoop of bamboo bound with a stepped band of leaf
    z1 = top - 0.075
    m.add(sw.BAMBOO, *sw.lathe([(Ri - 0.012, z1), (R - 0.012, z1), (R - 0.012, z1 + 0.025), (R, z1 + 0.025),
                                (R, top - 0.022), (R - 0.016, top - 0.022), (R - 0.016, top), (Ri - 0.012, top)], 64),
          piece="rim")

    # the woven panels on its inside: a star round the pole, a ring of diamonds, a zigzag band, a border
    def fn(s, t, n):
        r = t * Ri
        z = zs(r) + th + n
        return r * np.cos(s), r * np.sin(s), z

    # each colour is its own panel: the inner diamonds are cut out of the outer ones (with a hair of a gap) and
    # stand 1.5 mm proud of them, so no colour lies hidden under another
    red, yellow, black, inner_red, inner_yellow = [], [], [], [], []
    for i in range(8):
        c = 2 * math.pi * i / 8
        yellow.append(Polygon([(c - 0.26, 0.08), (c + 0.26, 0.08), (c, 0.24)]))
    yellow.append(box(0.0, 0.05, 2 * math.pi - 0.02, 0.075))
    nd = 12
    for i in range(nd):
        c = 2 * math.pi * i / nd
        outer_d = Polygon([(c - 0.2, 0.4), (c, 0.29), (c + 0.2, 0.4), (c, 0.51)])
        inner_d = Polygon([(c - 0.09, 0.4), (c, 0.35), (c + 0.09, 0.4), (c, 0.45)])
        (red if i % 2 == 0 else black).append(outer_d.difference(inner_d.buffer(0.004, join_style=2)))
        (inner_yellow if i % 2 == 0 else inner_red).append(inner_d)
        black.append(Point(c + math.pi / nd, 0.4).buffer(0.035, 8))
    nz = 24
    h = math.pi / nz * 0.9
    for i in range(nz):
        c = 2 * math.pi * i / nz
        (yellow if i % 2 == 0 else red).append(Polygon([(c - h, 0.58), (c + h, 0.58), (c, 0.84)]))
    black.append(box(0.0, 0.545, 2 * math.pi - 0.02, 0.565))
    black.append(box(0.0, 0.87, 2 * math.pi - 0.02, 0.895))
    for colour, geoms, piece, n1 in ((sw.MOTIF_RED, red, "red weave", 0.005), (sw.MOTIF_YELLOW, yellow,
                                                                               "yellow weave", 0.005),
                                     (sw.MOTIF_BLACK, black, "black weave", 0.005),
                                     (sw.MOTIF_RED, inner_red, "red weave", 0.0065),
                                     (sw.MOTIF_YELLOW, inner_yellow, "yellow weave", 0.0065)):
        _mapped(m, colour, shapely.unary_union(geoms), fn, -0.002, n1, piece, strip=0.12, tol=1e-4)

    # the tassels hanging round the rim: a cord, a bead and a fluted fringe each
    rt = R - 0.05
    for i in range(nt):
        a = 2 * math.pi * (i + 0.5) / nt
        cx, cy = rt * math.cos(a), rt * math.sin(a)
        zc = top - 0.07
        m.add(sw.RATTAN, *_rod((cx, cy, zc), (cx, cy, zc - 0.11), 0.003, 6), piece="tassel cords")
        zb = zc - 0.125
        m.add(sw.MOTIF_YELLOW, *ds._ellipsoid(cx, cy, zb, 0.016, 0.016, 0.019, 10, 6), piece="tassel beads")
        th_ = np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
        rings = []
        for z, r in ((zb - 0.012, 0.007), (zb - 0.03, 0.01), (zb - 0.07, 0.016), (zb - 0.13, 0.024),
                     (zb - 0.2, 0.03)):
            rf = r * (1 + 0.28 * np.cos(8 * th_))
            rings.append(np.column_stack([cx + rf * np.cos(th_), cy + rf * np.sin(th_), np.full(16, z)]))
        m.add(sw.MOTIF_RED, *_loft(rings), piece="tassels")

    # the offerings in the tray: rice packets wrapped in leaf, and eggs
    def on_tray(r, lift):
        return float(zs(r)) + th + lift

    # ketupat rice packets: little cubes woven of palm-leaf strips (a band of strips round each way, a crossing
    # knot on top and the two loose strip ends), set on a corner of the tray's slope
    for i in range(6):
        a = 2 * math.pi * i / 6 + 0.3
        r = 0.42 * Ri
        sz = 0.06 * min(1.0, D / 1.0)
        hs = sz / 2
        meshes = [ds.block(-hs, -hs, 0.0, hs, hs, sz)]
        for q in (-0.28, 0.28):  # the strips running round it, both ways, standing a little proud
            meshes.append(ds.block(q * sz - 0.07 * sz, -hs - 0.003, -0.003, q * sz + 0.07 * sz, hs + 0.003, sz + 0.003))
            meshes.append(ds.block(-hs - 0.003, q * sz - 0.07 * sz, -0.003, hs + 0.003, q * sz + 0.07 * sz, sz + 0.003))
        meshes.append(ds.block(-0.14 * sz, -0.14 * sz, sz, 0.14 * sz, 0.14 * sz, sz + 0.008))  # the knot
        for sgn in (-1.0, 1.0):  # the strip ends
            V, F = _rod((0.0, 0.0, sz + 0.004), (sgn * 0.5 * sz, 0.25 * sz, sz + 0.7 * sz), 0.004, 6)
            meshes.append((V, F))
        Rk = _rot(ds.Z, a + 0.4 * i)
        lift = on_tray(r, 0.0) - 0.004
        for V, F in meshes:
            m.add(ds.LEAF, *_xf((V, F), Rk, (r * math.cos(a), r * math.sin(a), lift)), piece="offerings")
    for i in range(3):
        a = 2 * math.pi * i / 3 + 1.0
        r = 0.22 * Ri
        m.add(sw.MOTIF_WHITE, *ds._ellipsoid(r * math.cos(a), r * math.sin(a), on_tray(r, 0.03), 0.022, 0.022, 0.03,
                                             12, 8), piece="eggs")


# =========================================================================== the Tibou giant swing
# Ref: the tibou of the Kaul at Mukah is a 20-30 ft (6-9 m) swing; the Sibu 'itut' of the Borneo Cultural Festival
# stands 43-50 ft (13-15.2 m) on poles lashed with forest rattan - "without the rattan there is no itut"
# (Wikipedia Kaul festival; Sarawak Tribune; Borneo Post 2023 and 2026; SMC news). Two A-frames of poles with a
# crossbar in their crotches, rattan rope to a loop seat, and a launch platform the swinger leaps from.
def _tibou(m, v):
    H, S, L, P = v["height"], v["span"], v["rope"], v["platform"]
    rng = _rng(11)
    zc = H - 0.6  # where each A-frame's two poles cross
    a = 0.2 * H  # half the spread of an A-frame's feet

    def leg_y(z, sy):
        return sy * (-a + a * z / zc)

    def pole_at(pole, z):  # (centre, radius) of a pole at height z
        zz, C, rr = pole
        return np.array([np.interp(z, zz, C[:, i]) for i in range(3)]), float(np.interp(z, zz, rr))

    for sx in (-1.0, 1.0):
        x = sx * S / 2
        poles = {}
        for sy in (-1.0, 1.0):
            zz = np.linspace(0.0, H, 16)
            crook = 0.05 * rng.uniform(-1, 1) * np.sin(math.pi * zz / H)
            C = np.array([(x + c, leg_y(z, sy), z) for c, z in zip(crook, zz)])
            rr = 0.15 - 0.055 * zz / H
            poles[sy] = (zz, C, rr)
            m.add(sw.BELIAN, *_orient(*ds._tube([tuple(c) for c in C], list(rr), 14)), piece="poles")
        # two ties across the A-frame, rattan wrapped tight round each pole above and below them
        for zt in (0.3 * H, 0.62 * H):
            y = abs(leg_y(zt, 1.0)) + 0.18
            m.add(sw.BELIAN, *_rod((x, -y, zt), (x, y, zt), 0.06, 10), piece="struts")
            for sy in (-1.0, 1.0):
                d = _unit((0.0, leg_y(zt + 1, sy) - leg_y(zt, sy), 1.0))
                for dz in (-0.07, 0.07):
                    c, r = pole_at(poles[sy], zt + dz)
                    m.add(sw.RATTAN, *_torus(c, d, r + 0.009, 0.012, 20, 5), piece="lashings")
        # the crossing, bound fast: turns of rattan round both poles together, drawn tight round their pair
        for dz in (-0.16, -0.08, 0.0, 0.08):
            (c1, r1), (c2, r2) = pole_at(poles[-1.0], zc + dz), pole_at(poles[1.0], zc + dz)
            hull = shapely.unary_union([Point(c1[:2]).buffer(r1 + 0.009, 16), Point(c2[:2]).buffer(r2 + 0.009, 16)]
                                       ).convex_hull
            ring = np.asarray(hull.exterior.coords)[:-1]
            m.add(sw.RATTAN, *_hoop(np.column_stack([ring, np.full(len(ring), zc + dz)]), 0.012, 5), piece="lashings")
    zb = zc + 0.22  # the crossbar lies in the crotches
    m.add(sw.BELIAN, *_rod((-S / 2 - 0.45, 0, zb), (S / 2 + 0.45, 0, zb), 0.12, 16), piece="crossbar")
    for sx in (-1.0, 1.0):
        for dx in (-0.2, -0.1, 0.1, 0.2):
            m.add(sw.RATTAN, *_torus((sx * S / 2 + dx, 0, zb), ds.X, 0.13, 0.012, 18, 5), piece="lashings")
        # knee braces from the crossbar down to the upper tie
        xb = sx * max(0.3, S / 2 - min(1.2, 0.3 * S))
        m.add(sw.BELIAN, *_rod((xb, 0, zb - 0.08), (sx * S / 2, 0, 0.62 * H), 0.055, 10), piece="struts")

    # two rattan ropes, each of two strands twisted together, down to a loop seat
    z_seat = max(0.45, H - L)
    for x in (-0.3, 0.3):
        z_hi, z_lo = zb - 0.12, z_seat + 0.22
        zz = np.arange(z_hi, z_lo, -0.025)
        for k in range(2):
            ph = 2 * math.pi * zz / 0.11 + k * math.pi
            strand = np.column_stack([x + 0.011 * np.cos(ph), 0.011 * np.sin(ph), zz])
            m.add(sw.RATTAN, *_pipe(strand, 0.011, 5), piece="ropes")
        m.add(sw.RATTAN, *_torus((x, 0, zb), ds.X, 0.14, 0.014, 18, 5), piece="ropes")
    t = np.linspace(0.0, math.pi, 21)
    loop = np.column_stack([-0.3 * np.cos(t), np.zeros_like(t), z_seat + 0.025 + 0.2 * (1 - np.sin(t))])
    loop = np.vstack([[(-0.3, 0.0, z_seat + 0.25)], loop, [(0.3, 0.0, z_seat + 0.25)]])
    m.add(sw.RATTAN, *_pipe(loop, 0.025, 8), piece="seat")
    m.add(sw.TIMBER_LIGHT, *ds.block(-0.26, -0.11, z_seat + 0.045, 0.26, 0.11, z_seat + 0.085), piece="seat board")

    # guy ropes out to stakes, holding the frames against the swing
    def guy(p0, p1):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        s = np.linspace(0, 1, 14)
        line = p0 + s[:, None] * (p1 - p0)
        line[:, 2] -= 0.015 * np.linalg.norm(p1 - p0) * np.sin(math.pi * s)
        m.add(sw.RATTAN, *_pipe(line, 0.012, 5), piece="guy ropes")
        m.add(sw.TIMBER_LIGHT, *ds.block(p1[0] - 0.035, p1[1] - 0.035, 0.0, p1[0] + 0.035, p1[1] + 0.035,
                                         p1[2] + 0.02), piece="stakes")
        m.add(sw.TIMBER_LIGHT, *_xf(ds.frustum(0.05, 0.03, 0.0, 0.05, 8), None, (p1[0], p1[1], p1[2] + 0.02)),
              piece="stakes")

    for sx in (-1.0, 1.0):
        top = (sx * S / 2, 0.0, zc + 0.3)
        guy(top, (sx * (S / 2 + 0.5 * H), 0.0, 0.3))
        for sy in (-1.0, 1.0):
            guy(top, (sx * (S / 2 + 0.15 * H), sy * (a + 0.45 * H), 0.3))

    # the launch platform behind the swing: posts, beams, a deck of planks, a railing and a lashed ladder
    yp = -max(a + 1.6, 0.45 * L + 0.5)
    hx, hy = 1.0, 0.8
    for px in (-hx + 0.08, hx - 0.08):
        for py in (yp - hy + 0.08, yp + hy - 0.08):
            m.add(sw.BELIAN, *_rod((px, py, 0.0), (px, py, P - 0.04), 0.07, 12), piece="platform posts")
    for py in (yp - hy + 0.08, yp + hy - 0.08):
        m.add(sw.BELIAN, *ds.block(-hx, py - 0.06, P - 0.16, hx, py + 0.06, P - 0.04), piece="platform beams")
    n_pl = 11
    w_pl = (2 * hx) / n_pl
    for i in range(n_pl):
        x0 = -hx + i * w_pl
        m.add(sw.TIMBER_LIGHT, *ds.block(x0 + 0.008, yp - hy, P - 0.04, x0 + w_pl - 0.008, yp + hy, P),
              piece="platform deck")
    rail_h = 0.95
    for px, py in ((-hx + 0.05, yp - hy + 0.05), (hx - 0.05, yp - hy + 0.05), (-hx + 0.05, yp + hy - 0.05),
                   (hx - 0.05, yp + hy - 0.05), (-hx + 0.05, yp), (hx - 0.05, yp)):
        m.add(sw.BAMBOO, *_rod((px, py, P), (px, py, P + rail_h), 0.03, 10), piece="railing")
    for z in (P + 0.5, P + rail_h - 0.03):
        for p0, p1 in (((-hx + 0.05, yp - hy + 0.05), (hx - 0.05, yp - hy + 0.05)),
                       ((-hx + 0.05, yp - hy + 0.05), (-hx + 0.05, yp + hy - 0.05)),
                       ((hx - 0.05, yp - hy + 0.05), (hx - 0.05, yp + hy - 0.05))):
            m.add(sw.BAMBOO, *_rod((*p0, z), (*p1, z), 0.022, 8), piece="railing")
    lf = np.array([0.0, yp - hy - 0.45 * P, 0.0])
    lt = np.array([0.0, yp - hy + 0.02, P + 0.5])
    for dx in (-0.22, 0.22):
        m.add(sw.BAMBOO, *_rod(lf + (dx, 0, 0), lt + (dx, 0, 0), 0.035, 10), piece="ladder")
    nr = max(3, int((P + 0.4) / 0.32))
    for i in range(1, nr):
        p = lf + (lt - lf) * i / nr
        m.add(sw.BAMBOO, *_rod(p + (-0.26, 0, 0), p + (0.26, 0, 0), 0.02, 8), piece="ladder")
        for dx in (-0.22, 0.22):
            m.add(sw.RATTAN, *_torus(p + (dx, 0, 0), lt - lf, 0.04, 0.007, 12, 4), piece="lashings")


# =========================================================================== the Terendak hat roof
# Ref: the terendak, the Melanau's wide conical nipah-leaf sun hat, has become Mukah's emblem: the Setia Raja
# mosque's roof and many civic and church roofs in the new town are shaped like it, multi-coloured bands round a
# shallow flared cone (The Star 2010 and 2026 "From sun shield to symbol"; mosqpedia Setia Raja; Sarawak visitor
# guide p. 70). Radial rafters and ring purlins under the shell, a knob on the apex, on a ring of columns.
def _terendak(m, v):
    D, rise, fl, nr, colh = v["diameter"], v["rise"], v["flare"], int(round(v["rings"])), v["column"]
    R = D / 2
    t = 0.1  # the shell's thickness
    p = 1.0 + 1.6 * fl

    def g(u):
        return (1.0 - np.clip(np.asarray(u, float), 0.0, 1.0)) ** p

    fh = 0.3  # the floor's top
    rc = 0.6 * R
    n_c = max(8, int(round(2 * math.pi * rc / 3.2)))
    rcol = min(0.35, max(0.12, 0.1 + 0.012 * D))
    rf = min(rc + 1.2, 0.97 * R)
    m.add(sw.GRANITE, *sw.lathe([(0.0, 0.0), (rf, 0.0), (rf, 0.15), (rf - 0.35, 0.15), (rf - 0.35, fh),
                                 (0.0, fh)], 96), piece="floor")
    seg = 96 if D > 8 else 64
    for i in range(n_c):
        a = 2 * math.pi * i / n_c
        at = (rc * math.cos(a), rc * math.sin(a), 0.0)
        col = [(0.0, fh), (1.3 * rcol, fh), (1.3 * rcol, fh + 0.12), (1.05 * rcol, fh + 0.2), (1.0 * rcol, fh + 0.4),
               (0.93 * rcol, colh - 0.3), (0.9 * rcol, colh), (0.0, colh)]
        m.add(sw.BELIAN, *_xf(sw.lathe(col, 24), None, at), piece="columns")
        cap = [(0.0, colh - 0.42), (0.95 * rcol, colh - 0.42), (1.05 * rcol, colh - 0.36), (1.55 * rcol, colh - 0.08),
               (1.6 * rcol, colh), (0.0, colh)]
        m.add(sw.GOLD, *_xf(sw.lathe(cap, 24), None, at), piece="capitals")
    bh = 0.4
    bt = colh + bh
    m.add(sw.BELIAN, *sw.lathe([(rc - 0.22, colh), (rc + 0.22, colh), (rc + 0.22, bt), (rc - 0.22, bt)], seg),
          piece="ring beam")
    # the frame under the shell: round radial rafters, slim ring purlins lying on them, the shell on the purlins,
    # and a short strut from the ring beam up under every other rafter (over each column)
    hr = min(0.3, 0.08 + 0.006 * D)
    rr_ = 0.5 * hr  # a rafter's radius
    hp = 0.6 * hr  # a purlin's depth
    drop = hp + 2 * rr_  # from the shell's underside down to the rafters' underside
    z0 = max(bt + 0.28 + drop - (rise - t) * float(g(rc / R)), bt - 0.35)  # the rim's underside

    def z_top(r):
        return z0 + t + (rise - t) * g(np.asarray(r) / R)

    def z_under(r):
        return z0 + (rise - t) * g(np.asarray(r) / R)

    k = 48
    outer = [(R * i / k, float(z_top(R * i / k))) for i in range(k + 1)]
    inner = [(R * i / k, float(z_under(R * i / k))) for i in range(k, -1, -3)]
    m.add(sw.ATAP, *sw.lathe(outer + inner, seg), piece="roof")
    n_r = 2 * n_c
    for i in range(n_r):
        a = 2 * math.pi * i / n_r
        rr = np.linspace(0.06 * R, 0.985 * R, 16)
        P = np.column_stack([rr * math.cos(a), rr * math.sin(a), z_under(rr) - hp - rr_ + 0.006])
        m.add(sw.BELIAN, *_pipe(P, rr_, 12), piece="rafters")
    for r in np.arange(0.15 * R, 0.93 * R, max(1.0, R / 7)):
        w = 0.5 * hp
        za_, zb_ = float(z_under(r - w)), float(z_under(r + w))
        m.add(sw.TIMBER_LIGHT, *sw.lathe([(r - w, za_ - hp), (r + w, zb_ - hp), (r + w, zb_ + 0.005),
                                          (r - w, za_ + 0.005)], seg), piece="purlins")
    for i in range(n_c):
        a = 2 * math.pi * i / n_c
        top = float(z_under(rc)) - drop + 0.02
        post = ds.block(-0.1, -0.1, bt - 0.01, 0.1, 0.1, max(top, bt + 0.2))
        m.add(sw.BELIAN, *_xf(post, _rot(ds.Z, a), (rc * math.cos(a), rc * math.sin(a), 0.0)), piece="struts")
    # the bamboo rim hoop, the painted bands and their motifs, the apex knob
    rim = [(R - 0.05 + 0.06 * math.cos(q), z0 + t / 2 + 0.07 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 10,
                                                                                                    endpoint=False)]
    m.add(sw.BAMBOO, *sw.lathe(rim, seg), piece="rim")
    if nr:
        wb = min(0.4, 0.28 * R / nr)

        def fn(s, tt, n):
            return tt * np.cos(s), tt * np.sin(s), z_top(tt) + n

        for i in range(nr):
            rb = R * (0.14 + 0.78 * (i + 0.5) / nr)
            rr = np.linspace(rb - wb, rb + wb, 4)
            prof = [(r, float(z_top(r)) + 0.035) for r in rr] + [(r, float(z_top(r)) - 0.01) for r in rr[::-1]]
            m.add(sw.MOTIF_RED, *sw.lathe(prof, seg), piece="bands")
            for re in (rb - wb, rb + wb):  # a black line along each edge
                m.add(sw.MOTIF_BLACK, *_torus((0, 0, float(z_top(re)) + 0.03), ds.Z, re, 0.022, seg, 4),
                      piece="band edges")
            hm = 0.78 * wb  # a diamond's half-width along the ring, in metres: the same as its half-height
            cnt = int(min(160, max(8, 2 * math.pi * rb / (2.6 * hm))))
            dia, dots = [], []
            ha = hm / rb
            for j in range(cnt):
                c = 2 * math.pi * j / cnt
                dia.append(Polygon([(c - ha, rb), (c, rb - 0.78 * wb), (c + ha, rb), (c, rb + 0.78 * wb)]))
                dots.append(box(c + math.pi / cnt - 0.18 * ha, rb - 0.2 * wb, c + math.pi / cnt + 0.18 * ha,
                                rb + 0.2 * wb))
            _mapped(m, sw.MOTIF_YELLOW, shapely.unary_union(dia), fn, 0.02, 0.05, "band motifs", strip=0.08,
                    tol=1e-5, seg=1.0)  # small flat diamonds: their four corners are enough
            _mapped(m, sw.MOTIF_WHITE, shapely.unary_union(dots), fn, 0.02, 0.048, "band dots", strip=0.08, tol=1e-5,
                    seg=1.0)
    # raised radial ribs (the hat's stiffening ribs) on the shell from the knob to the rim
    for i in range(n_r):
        a = 2 * math.pi * (i + 0.5) / n_r
        rr = np.linspace(0.05 * R, R - 0.1, 18)
        P = np.column_stack([rr * math.cos(a), rr * math.sin(a), z_top(rr) + 0.006])
        m.add(sw.BAMBOO, *_pipe(P, 0.035, 6, squash=0.6), piece="ribs")
    s = min(1.0, 0.25 + 0.04 * D)
    za = z0 + rise
    knob = [(0.0, za - 0.1 * s), (0.32 * s, za - 0.1 * s), (0.32 * s, za + 0.02 * s), (0.2 * s, za + 0.06 * s),
            (0.26 * s, za + 0.2 * s), (0.26 * s, za + 0.3 * s), (0.18 * s, za + 0.38 * s), (0.06 * s, za + 0.45 * s),
            (0.05 * s, za + 0.62 * s), (0.0, za + 0.75 * s)]
    m.add(sw.GOLD, *sw.lathe(knob, 32), piece="apex knob")


# =========================================================================== the plaza paving medallion
# Ref: Kuching Waterfront and its civic squares are paved with round inlaid medallions of cut granite and coloured
# stone round a hibiscus (the national flower), a compass star or Dayak curls; the waterfront art projects took
# their motifs from traditional Dayak designs (dayakdaily "street art project adds colourful touch to Kuching
# Waterfront"; Sarawak Tourism, Kuching Waterfront). Each ring course is cut into stones with grout joints.
def _sector(r0: float, r1: float, a0: float, a1: float) -> Polygon:
    k = max(3, int(math.ceil((a1 - a0) / 0.05)) + 1)
    a = np.linspace(a0, a1, k)
    return Polygon(np.vstack([np.column_stack([r1 * np.cos(a), r1 * np.sin(a)]),
                              np.column_stack([r0 * np.cos(a[::-1]), r0 * np.sin(a[::-1])])]))


def _medallion(m, v):
    D, nr, npet, nc, style = (v["diameter"], int(round(v["rings"])), int(round(v["petals"])), int(round(v["colours"])),
                              int(round(v["style"])))
    R = D / 2
    gj = 0.008  # the grout joints
    rng = _rng(5)
    palette = (("grey", sw.GRANITE), ("red", sw.TERRACOTTA), ("cream", CREAM_STONE), ("black", BASALT))[:nc]
    m.add(ds.CONCRETE, *ds.prism(ds.circle(0.0, 0.0, R, 96), -0.05, 0.0), piece="bed")
    m.add(ds.CONCRETE, *ds.prism(ds.circle(0.0, 0.0, R - 0.003, 96), 0.0, PAVE_TOP - 0.008), piece="grout")

    def stone(idx: int, poly):
        word, colour = palette[idx % nc]
        top = PAVE_TOP - float(rng.uniform(0.0, 0.0015))
        _flat(m, colour, poly.buffer(-gj / 2, join_style=2), 0.0, top, f"{word} stones", tol=1e-4)

    rm = R * (0.42 if nr <= 4 else 0.34)  # the motif's radius
    width = (R - rm) / nr
    for i in range(nr):
        r0, r1 = rm + i * width, rm + (i + 1) * width
        rmid = (r0 + r1) / 2
        ls = min(0.6, max(0.22, 1.3 * width))
        n = int(min(120, max(8, round(2 * math.pi * rmid / ls))))
        da = 2 * math.pi / n
        if i == 1 and nr >= 3:  # a ring of Dayak 'bamboo shoot' teeth in two colours
            for k in range(n):
                a = k * da
                up = Polygon([(r0 * math.cos(a), r0 * math.sin(a)), (r1 * math.cos(a + da / 2), r1 * math.sin(a + da / 2)),
                              (r0 * math.cos(a + da), r0 * math.sin(a + da))])
                dn = Polygon([(r1 * math.cos(a + da / 2), r1 * math.sin(a + da / 2)),
                              (r0 * math.cos(a + da), r0 * math.sin(a + da)),
                              (r1 * math.cos(a + 1.5 * da), r1 * math.sin(a + 1.5 * da))])
                stone(1, up)
                stone(0, dn)
            continue
        for k in range(n):
            idx = k if i == nr - 1 else i + (k % 2 if nc > 2 and i % 2 else 0)
            stone(idx, _sector(r0, r1, k * da, (k + 1) * da))

    # the motif in the middle
    red, dark, yellow = [], [], []
    hw = math.pi / npet
    if style == 0:  # a hibiscus: a cut stone for each petal, a dark vein in it, a yellow heart with its stamens
        for k in range(npet):
            c = 2 * math.pi * k / npet
            t = np.linspace(-1.0, 1.0, 25)
            psi = c + t * hw * 0.86
            r = rm * (0.2 + 0.72 * (1 - t ** 2) ** 0.35 + 0.05 * np.cos(3 * math.pi * t) * (1 - t ** 2))
            pts = list(zip(r * np.cos(psi), r * np.sin(psi)))
            pts += [(0.17 * rm * math.cos(c + 0.3 * hw), 0.17 * rm * math.sin(c + 0.3 * hw)),
                    (0.17 * rm * math.cos(c - 0.3 * hw), 0.17 * rm * math.sin(c - 0.3 * hw))]
            petal = Polygon(pts).buffer(0).buffer(-gj / 2, join_style=2)
            vein = LineString([(0.36 * rm * math.cos(c), 0.36 * rm * math.sin(c)),
                               (0.76 * rm * math.cos(c), 0.76 * rm * math.sin(c))]).buffer(max(0.012, 0.018 * rm), 6)
            red.append(petal.difference(vein.buffer(gj / 2)))
            dark.append(vein)
        heart = Point(0, 0).buffer(0.13 * rm, 32)
        for k in range(5):
            a = 2 * math.pi * k / 5
            dot = Point(0.075 * rm * math.cos(a), 0.075 * rm * math.sin(a)).buffer(0.022 * rm, 10)
            dark.append(dot)
            heart = heart.difference(dot.buffer(gj / 2))
        yellow.append(heart)
    elif style == 1:  # a compass star: wide long rays, shorter rays between them, each split light and dark,
        # round a ring and a rosette
        rb = 0.42 * rm  # where the rays are widest
        for k in range(2 * npet):  # each ray a kite from the ring out to its tip, clear of its neighbours
            c = math.pi * k / npet
            long_ = k % 2 == 0
            rl = rm * (0.97 if long_ else 0.66)
            half = hw * (0.62 if long_ else 0.36)
            tip = (rl * math.cos(c), rl * math.sin(c))
            bl = (rb * math.cos(c + half), rb * math.sin(c + half))
            br = (rb * math.cos(c - half), rb * math.sin(c - half))
            mid = (0.2 * rm * math.cos(c), 0.2 * rm * math.sin(c))
            ring_cut = Point(0, 0).buffer(0.2 * rm + gj, 48)
            red.append(Polygon([mid, bl, tip]).buffer(-gj / 2, join_style=2).difference(ring_cut))
            dark.append(Polygon([mid, tip, br]).buffer(-gj / 2, join_style=2).difference(ring_cut))
        dark.append(Point(0, 0).buffer(0.2 * rm, 48).difference(Point(0, 0).buffer(0.15 * rm + gj, 48)))
        yellow.append(Point(0, 0).buffer(0.15 * rm, 32))
        rays = shapely.unary_union(red + dark).buffer(gj, join_style=2)
        band = Point(0, 0).buffer(0.62 * rm, 96).difference(Point(0, 0).buffer(0.54 * rm, 96))
        dark += list(_polygons(band.difference(rays), 1e-6))  # the compass ring, cut round the rays
    else:  # Dayak spiral curls round a rosette
        for k in range(npet):
            c = 2 * math.pi * k / npet
            s = min(1.0, 8.0 / npet)
            cx, cy = 0.62 * rm * math.cos(c), 0.62 * rm * math.sin(c)
            sp = _spiral(cx, cy, 0.07 * s * rm, 0.26 * s * rm, 1.3, a0=c + math.pi, sense=1.0)
            tail = np.array([(0.2 * rm * math.cos(c - 0.4 * hw), 0.2 * rm * math.sin(c - 0.4 * hw))])
            curl = LineString(np.vstack([tail, sp[::-1]])).buffer(0.035 * s * rm + 0.01, 8)
            dark.append(curl)
            red.append(Point(cx, cy).buffer(0.045 * s * rm, 12).difference(curl.buffer(gj / 2)))
        ros = Point(0, 0).buffer(0.13 * rm, 32)
        yellow.append(ros)
    # the motif is cut from the chosen stones too: its red in red stone, its dark in black (or grey when there is
    # no black), its heart in cream (or red, or grey)
    words = dict(palette)
    look = {"red": "red", "dark": "black" if "black" in words else "grey",
            "heart": "cream" if "cream" in words else ("grey" if nc == 2 else "red")}
    motif = shapely.unary_union(red + dark + yellow)
    for g, part in ((red, "red"), (dark, "dark"), (yellow, "heart")):
        word = look[part]
        for poly in g:
            _flat(m, words[word], poly, 0.0, PAVE_TOP, f"{word} motif", tol=1e-4)
    field = Point(0, 0).buffer(rm, 96).difference(motif.buffer(gj, join_style=2))
    nf = max(6, min(24, npet))
    for k in range(nf):  # the plain stones round the motif
        wedge = Polygon([(0, 0)] + [(2 * rm * math.cos(a), 2 * rm * math.sin(a))
                                    for a in np.linspace(2 * math.pi * (k + 0.5) / nf, 2 * math.pi * (k + 1.5) / nf, 6)])
        for poly in _polygons(field.intersection(wedge), 1e-6):
            stone(0 if nc < 3 else 2, poly)


# =========================================================================== the lamp post with a Dayak motif
# Ref: Kuching's waterfront and civic streets use hornbill and Dayak-curl street furniture (the hornbill, the
# Dayaks' revered messenger bird, on the Kenyalang interchange and the Darul Hana bridge's towers; motif-painted
# bollards by UNIMAS) (dayakdaily; Borneo Post "that big bird hornbill is its name"; Sarawak Tourism). A stepped base,
# a cast pedestal with its service door, a tapered octagonal post wrapped in a pierced curl band, arms ending in
# hornbill heads (or curled fern shoots) holding hexagonal lanterns.
def _beak_edge(beak: Polygon, x: float, lower: bool = True) -> float:
    """The z of the beak's lower (or upper) edge at *x*."""
    cut = beak.intersection(LineString([(x, -10.0), (x, 10.0)]))
    zs = np.asarray(cut.coords)[:, 1] if not cut.is_empty else np.array([0.0])
    return float(zs.min() if lower else zs.max())


def hornbill_head(k: float) -> list:
    """A stylised rhinoceros-hornbill head *k* long, beak forward (+x) and down, in (x, z) from the back of its
    head, carved in relief: [(outline, half thickness, layer)] for the layers "head" (head and neck, the rounded
    crown standing above it and the crest feathers at its back), "beak" (the beak, its raised ridge), "teeth" (the
    serrations along the beak's cutting edge, set into it), "casque" (the upturned horn and its raised, grooved
    ridge), "eye" (the ring round the eye, standing above the crown) and "pupil" (set in the ring, the highest)."""
    head = Point(0.18 * k, 0.0).buffer(0.2 * k, 24)
    neck = box(-0.12 * k, -0.15 * k, 0.12 * k, 0.1 * k)
    crest = Polygon([(-0.12 * k, 0.1 * k), (-0.2 * k, 0.16 * k), (-0.1 * k, 0.13 * k), (-0.17 * k, 0.21 * k),
                     (-0.04 * k, 0.16 * k), (-0.08 * k, 0.24 * k), (0.04 * k, 0.19 * k), (0.06 * k, 0.12 * k)])
    beak = Polygon([(0.3 * k, 0.12 * k), (0.55 * k, 0.1 * k), (0.8 * k, 0.02 * k), (0.98 * k, -0.12 * k),
                    (1.04 * k, -0.26 * k), (0.96 * k, -0.2 * k), (0.78 * k, -0.1 * k), (0.52 * k, -0.04 * k),
                    (0.3 * k, -0.1 * k)])
    eye_c = Point(0.16 * k, 0.04 * k)
    crown = Point(0.16 * k, 0.03 * k).buffer(0.15 * k, 20)
    ridge = LineString([(0.34 * k, 0.1 * k), (0.56 * k, 0.085 * k), (0.8 * k, 0.005 * k), (0.97 * k, -0.14 * k)]
                       ).buffer(0.022 * k, 6).intersection(beak.buffer(-0.004 * k))
    teeth = []
    for i in range(7):  # serrations along the cutting edge, their roots inside the beak
        x = 0.42 * k + 0.075 * k * i
        z = _beak_edge(beak, x)
        teeth.append(Polygon([(x - 0.025 * k, z + 0.03 * k), (x + 0.025 * k, z + 0.03 * k), (x + 0.012 * k,
                                                                                            z - 0.035 * k)]))
    casque = Polygon([(0.24 * k, 0.12 * k), (0.42 * k, 0.27 * k), (0.66 * k, 0.29 * k), (0.84 * k, 0.24 * k),
                      (0.94 * k, 0.33 * k), (0.97 * k, 0.4 * k), (0.86 * k, 0.37 * k), (0.8 * k, 0.3 * k),
                      (0.74 * k, 0.12 * k), (0.72 * k, 0.04 * k), (0.55 * k, 0.09 * k), (0.4 * k, 0.105 * k)])
    grooves = shapely.unary_union([LineString([(0.36 * k, 0.17 * k), (0.62 * k, 0.215 * k), (0.84 * k, 0.29 * k)]),
                                   LineString([(0.5 * k, 0.24 * k), (0.66 * k, 0.255 * k), (0.86 * k, 0.33 * k)])]
                                  ).buffer(0.01 * k, 4)
    casque_ridge = casque.buffer(-0.035 * k, join_style=2).difference(grooves)
    eye = eye_c.buffer(0.075 * k, 20).difference(eye_c.buffer(0.04 * k, 16))
    pupil = eye_c.buffer(0.05 * k, 16)
    head_all = shapely.unary_union([head, neck, crest])
    return [(head_all, 0.03, "head"), (crown, 0.042, "head"), (crest, 0.036, "head"),
            (beak.difference(head_all), 0.022, "beak"), (ridge, 0.03, "beak"),
            (shapely.unary_union(teeth).difference(head_all), 0.018, "teeth"),
            (casque, 0.026, "casque"), (casque_ridge, 0.034, "casque"),
            (eye, 0.046, "eye"), (pupil, 0.05, "pupil")]


def hornbill_hang(k: float) -> tuple:
    """(x, z): where a lantern chain's first link hangs through the beak, just behind its tip."""
    beak = Polygon([(0.98 * k, -0.12 * k), (1.04 * k, -0.26 * k), (0.96 * k, -0.2 * k), (0.78 * k, -0.1 * k)])
    x = 0.97 * k
    return x, _beak_edge(beak, x) + 0.012


def _lantern(m, c, rl: float, hl: float):
    """A hexagonal lantern *hl* tall hanging with its top at *c*: frame, glass and a lamp inside."""
    cx, cy, ztop = c
    z0, z1 = ztop - hl, ztop - 0.07
    at = (cx, cy, 0.0)
    m.add(sw.CAST_IRON, *_xf(sw.lathe([(0.0, z1 - 0.01), (1.18 * rl, z1 - 0.01), (1.18 * rl, z1 + 0.01),
                                        (0.35 * rl, ztop - 0.005), (0.0, ztop + 0.03)], 6), None, at),
          piece="lantern frames")
    m.add(sw.CAST_IRON, *_xf(sw.lathe([(0.0, z0 - 0.07), (0.25 * rl, z0 - 0.06), (0.75 * rl, z0 - 0.02),
                                        (1.06 * rl, z0), (1.06 * rl, z0 + 0.025), (0.0, z0 + 0.025)], 6), None, at),
          piece="lantern frames")
    m.add(sw.CAST_IRON, *_xf(ds._ellipsoid(0, 0, ztop + 0.045, 0.025, 0.025, 0.025, 8, 5), None, at),
          piece="lantern frames")
    for i in range(6):
        a = 2 * math.pi * i / 6
        p = np.array([cx + rl * math.cos(a), cy + rl * math.sin(a)])
        m.add(sw.CAST_IRON, *_rod((*p, z0 + 0.02), (*p, z1), 0.009, 6), piece="lantern frames")
        b = 2 * math.pi * (i + 1) / 6
        q = np.array([cx + rl * math.cos(b), cy + rl * math.sin(b)])
        mid, d = (p + q) / 2, q - p
        L = float(np.linalg.norm(d))
        pane = ds.block(-L / 2 + 0.01, -0.002, z0 + 0.03, L / 2 - 0.01, 0.002, z1 - 0.005)
        m.add(ds.GLASS, *_xf(pane, _rot(ds.Z, math.atan2(d[1], d[0])), (*(mid * 0.985 + np.array([cx, cy]) * 0.015),
                                                                         0.0)), piece="lantern glass")
    m.add(ds.LIGHT, *ds._ellipsoid(cx, cy, z0 + 0.45 * hl, 0.45 * rl, 0.45 * rl, 0.3 * hl, 12, 8), piece="lamps")
    # the lamp's holder: a socket on a rod from the lantern's roof
    zs = z0 + 0.45 * hl + 0.27 * hl
    m.add(sw.CAST_IRON, *_rod((cx, cy, zs - 0.03), (cx, cy, z1 + 0.005), 0.008, 8), piece="lantern frames")
    m.add(sw.CAST_IRON, *ds._moved(ds.frustum(0.03, 0.022, zs - 0.045, zs + 0.01, 12), cx, cy), piece="lantern frames")


def _lamp_post(m, v):
    H, na, band, bw, style = v["height"], int(round(v["arms"])), v["band"], v["base"], int(round(v["style"]))
    b = bw / 2
    m.add(sw.GRANITE, *ds.block(-b, -b, 0.0, b, b, 0.12), piece="base")
    m.add(sw.GRANITE, *ds.block(-0.78 * b, -0.78 * b, 0.12, 0.78 * b, 0.78 * b, 0.3), piece="base")
    m.add(sw.GRANITE, *ds._turned(ds.frustum(0.78 * b * math.sqrt(2), 0.56 * b * math.sqrt(2), 0.3, 0.38, 4),
                                   math.pi / 4), piece="base")
    rp0 = min(0.22, 0.5 * b)
    zp0, zp1 = 0.38, 0.38 + min(1.0, 0.15 * H)
    r_lo, r_hi = 0.1, 0.065
    Hp = H - 0.75  # the post's top (the finial goes on up to H)

    def r_post(z):
        return r_lo + (r_hi - r_lo) * (np.asarray(z) - zp1) / (Hp - zp1)

    ped = [(0.0, zp0), (rp0, zp0), (rp0, zp0 + 0.06), (0.86 * rp0, zp0 + 0.1), (0.8 * rp0, zp0 + 0.14),
           (0.8 * rp0, zp1 - 0.2), (0.9 * rp0, zp1 - 0.16), (0.9 * rp0, zp1 - 0.1), (0.6 * rp0, zp1 - 0.04),
           (r_lo * 1.15, zp1), (0.0, zp1)]
    m.add(sw.CAST_IRON, *sw.lathe(ped, 32), piece="post")
    m.add(sw.CAST_IRON, *sw.lathe([(0.0, zp1 - 0.01), (r_lo, zp1 - 0.01), (r_hi, Hp), (0.0, Hp)], 8), piece="post")
    dz0 = zp0 + 0.16
    dz1 = max(dz0 + 0.12, min(zp1 - 0.12, zp0 + 0.62))
    yd = -0.8 * rp0
    m.add(sw.CAST_IRON, *ds.block(-0.075, yd - 0.016, dz0, 0.075, yd + 0.03, dz1), piece="door")
    m.add(ds.BRASS, *_rod((0.045, yd - 0.016, (dz0 + dz1) / 2), (0.045, yd - 0.032, (dz0 + dz1) / 2), 0.008, 8),
          piece="door handle")
    # the motif band: a copper sleeve wrapped in Orang Ulu curls, six units round in near-square cells, row on row
    # (each row turned half a unit), the eyes' pupils and the scale dots standing higher; on a short post the band
    # starts lower, just over the pedestal, so it keeps its length as far as the arms' braces allow
    top_limit = Hp - 0.99  # under the arms' curled braces
    zb0 = min(zp1 + 0.45, max(zp1 + 0.06, top_limit - band))
    bl = max(0.0, min(band, top_limit - zb0))
    collars = [zp1 + 0.02, Hp - 0.04, Hp - 0.72]
    if bl > 0.05:
        zb1 = zb0 + bl
        rs = lambda z: r_post(z) + 0.012  # noqa: E731
        m.add(sw.COPPER, *sw.lathe([(0.0, zb0), (float(rs(zb0)), zb0), (float(rs(zb1)), zb1), (0.0, zb1)], 32),
              piece="motif band")
        r_ref = float(rs((zb0 + zb1) / 2))
        nu = 6
        uw = 2 * math.pi * r_ref / nu
        rows = max(1, int(round(bl / uw)))
        uh = bl / rows
        fn = _on_cylinder(r_ref, 0.0, zb0, radius=rs)
        u = aso_unit(0.97 * uw, 0.94 * uh)
        body = shapely.unary_union([u[key] for key in ("body", "hooks", "teeth", "eyes")])
        for row in range(rows):  # one unit drawn, copied round (rows staggered by half a unit)
            off = 0.5 * (row % 2) * uw
            one = _mapped_meshes(affinity.translate(body, off + uw / 2, (row + 0.5) * uh), fn, -0.002, 0.012, 0.3,
                                 1.4e-3, 0.06)
            one += _mapped_meshes(affinity.translate(u["detail"], off + uw / 2, (row + 0.5) * uh), fn, -0.002,
                                  0.018, 0.3, 1.2e-3, 0.06)
            _round_copies(m, sw.COPPER, one, nu, "motif band", uw / r_ref)
        collars += [zb0 - 0.01, zb1 + 0.01]
    for z in collars:
        m.add(sw.CAST_IRON, *_torus((0, 0, z), ds.Z, float(r_post(z)) + 0.008, 0.018, 24, 6), piece="collars")
    # the arms, each ending in a hornbill head (or a curled fern shoot) with a lantern hanging from it
    Lr = 0.72
    za = Hp - 0.55
    for i in range(na):
        a = 2 * math.pi * i / na
        ca, sa = math.cos(a), math.sin(a)
        rho = np.linspace(0.04, Lr, 18)
        zz = za + 0.25 * np.sin(0.5 * math.pi * rho / Lr)
        m.add(sw.CAST_IRON, *_pipe(np.column_stack([rho * ca, rho * sa, zz]), 0.03, 10), piece="arms")
        # a curled brace from the post up under the arm, its outer curl touching the arm
        sp = _spiral(0.34, za + 0.04, 0.03, 0.12, 1.1, a0=-0.3, sense=1.0, n=26)
        brace = np.vstack([[[0.04, za - 0.42]], [[0.14, za - 0.28]], sp[::-1]])
        m.add(sw.CAST_IRON, *_pipe(np.column_stack([brace[:, 0] * ca, brace[:, 0] * sa, brace[:, 1]]), 0.016, 8),
              piece="arms")
        ze = za + 0.25
        R = _rot(ds.Z, a)
        if style == 0:
            k = 0.42
            at = (Lr * ca, Lr * sa, ze)
            looks = {"head": (sw.MOTIF_BLACK, "hornbill heads"), "beak": (sw.MOTIF_YELLOW, "beaks"),
                     "teeth": (sw.MOTIF_RED, "beak teeth"), "casque": (sw.MOTIF_RED, "casques"),
                     "eye": (sw.MOTIF_WHITE, "eyes"), "pupil": (sw.MOTIF_BLACK, "pupils")}
            for g, half, layer in hornbill_head(k):
                colour, piece = looks[layer]
                _put(m, colour, g, -half, half, piece, R, at, tol=3e-4)
            # a carved collar where the head meets the arm: two rings and a band of feathers between them
            axis = np.array([ca, sa, 0.0])
            for dx in (-0.075, -0.025):
                c = np.array([(Lr + dx) * ca, (Lr + dx) * sa, ze])
                m.add(sw.GOLD, *_torus(c, axis, 0.034, 0.009, 20, 6), piece="neck collars")
            for j in range(10):
                q = 2 * math.pi * j / 10
                feather = Polygon([(-0.07, -0.012), (-0.03, -0.014), (-0.015, 0.0), (-0.03, 0.014), (-0.07, 0.012)])
                e = np.array([-sa * math.cos(q), ca * math.cos(q), math.sin(q)])  # out from the arm
                V, F = ds.extrude(feather, axis, np.cross(e, axis), 0.026, 0.044)
                m.add(sw.GOLD, *_orient(V + np.array([Lr * ca, Lr * sa, ze]), F), piece="neck collars")
            hx, hz = hornbill_hang(k)
            tip, top = Lr + hx, ze + hz
        else:
            sp = _spiral(Lr + 0.12, ze + 0.04, 0.025, 0.12, 1.4, a0=math.pi, sense=-1.0, n=34)
            path = np.vstack([[[Lr, ze]], sp[::-1]])
            r = np.linspace(0.03, 0.012, len(path))
            m.add(sw.CAST_IRON, *_pipe(np.column_stack([path[:, 0] * ca, path[:, 0] * sa, path[:, 1]]), r, 10),
                  piece="fern scrolls")
            low = int(np.argmin(path[:, 1] - r))
            tip, top = float(path[low, 0]), float(path[low, 1] - r[low] + 0.006)
        # a short chain, its first link through the beak (or round the scroll), the lantern on its last link
        for j in range(3):
            zc = top - 0.022 - 0.035 * j
            axis = (-sa, ca, 0.0) if j % 2 == 0 else (ca, sa, 0.0)
            m.add(sw.CAST_IRON, *_torus((tip * ca, tip * sa, zc), axis, 0.022, 0.005, 12, 4),
                  piece="lantern frames")
        _lantern(m, (tip * ca, tip * sa, top - 0.176), 0.12, 0.42)
    fin = [(0.0, Hp - 0.02), (0.11, Hp - 0.02), (0.11, Hp + 0.05), (0.07, Hp + 0.08), (0.07, Hp + 0.12)]
    for q in np.linspace(-0.5 * math.pi, 0.5 * math.pi, 9)[1:-1]:
        fin.append((0.09 * math.cos(q), Hp + 0.21 + 0.09 * math.sin(q)))
    fin += [(0.03, Hp + 0.31), (0.045, Hp + 0.38), (0.012, H - 0.1), (0.0, H)]
    m.add(sw.GOLD, *sw.lathe(fin, 24), piece="finial")


# =========================================================================== the gong rack
# Ref: tawak-tawak were "hung in pairs, a foot apart, facing each other from a carved wooden stand"; old Borneo
# bronze gongs have a deep rim and a prominent boss and are 44-46 cm across, 11-15 cm deep (Roots.gov.sg collection;
# Michael Backman tawak listings; Horniman Museum); they made the music for longhouse dancing. Carved belian frame
# with curled fern tops, the gongs hung by rattan loops in two staggered rows.
def _ellipse_loop(c, e1, e2, a1: float, a2: float, r: float, n1: int = 24, n2: int = 6):
    """A closed rattan loop: an ellipse *a1* x *a2* in the plane of e1, e2 round *c*, *r* thick."""
    e1, e2 = _unit(e1), _unit(e2)
    nrm = np.cross(e1, e2)
    t = np.linspace(0, 2 * math.pi, n1, endpoint=False)
    P = np.asarray(c, float) + a1 * np.cos(t)[:, None] * e1 + a2 * np.sin(t)[:, None] * e2
    T = -a1 * np.sin(t)[:, None] * e1 + a2 * np.cos(t)[:, None] * e2
    N = np.cross(T, nrm)
    N /= np.linalg.norm(N, axis=1)[:, None]
    a = np.linspace(0, 2 * math.pi, n2, endpoint=False)
    rings = P[:, None, :] + r * (np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] * nrm)
    return _loft(rings, closed=True)


def gong_profile(d: float) -> list:
    """(r, z) round a bronze gong *d* across: its face (z = 0 .. th, raised rings on it) and the deep turned-down
    rim behind it."""
    R = d / 2
    th = max(0.003, 0.008 * d)
    e = 0.004 + 0.006 * d
    fd = 0.16 * d
    return [(0.0, th), (0.22 * R, th), (0.24 * R, th + e), (0.3 * R, th + e), (0.32 * R, th), (0.6 * R, th),
            (0.62 * R, th + 0.7 * e), (0.66 * R, th + 0.7 * e), (0.68 * R, th), (0.97 * R, th), (R, 0.0), (R, -fd),
            (R - 1.5 * th, -fd), (R - 1.5 * th, 0.0), (0.0, 0.0)]


def _gong_rack(m, v):
    L, n, big, Ht = v["length"], int(round(v["gongs"])), v["largest"], v["height"]
    hs = min(0.3, 0.2 * Ht)  # the scroll tops' height
    Hb = Ht - hs  # the top beam's top
    xp = L / 2 - 0.065
    for sx in (-1.0, 1.0):
        foot = Polygon([(-0.34, 0.0), (0.34, 0.0), (0.34, 0.05), (0.27, 0.1), (-0.27, 0.1), (-0.34, 0.05)])
        x0, x1 = sorted((sx * (L / 2 - 0.13), sx * L / 2))
        m.add(sw.BELIAN, *ds.side_profile(foot, x0, x1), piece="feet")
        for y in (-0.3, 0.3):
            m.add(sw.BELIAN, *_xf(ds._ellipsoid(0, 0, 0, 0.05, 0.035, 0.035, 10, 6), None, (sx * xp, y, 0.06)),
                  piece="feet")
        m.add(sw.BELIAN, *_xf(sw.lathe([(0.0, 0.1), (0.058, 0.1), (0.058, Hb - 0.02), (0.0, Hb - 0.02)], 16), None,
                              (sx * xp, 0.0, 0.0)), piece="posts")
        # a curled fern-shoot top carved from the post
        sp = _spiral(-sx * 0.06 * hs / 0.28, 0.6 * hs, 0.02 * hs / 0.28, 0.1 * hs / 0.28, 1.25, a0=0.0 if sx > 0
                     else math.pi, sense=1.0 if sx > 0 else -1.0, n=30)
        stem = np.vstack([[[0.0, 0.0]], [[0.0, 0.25 * hs]], sp[::-1]])
        g = LineString(stem).buffer(0.018 * hs / 0.28 + 0.004, 8)  # a slim carved line: the open curl shows
        x_0, z_0, x_1, z_1 = g.bounds
        g = affinity.translate(g, sx * xp, Hb - 0.02 - z_0 + (hs + 0.02 - (z_1 - z_0)))
        g = g.union(box(sx * xp - 0.04, Hb - 0.03, sx * xp + 0.04, Hb + 0.05))
        x_0, z_0, x_1, z_1 = g.bounds
        g = affinity.translate(g, 0.0, Ht - z_1)
        g = g.intersection(box(-L / 2, Hb - 0.04, L / 2, Ht))
        _put(m, sw.BELIAN, g, -0.04, 0.04, "scroll tops")
    m.add(sw.BELIAN, *ds.block(-L / 2 + 0.005, -0.06, Hb - 0.13, L / 2 - 0.005, 0.06, Hb), piece="top beam")
    m.add(sw.BELIAN, *ds.block(-xp, -0.045, 0.22, xp, 0.045, 0.32), piece="stretcher")
    nu = max(1, int(round((L - 0.4) / 0.45)))
    uw = (L - 0.4) / nu
    for k in range(nu):
        u = aso_unit(0.96 * uw, 0.11)
        for key in ("body", "hooks", "teeth", "eyes"):
            g = affinity.translate(u[key], -L / 2 + 0.2 + (k + 0.5) * uw, Hb - 0.065)
            for y0, y1 in ((0.058, 0.074), (-0.074, -0.058)):
                _put(m, sw.BELIAN, g, y0, y1, "carving", tol=1e-4)
        g = affinity.translate(u["detail"], -L / 2 + 0.2 + (k + 0.5) * uw, Hb - 0.065)
        for y0, y1 in ((0.058, 0.078), (-0.078, -0.058)):  # the pupils and dots painted on, both faces
            _put(m, sw.MOTIF_RED, g, y0, y1, "carving paint", tol=1e-4)
    # the gongs: bronze, bossed, graduated in size, hung in two staggered rows on rattan loops; the largest is the
    # slider's size, the rest step down, spaced so neighbours in a row clear each other (all shrunk alike only if
    # the rack is too short for them)
    d_all = np.array([big * (1.0 - 0.45 * i / max(1, n - 1)) for i in range(n)])
    gap = 0.02
    span = lambda d: float(d[0] / 2 + d[-1] / 2 + sum((d[i] + d[i + 1]) / 4 + gap / 2  # noqa: E731
                                                       for i in range(n - 1)))
    d_all *= min(1.0, (L - 0.3) / span(d_all), (Hb - 0.3) / d_all[0])
    xg = [-span(d_all) / 2 + d_all[0] / 2]
    for i in range(n - 1):
        xg.append(xg[-1] + (d_all[i] + d_all[i + 1]) / 4 + gap / 2)
    for i in range(n):
        x = xg[i]
        front = i % 2 == 0
        d = float(d_all[i])
        yr = (-1 if front else 1) * (0.065 + 0.16 * d + 0.01)  # its deep rim clears the stretcher
        zg = Hb - 0.25 - d / 2
        tilt = 0.12
        R = _rot(ds.X, (1 if front else -1) * (math.pi / 2 - tilt))
        m.add(ds.BRASS, *_xf(sw.lathe(gong_profile(d), 48), R, (x, yr, zg)), piece="gongs")
        rb = 0.17 * d / 2 * 2
        th = max(0.003, 0.008 * d)
        boss = [(0.0, th - 0.002), (0.62 * rb, th - 0.002), (0.62 * rb, th + 0.01), (0.52 * rb, th + 0.014)]
        for q in np.linspace(0.0, 0.5 * math.pi, 8)[1:]:
            boss.append((0.5 * rb * math.cos(q), th + 0.014 + 0.4 * rb * math.sin(q)))
        boss[-1] = (0.0, boss[-1][1])
        m.add(sw.GOLD, *_xf(sw.lathe(boss, 32), R, (x, yr, zg)), piece="gong bosses")
        top = np.array([x, yr, zg]) + R @ np.array([0.0, d / 2 - 0.02, -0.04])
        zt = Hb + 0.015
        c = np.array([x, (top[1] + 0.0) / 2, (top[2] + zt) / 2])
        for dx in (-0.012, 0.012):
            m.add(sw.RATTAN, *_ellipse_loop(c + (dx, 0, 0), ds.Y, ds.Z, abs(top[1]) / 2 + 0.07, (zt - top[2]) / 2,
                                            0.006, 24, 5), piece="rattan loops")
    for sx in (-1.0, 1.0):  # a beater leaning on each post, its padded head on the floor
        p0 = np.array([sx * (xp - 0.064), -0.04, 0.5])
        p1 = np.array([sx * (xp - 0.3), -0.42, 0.045])
        m.add(sw.TIMBER_LIGHT, *_rod(p0, p1, 0.012, 8), piece="beaters")
        m.add(sw.RATTAN, *ds._ellipsoid(*p1, 0.05, 0.05, 0.045, 12, 8), piece="beater heads")


# =========================================================================== the Penan forest hut
# Ref: Penan huts are built of saplings and roofed with palm leaves - among the Penan, Lisum and Sihan the leaves of
# the Licuala palm, their leaflets stitched into flat fans tied to the frame with rattan - raised on stilts (Long
# Kepang photos) (Penan, DICE Missouri; Proceedings COLLEGA 2023 p. 377; Cornell digital collections; Journey
# Malaysia "Penan"). A floor of split palm stems on joists and bearers, a hearth with firewood, a notched log ladder.
def _leaf_fan(rl: float, teeth: int = 6) -> Polygon:
    """A Licuala palm fan (in (u, w): w down the roof from its stem), *rl* long, with pleated ends."""
    k = 2 * teeth + 1
    phi = np.radians(np.linspace(-68.0, 68.0, k))
    r = np.where(np.arange(k) % 2 == 0, rl, 0.86 * rl)
    pts = [(-0.012, -0.02), (0.012, -0.02)] + list(zip(r[::-1] * np.sin(phi[::-1]), r[::-1] * np.cos(phi[::-1])))
    return Polygon(pts).buffer(0)


def _roof_plane(top, down, ex=ds.X):
    """(origin, eu, ew, n): a roof plane from its *top* edge point, *down* the slope, *ex* along its edge."""
    ew = _unit(down)
    eu = _unit(ex)
    n = np.cross(eu, ew)
    if n[2] < 0:
        n = -n
    return np.asarray(top, float), eu, ew, _unit(n)


def _shingles(m, colour, plane, length: float, slope_len: float, shape, pitch_u: float, pitch_w: float,
              piece: str, thick: float, rng, lift: float = 0.03, tilt: float = 0.09, jitter: float = 0.06):
    """Rows of overlapping leaves (or atap panels) *shape* down a roof *plane* from its top edge: *length* along the
    edge (centred), *slope_len* down it; the lowest row hangs past the eave, the rows above lie on the rows below."""
    o, eu, ew, n = plane
    rows = int(slope_len / pitch_w) + 1
    for i in range(rows):
        w = i * pitch_w
        cols = int(length / pitch_u) + 1
        for j in range(cols):
            u = -length / 2 + (j + 0.5 * (i % 2)) * pitch_u
            if u > length / 2:
                continue
            yaw = float(rng.uniform(-jitter, jitter))
            su = math.cos(yaw) * eu + math.sin(yaw) * ew
            sw_ = -math.sin(yaw) * eu + math.cos(yaw) * ew
            sw_ = math.cos(tilt) * sw_ + math.sin(tilt) * n
            at = o + u * eu + w * ew + (lift + 0.004 * (rows - i) * 0) * n
            g = shape if not callable(shape) else shape(rng)
            V, F = ds.extrude(g, su, sw_, -thick / 2, thick / 2)
            m.add(colour, *_orient(V + at, F), piece=piece)


def _crooked(rng, p0, p1, r0: float, r1: float, bend: float = 0.04, k: int = 8, where=None):
    """A crooked sapling pole from p0 to p1 (upright rings, so its foot stands flat). With *where* (a list), its
    centre line and radii are put in it, so lashings can be bound tight round it."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    s = np.linspace(0.0, 1.0, k)
    off = bend * np.sin(math.pi * s)[:, None] * np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0])
    off += 0.012 * np.sin(3 * math.pi * s)[:, None] * np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0])
    C = p0 + s[:, None] * (p1 - p0) + off
    radii = r0 + (r1 - r0) * s
    if where is not None:
        where[:] = [C, radii]
    return _orient(*ds._tube([tuple(c) for c in C], list(radii), 10))


def _at_height(where, z: float):
    """(centre, radius) of a crooked pole (its _crooked *where*) at height z."""
    C, radii = where
    c = np.array([np.interp(z, C[:, 2], C[:, i]) for i in range(3)])
    return c, float(np.interp(z, C[:, 2], radii))


def _penan_hut(m, v):
    W, Dp, Ph, gable = v["width"], v["depth"], v["platform"], int(round(v["roof"])) == 1
    rng = _rng(23)
    nx = max(2, int(math.ceil(W / 1.5)) + 1)
    ny = max(2, int(math.ceil(Dp / 1.4)) + 1)
    xs = np.linspace(-W / 2 + 0.1, W / 2 - 0.1, nx)
    ys = np.linspace(-Dp / 2 + 0.12, Dp / 2 - 0.12, ny)
    ov = 0.45
    if gable:
        p = math.radians(30.0)
        z_ridge = Ph + 1.45 + (Dp / 2 + ov) * math.tan(p)

        def zr(y):
            return z_ridge - abs(y) * math.tan(p)
    else:
        p = math.radians(14.0)
        z_lo = Ph + 1.4

        def zr(y):
            return z_lo + (y + Dp / 2 + ov) * math.tan(p)
    zt_slat, zt_joist, zt_bearer = Ph, Ph - 0.03, Ph - 0.09
    # crooked sapling posts: the front and back rows (and a ridge post each end) run up to the roof
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            tall = j in (0, ny - 1)
            top = zr(y) - 0.07 if tall else zt_bearer - 0.02
            where = []
            m.add(sw.BARK, *_crooked(rng, (x, y, 0.0), (x, y, top), 0.055, 0.042, where=where), piece="posts")
            for dz in (-0.03, 0.02):  # bound tight round the pole as it is at that height
                c, r = _at_height(where, zt_bearer - 0.04 + dz)
                m.add(sw.RATTAN, *_torus(c, ds.Z, r + 0.006, 0.008, 16, 5), piece="lashings")
    if gable:
        for x in (xs[0], xs[-1]):
            m.add(sw.BARK, *_crooked(rng, (x, 0.0, 0.0), (x, 0.0, z_ridge - 0.1), 0.06, 0.045), piece="posts")
    for x in xs:  # bearers along y on the posts
        m.add(sw.BARK, *_rod((x, -Dp / 2 + 0.02, zt_bearer - 0.04), (x, Dp / 2 - 0.02, zt_bearer - 0.04), 0.04, 10),
              piece="bearers")
    for y in np.arange(-Dp / 2 + 0.15, Dp / 2 - 0.1, 0.42):  # joists along x on the bearers
        m.add(sw.BAMBOO, *_rod((-W / 2 + 0.03, y, zt_joist - 0.03), (W / 2 - 0.03, y, zt_joist - 0.03), 0.03, 8),
              piece="joists")
        for x in xs[:: max(1, nx - 1)]:
            m.add(sw.RATTAN, *_torus((x, y, zt_joist - 0.045), (1.0, 1.0, 0.0), 0.05, 0.006, 12, 4),
                  piece="lashings")
    # the floor: split palm stems, round side up, with gaps between them
    ns = max(4, int(W / 0.07))
    pitch = W / ns
    half = (pitch - 0.012) / 2
    q = np.linspace(0.0, math.pi, 7)
    for i in range(ns):
        xc = -W / 2 + (i + 0.5) * pitch
        ya = -Dp / 2 + (0.0 if i == 0 else float(rng.uniform(0.0, 0.03)))
        yb = Dp / 2 - (0.0 if i == 0 else float(rng.uniform(0.0, 0.03)))
        ring = np.array([(xc + half * math.cos(a), zt_slat - 0.03 + 0.03 * math.sin(a)) for a in q])
        rings = [np.column_stack([ring[:, 0], np.full(len(q), y), ring[:, 1]])
                 for y in np.linspace(ya, yb, max(2, int(math.ceil((yb - ya) / 0.45)) + 1))]
        m.add(sw.BAMBOO, *_loft(rings), piece="floor")
    # the roof frame: rafters down the slope, purlins along it, leaves laid on in overlapping rows
    xa, xb = -W / 2 - ov, W / 2 + ov
    sides = (((0.0, z_ridge), (0.0, 1.0), Dp / 2 + ov), ((0.0, z_ridge), (0.0, -1.0), Dp / 2 + ov)) if gable else \
        (((Dp / 2 + ov, zr(Dp / 2 + ov)), (0.0, -1.0), Dp + 2 * ov),)
    for (y0, z0), (_, sy), run in sides:
        down = np.array([0.0, sy * math.cos(p), -math.sin(p)])
        slope_len = run / math.cos(p)
        top = np.array([0.0, y0, z0])
        for x in np.arange(xa + 0.1, xb, 0.55):
            a = top + (x, 0, 0) - 0.07 * np.array([0, 0, 1.0])
            m.add(sw.BAMBOO, *_rod(a, a + slope_len * down, 0.028, 8), piece="rafters")
        # a batten under each row of leaves, the leaves' stems tied on it
        for w in np.arange(0.0, slope_len - 0.25 + 1e-9, 0.2):
            c = top + (w + 0.03) * down - 0.03 * np.array([0, 0, 1.0])
            m.add(sw.BAMBOO, *_rod(c + (xa, 0, 0), c + (xb, 0, 0), 0.022, 8), piece="purlins")
        plane = _roof_plane(top - (0, 0, 0.01), down)
        _shingles(m, sw.ATAP, plane, xb - xa, slope_len - 0.25, lambda r: affinity.scale(
            _leaf_fan(0.42, 6), float(r.uniform(0.9, 1.1)), float(r.uniform(0.9, 1.1)), origin=(0, 0)),
                  0.3, 0.2, "leaves", 0.006, rng, lift=0.0)
    for y in (ys[0], ys[-1]):  # the wall plates on the tall posts
        m.add(sw.BARK, *_rod((xa + 0.2, y, zr(y) - 0.1), (xb - 0.2, y, zr(y) - 0.1), 0.04, 10), piece="purlins")
    if gable:
        m.add(sw.BARK, *_rod((xa, 0.0, z_ridge - 0.02), (xb, 0.0, z_ridge - 0.02), 0.045, 10), piece="ridge")
        for x in np.arange(xa, xb - 0.1, 0.24):
            chev = Polygon([(-0.32, -0.16), (0.0, 0.04), (0.32, -0.16), (0.3, -0.18), (0.0, 0.015), (-0.3, -0.18)])
            m.add(sw.ATAP, *ds._moved(ds.side_profile(chev, x, x + 0.27), 0.0, 0.0, z_ridge + 0.05), piece="ridge leaves")
    # the notched log ladder up to the floor
    foot = np.array([-W / 4, -Dp / 2 - 0.55 * Ph - 0.2, 0.0])
    head = np.array([-W / 4, -Dp / 2 + 0.05, Ph - 0.04])
    d = head - foot
    Ll = float(np.linalg.norm(d))
    es = d / Ll
    et = np.array([0.0, -es[2], es[1]])
    pts = [(0.0, 0.0), (Ll, 0.0), (Ll, 0.16)]
    s = Ll - 0.1
    while s > 0.2:
        pts += [(s, 0.16), (s - 0.08, 0.16), (s - 0.14, 0.09), (s - 0.26, 0.16)]
        s -= 0.3
    pts += [(0.0, 0.16)]
    V, F = ds.extrude(Polygon(pts).buffer(0), es, et, -0.085, 0.085)
    m.add(sw.BELIAN, *_orient(V + foot - (0, 0, 0.0), F), piece="ladder")
    # the hearth: a clay bed in a log frame with three stones, firewood fed in, a drying rack above
    hx, hy = 0.18 * W, 0.12 * Dp
    z = Ph
    for a, b in (((-0.4, -0.4), (0.4, -0.4)), ((-0.4, 0.4), (0.4, 0.4)), ((-0.4, -0.4), (-0.4, 0.4)),
                 ((0.4, -0.4), (0.4, 0.4))):
        m.add(sw.BELIAN, *_rod((hx + a[0], hy + a[1], z + 0.05), (hx + b[0], hy + b[1], z + 0.05), 0.05, 8),
              piece="hearth frame")
    m.add(ds.SOIL, *ds.block(hx - 0.37, hy - 0.37, z, hx + 0.37, hy + 0.37, z + 0.08), piece="hearth")
    for k in range(3):
        a = 2 * math.pi * k / 3
        m.add(sw.GRANITE, *ds._ellipsoid(hx + 0.13 * math.cos(a), hy + 0.13 * math.sin(a), z + 0.12, 0.07, 0.06, 0.05,
                                         10, 6), piece="hearth stones")
    for k in range(5):
        a = 2 * math.pi * k / 5 + 0.3
        p0 = np.array([hx + 0.06 * math.cos(a), hy + 0.06 * math.sin(a), z + 0.1])
        p1 = np.array([hx + 0.55 * math.cos(a), hy + 0.55 * math.sin(a), z + 0.13])
        m.add(sw.BARK, *_rod(p0, p1, float(rng.uniform(0.025, 0.04)), 8), piece="firewood")
    zr_ = z + 1.05
    for dx in (-0.4, 0.4):
        m.add(sw.BAMBOO, *_rod((hx + dx, hy - 0.4, zr_), (hx + dx, hy + 0.4, zr_), 0.018, 8), piece="rack")
    for k in range(7):  # slats across the two bars
        y = hy - 0.36 + 0.72 * k / 6
        m.add(sw.BAMBOO, *_rod((hx - 0.46, y, zr_ + 0.028), (hx + 0.46, y, zr_ + 0.028), 0.012, 8), piece="rack")
    for dx in (-0.4, 0.4):  # hung by rattan cords tied up into the leaf roof
        for dy in (-0.38, 0.38):
            m.add(sw.RATTAN, *_rod((hx + dx, hy + dy, zr_), (hx + dx, hy + dy, zr(hy + dy) - 0.011), 0.005, 5),
                  piece="rack cords")
    # a rolled rattan mat and a spread one
    m.add(sw.RATTAN, *ds.block(-W / 2 + 0.25, Dp / 2 - 1.15, z, -W / 2 + 1.25, Dp / 2 - 0.25, z + 0.008), piece="mats")
    m.add(sw.RATTAN, *_rod((-W / 2 + 0.3, -Dp / 2 + 0.45, z + 0.056), (-W / 2 + 1.1, -Dp / 2 + 0.45, z + 0.056), 0.06,
                           14), piece="mats")


# =========================================================================== the Kelirieng with its capstone
# Ref: kelirieng (klirieng) burial poles were carved from single belian trunks by the Kajang (Sekapan, Kejaman) and
# Punan Bah of the Rejang and Belaga in the 1840s-1880s; the sections are carved in deep relief with protecting
# spirits and curls, and under the capping stone an open-work section held the jar; fewer than 30 still stand
# (Sarawak Museum "Perspectives on carving traditions"; dayakdaily "Klirieng: vanishing culture of the Punans";
# Kuching In & Out "The vanishing monumental heritage of Sarawak"); Kajang (Sekapan) posts are carved in deep relief,
# high and low, with spirals and aso' (dragon-dog) curls covering the trunk (Sarawak Museum; UMS "Identification of
# symbols and motifs in Sekapan burial ritual"). Here: tiers of interlocking aso units (8-12 round, 2+ tiers a
# register) at three depths, V-notched rings, an open-work chamber, crossed bearers, the capstone's carved band.
def kelirieng_tiers(v) -> dict:
    """How the Kelirieng's trunk is carved: "registers" (the carved fields between its notched rings), "tiers" (rows
    of curl units in each), "units" (curl units round each tier) and their sizes "zh" (a register's height with its
    ring), "hz" (its carved height) and "ht" (a tier's height)."""
    H, Dm = v["height"], v["diameter"]
    R = Dm / 2
    hc = max(0.45, 0.85 * Dm)
    Ht = H - 0.2 - 0.18 - hc
    nz = max(2, int(round((Ht - 0.6) / 1.3)))
    zh = (Ht - 0.6) / nz
    hz = zh - 0.18
    tiers = max(2, int(round(hz / 0.55)))
    ht = hz / tiers
    units = int(min(12, max(8, round(2 * math.pi * R / (0.8 * ht)))))
    return {"registers": nz, "tiers": tiers, "units": units, "zh": zh, "hz": hz, "ht": ht, "Ht": Ht, "hc": hc}


def _aso_links(w: float, h: float) -> dict:
    """What joins one aso unit (*w* x *h*, centred on (0, 0)) to the next one along: "links" (a tendril from this
    unit's right spiral to the next unit's left one, with a small curl where they meet) and "hooks" (kelawit
    hook-curls filling the gaps above and below that join)."""
    lw = 0.085 * min(w, h)
    rr = 0.24 * min(w, 1.6 * h)
    xa, xb = 0.24 * w + 0.9 * rr, 0.76 * w - 0.9 * rr  # off this unit's right spiral, onto the next one's left
    t = np.linspace(0.0, 1.0, 16)
    xs = xa + (xb - xa) * t
    zs = -0.06 * h + 0.12 * h * t + 0.1 * h * np.sin(2 * math.pi * t)
    links = [LineString(np.column_stack([xs, zs])).buffer(lw * 0.36, 6)]
    curl = _spiral(0.5 * w, 0.04 * h, 0.03 * rr, 0.26 * rr, 1.1, a0=0.0, sense=1.0, n=16)
    links.append(LineString(np.vstack([[[0.5 * w, 0.0]], curl])).buffer(lw * 0.26, 5))
    hooks = []
    for sz in (1.0, -1.0):  # a hook curl above and one below the join, turning away from each other
        cz = sz * 0.34 * h
        sp = _spiral(0.5 * w, cz, 0.04 * rr, 0.3 * rr, 1.25, a0=-sz * 0.5 * math.pi, sense=sz, n=18)
        hooks.append(LineString(np.vstack([[[0.5 * w - 0.32 * rr * sz, cz - sz * 0.2 * h]], sp[::-1]])).buffer(
            lw * 0.3, 5))
    return {"links": shapely.unary_union(links), "hooks": shapely.unary_union(hooks)}


def _notched_ring(r_out: float, depth: float, count: int, half: float, shift: float = 0.0) -> Polygon:
    """A round outline *r_out* across with *count* V-notches *depth* deep and 2 x *half* wide cut into its edge."""
    pts = []
    for j in range(count):
        a = 2 * math.pi * (j + shift) / count
        da = half / r_out
        nxt = 2 * math.pi * (j + 1 + shift) / count
        pts += [(r_out * math.cos(a - da), r_out * math.sin(a - da)),
                ((r_out - depth) * math.cos(a), (r_out - depth) * math.sin(a)),
                (r_out * math.cos(a + da), r_out * math.sin(a + da))]
        for q in np.linspace(a + da, nxt - da, 4)[1:-1]:
            pts.append((r_out * math.cos(q), r_out * math.sin(q)))
    return Polygon(pts)


def _kelirieng(m, v):
    H, Dm, cap, rel = v["height"], v["diameter"], v["cap"], v["relief"]
    R = Dm / 2
    tc, hb = 0.2, 0.18
    lay = kelirieng_tiers(v)
    hc, Ht, nz, zh = lay["hc"], lay["Ht"], lay["registers"], lay["zh"]
    m.add(ds.SOIL, *sw.lathe([(0.0, 0.0), (R + 0.9, 0.0), (R + 0.75, 0.12), (R + 0.3, 0.3), (0.0, 0.3)], 48),
          piece="mound")
    for k in range(9):
        a = 2 * math.pi * k / 9 + 0.2
        m.add(sw.GRANITE, *ds._ellipsoid((R + 0.75) * math.cos(a), (R + 0.75) * math.sin(a), 0.1, 0.16, 0.12, 0.1,
                                         10, 6), piece="mound stones")
    m.add(sw.BELIAN, *sw.lathe([(0.0, 0.0), (R, 0.0), (R, Ht), (0.0, Ht)], 64), piece="trunk")
    # the rings between the carved registers: a band with V-notches cut all round, a plain bead above and below
    rr = R + 0.015 + 0.4 * rel
    nn = int(max(16, min(40, 2 * math.pi * rr / 0.09)))
    for k in range(nz + 1):
        z = 0.4 + k * zh
        m.add(sw.BELIAN, *ds.prism(_notched_ring(rr, 0.025, nn, 0.022, 0.5 * (k % 2)), z + 0.015, z + 0.085),
              piece="rings")
        for z0, z1 in ((z, z + 0.015), (z + 0.085, z + 0.1)):
            m.add(sw.BELIAN, *sw.lathe([(0.0, z0), (rr - 0.012, z0), (rr - 0.006, (z0 + z1) / 2), (rr - 0.012, z1),
                                        (0.0, z1)], 48), piece="rings")
    # the carved registers: tiers of interlocking aso curl units all round (each tier turned half a unit from the
    # last and flipped), joined by tendrils with kelawit hooks in the gaps; the eye rings stand above the curls and
    # the pupils above them, the deepest relief
    if rel > 1e-4:
        nu, tiers, ht = lay["units"], lay["tiers"], lay["ht"]
        uw = 2 * math.pi * R / nu
        u = aso_unit(0.97 * uw, 0.94 * ht)
        ln = _aso_links(0.97 * uw, 0.94 * ht)
        base = R - 0.004
        for k in range(nz):
            for tr in range(tiers):
                zb0 = 0.4 + k * zh + 0.14 + tr * ht
                fn = _on_cylinder(R, 0.0, zb0)
                flip = (lambda g: g) if (k + tr) % 2 == 0 else (lambda g: affinity.scale(g, -1.0, -1.0, origin=(0, 0)))
                off = 0.5 * uw * (1 + (tr % 2))

                def at(g):
                    return affinity.translate(flip(g), off, ht / 2)

                body = shapely.unary_union([u["body"], u["hooks"], u["teeth"], ln["links"], ln["hooks"]])
                one = _mapped_meshes(at(body), fn, base, R + rel, 0.6, 4.5e-3, 0.08)  # thin lines: no strips
                _round_copies(m, sw.BELIAN, one, nu, "carving", uw / R)
                one = _mapped_meshes(at(u["eyes"]), fn, base, R + 1.25 * rel, 0.6, 2e-3, 0.06)
                _round_copies(m, sw.BELIAN, one, nu, "carving eyes", uw / R)
                one = _mapped_meshes(at(u["detail"]), fn, base, R + 1.6 * rel, 0.6, 2e-3, 0.06)
                _round_copies(m, sw.BELIAN, one, nu, "carving detail", uw / R)
    # the open-work chamber on the trunk's top: staves round a hollow, rings above and below
    z0, z1 = Ht, Ht + hc
    m.add(sw.BELIAN, *sw.lathe([(0.0, z0), (1.02 * R, z0), (1.02 * R, z0 + 0.08), (0.0, z0 + 0.08)], 48),
          piece="chamber")
    m.add(sw.BELIAN, *sw.lathe([(0.78 * R, z1 - 0.08), (1.02 * R, z1 - 0.08), (1.02 * R, z1), (0.78 * R, z1)], 48),
          piece="chamber")
    nst = 8
    for k in range(nst):
        a0 = 2 * math.pi * k / nst
        a1 = a0 + 0.55 * 2 * math.pi / nst
        sec = _sector(0.8 * R, R, a0, a1)
        m.add(sw.BELIAN, *ds.prism(sec, z0 + 0.08, z1 - 0.08), piece="chamber")
        am = (a0 + a1) / 2  # a carved knob on each stave
        m.add(sw.BELIAN, *ds._ellipsoid(1.0 * R * math.cos(am), 1.0 * R * math.sin(am), (z0 + z1) / 2, 0.05, 0.05,
                                        0.08, 10, 6), piece="chamber")
    # the crossed bearers and the capstone with pegs and a carved edge
    zb = z1
    bw = 0.16
    for y in (-0.55 * R, 0.55 * R):
        m.add(sw.BELIAN, *ds.block(-0.47 * cap, y - bw / 2, zb, 0.47 * cap, y + bw / 2, zb + hb / 2), piece="bearers")
    for x in (-0.55 * R, 0.55 * R):
        m.add(sw.BELIAN, *ds.block(x - bw / 2, -0.47 * cap, zb + hb / 2, x + bw / 2, 0.47 * cap, zb + hb),
              piece="bearers")
    m.add(sw.BELIAN, *ds.block(-cap / 2, -cap / 2, H - tc, cap / 2, cap / 2, H), piece="capstone")
    for x in (-0.55 * R, 0.55 * R):
        for y in (-0.55 * R, 0.55 * R):
            m.add(sw.TIMBER_LIGHT, *_rod((x, y, zb - 0.05), (x, y, H), 0.025, 10), piece="pegs")
    # the capstone's carved edge band: a raised border strip top and bottom, between them a row of 'bamboo shoot'
    # teeth pointing up and down in turn, standing out further, each with a groove cut round inside it
    nt = max(6, int(cap / 0.2))
    w = cap / nt
    za, zc = H - tc + 0.03, H - 0.03
    strips = shapely.unary_union([box(-cap / 2, H - tc, cap / 2, za), box(-cap / 2, zc, cap / 2, H)])
    teeth = []
    for i in range(nt):
        x0 = -cap / 2 + i * w
        up = i % 2 == 0
        tri = Polygon([(x0, za if up else zc), (x0 + w, za if up else zc), (x0 + w / 2, zc if up else za)])
        inner = affinity.scale(tri, 0.55, 0.55, origin=tri.centroid)
        teeth.append(tri.buffer(-0.01, join_style=2).difference(inner.exterior.buffer(0.006)))
    teeth = shapely.unary_union(teeth)
    for k in range(4):
        R4 = _rot(ds.Z, k * math.pi / 2)
        _put(m, sw.BELIAN, strips, cap / 2 - 0.004, cap / 2 + 0.03, "edge carving", R4, tol=1e-4)
        _put(m, sw.BELIAN, teeth, cap / 2 - 0.004, cap / 2 + 0.05, "edge carving", R4, tol=1e-4)


# =========================================================================== the Sarawak longboat
# Ref: the Rejang is Sarawak's highway (Kapit reached only by river); upriver longboats are long narrow plank hulls
# built on frames, pointed and upswept at both ends, with thwart seats, often a light canopy and an outboard on a
# bracket; the smaller kakap is planked and built with frames (Sarawak government; Wikipedia "Kakap (boat)",
# "Austronesian vessels"; svcrystalblues "boatyard in Borneo": planks sawn in the forest, boats dried, scraped and
# painted before launching); Malayan and Bornean river boats have pointed bows and sterns, Rejang craft a strong rake
# (Malayan boat studies; MarineLink "Sibu ferries"). A fine-lined hull closing to a raked, upswept point at each end,
# strakes on ribs, floorboards on the ribs, gunwales, painted bands and eyes, a carved curl at the prow.
class _Placed:
    """A _Mesh stand-in that turns, moves and renames what is added (a boat drawn inside its shed)."""

    def __init__(self, m, R, t, prefix: str):
        self.m, self.R, self.t, self.prefix = m, np.asarray(R, float), np.asarray(t, float), prefix

    def add(self, colour, V, F, piece=None):
        self.m.add(colour, np.asarray(V, float) @ self.R.T + self.t, F, piece=self.prefix + (piece or "part"))


def _longboat(m, v, coarse: bool = False):
    L, B, sweep, ns, canopy = v["length"], v["beam"], v["sweep"], int(round(v["seats"])), int(round(v["canopy"]))
    h = L / 2
    Dd = 0.3 + 0.12 * B  # the depth amidships
    t = 0.025  # the planking's thickness
    nx = int(min(161, max(41, L / (0.35 if coarse else 0.14)))) // 2 * 2 + 1
    nphi = 13 if coarse else 19
    # the stations run right out to the stems: the hull is fine-lined and closes to a point at each end, its keel
    # rockered and then raked up into the stem, so bow and stern meet in a sharp upswept point
    xs = h * np.sign(np.linspace(-1.0, 1.0, nx)) * np.abs(np.linspace(-1.0, 1.0, nx)) ** 0.8

    def half_b(x):
        u = np.clip(np.abs(np.asarray(x, float)) / h, 0.0, 1.0)
        return np.maximum(B / 2 * (1 - u ** 2) ** 1.5, 0.006)

    def sheer(x):
        return Dd + sweep * (np.abs(np.asarray(x, float)) / h) ** 3.2

    def keel(x):
        u = np.clip(np.abs(np.asarray(x, float)) / h, 0.0, 1.0)
        rake = np.clip((u - 0.78) / 0.22, 0.0, 1.0) ** 2.2
        return 0.12 * Dd * u ** 3 + (Dd + sweep - 0.1 - 0.12 * Dd) * rake

    def surf(x, phi, inset=0.0):
        b0 = half_b(x)
        b = np.maximum(b0 - inset, 0.35 * b0)
        k, s = keel(x) + inset, sheer(x)
        sp = np.sin(phi)
        return np.sign(sp) * b * np.abs(sp) ** 0.7, k + (s - k) * (1 - np.cos(phi)) ** 0.8

    def grid(xv, phv, inset=0.0, off=0.0):
        X, PH = np.meshgrid(xv, phv, indexing="ij")
        y, z = surf(X, PH, inset)
        P = np.stack([X, y, z], -1)
        if off:
            e = 1e-4
            y1, z1 = surf(X, PH + e, inset)
            y2, z2 = surf(X + e, PH, inset)
            dphi = np.stack([np.zeros_like(X), y1 - y, z1 - z], -1)
            dx = np.stack([np.full_like(X, e), y2 - y, z2 - z], -1)
            n = np.cross(dx, dphi)
            n /= np.maximum(np.linalg.norm(n, axis=-1), 1e-12)[..., None]
            out = np.stack([np.zeros_like(X), y, z - 0.6 * Dd], -1)
            n *= np.where(np.einsum("...i,...i", n, out) < 0, -1.0, 1.0)[..., None]
            P = P + off * n
        return P

    def y_in(x, z):  # the inside half-breadth at height z
        k, s = keel(x) + t, sheer(x)
        q = np.clip((z - k) / np.maximum(s - k, 1e-6), 0.0, 1.0)
        phi = np.arccos(1 - q ** 1.25)
        return np.maximum(half_b(x) - t, 0.35 * half_b(x)) * np.sin(phi) ** 0.7

    phi = np.linspace(-math.pi / 2, math.pi / 2, nphi)
    m.add(sw.BELIAN, *_grid_solid(grid(xs, phi), grid(xs, phi, t)), piece="hull")
    # lapped strakes standing proud of the skin
    for pa in (0.5, 0.9, 1.22):
        for sg in (-1.0, 1.0):
            ph = sg * np.linspace(pa, pa + 0.07, 3)
            m.add(sw.BELIAN, *_grid_solid(grid(xs, ph, off=0.012), grid(xs, ph, off=-0.002)), piece="strakes")
    # painted bands under the gunwale, both sides
    for (p0, p1), colour, piece in (((0.06, 0.16), sw.MOTIF_RED, "painted bands"),
                                    ((0.19, 0.24), sw.MOTIF_WHITE, "white bands")):
        for sg in (-1.0, 1.0):
            ph = sg * (math.pi / 2 - np.linspace(p1, p0, 3))
            sel = xs[np.abs(xs) < 0.95 * h]
            m.add(colour, *_grid_solid(grid(sel, ph, off=0.009), grid(sel, ph, off=-0.001)), piece=piece)
    # ribs (frames) inside
    for xr in np.arange(-0.9 * h, 0.9 * h + 1e-9, 0.9 if coarse else 0.5):
        xv = np.array([xr - 0.025, xr + 0.025])
        ph = np.linspace(-math.pi / 2 + 0.1, math.pi / 2 - 0.1, nphi)
        m.add(sw.TIMBER_LIGHT, *_grid_solid(grid(xv, ph, 0.8 * t), grid(xv, ph, t + 0.035)), piece="ribs")
    # gunwales along the sheer
    sel = xs[np.abs(xs) < 0.95 * h]
    for sg in (-1.0, 1.0):
        P = np.column_stack([sel, sg * (half_b(sel) - 0.012), sheer(sel) + 0.012])
        m.add(sw.BELIAN, *_pipe(P, 0.03, 8), piece="gunwales")
    # thwart seats
    xseat = np.linspace(-0.3 * L, 0.3 * L, ns) if ns > 1 else np.array([0.0])
    sw_ = min(0.22, 0.6 * (0.6 * L / max(1, ns - 1)))
    for x in xseat:
        zs = float(sheer(x)) - 0.13
        y = float(y_in(x, zs - 0.035))
        m.add(sw.TIMBER_LIGHT, *ds.block(x - sw_ / 2, -y, zs - 0.035, x + sw_ / 2, y, zs), piece="seats")
    # floorboards lying on the ribs, three planks with gaps, following the bottom's rocker
    ph_f = np.linspace(0.0, math.pi / 2 - 0.1, 40)

    def rib_top(x, y):  # the ribs' inner face at half-breadth y (None where the hull is narrower)
        P = grid(np.array([x]), ph_f, t + 0.035)[0]
        if P[:, 1].max() < y + 0.02:
            return None
        return float(np.interp(y, P[:, 1], P[:, 2]))

    for yk in (-0.15, 0.0, 0.15):
        yq = abs(yk) + 0.06  # the plank's outer edge
        xa = np.linspace(-0.42 * L, 0.42 * L, 85)
        ok = [x for x in xa if rib_top(x, yq) is not None]
        if len(ok) < 3:
            continue
        xx = np.linspace(min(ok), max(ok), 41)
        bottom = np.array([rib_top(x, yq) for x in xx]) - 0.004
        A = np.stack([np.column_stack([xx, np.full_like(xx, y), bottom + 0.02]) for y in (yk - 0.06, yk + 0.06)], 1)
        Bm = np.stack([np.column_stack([xx, np.full_like(xx, y), bottom]) for y in (yk - 0.06, yk + 0.06)], 1)
        m.add(sw.TIMBER_LIGHT, *_grid_solid(A, Bm), piece="floorboards")
    # the stem posts closing bow and stern, a carved curl on the prow, painted eyes
    for sg in (-1.0, 1.0):  # a stem piece along the raked keel to the point, then up past the sheer
        xk = np.linspace(0.8 * h, h, 10)
        P = [(sg * x, 0.0, float(keel(x)) + 0.012) for x in xk]
        top = float(sheer(h))
        for q in np.linspace(0.25, 1.0, 5):
            P.append((sg * (h + 0.02 * q), 0.0, float(keel(h)) + 0.012 + (top + 0.08 - float(keel(h))) * q))
        P = np.asarray(P)
        m.add(sw.BELIAN, *_pipe(P, np.linspace(0.04, 0.03, len(P)), 10, squash=0.6), piece="stems")
    k = min(0.9, 0.25 + 0.04 * L)
    u = aso_unit(k, 0.55 * k)
    ztop = float(sheer(h))
    for key in ("body", "hooks", "eyes"):
        g = affinity.translate(u[key], h - 0.5 * k - 0.03, ztop + 0.05)
        _put(m, sw.BELIAN, g, -0.018, 0.018, "prow carving", tol=1e-4)
    held = shapely.unary_union([u["body"], u["hooks"], u["eyes"]])
    dots = [d for d in _polygons(u["detail"], 1e-8) if d.intersects(held)]  # only the paint on the carving itself
    g = affinity.translate(shapely.unary_union(dots), h - 0.5 * k - 0.03, ztop + 0.05)
    _put(m, sw.MOTIF_RED, g, -0.026, 0.026, "prow paint", tol=1e-4)
    xe = 0.84 * h
    for sg in (-1.0, 1.0):
        p = grid(np.array([xe]), np.array([sg * 1.15]), off=0.0)[0, 0]
        n = grid(np.array([xe]), np.array([sg * 1.15]), off=1.0)[0, 0] - p
        m.add(sw.MOTIF_WHITE, *_rod(p - 0.002 * n, p + 0.006 * n, 0.075, 16), piece="eyes")
        m.add(sw.MOTIF_BLACK, *_rod(p, p + 0.01 * n, 0.035, 12), piece="pupils")
    # the outboard on its bracket near the stern, tilted up
    xm = -h + min(1.0, 0.2 * L)
    zg = float(sheer(xm))
    bm = float(half_b(xm))
    m.add(sw.BELIAN, *ds.block(xm - 0.07, -bm - 0.42, zg - 0.02, xm + 0.07, bm, zg + 0.08), piece="bracket")
    ym = -bm - 0.33
    m.add(sw.CAST_IRON, *ds._ellipsoid(xm, ym, zg + 0.36, 0.28, 0.19, 0.2, 16, 10), piece="motor")
    m.add(sw.CAST_IRON, *ds.block(xm - 0.12, ym - 0.1, zg + 0.08, xm + 0.12, ym + 0.1, zg + 0.22), piece="motor")
    leg0 = np.array([xm - 0.02, ym, zg + 0.1])
    leg1 = np.array([xm - min(0.75, 0.6 * (h - abs(xm)) + 0.4), ym, zg - 0.08])
    m.add(sw.CAST_IRON, *_rod(leg0, leg1, 0.045, 10), piece="motor")
    m.add(sw.CAST_IRON, *_rod((xm + 0.2, ym, zg + 0.3), (xm + 0.75, ym + 0.15, zg + 0.38), 0.02, 8), piece="motor")
    axis = _unit(leg1 - leg0)
    hub = leg1 + 0.03 * axis
    m.add(ds.STEEL, *_rod(hub - 0.05 * axis, hub + 0.06 * axis, 0.035, 12), piece="propeller")
    e1 = _perp(axis)
    e2 = np.cross(axis, e1)
    for j in range(3):
        a = 2 * math.pi * j / 3
        d = math.cos(a) * e1 + math.sin(a) * e2
        blade = Point(0.09, 0.0).buffer(0.065, 12)
        V, F = ds.extrude(blade, d, np.cross(axis, d) * 0.8 + axis * 0.6, -0.004, 0.004)
        m.add(ds.STEEL, *_orient(V + hub, F), piece="propeller")
    # paddles laid across the seats
    for j, yk in enumerate((-0.12, 0.12)):
        x0 = 0.1 * L + 0.4 * j
        zs = float(sheer(x0)) - 0.13 + 0.025
        m.add(sw.TIMBER_LIGHT, *_rod((x0, yk, zs), (x0 + 1.0, yk, zs), 0.018, 8), piece="paddles")
        blade = Polygon([(0.0, -0.02), (0.15, -0.075), (0.45, -0.07), (0.58, 0.0), (0.45, 0.07), (0.15, 0.075),
                         (0.0, 0.02)])
        m.add(sw.TIMBER_LIGHT, *ds._moved(ds.prism(blade, zs - 0.006, zs + 0.006), x0 + 1.0, yk), piece="paddles")
    if canopy:
        xa, xb = -0.22 * L, 0.16 * L
        zc = Dd + 1.05
        for x in np.linspace(xa + 0.1, xb - 0.1, 3):
            for sg in (-1.0, 1.0):
                y = sg * (float(half_b(x)) - 0.03)
                m.add(sw.TIMBER_LIGHT, *_rod((x, y, float(sheer(x)) + 0.02), (x, y, zc), 0.025, 8),
                      piece="canopy posts")
        uu = np.linspace(xa, xb, 3)
        yy = np.linspace(-B / 2 - 0.12, B / 2 + 0.12, 11)
        U, Yg = np.meshgrid(uu, yy, indexing="ij")
        Z = zc + 0.1 * np.cos(math.pi * Yg / (B + 0.24))
        A = np.stack([U, Yg, Z + 0.035], -1)
        Bm = np.stack([U, Yg, Z], -1)
        m.add(sw.ATAP, *_grid_solid(A, Bm), piece="canopy")


# =========================================================================== the longboat shed and slipway
# Ref: on the Rejang at Kapit and Belaga, longboats are hauled up the bank on log slipways with log rollers into
# long open sheds of atap or zinc on posts; boats are dried there for days before being scraped, painted and
# launched again (svcrystalblues "boatyard in Borneo"; Western Australian Museum "Building a longboat: an essay on
# the culture and history of a Bornean people"; Cambridge heritage "the Borneo longhouse"). The shed stands level on
# the low bank top; only the slipway's runners and rollers run on down the bank past its open river end.
def shed_layout(v) -> dict:
    """Where the shed's parts go: the bank's level top "hb" high (low: about 3 m of slipway at the slope), the
    shed centred on x = 0 standing level on it, the bank's back "x_back", its river edge "x_edge" just past the
    shed's open river end, and "x_w" where the slipway reaches the water."""
    L, s = v["length"], math.radians(v["slope"])
    tan = math.tan(s)
    hb = min(1.2, max(0.3, 3.0 * tan))
    x_edge = L / 2 + 0.6
    return {"hb": hb, "tan": tan, "x_back": -L / 2 - 0.8, "x_edge": x_edge, "x_w": x_edge + hb / tan}


def _shed(m, v):
    L, W, eave, s = v["length"], v["width"], v["eave"], math.radians(v["slope"])
    lay = shed_layout(v)
    hb, tan, x_back, x_edge, x_w = (lay[k] for k in ("hb", "tan", "x_back", "x_edge", "x_w"))
    zinc, boat = int(round(v["roof"])) == 1, int(round(v["boat"])) == 1
    rng = _rng(31)

    def ground(x):
        x = np.asarray(x, float)
        return np.clip(np.minimum(hb, (x_w - x) * tan), 0.0, None)

    # the low river bank: a level top under the shed, a gentle back, the slipway's slope down into the river
    bank = Polygon([(x_back - 2.0 * hb, 0.0), (x_w, 0.0), (x_edge, hb), (x_back, hb)])
    m.add(ds.SOIL, *ds.front_profile(bank, -(W / 2 + 1.6), W / 2 + 1.6), piece="bank")
    m.add(WATER, *ds.block(x_w - 0.4, -W / 2 - 4.0, -0.05, x_w + 3.0, W / 2 + 4.0, 0.0), piece="water")
    # posts standing level on the bank, wall plates and tie beams on them
    rp = 0.09
    nb = max(2, int(math.ceil(L / 3.2)))
    px = np.linspace(-L / 2 + rp, L / 2 - rp, nb + 1)
    yp = W / 2 - rp
    top = hb + eave  # the wall plates' top
    for x in px:
        for y in (-yp, yp):
            m.add(sw.BELIAN, *_rod((x, y, hb - 0.04), (x, y, top - 0.15), rp, 12), piece="posts")
            for dz in (-0.33, -0.3):
                m.add(sw.RATTAN, *_torus((x, y, top + dz), ds.Z, rp + 0.006, 0.01, 16, 4), piece="lashings")
        m.add(sw.BELIAN, *_rod((x, -yp - 0.15, top - 0.32), (x, yp + 0.15, top - 0.32), 0.065, 10), piece="tie beams")
    for y in (-yp, yp):
        m.add(sw.BELIAN, *ds.block(-L / 2 - 0.25, y - 0.075, top - 0.15, L / 2 + 0.25, y + 0.075, top),
              piece="wall plates")
    # the gable roof: rafters, purlins, ridge and atap or zinc
    p = math.radians(28.0)
    ov = 0.5
    zr0 = top + (W / 2) * math.tan(p) + 0.05  # the ridge
    xa, xb = -L / 2 - 0.45, L / 2 + 0.45
    run = W / 2 + ov
    slope_len = run / math.cos(p)
    for x in np.arange(xa + 0.05, xb, 0.6):
        for sg in (-1.0, 1.0):
            down = np.array([0.0, sg * math.cos(p), -math.sin(p)])
            a = np.array([x, 0.0, zr0 - 0.06])
            m.add(sw.BELIAN, *_rod(a, a + slope_len * down, 0.04, 8), piece="rafters")
    m.add(sw.BELIAN, *_rod((xa, 0.0, zr0 - 0.02), (xb, 0.0, zr0 - 0.02), 0.08, 12), piece="ridge")
    m.add(sw.BELIAN, *_rod((xa, 0.0, zr0 - 0.06), (xa, 0.0, top - 0.32), 0.06, 10), piece="king posts")
    m.add(sw.BELIAN, *_rod((xb, 0.0, zr0 - 0.06), (xb, 0.0, top - 0.32), 0.06, 10), piece="king posts")
    es = np.array([1.0, 0.0, 0.0])
    for sg in (-1.0, 1.0):
        down = np.array([0.0, sg * math.cos(p), -math.sin(p)])
        for w in np.arange(0.15, slope_len, 0.55):
            c0 = np.array([xa, 0.0, zr0]) + w * down
            m.add(sw.BELIAN, *_rod(c0, c0 + (xb - xa) * es, 0.035, 8), piece="purlins")
        n = _unit(np.cross(es, down))
        n = n if n[2] > 0 else -n
        o = np.array([xa, 0.0, zr0]) + 0.025 * n
        if zinc:
            sheet_w = 0.86
            k = int(math.ceil((xb - xa) / (sheet_w - 0.06)))
            for j in range(k):
                u0 = j * (sheet_w - 0.06)
                uu = np.linspace(u0, min(u0 + sheet_w, xb - xa), 31)
                c = 0.009 * np.sin(2 * math.pi * uu / 0.076)
                ww = np.array([0.0, slope_len])
                U, Wg = np.meshgrid(uu, ww, indexing="ij")
                Cg = np.broadcast_to(c[:, None], U.shape)
                base = o + U[..., None] * es + Wg[..., None] * down + (0.004 * (j % 2)) * n
                A = base + (Cg + 0.0015)[..., None] * n
                Bm = base + Cg[..., None] * n
                m.add(ZINC, *_grid_solid(A, Bm), piece="zinc")
        else:
            def panel(r, length=1.6):
                bot = np.arange(0.0, length + 1e-9, 0.1)
                drop = 0.42 + r.uniform(-0.04, 0.03, len(bot))
                drop[1::2] -= 0.04
                return Polygon([(0.0, 0.0), (length, 0.0)] + list(zip(bot[::-1], drop[::-1]))).buffer(0)

            rows = int(slope_len / 0.22) + 1
            for i in range(rows):
                w = i * 0.22
                for j in range(int((xb - xa) / 1.55) + 1):
                    u = j * 1.55 - 0.8 * (i % 2)
                    if u < -0.3 or u > xb - xa - 0.3:
                        continue
                    ew = math.cos(0.07) * down + math.sin(0.07) * n
                    V, F = ds.extrude(panel(rng), es, ew, -0.012, 0.012)
                    m.add(sw.ATAP, *_orient(V + o + u * es + w * down, F), piece="atap")
    tp = math.tan(p)
    for x in np.arange(xa, xb - 0.1, 0.5 if zinc else 0.4):  # the ridge cap, lying on the roof's two slopes
        chev = Polygon([(-0.5, 0.035 - 0.5 * tp), (0.0, 0.035), (0.5, 0.035 - 0.5 * tp), (0.5, -0.5 * tp),
                        (0.0, 0.0), (-0.5, -0.5 * tp)])
        V, F = ds.side_profile(chev, 0.0, 0.52 if zinc else 0.43)
        m.add(ZINC if zinc else sw.ATAP, *_orient(V + np.array([x, 0.0, zr0 + 0.035]), F), piece="ridge cap")
    # the slipway: two log runners, level through the shed, then down the bank's slope into the water; log rollers
    # across them, one under the middle of the shed where the boat rests
    xr = np.concatenate([np.arange(x_back + 0.2, x_edge - 0.3, 0.5), np.linspace(x_edge - 0.3, x_w + 0.8, 14)])
    gz = ground(xr) + 0.06
    for y in (-0.45, 0.45):
        m.add(sw.BELIAN, *_pipe(np.column_stack([xr, np.full_like(xr, y), gz]), 0.1, 12), piece="runners")
    x0 = x_back + 0.6
    first = -0.9 * math.floor(-x0 / 0.9)
    for x in np.arange(first, x_w + 0.3, 0.9):
        e = 0.05
        k = (float(ground(x + e)) - float(ground(x - e))) / (2 * e)
        nrm = np.array([-k, 0.0, 1.0]) / math.hypot(k, 1.0)
        c = np.array([x, 0.0, float(ground(x)) + 0.06]) + nrm * (0.1 + 0.07 - 0.012)
        m.add(sw.TIMBER_LIGHT, *_rod(c - (0, 0.72, 0), c + (0, 0.72, 0), 0.07, 12), piece="rollers")
    if boat:
        bl = min(14.0, 0.85 * L)
        bv = {"length": bl, "beam": min(1.3, 0.3 * W), "sweep": 0.4, "seats": 6, "canopy": 0}
        z_keel = hb + 0.06 + (0.1 + 0.07 - 0.012) + 0.07 - 0.006  # on the roller under the shed's middle
        _longboat(_Placed(m, np.eye(3), (0.0, 0.0, z_keel), "boat "), bv, coarse=True)


# =========================================================================== the pieces
DESIGNS = (
    ds.Design("melanau_seraheng_stand", KIND, "Seraheng offering stand", "ground",
              "A Melanau seraheng: a woven offering tray like an upside-down hat on a bamboo pole, with coloured panels "
              "and a ring of tassels, as set up for the Kaul.",
              (_P("height", "Pole height", 2.5, 1.5, 4.0, 0.1), _P("diameter", "Tray diameter", 1.0, 0.6, 1.5, 0.05),
               _P("tassels", "Tassels", 24, 8, 48, 1, "", 0), _P("depth", "Cone depth", 0.4, 0.2, 0.7, 0.05))),
    ds.Design("melanau_tibou_swing", KIND, "Tibou giant swing", "ground",
              "The Melanau tibou: a giant swing on two lashed A-frames with rattan ropes to a loop seat, guy ropes and "
              "a launch platform, as at the Kaul in Mukah.",
              (_P("height", "Height", 12.0, 6.0, 18.0, 0.5), _P("span", "Span between poles", 4.0, 2.0, 6.0, 0.1),
               _P("rope", "Rope length", 10.0, 4.0, 15.0, 0.5),
               _P("platform", "Launch platform height", 2.5, 1.0, 4.0, 0.1))),
    ds.Design("terendak_cone_roof", KIND, "Terendak hat roof", "ground",
              "A wide flared cone roof shaped like the Melanau terendak sun hat, with painted bands, radial rafters "
              "and an apex knob on a ring of columns.",
              (_P("diameter", "Diameter", 20.0, 4.0, 40.0, 0.5), _P("rise", "Rise", 3.0, 0.5, 8.0, 0.1),
               _P("flare", "Flare", 0.5, 0.0, 1.0, 0.05, "", 2), _P("rings", "Rings", 4, 0, 10, 1, "", 0),
               _P("column", "Column ring height", 4.0, 2.5, 8.0, 0.1))),
    ds.Design("dayak_motif_paving_medallion", KIND, "Plaza paving medallion", "ground",
              "A round paving inlay of cut stones in rings round a hibiscus, a compass star or Dayak curls, as on "
              "Kuching's plazas.",
              (_P("diameter", "Diameter", 6.0, 2.0, 15.0, 0.1), _P("rings", "Rings", 4, 1, 8, 1, "", 0),
               _P("petals", "Petals or rays", 8, 4, 24, 1, "", 0), _P("colours", "Colours", 3, 2, 4, 1, "", 0),
               _P("style", "Motif (0 hibiscus, 1 star, 2 curls)", 0, 0, 2, 1, "", 0))),
    ds.Design("dayak_motif_lamp_post", KIND, "Lamp post with Dayak motif", "ground",
              "A street lamp on a stepped base with a band of Orang Ulu curls and arms ending in hornbill heads (or "
              "fern scrolls) that hold hexagonal lanterns.",
              (_P("height", "Height", 6.0, 3.0, 10.0, 0.1), _P("arms", "Arms", 2, 1, 4, 1, "", 0),
               _P("band", "Motif band length", 1.2, 0.0, 3.0, 0.1), _P("base", "Base width", 0.6, 0.3, 1.2, 0.05),
               _P("style", "Arm ends (0 hornbill, 1 fern)", 0, 0, 1, 1, "", 0))),
    ds.Design("dayak_gong_rack", KIND, "Gong rack with hanging gongs", "ground",
              "A carved belian gong stand with curled fern tops, hung with bossed bronze tawak and agung gongs on "
              "rattan loops, beaters at its foot.",
              (_P("length", "Rack length", 2.0, 1.0, 4.0, 0.1), _P("gongs", "Gongs", 4, 1, 8, 1, "", 0),
               _P("largest", "Largest gong", 0.7, 0.3, 1.0, 0.05), _P("height", "Rack height", 1.6, 0.8, 2.2, 0.1))),
    ds.Design("penan_lamin_hut", KIND, "Penan forest hut (lamin)", "ground",
              "A Penan lamin: a light forest hut on crooked sapling posts lashed with rattan, a split palm floor, a "
              "roof of overlapping palm fans, a hearth and a notched log ladder.",
              (_P("width", "Width", 3.5, 2.0, 6.0, 0.1), _P("depth", "Depth", 3.0, 2.0, 5.0, 0.1),
               _P("platform", "Platform height", 1.0, 0.5, 1.8, 0.05),
               _P("roof", "Roof (0 shed, 1 gable)", 0, 0, 1, 1, "", 0))),
    ds.Design("punan_kelirieng_capstone", KIND, "Kelirieng with capstone slab", "ground",
              "A Punan Bah or Kajang kelirieng: a belian trunk carved all round with aso curls and notched rings, "
              "with an open-work chamber under a wide belian capstone.",
              (_P("height", "Height", 8.0, 4.0, 12.0, 0.1), _P("diameter", "Diameter", 1.0, 0.6, 1.4, 0.05),
               _P("cap", "Capstone width", 2.0, 1.0, 3.0, 0.1),
               _P("relief", "Relief depth", 0.04, 0.0, 0.06, 0.005, "m", 3))),
    ds.Design("river_longboat", KIND, "Sarawak longboat", "ground",
              "A Sarawak river longboat: a long plank hull on ribs with upswept bow and stern, thwart seats, painted "
              "bands, a carved prow and an outboard on its bracket.",
              (_P("length", "Length", 14.0, 6.0, 22.0, 0.5), _P("beam", "Beam", 1.3, 0.8, 2.0, 0.05),
               _P("sweep", "Bow sweep", 0.5, 0.1, 1.2, 0.05), _P("seats", "Seats", 8, 2, 16, 1, "", 0),
               _P("canopy", "Canopy (0 no, 1 yes)", 0, 0, 1, 1, "", 0))),
    ds.Design("river_longboat_shed", KIND, "Longboat shed and slipway", "ground",
              "A long open boat shed of atap or zinc on posts over a log slipway with rollers running down the bank "
              "into the river, a longboat drawn up in it.",
              (_P("length", "Length", 16.0, 8.0, 25.0, 0.5), _P("width", "Width", 4.5, 3.0, 6.0, 0.1),
               _P("eave", "Eave height", 2.5, 1.8, 3.5, 0.1), _P("slope", "Slipway slope", 12, 5, 25, 1, "°", 0),
               _P("roof", "Roof (0 atap, 1 zinc)", 0, 0, 1, 1, "", 0), _P("boat", "Boat (0 no, 1 yes)", 1, 0, 1, 1,
                                                                            "", 0))),
)
BUILDERS: dict = {
    "melanau_seraheng_stand": _seraheng, "melanau_tibou_swing": _tibou, "terendak_cone_roof": _terendak,
    "dayak_motif_paving_medallion": _medallion, "dayak_motif_lamp_post": _lamp_post, "dayak_gong_rack": _gong_rack,
    "penan_lamin_hut": _penan_hut, "punan_kelirieng_capstone": _kelirieng, "river_longboat": _longboat,
    "river_longboat_shed": _shed,
}

sw.register(DESIGNS, BUILDERS, words=WORDS)
