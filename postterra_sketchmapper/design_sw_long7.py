"""Longhouse pieces, part 7 of the Sarawak kinds (design_sarawak.py): Openwork tree-of-life panel, Crossed gable horns /
scroll bargeboards, Openwork carved verandah balustrade, Carved openwork vent / transom, Aso guardian post, Kelawit
curly tendril frieze, Orang Ulu beadwork motif panel, Earth crocodile effigy (ulung buayeh), Jalur dugout starch
trough, Jerunei carved burial pole.

The Orang Ulu (Kenyah, Kayan) pieces share their carving tools: kelawit() draws one curly fern-sprout tendril (a stem
that curls into a spiral, with little hooks on its outer side), hornbill() and aso_head() draw the two great motifs,
and carve() gives a drawn shape depth as a real relief (a raised rim round its edge, cut-in grooves, a sunk middle).
sweep() makes round members (posts, horns, curls, legs) as tubes along a path, and wrap() bends flat relief round a
pole. Small irregularities come from fixed seeds, so the same sizes always build the same model.

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the front
(into the wall for wall pieces), z up, from the piece's bottom middle."""
from __future__ import annotations

import math
from functools import lru_cache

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

# new colours (each has a word)
BEAD_BLUE, BEAD_GREEN = (38, 82, 158), (46, 128, 82)  # glass trade beads
GRASS = (92, 132, 62)  # the turf of an earth effigy
EARTH = (120, 90, 60)  # bare earth
STARCH = (236, 230, 212)  # settled sago starch
RATTAN = sw.RATTAN
WORDS = {BEAD_BLUE: "blue beads", BEAD_GREEN: "green beads", GRASS: "grass", EARTH: "earth", STARCH: "sago starch"}

MAX_PANELS = 16  # a balustrade's carved panels at most (a longer run stretches them)
MAX_REPEATS = 40  # a frieze's tendrils at most
MAX_BEADS = 80_000  # beads in a beadwork panel's grid at most (only a very big panel gets bigger beads)
MOUNT = 0.04  # how far the board the beadwork hangs on stands off the wall


# =========================================================================== shared tools
def _seed(*values) -> np.random.Generator:
    """A random generator fixed by *values* (the same sizes give the same small irregularities)."""
    flat = np.hstack([np.ravel(np.asarray(v, float)) for v in values])
    return np.random.default_rng([int(round(abs(float(v)) * 1e4)) % (2 ** 31) for v in flat])


def _clean(geom, tol: float = TOL):
    if geom is None or geom.is_empty:
        return Polygon()
    return shapely.make_valid(geom.simplify(tol)).buffer(0)


def _put(m, colour, geom, y0: float, y1: float, piece: str, tol: float = TOL):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1."""
    for poly in _polygons(_clean(geom, tol), 1e-8):
        m.add(colour, *ds.front_profile(poly, y0, y1), piece=piece)


def carve(m, colour, geom, y0: float, y1: float, piece: str, rim_piece: str, edge: float = 0.01,
          sink: float = 0.005, grooves=None, rim_of=None, rim_colour=None, tol: float = TOL):
    """*geom* (drawn in (x, z)) carved as relief facing the front (-y): its middle sunk *sink* behind its front y0 with
    a raised rim *edge* wide round it (part *rim_piece*), the wood (part *piece*) running back to y1. *grooves*
    (lines given width) are cut into the sunk middle; *rim_of* draws the rim round another outline (a whole motif
    when its pieces overlap)."""
    geom = _clean(geom, tol)
    if geom.is_empty:
        return
    face = y0 + sink
    cut = Polygon() if grooves is None else _clean(grooves.intersection(geom.buffer(-1.2 * edge)), tol)
    if cut.is_empty:
        _put(m, colour, geom, face, y1, piece, tol)
    else:
        gd = min(0.7 * sink + 0.002, 0.45 * (y1 - face))
        _put(m, colour, geom, face + gd, y1, piece, tol)
        _put(m, colour, geom.difference(cut), face, face + gd, piece, tol)
    outline = geom if rim_of is None else _clean(rim_of, tol)
    _put(m, rim_colour or colour, outline.difference(outline.buffer(-edge)), y0, face, rim_piece, tol)


def sweep(path, radii, n: int = 16):
    """(V, F): a round tube through the points *path* (N, 3) with *radii* (one or N), its ends closed. Faces
    outwards."""
    P = np.asarray(path, float)
    k = len(P)
    r = np.broadcast_to(np.asarray(radii, float), (k,)).copy()
    r = np.maximum(r, 2e-4)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.cross(T[0], a)
    N /= np.linalg.norm(N)
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    rings = []
    for i in range(k):
        N = N - (N @ T[i]) * T[i]
        N /= max(np.linalg.norm(N), 1e-12)
        B = np.cross(T[i], N)
        rings.append(P[i] + r[i] * (ca[:, None] * N + sa[:, None] * B))
    V = np.vstack(rings + [P[:1], P[-1:]])
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k - 1):
        lo, hi = s * n, (s + 1) * n
        F += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
    c0, c1 = k * n, k * n + 1
    F += [np.column_stack([np.full(n, c0), j, i]), np.column_stack([np.full(n, c1), (k - 1) * n + i, (k - 1) * n + j])]
    F = np.vstack(F)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _loft(rings):
    """(V, F): a closed solid through closed rings (k, m, 3) of the same count, its two ends capped by a fan from
    their middles. Faces outwards."""
    R = np.asarray(rings, float)
    k, n = R.shape[:2]
    V = np.vstack([R.reshape(-1, 3), R[0].mean(axis=0)[None], R[-1].mean(axis=0)[None]])
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k - 1):
        lo, hi = s * n, (s + 1) * n
        F += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
    c0, c1 = k * n, k * n + 1
    F += [np.column_stack([np.full(n, c0), j, i]), np.column_stack([np.full(n, c1), (k - 1) * n + i, (k - 1) * n + j])]
    F = np.vstack(F)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _spline(ctrl, n: int = 24):
    """n points along a smooth (Catmull-Rom) curve through the control points *ctrl* (k, d)."""
    C = np.asarray(ctrl, float)
    if len(C) == 2:
        return C[0] + np.linspace(0.0, 1.0, n)[:, None] * (C[1] - C[0])
    P = np.vstack([2 * C[0] - C[1], C, 2 * C[-1] - C[-2]])
    seg = len(C) - 1
    t = np.linspace(0.0, seg, n)
    out = []
    for tt in t:
        s = min(int(tt), seg - 1)
        u = tt - s
        p0, p1, p2, p3 = P[s], P[s + 1], P[s + 2], P[s + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return np.asarray(out)


def _curve(x0: float, z0: float, heading: float, length: float, turn: float, power: float = 2.0, n: int = 0):
    """(N, 2) points of a line *length* long from (x0, z0) setting off at *heading* and turning by *turn* radians in
    all, more and more sharply towards its end (a curl): its heading a fraction u along is heading + turn u^(power+1)."""
    n = n or int(np.clip(10 + 14 * abs(turn), 10, 90))
    u = np.linspace(0.0, 1.0, n)
    phi = heading + turn * u ** (power + 1)
    ds_ = length / (n - 1)
    d = np.column_stack([np.cos(phi), np.sin(phi)])
    steps = 0.5 * (d[1:] + d[:-1]) * ds_
    return np.vstack([[x0, z0], (x0, z0) + np.cumsum(steps, axis=0)])


def _stroke(pts, half, round_end: bool = True):
    """A band along the line *pts* (N, 2), *half* wide (one or N) each side: quads along it joined into one
    shape, with a round tip."""
    P = np.asarray(pts, float)
    h = np.broadcast_to(np.asarray(half, float), (len(P),))
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    L, R = P + h[:, None] * nrm, P - h[:, None] * nrm
    tip = Point(P[-1]).buffer(h[-1], 8) if round_end and h[-1] > 1e-5 else None
    outline = Polygon(np.vstack([L, R[::-1]]))
    if outline.is_valid:  # the usual case: its two edges never cross
        return outline if tip is None else outline.union(tip)
    quads = np.stack([L[:-1], R[:-1], R[1:], L[1:], L[:-1]], axis=1)  # a tight curl: joined quad by quad
    geoms = list(shapely.polygons(quads)) + ([tip] if tip is not None else [])
    return shapely.union_all(shapely.make_valid(np.array(geoms, dtype=object))).buffer(0)


# the three ways of drawing a kelawit: (length, curl turns, curl tightness, width, hooks (where along, length,
# turns, side), thorny): Kenyah long and very curly, Kayan in between, Berawan short with thorn-like hooks
KELAWIT = {
    0: (1.0, 1.7, 1.25, 0.085, ((0.3, 0.32, 1.0, -1), (0.52, 0.24, 0.85, 1)), False),
    1: (0.8, 1.2, 1.2, 0.08, ((0.24, 0.22, 0.6, -1), (0.42, 0.19, 0.55, 1), (0.6, 0.15, 0.5, -1)), False),
    2: (0.55, 0.65, 1.1, 0.075, ((0.24, 0.14, 0.04, -1), (0.48, 0.13, 0.04, 1), (0.72, 0.11, 0.03, -1)), True),
}


def _kelawit(origin, angle: float, size: float, style: int = 0, hand: int = 1, width: float = 1.0, turns=None,
             power=None):
    """(shape, centre line of its stem) of kelawit() (*turns*, *power*: its own curl instead of its style's)."""
    length, t0, p0, w, hooks, thorny = KELAWIT[int(style)]
    turns, power = t0 if turns is None else turns, p0 if power is None else power
    L = length * size
    x0, z0 = origin
    line = _curve(x0, z0, angle, L, 2 * math.pi * turns, power)
    u = np.linspace(0.0, 1.0, len(line))
    hw = 0.5 * w * size * width
    parts = [_stroke(line, hw * (1.0 - 0.75 * u ** 0.8)), Point(x0, z0).buffer(hw, 8)]  # its foot rounded off
    for at, hl, ht, side in hooks:
        i = int(at * (len(line) - 1))
        d = line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)]
        phi = math.atan2(d[1], d[0])
        hook = _curve(*line[i], phi + side * 0.8, hl * size, side * 2 * math.pi * ht, 1.3)
        hu = np.linspace(0.0, 1.0, len(hook))
        h0 = 0.6 * hw * (1.0 - 0.75 * at ** 0.8)
        parts.append(_stroke(hook, h0 * (1.0 - (0.97 if thorny else 0.6) * hu), round_end=not thorny))
    g = shapely.union_all(parts).buffer(0)
    if g.geom_type != "Polygon":
        g = max(_polygons(g, 0.0), key=lambda p: p.area)
    if hand < 0:
        g = affinity.scale(g, -1.0, 1.0, origin=(x0, z0))
        line = np.column_stack([2 * x0 - line[:, 0], line[:, 1]])
    return g, line


def kelawit(origin, angle: float, size: float, style: int = 0, hand: int = 1, width: float = 1.0) -> Polygon:
    """One kelawit (the Orang Ulu fern-sprout tendril) *size* long, as one shape in (x, z): a tapering stem from
    *origin* setting off at *angle* that curls into a spiral, with little hooks on its sides. *style* 0 Kenyah (long,
    very curly), 1 Kayan, 2 Berawan (short, thorn-like hooks); *hand* -1 mirrors it about the upright through its
    origin; *width* thickens or thins the stroke."""
    return _kelawit(origin, angle, size, style, hand, width)[0]


def _ellipse(cx, cz, rx, rz, rot=0.0, n=40):
    e = affinity.scale(Point(0.0, 0.0).buffer(1.0, n // 4), rx, rz, origin=(0, 0))
    return affinity.translate(affinity.rotate(e, rot, origin=(0, 0), use_radians=True), cx, cz)


def hornbill(x: float, z: float, s: float, facing: int = 1) -> Polygon:
    """A Kenyah hornbill seen from the side, *s* long, its feet at (x, z), facing +x (or -x with *facing* -1): a
    plump body, a long curved beak under an upturned casque, a crest curl, three long tail feathers ending in curls,
    legs gripping a branch; its eye and the slits between its wing feathers cut right through."""
    parts = [_ellipse(0.0, 0.28 * s, 0.32 * s, 0.17 * s, 0.2),
             _stroke(_spline([(0.16 * s, 0.34 * s), (0.27 * s, 0.44 * s), (0.36 * s, 0.5 * s)], 10),
                     np.linspace(0.075, 0.06, 10) * s),
             Point(0.4 * s, 0.52 * s).buffer(0.085 * s, 12)]
    beak = _curve(0.45 * s, 0.5 * s, -0.12, 0.44 * s, -0.55, 1.0)
    parts.append(_stroke(beak, np.linspace(0.055, 0.008, len(beak)) * s))
    casque = _curve(0.4 * s, 0.6 * s, 0.08, 0.34 * s, 1.9, 2.5)
    parts.append(_stroke(casque, np.linspace(0.042, 0.02, len(casque)) * s))
    parts.append(kelawit((0.34 * s, 0.58 * s), 2.3, 0.22 * s, 0, 1, 0.75))  # the crest
    for k, (head, turn) in enumerate(((math.pi + 0.38, -4.4), (math.pi + 0.12, -4.0), (math.pi - 0.14, 4.2))):
        tail = _curve(-0.22 * s, 0.24 * s, head, 0.56 * s, turn, 3.0)
        parts.append(_stroke(tail, np.linspace(0.05, 0.025, len(tail)) * s))
    for dx in (-0.02, 0.07):
        leg = _spline([(dx * s, 0.16 * s), ((dx + 0.01) * s, 0.06 * s), ((dx + 0.03) * s, 0.0)], 8)
        parts.append(_stroke(leg, 0.022 * s))
        parts.append(_stroke(_curve((dx + 0.03) * s, 0.0, 0.0, 0.1 * s, -1.6, 1.0), 0.016 * s))  # the toes
    g = shapely.union_all(parts).buffer(0)
    holes = [Point(0.41 * s, 0.535 * s).buffer(0.024 * s, 10)]
    for k in range(4):  # slits between the wing feathers
        holes.append(_ellipse((-0.14 + 0.075 * k) * s, (0.27 + 0.012 * k) * s, 0.075 * s, 0.014 * s, 0.35 - 0.05 * k))
    g = g.difference(shapely.union_all(holes)).buffer(0)
    if g.geom_type != "Polygon":
        g = max(_polygons(g, 0.0), key=lambda p: p.area)
    if facing < 0:
        g = affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0))
    return affinity.translate(g, x, z)


def hornbill_grooves(x: float, z: float, s: float, facing: int = 1):
    """The lines cut into a hornbill() (its wing's feather lines and the rings of its tail feathers), given width."""
    lines = [LineString(_curve((-0.2 + 0.06 * k) * s, 0.36 * s, -0.4 - 0.15 * k, 0.24 * s, 0.6)) for k in range(4)]
    lines += [LineString(_curve(-0.05 * s, 0.4 * s, 0.1, 0.22 * s, -1.0))]
    g = shapely.union_all([ln.buffer(0.007 * s, 4) for ln in lines])
    if facing < 0:
        g = affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0))
    return affinity.translate(g, x, z)


def hornbill_spread(cz: float, s: float) -> Polygon:
    """A hornbill seen from the front with its wings spread wide (a heraldic Kenyah hornbill), *s* across the wings,
    centred on x = 0 with its middle at height cz: fanned wing and tail feathers ending in curls, its head turned
    to the side with beak and casque, its eye cut through."""
    parts = [_ellipse(0.0, cz, 0.07 * s, 0.16 * s), Point(0.0, cz + 0.17 * s).buffer(0.06 * s, 12)]
    for hand in (1, -1):
        for k in range(6):  # wing feathers fanning out, each ending in a curl
            a = 0.95 - 0.3 * k
            f = _curve(0.03 * s, cz + 0.04 * s, a, (0.3 + 0.035 * k) * s, -3.4 if k < 3 else 3.4, 4.0)
            g = _stroke(f, np.linspace(0.026, 0.011, len(f)) * s)
            parts.append(g if hand > 0 else affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0)))
    for k in range(5):  # the tail fan
        a = -math.pi / 2 + (k - 2) * 0.28
        f = _curve(0.0, cz - 0.1 * s, a, 0.2 * s, (k - 2) * 1.2, 2.0)
        parts.append(_stroke(f, np.linspace(0.03, 0.018, len(f)) * s))
    beak = _curve(-0.05 * s, cz + 0.17 * s, math.pi + 0.15, 0.22 * s, 0.5, 1.0)
    parts.append(_stroke(beak, np.linspace(0.035, 0.006, len(beak)) * s))
    casque = _curve(-0.04 * s, cz + 0.22 * s, math.pi - 0.05, 0.18 * s, -1.8, 2.5)
    parts.append(_stroke(casque, np.linspace(0.026, 0.013, len(casque)) * s))
    g = shapely.union_all(parts).buffer(0)
    g = g.difference(Point(-0.012 * s, cz + 0.185 * s).buffer(0.017 * s, 10)).buffer(0)
    if g.geom_type != "Polygon":
        g = max(_polygons(g, 0.0), key=lambda p: p.area)
    return g


def aso_head(x: float, z: float, s: float, facing: int = 1, style: int = 0) -> Polygon:
    """A stylised aso (the Orang Ulu dragon-dog) head *s* long seen from the side, facing +x (or -x): a long upper
    jaw ending in an upturned snout curl with a nostril scroll on it, a lower jaw wide open and curling down, two
    long fangs and a curved boar's tusk, a spiral eye cut right through, a brow curl over it and kelawit crests
    sweeping back from its head; every part joins, as it is cut from one plank."""
    parts = [_ellipse(-0.05 * s, 0.02 * s, 0.24 * s, 0.17 * s, 0.1)]
    up = _curve(0.0, 0.06 * s, 0.05, 0.8 * s, 3.6, 3.0)
    parts.append(_stroke(up, np.linspace(0.09, 0.04, len(up)) * s))
    lo = _curve(0.02 * s, -0.08 * s, -0.3, 0.6 * s, -3.4, 3.0)
    parts.append(_stroke(lo, np.linspace(0.07, 0.03, len(lo)) * s))
    for fx, fz, a, ln in ((0.42, 0.03, -1.75, 0.17), (0.3, -0.13, 1.4, 0.15), (0.2, 0.02, -1.6, 0.12)):  # fangs
        f = _curve(fx * s, fz * s, a, ln * s, 0.5 if a < 0 else -0.5, 1.0)
        parts.append(_stroke(f, np.linspace(0.032, 0.005, len(f)) * s, round_end=False))
    tusk = _curve(0.12 * s, -0.04 * s, 0.9, 0.26 * s, 2.2, 1.4)  # a boar's tusk curling up past the snout
    parts.append(_stroke(tusk, np.linspace(0.035, 0.008, len(tusk)) * s))
    parts.append(kelawit((0.55 * s, 0.13 * s), 1.4, 0.2 * s, style, 1, 0.9))  # the nostril scroll on the snout
    parts.append(kelawit((-0.02 * s, 0.15 * s), 2.0, 0.26 * s, style, 1, 0.9))  # the brow curl
    for k, (a, size) in enumerate(((2.5, 0.6), (2.85, 0.52), (3.25, 0.46), (3.7, 0.38))):  # crests, cheek curl
        parts.append(kelawit((-0.16 * s, (0.1 - 0.07 * k) * s), a, size * s, style, -1 if k == 3 else 1, 0.85))
    g = shapely.union_all(parts).buffer(0)
    eye = _stroke(_curve(0.03 * s, 0.035 * s, 0.4, 0.22 * s, 2 * math.pi * 1.4, 0.6), 0.011 * s)  # a spiral slot
    g = g.difference(eye.union(Point(0.03 * s, 0.035 * s).buffer(0.014 * s, 8))).buffer(0)
    mouth = _stroke(_curve(0.08 * s, -0.035 * s, 0.05, 0.3 * s, -0.25, 1.0), 0.012 * s)  # the gape between the jaws
    g = g.difference(mouth).buffer(0)
    if g.geom_type != "Polygon":
        g = max(_polygons(g, 0.0), key=lambda p: p.area)
    if facing < 0:
        g = affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0))
    return affinity.translate(g, x, z)


def _mirror(g):
    return affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0))


def _both(g):
    """*g* and its mirror image about x = 0, together."""
    return shapely.union_all([g, _mirror(g)]).buffer(0)


def _chamfered(x0, x1, y0, y1, c):
    """A rectangle with its two front (low y) corners cut off by *c* (a member's chamfered edges), in its own plane."""
    c = min(c, 0.3 * (x1 - x0), 0.3 * (y1 - y0))
    return Polygon([(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1), (x0, y1), (x0, y0 + c)])


def _upright(m, colour, x0, x1, y0, y1, z0, z1, c, piece):
    """A square member standing from z0 to z1 with chamfered front edges."""
    m.add(colour, *ds.prism(_chamfered(x0, x1, y0, y1, c), z0, z1), piece=piece)


def _rail(m, colour, x0, x1, y0, y1, z0, z1, c, piece):
    """A member lying along x with chamfered front edges (top and bottom)."""
    c = min(c, 0.9 * (y1 - y0), 0.45 * (z1 - z0))
    poly = Polygon([(y0, z0 + c), (y0 + c, z0), (y1, z0), (y1, z1), (y0 + c, z1), (y0, z1 - c)])
    m.add(colour, *ds.side_profile(poly, x0, x1), piece=piece)


def _peg(m, colour, x, z, y_face, r, proud, piece="pegs", n=12):
    """A round wooden peg driven in from the front at (x, z), standing *proud* out of the face at y_face (towards -y),
    its end domed a little."""
    V, F = sw.lathe([(0.0, -0.6 * r), (r, -0.6 * r), (r, proud * 0.75), (0.7 * r, proud), (0.0, proud)], n)
    V = np.column_stack([V[:, 0], -V[:, 2], V[:, 1]])  # its axis turned from +z to -y (a turn: still faces out)
    m.add(colour, V + (x, y_face, z), F, piece=piece)


def _vol(V, F) -> float:
    t = np.asarray(V)[np.asarray(F)]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def _merge(m, other, fn=None, flip: bool = False):
    """Put the parts of mesh *other* into *m*, their points moved by *fn* (points -> points) first (*flip*: *fn*
    mirrors them, so their faces are turned round to keep facing outwards)."""
    for (colour, piece), (vs, fs) in other.groups.items():
        V, F = np.vstack(vs), np.vstack(fs)
        m.add(colour, fn(V) if fn is not None else V, F[:, ::-1] if flip else F, piece=piece)


def wrap(V, radius: float):
    """Points (s, z, n) of a flat relief (s round the pole from its front, n out from its surface) bent round a
    pole of *radius* (its front facing -y)."""
    s, z, nn = V[:, 0], V[:, 1], V[:, 2]
    r = radius + nn
    a = s / radius
    return np.column_stack([r * np.sin(a), -r * np.cos(a), z])


def _strips(geom, step: float, axis: int = 0, tol: float = TOL):
    """*geom* cut into strips *step* wide across its x (*axis* 0) or its y (1), its outline points at most *step*
    apart: flat pieces that can then be bent round a curve without their faces cutting chords through it."""
    geom = _clean(geom, tol)
    if geom.is_empty:
        return []
    x0, y0, x1, y1 = geom.bounds
    lo, hi = (x0, x1) if axis == 0 else (y0, y1)
    out = []
    for a in np.arange(lo, hi, step):
        cut = box(a, y0 - 1, a + step, y1 + 1) if axis == 0 else box(x0 - 1, a, x1 + 1, a + step)
        out += _polygons(shapely.segmentize(geom.intersection(cut), step), 1e-8)
    return out


def _scroll_band(length: float, height: float, n: int = 0) -> Polygon:
    """A running kelawit scroll *length* long and *height* tall from (0, 0), all one shape, drawn from the one
    cached repeat 1.2 times as long as it is tall and stretched a little to fit (the aso post's bands: cheap)."""
    n = n or max(1, int(round(length / (1.2 * height))))
    stem, tendrils, _ = running_scroll(1.2 * n, 1.0, n, 0, 1.0)
    one = shapely.union_all([stem] + tendrils)
    return affinity.scale(one, length / (1.2 * n), height, origin=(0.0, 0.0))


def _wrapped(m, colour, geom, radius, n0, n1, piece):
    """Flat relief *geom* drawn in (s, z) given depth n0..n1 out of a pole's surface and bent round it."""
    for poly in _strips(geom, max(0.03, 0.22 * radius), 0, 0.0012):
        V, F = ds.prism(poly, n0, n1)
        m.add(colour, wrap(V, radius), F, piece=piece)


def _on_tube(m, colour, path, radii, geom, n0: float, n1: float, piece: str, step: float = 0.02, tol: float = 0.001):
    """Flat relief *geom* drawn in (s, t) (s along the tube's centre line *path* (N, 3) from its start, t round it,
    measured on a circle of the tube's mean radius) given depth n0..n1 out of the surface of the round tube of
    *radii* (one or N) round *path* (as sweep() makes it), and bent onto it."""
    P = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(radii, float), (len(P),)).astype(float)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.cross(T[0], a)
    N /= np.linalg.norm(N)
    Ns, Bs = [], []
    for i in range(len(P)):  # the same frames sweep() turns its rings by
        N = N - (N @ T[i]) * T[i]
        N /= max(np.linalg.norm(N), 1e-12)
        Ns.append(N)
        Bs.append(np.cross(T[i], N))
    Ns, Bs = np.asarray(Ns), np.asarray(Bs)
    S = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    r_ref = float(r.mean())
    for strip in _strips(geom, step, 1, tol):  # cut both ways: the tube bends along it and round it
        for poly in _strips(strip, 2.5 * step, 0, 0.0):
            _tube_piece(m, colour, poly, n0, n1, piece, S, P, Ns, Bs, r, r_ref)


def _tube_piece(m, colour, poly, n0, n1, piece, S, P, Ns, Bs, r, r_ref):
    """One flat piece of _on_tube()'s relief bent onto its tube."""
    V, F = ds.prism(poly, n0, n1)
    s_, t_, h_ = V[:, 0], V[:, 1], V[:, 2]
    at = lambda A: np.column_stack([np.interp(s_, S, A[:, k]) for k in range(3)])  # noqa: E731
    c, nn, bb = at(P), at(Ns), at(Bs)
    ang = t_ / r_ref
    rr = np.interp(s_, S, r) + h_
    out = c + rr[:, None] * (np.cos(ang)[:, None] * nn + np.sin(ang)[:, None] * bb)
    m.add(colour, out, F if _vol(out, F) > 0 else F[:, ::-1], piece=piece)


def _frame_members(m, colour, W, H, f, y0, y1, piece="frame"):
    """A board's frame: two stiles the full height and a top and a bottom rail between them, their front edges
    chamfered (x from -W/2 to W/2, z from 0 to H, y0 its front)."""
    c = 0.18 * min(f, y1 - y0)
    _upright(m, colour, -W / 2, -W / 2 + f, y0, y1, 0.0, H, c, piece)
    _upright(m, colour, W / 2 - f, W / 2, y0, y1, 0.0, H, c, piece)
    _rail(m, colour, -W / 2 + f, W / 2 - f, y0, y1, 0.0, f, c, piece)
    _rail(m, colour, -W / 2 + f, W / 2 - f, y0, y1, H - f, H, c, piece)


# =========================================================================== the openwork tree-of-life panel
def _fill(wood, field, sprouts, g: float, size: float, width: float, style: int = 0, seed=0, x_min=0.0, x_max=None):
    """Kelawit grown from the nearest wood into each empty spot of *field* (on a grid *g* apart, x_min <= x <
    x_max), so the openwork has no bare holes; adds them to *sprouts* and returns the wood with them."""
    from shapely.ops import nearest_points

    rng = _seed(seed, g, size)
    x0, z0, x1, z1 = field.bounds
    added = []
    for z in np.arange(z0 + 0.5 * g, z1, g):
        for x in np.arange(max(x0, x_min) + 0.5 * g, x1 if x_max is None else min(x1, x_max), g):
            c = Point(x + rng.uniform(-0.15, 0.15) * g, z + rng.uniform(-0.15, 0.15) * g)
            if not field.contains(c):
                continue
            near = [wood] + [a for a in added if a.distance(c) < g]
            dists = [w.distance(c) for w in near]
            dist = min(dists)
            if dist < 0.3 * g:
                continue
            p = nearest_points(near[int(np.argmin(dists))], c)[0]
            ang = math.atan2(c.y - p.y, c.x - p.x)
            hand = 1 if rng.random() < 0.5 else -1
            k = kelawit((p.x - 0.01 * math.cos(ang), p.y - 0.01 * math.sin(ang)),
                        ang if hand > 0 else math.pi - ang, min(size, 3.8 * dist), style, hand, width)
            k = k.intersection(field)
            sprouts.append(k)
            added.append(k)
    if added:
        wood = shapely.union_all([wood] + added).buffer(0)
    return wood


def _bridged(main, pieces: dict, width: float, tiny: float = 0.0) -> dict:
    """*pieces* (name -> shape) with every bit of them that floats loose of *main* (and of the rest) joined to the
    nearest wood by a short stroke *width* wide (put into the piece it belongs to), as openwork cut from one plank
    must be; bits smaller than *tiny* (in area) are dropped instead."""
    from shapely.ops import nearest_points

    pieces = {k: g.buffer(0) for k, g in pieces.items()}
    whole = shapely.union_all([main] + list(pieces.values())).buffer(0)
    comps = sorted(_polygons(whole.buffer(1e-6), 0.0), key=lambda p: -p.area)
    if len(comps) < 2:
        return pieces
    core = comps[0] if main.is_empty else max(comps, key=lambda p: p.intersection(main).area)
    loose = [c for c in comps if c is not core]
    while loose:
        loose.sort(key=lambda c: c.distance(core))
        c = loose.pop(0)
        owner = max(pieces, key=lambda k: pieces[k].intersection(c).area)
        if c.area < tiny:
            pieces[owner] = pieces[owner].difference(c.buffer(1e-5)).buffer(0)
            continue
        p, q = nearest_points(c, core)
        d = np.array([q.x - p.x, q.y - p.y])
        n = max(float(np.linalg.norm(d)), 1e-9)
        d /= n
        a, b = np.array([p.x, p.y]) - 1.5 * width * d, np.array([q.x, q.y]) + 1.5 * width * d
        bridge = _stroke(np.array([a, (a + b) / 2, b]), 0.5 * width)
        pieces[owner] = shapely.union_all([pieces[owner], bridge]).buffer(0)
        core = shapely.union_all([core, c, bridge]).buffer(0)
        if core.geom_type != "Polygon":
            core = max(_polygons(core, 0.0), key=lambda p: p.area)
    return pieces


def _reaching(origin, heading, reach, style=0, hand=1, width=1.0, turns=1.3, power=2.6):
    """(shape, line) of a long kelawit branch sized so its far side reaches *reach* across from its origin."""
    shape, _ = _kelawit(origin, heading, 1.0, style, hand, width / 1.0, turns, power)
    x0 = origin[0]
    span = max(abs(shape.bounds[0] - x0), abs(shape.bounds[2] - x0))
    k = reach / max(span, 1e-6)
    return _kelawit(origin, heading, k, style, hand, width, turns, power)


def tree_panel_shapes(v) -> dict:
    """The drawn parts of the tree-of-life panel in its own (x, z) (the panel's bottom middle at (0, 0)): "frame"
    (its border), "tree" (the trunk with flared roots, the tiers of arching branches ending in big curls and the bud at
    the top), "tendrils" (kelawit sprouting from the branches and the frame into every empty spot), "hornbills" (two
    hornbills facing each other on the top branches), "grooves" (the lines cut along the trunk, branches and
    feathers) and "curls" (how many kelawit)."""
    W, H, d = v["width"], v["height"], v["density"]
    f = 0.04 + 0.03 * min(W, H)
    fw, fh = W - 2 * f, H - 2 * f
    field = box(-W / 2 + f, f, W / 2 - f, H - f)
    half_field = box(0.0, f, W / 2 - f, H - f)
    wf = 1.25 - 0.5 * d  # strokes thin out as the holes get denser
    sw_ = 0.022 + 0.012 * min(fw, fh)  # a stroke's base width
    curls = 0
    # the trunk, tapering, with roots flaring out along the bottom
    zt = f + 0.8 * fh
    tw0, tw1 = 0.035 * W + 0.02, 0.012 * W + 0.012
    trunk = Polygon([(0.0, f - 0.01), (2.2 * tw0, f - 0.01), (tw0, f + 0.1 * fh), (tw1, zt), (0.0, zt)])
    tree, lines = [trunk], [np.array([[0.0, f], [0.0, zt]])]
    rl = _reaching((0.0, f + 0.05 * fh), math.pi + 0.2, 0.45 * fw / 2, 0, -1, 1.0, -1.1, 2.2)[1]
    tree.append(_stroke(rl, np.linspace(1.2, 0.4, len(rl)) * sw_ * wf))
    lines.append(rl)
    curls += 1
    # the tiers of branches: each arches up and out and curls down at its end
    tiers = 3 if fh > 0.75 else 2
    birds_z = None
    for k in range(tiers):
        zk = f + fh * (0.2 + 0.58 * k / tiers)
        reach = (fw / 2 - 0.02) * (1.0 - 0.18 * k)
        line = _reaching((0.0, zk), math.pi - 0.75, reach, 0, -1, 1.0, 1.25, 2.6)[1]
        w_line = _stroke(line, np.linspace(1.0, 0.35, len(line)) * sw_ * wf)
        tree.append(w_line)
        lines.append(line)
        curls += 1
        birds_z = line
    # the bud at the top: two kelawit curling outwards round a pointed bud
    tree.append(Polygon([(0.0, zt - 0.02), (1.7 * tw1, zt - 0.02), (0.0, min(H - f - 0.01, zt + 0.1 * fh))]))
    cl = _reaching((0.0, zt - 0.02), 0.95, min(0.2 * fw / 2 + 0.03, 0.4 * (H - f - zt)), 0, 1, 1.0, 1.4, 1.6)[1]
    tree.append(_stroke(cl, np.linspace(0.8, 0.3, len(cl)) * sw_ * wf))
    lines.append(cl)
    curls += 1
    tree_half = shapely.union_all(tree).intersection(half_field).buffer(0)
    # the hornbills on the top branch, facing the trunk
    s = min(0.4 * fw / 2, 0.42 * fh)
    i = int(0.45 * len(birds_z))
    hx = max(birds_z[i][0], 0.9 * s + tw1 + 0.03)
    hx = min(hx, W / 2 - f - 0.6 * s)
    hz = float(np.interp(hx, birds_z[: int(0.6 * len(birds_z)), 0], birds_z[: int(0.6 * len(birds_z)), 1]))
    bird = hornbill(hx, hz, s, -1).intersection(half_field.buffer(-0.005))
    # kelawit grown into every empty spot (more and smaller as the holes get denser)
    sprouts = []
    g = (0.17 - 0.09 * d) * min(fw, fh) + 0.02
    wood = shapely.union_all([tree_half, bird, box(W / 2 - f - 0.001, 0.0, W / 2, H), box(0.0, 0.0, W / 2, f + 0.001),
                              box(0.0, H - f - 0.001, W / 2, H)])
    n0 = len(sprouts)
    wood = _fill(wood, half_field, sprouts, g, 2.6 * g, 1.5 * wf * (sw_ / 0.034), 0, (W, H, d), x_min=0.04)
    _fill(wood, half_field, sprouts, 0.7 * g, 1.8 * g, 1.3 * wf * (sw_ / 0.034), 0, (W, H, d, 1), x_min=0.04)
    curls += len(sprouts) - n0
    tend = shapely.union_all(sprouts).buffer(0)
    tend = tend.difference(tree_half).difference(bird).buffer(0)
    # the hornbill grows out of its branch (its feet and a short stroke join them), never cut free of it, and any
    # tendril left loose is joined to the nearest wood: the openwork is cut from one plank
    frame_half = box(0.0, 0.0, W / 2, H).difference(half_field)
    joined = _bridged(frame_half, {"tree": tree_half, "tendrils": tend, "bird": bird}, 0.7 * sw_ * wf, tiny=2e-4)
    tree_half, tend, bird = joined["tree"], joined["tendrils"], joined["bird"]
    grooves = [LineString(line).buffer(0.2 * sw_, 4) for line in lines]
    gr = _both(shapely.union_all(grooves + [hornbill_grooves(hx, hz, s, -1)]))
    frame = box(-W / 2, 0.0, W / 2, H).difference(field)
    return {"frame": frame, "tree": _both(tree_half).intersection(field), "tendrils": _both(tend).intersection(field),
            "hornbills": shapely.union_all([bird, _mirror(bird)]), "grooves": gr, "curls": 2 * curls}


# Ref: Kenyah "kalong kayu aren" (tree of life, from the fig tree) is carved on the front wall of the chief's room;
# hornbills sit on the top branches and the main stem, kawit/kelawit scrolls fill the space so the design never looks
# empty (UPSI/UNIMAS Orang Ulu motif studies; Met Museum "Guardians of the Longhouse"); boards 2-10 cm thick, cut
# right through, framed by stiles and rails pinned with wooden pegs.
def _tree_panel(m, v):
    """The tree-of-life panel: a pegged frame round a field cut right through, leaving a symmetrical tree (flared
    roots, tiers of curling branches, a bud at the top), kelawit tendrils sprouting all over it and two hornbills
    facing each other on the top branches; every motif has a raised rim round a sunk middle with lines cut in."""
    W, H, t = v["width"], v["height"], v["thick"]
    s = tree_panel_shapes(v)
    f = 0.04 + 0.03 * min(W, H)
    yf = -0.9 * t  # the frame's front (the pegs stand proud of it to -t)
    _frame_members(m, sw.BELIAN, W, H, f, yf, 0.0)
    y0 = -0.82 * t
    edge, sink = 0.006 + 0.004 * min(W, H), 0.2 * t
    tol = 0.0004 + 0.0004 * min(W, H)
    carve(m, sw.BELIAN, s["tree"], y0, -0.04 * t, "tree", "carving", edge, sink, grooves=s["grooves"], tol=tol)
    carve(m, sw.BELIAN, s["tendrils"], y0, -0.04 * t, "tendrils", "carving", edge, sink, tol=tol)
    carve(m, sw.BELIAN, s["hornbills"], y0, -0.04 * t, "hornbills", "carving", edge, sink, grooves=s["grooves"],
          tol=0.6 * tol)
    r = 0.12 * f
    for x in (-W / 2 + f / 2, W / 2 - f / 2):  # two pegs through each joint of stile and rail
        for z in (0.3 * f, 0.7 * f, H - 0.7 * f, H - 0.3 * f):
            _peg(m, sw.BELIAN, x, z, yf, r, 0.1 * t)


# =========================================================================== the crossed gable horns
def gable_apex(v) -> float:
    """How high the top edge of the bargeboards is over the gable's middle (from their feet at the eaves)."""
    th = math.radians(v["pitch"])
    return v["width"] / 2 * math.tan(th) + v["board"] / math.cos(th)


def _board_frame(v):
    """(L, to_gable) of the left bargeboard: its length along its lower edge from the eaves to its square-cut end
    past the crossing, and a map from its own (u along it, t across it from its lower edge) to the gable's (x, z)."""
    W, th, B = v["width"], math.radians(v["pitch"]), v["board"]
    L = (W / 2 + 1.3 * B * math.cos(th)) / math.cos(th)  # the boards run on past the crossing before the horns spring
    c, s_ = math.cos(th), math.sin(th)

    def to_gable(g):
        return affinity.affine_transform(g, [c, -s_, s_, c, -W / 2, 0.0])

    return L, to_gable


def _horn_line(v):
    """(centre line (N, 2), half widths) of the left bargeboard's horn, in the gable's (x, z): it springs from the
    board's whole square-cut end (as wide as the board) and sweeps up, tapering, into a kelawit spiral."""
    th, B, horn, turns = math.radians(v["pitch"]), v["board"], v["horn"], v["turns"]
    L, _ = _board_frame(v)
    x0, z0 = -v["width"] / 2 + L * math.cos(th) - 0.5 * B * math.sin(th), L * math.sin(th) + 0.5 * B * math.cos(th)
    bend = math.pi / 2 - 0.3 - th  # up to nearly upright, leaning a little outwards
    rise = _curve(x0, z0, th, horn, bend, 0.8)
    phi = th + bend
    pts, half = [rise], [0.5 * B - 0.3 * B * np.linspace(0.0, 1.0, len(rise)) ** 0.8]
    if turns > 0.01:  # the kelawit spiral curling outwards and down
        Ls = (0.6 + 0.6 * turns) * (0.5 * horn + 0.6 * B)
        spiral = _curve(*rise[-1], phi, Ls, -2 * math.pi * turns, 0.9, int(24 + 36 * turns))
        pts.append(spiral[1:])
        half.append(np.linspace(0.2 * B, 0.045 * B, len(spiral))[1:])
    else:
        tip = _curve(*rise[-1], phi, 0.4 * B, -0.3, 1.0)
        pts.append(tip[1:])
        half.append(np.linspace(0.2 * B, 0.02 * B, len(tip))[1:])
    return np.vstack(pts), np.concatenate(half)


def gable_shapes(v) -> dict:
    """The left bargeboard's drawing in the gable's (x, z) (the right one is its mirror image): "board" (from its
    plumb-cut foot at the eaves to its square-cut end past the crossing), "horn" (springing from that end), "relief"
    (a running kelawit scroll all along the board between two rows of beads), "horn relief" (a raised rim round the
    horn and kelawit scrolls carved along it) and "frame" ((L, to_gable), see _board_frame())."""
    th, B = math.radians(v["pitch"]), v["board"]
    L, to_gable = _board_frame(v)
    board = to_gable(Polygon([(0.0, 0.0), (L, 0.0), (L, B), (B * math.tan(th), B)]))
    line, half = _horn_line(v)
    root = to_gable(box(L - 0.02 * B, 0.0, L + 0.06 * B, B))  # its foot: exactly the board's square-cut end
    horn = shapely.union_all([_stroke(line, half), root.difference(board)]).buffer(0)
    # the board's relief: one repeat of a running scroll with its two rows of beads, in the board's own (u, t),
    # repeated all along it
    n = max(2, int(round(L / 0.48)))  # a big tendril about every 0.25 m, up and down by turns
    rp = L / n
    unit_s, unit_t, _ = scroll_unit(rp, 0.74 * B, 0, 1.0)
    rb = 0.035 * B
    nb = max(1, int(round(rp / (2.5 * rb))))
    beads = [Point((i + 0.5) * rp / nb, t).buffer(rb, 2) for i in range(nb) for t in (0.07 * B, 0.93 * B)]
    unit = shapely.union_all([affinity.translate(shapely.union_all([unit_s] + unit_t), 0.0, 0.13 * B)] + beads)
    local = Polygon([(0.0, 0.0), (L, 0.0), (L, B), (B * math.tan(th), B)]).buffer(-0.01)
    relief = to_gable(shapely.union_all([affinity.translate(unit, k * rp) for k in range(n)]).intersection(local))
    rim = horn.difference(horn.buffer(-0.1 * B))
    inner = horn.buffer(-0.14 * B)
    curls = []
    k = 0
    for i in range(int(0.08 * len(line)), int(0.7 * len(line)), max(1, int(0.06 * len(line)))):
        d = line[min(i + 1, len(line) - 1)] - line[i - 1]
        phi = math.atan2(d[1], d[0])
        side = 1 if k % 2 else -1
        curls.append(kelawit(tuple(line[i]), phi + side * 0.5, 1.1 * half[i], 0, -side, 1.6))
        k += 1
    stroke = _stroke(line[: int(0.75 * len(line))], 0.12 * half[: int(0.75 * len(line))])
    horn_relief = shapely.union_all([rim, shapely.union_all(curls + [stroke]).intersection(inner)]).buffer(0)
    return {"board": board, "horn": horn, "relief": relief, "horn relief": horn_relief, "frame": (L, to_gable),
            "unit": unit, "repeats": n, "local": local}


# Ref: Orang Ulu (Kenyah, Kayan) longhouse gables at Sarawak Cultural Village, Long Nawang and Long Moh: the barge-
# boards cross at the ridge and run on as horns ending in kelawit spirals, the boards' faces carved all along with a
# running kelawit scroll between beaded edges, the horn faces carved too; pegged to the purlin ends about every 0.9 m.
def _gable_horns(m, v):
    """Crossed gable horns: two bargeboards along the roof's edges, pegged at each purlin, crossing at the top (the
    left one in front) and running on, out of their square-cut ends, as upswept horns ending in spirals; the boards'
    faces carved all along with a deep running kelawit scroll between rows of beads, the horns' faces with kelawit
    scrolls inside a raised rim."""
    W, th, B = v["width"], math.radians(v["pitch"]), v["board"]
    tb = 0.04 + 0.04 * B  # board thickness
    s = gable_shapes(v)
    board, horn, horn_relief = s["board"], s["horn"], s["horn relief"]
    L, to_gable = s["frame"]
    c_, s_ = math.cos(th), math.sin(th)
    relief_d = 0.02 + 0.04 * B
    peg_r, step = 0.035 + 0.05 * B, 0.9
    pegs = []
    for k in range(int(L / step)):
        u = 0.45 + k * step
        if u > L - 0.25 * B:
            break
        pegs.append((-W / 2 + u * c_ - 0.5 * B * s_, u * s_ + 0.5 * B * c_))
    # the board's relief, repeat by repeat in the board's own (u, t): the same repeat copied all along, those at the
    # ends (and where the left board crosses in front of the right one) cut to fit
    unit, n, local = s["unit"], s["repeats"], s["local"]
    rp = L / n
    hidden = affinity.affine_transform(_mirror(board), [c_, s_, -s_, c_, W / 2 * c_, -W / 2 * s_]).buffer(0.01)

    def unit_mesh(g):
        u = ds._Mesh()
        _put(u, sw.BELIAN, g, -relief_d, 0.002, "scroll relief", 0.003)
        return u

    whole = unit_mesh(unit)
    to_x = lambda V, dx, y: np.column_stack([-W / 2 + (V[:, 0] + dx) * c_ - V[:, 2] * s_, V[:, 1] + y,  # noqa: E731
                                             (V[:, 0] + dx) * s_ + V[:, 2] * c_])
    for hand, (y0, y1) in ((1, (-2 * tb, -tb)), (-1, (-tb, 0.0))):
        flip = (lambda g: g) if hand > 0 else _mirror
        cuts = np.linspace(0.0, L, max(2, int(round(L / 0.6))) + 1)  # the board in short lengths (for the tiles)
        for a, b in zip(cuts[:-1], cuts[1:]):
            _put(m, sw.BELIAN, flip(board.intersection(to_gable(box(a, -1.0, b, 2.0)))), y0, y1, "bargeboards")
        _put(m, sw.BELIAN, flip(horn), y0, y1, "horns")
        for k in range(n):
            g = affinity.translate(unit, k * rp)
            keep = local if hand > 0 else local.difference(hidden)
            if keep.contains(g):
                mesh = whole
            else:
                mesh = unit_mesh(affinity.translate(g.intersection(keep), -k * rp))
            fn = (lambda V, dx=k * rp, y=y0: to_x(V, dx, y)) if hand > 0 else \
                (lambda V, dx=k * rp, y=y0: to_x(V, dx, y) * (-1.0, 1.0, 1.0))
            _merge(m, mesh, fn, flip=hand < 0)
        _put(m, sw.BELIAN, flip(horn_relief), y0 - 0.8 * relief_d, y0 + 0.002, "horn carving", 0.001)
        for x, z in pegs:
            _peg(m, sw.BELIAN, x if hand > 0 else -x, z, y0, peg_r, relief_d + 0.01)
    # a big peg through the crossing
    zc = W / 2 * math.tan(th) + 0.5 * B / math.cos(th)
    _peg(m, sw.BELIAN, 0.0, zc, -2 * tb, 1.4 * peg_r, relief_d + 0.015)


# =========================================================================== the openwork balustrade
def balustrade_panel_shapes(pw: float, ph: float, d: float = 0.5) -> dict:
    """One balustrade panel pw x ph (its bottom middle at (0, 0)) drawn in (x, z): "border" (the band round it),
    "field" (the pierced field inside it) and "motif" (two aso back to back, mirrored: each a full head with open
    jaws, fangs, a tusk, a spiral eye and crests, its neck arching down into a scroll stem that roots in the bottom
    rail, and kelawit grown from them into every gap, so the field is mostly wood with narrow holes) and "curls"."""
    b = 0.05 * min(pw, ph) + 0.012
    inner = box(-pw / 2 + b, b, pw / 2 - b, ph - b)
    border = box(-pw / 2, 0.0, pw / 2, ph).difference(inner)
    half = box(0.0, b, pw / 2 - b, ph - b)
    hw, hh = pw / 2 - b, ph - 2 * b
    s = min(0.8 * hw / 1.05, 0.62 * hh / 0.75)
    hx, hz = 0.03 + 0.42 * s, b + hh - 0.42 * s
    aso = aso_head(hx, hz, s, 1).intersection(half.buffer(-0.003))
    # the neck: from the back of the head arching down and in, to root in the bottom rail by the middle
    neck = _spline([(hx - 0.15 * s, hz - 0.12 * s), (hx - 0.05 * s, hz - 0.45 * s), (0.25 * hw, b + 0.3 * hh),
                    (0.06 * hw, b + 0.08 * hh), (0.02 * hw, b - 0.01)], 30)
    nw = np.linspace(0.13, 0.07, 30) * s
    stem = _stroke(neck, nw).intersection(half.buffer(0.005))
    legs = [kelawit(tuple(neck[i]), a, 0.42 * s, 0, h, 1.2) for i, a, h in ((14, -0.4, 1), (21, 0.3, -1))]
    wood = shapely.union_all([aso, stem] + legs + [box(pw / 2 - b - 0.001, 0, pw / 2, ph), box(0, 0, pw / 2, b + 0.001),
                                                   box(0, ph - b - 0.001, pw / 2, ph)])
    sprouts = []
    g = (0.2 - 0.07 * d) * min(pw, ph)
    wood = _fill(wood, half, sprouts, g, 2.6 * g, 3.0 - 0.8 * d, 0, (pw, ph, d), x_min=0.0)
    _fill(wood, half, sprouts, 0.55 * g, 1.8 * g, 2.8 - 0.6 * d, 0, (pw, ph, d, 1), x_min=0.0)
    motif = shapely.union_all([aso, stem] + legs + sprouts).intersection(half).buffer(0)
    frame_half = box(0.0, 0.0, pw / 2, ph).difference(half)
    motif = _bridged(frame_half, {"motif": motif}, 0.012 + 0.02 * min(pw, ph), tiny=1e-5)["motif"]
    motif = _both(motif).intersection(inner)
    return {"border": border, "field": inner, "motif": motif, "curls": 2 * (len(sprouts) + 6)}


# Ref: Orang Ulu verandah (tanju/use') railings at Sarawak Cultural Village and the Orang Ulu halls of Miri and
# Belaga: a handrail and bottom rail between square posts about 1 m apart, the bays filled by boards pierced with
# kelawit scrolls and small aso heads; posts topped by carved knobs, rails pinned to the posts with pegs.
def _balustrade(m, v):
    """An openwork verandah balustrade: chamfered square posts a panel apart with turned knobs on top, a moulded
    handrail and a bottom rail, and between each two posts a board cut right through with two aso heads back to back
    and kelawit scrolls, its motifs carved with raised rims; pegs pin the rails to every post."""
    W, H, P, r = v["width"], v["height"], v["panel"], v["rail"]
    n = int(np.clip(round(W / P), 1, MAX_PANELS))
    ps = 1.6 * r + 0.02  # the posts' size (the handrail is as deep)
    cap = 0.09 * H + 0.03
    hr1 = H - cap  # the handrail's top
    hr0 = hr1 - 0.9 * r
    yc = -ps / 2
    xs = -W / 2 + ps / 2 + np.arange(n + 1) * (W - ps) / n
    c = 0.15 * ps
    for x in xs:
        _upright(m, sw.BELIAN, x - ps / 2, x + ps / 2, -ps, 0.0, 0.0, hr0, c, "posts")
        knob = sw.lathe([(0.0, 0.0), (0.42 * ps, 0.0), (0.42 * ps, 0.12 * cap), (0.3 * ps, 0.2 * cap),
                         (0.38 * ps, 0.45 * cap), (0.33 * ps, 0.7 * cap), (0.18 * ps, 0.88 * cap), (0.0, cap)], 20)
        m.add(sw.BELIAN, *ds._moved(knob, x, yc, hr1), piece="post caps")
    # the handrail: rounded on top, chamfered under
    hw = 0.8 * r + 0.008
    prof = [(yc - hw * math.cos(a), hr0 + 0.55 * (hr1 - hr0) + 0.45 * (hr1 - hr0) * math.sin(a))
            for a in np.linspace(0.0, math.pi, 13)]
    prof = [(yc + hw, hr0 + 0.12 * (hr1 - hr0)), (yc + hw - 0.1 * hw, hr0), (yc - hw + 0.1 * hw, hr0),
            (yc - hw, hr0 + 0.12 * (hr1 - hr0))] + prof
    m.add(sw.BELIAN, *ds.side_profile(Polygon(prof), -W / 2, W / 2), piece="handrail")
    zb0, zb1 = 0.05 * H, 0.05 * H + 0.75 * r + 0.02
    pw, ph = (W - ps) / n - ps, hr0 - zb1
    wide = min(pw, 1.5 * ph)  # a long, stretched panel is drawn at most 1.5 times as wide as it's tall, then
    shapes = balustrade_panel_shapes(wide, ph)  # stretched (so a long run stays in budget)
    if wide < pw:
        shapes = {k: affinity.scale(g, pw / wide, 1.0, origin=(0.0, 0.0)) if hasattr(g, "geom_type") else g
                  for k, g in shapes.items()}
    tp = 0.3 * ps + 0.012
    edge, sink = 0.006, 0.18 * tp
    one = ds._Mesh()
    tol = 0.003 * max(1.0, n / 8)  # many panels: each drawn a little plainer, to stay in budget
    carve(one, sw.BELIAN, shapes["border"], yc - tp / 2, yc + tp / 2, "panels", "carving", edge, sink, tol=tol)
    carve(one, sw.BELIAN, shapes["motif"], yc - tp / 2, yc + tp / 2 - 0.15 * tp, "panels", "carving", edge, sink,
          tol=tol)
    for k in range(n):
        x0 = xs[k] + ps / 2
        _rail(m, sw.BELIAN, x0, xs[k + 1] - ps / 2, yc - 0.42 * ps, yc + 0.42 * ps, zb0, zb1, 0.12 * ps, "bottom rail")
        _merge(m, one, lambda V, dx=x0 + pw / 2, dz=zb1: V + (dx, 0.0, dz))
    for x in xs:  # pegs through the rails into each post
        for z in (0.5 * (zb0 + zb1), hr0 - 0.25 * ps):
            _peg(m, sw.BELIAN, x, z, -ps, 0.09 * ps, 0.012, n=10)


# =========================================================================== the openwork vent
def vent_shapes(v) -> dict:
    """The vent board's drawing in (x, z) inside its frame (the opening's bottom middle at (0, 0)): "border" (a band
    round the board), "field" (the pierced field inside it), "hornbill" (a spread-winged hornbill in the middle),
    "scrolls" (a running kelawit scroll out to both ends, its tendrils curling up and down by turns, with kelawit
    grown into every gap so the board is mostly wood with narrow holes, mirrored; joined to the hornbill's wing
    tips) and "curls" (how many kelawit). More hole density: thinner, smaller and more curls, so less wood."""
    W, H, d = v["width"], v["height"], v["density"]
    f = min(0.05, 0.12 * H)
    bw, bh = W - 2 * f, H - 2 * f
    b = 0.09 * bh + 0.006
    inner = box(-bw / 2 + b, f + b, bw / 2 - b, H - f - b)
    border = box(-bw / 2, f, bw / 2, H - f).difference(inner)
    zc = H / 2
    s = min((bh - 2 * b) / 0.66, 0.32 * bw)
    bird = hornbill_spread(zc - 0.01 * s, s).intersection(inner.buffer(-0.002))
    x0, x1 = 0.3 * s, bw / 2 - b
    ih = bh - 2 * b
    n = max(1, int(round((x1 - x0) / max(0.05, ih * (1.9 - 1.1 * d)))))
    wd = 1.4 - 0.5 * d  # strokes thin out as the holes get denser
    stem, tendrils, _ = running_scroll(x1 - x0 + 0.01, ih, n, 0, wd)
    parts = [affinity.translate(g, x0 - 0.005, f + b) for g in [stem] + tendrils]
    half = box(0.0, f + b, x1, H - f - b)
    scrolls = shapely.union_all(parts).intersection(half).difference(bird).buffer(0)
    wood = shapely.union_all([scrolls, bird.intersection(half), box(x1 - 0.001, f, bw / 2, H - f),
                              box(0.0, f, bw / 2, f + b + 0.001), box(0.0, H - f - b - 0.001, bw / 2, H - f)])
    sprouts = []
    g = (0.36 - 0.16 * d) * ih
    _fill(wood, half, sprouts, g, 2.2 * g, 2.6 * wd, 0, (W, H, d), x_min=0.25 * s)
    scrolls = shapely.union_all([scrolls] + sprouts).intersection(half).difference(bird).buffer(0)
    frame_half = box(0.0, 0.0, bw / 2, H).difference(half)
    joined = _bridged(frame_half, {"scrolls": scrolls, "bird": bird.intersection(half)}, 0.25 * b + 0.006, tiny=2e-5)
    bird = _both(joined["bird"]).intersection(inner)
    scrolls = _both(joined["scrolls"]).intersection(inner)
    return {"border": border, "field": inner, "hornbill": bird, "scrolls": scrolls.buffer(0),
            "curls": 4 * n + 2 * len(sprouts), "frame": f}


# Ref: Kenyah longhouse apartment walls (Sarawak Cultural Village, Borneo Cultures Museum): long low pierced boards
# 20-80 cm tall over doors and along the top of the room walls let the smoke and air through; mirrored kelawit
# scrolls run out from a hornbill or aso in the middle.
def _vent(m, v):
    """An openwork vent board pushed into a wall: a lining frame, and a board cut right through with a spread-winged
    hornbill in the middle and a running kelawit scroll out to each end, every motif carved with a raised rim and
    the board's border with a sunk groove."""
    W, H, D, t = v["width"], v["height"], v["depth"], v["thick"]
    s = vent_shapes(v)
    f = s["frame"]
    c = 0.15 * f
    _upright(m, sw.BELIAN, -W / 2, -W / 2 + f, 0.0, D, 0.0, H, c, "frame")
    _upright(m, sw.BELIAN, W / 2 - f, W / 2, 0.0, D, 0.0, H, c, "frame")
    _rail(m, sw.BELIAN, -W / 2 + f, W / 2 - f, 0.0, D, 0.0, f, c, "frame")
    _rail(m, sw.BELIAN, -W / 2 + f, W / 2 - f, 0.0, D, H - f, H, c, "frame")
    y0 = D / 2 - t / 2
    edge, sink = 0.004 + 0.004 * H, 0.22 * t
    groove = s["border"].buffer(-0.35 * (0.09 * (H - 2 * f))).boundary.buffer(0.003)
    carve(m, sw.BELIAN, s["border"], y0, y0 + t, "board", "carving", edge, sink, grooves=groove)
    carve(m, sw.BELIAN, s["scrolls"], y0, y0 + t, "scrolls", "carving", edge, sink)
    carve(m, sw.BELIAN, s["hornbill"], y0, y0 + t, "hornbill", "carving", edge, sink)


# =========================================================================== the aso guardian post
def _spiral3(start, e1, e2, length, turns, r0, r1, power=1.3, n=0):
    """(path, radii) of a curl: a line from *start* setting off along e1 and curling towards e2 by *turns* (*n*
    points; 0: more the more it turns)."""
    n = n or int(24 + 30 * turns)
    pts = _curve(0.0, 0.0, 0.0, length, 2 * math.pi * turns, power, n)
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    P = np.asarray(start, float) + pts[:, :1] * e1 + pts[:, 1:2] * e2
    return P, np.linspace(r0, r1, len(P))


# Ref: Kenyah/Kayan/Bahau guardian posts (Met Museum "Guardians of the Longhouse" and its aso finials: a dragon-like
# creature with a long snout and curving boar-like tusks, covered in dense interlocking scrollwork; Sainsbury Centre
# Kenyah-Kayan board: circular eyes once inlaid with shell or bone rings; roots.gov.sg aso house post: big glaring
# eyes to ward off evil): a belian post with carved bands below the rearing aso, its body scaled, the figure often
# picked out in white, black and red.
def _aso_post(m, v):
    """An aso guardian post: a round post with raised bands and between them bands of interlocking kelawit carved
    round it, its top flaring into a beaded disc; on it sits a rearing aso: its body and neck carved all over with
    kelawit scrolls and rows of scales and spines, rising from great haunches resting on the disc, four legs
    gripping the post top with curled claws, a long snout curling up at its tip, an open jaw with boar's tusks,
    fangs and rows of teeth, carved ringed eyes with a spiral at their middle (the outer ring painted white), a red
    tongue curling out, a crest of kelawit plates down its head and neck, cheek curls and a spiral tail."""
    H, d, share, curl = v["height"], v["diameter"], v["share"], v["curl"]
    r = d / 2
    z0 = H * (1.0 - share)
    F = H * share
    hp = min(0.07, 0.15 * z0)  # the carved disc the aso sits on, the post's top flaring out into it
    shaft = sw.lathe([(0.0, 0.0), (r, 0.0), (r, z0 - hp), (1.12 * r, z0 - 0.55 * hp), (1.2 * r, z0 - 0.25 * hp),
                      (1.2 * r, z0), (0.0, z0)], 40)
    m.add(sw.BELIAN, *shaft, piece="shaft")
    C = 2 * math.pi * r
    for k in range(int(C / 0.045)):  # a ring of beads round the disc's edge
        a = 2 * math.pi * k / int(C / 0.045)
        m.add(sw.BELIAN, *ds._ellipsoid(1.2 * r * math.cos(a), 1.2 * r * math.sin(a), z0 - 0.45 * hp, 0.012, 0.012,
                                        0.014, 8, 5), piece="shaft carving")
    nb = 2 + int(z0 > 0.8) + int(z0 > 1.6)
    zbs = []
    for k in range(nb):  # raised bands
        zb = 0.08 + (z0 - hp - 0.2) * (k / max(1, nb - 1)) if nb > 1 else z0 - hp - 0.1
        hb = min(0.06, 0.08 * z0)
        zb = min(zb, z0 - hp - hb)
        zbs.append((zb, zb + hb))
        ring = sw.lathe([(0.97 * r, zb), (r + 0.018, zb + 0.15 * hb), (r + 0.018, zb + 0.85 * hb),
                         (0.97 * r, zb + hb)], 40)
        m.add(sw.BELIAN, *ring, piece="bands")
    # between the bands, carved bands of interlocking kelawit running round the post, a row of teeth under the top
    zz0, zz1 = z0 - hp - min(0.16, 0.25 * z0), z0 - hp - 0.01
    nt = max(6, int(C / 0.06))
    teeth = [Polygon([(-C / 2 + k * C / nt, zz0), (-C / 2 + (k + 1) * C / nt, zz0),
                      (-C / 2 + (k + 0.5) * C / nt, zz1)]) for k in range(nt)]
    zig = shapely.union_all(teeth).difference(shapely.union_all(teeth).buffer(-0.008))
    _wrapped(m, sw.BELIAN, zig, r - 0.004, 0.0, 0.016, "shaft carving")
    gaps = [(a[1] + 0.012, b[0] - 0.012) for a, b in zip(zbs[:-1], zbs[1:])] + [(zbs[-1][1] + 0.012, zz0 - 0.012)]
    for g0, g1 in gaps:
        h = g1 - g0
        if h < 0.08:
            continue
        scroll = affinity.translate(_scroll_band(C, h, max(2, int(round(C / (1.3 * h))))), -C / 2, g0)
        _wrapped(m, sw.BELIAN, scroll, r - 0.003, 0.0, 0.014, "shaft carving")
    # the figure, built F tall from z0 then fitted to exactly H
    f = ds._Mesh()
    k = F
    q = lambda *p: np.array([p[0] * k, p[1] * k, z0 + p[2] * k])  # noqa: E731
    body = _spline([q(0, 0.16, 0.1), q(0, 0.1, 0.2), q(0, -0.02, 0.36), q(0, -0.08, 0.52), q(0, -0.06, 0.66),
                    q(0, -0.02, 0.76)], 28)
    br = np.interp(np.linspace(0, 1, 28), [0, 0.2, 0.5, 0.75, 1.0], [0.16, 0.17, 0.14, 0.1, 0.09]) * k
    f.add(sw.BELIAN, *sweep(body, br, 28), piece="aso")
    # kelawit scrolls carved all over the body and neck, a running scroll down each side
    S = float(np.linalg.norm(np.diff(body, axis=0), axis=1).sum())
    Cq = 0.5 * math.pi * float(br.mean())  # a quarter of the way round
    one = _scroll_band(S, 0.94 * Cq, max(3, int(round(S / (1.1 * Cq)))))
    for q_ in range(4):
        _on_tube(f, sw.BELIAN, body, br, affinity.translate(one, 0.0, (q_ + 0.03) * Cq), -0.004 * k, 0.014 * k,
                 "scroll relief", 0.025 * k, 0.0012)
    for sx in (-1, 1):
        f.add(sw.BELIAN, *ds._ellipsoid(sx * 0.13 * k, 0.08 * k, z0 + 0.15 * k, 0.12 * k, 0.16 * k, 0.12 * k, 16, 10),
              piece="aso")
        f.add(sw.BELIAN, *ds._ellipsoid(sx * 0.1 * k, -0.07 * k, z0 + 0.5 * k, 0.07 * k, 0.08 * k, 0.085 * k, 14, 8),
              piece="aso")
    f.add(sw.BELIAN, *ds._ellipsoid(0.0, -0.08 * k, z0 + 0.8 * k, 0.1 * k, 0.13 * k, 0.09 * k, 18, 10), piece="aso")
    snout = _spline([q(0, -0.12, 0.83), q(0, -0.24, 0.85), q(0, -0.36, 0.86)], 12)
    f.add(sw.BELIAN, *sweep(snout, np.linspace(0.075, 0.045, 12) * k, 16), piece="aso")
    Ss = float(np.linalg.norm(np.diff(snout, axis=0), axis=1).sum())  # a scroll along each side of the snout
    sn_ = _scroll_band(Ss, 0.4 * math.pi * 0.06 * k)
    for t0 in (0.25 * math.pi * 0.06 * k, 1.35 * math.pi * 0.06 * k):
        _on_tube(f, sw.BELIAN, snout, np.linspace(0.075, 0.045, 12) * k,
                 affinity.translate(sn_, 0.0, t0), -0.003 * k, 0.012 * k, "scroll relief",
                 0.02 * k)
    jaw = _spline([q(0, -0.1, 0.74), q(0, -0.2, 0.7), q(0, -0.3, 0.69)], 12)
    f.add(sw.BELIAN, *sweep(jaw, np.linspace(0.055, 0.03, 12) * k, 14), piece="aso")
    t_up = 0.3 + 1.4 * curl  # how far the curls turn
    P, R = _spiral3(q(0, -0.35, 0.86), (0, -1, 0), (0, 0, 1), 0.3 * k * (0.6 + 0.6 * curl), t_up, 0.045 * k,
                    0.014 * k)
    f.add(sw.BELIAN, *sweep(P, R, 14), piece="curls")  # the snout's upturned curl
    P, R = _spiral3(q(0, 0.2, 0.1), (0, 0.6, 0.8), (0, 0.8, -0.6), 0.55 * k * (0.6 + 0.5 * curl), 0.4 + 1.6 * curl,
                    0.07 * k, 0.015 * k)
    f.add(sw.BELIAN, *sweep(P, R, 14), piece="curls")  # the spiral tail
    for j, sx in enumerate((-0.05, 0.0, 0.05)):  # crest curls sweeping back from the head
        P, R = _spiral3(q(sx, -0.04, 0.86), (0, 0.55, 0.83), (0, 0.83, -0.55), 0.22 * k * (0.7 + 0.5 * curl),
                        t_up * (0.9 + 0.1 * j), 0.028 * k, 0.008 * k)
        f.add(sw.BELIAN, *sweep(P, R, 12), piece="curls")
    for sx in (-1, 1):  # cheek curls and brow curls
        P, R = _spiral3(q(sx * 0.1, -0.06, 0.76), (0, 0.6, -0.8), (0, -0.8, -0.6), 0.16 * k * (0.7 + 0.5 * curl),
                        t_up, 0.022 * k, 0.007 * k)
        f.add(sw.BELIAN, *sweep(P, R, 12), piece="curls")
        P, R = _spiral3(q(sx * 0.07, -0.14, 0.9), (0, 0.8, 0.6), (0, 0.6, -0.8), 0.12 * k * (0.7 + 0.5 * curl),
                        t_up, 0.016 * k, 0.006 * k)
        f.add(sw.BELIAN, *sweep(P, R, 10), piece="curls")
    for sx in (-1, 1):  # a boar's tusk curving up and out of each side of the jaw, and two fangs hanging down
        up = _spline([q(sx * 0.04, -0.25, 0.71), q(sx * 0.1, -0.29, 0.77), q(sx * 0.12, -0.28, 0.86),
                      q(sx * 0.09, -0.24, 0.92)], 14)
        f.add(sw.MOTIF_WHITE, *sweep(up, np.linspace(0.02, 0.003, 14) * k, 10), piece="fangs")
        lo = _spline([q(sx * 0.03, -0.22, 0.69), q(sx * 0.045, -0.235, 0.75), q(sx * 0.035, -0.25, 0.8)], 10)
        f.add(sw.MOTIF_WHITE, *sweep(lo, np.linspace(0.013, 0.002, 10) * k, 10), piece="fangs")
    for sx in (-1, 1):  # rows of small teeth
        for j in range(6):
            t = j / 5
            a = q(sx * 0.04, -0.13 - 0.12 * t, 0.8 + 0.012 * t)
            f.add(sw.MOTIF_WHITE, *sweep([a, a + (0, 0, -0.035 * k)], [0.009 * k, 0.001 * k], 6), piece="teeth")
            b = q(sx * 0.03, -0.12 - 0.1 * t, 0.725 - 0.02 * t)
            f.add(sw.MOTIF_WHITE, *sweep([b, b + (0, 0, 0.03 * k)], [0.008 * k, 0.001 * k], 6), piece="teeth")
    for sx in (-1, 1):  # carved eyes: a domed boss ringed by two raised rings, a spiral at its middle, the outer
        c = q(sx * 0.075, -0.14, 0.86)  # ring painted white
        ne = np.array([sx * 0.75, -0.66, 0.0])
        ne /= np.linalg.norm(ne)
        u_, w_ = np.cross(ne, (0.0, 0.0, 1.0)), np.array([0.0, 0.0, 1.0])
        u_ /= np.linalg.norm(u_)
        V, Fe = ds._ellipsoid(0.0, 0.0, 0.0, 0.042 * k, 0.042 * k, 0.016 * k, 14, 7)  # the boss, flat towards ne
        V = c + V[:, :1] * u_ + V[:, 1:2] * w_ + V[:, 2:3] * ne
        f.add(sw.BELIAN, V, Fe if _vol(V, Fe) > 0 else Fe[:, ::-1], piece="eyes")
        for rad, tr, colour, piece in ((0.05, 0.007, sw.BELIAN, "eyes"), (0.034, 0.005, sw.BELIAN, "eyes"),
                                       (0.043, 0.004, sw.MOTIF_WHITE, "eye paint")):
            a = np.linspace(0.0, 2 * math.pi, 26)[:-1]
            ring = c + 0.006 * k * ne + rad * k * (np.cos(a)[:, None] * u_ + np.sin(a)[:, None] * w_)
            f.add(colour, *sweep(np.vstack([ring, ring[:1] + 1e-6 * k * u_]), tr * k, 8), piece=piece)
        sp = _curve(0.0, 0.0, 0.0, 0.07 * k, 2 * math.pi * 1.6, 0.4, 30)  # the spiral pupil
        sp = sp - sp.mean(axis=0)
        P = c + 0.014 * k * ne + sp[:, :1] * u_ + sp[:, 1:2] * w_
        f.add(sw.BELIAN, *sweep(P, np.linspace(0.005, 0.003, len(P)) * k, 6), piece="eyes")
    tongue = _spline([q(0, -0.2, 0.72), q(0, -0.34, 0.66), q(0, -0.42, 0.6), q(0, -0.44, 0.52)], 16)
    P, R = _spiral3(tongue[-1], (0, -0.1, -1), (0, 1, 0), 0.08 * k, 0.6, 0.016 * k, 0.008 * k, n=24)
    f.add(sw.MOTIF_RED, *sweep(np.vstack([tongue, P[1:]]), np.r_[np.linspace(0.024, 0.017, 16) * k, R[1:]], 12),
          piece="tongue")
    for sx in (-1, 1):  # legs: front legs gripping the post top, hind legs folded under the haunches
        for path in ([q(sx * 0.1, -0.1, 0.48), q(sx * 0.17, -0.2, 0.3), q(sx * 0.13, -0.16, 0.06)],
                     [q(sx * 0.17, 0.06, 0.18), q(sx * 0.26, -0.02, 0.12), q(sx * 0.17, -0.08, 0.03)]):
            P = _spline(path, 14)
            f.add(sw.BELIAN, *sweep(P, np.linspace(0.05, 0.034, 14) * k, 14), piece="legs")
            for j in (-1, 0, 1):  # three curled claws on each foot
                Pc, Rc = _spiral3(P[-1] + np.array([0.025 * j * k, -0.02 * k, 0.0]), (0.25 * j, -1, -0.2),
                                  (0, 0, -1), 0.06 * k, 0.35, 0.012 * k, 0.003 * k, n=24)
                f.add(sw.MOTIF_WHITE, *sweep(Pc, Rc, 8), piece="claws")
    # scales along the back and neck: rows of little plates either side of a ridge of spines
    tang = np.gradient(body, axis=0)
    for j in range(3, 26, 2):
        p, t = body[j], tang[j] / np.linalg.norm(tang[j])
        back = np.cross(t, (1.0, 0.0, 0.0))
        back /= np.linalg.norm(back)
        if back[1] < 0:
            back = -back
        for sx in (-1, 1):
            c = p + br[j] * (0.86 * back + 0.45 * sx * np.array([1.0, 0.0, 0.0]))
            f.add(sw.BELIAN, *ds._ellipsoid(*c, 0.035 * k, 0.03 * k, 0.03 * k, 8, 5), piece="scales")
        tip = p + br[j] * back * 1.25
        f.add(sw.BELIAN, *sweep([p + br[j] * back * 0.8, tip], [0.022 * k, 0.002 * k], 8), piece="spines")
    for j, (yy, zz, a, size) in enumerate(((-0.06, 0.9, 1.9, 0.2), (0.01, 0.85, 1.5, 0.18), (0.06, 0.74, 1.2, 0.17),
                                            (0.1, 0.6, 1.0, 0.15))):
        # a crest of carved kelawit plates down the head and the back of the neck
        g = kelawit((yy * k, zz * k), a, size * k, 0, -1, 1.5)
        plate = affinity.affine_transform(g, [1, 0, 0, 1, 0, z0])
        for poly in _polygons(_clean(plate, 0.0008), 1e-9):
            f.add(sw.BELIAN, *ds.side_profile(poly, -0.012 * k, 0.012 * k), piece="crest")
    # the aso sits down on the post's carved top: its haunches rest on it
    low = np.vstack(f.groups[(sw.BELIAN, "aso")][0])[:, 2].min()
    _drop = low - (z0 - 0.015 * F)
    g_ = ds._Mesh()
    _merge(g_, f, lambda V: V - (0.0, 0.0, _drop))
    f = g_
    top = max(np.vstack(vs).max(axis=0)[2] for vs, _ in f.groups.values())
    fit = F / max(top - z0, 1e-6)
    _merge(m, f, lambda V: np.column_stack([V[:, 0], V[:, 1], z0 + (V[:, 2] - z0) * fit]))


# =========================================================================== the kelawit frieze
def _grown(root, heading, box_, style, hand, width, turns=None, power=None):
    """(shape, base half width) of a kelawit springing from *root* at *heading*, as big as fits in *box_*
    (x0, z0, x1, z1)."""
    one, line = _kelawit((0.0, 0.0), heading, 1.0, style, hand, width, turns, power)
    bx0, bz0, bx1, bz1 = one.bounds
    x, z = root
    lim = [(box_[2] - x) / bx1 if bx1 > 1e-9 else 9.0, (x - box_[0]) / -bx0 if bx0 < -1e-9 else 9.0,
           (box_[3] - z) / bz1 if bz1 > 1e-9 else 9.0, (z - box_[1]) / -bz0 if bz0 < -1e-9 else 9.0]
    k = max(min(lim), 1e-3)
    g = affinity.translate(affinity.scale(one, k, k, origin=(0, 0)), x, z)
    return g, 0.5 * KELAWIT[int(style)][3] * k * width


def scroll_unit(rp: float, height: float, style: int = 0, width: float = 1.0):
    """(stem, tendrils, roots) of one repeat *rp* long of running_scroll(), from x = 0: its piece of the stem (with
    the nodes and the little curls filling its gaps, which may reach a little into the next repeats) and its two
    big kelawit. (Kept once drawn: the same sizes come back often.)"""
    return _scroll_unit(round(rp, 6), round(height, 6), int(style), round(width, 6))


@lru_cache(maxsize=256)
def _scroll_unit(rp: float, height: float, style: int, width: float):
    zc, amp = height / 2, 0.08 * height
    wave = lambda x: zc + amp * np.sin(2 * math.pi * x / rp)  # noqa: E731
    hs = (0.045 * height + 0.002) * width * (1.3 if style == 2 else 1.0)
    m = 0.025 * height
    st = KELAWIT[int(style)]
    w_big = (1.95 if style == 0 else 2.0 if style == 1 else 1.85) * width

    def big(k, side):
        xr = (k + (0.06 if side > 0 else 0.56)) * rp
        zr = float(wave(xr))
        zz = zr if side > 0 else 2 * zc - zr  # drawn above a mirrored stem, then turned over for below
        g, hw = _grown((xr, zz), 0.28, (xr - 0.3 * rp, zz - 0.3 * height, xr + 0.98 * rp, height - m), style, 1, w_big,
                       st[1] + 0.15, st[2] + 0.9)
        if side < 0:
            g = affinity.scale(g, 1.0, -1.0, origin=(0.0, zc))
        return g, (xr, zr, hw)

    ctx = [big(k, side) for k in (-1, 0, 1) for side in (1, -1)]
    xs = np.linspace(-rp, 2 * rp, 72)
    stem_ctx = _stroke(np.column_stack([xs, wave(xs)]), hs, round_end=False)
    nodes = [Point(x, z).buffer(1.4 * hw, 10) for _, (x, z, hw) in ctx]
    wood = shapely.union_all([stem_ctx] + nodes + [g for g, _ in ctx]).buffer(0)
    extra = []
    if style == 2:  # Berawan: rows of short hooked thorns all along both sides of the stem
        for x in np.arange(rp / 16, rp, rp / 8):
            for sgn in (1, -1):
                extra.append(kelawit((x, float(wave(x))), math.pi / 2 - sgn * (math.pi / 2 - 1.1),
                                     0.44 * min(rp, height), 2, sgn, 2.3 * width))
        wood = shapely.union_all([wood] + extra).buffer(0)
    sprouts = []  # little curls grown into the gaps that are left, from the nearest wood
    g = 0.24 * height
    field = box(-0.3 * rp, m, 1.3 * rp, height - m)
    _fill(wood, field, sprouts, g, 2.0 * g, (2.3 if style < 2 else 3.8) * width, style, (rp, height, style), x_min=0.0,
          x_max=rp)
    xs = np.linspace(0.0, rp, 26)
    piece = _stroke(np.column_stack([xs, wave(xs)]), hs, round_end=False).intersection(box(0.0, 0.0, rp, height))
    stem = shapely.union_all([piece, nodes[2], nodes[3]] + extra + sprouts).intersection(box(-rp, 0.0, 2 * rp, height))
    return stem.buffer(0), [g for g, _ in ctx[2:4]], [r for _, r in ctx[2:4]]


def running_scroll(length: float, height: float, n: int, style: int = 0, width: float = 1.0):
    """(stem, tendrils, roots) of a running kelawit scroll *length* long and *height* tall drawn in (x, z) from
    (0, 0), as densely filled as a Kenyah carver fills it: a wavy stem along its middle with a round node at every
    place a tendril springs from, and in each of its *n* repeats a big kelawit running along above the stem and
    curling over, and another below it (interlocking with the next), with little curls grown into the gaps left
    (part of the stem). Berawan (*style* 2) adds rows of short hooked thorns along the stem. Every repeat is the
    same, as a carver repeats it (scroll_unit()). *roots*: (x, z, base half width) where each tendril springs, inside
    its node."""
    rp = length / n
    unit_s, unit_t, unit_r = scroll_unit(rp, height, style, width)
    band = box(0.0, 0.0, length, height)
    stem, tendrils, roots = [], [], []
    for k in range(n):
        dx = k * rp
        stem.append(affinity.translate(unit_s, dx))
        for t, (x, z, hw) in zip(unit_t, unit_r):
            t = affinity.translate(t, dx).intersection(band)
            tendrils.append(max(_polygons(t, 0.0), key=lambda p: p.area))
            roots.append((x + dx, z, hw))
    return shapely.union_all(stem).intersection(band).buffer(0), tendrils, roots


# Ref: kelawit / kalong kawit (fern sprouts, vine tendrils) fill Orang Ulu designs; the Kenyah draw them long and
# very curly, the Kayan less so, the Berawan and Kejaman short and thorn-like (Sarawak Museum, "The Sense of Order of
# Orang Ulu Decorative Arts"; dayakdaily "Curly Kelawit"); painted black and white on longhouse walls or carved
# 1-3 cm deep on eave boards and dados.
def _frieze(m, v):
    """A kelawit frieze: a plank with raised beaded borders and a row of little teeth along each, and between them a
    densely carved running kelawit scroll (a wavy stem with two big kelawit curling off it in every repeat, up and
    down by turns, and little curls filling the gaps), drawn Kenyah, Kayan or Berawan. Carved, the ground between
    the motifs is cut back and stained black, as Kenyah carvers do, and the motifs stand proud with raised rims; at
    no relief they are painted black, outlined in white."""
    W, H, R, style, rel = v["width"], v["height"], v["repeat"], int(v["style"]), v["relief"]
    n = int(np.clip(round(W / R), 1, MAX_REPEATS))
    bt = 0.045 + 0.01 * H  # the plank (a thick one, standing well out from the wall)
    c = 0.25 * bt
    bh = 0.08 * H + 0.008  # the borders
    band = H - 2 * bh
    teeth = []
    nt = max(4, int(W / (0.9 * bh)))
    for z0, z1 in ((0.45 * bh, bh * 0.98), (H - 0.45 * bh, H - bh * 0.98)):
        for k in range(nt):
            a, b = -W / 2 + k * W / nt, -W / 2 + (k + 1) * W / nt
            teeth.append(Polygon([(a + 0.08 * (b - a), z0), (b - 0.08 * (b - a), z0), ((a + b) / 2, z1)]))
    beads = [box(-W / 2, 0.06 * bh, W / 2, 0.36 * bh), box(-W / 2, H - 0.36 * bh, W / 2, H - 0.06 * bh)]
    teeth, beads = shapely.union_all(teeth), shapely.union_all(beads)
    border = shapely.union_all([teeth, beads])
    ns = max(1, int(round(W / 0.5)))  # the plank in short lengths (so a far-off end never draws over the carving)
    cuts = [(-W / 2 + k * W / ns, -W / 2 + (k + 1) * W / ns) for k in range(ns)]
    painted = rel < 0.001  # painted flat: black on a white outline, the borders yellow and red
    gd = 0.0 if painted else 0.4 * rel  # the ground is cut back this far behind the plank's face
    for x0, x1 in cuts:
        _rail(m, sw.BELIAN, x0, x1, -bt + gd, 0.0, 0.0, H, c, "board")
        if painted:
            pt = 0.0015
            _put(m, sw.MOTIF_YELLOW, teeth.intersection(box(x0, 0.0, x1, H)), -bt - pt, -bt + 0.0005, "border")
            _put(m, sw.MOTIF_RED, beads.intersection(box(x0, 0.0, x1, H)), -bt - pt, -bt + 0.0005, "border stripes")
            continue
        for z0, z1 in ((0.0, bh), (H - bh, H)):  # the raised borders, at the plank's full face
            _rail(m, sw.BELIAN, x0, x1, -bt, -bt + gd + 0.001, z0, z1, 0.5 * c, "board")
        _put(m, sw.BELIAN, border.intersection(box(x0, 0.0, x1, H)), -bt - 0.7 * rel, -bt + 0.002, "border")
        bands = shapely.union_all([box(x0, 0.0, x1, bh), box(x0, H - bh, x1, H)])  # their ground stained too
        _put(m, sw.MOTIF_BLACK, bands.difference(border.buffer(0.0015)), -bt - 0.0008, -bt + 0.0012,
             "stained ground", 0.0014)
    # the carving, one repeat at a time: every repeat is the same, so the middle ones are copies of one
    rp = W / n
    unit_s, unit_t, _ = scroll_unit(rp, band - 0.01, style)
    motif_u = shapely.union_all([affinity.translate(g, dx) for g in [unit_s] + unit_t for dx in (-rp, 0.0, rp)])
    tol = 0.0014 * max(1.0, n / 10)  # (kept under the tile drawing's 60,000 triangles at the defaults)
    y0, sink = -bt - rel, 0.3 * rel
    edge = 0.004 + 0.008 * band

    def repeat(lo, hi):
        """One repeat's carving (from x = 0) cut to lo <= x <= hi."""
        u = ds._Mesh()
        keep = box(lo, -1.0, hi, band + 1.0)
        if painted:
            own = box(max(lo, 0.0), -1.0, min(hi, rp), band + 1.0)
            _put(u, sw.MOTIF_BLACK, unit_s.intersection(keep), -bt - 0.0015, -bt + 0.0005, "stem", tol)
            for g in unit_t:
                _put(u, sw.MOTIF_BLACK, g.intersection(keep), -bt - 0.0015, -bt + 0.0005, "tendrils", tol)
            ring = motif_u.buffer(0.004 + 0.008 * band).difference(motif_u).intersection(own)
            _put(u, sw.MOTIF_WHITE, ring.intersection(box(-1.0, 0.0, rp + 1.0, band)), -bt - 0.0015, -bt + 0.0005,
                 "white outline", tol)
            return u
        ground = box(max(lo, 0.0), 0.0, min(hi, rp), band - 0.01).difference(motif_u.buffer(0.0015))
        _put(u, sw.MOTIF_BLACK, ground, -bt + gd - 0.0008, -bt + gd + 0.0012, "stained ground", tol)
        carve(u, sw.BELIAN, unit_s.intersection(keep), y0, -bt + gd + 0.001, "stem", "carving", edge, sink, tol=tol)
        for g in unit_t:
            g = g.intersection(keep)
            line = g.buffer(-1.6 * edge).boundary.buffer(0.0025) if g.area > 1e-4 else None
            carve(u, sw.BELIAN, g, y0, -bt + gd + 0.001, "tendrils", "carving", edge, sink, grooves=line, tol=tol)
        return u

    middle = repeat(-rp, 2 * rp) if n > 2 else None
    for k in range(n):
        u = middle if 0 < k < n - 1 else repeat(-k * rp, W - k * rp)
        _merge(m, u, lambda V, dx=-W / 2 + k * rp: V + (dx, 0.0, bh + 0.005))


# =========================================================================== the beadwork panel
BEADS = (sw.MOTIF_BLACK, sw.MOTIF_YELLOW, sw.MOTIF_WHITE, sw.MOTIF_RED, BEAD_BLUE, BEAD_GREEN)
BEAD_NAMES = ("black beads", "yellow beads", "white beads", "red beads", "blue beads", "green beads")


def _motif_drawing(motif: int):
    """(outline shapes, fill shapes, accent shapes) of a beadwork motif's right half, drawn in a box 1 wide (x from
    0 to 0.5) and 1 tall (z from 0 to 1)."""
    if motif == 0:  # an aso: its head up high, its body curling down into kelawit limbs
        head = aso_head(0.2, 0.68, 0.36, 1)
        body = _stroke(_spline([(0.12, 0.6), (0.22, 0.45), (0.3, 0.3), (0.2, 0.16)], 20), 0.04)
        limbs = [kelawit((0.22, 0.45), -0.3, 0.32, 0, -1, 1.4), kelawit((0.27, 0.3), 0.4, 0.3, 0, 1, 1.4),
                 kelawit((0.2, 0.17), -0.5, 0.28, 0, -1, 1.4), kelawit((0.15, 0.55), 2.6, 0.26, 0, 1, 1.4)]
        shape = shapely.union_all([head, body] + limbs)
        accents = [Point(0.205, 0.695).buffer(0.018)]
    elif motif == 1:  # two hornbills facing each other over a tree of curls
        bird = hornbill(0.25, 0.38, 0.38, -1)
        stem = _stroke(np.array([[0.0, 0.05], [0.0, 0.4]]), 0.03)
        curls = [kelawit((0.0, 0.12 + 0.11 * k), 0.4, 0.3, 0, 1, 1.4) for k in range(3)]
        shape = shapely.union_all([bird, stem] + curls)
        accents = [Point(0.25 - 0.41 * 0.38, 0.38 + 0.535 * 0.38).buffer(0.015)]
    elif motif == 2:  # a spirit mask: round eyes in spiral brows, curled cheeks, a nose bar, a fanged mouth
        shape = shapely.union_all([
            _ellipse(0.0, 0.5, 0.36, 0.44).difference(_ellipse(0.0, 0.5, 0.3, 0.38)),
            Point(0.15, 0.62).buffer(0.1).difference(Point(0.15, 0.62).buffer(0.055)),
            kelawit((0.04, 0.78), 0.2, 0.3, 0, -1, 1.4), kelawit((0.22, 0.4), -0.6, 0.25, 0, 1, 1.4),
            box(0.0, 0.42, 0.04, 0.66), box(0.0, 0.24, 0.2, 0.28),
            Polygon([(0.06, 0.28), (0.1, 0.28), (0.08, 0.19)]), Polygon([(0.14, 0.28), (0.18, 0.28), (0.16, 0.2)])])
        accents = [Point(0.15, 0.62).buffer(0.04)]
    else:  # a field of kelawit curls in mirrored pairs
        shape = shapely.union_all([kelawit((0.02 + 0.2 * (j % 2), 0.12 + 0.2 * j), 0.3, 0.34, 0, 1 if j % 2 else -1,
                                           1.5) for j in range(4)] + [box(0.0, 0.05, 0.03, 0.95)])
        accents = [Point(0.3, 0.5).buffer(0.04), Point(0.12, 0.85).buffer(0.035)]
    return shape, shapely.union_all(accents)


def bead_pattern(motif: int, cols: int, rows: int) -> np.ndarray:
    """(rows, cols) colour numbers (into BEADS) of a beadwork panel, its top row first: a border band of red and
    black with a black and white zigzag, and in the middle the *motif* (0 aso, 1 hornbill, 2 spirit mask, 3 curls)
    outlined in black, filled white, with red and blue eyes and green tips, on yellow; mirrored about its middle."""
    out = np.ones((rows, cols), int)  # yellow ground
    shape, accents = _motif_drawing(int(motif))
    _, z0, x1, z1 = shape.bounds  # fitted to fill the field (its right half)

    def fit(g):
        return affinity.translate(affinity.scale(g, 0.47 / x1, 0.9 / (z1 - z0), origin=(0, z0)), 0, 0.05 - z0)

    shape, accents = fit(shape), fit(accents)
    bw = max(2, int(round(0.08 * min(rows, cols))))  # the border band's width in beads
    half = (cols + 1) // 2
    j = np.arange(half)
    i = np.arange(rows)
    I, J = np.meshgrid(i, j, indexing="ij")
    inner_w, inner_h = max(cols - 2 * bw - 2, 1), max(rows - 2 * bw - 2, 1)
    x = np.abs((J + 0.5 - cols / 2) / inner_w)  # 0 in the middle, 0.5 at the inner edge
    z = 1.0 - (I + 0.5 - bw - 1) / inner_h
    cell = 1.0 / max(inner_w, inner_h)
    inside = shapely.contains_xy(shape, x, z)
    core = shapely.contains_xy(shape.buffer(-1.6 * cell), x, z)
    h = np.where(core, 2, np.where(inside, 0, 1))
    h = np.where(shapely.contains_xy(accents, x, z) & inside, 3, h)
    h = np.where(shapely.contains_xy(accents.buffer(-1.2 * cell), x, z) & inside, 4, h)
    tips = shapely.contains_xy(shape, x, z) & ~shapely.contains_xy(shape.buffer(-0.6 * cell), x, z) & (z < 0.2)
    h = np.where(tips, 5, h)
    # the border: red, a black line, a zigzag of black and white triangles
    di = np.minimum(I, rows - 1 - I)
    dj = np.minimum(J, cols - 1 - J)
    d = np.minimum(di, dj)
    zig = ((np.where(di < dj, J, I) + d) // max(1, bw // 2)) % 2
    band = np.where(d == 0, 3, np.where(d == bw, 0, np.where(zig == 0, 0, 2)))
    h = np.where(d <= bw, band, h)
    out[:, :half] = h
    out[:, cols - half:] = h[:, ::-1]
    return out


def _beads_at(m, colour, centres, r, depth, piece, upright=False):
    """Many beads at *centres* (N, 3) in one go, each a little round bead r round (a ring of eight points between a
    point in front and one behind; *upright*: their holes up and down, as strung on a fringe)."""
    if not len(centres):
        return
    a = np.linspace(0.0, 2 * math.pi, 8, endpoint=False) + math.pi / 8
    V = np.vstack([np.column_stack([r * np.cos(a), np.full(8, -0.5 * depth), r * np.sin(a)]),
                   [[0.0, -depth, 0.0], [0.0, 0.0, 0.0]]])
    i = np.arange(8)
    j = (i + 1) % 8
    F = np.vstack([np.column_stack([np.full(8, 8), i, j]), np.column_stack([np.full(8, 9), j, i])])
    F = F if _vol(V, F) > 0 else F[:, ::-1]
    if upright:
        V = np.column_stack([V[:, 0], V[:, 2], -V[:, 1] - 0.5 * depth])  # a turn about x: faces still out
    n = len(centres)
    VV = (V[None] + np.asarray(centres)[:, None]).reshape(-1, 3)
    FF = (F[None] + (len(V) * np.arange(n))[:, None, None]).reshape(-1, 3)
    m.add(colour, VV, FF, piece=piece)


def bead_grid(v) -> dict:
    """The bead grid of a beadwork panel: "pitch" (the beads' size and spacing: the Bead size slider's, unless the
    panel would need more than MAX_BEADS beads, when they grow to fit), "cols", "rows" and "binding" (the rattan
    edge's radius)."""
    W, H, bead = v["width"], v["height"], v["bead"]
    rb = max(0.003, 0.35 * max(bead, 0.004))
    iw, ih = W - 2 * rb, H - 2 * rb
    p = max(bead, math.sqrt(iw * ih / MAX_BEADS))
    return {"pitch": p, "cols": int(iw / p + 1e-9), "rows": int(ih / p + 1e-9), "binding": rb}


def _bead_field(m, colour, cells, x0, z0, p, y0, depth, piece):
    """The beads of one colour over the grid cells *cells* ((row up, column) pairs, cell (0, 0) with its corner at
    (x0, z0), p a side), as closed solids that cost few triangles: each patch of touching cells is one solid, a flat
    back at y0 through every grid point round its edge and on each cell a little four-sided dome rising *depth* in
    front of it, meeting its neighbours at the cell's edges (so they read as a field of round glass beads)."""
    if not len(cells):
        return
    cells = np.asarray(cells)
    cx, cz = x0 + (cells[:, 1] + 0.5) * p, z0 + (cells[:, 0] + 0.5) * p
    runs = []  # the cells joined into runs along each row first (fewer boxes to join)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    r_, c_ = cells[order, 0], cells[order, 1]
    start = np.r_[0, np.nonzero((np.diff(r_) != 0) | (np.diff(c_) != 1))[0] + 1]
    end = np.r_[start[1:], len(r_)]
    for a_, b_ in zip(start, end):
        runs.append(box(x0 + c_[a_] * p, z0 + r_[a_] * p, x0 + (c_[b_ - 1] + 1) * p, z0 + (r_[a_] + 1) * p))

    def snap(V):  # on the grid exactly, so the slab's edges meet the beads' edges
        return np.column_stack([x0 + np.round((V[:, 0] - x0) / p) * p, V[:, 1], z0 + np.round((V[:, 2] - z0) / p) * p])

    for poly in _polygons(shapely.union_all(runs), 0.0):
        pts, tri = ds._cap(shapely.segmentize(poly, 1.0001 * p))  # its back: flat, through every grid point round it
        V = snap(np.column_stack([pts[:, 0], np.full(len(pts), y0), pts[:, 1]]))
        F = tri[:, ::-1]  # facing back (+y)
        own = shapely.contains_xy(poly, cx, cz)
        k = int(own.sum())
        a = np.column_stack([x0 + cells[own, 1] * p, np.full(k, y0), z0 + cells[own, 0] * p])
        corners = [a, a + (p, 0.0, 0.0), a + (p, 0.0, p), a + (0.0, 0.0, p)]  # anticlockwise seen from the front
        crown = a + (0.5 * p, -depth, 0.5 * p)
        BV = np.stack([snap(q) for q in corners] + [crown], axis=1).reshape(-1, 3)
        idx = len(V) + 5 * np.arange(k)
        BF = np.vstack([np.column_stack([idx + q, idx + (q + 1) % 4, idx + 4]) for q in range(4)])
        m.add(colour, np.vstack([V, BV]), np.vstack([F, BF]), piece=piece)


# Ref: Orang Ulu (Kenyah, Kayan, Kelabit, Lun Bawang) beadwork: glass seed beads 4-10 mm netted in a grid making
# mirrored aso, hornbill, mask or kelawit motifs in black, yellow, white and red with blue and green, a border band
# round them, and a fringe of bead strings; a baby-carrier (ba') panel about 0.4-0.6 m across, wall pieces up to
# several metres (Beads journal, Munan 1995 "Dayak beaded baby carrier panels"; Borneo Cultures Museum beadwork).
def _bead_panel(m, v):
    """A beadwork panel: a cloth backing bound round with a rolled rattan edge and covered edge to edge in a grid of
    round glass beads at their real size (the Bead size slider's; only a very big panel gets bigger beads) making a
    mirrored motif in a border band; with a fringe, strings of beads hang under it, each ending in a red drop."""
    W, H, motif, fr = v["width"], v["height"], int(v["motif"]), v["fringe"]
    z0 = fr  # the panel's bottom (the fringe hangs below)
    # it hangs on a plain belian board standing a little off the wall, the way such panels are kept and shown
    so, mg = MOUNT, 0.0
    m.add(sw.BELIAN, *ds.block(-W / 2 - mg, -so, 0.0, W / 2 + mg, 0.0, z0 + H + mg), piece="mount")
    p_ = ds._Mesh()
    _bead_cloth(p_, v)
    _merge(m, p_, lambda V: V - (0.0, so, 0.0))


def _bead_cloth(m, v):
    """The beadwork itself, from y = 0 out (towards -y)."""
    W, H, motif, fr = v["width"], v["height"], int(v["motif"]), v["fringe"]
    z0 = fr
    bk = 0.006
    nx, nz = int(np.clip(round(W / 0.04), 1, 60)), int(np.clip(round(H / 0.04), 1, 45))
    for i in range(nx):  # the backing cloth a little behind the beads, in small pieces (so in the tile drawing a
        for j in range(nz):  # far-off piece never draws over the beads)
            m.add(sw.BELIAN, *ds.block(-W / 2 + i * W / nx, -0.6 * bk, z0 + j * H / nz, -W / 2 + (i + 1) * W / nx, 0.0,
                                       z0 + (j + 1) * H / nz), piece="backing")
    grid = bead_grid(v)
    p, cols, rows, rb = grid["pitch"], grid["cols"], grid["rows"], grid["binding"]
    pat = bead_pattern(motif, cols, rows)[::-1]  # its bottom row first
    gx0, gz0 = -cols * p / 2, z0 + H / 2 - rows * p / 2
    rr, cc = np.nonzero(np.ones_like(pat, bool))
    for k, (colour, name) in enumerate(zip(BEADS, BEAD_NAMES)):
        sel = pat[rr, cc] == k
        _bead_field(m, colour, np.column_stack([rr[sel], cc[sel]]), gx0, gz0, p, -bk - 0.001, 0.45 * p, name)
    for path in (((-W / 2 + rb, -bk - rb, z0 + rb), (W / 2 - rb, -bk - rb, z0 + rb)),
                 ((-W / 2 + rb, -bk - rb, z0 + H - rb), (W / 2 - rb, -bk - rb, z0 + H - rb)),
                 ((-W / 2 + rb, -bk - rb, z0 + rb), (-W / 2 + rb, -bk - rb, z0 + H - rb)),
                 ((W / 2 - rb, -bk - rb, z0 + rb), (W / 2 - rb, -bk - rb, z0 + H - rb))):
        m.add(RATTAN, *sweep(np.array(path), rb, 10), piece="binding")
    if fr < 0.005:
        return
    ns = int(np.clip(W / (3.0 * p), 2, 40))
    xs = (np.arange(ns) - (ns - 1) / 2) * (W - 4 * rb) / max(ns - 1, 1)
    rf = max(0.5 * p, 0.003)  # a fringe bead's radius
    drop = 3.0 * rf
    nbd = int(np.clip((fr - drop) / (2.6 * rf), 1, 10))
    beads, drops = [], []
    for x in xs:
        top, bot = z0 + 0.002, z0 - fr + drop
        m.add(sw.MOTIF_BLACK, *sweep(np.array([(x, -bk - rf, top), (x, -bk - rf, bot)]), 0.25 * rf, 6),
              piece="fringe")
        for k in range(nbd):
            beads.append((x, -bk - rf, bot + (k + 0.5) * (top - bot) / nbd))
        drops.append((x, -bk - rf, bot - drop / 2))
    _beads_at(m, sw.MOTIF_YELLOW, np.array(beads), 0.9 * rf, 1.6 * rf, "fringe beads", upright=True)
    V, F = sw.lathe([(0.0, 0.0), (0.6 * rf, 0.12 * drop), (1.1 * rf, 0.45 * drop), (0.8 * rf, 0.8 * drop),
                     (0.0, drop)], 8)
    for c in drops:
        m.add(sw.MOTIF_RED, V + (c[0], c[1], c[2] - drop / 2), F, piece="fringe drops")


# =========================================================================== the earth crocodile
def _croc_section(yc, b, h, n=18):
    """A ring round a mound's cross-section: a flat bottom on the ground and a rounded top b wide each side of yc,
    h tall, its foot flaring a little into the ground."""
    a = np.linspace(0.0, math.pi, n)
    y = yc + b * np.cos(a) * (1.0 + 0.18 * (1.0 - np.sin(a)) ** 2)
    z = h * np.sin(a) ** 0.85
    return y, z


# Ref: Lun Bawang ulung buayeh (earth crocodile effigies) of the Kerayan-Long Semadoh highlands: mounds of earth
# 20-30 ft long (the biggest, at Long Kerabangan, about 53 ft / 16 m), shaped as a crocodile with open jaws, a ridged
# back, splayed legs and a long tail, grassed over; made after a head-hunting raid and once marked with a pole
# (Ipoi Datan, Sarawak Museum Journal 2011; Borneo Post "Croc effigies to lure eco-tourists"; Fort Alice replica).
def _croc(m, v):
    """An earth crocodile: a long grassed mound, one smooth body from the tail's tip to the snout's, with a broad
    back, a row of humps down the spine and paired ones down the tail, the tail tapering and waving, grassy lumps
    along its flanks, patches of bare earth worn on its ridge and a low skirt where it spreads into the ground; four
    splayed legs with four toes each; a head with the upper jaw lifting open over a rounded lower jaw, both set with
    stone teeth, the mouth's bare earth, stone eyes under brow mounds and nostril bumps; tufts of grass all over;
    and with Pole, a ritual pole lashed with rattan by its head."""
    L, Wd, Hh, tail, pole = v["length"], v["width"], v["height"], v["tail"], v["pole"] >= 0.5
    f = ds._Mesh()
    # the body, one mound from the tail's tip (u 0) to the snout's tip (1): from u 0.84 the upper jaw's underside
    # lifts off the ground, so the head runs smoothly out of the body
    nu = 90
    u = np.linspace(0.0, 1.0, nu)
    bw = np.interp(u, [0, 0.12, 0.3, 0.42, 0.48, 0.6, 0.72, 0.8, 0.86, 0.93, 1.0],
                   [0.012, 0.04, 0.09, 0.14, 0.2, 0.24, 0.2, 0.155, 0.145, 0.11, 0.06]) * Wd
    top = np.interp(u, [0, 0.1, 0.3, 0.45, 0.6, 0.72, 0.8, 0.86, 0.93, 1.0],
                    [0.05, 0.18, 0.42, 0.7, 0.85, 0.78, 0.62, 0.54, 0.49, 0.42]) * Hh
    gape = lambda uu: 0.3 * Hh * np.clip((uu - 0.84) / 0.16, 0.0, 1.0) ** 1.1  # noqa: E731  (the jaw's underside)
    zb = gape(u)
    env = np.clip((0.46 - u) / 0.46, 0.0, 1.0) ** 0.9
    yc = tail * 0.3 * Wd * env * np.sin(2 * math.pi * (0.46 - u) / 0.34)
    xs = (u - 0.5) * L
    rings = []
    for x, y0, b, z_b, h in zip(xs, yc, bw, zb, top):
        y, z = _croc_section(y0, b, h - z_b, 22)
        rings.append(np.column_stack([np.full_like(y, x), y, z_b + z]))
    f.add(GRASS, *_loft(rings), piece="body")
    bh = top  # the mound's height along it
    xh = (0.86 - 0.5) * L  # the back of the head
    # a low wide grassed skirt where the mound spreads into the ground round it
    su = u[(u > 0.03) & (u < 0.84)]
    rings = []
    for uu in su:
        y, z = _croc_section(np.interp(uu, u, yc), 1.2 * np.interp(uu, u, bw) + 0.04 * Wd,
                             0.16 * np.interp(uu, u, bh), 22)
        rings.append(np.column_stack([np.full_like(y, (uu - 0.5) * L), y, z]))
    f.add(GRASS, *_loft(rings), piece="skirt")
    # the lower jaw: a rounded ridge low on the ground under the open upper jaw
    lu = np.linspace(0.8, 0.985, 16)
    rings = []
    for uu in lu:
        tt = (uu - 0.8) / 0.185
        y, z = _croc_section(0.0, (0.13 - 0.07 * tt ** 1.2) * Wd, (0.14 - 0.06 * tt) * Hh, 18)
        rings.append(np.column_stack([np.full_like(y, (uu - 0.5) * L), y, z]))
    f.add(GRASS, *_loft(rings), piece="lower jaw")
    jaw_b = lambda tt: (0.13 - 0.07 * tt ** 1.2) * Wd  # noqa: E731
    f.add(EARTH, *ds._moved(ds.block(0.0, -0.09 * Wd, 0.0, 0.13 * L, 0.09 * Wd, 0.03 * Hh), xh - 0.02 * L),
          piece="mouth")  # bare earth inside the mouth
    for sx in (-1, 1):  # stone teeth set along both jaws
        for k in range(7):
            tt = 0.12 + 0.12 * k
            uu = 0.84 + 0.16 * tt
            x = (uu - 0.5) * L
            b = jaw_b(tt) * 0.84
            up = float(gape(uu))
            low = (0.14 - 0.06 * tt) * Hh
            r = 0.022 * Wd * (1.0 - 0.3 * tt)
            f.add(sw.GRANITE, *sweep([(x, sx * b, up + 0.03 * Hh), (x, sx * b, max(up - 0.11 * Hh, low + 0.01))],
                                     [r, 0.15 * r], 8), piece="teeth")
            f.add(sw.GRANITE, *sweep([(x - 0.012 * L, sx * 0.9 * b, low - 0.02 * Hh),
                                      (x - 0.012 * L, sx * 0.9 * b, min(low + 0.09 * Hh, up - 0.01))],
                                     [0.85 * r, 0.15 * r], 8), piece="teeth")
        # brow mounds with a round stone eye set in each, and nostril bumps at the snout's tip
        f.add(GRASS, *ds._ellipsoid(xh - 0.02 * L, sx * 0.07 * Wd, 0.5 * Hh, 0.025 * L, 0.045 * Wd, 0.2 * Hh, 14, 8),
              piece="brows")
        f.add(sw.GRANITE, *ds._ellipsoid(xh - 0.012 * L, sx * 0.108 * Wd, 0.58 * Hh, 0.009 * L, 0.018 * Wd,
                                         0.07 * Hh, 12, 7), piece="eyes")
        f.add(GRASS, *ds._ellipsoid(0.485 * L, sx * 0.022 * Wd, np.interp(0.985, u, bh), 0.007 * L, 0.016 * Wd,
                                    0.05 * Hh, 10, 6), piece="nostrils")
    # grassy lumps along both flanks, and patches of bare earth worn on the ridge of the back
    rng0 = _seed(L, Wd, Hh, tail, 7)
    nl = int(np.clip(L / 0.6, 12, 28))
    for k in range(nl):
        uu = 0.1 + 0.7 * (k + rng0.uniform(0.2, 0.8)) / nl
        sx = 1 if k % 2 else -1
        a = rng0.uniform(0.18, 0.32) * math.pi
        b, h, y0 = np.interp(uu, u, bw), np.interp(uu, u, bh), np.interp(uu, u, yc)
        rr = rng0.uniform(0.7, 1.2)
        f.add(GRASS, *ds._ellipsoid((uu - 0.5) * L, y0 + sx * b * math.cos(a), h * math.sin(a) ** 0.85,
                                    0.03 * L * rr, 0.07 * Wd * rr, 0.12 * Hh * rr, 10, 6),
              piece="lumps")
    nb = int(np.clip(L / 2.5, 4, 8))
    for k in range(nb):
        uu = 0.3 + 0.5 * (k + 0.5) / nb + rng0.uniform(-0.02, 0.02)
        h, y0 = np.interp(uu, u, bh), np.interp(uu, u, yc)
        f.add(EARTH, *ds._ellipsoid((uu - 0.5) * L, y0 + rng0.uniform(-0.03, 0.03) * Wd, h - 0.012 * Hh,
                                    rng0.uniform(0.02, 0.035) * L, rng0.uniform(0.05, 0.08) * Wd, 0.04 * Hh, 12, 5),
              piece="bare earth")
    # humps down the spine and in pairs down the tail
    nh = int(np.clip(L / 1.2, 6, 14))
    for k in range(nh):
        uu = 0.44 + 0.38 * k / (nh - 1)
        x, y, h = (uu - 0.5) * L, np.interp(uu, u, yc), np.interp(uu, u, bh)
        f.add(GRASS, *ds._ellipsoid(x, y, h, 0.022 * L, 0.06 * Wd, 0.14 * Hh, 12, 7), piece="back humps")
    nt = int(np.clip(L / 1.0, 6, 16))
    for k in range(nt):
        uu = 0.06 + 0.36 * k / (nt - 1)
        x, y, h, b = (uu - 0.5) * L, np.interp(uu, u, yc), np.interp(uu, u, bh), np.interp(uu, u, bw)
        for sx in (-1, 1):
            f.add(GRASS, *ds._ellipsoid(x, y + sx * 0.35 * b, 0.92 * h, 0.014 * L, 0.03 * Wd, 0.1 * Hh, 10, 6),
                  piece="tail ridges")
    # legs: splayed out from the hips and shoulders, bent at the elbow, flat feet with four toes each
    for ul, fwd in ((0.68, 1.0), (0.47, -1.0)):
        x = (ul - 0.5) * L
        for sx in (-1, 1):
            b = np.interp(ul, u, bw)
            r0 = 0.06 * Wd
            path = _spline([(x, sx * 0.6 * b, 0.4 * Hh), (x + fwd * 0.02 * L, sx * (b + 0.1 * Wd), 0.42 * Hh),
                            (x + fwd * 0.045 * L, sx * 0.38 * Wd, 0.05 * Wd)], 16)
            path[:, 2] = np.maximum(path[:, 2], np.linspace(r0, 0.04 * Wd, 16))
            f.add(GRASS, *sweep(path, np.linspace(r0, 0.045 * Wd, 16), 14), piece="legs")
            foot = path[-1]
            for j in range(4):
                a = math.radians(-50 + 33 * j) * fwd
                d = np.array([math.sin(a) * 1.0, sx * math.cos(a), 0.0])
                tp = foot + d * 0.12 * Wd
                tp[1] = sx * 0.5 * Wd if j in (1, 2) else tp[1]
                toe = _spline([foot + d * 0.02 * Wd, tp], 6) * (1, 1, 0) + (0, 0, 0.02 * Wd)  # lying on the ground
                f.add(EARTH, *sweep(toe, np.linspace(0.02 * Wd, 0.007 * Wd, 6), 8), piece="toes")
    # grass tufts all over the mound
    rng = _seed(L, Wd, Hh, tail)
    nt = int(np.clip(L * Wd * 14, 360, 520))
    for k in range(nt):
        uu = rng.uniform(0.04, 0.84)
        a = rng.uniform(0.2, 0.8) * math.pi
        b, h, y0 = np.interp(uu, u, bw), np.interp(uu, u, bh), np.interp(uu, u, yc)
        y, z = y0 + b * math.cos(a), h * math.sin(a) ** 0.85
        c = np.array([(uu - 0.5) * L, y, max(z - 0.01, 0.0)])
        rt = rng.uniform(0.025, 0.05) * (0.5 + 0.5 * Wd / 2.5)
        ht = rng.uniform(0.05, 0.1) * (0.5 + 0.5 * Hh / 0.6)
        sp = np.linspace(0.0, 2 * math.pi, 10, endpoint=False) + rng.uniform(0, 1)
        rr = np.where(np.arange(10) % 2 == 0, rt, 0.4 * rt)
        ring = np.column_stack([c[0] + rr * np.cos(sp), c[1] + rr * np.sin(sp), np.full(10, c[2])])
        apex = c + (rng.uniform(-0.3, 0.3) * rt, rng.uniform(-0.3, 0.3) * rt, ht)
        V = np.vstack([ring, [apex], [c]])
        i = np.arange(10)
        j = (i + 1) % 10
        F = np.vstack([np.column_stack([i, j, np.full(10, 10)]), np.column_stack([j, i, np.full(10, 11)])])
        f.add(ds.LEAF_LIGHT, V, F if _vol(V, F) > 0 else F[:, ::-1], piece="grass")
    # fit to exactly the given sizes
    allv = np.vstack([np.vstack(vs) for vs, _ in f.groups.values()])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    sx_, sy_, sz_ = L / (hi[0] - lo[0]), Wd / (hi[1] - lo[1]), Hh / hi[2]
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    g = ds._Mesh()
    _merge(g, f, lambda V: np.column_stack([(V[:, 0] - cx) * sx_, (V[:, 1] - cy) * sy_, V[:, 2] * sz_]))
    if pole:
        x, y = 0.3 * L, 0.32 * Wd
        hp = 2.6
        prof = [(0.0, 0.0), (0.075, 0.0), (0.06, hp - 0.25), (0.08, hp - 0.2), (0.08, hp - 0.12), (0.04, hp - 0.08),
                (0.05, hp - 0.04), (0.0, hp)]
        g.add(sw.BELIAN, *ds._moved(sw.lathe(prof, 16), x, y), piece="pole")
        for zb in (0.4, 1.2, hp - 0.35):  # rattan lashing wound round it
            a = np.linspace(0.0, 2 * math.pi * 4, 64)
            rr = 0.073 - 0.012 * zb / hp
            P = np.column_stack([x + rr * np.cos(a), y + rr * np.sin(a), zb + 0.012 * a / (2 * math.pi)])
            g.add(RATTAN, *sweep(P, 0.007, 6), piece="lashing")
        g.add(sw.BELIAN, *ds._moved(ds.block(-0.025, -0.32, -0.025, 0.025, 0.32, 0.025), x, y, hp - 0.5),
              piece="pole")  # a cross-bar
    _merge(m, g, _head_to_front)


def _head_to_front(V):
    """Points turned a quarter turn so what pointed along +x points to the front (-y)."""
    return np.column_stack([V[:, 1], -V[:, 0], V[:, 2]])


# =========================================================================== the jalur troughs
def _segment(R, cut, n=25, zb=0.0):
    """(y, z) points round the bottom of a log R in radius lying with its bottom at zb, cut flat at cut * R above its
    middle: from the left end of the cut round under to the right end."""
    a_r = math.acos(-cut)
    a = np.linspace(-a_r, a_r, n)
    return np.column_stack([R * np.sin(a), zb + R - R * np.cos(a)])


def _half_ring(r_out, r_in, n=12):
    """The lower half of a ring (a split bamboo seen end on), drawn in (s, t) with t up."""
    a = np.linspace(math.pi, 2 * math.pi, n)
    outer = np.column_stack([r_out * np.cos(a), r_out * np.sin(a)])
    inner = np.column_stack([r_in * np.cos(a[::-1]), r_in * np.sin(a[::-1])])
    return Polygon(np.vstack([outer, inner]))


def _along(poly, p0, p1):
    """(V, F): *poly* (drawn across a line, t up) swept along the straight line p0 -> p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    d /= length
    es = np.cross((0.0, 0.0, 1.0), d)
    es = es / np.linalg.norm(es) if np.linalg.norm(es) > 1e-9 else np.array([0.0, 1.0, 0.0])
    et = np.cross(d, es)
    V, F = ds.extrude(poly, es, et, 0.0, length)
    return V + p0, F


# Ref: Melanau sago making at Kampung Tellian and Tabo, Mukah: the rasped pith is trodden and washed, and the milky
# water runs down a split-bamboo gutter into the jalur, long hollowed belian logs (2-7 m) set on short blocks in a
# chain, where the starch settles and the water is let off (JKKN cultural gateway; Borneo Post "Hut, traditional
# sago-making demo").
def _jalur(m, v):
    """Jalur starch troughs: hollowed belian logs with rounded, rising ends lying in a chain (from the back to the
    front) on pairs of log blocks, wedged on them, a layer of settled white sago starch in each under a little water;
    a split-bamboo gutter with node rings comes down on two crossed-stick stands, lashed with rattan, into the first,
    and short bamboo spouts bound on with rattan lead from each trough into the next. The logs are adze-hewn into
    long shallow facets, with strips of bark left on their lower sides and their ends roughly shaped. The whole is
    centred on its origin."""
    out = m
    m = ds._Mesh()
    L, W, n, wall = v["length"], v["width"], int(v["count"]), v["wall"]
    R = W / 2
    cut = 0.3
    rb = 0.09  # the blocks' radius
    zb = 2 * rb - 0.02  # the troughs' bottom, seated in the blocks
    gap = 0.4
    total = n * L + (n - 1) * gap
    rim = zb + R * (1 + cut)
    ri = R - wall
    a_i = math.acos(-cut * R / ri)
    le = min(0.35 * W + 0.1, 0.2 * L)  # the rounded ends
    no = 33
    outer = _segment(R, cut, no, zb)
    ai = np.linspace(a_i, -a_i, 25)
    inner = np.column_stack([ri * np.sin(ai), zb + R - ri * np.cos(ai)])
    u_wall = Polygon(np.vstack([outer, inner]))
    zs = zb + wall + 0.22 * (R + cut * R - wall)  # the starch's top
    zw = zs + 0.25 * (rim - zs)  # the water's
    rng = _seed(L, W, n, wall)
    key_of = {(round(float(y), 6), round(float(z), 6)): i for i, (y, z) in enumerate(outer)}
    centre = np.array([0.0, zb + R])
    for k in range(n):
        x0 = -total / 2 + k * (L + gap)
        xa, xb = x0 + le, x0 + L - le
        nc = int(np.clip((xb - xa) / 0.25, 6, 16))
        cuts = np.linspace(xa, xb, nc + 1)
        # the adze's marks: the outside hewn into long shallow facets, a little deeper here and there (not at the
        # rim, nor where the middle meets the ends)
        J = rng.uniform(0.0, 1.0, (nc + 1, no)) * min(0.012, 0.25 * wall)
        J[:, [0, -1]] = 0.0
        J[[0, -1]] = 0.0
        for c, (c0, c1) in enumerate(zip(cuts[:-1], cuts[1:])):  # the hollowed middle, in lengths
            V, F = ds.side_profile(u_wall, c0, c1)
            V = V.copy()
            for i_v, (x, y, z) in enumerate(V):
                i_o = key_of.get((round(float(y), 6), round(float(z), 6)))
                if i_o is not None:
                    d = np.array([y, z]) - centre
                    V[i_v, 1:] -= d / np.linalg.norm(d) * J[c if abs(x - c0) < 1e-9 else c + 1, i_o]
            m.add(sw.BELIAN, V, F, piece="troughs")
        for c0 in cuts[1:-1:3]:  # strips of bark the adze left on the logs' lower sides
            for sy in (-1, 1):
                a0 = rng.uniform(0.25, 0.45) * math.pi
                a = np.linspace(a0, a0 + rng.uniform(0.12, 0.2) * math.pi, 8)
                ring = [(sy * r_ * np.sin(a_), zb + R - r_ * np.cos(a_))
                        for r_, aa in ((R + 0.006, a), (R - 0.006, a[::-1])) for a_ in aa]
                x1 = c0 + rng.uniform(0.3, 0.6) * (xb - xa) / nc * 3
                m.add(sw.BARK, *ds.side_profile(Polygon(ring), c0, min(x1, xb - 0.02)), piece="bark")
        for sgn in (-1, 1):  # the rounded ends: narrowing and rising to a blunt, roughly hewn tip
            rings = []
            for t in np.linspace(0.0, 1.0, 9):
                sy = math.sqrt(max(1.0 - t ** 2, 0.0)) * 0.94 + 0.06
                sz = 1.0 - 0.55 * t ** 2
                x = (xa if sgn < 0 else xb) + sgn * t * le
                jj = 1.0 - (rng.uniform(0.0, 0.05, no) * t if t > 0 else 0.0)
                ring = np.column_stack([np.full(no, x), outer[:, 0] * sy * jj, rim - (rim - outer[:, 1]) * sz * jj])
                rings.append(ring)
            if sgn < 0:
                rings = rings[::-1]
            m.add(sw.BELIAN, *_loft(rings), piece="troughs")
        # settled starch and water in the hollow
        for z_lo, z_hi, colour, piece in ((zb + wall + 0.002, zs, STARCH, "sago starch"),
                                          (zs, zw, ds.GLASS, "water")):
            a = np.linspace(-math.pi, math.pi, 41)
            disc = Polygon(np.column_stack([(ri - 0.003) * np.sin(a), zb + R - (ri - 0.003) * np.cos(a)]))
            slab = disc.intersection(box(-R, z_lo, R, z_hi))
            if not slab.is_empty and slab.area > 1e-6:
                m.add(colour, *ds.side_profile(slab, xa + 0.01, xb - 0.01), piece=piece)
        for xc in (x0 + 0.2 * L, x0 + 0.8 * L):  # two log blocks under each, the trough wedged on them
            m.add(sw.BELIAN, *sweep(np.array([(xc, -0.62 * W, rb), (xc, 0.62 * W, rb)]), rb, 16), piece="blocks")
            for sy in (-1, 1):
                hy = math.sqrt(max(R ** 2 - (R - 0.1) ** 2, 1e-6))  # the trough's half width 10 cm up
                tri = Polygon([(sy * 0.45 * R, 2 * rb - 0.012), (sy * (R + 0.09), 2 * rb - 0.012),
                               (sy * (hy + 0.004), zb + 0.1)])
                m.add(sw.TIMBER_LIGHT, *ds.side_profile(tri, xc - 0.045, xc + 0.045), piece="wedges")
        if k + 1 < n:  # a spout into the next trough
            p0 = (x0 + L - 0.4 * le, 0.0, rim - 0.03)
            p1 = (x0 + L + gap + 0.4 * le, 0.0, rim - 0.06)
            m.add(sw.BAMBOO, *_along(_half_ring(0.035, 0.028), p0, p1), piece="bamboo gutter")
            a = np.linspace(0.0, 2 * math.pi * 4, 64)  # bound to the trough's end with a coil of rattan
            xm = x0 + L - 0.25 * le
            zm = rim - 0.03 - 0.03 * (xm - p0[0]) / (p1[0] - p0[0])
            P = np.column_stack([xm - 0.03 + 0.06 * a / a[-1], 0.041 * np.cos(a), zm + 0.041 * np.sin(a)])
            m.add(RATTAN, *sweep(P, 0.005, 6), piece="spout lashing")
    # the feeding gutter: split bamboo down from the treading platform into the first trough
    xf = -total / 2
    p0 = np.array([xf - 1.9, 0.0, rim + 0.65])
    p1 = np.array([xf + 0.45 * le + 0.25, 0.0, rim + 0.05])
    rbm = 0.055
    m.add(sw.BAMBOO, *_along(_half_ring(rbm, rbm - 0.008), p0, p1), piece="bamboo gutter")
    glen = float(np.linalg.norm(p1 - p0))
    for s_ in np.arange(0.25, glen - 0.1, 0.38):  # its node rings
        a = p0 + (p1 - p0) * s_ / glen
        b = p0 + (p1 - p0) * (s_ + 0.016) / glen
        m.add(sw.BAMBOO, *_along(_half_ring(rbm + 0.004, rbm - 0.008), a, b), piece="bamboo nodes")
    for s_ in (0.2, 0.62):  # two crossed-stick stands, the gutter lashed into each fork
        c = p0 + (p1 - p0) * s_
        zc = c[2] - rbm
        for sy in (-1, 1):  # each leg's foot resting on the ground
            V, F = sweep(np.array([(c[0], sy * 0.28, 0.02), (c[0], -sy * 0.09, zc + 0.12)]), 0.02, 10)
            m.add(sw.BAMBOO, V - (0.0, 0.0, V[:, 2].min()), F, piece="gutter stands")
        a = np.linspace(0.0, 2 * math.pi * 3.5, 60)
        P = np.column_stack([c[0] - 0.04 + 0.08 * a / a[-1], 0.075 * np.cos(a), zc + 0.02 + 0.075 * np.sin(a)])
        m.add(RATTAN, *sweep(P, 0.006, 6), piece="lashing")
    allv = np.vstack([np.vstack(vs) for vs, _ in m.groups.values()])
    mid = (allv.min(axis=0) + allv.max(axis=0)) / 2
    # the chain runs from the gutter at the back towards the front, the whole centred on the origin
    _merge(out, m, lambda V: _head_to_front(V - (mid[0], mid[1], 0.0)))


# =========================================================================== the jerunei pole
def _shingle_roof(m, half0, z0, z1, rows, colour, piece, rng, thick=0.012):
    """A four-sided pyramid roof from *half0* (half its width) at z0 to its apex at z1, laid with overlapping wooden
    shingles of slightly varied lengths (each its own piece), row on row."""
    H = z1 - z0
    for side in range(4):
        ang = side * math.pi / 2
        out = np.array([math.sin(ang), -math.cos(ang), 0.0])  # this face looks out along out
        across = np.array([math.cos(ang), math.sin(ang), 0.0])
        for j in range(rows):
            t0 = 0.9 * j / rows
            t1 = min(0.97, t0 + 1.5 * 0.9 / rows)
            half = half0 * (1 - t0)
            ns = max(2, int(round(2 * half / (0.09 + 0.04 * half0))))
            w = 2 * half / ns
            lift = (rows - j) * 0.6 * thick
            for i in range(ns):
                a = -half + (i + 0.5) * w
                ln = (t1 - t0) * (1.0 + 0.08 * (rng.random() - 0.5))
                p0 = out * half0 * (1 - t0) + across * a + np.array([0, 0, z0 + H * t0])
                p1 = out * half0 * (1 - t0 - ln) + across * a * (1 - ln / max(1 - t0, 1e-6)) + \
                    np.array([0, 0, z0 + H * (t0 + ln)])
                nrm = np.cross(p1 - p0, across)
                nrm = nrm / np.linalg.norm(nrm)
                if nrm[2] < 0:
                    nrm = -nrm
                m.add(colour, *ds._beam(p0 + nrm * lift, p1 + nrm * lift, 0.94 * w, thick), piece=piece)


# Ref: the Melanau jerunei (likou burial pole) of Kampung Tellian, Mukah: a single belian trunk up to about 15 m
# tall, carved with spirit and naga figures or left plain (then a kelirieng), with a chamber near the top behind a
# carved door for the jar of an aristocrat's bones; the Kpg Ud pole is in the new Sarawak Museum (Wikipedia
# "Jerunei"; dayakdaily "Lamin dana"; Sarawak Museum "Perspectives on carving traditions").
def _jerunei(m, v):
    """A jerunei: a tall round belian pole, its base a little flared, ringed by raised bands with carved relief
    between them wrapped all round (spiral scrolls, a naga with legs and scales, rows of teeth), a projecting ledge
    on brackets under a chamber near its top closed by a carved door in a pegged frame, a solid crown, and on its
    summit a little shingled roof on four posts with a knob on top."""
    H, d, nb, ch = v["height"], v["diameter"], int(v["bands"]), v["chamber"]
    R = d / 2
    cap_h = float(np.clip(0.09 * H, 0.6, 1.3))
    zt = H - cap_h  # the pole's top
    zc1 = zt - 0.3 - 0.1 * R
    zc0 = zc1 - ch
    rad = lambda z: R * (1.0 - 0.08 * z / H)  # noqa: E731  (a slight taper)
    prof = [(0.0, 0.0), (R, 0.0), (rad(0.3) + 0.0, 0.3)] + [(rad(z), z) for z in np.linspace(0.6, zc0, 6)] + \
        [(0.0, zc0)]
    m.add(sw.BELIAN, *sw.lathe(prof, 32), piece="pole")
    rc = rad(zc0)
    opening = math.radians(70)
    a = np.linspace(-math.pi / 2 + opening / 2, 1.5 * math.pi - opening / 2, 40)  # round the back
    wall = Polygon(np.vstack([np.column_stack([rc * np.cos(a), rc * np.sin(a)]),
                              np.column_stack([0.62 * rc * np.cos(a[::-1]), 0.62 * rc * np.sin(a[::-1])])]))
    m.add(sw.BELIAN, *ds.prism(wall, zc0, zc1), piece="pole")
    m.add(sw.BELIAN, *sw.lathe([(0.0, zc1), (rad(zc1), zc1), (rad(zt), zt - 0.05), (0.9 * rad(zt), zt), (0.0, zt)],
                               32), piece="pole")
    # the door in its frame
    hw = rc * math.sin(opening / 2) + 0.03
    yf = -rc * math.cos(opening / 2)
    yd0, yd1 = -rc - 0.06, yf + 0.01
    m.add(sw.BELIAN, *ds.block(-hw + 0.035, yd0, zc0, hw - 0.035, yd1, zc1), piece="chamber door")
    # the door's carving: a pair of spirals over a curled naga outline, a raised rim round it
    dw, dh = 2 * hw - 0.07, ch
    sp = []
    for sx in (-1, 1):
        sp.append(kelawit((sx * 0.05 * dw, zc0 + 0.55 * dh), math.pi / 2 + sx * 0.4, 0.45 * dw, 0, -sx, 1.3))
        sp.append(kelawit((sx * 0.05 * dw, zc0 + 0.28 * dh), math.pi / 2 - sx * 1.2, 0.35 * dw, 0, sx, 1.3))
    sp.append(box(-0.04 * dw, zc0 + 0.12 * dh, 0.04 * dw, zc0 + 0.88 * dh))
    motif = shapely.union_all(sp).intersection(box(-dw / 2 + 0.03, zc0 + 0.06, dw / 2 - 0.03, zc1 - 0.06))
    rimg = box(-dw / 2 + 0.01, zc0 + 0.02, dw / 2 - 0.01, zc1 - 0.02)
    _put(m, sw.BELIAN, rimg.difference(rimg.buffer(-0.025)), yd0 - 0.015, yd0 + 0.002, "carving")
    _put(m, sw.BELIAN, motif, yd0 - 0.02, yd0 + 0.002, "carving")
    ft = 0.07
    for sx in (-1, 1):  # jambs
        m.add(sw.BELIAN, *ds.block(sx * hw - ft / 2, yd0 + 0.01, zc0 - 0.04, sx * hw + ft / 2, yf + 0.06, zc1 + 0.04),
              piece="door frame")
    for z in (zc0 - 0.08, zc1):  # sill and lintel
        m.add(sw.BELIAN, *ds.block(-hw - 0.08, yd0 + 0.01, z, hw + 0.08, yf + 0.06, z + 0.08), piece="door frame")
    for sx in (-1, 1):  # pegs pinning the door into its frame
        for z in (zc0 + 0.15 * ch, zc1 - 0.15 * ch):
            _peg(m, sw.BELIAN, sx * hw, z, yd0 + 0.01, 0.016, 0.03)
    # the ledge under the chamber, on two brackets
    lz = zc0 - 0.12
    m.add(sw.BELIAN, *ds.block(-hw - 0.2, -rc - 0.45 - 0.2 * R, lz - 0.07, hw + 0.2, -0.3 * rc, lz), piece="ledge")
    for sx in (-1, 1):
        m.add(sw.BELIAN, *ds._beam((sx * (hw - 0.05), -0.9 * rc, lz - 0.6), (sx * (hw - 0.05), -rc - 0.35, lz - 0.07),
                                   0.06), piece="ledge")
        _peg(m, sw.BELIAN, sx * (hw - 0.05), lz - 0.035, -rc - 0.45 - 0.2 * R, 0.014, 0.025)
    # raised bands, and relief wrapped round the pole between them
    z_lo, z_hi = 0.8, lz - 0.7
    span = max(z_hi - z_lo, 0.5)
    hb = min(0.14, span / (3 * nb + 1))
    gap = (span - nb * hb) / nb
    for k in range(nb):
        zb = z_lo + k * (hb + gap)
        r0 = rad(zb)
        m.add(sw.BELIAN, *sw.lathe([(0.97 * r0, zb), (r0 + 0.03, zb + 0.2 * hb), (r0 + 0.035, zb + 0.5 * hb),
                                    (r0 + 0.03, zb + 0.8 * hb), (0.97 * r0, zb + hb)], 32), piece="bands")
        z0, z1 = zb + hb + 0.03, zb + hb + gap - 0.03
        if z1 - z0 < 0.08:
            continue
        r = rad(0.5 * (z0 + z1)) - 0.004
        C = 2 * math.pi * r
        geom = _pole_relief(k, C, z0, z1)
        _wrapped(m, sw.BELIAN, geom, r, 0.0, 0.022 + 0.01 * d, "carving")
    # the cap: four posts on the pole top, a shingled roof and a knob
    ph = 0.38 * cap_h
    pr = 0.58 * R
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.add(sw.BELIAN, *ds._moved(sw.lathe([(0.0, 0.0), (0.05, 0.0), (0.04, ph), (0.0, ph)], 12),
                                        sx * pr, sy * pr, zt - 0.02), piece="cap posts")
    zr0 = zt + ph
    m.add(sw.BELIAN, *ds.block(-pr - 0.06, -pr - 0.06, zr0 - 0.06, pr + 0.06, pr + 0.06, zr0), piece="cap posts")
    zk = H - 0.16 * cap_h  # the knob's foot
    half0 = 1.35 * R + 0.15
    V, F = ds._turned(ds.frustum(half0 * 0.97 * math.sqrt(2), 0.04, zr0, zk + 0.02, 4), math.pi / 4)
    m.add(sw.BELIAN, V, F, piece="roof boards")
    _shingle_roof(m, half0, zr0 + 0.01, zk + 0.01, 4, sw.BELIAN, "cap roof", _seed(H, d, nb, ch))
    m.add(sw.BELIAN, *sw.lathe([(0.0, zk), (0.07, zk), (0.09, zk + 0.04 * cap_h), (0.06, zk + 0.09 * cap_h),
                                (0.035, zk + 0.13 * cap_h), (0.0, H)], 16), piece="finial")


def _pole_relief(k: int, C: float, z0: float, z1: float):
    """The relief of a jerunei's k-th carved band, drawn flat (s round the pole, z up) for a band C round: running
    spiral pairs, a naga with legs and scales, or rows of teeth, by turns."""
    h = z1 - z0
    kind = k % 3
    if kind == 0:  # running spirals, back to back
        n = max(3, int(round(C / (1.1 * h))))
        rp = C / n
        parts = []
        for i in range(n):
            s0 = -C / 2 + i * rp
            parts.append(kelawit((s0 + 0.05 * rp, z0 + 0.5 * h), 0.6, 0.62 * min(rp, h) / 0.45, 0, 1, 1.2))
            parts.append(affinity.rotate(parts[-1], 180, origin=(s0 + rp / 2, z0 + h / 2)))  # its partner
        stem = box(-C / 2, z0 + 0.46 * h, C / 2, z0 + 0.54 * h)
        return shapely.union_all(parts + [stem]).intersection(box(-C / 2 - 1, z0, C / 2 + 1, z1))
    if kind == 1:  # a naga running round the pole: a long wavy body with legs, scales cut along it, a curled head
        xs = np.linspace(-C / 2, C / 2 - 0.12 * C, 80)
        line = np.column_stack([xs, z0 + 0.5 * h + 0.18 * h * np.sin(4 * math.pi * (xs + C / 2) / C)])
        half = np.linspace(0.05, 0.16, 80) * h
        body = _stroke(line, half)
        legs = []
        for i in (18, 34, 52, 66):
            p = line[i]
            for sz in (-1, 1):
                leg = _curve(p[0], p[1], sz * 1.2, 0.3 * h, -sz * 2.2, 1.5)
                legs.append(_stroke(leg, np.linspace(0.04, 0.015, len(leg)) * h))
        head = aso_head(line[-1][0] + 0.12 * h, line[-1][1], 0.5 * h, 1)
        scales = shapely.union_all([Point(p).buffer(0.035 * h, 6) for p in line[6:70:4]])
        g = shapely.union_all([body] + legs + [head]).difference(scales)
        return g.intersection(box(-C, z0, C, z1))
    nt = max(6, int(C / (0.5 * h)))  # teeth (tumpal) up and down
    parts = []
    for i in range(nt):
        a, b = -C / 2 + i * C / nt, -C / 2 + (i + 1) * C / nt
        parts.append(Polygon([(a, z0), (b, z0), ((a + b) / 2, z0 + 0.48 * h)]))
        parts.append(Polygon([(a + C / nt / 2, z1), (b + C / nt / 2, z1), (b, z1 - 0.48 * h)]))
    g = shapely.union_all(parts)
    return g.difference(g.buffer(-0.012))


# =========================================================================== the pieces
DESIGNS = (
    ds.Design("kenyah_relief_tree_panel", KIND, "Tree-of-life panel", "facade",
              "Kenyah and Kayan tree-of-life panel (kalong kayu aren): a framed plank cut right through, leaving a "
              "tree with curling branches, kelawit tendrils and two hornbills, for a chief's room front or over a door",
              (_P("width", "Width", 1.8, 0.8, 3.0, 0.05), _P("height", "Height", 1.2, 0.5, 2.0, 0.05),
               _P("thick", "Thickness", 0.05, 0.02, 0.1, 0.005, decimals=3),
               _P("density", "Hole density", 0.5, 0.2, 0.8, 0.05, ""))),
    ds.Design("ou_gable_crossed_horns", KIND, "Crossed gable horns", "facade",
              "Orang Ulu gable horns: two carved bargeboards that cross at the ridge and sweep up as horns ending in "
              "kelawit spirals, pegged along the roof's edges; set the roof pitch to fit any gable",
              (_P("width", "Gable width", 8.0, 3.0, 16.0), _P("pitch", "Roof pitch", 40, 25, 60, 1, "°", 0),
               _P("horn", "Horn length", 1.0, 0.3, 2.0, 0.05), _P("board", "Board depth", 0.35, 0.2, 0.6, 0.01),
               _P("turns", "Spiral turns", 1.5, 0.0, 3.0, 0.25, ""))),
    ds.Design("ou_openwork_balustrade", KIND, "Openwork balustrade", "facade",
              "Orang Ulu verandah balustrade: posts with carved knobs, a handrail and a bottom rail, and between the "
              "posts boards cut through with kelawit scrolls and aso heads; it runs the length you give",
              (_P("width", "Run length", 3.0, 1.0, 40.0), _P("height", "Height", 0.9, 0.6, 1.2, 0.05),
               _P("panel", "Panel length", 1.0, 0.5, 1.5, 0.05), _P("rail", "Rail thickness", 0.08, 0.05, 0.15, 0.01))),
    ds.Design("ou_openwork_vent_panel", KIND, "Openwork vent", "wall",
              "Kenyah and Kayan openwork vent (transom): a long low board cut through with a spread-winged hornbill "
              "and mirrored kelawit scrolls, pushed into the wall over a door or along the top of a room",
              (_P("width", "Length", 2.0, 0.8, 4.0, 0.05), _P("height", "Height", 0.4, 0.2, 0.8, 0.05),
               _P("depth", "Push in", 0.12, 0.1, 0.3, 0.01), _P("density", "Hole density", 0.5, 0.2, 0.8, 0.05, ""),
               _P("thick", "Thickness", 0.04, 0.02, 0.08, 0.005, decimals=3))),
    ds.Design("ou_aso_guardian_post", KIND, "Aso guardian post", "ground",
              "Kenyah and Kayan guardian post: a carved post with a rearing aso (dragon-dog) on top, its snout, "
              "fangs, crests and tail curling, set by the ladder or the village landing to keep harm away",
              (_P("height", "Height", 2.2, 1.0, 4.0), _P("diameter", "Shaft diameter", 0.3, 0.2, 0.5, 0.01),
               _P("share", "Figure share", 0.5, 0.3, 0.8, 0.05, ""), _P("curl", "Curl", 0.6, 0.0, 1.0, 0.05, ""))),
    ds.Design("ou_kelawit_scroll_frieze", KIND, "Kelawit frieze", "facade",
              "Orang Ulu kelawit frieze: a band of curly fern-sprout tendrils on a wavy stem, drawn Kenyah (0), "
              "Kayan (1) or Berawan (2); carved in relief, or painted black and white at no relief",
              (_P("width", "Length", 3.0, 0.6, 20.0), _P("height", "Band height", 0.4, 0.15, 0.8, 0.01),
               _P("repeat", "Repeat length", 0.6, 0.3, 1.2, 0.05), _P("style", "Curl style", 0, 0, 2, 1, "", 0),
               _P("relief", "Relief depth", 0.01, 0.0, 0.03, 0.002, decimals=3))),
    ds.Design("ou_bead_mosaic_panel", KIND, "Beadwork panel", "facade",
              "Orang Ulu beadwork panel: a grid of glass beads making a mirrored aso (0), hornbills (1), a spirit "
              "mask (2) or kelawit curls (3) in a border band, with a fringe of bead strings below",
              (_P("width", "Width", 0.6, 0.3, 4.0), _P("height", "Height", 0.45, 0.3, 3.0),
               _P("bead", "Bead size (min)", 0.006, 0.004, 0.01, 0.001, decimals=3),
               _P("motif", "Motif", 0, 0, 3, 1, "", 0),
               _P("fringe", "Fringe length", 0.2, 0.0, 0.6, 0.05))),
    ds.Design("dayak_earth_crocodile_effigy", KIND, "Earth-mound crocodile", "ground",
              "Lun Bawang earth crocodile (ulung buayeh, the Iban baya tanah): a long grassed mound shaped as a "
              "crocodile with open jaws, a ridged back, splayed legs and a waving tail, a ritual pole by its head",
              (_P("length", "Length", 12.0, 5.0, 17.0, 0.5), _P("width", "Width", 2.5, 1.0, 4.0),
               _P("height", "Height", 0.6, 0.3, 1.2, 0.05), _P("tail", "Tail curve", 0.4, 0.0, 1.0, 0.05, ""),
               _P("pole", "Pole", 0, 0, 1, 1, "", 0))),
    ds.Design("melanau_jalur_trough", KIND, "Jalur troughs", "ground",
              "Melanau jalur: hollowed belian log troughs on blocks in a chain where sago starch settles, fed by a "
              "split-bamboo gutter on crossed-stick stands",
              (_P("length", "Length", 4.0, 2.0, 7.0), _P("width", "Width", 0.6, 0.4, 0.9, 0.05),
               _P("count", "Troughs", 2, 1, 5, 1, "", 0), _P("wall", "Wall thickness", 0.06, 0.03, 0.12, 0.01))),
    ds.Design("melanau_jerunei", KIND, "Jerunei pole", "ground",
              "Melanau jerunei (likou burial pole): a tall carved belian pole ringed with bands of relief, a chamber "
              "near its top behind a carved door over a ledge, and a little shingled roof on its summit",
              (_P("height", "Height", 10.0, 5.0, 15.0, 0.5), _P("diameter", "Diameter", 0.8, 0.5, 1.2, 0.05),
               _P("bands", "Carved bands", 4, 1, 8, 1, "", 0), _P("chamber", "Chamber height", 1.2, 0.6, 2.0))),
)
BUILDERS = {
    "kenyah_relief_tree_panel": _tree_panel, "ou_gable_crossed_horns": _gable_horns,
    "ou_openwork_balustrade": _balustrade, "ou_openwork_vent_panel": _vent, "ou_aso_guardian_post": _aso_post,
    "ou_kelawit_scroll_frieze": _frieze, "ou_bead_mosaic_panel": _bead_panel, "dayak_earth_crocodile_effigy": _croc,
    "melanau_jalur_trough": _jalur, "melanau_jerunei": _jerunei,
}

sw.register(DESIGNS, BUILDERS, words=WORDS)
