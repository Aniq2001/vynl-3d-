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

MAX_PANELS = 24  # a balustrade's carved panels at most (a longer run stretches them)
MAX_REPEATS = 40  # a frieze's tendrils at most
MAX_BEADS = 4400  # beads in a beadwork panel's grid at most (a bigger panel gets bigger beads)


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
    parts = [_stroke(line, hw * (1.0 - 0.75 * u ** 0.8))]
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
    jaw ending in an upturned snout curl, an open lower jaw curling down, two fangs, a spiral eye cut through and
    kelawit crests sweeping back from its head."""
    parts = [_ellipse(-0.05 * s, 0.02 * s, 0.24 * s, 0.17 * s, 0.1)]
    up = _curve(0.0, 0.06 * s, 0.05, 0.8 * s, 3.6, 3.0)
    parts.append(_stroke(up, np.linspace(0.085, 0.035, len(up)) * s))
    lo = _curve(0.02 * s, -0.08 * s, -0.22, 0.55 * s, -3.2, 3.0)
    parts.append(_stroke(lo, np.linspace(0.06, 0.025, len(lo)) * s))
    for fx, fz, a in ((0.4, 0.04, -1.75), (0.3, -0.12, 1.35)):  # the fangs
        f = _curve(fx * s, fz * s, a, 0.14 * s, 0.5 if a < 0 else -0.5, 1.0)
        parts.append(_stroke(f, np.linspace(0.03, 0.004, len(f)) * s, round_end=False))
    for k, (a, size) in enumerate(((2.5, 0.55), (2.9, 0.48), (3.4, 0.4))):  # crests and the cheek curl
        parts.append(kelawit((-0.18 * s, (0.08 - 0.08 * k) * s), a, size * s, style, -1 if k == 2 else 1, 0.8))
    g = shapely.union_all(parts).buffer(0)
    eye = Point(0.02 * s, 0.07 * s).buffer(0.05 * s, 12).difference(Point(0.035 * s, 0.075 * s).buffer(0.018 * s, 8))
    g = g.difference(eye).buffer(0)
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


def _merge(m, other, fn=None):
    """Put the parts of mesh *other* into *m*, their points moved by *fn* (points -> points) first."""
    for (colour, piece), (vs, fs) in other.groups.items():
        V = np.vstack(vs)
        m.add(colour, fn(V) if fn is not None else V, np.vstack(fs), piece=piece)


def wrap(V, radius: float):
    """Points (s, z, n) of a flat relief (s round the pole from its front, n out from its surface) bent round a
    pole of *radius* (its front facing -y)."""
    s, z, nn = V[:, 0], V[:, 1], V[:, 2]
    r = radius + nn
    a = s / radius
    return np.column_stack([r * np.sin(a), -r * np.cos(a), z])


def _wrapped(m, colour, geom, radius, n0, n1, piece):
    """Flat relief *geom* drawn in (s, z) given depth n0..n1 out of a pole's surface and bent round it."""
    geom = shapely.segmentize(_clean(geom), max(0.02, 0.06 * radius))
    for poly in _polygons(geom, 1e-8):
        V, F = ds.prism(poly, n0, n1)
        m.add(colour, wrap(V, radius), F, piece=piece)


def _frame_members(m, colour, W, H, f, y0, y1, piece="frame"):
    """A board's frame: two stiles the full height and a top and a bottom rail between them, their front edges
    chamfered (x from -W/2 to W/2, z from 0 to H, y0 its front)."""
    c = 0.18 * min(f, y1 - y0)
    _upright(m, colour, -W / 2, -W / 2 + f, y0, y1, 0.0, H, c, piece)
    _upright(m, colour, W / 2 - f, W / 2, y0, y1, 0.0, H, c, piece)
    _rail(m, colour, -W / 2 + f, W / 2 - f, y0, y1, 0.0, f, c, piece)
    _rail(m, colour, -W / 2 + f, W / 2 - f, y0, y1, H - f, H, c, piece)


# =========================================================================== the openwork tree-of-life panel
def _fill(wood, field, sprouts, g: float, size: float, width: float, style: int = 0, seed=0, x_min=0.0):
    """Kelawit grown from the nearest wood into each empty spot of *field* (on a grid *g* apart, x >= x_min), so the
    openwork has no bare holes; adds them to *sprouts* and returns the wood with them."""
    from shapely.ops import nearest_points

    rng = _seed(seed, g, size)
    x0, z0, x1, z1 = field.bounds
    added = []
    for z in np.arange(z0 + 0.5 * g, z1, g):
        for x in np.arange(max(x0, x_min) + 0.5 * g, x1, g):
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
    tend = tend.difference(tree_half).difference(bird.buffer(0.004)).buffer(0)
    tree_half = tree_half.difference(bird.buffer(0.004)).buffer(0)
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


def _horn_line(v):
    """(centre line (N, 2), half widths) of the left bargeboard's horn, in the gable's (x, z)."""
    W, th, B, horn, turns = v["width"], math.radians(v["pitch"]), v["board"], v["horn"], v["turns"]
    ext = 1.3 * B  # the boards run on past the crossing before the horns spring
    xe = ext * math.cos(th)
    zm = (xe + W / 2) * math.tan(th) + 0.5 * B / math.cos(th)  # the board's middle line at its end
    bend = math.pi / 2 - 0.3 - th  # up to nearly upright, leaning a little outwards
    rise = _curve(xe - 0.02, zm - 0.02 * math.tan(th), th, horn, bend, 0.8)
    phi = th + bend
    pts, half = [rise], [np.linspace(0.47 * B, 0.2 * B, len(rise))]
    if turns > 0.01:  # the kelawit spiral curling outwards and down
        L = (0.6 + 0.6 * turns) * (0.5 * horn + 0.6 * B)
        spiral = _curve(*rise[-1], phi, L, -2 * math.pi * turns, 0.9, int(24 + 36 * turns))
        pts.append(spiral[1:])
        half.append(np.linspace(0.2 * B, 0.045 * B, len(spiral))[1:])
    else:
        tip = _curve(*rise[-1], phi, 0.4 * B, -0.3, 1.0)
        pts.append(tip[1:])
        half.append(np.linspace(0.2 * B, 0.02 * B, len(tip))[1:])
    return np.vstack(pts), np.concatenate(half)


# Ref: Orang Ulu (Kenyah, Kayan) longhouse gables at Sarawak Cultural Village, Long Nawang and Long Moh: the barge-
# boards cross at the ridge and run on as horns ending in kelawit spirals, their faces carved with running scrolls;
# pegged to the purlin ends about every 0.9 m.
def _gable_horns(m, v):
    """Crossed gable horns: two bargeboards along the roof's edges, pegged at each purlin, crossing at the top (the
    left one in front) and running on as upswept horns ending in spirals; their faces carry a raised running kelawit
    scroll between beaded edges."""
    W, th, B = v["width"], math.radians(v["pitch"]), v["board"]
    tb = 0.04 + 0.04 * B  # board thickness
    ext = 1.3 * B
    xe = ext * math.cos(th)
    lo = lambda x: (x + W / 2) * math.tan(th)  # noqa: E731  (the left board's lower edge)
    up = B / math.cos(th)
    board = Polygon([(-W / 2, 0.0), (xe, lo(xe)), (xe, lo(xe) + up), (-W / 2, up)])
    line, half = _horn_line(v)
    horn = _stroke(line, half)
    relief_d = 0.015 + 0.03 * B
    L = math.hypot(W / 2 + xe, lo(xe))
    n = int(np.clip(L / (1.6 * B), 3, 60))
    stem, tendrils = running_scroll(L - 0.1 * B, 0.7 * B, n, 0, 1.1)  # a running scroll along the board
    flat = affinity.translate(shapely.union_all([stem] + tendrils), 0.05 * B, 0.15 * B)
    beads = [box(0.0, 0.05 * B, L, 0.11 * B), box(0.0, 0.89 * B, L, 0.95 * B)]  # beaded edges
    flat = shapely.union_all([flat] + beads)
    laid = affinity.translate(affinity.rotate(flat, th, origin=(0, 0), use_radians=True), -W / 2, 0.0)
    laid = laid.intersection(board.buffer(-0.01))
    peg_r, step = 0.035 + 0.05 * B, 0.9
    pegs = []
    for k in range(int(L / step)):
        u = 0.45 + k * step
        if u > L - 0.25 * B:
            break
        pegs.append((-W / 2 + u * math.cos(th), u * math.sin(th) + 0.5 * up))  # on the board's middle line
    for hand, (y0, y1) in ((1, (-2 * tb, -tb)), (-1, (-tb, 0.0))):
        flip = (lambda g: g) if hand > 0 else _mirror
        b = flip(board)
        _put(m, sw.BELIAN, b, y0, y1, "bargeboards")
        _put(m, sw.BELIAN, flip(horn), y0, y1, "horns")
        rel = flip(laid)
        if hand < 0:  # the right board's relief stops where the left board crosses in front of it
            rel = rel.difference(board.buffer(0.01))
        _put(m, sw.BELIAN, rel, y0 - relief_d, y0 + 0.002, "scroll relief")
        rim = flip(horn).difference(flip(horn).buffer(-0.12 * B))  # a raised rim round the horn
        _put(m, sw.BELIAN, rim, y0 - 0.6 * relief_d, y0 + 0.002, "scroll relief")
        for x, z in pegs:
            _peg(m, sw.BELIAN, x if hand > 0 else -x, z, y0, peg_r, 0.6 * relief_d + 0.01)
    # a big peg through the crossing
    zc = W / 2 * math.tan(th) + 0.5 * up
    _peg(m, sw.BELIAN, 0.0, zc, -2 * tb, 1.4 * peg_r, 0.6 * relief_d + 0.015)


# =========================================================================== the openwork balustrade
def balustrade_panel_shapes(pw: float, ph: float, d: float = 0.5) -> dict:
    """One balustrade panel pw x ph (its bottom middle at (0, 0)) drawn in (x, z): "border" (the band round it),
    "motif" (two aso heads back to back in the middle with kelawit scrolls round them, mirrored) and "curls"."""
    b = 0.05 * min(pw, ph) + 0.012
    inner = box(-pw / 2 + b, b, pw / 2 - b, ph - b)
    border = box(-pw / 2, 0.0, pw / 2, ph).difference(inner)
    half = box(0.0, b, pw / 2 - b, ph - b)
    s = min(0.85 * (pw / 2 - b) / 1.05, 0.75 * (ph - 2 * b) / 0.85)
    aso = aso_head(0.01 + 0.47 * s, ph / 2, s, 1).intersection(half.buffer(-0.003))
    spine = box(0.0, b, 0.012 + 0.006 * pw, ph - b)  # a spine up the middle joins the two halves
    wood = shapely.union_all([aso, spine, box(pw / 2 - b - 0.001, 0, pw / 2, ph), box(0, 0, pw / 2, b + 0.001),
                              box(0, ph - b - 0.001, pw / 2, ph)])
    sprouts = []
    g = (0.3 - 0.1 * d) * min(pw, ph)
    _fill(wood, half, sprouts, 0.8 * g, 2.2 * g, 1.5, 0, (pw, ph, d), x_min=0.0)
    motif = _both(shapely.union_all([aso, spine] + sprouts).buffer(0)).intersection(inner)
    return {"border": border, "motif": motif, "curls": 2 * (len(sprouts) + 3)}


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
    shapes = balustrade_panel_shapes(pw, ph)
    tp = 0.3 * ps + 0.012
    edge, sink = 0.006, 0.18 * tp
    one = ds._Mesh()
    carve(one, sw.BELIAN, shapes["border"], yc - tp / 2, yc + tp / 2, "panels", "carving", edge, sink, tol=0.001)
    carve(one, sw.BELIAN, shapes["motif"], yc - tp / 2, yc + tp / 2 - 0.15 * tp, "panels", "carving", edge, sink,
          tol=0.003)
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
    round the board), "hornbill" (a spread-winged hornbill in the middle), "scrolls" (a running stem out to both ends
    with kelawit curling off it, up and down by turns, mirrored) and "curls" (how many kelawit)."""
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
    n = max(1, int(round((x1 - x0) / max(0.05, ih * (1.7 - 1.3 * d)))))
    stem, tendrils = running_scroll(x1 - x0 + 0.01, ih, n, 0, 1.15 - 0.35 * d)
    parts = [affinity.translate(g, x0 - 0.005, f + b) for g in [stem] + tendrils]
    scrolls = _both(shapely.union_all(parts).buffer(0)).intersection(inner).difference(bird.buffer(0.003))
    return {"border": border, "hornbill": bird, "scrolls": scrolls.buffer(0), "curls": 4 * n, "frame": f}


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
    """(path, radii) of a curl: a line from *start* setting off along e1 and curling towards e2 by *turns*."""
    pts = _curve(0.0, 0.0, 0.0, length, 2 * math.pi * turns, power, n)
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    P = np.asarray(start, float) + pts[:, :1] * e1 + pts[:, 1:2] * e2
    return P, np.linspace(r0, r1, len(P))


# Ref: Kenyah/Kayan/Bahau guardian posts (Met Museum "Guardians of the Longhouse"; upper Baram and Belaga villages):
# a belian post with carved bands below a rearing aso, the dragon-dog with a long upturned snout, curling fangs,
# round eyes, a lolling tongue and a spiral tail, its body scaled; the figure often painted white, black and red.
def _aso_post(m, v):
    """An aso guardian post: a round post with raised carved bands, and on it a rearing aso: its scaled body
    rising from great haunches, four legs gripping the post top with curled claws, a long snout curling up at its tip,
    an open jaw with four fangs and rows of teeth, white eyes with black pupils, a red tongue curling out, crest and
    cheek curls and a spiral tail."""
    H, d, share, curl = v["height"], v["diameter"], v["share"], v["curl"]
    r = d / 2
    z0 = H * (1.0 - share)
    F = H * share
    shaft = sw.lathe([(0.0, 0.0), (r, 0.0), (r, z0), (0.0, z0)], 24)
    m.add(sw.BELIAN, *shaft, piece="shaft")
    nb = 2 + int(z0 > 0.8) + int(z0 > 1.6)
    for k in range(nb):  # raised bands, a zigzag band carved between the last two
        zb = 0.08 + (z0 - 0.2) * (k / max(1, nb - 1)) if nb > 1 else z0 - 0.1
        hb = min(0.06, 0.08 * z0)
        zb = min(zb, z0 - hb)
        ring = sw.lathe([(0.97 * r, zb), (r + 0.018, zb + 0.15 * hb), (r + 0.018, zb + 0.85 * hb),
                         (0.97 * r, zb + hb)], 24)
        m.add(sw.BELIAN, *ring, piece="bands")
    zz0, zz1 = z0 - 0.06 - min(0.25, 0.3 * z0), z0 - 0.08
    C = 2 * math.pi * r
    nt = max(6, int(C / 0.06))
    teeth = [Polygon([(-C / 2 + k * C / nt, zz0), (-C / 2 + (k + 1) * C / nt, zz0),
                      (-C / 2 + (k + 0.5) * C / nt, zz1)]) for k in range(nt)]
    zig = shapely.union_all(teeth).difference(shapely.union_all(teeth).buffer(-0.008))
    _wrapped(m, sw.BELIAN, zig, r - 0.004, 0.0, 0.016, "carving")
    # the figure, built F tall from z0 then fitted to exactly H
    f = ds._Mesh()
    k = F
    q = lambda *p: np.array([p[0] * k, p[1] * k, z0 + p[2] * k])  # noqa: E731
    body = _spline([q(0, 0.16, 0.1), q(0, 0.1, 0.2), q(0, -0.02, 0.36), q(0, -0.08, 0.52), q(0, -0.06, 0.66),
                    q(0, -0.02, 0.76)], 28)
    br = np.interp(np.linspace(0, 1, 28), [0, 0.2, 0.5, 0.75, 1.0], [0.16, 0.17, 0.14, 0.1, 0.09]) * k
    f.add(sw.BELIAN, *sweep(body, br, 20), piece="aso")
    for sx in (-1, 1):
        f.add(sw.BELIAN, *ds._ellipsoid(sx * 0.13 * k, 0.08 * k, z0 + 0.15 * k, 0.12 * k, 0.16 * k, 0.12 * k, 16, 10),
              piece="aso")
        f.add(sw.BELIAN, *ds._ellipsoid(sx * 0.1 * k, -0.08 * k, z0 + 0.5 * k, 0.085 * k, 0.1 * k, 0.1 * k, 14, 8),
              piece="aso")
    f.add(sw.BELIAN, *ds._ellipsoid(0.0, -0.08 * k, z0 + 0.8 * k, 0.1 * k, 0.13 * k, 0.09 * k, 18, 10), piece="aso")
    snout = _spline([q(0, -0.12, 0.83), q(0, -0.24, 0.85), q(0, -0.36, 0.86)], 12)
    f.add(sw.BELIAN, *sweep(snout, np.linspace(0.075, 0.045, 12) * k, 16), piece="aso")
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
    for sx in (-1, 1):  # four fangs, curling a little outwards
        up = _spline([q(sx * 0.05, -0.27, 0.82), q(sx * 0.07, -0.29, 0.75), q(sx * 0.06, -0.31, 0.69)], 10)
        f.add(sw.MOTIF_WHITE, *sweep(up, np.linspace(0.016, 0.002, 10) * k, 10), piece="fangs")
        lo = _spline([q(sx * 0.03, -0.22, 0.69), q(sx * 0.045, -0.235, 0.75), q(sx * 0.035, -0.25, 0.8)], 10)
        f.add(sw.MOTIF_WHITE, *sweep(lo, np.linspace(0.013, 0.002, 10) * k, 10), piece="fangs")
    for sx in (-1, 1):  # rows of small teeth
        for j in range(6):
            t = j / 5
            a = q(sx * 0.04, -0.13 - 0.12 * t, 0.8 + 0.012 * t)
            f.add(sw.MOTIF_WHITE, *sweep([a, a + (0, 0, -0.035 * k)], [0.009 * k, 0.001 * k], 6), piece="teeth")
            b = q(sx * 0.03, -0.12 - 0.1 * t, 0.725 - 0.02 * t)
            f.add(sw.MOTIF_WHITE, *sweep([b, b + (0, 0, 0.03 * k)], [0.008 * k, 0.001 * k], 6), piece="teeth")
    for sx in (-1, 1):  # eyes
        f.add(sw.MOTIF_WHITE, *ds._ellipsoid(sx * 0.075 * k, -0.14 * k, z0 + 0.86 * k, 0.03 * k, 0.04 * k, 0.04 * k,
                                             14, 8), piece="eyes")
        f.add(sw.MOTIF_BLACK, *ds._ellipsoid(sx * 0.098 * k, -0.15 * k, z0 + 0.86 * k, 0.012 * k, 0.018 * k,
                                             0.018 * k, 10, 6), piece="pupils")
        ring = [q(sx * 0.08 + 0.0, -0.14 + 0.05 * math.cos(a), 0.86 + 0.05 * math.sin(a))
                for a in np.linspace(0, 2 * math.pi * 0.92, 20)]
        f.add(sw.BELIAN, *sweep(ring, 0.008 * k, 8), piece="curls")  # the carved rim round each eye
    tongue = _spline([q(0, -0.2, 0.72), q(0, -0.34, 0.66), q(0, -0.42, 0.6), q(0, -0.44, 0.52)], 16)
    P, R = _spiral3(tongue[-1], (0, -0.1, -1), (0, 1, 0), 0.08 * k, 0.6, 0.016 * k, 0.008 * k)
    f.add(sw.MOTIF_RED, *sweep(np.vstack([tongue, P[1:]]), np.r_[np.linspace(0.024, 0.017, 16) * k, R[1:]], 12),
          piece="tongue")
    for sx in (-1, 1):  # legs: front legs gripping the post top, hind legs folded under the haunches
        for path in ([q(sx * 0.1, -0.1, 0.48), q(sx * 0.17, -0.2, 0.3), q(sx * 0.13, -0.16, 0.06)],
                     [q(sx * 0.17, 0.06, 0.18), q(sx * 0.26, -0.02, 0.12), q(sx * 0.17, -0.08, 0.03)]):
            P = _spline(path, 14)
            f.add(sw.BELIAN, *sweep(P, np.linspace(0.05, 0.034, 14) * k, 14), piece="legs")
            for j in (-1, 0, 1):  # three curled claws on each foot
                Pc, Rc = _spiral3(P[-1] + np.array([0.025 * j * k, -0.02 * k, 0.0]), (0.25 * j, -1, -0.2),
                                  (0, 0, -1), 0.06 * k, 0.35, 0.012 * k, 0.003 * k)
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
    top = max(np.vstack(vs).max(axis=0)[2] for vs, _ in f.groups.values())
    fit = F / max(top - z0, 1e-6)
    _merge(m, f, lambda V: np.column_stack([V[:, 0], V[:, 1], z0 + (V[:, 2] - z0) * fit]))


# =========================================================================== the kelawit frieze
def running_scroll(length: float, height: float, n: int, style: int = 0, width: float = 1.0):
    """(stem, tendrils) of a running kelawit scroll *length* long and *height* tall drawn in (x, z) from (0, 0): a wavy
    stem along its middle and, in each of its *n* repeats, one kelawit springing off the stem and curling into the
    space above or below it by turns, as big as its repeat allows (each kept apart from the next)."""
    rp = length / n
    zc, amp = height / 2, 0.1 * height
    xs = np.linspace(0.0, length, max(40, 24 * n))
    line = np.column_stack([xs, zc + amp * np.sin(2 * math.pi * (xs / rp + 0.0))])
    stem = _stroke(line, (0.03 * height + 0.002) * width, round_end=False).intersection(box(0, 0, length, height))
    st = KELAWIT[int(style)]  # drawn long and low (a longer stem before its curl), sized to fill its repeat
    one = _kelawit((0.0, 0.0), 0.1, 1.0, style, 1, 0.8 * width, st[1], st[2] + 1.6)[0]
    x0, z0, x1, z1 = one.bounds
    zs = zc + amp * math.sin(2 * math.pi * 0.12)
    k_ = min(1.12 * rp / (x1 - x0), 0.96 * (height - zs) / z1, 0.9 * zs / max(-z0, 1e-6))
    tendrils = []
    for k in range(n):
        xk = k * rp + 0.04 * rp - k_ * x0
        g = affinity.translate(affinity.scale(one, k_, k_, origin=(0, 0)), xk, zs)
        if k % 2:  # below the stem, the other way up
            g = affinity.scale(g, 1.0, -1.0, origin=(0.0, zc))
        g = g.intersection(box(k * rp + 0.02 * rp, 0.0, min((k + 1.2) * rp, length), height))
        tendrils.append(max(_polygons(g, 0.0), key=lambda p: p.area))
    small = []  # a little curl off the stem on the other side in each repeat
    for k in range(n):
        xk = (k + 0.62) * rp
        zk = zc + amp * math.sin(2 * math.pi * 0.62)
        sgn = -1 if k % 2 == 0 else 1
        g = kelawit((xk, zk), sgn * 0.9, 0.42 * min(rp, height), style, sgn, 0.9 * width)
        small.append(g.intersection(box(0, 0, length, height)))
    stem = shapely.union_all([stem] + small).buffer(0)
    return stem, tendrils


# Ref: kelawit / kalong kawit (fern sprouts, vine tendrils) fill Orang Ulu designs; the Kenyah draw them long and
# very curly, the Kayan less so, the Berawan and Kejaman short and thorn-like (Sarawak Museum, "The Sense of Order of
# Orang Ulu Decorative Arts"; dayakdaily "Curly Kelawit"); painted black and white on longhouse walls or carved
# 1-3 cm deep on eave boards and dados.
def _frieze(m, v):
    """A kelawit frieze: a plank with beaded borders and a row of little teeth along each, a wavy stem running its
    length and a kelawit springing off it in every repeat, up and down by turns, drawn Kenyah, Kayan or Berawan.
    Carved, the motifs stand out with raised rims; at no relief they are painted black, outlined in white."""
    W, H, R, style, rel = v["width"], v["height"], v["repeat"], int(v["style"]), v["relief"]
    n = int(np.clip(round(W / R), 1, MAX_REPEATS))
    bt = 0.022 + 0.01 * H  # the plank
    c = 0.25 * bt
    _rail(m, sw.BELIAN, -W / 2, W / 2, -bt, 0.0, 0.0, H, c, "board")
    bh = 0.08 * H + 0.008  # the borders
    band = H - 2 * bh
    stem, tendrils = running_scroll(W, band - 0.01, n, style)
    move = lambda g: affinity.translate(g, -W / 2, bh + 0.005)  # noqa: E731
    stem, tendrils = move(stem), [move(g) for g in tendrils]
    teeth = []
    nt = max(4, int(W / (0.9 * bh)))
    for z0, z1 in ((0.45 * bh, bh * 0.98), (H - 0.45 * bh, H - bh * 0.98)):
        for k in range(nt):
            a, b = -W / 2 + k * W / nt, -W / 2 + (k + 1) * W / nt
            teeth.append(Polygon([(a + 0.08 * (b - a), z0), (b - 0.08 * (b - a), z0), ((a + b) / 2, z1)]))
    beads = [box(-W / 2, 0.06 * bh, W / 2, 0.36 * bh), box(-W / 2, H - 0.36 * bh, W / 2, H - 0.06 * bh)]
    border = shapely.union_all(teeth + beads)
    motif = shapely.union_all([stem] + tendrils)
    if rel < 0.001:  # painted flat: black on a white outline, the borders yellow and red
        pt = 0.0015
        _put(m, sw.MOTIF_BLACK, stem, -bt - pt, -bt + 0.0005, "stem")
        for g in tendrils:
            _put(m, sw.MOTIF_BLACK, g, -bt - pt, -bt + 0.0005, "tendrils")
        _put(m, sw.MOTIF_WHITE, motif.buffer(0.004 + 0.008 * band).difference(motif), -bt - pt, -bt + 0.0005,
             "white outline")
        _put(m, sw.MOTIF_YELLOW, shapely.union_all(teeth), -bt - pt, -bt + 0.0005, "border")
        _put(m, sw.MOTIF_RED, shapely.union_all(beads), -bt - pt, -bt + 0.0005, "border stripes")
        return
    y0, sink = -bt - rel, 0.35 * rel
    edge = 0.004 + 0.006 * band
    carve(m, sw.BELIAN, stem, y0, -bt + 0.002, "stem", "carving", edge, sink, rim_of=motif)
    for g in tendrils:
        _put(m, sw.BELIAN, g, y0 + sink, -bt + 0.002, "tendrils")
    _put(m, sw.BELIAN, border, -bt - 0.7 * rel, -bt + 0.002, "border")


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


def _bead(r: float, depth: float):
    """(V, F): one bead r round facing the front: a ring of five points with a point in front and one behind."""
    a = np.linspace(0.0, 2 * math.pi, 5, endpoint=False) + math.pi / 2
    V = np.vstack([np.column_stack([r * np.cos(a), np.full(5, -0.45 * depth), r * np.sin(a)]),
                   [[0.0, -depth, 0.0], [0.0, 0.0, 0.0]]])
    i = np.arange(5)
    j = (i + 1) % 5
    F = np.vstack([np.column_stack([np.full(5, 5), i, j]), np.column_stack([np.full(5, 6), j, i])])
    return V, F if _vol(V, F) > 0 else F[:, ::-1]


def _beads_at(m, colour, centres, r, depth, piece, upright=False):
    """Many beads at *centres* (N, 3) in one go (*upright*: their holes up and down, as strung on a fringe)."""
    if not len(centres):
        return
    V, F = _bead(r, depth)
    if upright:
        V = np.column_stack([V[:, 0], V[:, 2], -V[:, 1] - 0.5 * depth])  # a turn about x: faces still out
    n = len(centres)
    VV = (V[None] + np.asarray(centres)[:, None]).reshape(-1, 3)
    FF = (F[None] + (len(V) * np.arange(n))[:, None, None]).reshape(-1, 3)
    m.add(colour, VV, FF, piece=piece)


# Ref: Orang Ulu (Kenyah, Kayan, Kelabit, Lun Bawang) beadwork: tiny glass seed beads strung in a grid making
# mirrored aso, hornbill, mask or kelawit motifs in black, yellow, white and red with blue and green, a border band
# round them, and a fringe of bead strings (Beads journal, Munan 1995 "Dayak beaded baby carrier panels"; Borneo
# Cultures Museum beadwork gallery).
def _bead_panel(m, v):
    """A beadwork panel: a cloth backing bound round with a rolled rattan edge and covered in a grid of round glass
    beads (as many as the panel holds at their real size, bigger on a big panel) making a mirrored motif in a border
    band; with a fringe, strings of beads hang under it, each ending in a red drop."""
    W, H, bead, motif, fr = v["width"], v["height"], v["bead"], int(v["motif"]), v["fringe"]
    z0 = fr  # the panel's bottom (the fringe hangs below)
    bk = 0.006
    nx, nz = max(1, int(round(W / 0.12))), max(1, int(round(H / 0.12)))
    for i in range(nx):  # the backing cloth, in small pieces (so a far-off corner never draws over the beads)
        for j in range(nz):
            m.add(sw.BELIAN, *ds.block(-W / 2 + i * W / nx, -bk, z0 + j * H / nz, -W / 2 + (i + 1) * W / nx, 0.0,
                                       z0 + (j + 1) * H / nz), piece="backing")
    p0 = max(bead, 0.004)
    rb = max(0.003, 0.35 * p0)  # the binding's radius
    iw, ih = W - 2 * rb, H - 2 * rb
    p = max(p0, math.sqrt(iw * ih / MAX_BEADS))
    cols, rows = int(iw / p), int(ih / p)
    pat = bead_pattern(motif, cols, rows)
    xs = (np.arange(cols) - (cols - 1) / 2) * p
    zs = z0 + H / 2 + ((rows - 1) / 2 - np.arange(rows)) * p
    X, Z = np.meshgrid(xs, zs)
    depth = 0.75 * p
    for k, (colour, name) in enumerate(zip(BEADS, BEAD_NAMES)):
        sel = pat == k
        c = np.column_stack([X[sel], np.full(sel.sum(), -bk), Z[sel]])
        _beads_at(m, colour, c, 0.46 * p, depth, name)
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
    """An earth crocodile: a long grassed mound with a broad back, a row of humps down the spine and paired ones
    down the tail, the tail tapering and waving; four splayed legs with four toes each; a head with open jaws set
    with stone teeth, the mouth's bare earth, stone eyes under brow mounds and nostril bumps; grass tufts all over;
    and with Pole, a ritual pole lashed with rattan by its head."""
    L, Wd, Hh, tail, pole = v["length"], v["width"], v["height"], v["tail"], v["pole"] >= 0.5
    f = ds._Mesh()
    nu = 64
    u = np.linspace(0.0, 1.0, nu)  # from the tail's tip (0) to the back of the head (0.86)
    u = u * 0.86
    bw = np.interp(u, [0, 0.12, 0.3, 0.42, 0.48, 0.6, 0.72, 0.78, 0.86], [0.012, 0.04, 0.09, 0.14, 0.2, 0.24, 0.2,
                                                                          0.13, 0.15]) * Wd
    bh = np.interp(u, [0, 0.1, 0.3, 0.45, 0.6, 0.72, 0.8, 0.86], [0.05, 0.18, 0.42, 0.7, 0.85, 0.78, 0.6, 0.55]) * Hh
    env = np.clip((0.46 - u) / 0.46, 0.0, 1.0) ** 0.9
    yc = tail * 0.3 * Wd * env * np.sin(2 * math.pi * (0.46 - u) / 0.34)
    xs = (u - 0.5) * L
    rings = []
    for x, y0, b, h in zip(xs, yc, bw, bh):
        y, z = _croc_section(y0, b, h)
        rings.append(np.column_stack([np.full_like(y, x), y, z]))
    f.add(GRASS, *_loft(rings), piece="body")
    xh = (0.86 - 0.5) * L  # the back of the head
    # the jaws, wide open: an upper jaw rising off the ground towards its tip, a lower jaw low on the ground
    ju = np.linspace(0.84, 1.0, 14)
    jx = (ju - 0.5) * L
    t = (ju - 0.84) / 0.16
    gape = lambda tt: 0.3 * Hh * tt ** 0.9  # noqa: E731  (the upper jaw's underside)
    jaw_b = lambda tt: (0.15 - 0.1 * tt ** 1.3) * Wd  # noqa: E731
    up_rings, lo_rings = [], []
    for x, tt in zip(jx, t):
        y, z = _croc_section(0.0, jaw_b(tt), (0.4 - 0.24 * tt) * Hh)
        up_rings.append(np.column_stack([np.full_like(y, x), y, gape(tt) + z * (1 - 0.3 * tt)]))
        y, z = _croc_section(0.0, 0.9 * jaw_b(tt), (0.12 - 0.05 * tt) * Hh)
        lo_rings.append(np.column_stack([np.full_like(y, x), y, z]))
    f.add(GRASS, *_loft(up_rings), piece="jaws")
    f.add(GRASS, *_loft(lo_rings[:-1]), piece="jaws")
    f.add(EARTH, *ds._moved(ds.block(0.0, -0.09 * Wd, 0.0, 0.13 * L, 0.09 * Wd, 0.03 * Hh), xh - 0.02 * L),
          piece="mouth")  # bare earth inside the mouth
    for sx in (-1, 1):  # stone teeth set along both jaws
        for k in range(7):
            tt = 0.12 + 0.12 * k
            x = (0.84 + 0.16 * tt - 0.5) * L
            b = jaw_b(tt) * 0.84
            top = gape(tt)
            low = (0.12 - 0.05 * tt) * Hh
            r = 0.022 * Wd * (1.0 - 0.3 * tt)
            f.add(sw.GRANITE, *sweep([(x, sx * b, top + 0.03 * Hh), (x, sx * b, max(top - 0.11 * Hh, low + 0.01))],
                                     [r, 0.15 * r], 8), piece="teeth")
            f.add(sw.GRANITE, *sweep([(x - 0.012 * L, sx * 0.9 * b, low - 0.02 * Hh),
                                      (x - 0.012 * L, sx * 0.9 * b, min(low + 0.09 * Hh, top - 0.01))],
                                     [0.85 * r, 0.15 * r], 8), piece="teeth")
        # brow mounds with a round stone eye set in each, and nostril bumps at the snout's tip
        f.add(GRASS, *ds._ellipsoid(xh - 0.02 * L, sx * 0.07 * Wd, 0.5 * Hh, 0.025 * L, 0.045 * Wd, 0.2 * Hh, 14, 8),
              piece="brows")
        f.add(sw.GRANITE, *ds._ellipsoid(xh - 0.012 * L, sx * 0.108 * Wd, 0.58 * Hh, 0.009 * L, 0.018 * Wd,
                                         0.07 * Hh, 12, 7), piece="eyes")
        f.add(GRASS, *ds._ellipsoid(0.485 * L, sx * 0.022 * Wd, gape(0.95) + 0.12 * Hh, 0.007 * L, 0.016 * Wd,
                                    0.05 * Hh, 10, 6), piece="nostrils")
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
    nt = int(np.clip(L * Wd * 12, 120, 420))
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
    and short bamboo spouts lead from each trough into the next."""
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
    outer = _segment(R, cut, 25, zb)
    ai = np.linspace(a_i, -a_i, 25)
    inner = np.column_stack([ri * np.sin(ai), zb + R - ri * np.cos(ai)])
    u_wall = Polygon(np.vstack([outer, inner]))
    zs = zb + wall + 0.22 * (R + cut * R - wall)  # the starch's top
    zw = zs + 0.25 * (rim - zs)  # the water's
    for k in range(n):
        x0 = -total / 2 + k * (L + gap)
        xa, xb = x0 + le, x0 + L - le
        cuts = np.linspace(xa, xb, 7)
        for c0, c1 in zip(cuts[:-1], cuts[1:]):  # the hollowed middle, in lengths
            m.add(sw.BELIAN, *ds.side_profile(u_wall, c0, c1), piece="troughs")
        for sgn in (-1, 1):  # the rounded ends: narrowing and rising to a blunt tip
            rings = []
            for t in np.linspace(0.0, 1.0, 9):
                sy = math.sqrt(max(1.0 - t ** 2, 0.0)) * 0.94 + 0.06
                sz = 1.0 - 0.55 * t ** 2
                x = (xa if sgn < 0 else xb) + sgn * t * le
                rings.append(np.column_stack([np.full(25, x), outer[:, 0] * sy, rim - (rim - outer[:, 1]) * sz]))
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
        for sy in (-1, 1):
            m.add(sw.BAMBOO, *sweep(np.array([(c[0], sy * 0.28, 0.02), (c[0], -sy * 0.09, zc + 0.12)]), 0.02, 10),
                  piece="gutter stands")
        a = np.linspace(0.0, 2 * math.pi * 3.5, 60)
        P = np.column_stack([c[0] - 0.04 + 0.08 * a / a[-1], 0.075 * np.cos(a), zc + 0.02 + 0.075 * np.sin(a)])
        m.add(RATTAN, *sweep(P, 0.006, 6), piece="lashing")
    _merge(out, m, _head_to_front)  # the chain runs from the gutter at the back towards the front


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
              (_P("width", "Run length", 8.0, 1.0, 40.0), _P("height", "Height", 0.9, 0.6, 1.2, 0.05),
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
              (_P("width", "Width", 1.2, 0.3, 4.0), _P("height", "Height", 0.8, 0.3, 3.0),
               _P("bead", "Bead size", 0.006, 0.004, 0.01, 0.001, decimals=3), _P("motif", "Motif", 0, 0, 3, 1, "", 0),
               _P("fringe", "Fringe length", 0.2, 0.0, 0.6, 0.05))),
    ds.Design("dayak_earth_crocodile_effigy", KIND, "Earth crocodile", "ground",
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
