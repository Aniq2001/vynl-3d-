"""Longhouse pieces, part 5 of the Sarawak kinds (design_sarawak.py): carved beam and rafter ends, an Orang Ulu
carved longhouse post, a salong's painted end panel, a bay of a tall-stilt Orang Ulu longhouse, a rice barn on
stilts with rat guards, a salong (a raised burial vault, shown empty), a Kelabit engraved boulder (batuh narit), a
Kelabit dolmen (batuh nangan) and a Kelabit standing stone (batuh sinuped).

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front (into the wall for the pieces hung on a wall), z up, from the piece's bottom middle. Every member is its own
piece: each stilt, beam, joist, plank (with a small gap to the next), shingle, row of thatch, rattan turn and peg;
carvings are raised relief at several depths and painted motifs are raised paint, one part for each colour. The
small irregularities (shingle widths, thatch tips, the shape of a stone) come from fixed seeds, so a piece comes out
the same every time."""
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
TOL = 2e-4  # m: outlines are simplified this much before they get depth (no slivers between near points)

# colours of our own (each has a word, register(words=...))
STONE_GROOVE = (70, 68, 64)  # the dark, worn-in line of a groove pecked into stone
LICHEN = (142, 150, 112)  # grey-green lichen and moss on old stones
WORDS = {STONE_GROOVE: "grooves", LICHEN: "lichen"}


# =========================================================================== shared mesh helpers
def _cat(vfs):
    """One (V, F) of many."""
    vs, fs, base = [], [], 0
    for V, F in vfs:
        V, F = np.asarray(V, float), np.asarray(F, np.int64)
        vs.append(V)
        fs.append(F + base)
        base += len(V)
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(vs), np.vstack(fs)


def _copies(VF, offsets):
    """(V, F): copies of *VF* moved by each of *offsets*."""
    V, F = VF
    off = np.atleast_2d(np.asarray(offsets, float))
    n = len(V)
    return ((V[None] + off[:, None, :]).reshape(-1, 3),
            (F[None] + n * np.arange(len(off))[:, None, None]).reshape(-1, 3))


def _xf(VF, R=None, t=(0.0, 0.0, 0.0)):
    """*VF* turned by the rotation matrix *R*, then moved by *t*."""
    V, F = VF
    V = np.asarray(V, float)
    if R is not None:
        V = V @ np.asarray(R, float).T
    return V + np.asarray(t, float), F


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    """Turns +x down towards -z for a > 0 (about the y axis)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _outward(VF):
    """*VF* with its faces turned outwards (its signed volume positive)."""
    V, F = VF
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


# the eight corners of a hexahedron, corner i + 2j + 4k at (i, j, k) of its own (u, v, n) axes, and its faces
_BITS = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], float)
_HEX_F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                   [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]], np.int64)


def _hexes(P):
    """(V, F) of hexahedra (N, 8, 3), corners in _BITS order of right-handed (u, v, n) axes: closed, facing out."""
    P = np.asarray(P, float).reshape(-1, 8, 3)
    return P.reshape(-1, 3), (_HEX_F[None] + 8 * np.arange(len(P))[:, None, None]).reshape(-1, 3)


def _boxes(lo, hi):
    """Axis-aligned boxes from corners *lo* to *hi* (N, 3) each."""
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    return _hexes(lo[:, None, :] + _BITS[None] * (hi - lo)[:, None, :])


def _oboxes(c, u, v, half):
    """Boxes centred at *c* with edges along unit *u*, *v* and u × v, *half* their sizes along them (N rows or
    one shared)."""
    c = np.atleast_2d(np.asarray(c, float))
    n = len(c)
    u = np.broadcast_to(np.asarray(u, float), (n, 3))
    v = np.broadcast_to(np.asarray(v, float), (n, 3))
    w = np.cross(u, v)
    h = np.broadcast_to(np.asarray(half, float), (n, 3))
    s = 2.0 * _BITS - 1.0
    P = (c[:, None, :] + (s[None, :, 0:1] * h[:, None, 0:1]) * u[:, None, :]
         + (s[None, :, 1:2] * h[:, None, 1:2]) * v[:, None, :] + (s[None, :, 2:3] * h[:, None, 2:3]) * w[:, None, :])
    return _hexes(P)


def _segmented(VF, seg: float):
    """Hexahedra (from _hexes, _boxes or _oboxes) remade with rings every *seg* metres along their longest edges,
    so no face is long and thin (long members then draw well in small pictures)."""
    V, F = VF
    P = np.asarray(V, float).reshape(-1, 8, 3)
    order = ((0, 0), (1, 0), (1, 1), (0, 1))
    out = []
    for H in P:
        lens = [np.linalg.norm(H[[1, 3, 5, 7]] - H[[0, 2, 4, 6]], axis=1).mean(),
                np.linalg.norm(H[[2, 3, 6, 7]] - H[[0, 1, 4, 5]], axis=1).mean(),
                np.linalg.norm(H[[4, 5, 6, 7]] - H[[0, 1, 2, 3]], axis=1).mean()]
        ax = int(np.argmax(lens))
        k = max(1, int(math.ceil(lens[ax] / seg)))
        others = [a for a in range(3) if a != ax]
        rings = []
        for f in np.linspace(0.0, 1.0, k + 1):
            ring = []
            for p_, q_ in order:
                bits = [0, 0, 0]
                bits[others[0]], bits[others[1]] = p_, q_
                lo = H[bits[0] + 2 * bits[1] + 4 * bits[2]]
                bits[ax] = 1
                hi = H[bits[0] + 2 * bits[1] + 4 * bits[2]]
                ring.append(lo + f * (hi - lo))
            rings.append(np.asarray(ring))
        out.append(_loft(rings))
    return _cat(out)


def _frame_to(d):
    """A rotation taking +z to the unit direction *d*."""
    z = np.asarray(d, float) / np.linalg.norm(d)
    a = ds.Z if abs(z[2]) < 0.9 else ds.X
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _along(VF, p0, p1):
    """A piece built up the z axis from z = 0, set to run from *p0* towards *p1*."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return _xf(VF, _frame_to(p1 - p0), p0)


def _rod(p0, p1, r, n=12, r1=None):
    """A round rod (or a tapering one, radius *r* to *r1*) from *p0* to *p1*."""
    L = float(np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float)))
    return _along(ds.frustum(r, r if r1 is None else r1, 0.0, L, n), p0, p1)


def _torus(R, r, n=24, k=8):
    """A ring round the z axis (a rattan turn), *R* to the middle of its tube of radius *r*."""
    a = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    return sw.lathe(np.column_stack([R + r * np.cos(a), r * np.sin(a)]), n)


def _loft(rings):
    """(V, F): the closed solid through *rings* (each (k, 3), the same k, convex), the first and last capped."""
    R = [np.asarray(r, float) for r in rings]
    k = len(R[0])
    V = np.vstack(R + [R[0].mean(axis=0)[None], R[-1].mean(axis=0)[None]])
    F = []
    i = np.arange(k)
    j = (i + 1) % k
    for s in range(len(R) - 1):
        a, b = s * k, (s + 1) * k
        F += [np.column_stack([a + i, a + j, b + j]), np.column_stack([a + i, b + j, b + i])]
    c0, c1 = len(R) * k, len(R) * k + 1
    F += [np.column_stack([np.full(k, c0), j, i]), np.column_stack([np.full(k, c1), (len(R) - 1) * k + i,
                                                                    (len(R) - 1) * k + j])]
    return _outward((V, np.vstack(F)))


def _tube_path(pts, r, n=8):
    """A round tube of radius *r* (an array: tapering) along the 3D polyline *pts*, closed at both ends."""
    P = np.asarray(pts, float)
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    a = ds.Z if abs(d[0, 2]) < 0.9 else ds.X
    x = np.cross(a, d[0])
    x /= np.linalg.norm(x)
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    rings = []
    for p, t, rr in zip(P, d, r):
        x = x - t * (x @ t)  # carried along the path without twisting
        x /= np.linalg.norm(x)
        y = np.cross(t, x)
        rings.append(p + rr * (np.cos(ang)[:, None] * x + np.sin(ang)[:, None] * y))
    return _loft(rings)


def _polys(geom, min_area=1e-8):
    geom = shapely.make_valid(geom.simplify(TOL)).buffer(0)
    return _polygons(geom, min_area)


def _xz(geom, y0, y1):
    """(V, F): every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1."""
    return _cat([ds.front_profile(p, y0, y1) for p in _polys(geom)])


def _yz(geom, x0, x1):
    """(V, F): every polygon of *geom* (drawn in (y, z)) given thickness from x0 to x1."""
    return _cat([ds.side_profile(p, x0, x1) for p in _polys(geom)])


def _local(geom, h0, h1):
    """(V, F) of *geom* drawn in (s, t) given thickness h0..h1: columns (s, t, h), right-handed, to be mapped."""
    return _cat([ds.extrude(p, ds.X, ds.Y, h0, h1) for p in _polys(geom)])


def _each(geom, h0, h1):
    """[(V, F)] one for each polygon of *geom* drawn in (s, t), given thickness h0..h1 (columns s, t, h)."""
    return [ds.extrude(p, ds.X, ds.Y, h0, h1) for p in _polys(geom)]


class _Bag:
    """Pieces gathered by (colour, part) in a piece's own axes, put in the model turned and moved (a carved panel
    used on its own and on the ends of a burial vault)."""

    def __init__(self):
        self.d = {}

    def add(self, colour, VF, piece):
        if len(VF[1]):
            self.d.setdefault((tuple(colour), piece), []).append(VF)

    def put(self, m, R=None, t=(0.0, 0.0, 0.0), rename=None):
        for (colour, piece), vfs in self.d.items():
            m.add(colour, *_xf(_cat(vfs), R, t), piece=(rename or {}).get(piece, piece))


# =========================================================================== shared drawing helpers (2D)
def _stroke(pts, w0, w1=None, ends=True):
    """A brush stroke along *pts* (2D), *w0* wide at the start tapering to *w1* at the end, with round ends."""
    P = np.asarray(pts, float)
    w = np.linspace(w0, w0 if w1 is None else w1, len(P))
    d = np.gradient(P, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) * (w / 2)[:, None]
    ring = np.vstack([P + nrm, (P - nrm)[::-1]])
    parts = [shapely.make_valid(Polygon(ring))]
    if ends:
        parts += [Point(P[0]).buffer(w[0] / 2, 6), Point(P[-1]).buffer(w[-1] / 2, 6)]
    return shapely.unary_union(parts).buffer(0)


def _spiral(cx, cz, r0, r1, a0, a1, n=48):
    """Points of a spiral round (cx, cz) from radius r0 at angle a0 to r1 at a1 (radians)."""
    a = np.linspace(a0, a1, n)
    r = np.linspace(r0, r1, n)
    return np.column_stack([cx + r * np.cos(a), cz + r * np.sin(a)])


def _mirror(geom):
    """*geom* and its mirror image across x = 0."""
    return shapely.unary_union([geom, affinity.scale(geom, -1.0, 1.0, origin=(0.0, 0.0))])


def _kelawit(w, h):
    """The kelawit, the Kayan-Kenyah hooked double spiral, filling a w x h box from (0, 0): two curls turned
    half round each other joined by an S stem, a curled tendril off each side of the stem and a small bud at the
    heart of each curl. Returns (main strokes, tendrils, buds)."""
    k = min(w, h)
    cA = np.array([0.3 * w, 0.36 * h])
    R = 0.27 * k
    curl = _spiral(cA[0], cA[1], 0.06 * k, R, 4.4 * math.pi, 1.75 * math.pi, 40)  # from its heart outwards
    end = curl[-1]
    mid = np.array([0.5 * w, 0.5 * h])
    t = np.linspace(0.0, 1.0, 12)[:, None]
    ctrl = end + np.array([0.12 * w, -0.14 * h])
    stem = (1 - t) ** 2 * end + 2 * (1 - t) * t * ctrl + t ** 2 * mid
    half = np.vstack([curl, stem[1:]])
    other = (np.array([w, h]) - half)[::-1]  # turned half round about the middle
    path = np.vstack([half, other[1:]])
    n = len(path)
    widths = 0.035 * k + 0.07 * k * np.sin(np.linspace(0.0, math.pi, n)) ** 0.7
    main = _stroke_w(path, widths)
    tend = []
    for sgn in (1.0, -1.0):
        base = mid + sgn * np.array([0.06 * w, 0.07 * h])
        c = base + sgn * np.array([0.1 * k, 0.14 * k])
        hook = _spiral(c[0], c[1], 0.1 * k, 0.025 * k, math.pi * (1.25 if sgn > 0 else 0.25),
                       math.pi * (1.25 if sgn > 0 else 0.25) + 1.7 * math.pi * sgn, 24)
        tend.append(_stroke(np.vstack([base, hook]), 0.035 * k, 0.012 * k))
    buds = [Point(*cA).buffer(0.045 * k, 10), Point(*(np.array([w, h]) - cA)).buffer(0.045 * k, 10)]
    tol = 0.004 * k  # no finer than the carver's gouge
    return main.simplify(tol), shapely.unary_union(tend).simplify(tol), shapely.unary_union(buds).simplify(tol)


def _stroke_w(pts, widths):
    """A stroke along *pts* with a width for each point (swelling in the middle), round ends."""
    P = np.asarray(pts, float)
    w = np.asarray(widths, float)
    d = np.gradient(P, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) * (w / 2)[:, None]
    ring = np.vstack([P + nrm, (P - nrm)[::-1]])
    parts = [shapely.make_valid(Polygon(ring)), Point(P[0]).buffer(w[0] / 2, 6), Point(P[-1]).buffer(w[-1] / 2, 6)]
    return shapely.unary_union(parts).buffer(0)


# =========================================================================== the designs
DESIGNS = (
    ds.Design("ou_beam_end_carving", KIND, "Carved beam ends", "facade",
              "A row of Kayan and Kenyah joist ends standing out of the wall, each carved into an aso dragon-dog "
              "head with a curled snout, eyes, fangs and a rattan binding, spaced evenly along the row.",
              (_P("projection", "Projection", 0.4, 0.2, 0.8, 0.05),
               _P("section", "Section", 0.2, 0.1, 0.3, 0.01),
               _P("width", "Row length", 8.0, 1.0, 60.0, 0.5),
               _P("count", "Count", 6, 2, 40, 1, "", 0))),
    ds.Design("ou_carved_tiang_post", KIND, "Carved longhouse post", "ground",
              "An Orang Ulu belian longhouse post (tiang) with bands of kelawit spiral relief, painted rings, a "
              "carved collar, rattan bindings and a bracket head for the beam.",
              (_P("height", "Height", 3.0, 2.0, 8.0),
               _P("diameter", "Diameter", 0.4, 0.2, 0.7, 0.02),
               _P("bands", "Carved bands", 3, 1, 8, 1, "", 0),
               _P("facets", "Facets", 8, 6, 32, 1, "", 0))),
    ds.Design("ou_salong_end_panel", KIND, "Salong end panel", "facade",
              "The painted end board of a Kayan or Kenyah salong burial vault: a symmetrical aso and kelawit "
              "scroll relief in black, white and red, with tenons below and slots for the wall planks.",
              (_P("width", "Width", 1.2, 0.6, 2.0, 0.05),
               _P("height", "Height", 1.4, 0.8, 2.2, 0.05),
               _P("relief", "Relief depth", 0.015, 0.0, 0.04, 0.005, "m", 3),
               _P("rise", "Gable rise", 0.3, 0.0, 0.6, 0.05))),
    ds.Design("ou_tall_stilt_longhouse_bay", KIND, "Tall-stilt longhouse", "ground",
              "Bays of a Kayan or Kenyah longhouse (uma) on tall belian stilts: notched cross-beams, an open "
              "platform (tanju), a wide covered gallery, family rooms and a long low ironwood-shingle roof.",
              (_P("stilt", "Stilt height", 5.0, 2.0, 9.0),
               _P("bay", "Bay width", 5.0, 3.0, 8.0),
               _P("gallery", "Gallery depth", 5.0, 3.0, 8.0),
               _P("bays", "Number of bays", 3, 1, 40, 1, "", 0))),
    ds.Design("ou_rice_barn_lepau", KIND, "Rice barn on stilts", "ground",
              "A rice barn (lepau) on stilts, each with a round wooden rat guard under the floor; plank walls, a "
              "steep layered atap roof, a small door and a notched step log.",
              (_P("width", "Plan width", 2.5, 1.5, 4.0),
               _P("length", "Plan length", 2.5, 1.5, 5.0),
               _P("stilt", "Stilt height", 1.8, 0.8, 3.0),
               _P("disc", "Disc diameter", 0.6, 0.3, 0.9, 0.05),
               _P("pitch", "Roof pitch", 45, 30, 60, 1, "°", 0))),
    ds.Design("ou_salong_mausoleum", KIND, "Salong burial vault", "ground",
              "A Kayan or Kenyah salong: a closed belian vault (shown empty) raised on carved posts, with painted "
              "end panels, a steep shingle roof with upswept eaves and aso-head horns at the ridge.",
              (_P("height", "Post height", 6.0, 2.0, 10.0),
               _P("posts", "Number of posts", 2, 1, 4, 1, "", 0),
               _P("length", "Vault length", 2.0, 1.2, 3.5),
               _P("pitch", "Roof pitch", 50, 35, 65, 1, "°", 0),
               _P("horn", "Horn height", 0.6, 0.0, 1.2, 0.05))),
    ds.Design("kelabit_batuh_narit_boulder", KIND, "Engraved boulder", "ground",
              "A Kelabit batuh narit: a big rounded boulder with a spread-limbed outline figure, spirals and "
              "curves pecked into one face.",
              (_P("length", "Length", 3.0, 1.5, 5.0),
               _P("height", "Height", 2.0, 1.0, 3.0),
               _P("groove", "Groove depth", 0.015, 0.005, 0.04, 0.005, "m", 3),
               _P("carving", "Carving size", 1.2, 0.5, 2.5))),
    ds.Design("kelabit_dolmen_batuh_nangan", KIND, "Kelabit dolmen", "ground",
              "A Kelabit dolmen (batuh nangan): a rough capstone held up on two to four upright slabs, level or "
              "tilted like Batu Ritong.",
              (_P("length", "Capstone length", 2.5, 1.5, 4.0),
               _P("support", "Support height", 1.4, 0.8, 2.2),
               _P("supports", "Supports", 3, 2, 4, 1, "", 0),
               _P("tilt", "Tilt", 0, 0, 45, 1, "°", 0))),
    ds.Design("kelabit_menhir_batuh_sinuped", KIND, "Standing stone", "ground",
              "A Kelabit standing stone (batuh sinuped): a rough tapering upright with shallow incised lines, "
              "alone or with a row of small companion stones.",
              (_P("height", "Height", 2.5, 1.0, 5.0),
               _P("width", "Width", 0.7, 0.3, 1.2, 0.05),
               _P("lean", "Lean", 0, 0, 20, 1, "°", 0),
               _P("companions", "Companion stones", 0, 0, 6, 1, "", 0))),
)
BUILDERS: dict = {}


# =========================================================================== carved beam and rafter ends
PLATE = 0.7  # the wall plate under the beam ends: its height (and most depth) in beam sections
PLATE_OVER = 0.15  # m the wall plate runs on past the outer beams
WRAPS = 3  # rattan turns binding each beam end near the wall


def beam_end_shapes(P: float, s: float) -> dict:
    """The side view of one carved beam end in (u, z): u out from the wall, z up from the beam's bottom; *P* its
    projection, *s* its section. "beam": the beam and the aso head carved on its end (a head block, a jaw running
    out to the tip and the snout curling up and back over the head); "teeth"; "tongue"; "relief": the raised lines
    cut on its sides (along the beam ending in hooks, the brow, a line down the snout's curl); "eye": (u, z, r)."""
    k = min(s, P / 1.5)  # the head's size
    body = box(0.0, 0.0, P - 0.55 * k, s)
    head = box(P - 0.95 * k, 0.0, P - 0.3 * k, s)
    jaw = Polygon([(P - 0.95 * k, 0.0), (P, 0.0), (P, 0.2 * k), (P - 0.05 * k, 0.3 * k), (P - 0.45 * k, 0.36 * k),
                   (P - 0.95 * k, 0.5 * k)])
    cx, cz, R = P - 0.42 * k, s + 0.3 * k, 0.4 * k
    path = _spiral(cx, cz, R, 0.07 * k, -0.45 * math.pi, 2.15 * math.pi, 72)
    curl = _stroke(path, 0.22 * k, 0.05 * k)
    beam = shapely.unary_union([body, head, jaw, curl]).intersection(box(0.0, -1.0, P, 10.0))
    teeth = shapely.unary_union([Polygon([(u - 0.035 * k, zb - 0.02 * k), (u + 0.035 * k, zb - 0.02 * k),
                                          (u, zb + 0.13 * k)])
                                 for u, zb in ((P - 0.1 * k, 0.3 * k), (P - 0.2 * k, 0.315 * k),
                                               (P - 0.29 * k, 0.33 * k))])
    tongue = _stroke(_spiral(P - 0.2 * k, 0.55 * k, 0.12 * k, 0.04 * k, -0.9 * math.pi, 0.3 * math.pi, 16),
                     0.06 * k, 0.03 * k)
    eu, ez, er = P - 0.68 * k, 0.58 * s, 0.12 * k
    lines = [_stroke(_spiral(cx, cz, 0.86 * R, 0.09 * k, 0.0, 1.95 * math.pi, 48), 0.04 * k, 0.018 * k),
             _stroke(_spiral(eu, ez, 0.2 * k, 0.2 * k, math.radians(15), math.radians(165), 16), 0.045 * k)]
    if P - 1.05 * k > 0.08:  # lines along the beam, ending in kelawit hooks by the head
        for zl, sgn in ((0.8 * s, -1.0), (0.2 * s, 1.0)):
            u1 = P - 1.05 * k
            hook = _spiral(u1 - 0.0, zl + sgn * 0.08 * k, 0.08 * k, 0.025 * k, -sgn * math.pi / 2,
                           -sgn * math.pi / 2 + sgn * 1.6 * math.pi, 20)
            lines.append(_stroke(np.vstack([[[0.04, zl]], hook]), 0.04 * k, 0.018 * k))
    relief = shapely.unary_union(lines).intersection(beam.buffer(-0.004))
    return {"beam": beam, "teeth": teeth.difference(beam.buffer(-0.002)).union(teeth.intersection(jaw)),
            "tongue": tongue.difference(jaw), "relief": relief, "eye": (eu, ez, er)}


def _beam_end_one(P: float, s: float) -> _Bag:
    """One carved beam end (the beam centred on x = 0) with its rattan binding and peg, in the facade's axes."""
    zb = PLATE * s
    d_plate = min(PLATE * s, 0.8 * P)
    S = beam_end_shapes(P, s)

    def yz(g):  # (u, z) -> (y, z) in the facade's axes
        return affinity.translate(affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0)), 0.0, zb)

    e = 0.004 + 0.03 * s  # how far the carved lines stand out of the sides
    bag = _Bag()
    bag.add(sw.BELIAN, _yz(yz(S["beam"]), -s / 2, s / 2), "carved ends")
    for sgn in (1.0, -1.0):  # a row of fangs along each lip
        bag.add(sw.MOTIF_WHITE, _yz(yz(S["teeth"]), *sorted((sgn * 0.47 * s, sgn * 0.32 * s))), "teeth")
    bag.add(sw.MOTIF_RED, _yz(yz(S["tongue"]), -0.12 * s, 0.12 * s), "tongue")
    rel = yz(S["relief"])
    bag.add(sw.BELIAN, _cat([_yz(rel, s / 2 - 0.001, s / 2 + e), _yz(rel, -s / 2 - e, -s / 2 + 0.001)]), "relief")
    eu, ez, er = S["eye"]
    eye = Point(-eu, zb + ez).buffer(er, 20)
    pupil = Point(-eu - 0.15 * er, zb + ez + 0.05 * er).buffer(0.45 * er, 16)
    e2 = 1.6 * e
    for sgn in (1.0, -1.0):
        x0, x1 = sorted((sgn * (s / 2 - 0.001), sgn * (s / 2 + e2)))
        bag.add(sw.MOTIF_WHITE, _yz(eye, x0, x1), "eyes")
        p0, p1 = sorted((sgn * (s / 2 + e2 - 0.001), sgn * (s / 2 + e2 + 0.004)))
        bag.add(sw.MOTIF_BLACK, _yz(pupil, p0, p1), "pupils")
    # rattan turns binding the beam just past the wall plate
    t = 0.008
    ring = box(-s / 2, zb, s / 2, zb + s).buffer(t, 6).difference(box(-s / 2, zb, s / 2, zb + s))
    u0 = min(d_plate + 0.03, max(0.02, P - 0.95 * min(s, P / 1.5) - 0.07))
    for i in range(WRAPS):
        u = u0 + i * 0.022
        bag.add(sw.RATTAN, _xz(ring, -u - 0.009, -u + 0.009), "lashings")
    # a hardwood peg driven down through the beam into the wall plate, its head standing proud
    r = 0.09 * s
    up = d_plate / 2
    z0, z1 = 0.3 * zb, zb + s
    peg = sw.lathe([(0.0, z0), (r, z0), (r, z1), (1.35 * r, z1), (1.3 * r, z1 + 0.018), (0.0, z1 + 0.026)], 14)
    bag.add(sw.BELIAN, _xf(peg, None, (0.0, -up, 0.0)), "pegs")
    return bag


def _beam_ends(m, v):
    # Ref: Kenyah and Kayan longhouses (Baram, Rejang; Sarawak Cultural Village) let the floor joists and tie
    # beams run out through the walls and carve each end into an aso (dragon-dog) head: an upturned curling snout,
    # round eyes, fangs. Joists about 0.1-0.3 m square, 0.8-3 m apart, standing 0.2-0.8 m out. The row is *width*
    # long (so it fits the wall it hangs on), its *count* beams spread evenly along it.
    P, s, Wr, n = v["projection"], v["section"], v["width"], int(round(v["count"]))
    room = Wr - s - 2 * PLATE_OVER  # from the first beam's middle to the last's
    n = max(2, min(n, int(room / (s + 0.05)) + 1))  # no closer than 5 cm apart
    sp_ = room / (n - 1)
    one = _beam_end_one(P, s)
    xs = (np.arange(n) - (n - 1) / 2) * sp_
    offsets = np.column_stack([xs, np.zeros(n), np.zeros(n)])
    for (colour, piece), vfs in one.d.items():
        m.add(colour, *_copies(_cat(vfs), offsets), piece=piece)
    # the wall plate the beams rest on, its top front edge chamfered
    d = min(PLATE * s, 0.8 * P)
    h, c = PLATE * s, 0.15 * PLATE * s
    X = (n - 1) * sp_ / 2 + s / 2 + PLATE_OVER
    plate = Polygon([(-d, 0.0), (0.0, 0.0), (0.0, h), (-d + c, h), (-d, h - c)])
    m.add(sw.BELIAN, *ds.side_profile(plate, -X, X), piece="wall plate")


BUILDERS["ou_beam_end_carving"] = _beam_ends


# =========================================================================== stones (shared)
def _rock(size, seed: int, rough: float = 0.1, boxy: float = 0.6, n_lon: int = 48, n_lat: int = 24, chips: int = 0):
    """(V, F): a rough natural stone exactly *size* (x, y, z) across, centred on the origin: a rounded box
    (*boxy*: 1 an egg, smaller squarer) dented and swollen by smooth random bumps (*rough* of its size) from the
    fixed *seed*, so it is the same stone every time; *chips* flat broken faces cut off it (split slabs)."""
    V, F = ds._ellipsoid(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, n_lon, n_lat)
    d = V / np.linalg.norm(V, axis=1)[:, None]
    p = 2.0 / boxy
    r = (np.abs(d) ** p).sum(axis=1) ** (-1.0 / p)
    rng = np.random.default_rng(seed)
    noise = np.zeros(len(d))
    for count, amp, lo, hi in ((10, rough, 0.35, 0.8), (24, 0.5 * rough, 0.15, 0.35), (48, 0.3 * rough, 0.06, 0.15),
                               (90, 0.12 * rough, 0.03, 0.06)):
        C = rng.normal(size=(count, 3))
        C /= np.linalg.norm(C, axis=1)[:, None]
        a = rng.uniform(-1.0, 1.0, count) * amp
        sig = rng.uniform(lo, hi, count)
        noise += (a * np.exp(-(1.0 - d @ C.T) / sig ** 2)).sum(axis=1)
    P = d * (r * (1.0 + noise))[:, None]
    P = P * np.asarray(size, float) / np.ptp(P, axis=0)
    for _ in range(chips):  # a flake split off: everything past a plane pressed onto it
        nrm = rng.normal(size=3) * (1.0, 1.0, 0.6)
        nrm /= np.linalg.norm(nrm)
        h = P @ nrm
        cut = h.max() - rng.uniform(0.06, 0.16) * np.ptp(h)
        P = P - np.maximum(h - cut, 0.0)[:, None] * nrm
    lo, hi = P.min(axis=0), P.max(axis=0)
    P = (P - (lo + hi) / 2) / (hi - lo) * np.asarray(size, float)
    return _outward((P, F))


def _sit(VF, z_cut_frac: float = 0.12):
    """A stone sunk a little into the ground: its bottom *z_cut_frac* flattened onto z = 0, the rest on it."""
    V, F = VF
    V = V.copy()
    lo, hi = V[:, 2].min(), V[:, 2].max()
    cut = lo + z_cut_frac * (hi - lo)
    V[:, 2] = np.maximum(V[:, 2], cut) - cut
    return V, F


def _lichen(m, VF, seed: int, count: int, size: float, up_only: bool = True):
    """Patches of lichen and moss on a stone: thin flattened lumps half sunk into its surface where it faces up."""
    V, F = VF
    t = V[F]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.maximum(area, 1e-12)[:, None]
    ok = np.flatnonzero(((nrm[:, 2] > 0.55) if up_only else (area > 0)) & (t[:, :, 2].min(axis=1) > 0.15))
    if not len(ok):
        return
    rng = np.random.default_rng(seed)
    pick = rng.choice(ok, size=min(count, len(ok)), replace=False, p=area[ok] / area[ok].sum())
    out = []
    for i in pick:
        c = t[i].mean(axis=0)
        r = size * rng.uniform(0.5, 1.2)
        lump = ds._ellipsoid(0.0, 0.0, 0.0, r, r * rng.uniform(0.6, 1.0), 0.012, 10, 4)
        R = _frame_to(nrm[i]) @ _rz(rng.uniform(0, math.pi))
        out.append(_xf(lump, R, c - 0.004 * nrm[i]))
    m.add(LICHEN, *_cat(out), piece="lichen")


# =========================================================================== the carved post
TURNS = 6  # rattan turns in each binding round the post
FOOT = 0.08  # m: the flat river stone the post stands on


def _on_prism(V, R: float, n: int, z0: float = 0.0):
    """Points (s, t, h) laid onto an n-sided upright prism (circumradius *R*, a corner at angle 0): s round its
    faces (unrolled), t up from *z0*, h out of the face. Right-handed, so closed pieces stay closed and outward."""
    V = np.asarray(V, float)
    s, t, h = V[:, 0], V[:, 1], V[:, 2]
    side = 2.0 * R * math.sin(math.pi / n)
    k = np.floor(s / side)
    f = s - k * side
    a0 = 2.0 * math.pi * k / n
    a1 = a0 + 2.0 * math.pi / n
    am = a0 + math.pi / n
    c0 = R * np.column_stack([np.cos(a0), np.sin(a0)])
    e = R * np.column_stack([np.cos(a1) - np.cos(a0), np.sin(a1) - np.sin(a0)]) / side
    xy = c0 + f[:, None] * e + h[:, None] * np.column_stack([np.cos(am), np.sin(am)])
    return np.column_stack([xy, t + z0])


def _prism_ring(R: float, n: int, z0: float, z1: float, out: float, inset: float = 0.01):
    """A band round an n-sided post of circumradius *R* standing *out* of its faces, from z0 to z1."""
    c = math.cos(math.pi / n)
    return sw.lathe([(R - inset, z0), (R + out / c, z0), (R + out / c, z1), (R - inset, z1)], n)


def _carved_bands(m, R: float, n: int, zones, depth: float, piece="spiral carving", rims="band rims",
                  paint="painted bands", black="black bands"):
    """Bands of kelawit relief round an n-sided post (circumradius *R*): each zone (z0, z1) gets a raised rim at
    top and bottom, a row of hooked double spirals between them (every other one mirrored) at three depths (the
    S-stems, their tendrils, the buds in the curls), a red painted ring above and a black one below."""
    side = 2.0 * R * math.sin(math.pi / n)
    Pm = n * side
    for z0, z1 in zones:
        bh = z1 - z0
        rh = min(0.03, 0.1 * bh)
        m.add(sw.BELIAN, *_prism_ring(R, n, z0, z0 + rh, 1.3 * depth), piece=rims)
        m.add(sw.BELIAN, *_prism_ring(R, n, z1 - rh, z1, 1.3 * depth), piece=rims)
        hin = bh - 2 * rh
        kt = int(min(14, max(3, round(Pm / (0.9 * hin)))))
        tw = Pm / kt
        w, h = 0.9 * tw, 0.86 * hin
        main, tend, buds = _kelawit(w, h)
        tile = []
        for g, dd in ((main, depth), (tend, 0.6 * depth), (buds, 1.4 * depth)):
            tile.append(_local(g, -0.002, dd))
        tile = _cat(tile)
        flip = (tile[0] * (-1.0, 1.0, 1.0) + (w, 0.0, 0.0), tile[1][:, ::-1])
        out = []
        for i in range(kt):
            V, F = flip if i % 2 else tile
            V = V + (i * tw + 0.05 * tw, z0 + rh + 0.07 * hin, 0.0)
            out.append((_on_prism(V, R, n), F))
        m.add(sw.BELIAN, *_outward(_cat(out)), piece=piece)
        ph = min(0.05, 0.4 * rh + 0.02)
        m.add(sw.MOTIF_RED, *_prism_ring(R, n, z1 + 0.012, z1 + 0.012 + ph, 0.003, 0.004), piece=paint)
        m.add(sw.MOTIF_BLACK, *_prism_ring(R, n, z0 - 0.012 - 0.5 * ph, z0 - 0.012, 0.003, 0.004), piece=black)


def _rattan_binding(m, R: float, z0: float, turns: int, piece="rattan wraps", r=0.008):
    """*turns* rattan turns wound round an upright post (radius *R* to its corners) upwards from z0."""
    one = _torus(R + r, r, 28, 8)
    m.add(sw.RATTAN, *_copies(one, [(0.0, 0.0, z0 + r + i * 2.05 * r) for i in range(turns)]), piece=piece)


def _bracket_head_shape(d: float, zt: float, H: float):
    """The front view (x, z) of a post's carved bracket head: a capital block on the shaft and two arms reaching
    out to carry the beam, each ending in a downturned aso-head scroll, with the beam's seat cut in the top."""
    xa = 0.55 * d + 0.3
    t = np.linspace(0.0, 1.0, 14)[:, None]
    p0, p1, p2 = np.array([0.45 * d, zt + 0.1]), np.array([xa - 0.1, zt + 0.12]), np.array([xa, H - 0.13])
    under = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    arm = Polygon(np.vstack([[[0.0, zt + 0.08]], under, [[xa, H], [0.0, H]]]))
    hook = _stroke(_spiral(xa - 0.02, H - 0.2, 0.11, 0.03, math.pi / 2, math.pi / 2 - 1.75 * math.pi, 36),
                   0.07, 0.025)
    half = shapely.unary_union([arm, hook])
    shape = _mirror(half).union(box(-0.6 * d, zt - 0.04, 0.6 * d, zt + 0.14))
    seat = box(-0.36 * d, H - 0.09, 0.36 * d, H + 1.0)
    return shape.difference(seat).intersection(box(-10.0, zt - 0.04, 10.0, H)), xa


def _post_head(m, d: float, zt: float, H: float, depth: float):
    """The bracket head, its carved faces and the pegs through its arms."""
    shape, xa = _bracket_head_shape(d, zt, H)
    t = 0.85 * d
    m.add(sw.BELIAN, *_xz(shape, -t / 2, t / 2), piece="bracket head")
    lines = []
    for sgn in (1.0, -1.0):  # a kelawit line along each arm and an eye by its scroll
        xs = np.linspace(0.5 * d, xa - 0.12, 12)
        zs = H - 0.07 + 0.012 * np.sin(np.linspace(0, 2 * math.pi, 12))
        hook = _spiral(xa - 0.14, H - 0.12, 0.04, 0.012, math.pi / 2, math.pi / 2 - 1.6 * math.pi, 14)
        line = _stroke(np.vstack([np.column_stack([xs, zs]), hook]), 0.022, 0.01)
        eye = Point(xa - 0.02, H - 0.2).buffer(0.03, 12).difference(Point(xa - 0.02, H - 0.2).buffer(0.014, 10))
        g = shapely.unary_union([line, eye])
        lines.append(g if sgn > 0 else affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0)))
    g = shapely.unary_union(lines).intersection(shape.buffer(-0.004))
    m.add(sw.BELIAN, *_cat([_xz(g, -t / 2 - depth, -t / 2 + 0.001), _xz(g, t / 2 - 0.001, t / 2 + depth)]),
          piece="head carving")
    pegs = [_rod((sgn * (0.5 * d + 0.07), -t / 2 - 0.025, H - 0.05), (sgn * (0.5 * d + 0.07), t / 2 + 0.025,
                                                                        H - 0.05), 0.02, 10)
            for sgn in (1.0, -1.0)]
    m.add(sw.BELIAN, *_cat(pegs), piece="pegs")


def _collar(R: float, zc: float, n: int):
    """A carved collar round the post: a fat rounded moulding between two beads (turned, *n* sides)."""
    prof = [(R - 0.01, zc), (R + 0.012, zc)]
    for a in np.linspace(-math.pi / 2, math.pi / 2, 7):  # the bottom bead
        prof.append((R + 0.012 + 0.012 * math.cos(a), zc + 0.012 + 0.012 * math.sin(a)))
    for a in np.linspace(-math.pi / 2, math.pi / 2, 11):  # the big moulding
        prof.append((R + 0.01 + 0.045 * math.cos(a), zc + 0.075 + 0.05 * math.sin(a)))
    for a in np.linspace(-math.pi / 2, math.pi / 2, 7):  # the top bead
        prof.append((R + 0.012 + 0.012 * math.cos(a), zc + 0.137 + 0.012 * math.sin(a)))
    prof.append((R - 0.01, zc + 0.149))
    return sw.lathe(prof, n)


def _tiang(m, v):
    # Ref: Orang Ulu longhouse posts (Sarawak Cultural Village; Long San, Long Apu): belian, round or octagonal,
    # 0.2-0.7 m across and 2-8 m tall, stood on a flat stone; low-relief kelawit (hooked spiral) bands, painted
    # red and black rings, a carved collar under a bracket head that seats the beam, rattan bindings.
    H, d, nb, n = v["height"], v["diameter"], int(round(v["bands"])), int(round(v["facets"]))
    R = d / 2
    HH = 0.2 + 0.4 * d  # the bracket head
    zt = H - HH
    depth = 0.004 + 0.02 * d
    rock = _rock((1.9 * d + 0.2, 1.7 * d + 0.2, 0.2), 11, 0.08, 0.7, 32, 12)
    m.add(sw.GRANITE, *_sit(rock, 0.6), piece="foot stone")
    m.add(sw.BELIAN, *sw.lathe([(0.0, FOOT), (1.06 * R, FOOT), (1.06 * R, FOOT + 0.06), (R, FOOT + 0.12),
                                (R, zt - 0.03), (0.97 * R, zt), (0.0, zt)], n), piece="post")
    zc = zt - 0.35 - 0.15 * d
    m.add(sw.BELIAN, *_collar(R, zc, max(n, 24)), piece="collar")
    wrap = TURNS * 0.0164
    _rattan_binding(m, R, zc - 0.02 - wrap, TURNS)
    _rattan_binding(m, R * 1.0, FOOT + 0.2, TURNS)
    z_lo, z_hi = FOOT + 0.2 + wrap + 0.08, zc - 0.02 - wrap - 0.08
    pitch = (z_hi - z_lo) / nb
    bh = min(0.5, 0.78 * pitch)
    zones = [(z_lo + (i + 0.5) * pitch - bh / 2, z_lo + (i + 0.5) * pitch + bh / 2) for i in range(nb)]
    _carved_bands(m, R, n, zones, depth)
    _post_head(m, d, zt, H, depth)


BUILDERS["ou_carved_tiang_post"] = _tiang


# =========================================================================== the salong's painted end panel
BOARD = 0.05  # m: the end board's thickness
PAINT = 0.003  # m: a coat of paint (the painted motif when the relief is flat)
SLOT = 0.015  # m: the slots in the board's sides the wall planks are tongued into
TENON = 0.08  # m: the tenon tongues under the board


def _bezier(p0, p1, p2, n=12):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0, float) + 2 * (1 - t) * t * np.asarray(p1, float) + t ** 2 * np.asarray(p2,
                                                                                                                  float)


def aso_face_half() -> dict:
    """The right half of the aso mask and its scrolls, drawn in a box 0.5 wide and 1 tall (x from the middle):
    "white": the carved scrolls (the eye's ring, the brow and cheek scrolls running out into kelawit spirals,
    the snout's curl, the lips with their fangs, corner tendrils, the beard curl); "red": the iris, the tongue and
    the hearts of the spirals; "black": the pupil."""
    white = [Point(0.13, 0.6).buffer(0.075, 24).difference(Point(0.13, 0.6).buffer(0.047, 24))]
    brow = np.vstack([_bezier((0.02, 0.7), (0.12, 0.81), (0.24, 0.82)),
                      _spiral(0.34, 0.82, 0.1, 0.018, math.pi, math.pi - 2.2 * math.pi, 44)[1:]])
    white.append(_stroke(brow, 0.05, 0.014))
    cheek = np.vstack([_bezier((0.05, 0.5), (0.12, 0.41), (0.22, 0.4)),
                       _spiral(0.33, 0.4, 0.11, 0.018, math.pi, 3.2 * math.pi, 44)[1:]])
    white.append(_stroke(cheek, 0.055, 0.014))
    white.append(_stroke(_spiral(0.045, 0.46, 0.035, 0.01, -math.pi / 2, 1.1 * math.pi, 20), 0.02, 0.008))
    white.append(_stroke(np.vstack([[[0.0, 0.31]], _bezier((0.1, 0.305), (0.22, 0.295), (0.27, 0.345))]), 0.022))
    white.append(_stroke(np.vstack([[[0.0, 0.2]], _bezier((0.1, 0.205), (0.22, 0.21), (0.28, 0.27))]), 0.022))
    for x, h in ((0.05, 0.035), (0.1, 0.04), (0.15, 0.035), (0.2, 0.07)):  # upper fangs
        white.append(Polygon([(x - 0.018, 0.312), (x + 0.018, 0.312), (x + 0.002, 0.31 - h)]))
    for x, h in ((0.07, 0.03), (0.13, 0.035)):  # lower teeth
        white.append(Polygon([(x - 0.014, 0.2), (x + 0.014, 0.2), (x - 0.002, 0.2 + h)]))
    lower = np.vstack([_bezier((0.33, 0.29), (0.38, 0.2), (0.42, 0.17)),
                       _spiral(0.42, 0.11, 0.06, 0.014, math.pi / 2, math.pi / 2 - 1.9 * math.pi, 30)[1:]])
    white.append(_stroke(lower, 0.026, 0.01))
    upper = np.vstack([_bezier((0.4, 0.86), (0.43, 0.9), (0.43, 0.985)),
                       _spiral(0.43, 0.94, 0.045, 0.012, math.pi / 2, math.pi / 2 + 1.8 * math.pi, 26)[1:]])
    white.append(_stroke(upper, 0.022, 0.009))
    white.append(_stroke(_spiral(0.465, 0.6, 0.032, 0.01, -math.pi / 2, -math.pi / 2 + 1.8 * math.pi, 22),
                         0.018, 0.008))
    white.append(Point(0.13, 0.6).buffer(0.1, 24).difference(Point(0.13, 0.6).buffer(0.088, 24))
                 .difference(box(0.0, 0.45, 0.07, 0.75)))  # the eye's outer ring, open towards the nose
    for cx, cz, r, a0, turn, w in ((0.25, 0.6, 0.035, -math.pi / 2, 1.7, 0.016),  # small curls filling the gaps
                                   (0.27, 0.95, 0.03, math.pi, -1.7, 0.014), (0.07, 0.88, 0.035, 0.0, 1.7, 0.016),
                                   (0.46, 0.3, 0.03, math.pi / 2, 1.7, 0.014), (0.2, 0.7, 0.022, 0.0, -1.6, 0.011),
                                   (0.47, 0.82, 0.025, math.pi, 1.6, 0.012), (0.3, 0.2, 0.028, math.pi, -1.7, 0.013)):
        white.append(_stroke(_spiral(cx, cz, r, 0.25 * r, a0, a0 + turn * math.pi, 20), w, 0.4 * w))
    white.append(_stroke(_bezier((0.0, 0.94), (0.1, 0.9), (0.16, 0.97)), 0.018, 0.01))  # the crest over the brow
    beard = np.vstack([_bezier((0.08, 0.19), (0.1, 0.12), (0.16, 0.13)),
                       _spiral(0.16, 0.08, 0.05, 0.012, math.pi / 2, math.pi / 2 - 1.9 * math.pi, 28)[1:]])
    white.append(_stroke(beard, 0.024, 0.009))
    red = [Point(0.13, 0.6).buffer(0.047, 24), affinity.scale(Point(0.0, 0.255).buffer(1.0, 24), 0.09, 0.03)]
    red += [Point(x, z).buffer(0.017, 12) for x, z in ((0.34, 0.82), (0.33, 0.4), (0.42, 0.11), (0.16, 0.08),
                                                         (0.43, 0.94))]
    black = [Point(0.13, 0.6).buffer(0.022, 16)]
    return {"white": shapely.unary_union(white), "red": shapely.unary_union(red), "black": shapely.unary_union(black)}


def _inset(pts, c):
    """The corners of the convex polygon *pts* (counter-clockwise) moved in by *c* from every edge."""
    P = np.asarray(pts, float)
    n = len(P)
    out = []
    for i in range(n):
        a, b, q = P[i - 1], P[i], P[(i + 1) % n]
        lines = []
        for p0, p1 in ((a, b), (b, q)):
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            nrm = np.array([-d[1], d[0]])  # inwards for a counter-clockwise polygon
            lines.append((p0 + c * nrm, d))
        (p, d1), (r, d2) = lines
        A = np.column_stack([d1, -d2])
        if abs(np.linalg.det(A)) < 1e-12:
            out.append(b + c * np.array([-d1[1], d1[0]]))
        else:
            t = np.linalg.solve(A, r - p)
            out.append(p + t[0] * d1)
    return np.asarray(out)


def _panel_bag(W: float, H: float, rise: float, relief: float, board="board") -> _Bag:
    """A salong end panel in a facade's axes (x across, y <= 0 towards you, z up from its bottom middle): the
    board (front edges chamfered, slots down its sides), two tenons with pegs, a raised border, the black ground
    and the symmetrical aso mask and kelawit scrolls in white, with red and black details (and a pair of spirals in
    the gable when it has one)."""
    bag = _Bag()
    gable = rise > 0.01
    pts = [(-W / 2, TENON), (W / 2, TENON), (W / 2, H - rise)] + ([(0.0, H)] if gable else []) + [(-W / 2, H - rise)]
    pts = np.asarray(pts, float)
    slot = pts.copy()
    slot[np.isclose(np.abs(slot[:, 0]), W / 2), 0] *= (W / 2 - SLOT) / (W / 2)
    c = 0.008

    def ring(p2, y):
        return np.column_stack([p2[:, 0], np.full(len(p2), y), p2[:, 1]])

    rings = [ring(_inset(pts, c), -BOARD), ring(pts, -BOARD + c), ring(pts, -0.6 * BOARD), ring(slot, -0.6 * BOARD),
             ring(slot, -0.4 * BOARD), ring(pts, -0.4 * BOARD), ring(pts, 0.0)]
    bag.add(sw.BELIAN, _loft(rings), board)
    tw = min(0.14, 0.15 * W)
    for sgn in (1.0, -1.0):
        x = sgn * 0.3 * W
        bag.add(sw.BELIAN, _boxes((x - tw / 2, -0.7 * BOARD, 0.0), (x + tw / 2, -0.3 * BOARD, TENON + 0.01)),
                "tenons")
        bag.add(sw.BELIAN, _rod((x, -0.7 * BOARD - 0.002, 0.45 * TENON), (x, -0.3 * BOARD + 0.002, 0.45 * TENON),
                                0.012, 10), "pegs")
    outline = Polygon(pts)
    bw = 0.04 + 0.04 * min(W, H)
    field = outline.buffer(-bw, join_style=2)
    D = max(relief, PAINT)
    bag.add(sw.BELIAN, _xz(outline.buffer(-0.012, join_style=2).difference(field), -BOARD - 0.7 * D, -BOARD + 0.001),
            "border")
    bag.add(sw.MOTIF_BLACK, _xz(field, -BOARD - PAINT / 2, -BOARD + 0.001), "black ground")
    fx0, fz0, fx1, _ = field.bounds
    fz1 = H - rise - bw
    fw, fh = fx1 - fx0, fz1 - fz0
    half = aso_face_half()

    def place(g):
        g = affinity.scale(g, fw, fh, origin=(0.0, 0.0)).simplify(0.0015)
        return _mirror(affinity.translate(g, 0.0, fz0)).intersection(field.buffer(-0.004))

    white, red, black = place(half["white"]), place(half["red"]), place(half["black"])
    if gable and rise > 0.12:  # a pair of kelawit spirals and a red bud in the gable
        gh = H - fz1 - bw
        r = min(0.3 * gh, 0.12 * fw)
        cz = fz1 + 0.42 * gh
        sp_ = np.vstack([_bezier((0.0, fz1 + 0.06 * gh), (0.08 * fw, fz1 + 0.1 * gh), (0.18 * fw - r, cz)),
                         _spiral(0.18 * fw, cz, r, 0.15 * r, math.pi, math.pi - 1.9 * math.pi, 30)[1:]])
        gw = _mirror(_stroke(sp_, 0.35 * r, 0.12 * r))
        white = white.union(gw.intersection(field.buffer(-0.004)))
        red = red.union(Point(0.0, fz1 + 0.5 * gh).buffer(0.3 * r, 12).intersection(field.buffer(-0.004)))
    bag.add(sw.MOTIF_WHITE, _xz(white, -BOARD - D, -BOARD + 0.001), "scrolls")
    bag.add(sw.MOTIF_RED, _xz(red.difference(white), -BOARD - 0.6 * D, -BOARD + 0.001), "red details")
    bag.add(sw.MOTIF_BLACK, _xz(black, -BOARD - D, -BOARD + 0.001), "pupils")
    return bag


def _end_panel(m, v):
    # Ref: salong end panels (the panel from a vault at the Sainsbury Centre; Sarawak Museum): a belian board about
    # 1.2 x 1.4 m and 5 cm thick, pointed top, tenon tongues below and slots for the wall planks, carved 1-2 cm deep
    # with a symmetrical aso mask among kelawit scrolls, painted black, white and red.
    _panel_bag(v["width"], v["height"], v["rise"], v["relief"]).put(m)


BUILDERS["ou_salong_end_panel"] = _end_panel


# =========================================================================== roofs, logs and horns (shared)
# a shingle: a wedge, thick at its butt and thin at its head: corners a0 (butt, on the roof), a1 (head), a2 (butt
# top), and b0..b2 the same at its other side
_WEDGE_F = np.array([[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [2, 5, 4], [2, 4, 1]],
                    np.int64)


def _wedges(u0, u1, v0, v1, t):
    """(N, 6, 3) local (u, v, n) corners of shingle wedges from u0 to u1, butt at v0 (*t* thick), head at v1."""
    z = np.zeros_like(u0)
    a = [np.column_stack([u0, v0, z]), np.column_stack([u0, v1, z]), np.column_stack([u0, v0, t])]
    b = [np.column_stack([u1, v0, z]), np.column_stack([u1, v1, z]), np.column_stack([u1, v0, t])]
    return np.stack(a + b, axis=1)


def shingle_courses(u0, u1, v0, v1, width, exposure, seed, cap=None):
    """The shingles of one roof slope in its own (u along the eave, v up the slope) as arrays (u0, u1, butt, head,
    course): courses *exposure* apart from the eave at v0 up to v1, each shingle about *width* wide (varied a
    little, joints broken from course to course, butts a little uneven), every course clipped exactly to u0..u1.
    With *cap*, shingles and courses grow so there are no more than about *cap* of them."""
    span, rise = u1 - u0, v1 - v0
    if cap and span / width * rise / exposure > cap:
        f = math.sqrt(span / width * rise / exposure / cap)
        width, exposure = width * f, exposure * f
    rng = np.random.default_rng(seed)
    n = max(2, int(math.ceil(rise / exposure)))
    exposure = rise / n
    length = min(3.0 * exposure, rise)
    out = []
    for j in range(n):
        x = u0 - (0.5 * (j % 2) + rng.uniform(0.0, 0.3)) * width
        cuts = [x]
        while x < u1:
            x += width * rng.uniform(0.75, 1.25)
            cuts.append(x)
        c = np.clip(np.asarray(cuts), u0, u1)
        a, b = c[:-1], c[1:]
        keep = b - a > 0.2 * width
        if not keep.all():  # a sliver at an end joins its neighbour
            a, b = np.r_[a[keep]], np.r_[b[keep]]
            a[0], b[-1] = u0, u1
        gap = np.minimum(0.004, 0.1 * (b - a))
        a2, b2 = a + np.where(a > u0, gap / 2, 0.0), b - np.where(b < u1, gap / 2, 0.0)
        vb = v0 + j * exposure + (rng.uniform(-0.006, 0.006, len(a)) if j else np.zeros(len(a)))
        out.append((a2, b2, vb, np.minimum(vb + length, v1 + 0.0), np.full(len(a), j)))
    return tuple(np.concatenate(k) for k in zip(*out))


def _shingle_mesh(courses, thick, to_world):
    """(V, F) of the shingle wedges of *courses*, laid by *to_world*((N, 3) local (u, v, n)) -> (N, 3)."""
    u0, u1, vb, vh, _ = courses
    P = _wedges(u0, u1, vb, vh, np.full(len(u0), thick))
    V = to_world(P.reshape(-1, 3))
    F = (_WEDGE_F[None] + 6 * np.arange(len(u0))[:, None, None]).reshape(-1, 3)
    return V, F


def _plane(O, U, Vd):
    """to_world for a flat roof slope: origin *O*, *U* along the eave, *Vd* up the slope (U x Vd its outward
    normal)."""
    O, U, Vd = (np.asarray(a, float) for a in (O, U, Vd))
    N = np.cross(U, Vd)

    def f(P):
        return O + P[:, :1] * U + P[:, 1:2] * Vd + P[:, 2:3] * N
    return f


def notched_log(p0, p1, r: float, notches: int, n: int = 14):
    """(V, F): a notched log ladder from *p0* (its foot) to *p1*: a round log of radius *r* with *notches* steps
    cut into the side that faces up (each a flat tread and a short riser), the top end rounded off."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    a = (p1 - p0) / L
    up = ds.Z - (ds.Z @ a) * a
    up /= np.linalg.norm(up)
    side = np.cross(a, up)
    depth = 0.45 * r
    ts = [0.0, 0.04]
    marks = []
    for i in range(notches):
        tc = (i + 0.8) * L / (notches + 0.4)
        c = min(0.55 * L / (notches + 0.4), 0.22)
        marks.append((tc - c, tc, tc + 0.02))
        ts += [tc - c, tc - 0.6 * c, tc - 0.25 * c, tc, tc + 0.02]
    ts += [L - 0.06, L - 0.03, L]
    ts = np.unique(np.clip(ts, 0.0, L))
    phi = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)

    def cut(t):
        for t0, t1, t2 in marks:
            if t0 <= t <= t1:
                return depth * (t - t0) / (t1 - t0)
            if t1 < t <= t2:
                return depth * (t2 - t) / (t2 - t1)
        return 0.0

    rings = []
    for t in ts:
        rr = r * (1.0 - 0.06 * t / L) * (0.75 if t >= L - 1e-9 else 0.92 if t > L - 0.04 else 1.0)
        cu, cs = rr * np.cos(phi), rr * np.sin(phi)
        cu = np.minimum(cu, rr - cut(t))
        rings.append(p0 + t * a + cu[:, None] * up + cs[:, None] * side)
    return _loft(rings)


def horn_shape(w: float, h: float):
    """The side view of a carved aso-head horn (a ridge finial), rising from (0, 0) and curling outwards (+s) at
    the top, with a tooth row inside its curl; its foot runs a little below 0 (into what it stands on) and its top
    is exactly *h*. Returns (horn, eye centre, eye radius)."""
    path = np.vstack([_bezier((0.0, -0.12), (0.02, 0.35), (0.2, 0.6)),
                      _spiral(0.36, 0.76, 0.17, 0.035, math.pi + 0.35, math.pi + 0.35 - 2.0 * math.pi, 44)[1:]])
    g = _stroke(path, 0.17, 0.045)
    teeth = shapely.unary_union([Polygon([(0.36 + 0.13 * math.cos(a) - 0.02, 0.76 + 0.13 * math.sin(a)),
                                          (0.36 + 0.13 * math.cos(a) + 0.02, 0.76 + 0.13 * math.sin(a)),
                                          (0.36 + 0.07 * math.cos(a), 0.76 + 0.07 * math.sin(a))])
                                 for a in np.radians((200, 235, 270))])
    g = shapely.unary_union([g, teeth])
    top = g.bounds[3]
    g = affinity.scale(g, w / 0.55, h / top, origin=(0.0, 0.0)).simplify(0.004 * min(w, h))
    return g, (0.12 * w / 0.55, 0.42 * h / top), 0.035 * min(w / 0.55, h / top)


def _horn(m, g, eye, er, thick, R, t, piece="horns"):
    """A horn shape *g* (drawn in (s, z)) made *thick*, its faces carrying a painted eye, turned by *R* (its s
    along the rotated x) and moved to *t*."""
    VF = _xz(g, -thick / 2, thick / 2)
    m.add(sw.BELIAN, *_xf(VF, R, t), piece=piece)
    disc = Point(*eye).buffer(er, 4)
    pupil = Point(*eye).buffer(0.45 * er, 3)
    for sgn in (1.0, -1.0):
        y0, y1 = sorted((sgn * (thick / 2 - 0.001), sgn * (thick / 2 + 0.004)))
        m.add(sw.MOTIF_WHITE, *_xf(_xz(disc, y0, y1), R, t), piece="horn eyes")
        q0, q1 = sorted((sgn * (thick / 2 + 0.003), sgn * (thick / 2 + 0.007)))
        m.add(sw.MOTIF_BLACK, *_xf(_xz(pupil, q0, q1), R, t), piece="horn pupils")


def _planks(x0, x1, width, seed, gap=0.006):
    """(starts, ends) of boards of about *width* (varied a little) covering x0..x1 with *gap* between them."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round((x1 - x0) / width)))
    w = rng.uniform(0.8, 1.2, n)
    cuts = x0 + np.r_[0.0, np.cumsum(w)] / w.sum() * (x1 - x0)
    a, b = cuts[:-1].copy(), cuts[1:].copy()
    a[1:] += gap / 2
    b[:-1] -= gap / 2
    return a, b


# =========================================================================== the tall-stilt longhouse bay
ROWS = 6  # rows of stilts across the house: platform edge, gallery front, gallery middle, front wall, rooms, back
POST = 0.4  # m: a stilt's diameter at its foot
GABLE_OVER = 0.8  # m the roof runs out past each end of the house
JOIST, PLANK = 0.16, 0.04
FLOOR = JOIST + PLANK  # m: the floor's top over the stilts' tops (joists on the cross beams, planks on them)
PLATFORM = 3.0  # m: the open front platform (tanju)
ROOMS = 6.0  # m: the family rooms (bilik) behind the gallery
WALL_H = 2.4  # m: the walls (the gallery's eave)
EAVE = 1.2  # m: the roof's overhang past the gallery front and the back wall
PITCH = 24.0  # degrees: the long, low roof


def _wall_boards(x0, x1, y, z0, z1, seed, thick=0.03, width=0.26, top=None):
    """Upright wall boards from x0 to x1 standing in the plane y (*thick* through), z0 up to z1 (or to *top*(x)
    for each board's two edges, a gable)."""
    a, b = _planks(x0, x1, width, seed)
    n = len(a)
    lo = np.column_stack([a, np.full(n, y - thick / 2), np.full(n, z0)])
    hi = np.column_stack([b, np.full(n, y + thick / 2), np.full(n, z1)])
    if top is None:
        return _boxes(lo, hi)
    P = lo[:, None, :] + _BITS[None] * (hi - lo)[:, None, :]
    P[:, 4:, 2] = np.where(_BITS[4:, 0] > 0, top(b)[:, None], top(a)[:, None])
    return _hexes(P)


def _end_boards(y0, y1, x, z0, top, seed, thick=0.03, width=0.26):
    """Upright boards in the plane x from y0 to y1, z0 up to *top*(y) at each board's edges (an end wall)."""
    a, b = _planks(y0, y1, width, seed)
    n = len(a)
    lo = np.column_stack([np.full(n, x - thick / 2), a, np.full(n, z0)])
    hi = np.column_stack([np.full(n, x + thick / 2), b, np.full(n, z0 + 1.0)])
    ta, tb = top(a), top(b)
    keep = np.minimum(ta, tb) > z0 + 0.03  # no boards where the gable comes down to nothing
    lo, hi, ta, tb = lo[keep], hi[keep], ta[keep], tb[keep]
    P = lo[:, None, :] + _BITS[None] * (hi - lo)[:, None, :]
    P[:, 4:, 2] = np.where(_BITS[4:, 1] > 0, tb[:, None], ta[:, None])
    return _hexes(P)


def _longhouse(m, v):
    # Ref: Kayan and Kenyah longhouses (Uma Bawang, Long Liam, Long San; Sarawak Cultural Village): belian stilts
    # 0.3-0.5 m thick standing 2-9 m (accounts give up to 30 ft), cross beams mortised through them, floor joists
    # about 0.6 m apart under broad planks, an open front platform (tanju) of split bamboo, a covered gallery
    # (dalem / use) 3-8 m deep, family rooms behind a plank wall with one door to each, a long low roof of belian
    # shingles (about 57 x 7.5 cm) with deep eaves and carved finials at the gable ends; notched log ladders.
    S, bay, G, nb = v["stilt"], v["bay"], v["gallery"], int(round(v["bays"]))
    L = nb * bay
    T = PLATFORM + G + ROOMS
    y0 = -T / 2
    yg, yw, yb = y0 + PLATFORM, y0 + PLATFORM + G, y0 + T
    xs = -L / 2 + bay * np.arange(nb + 1)
    rows = np.array([y0 + 0.25, yg, yg + G / 2, yw, yw + ROOMS / 2, yb - 0.25])
    fz = S + FLOOR  # the floor's top
    E = fz + WALL_H  # the eaves' plates
    r = POST / 2
    rng = np.random.default_rng(41)
    # stilts: round belian, swelling a little at the foot, tapering to the mortise at the top
    stilts = []
    for x in xs:
        for y in rows:
            k = rng.uniform(0.86, 0.94)
            stilts.append(_xf(sw.lathe([(0.0, 0.0), (r, 0.0), (r, 0.35), (0.97 * r, 0.6), (k * r, S - 0.05),
                                        (0.95 * k * r, S), (0.0, S)], 16), None, (x, y, 0.0)))
    m.add(sw.BELIAN, *_cat(stilts), piece="posts")
    CB = 0.28
    m.add(sw.BELIAN, *_boxes([(x - 0.1, y0 - 0.15, S - CB) for x in xs], [(x + 0.1, yb + 0.15, S) for x in xs]),
          piece="cross beams")
    pegs = [_rod((x - r - 0.06, y, S - CB / 2), (x + r + 0.06, y, S - CB / 2), 0.025, 8) for x in xs for y in rows]
    m.add(sw.BELIAN, *_cat(pegs), piece="pegs")
    zt = 0.45 * S
    m.add(sw.BELIAN, *_boxes([(-L / 2 - 0.35, y - 0.08, zt - 0.1) for y in rows[[0, 3, 5]]],
                             [(L / 2 + 0.35, y + 0.08, zt + 0.1) for y in rows[[0, 3, 5]]]), piece="tie beams")
    bands = [_xf(sw.lathe([(r - 0.02, zt - 0.16), (r + 0.012, zt - 0.16), (r + 0.012, zt - 0.11),
                           (r - 0.02, zt - 0.11)], 16), None, (x, y, 0.0)) for x in xs for y in rows[[0, 3, 5]]]
    m.add(sw.RATTAN, *_cat(bands), piece="lashings")
    braces = []
    for i in range(nb):
        for y in rows[[0, 5]]:
            for (xa, za), (xb, zb) in (((xs[i], 0.12 * S), (xs[i + 1], zt - 0.12)),
                                       ((xs[i + 1], 0.12 * S), (xs[i], zt - 0.12))):
                p, q = np.array([xa, y, za]), np.array([xb, y, zb])
                d = (q - p) / np.linalg.norm(q - p)
                braces.append(_oboxes((p + q) / 2, d, ds.Y, (np.linalg.norm(q - p) / 2, 0.05, 0.06)))
    m.add(sw.BELIAN, *_cat(braces), piece="braces")
    # joists along the house on the cross beams, and an edge log along the platform's front
    jy = np.linspace(y0 + 0.06, yb - 0.06, max(3, int(math.ceil(T / 0.6)) + 1))
    m.add(sw.BELIAN, *_boxes([(-L / 2 - 0.35, y - 0.05, S) for y in jy], [(L / 2 + 0.35, y + 0.05, S + JOIST)
                                                                         for y in jy]), piece="joists")
    # the floor: broad planks across the joists over the gallery and the rooms (the rooms' floor is the same)
    a, b = _planks(-L / 2 - 0.3, L / 2 + 0.3, 0.3, 42, 0.008)
    m.add(sw.TIMBER_LIGHT, *_boxes(np.column_stack([a, np.full(len(a), yg), np.full(len(a), S + JOIST)]),
                                   np.column_stack([b, np.full(len(a), yb), np.full(len(a), fz)])), piece="floor")
    # the platform: split bamboo slats with gaps between them
    wslat = max(0.07, (L + 0.6) / 2500)
    a, b = _planks(-L / 2 - 0.3, L / 2 + 0.3, wslat + 0.02, 43, 0.02)
    m.add(sw.BAMBOO, *_boxes(np.column_stack([a, np.full(len(a), y0), np.full(len(a), S + JOIST)]),
                             np.column_stack([b, np.full(len(a), yg), np.full(len(a), S + JOIST + 0.03)])),
          piece="platform")
    # upright posts over the floor (the gallery front, the front wall, the back wall) and the plates on them
    wp = [((x - 0.09, y - 0.09, fz), (x + 0.09, y + 0.09, E - 0.18)) for x in xs for y in (yg, yw, yb)]
    m.add(sw.BELIAN, *_boxes(*zip(*wp)), piece="wall posts")
    m.add(sw.BELIAN, *_boxes([(-L / 2 - 0.2, y - 0.1, E - 0.18) for y in (yg, yw, yb)],
                             [(L / 2 + 0.2, y + 0.1, E) for y in (yg, yw, yb)]), piece="wall plates")
    # the gallery's railing towards the platform, open in the middle of each bay
    rail = []
    for i in range(nb):
        xa, xb = xs[i] + 0.09, xs[i + 1] - 0.09
        xm = (xa + xb) / 2
        for p, q in ((xa, xm - 0.55), (xm + 0.55, xb)):
            if q - p < 0.2:
                continue
            rail.append(_boxes([(p, yg - 0.05, fz + 0.85), (p, yg - 0.04, fz + 0.08)],
                               [(q, yg + 0.05, fz + 0.93), (q, yg + 0.04, fz + 0.15)]))
            nbal = max(1, int((q - p) / 0.15))
            bx = np.linspace(p + 0.06, q - 0.06, nbal)
            rail.append(_boxes(np.column_stack([bx - 0.025, np.full(nbal, yg - 0.025), np.full(nbal, fz + 0.15)]),
                               np.column_stack([bx + 0.025, np.full(nbal, yg + 0.025), np.full(nbal, fz + 0.85)])))
        for xp in (xm - 0.6, xm + 0.55):  # the posts either side of the opening
            rail.append(_boxes((xp, yg - 0.06, fz), (xp + 0.05, yg + 0.06, fz + 1.05)))
    m.add(sw.BELIAN, *_cat(rail), piece="railing")
    # the front wall of the rooms, with a door in each bay, and the back wall
    dw, dh = 0.85, 1.85
    walls, frames, doors, carv = [], [], [], []
    main, tend, buds = _kelawit(0.55, 0.9)
    motif = _cat([_xz(g.simplify(0.004), -0.006, 0.001) for g in (main, tend, buds)])
    for i in range(nb):
        xa, xb = xs[i] + 0.09, xs[i + 1] - 0.09
        xm = (xa + xb) / 2
        d0, d1 = xm - dw / 2 - 0.08, xm + dw / 2 + 0.08
        walls.append(_wall_boards(xa, d0, yw, fz, E - 0.18, 100 + i))
        walls.append(_wall_boards(d1, xb, yw, fz, E - 0.18, 200 + i))
        walls.append(_wall_boards(d0, d1, yw, fz + dh + 0.2, E - 0.18, 300 + i))
        walls.append(_wall_boards(xa, xb, yb, fz, E - 0.18, 400 + i))
        frames.append(_boxes([(d0, yw - 0.05, fz), (d1 - 0.08, yw - 0.05, fz), (d0, yw - 0.05, fz + dh + 0.1),
                              (d0 + 0.08, yw - 0.06, fz)],
                             [(d0 + 0.08, yw + 0.05, fz + dh + 0.2), (d1, yw + 0.05, fz + dh + 0.2),
                              (d1, yw + 0.05, fz + dh + 0.2), (d1 - 0.08, yw + 0.06, fz + 0.1)]))
        doors.append(_boxes((xm - dw / 2, yw - 0.02, fz + 0.1), (xm + dw / 2, yw + 0.02, fz + dh + 0.1)))
        carv.append(_xf(motif, None, (xm - 0.275, yw - 0.02, fz + 0.55)))
    for i in range(1, nb):  # the partitions between the rooms
        walls.append(_end_boards(yw + 0.05, yb - 0.05, xs[i], fz, lambda y: np.full(len(y), E - 0.18), 500 + i))
    m.add(sw.BELIAN, *_cat(frames), piece="door frames")
    m.add(sw.TIMBER_LIGHT, *_cat(doors), piece="doors")
    m.add(sw.BELIAN, *_cat(carv), piece="door carving")
    # the roof: rafters from the eaves to the ridge, purlins across them, belian shingles, the ridge, barge boards
    p = math.radians(PITCH)
    tp = math.tan(p)
    yr = (yg + yb) / 2
    zr = E + (yr - yg) * tp  # the ridge (the rafters' top line)

    def under(y):  # the rafters' top over y
        return E + ((yr - yg) - np.abs(np.asarray(y, float) - yr)) * tp

    for k, x in enumerate((-L / 2, L / 2)):  # the end walls: the rooms' walls and the gable over the gallery
        walls.append(_end_boards(yw, yb, x, fz, lambda y: under(y) - 0.12, 600 + k))
        walls.append(_end_boards(yg, yw, x, E, lambda y: under(y) - 0.12, 700 + k))
    m.add(sw.BELIAN, *_cat(walls), piece="walls")
    X = L / 2 + GABLE_OVER
    ye0, ye1 = yg - EAVE, yb + EAVE
    zeave = E - EAVE * tp
    slope_len = (yr - ye0) / math.cos(p)
    nr = int(math.ceil(2 * X / 0.9)) + 1
    rx = np.linspace(-X + 0.06, X - 0.06, nr)
    rafters, purlins = [], []
    for sgn, ye in ((-1.0, ye0), (1.0, ye1)):
        d = np.array([0.0, -sgn * math.cos(p), math.sin(p)])  # up the slope
        nrm = np.array([0.0, sgn * math.sin(p), math.cos(p)])  # out of it
        base = np.array([0.0, ye, zeave])
        c = base + d * slope_len / 2 - nrm * 0.07
        rafters.append(_oboxes(np.column_stack([rx, np.full(nr, c[1]), np.full(nr, c[2])]), d, ds.X if sgn > 0 else
                               -ds.X, (slope_len / 2, 0.04, 0.07)))
        npur = max(2, int(slope_len / 0.7))
        for s in np.linspace(0.25, slope_len - 0.2, npur):
            q = base + d * s + nrm * 0.025
            purlins.append(_oboxes(q, ds.X, np.cross(nrm, ds.X), (X, 0.025, 0.03)))
    m.add(sw.BELIAN, *_cat(rafters), piece="rafters")
    m.add(sw.BELIAN, *_cat(purlins), piece="purlins")
    m.add(sw.BELIAN, *_boxes((-X, yr - 0.09, zr - 0.32), (X, yr + 0.09, zr - 0.06)), piece="ridge beam")
    # the shingles, course by course from the eaves up to the ridge
    cap = 2700 * min(3.6, math.sqrt(max(1.0, L / 15.0)))  # a long house gets bigger shingles, not millions
    sh = []
    for sgn, ye in ((-1.0, ye0), (1.0, ye1)):
        d = np.array([0.0, -sgn * math.cos(p), math.sin(p)])
        U = ds.X if sgn < 0 else -ds.X
        O = np.array([0.0, ye, zeave]) + np.cross(U, d) * 0.05
        crs = shingle_courses(-X, X, 0.0, slope_len - 0.02, 0.13, 0.19, 50 + int(sgn > 0), cap)
        sh.append(_shingle_mesh(crs, 0.024, _plane(O, U, d)))
    m.add(sw.BELIAN, *_cat(sh), piece="shingle roof")
    # the ridge: two capping boards over the top courses and a round ridge roll on them
    caps = []
    for sgn in (-1.0, 1.0):
        d = np.array([0.0, -sgn * math.cos(p), math.sin(p)])
        nrm = np.array([0.0, sgn * math.sin(p), math.cos(p)])
        c = np.array([0.0, yr, zr]) - d * 0.17 + nrm * 0.1
        caps.append(_oboxes(c, ds.X, d, (X + 0.02, 0.18, 0.015)))
    caps.append(_rod((-X - 0.04, yr, zr + 0.13), (X + 0.04, yr, zr + 0.13), 0.06, 12))
    m.add(sw.BELIAN, *_cat(caps), piece="ridge")
    # barge boards up the gable edges, and carved aso horns crossing over each ridge end
    barge = []
    for x in (-X, X):
        for sgn, ye in ((-1.0, ye0), (1.0, ye1)):
            d = np.array([0.0, -sgn * math.cos(p), math.sin(p)])
            nrm = np.array([0.0, sgn * math.sin(p), math.cos(p)])
            c = np.array([x, ye, zeave]) + d * slope_len / 2 + nrm * 0.02
            barge.append(_oboxes(c, d, nrm, (slope_len / 2, 0.15, 0.025)))
    m.add(sw.BELIAN, *_cat(barge), piece="barge boards")
    g, eye, er = horn_shape(0.55, 1.1)
    for x in (-X, X):
        for sgn in (-1.0, 1.0):  # each horn grows out of one barge board and leans out over the other side
            R = _rz(math.pi / 2 if sgn > 0 else -math.pi / 2)
            _horn(m, g, eye, er, 0.06, R, (x, yr - sgn * 0.12, zr - 0.1), "finials")
    # the notched log ladder up to the platform, and a bamboo handrail pole beside it
    run = 0.45 * fz
    lad = notched_log((0.0, y0 - run, 0.0), (0.0, y0 + 0.05, fz + 0.45), 0.15,
                      max(3, int(round((fz + 0.45) / 0.34))), 10)
    m.add(sw.BELIAN, *lad, piece="ladder")
    m.add(sw.BAMBOO, *_bamboo_pole((0.45, y0 - run - 0.1, 0.0), (0.45, y0 + 0.05, fz + 1.0), 0.03, 8, 0.5),
          piece="handrail")


BUILDERS["ou_tall_stilt_longhouse_bay"] = _longhouse


# =========================================================================== thatch (shared)
def thatch_courses(u0, u1, length, exposure, thick, seed, to_world, eave_thick=2.2):
    """(V, F) of a slope of atap thatch in courses: each row of palm-leaf panels a slab *thick* thick and about 3
    exposures long, its lower edge ragged with leaf tips (a little different each time from *seed*), its lower end
    lifted so it lies over the row below; the eave row thicker. *length*: the slope from the eave (v = 0) up; laid by
    *to_world*((N, 3) local (u, v, n))."""
    rng = np.random.default_rng(seed)
    n = max(2, int(math.ceil(length / exposure)))
    exposure = length / n
    lc = min(3.0 * exposure, length)
    out = []
    for j in range(n):
        vb = j * exposure
        top = min(vb + lc, length + 0.02)
        k = max(8, int((u1 - u0) / 0.06))
        us = np.linspace(u0, u1, k + 1)
        tips = -rng.uniform(0.0, 0.035, k + 1) - 0.025 * (np.arange(k + 1) % 2)
        tips[[0, -1]] = 0.0
        ring = np.vstack([np.column_stack([us, vb + tips]), np.column_stack([us[::-1], np.full(k + 1, top)])])
        t = thick * (eave_thick if j == 0 else rng.uniform(0.9, 1.1))
        V, F = ds.extrude(Polygon(ring), ds.X, ds.Y, 0.0, t)
        lift = 0.0 if j == 0 else 0.8 * thick
        V = V.copy()
        V[:, 2] += lift * np.clip(1.0 - (V[:, 1] - vb) / (top - vb), 0.0, 1.0)
        out.append((to_world(V), F))
    return _cat(out)


def _bamboo_pole(p0, p1, r, n=10, node=0.4):
    """(V, F): a bamboo pole from p0 to p1, swelling into a node ring every *node* metres (one closed piece)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    prof = [(0.0, 0.0), (r, 0.0)]
    for t in np.arange(node / 2, L - 0.05, node):
        prof += [(r, t - 0.014), (1.16 * r, t - 0.004), (1.16 * r, t + 0.004), (r, t + 0.014)]
    prof += [(r, L), (0.0, L)]
    return _along(sw.lathe(prof, n), p0, p1)


# =========================================================================== the rice barn
BARN_OVER = 0.5  # m: the roof's overhang past the long walls
BARN_GABLE = 0.4  # m: ... and past the gable walls
DISC_T = 0.035  # m: a rat guard's thickness (the Penn Museum's is 3.5 cm thick, 61 cm across)
CAP = 0.1  # m: the stilts' tenons stand this far over the discs to the sills
THATCH = 0.03  # m: one row of thatch
THATCH_RISE = 0.085  # m the thatch's height comes to over its slope's rise (rows over the ridge, tips at the eave)


def _rat_guard(R: float, z: float):
    """A round wooden rat guard sitting on a stilt's top at *z*: a disc *R* in radius with a hole for the tenon,
    flat in the middle and curving down to a drooping lip at its edge, so a rat cannot climb round it."""
    rin, lip = 0.055, min(0.05, 0.12 * R)
    r = np.linspace(0.6 * R, R, 8)
    f = ((r - 0.6 * R) / (0.4 * R)) ** 2
    top = [(rr, z + DISC_T - lip * ff) for rr, ff in zip(r, f)]
    bot = [(0.6 * R + (rr - 0.6 * R) * (R - 0.012 - 0.6 * R) / (0.4 * R), z - lip * ff) for rr, ff in zip(r, f)]
    prof = [(rin, z), (0.6 * R, z)] + bot[1:] + [(R, z - lip + 0.004), (R, top[-1][1])] + top[::-1][1:] + \
        [(rin, z + DISC_T)]
    return sw.lathe(prof, 32)


def _rice_barn(m, v):
    # Ref: Kelabit (Bario, Pa' Lungan), Kenyah-Kayan (Baram) and Bidayuh (Padawan, Serian) rice barns: a closed
    # plank hut about 1.5-4 x 1.5-5 m on 4-6 stilts 0.8-3 m tall, a round wooden rat guard on each stilt just under
    # the floor (Penn Museum: 61 cm across, 3.5 cm thick, a hole for the stilt's tenon), a steep atap roof with a
    # deep overhang, a small raised door and a removable notched step log.
    W, Lg, S, D, pitch = v["width"], v["length"], v["stilt"], v["disc"], v["pitch"]
    p = math.radians(pitch)
    xs = (-(W / 2 - 0.12), W / 2 - 0.12)
    ys = (-(Lg / 2 - 0.12), 0.0, Lg / 2 - 0.12) if Lg > 3.5 else (-(Lg / 2 - 0.12), Lg / 2 - 0.12)
    rs = 0.08
    stilts, guards, tenons = [], [], []
    for x in xs:
        for y in ys:
            stilts.append(_xf(sw.lathe([(0.0, 0.0), (rs, 0.0), (rs, 0.25), (0.92 * rs, S), (0.0, S)], 12), None,
                              (x, y, 0.0)))
            guards.append(_xf(_rat_guard(D / 2, S), None, (x, y, 0.0)))
            tenons.append(_xf(sw.lathe([(0.0, S - 0.02), (0.05, S - 0.02), (0.05, S + DISC_T + CAP),
                                        (0.0, S + DISC_T + CAP)], 12), None, (x, y, 0.0)))
    m.add(sw.BELIAN, *_cat(stilts), piece="stilts")
    m.add(sw.TIMBER_LIGHT, *_cat(guards), piece="rat guards")
    m.add(sw.BELIAN, *_cat(tenons), piece="tenons")
    z0 = S + DISC_T + CAP  # the sills' bottom
    frame = [_boxes((x - 0.07, -Lg / 2 - 0.12, z0), (x + 0.07, Lg / 2 + 0.12, z0 + 0.16)) for x in xs]
    jy = np.linspace(-Lg / 2 + 0.05, Lg / 2 - 0.05, max(3, int(Lg / 0.45) + 1))
    frame.append(_boxes([(-W / 2 - 0.06, y - 0.04, z0 + 0.16) for y in jy],
                        [(W / 2 + 0.06, y + 0.04, z0 + 0.26) for y in jy]))
    m.add(sw.BELIAN, *_segmented(_cat(frame), 0.5), piece="floor frame")
    fz = z0 + 0.29
    a, b = _planks(-W / 2 + 0.03, W / 2 - 0.03, 0.22, 61, 0.005)
    m.add(sw.TIMBER_LIGHT, *_segmented(_boxes(
        np.column_stack([a, np.full(len(a), -Lg / 2 + 0.03), np.full(len(a), z0 + 0.26)]),
        np.column_stack([b, np.full(len(a), Lg / 2 - 0.03), np.full(len(a), fz)])), 0.5), piece="floor")
    WH = fz + 1.55  # the walls' top (the plates)
    t = 0.025
    walls = [_end_boards(-Lg / 2 + t, Lg / 2 - t, x, z0 + 0.12, lambda y: np.full(len(y), WH), 62 + k, t, 0.24)
             for k, x in enumerate((-W / 2 + t / 2, W / 2 - t / 2))]
    dw, dh, dz = 0.55, 0.85, fz + 0.25  # the door: its width, height and sill
    walls.append(_wall_boards(-W / 2, -dw / 2 - 0.05, -Lg / 2 + t / 2, z0 + 0.12, WH, 64, t, 0.24))
    walls.append(_wall_boards(dw / 2 + 0.05, W / 2, -Lg / 2 + t / 2, z0 + 0.12, WH, 65, t, 0.24))
    walls.append(_wall_boards(-dw / 2 - 0.05, dw / 2 + 0.05, -Lg / 2 + t / 2, z0 + 0.12, dz - 0.06, 66, t, 0.24))
    walls.append(_wall_boards(-dw / 2 - 0.05, dw / 2 + 0.05, -Lg / 2 + t / 2, dz + dh + 0.06, WH, 67, t, 0.24))
    walls.append(_wall_boards(-W / 2, W / 2, Lg / 2 - t / 2, z0 + 0.12, WH, 68, t, 0.24))
    m.add(sw.BELIAN, *_segmented(_cat(walls), 0.5), piece="walls")
    # battens over the joints outside, the corner posts and the plates
    bat = []
    for x in (-W / 2, W / 2):
        a, _ = _planks(-Lg / 2 + t, Lg / 2 - t, 0.24, 62 + (x > 0), 0.006)
        sg = 1.0 if x > 0 else -1.0
        bat.append(_boxes(np.column_stack([np.full(len(a) - 1, x if sg > 0 else x - 0.015), a[1:] - 0.03,
                                           np.full(len(a) - 1, z0 + 0.14)]),
                          np.column_stack([np.full(len(a) - 1, x + 0.015 if sg > 0 else x), a[1:] + 0.03,
                                           np.full(len(a) - 1, WH - 0.02)])))
    m.add(sw.BELIAN, *_segmented(_cat(bat), 0.5), piece="battens")
    m.add(sw.BELIAN, *_boxes([(x - 0.05, y - 0.05, z0 + 0.16) for x in (-W / 2 + 0.08, W / 2 - 0.08)
                              for y in (-Lg / 2 + 0.08, Lg / 2 - 0.08)],
                             [(x + 0.05, y + 0.05, WH) for x in (-W / 2 + 0.08, W / 2 - 0.08)
                              for y in (-Lg / 2 + 0.08, Lg / 2 - 0.08)]), piece="wall posts")
    m.add(sw.BELIAN, *_boxes([(x - 0.06, -Lg / 2, WH) for x in (-W / 2 + 0.06, W / 2 - 0.06)],
                             [(x + 0.06, Lg / 2, WH + 0.1) for x in (-W / 2 + 0.06, W / 2 - 0.06)]),
          piece="wall plates")
    # the door: a frame with a raised sill, a plank leaf with two battens, a wooden turn-button latch
    yf = -Lg / 2
    m.add(sw.BELIAN, *_boxes([(-dw / 2 - 0.05, yf - 0.03, dz - 0.06), (dw / 2, yf - 0.03, dz - 0.06),
                              (-dw / 2 - 0.05, yf - 0.03, dz + dh), (-dw / 2 - 0.08, yf - 0.035, dz - 0.09)],
                             [(-dw / 2, yf + 0.03, dz + dh + 0.06), (dw / 2 + 0.05, yf + 0.03, dz + dh + 0.06),
                              (dw / 2 + 0.05, yf + 0.03, dz + dh + 0.06), (dw / 2 + 0.08, yf + 0.035, dz)]),
          piece="door frame")
    leaf = [_boxes((-dw / 2, yf - 0.012, dz), (dw / 2, yf + 0.012, dz + dh)),
            _boxes([(-dw / 2 + 0.04, yf - 0.03, dz + 0.12), (-dw / 2 + 0.04, yf - 0.03, dz + dh - 0.2)],
                   [(dw / 2 - 0.04, yf - 0.012, dz + 0.2), (dw / 2 - 0.04, yf - 0.012, dz + dh - 0.12)])]
    m.add(sw.TIMBER_LIGHT, *_cat(leaf), piece="door")
    m.add(sw.BELIAN, *_cat([_rod((dw / 2 + 0.02, yf - 0.03, dz + dh / 2), (dw / 2 + 0.02, yf - 0.06, dz + dh / 2),
                                 0.012, 8),
                            _boxes((dw / 2 - 0.02, yf - 0.075, dz + dh / 2 - 0.06),
                                   (dw / 2 + 0.06, yf - 0.06, dz + dh / 2 + 0.06))]), piece="latch")
    # the roof: crossed rafter pairs lashed at the ridge, bamboo purlins, rows of atap thatch, the ridge
    tp = math.tan(p)
    Y = Lg / 2 + BARN_GABLE
    xe = W / 2 + BARN_OVER
    ze = WH + 0.1 - BARN_OVER * tp  # the rafters' top at the eave
    zr = WH + 0.1 + (W / 2) * tp  # ... at the ridge
    slope = xe / math.cos(p)
    ry = np.linspace(-Y + 0.05, Y - 0.05, max(3, int(2 * Y / 0.55) + 1))
    rafters, lash, purl = [], [], []
    for sgn in (-1.0, 1.0):
        d = np.array([-sgn * math.cos(p), 0.0, math.sin(p)])  # up the slope
        nrm = np.array([sgn * math.sin(p), 0.0, math.cos(p)])
        base = np.array([sgn * xe, 0.0, ze])
        L = slope + 0.28  # running past the ridge so the pairs cross
        c = base + d * L / 2 - nrm * 0.04
        rafters.append(_oboxes(np.column_stack([np.full(len(ry), c[0]), ry, np.full(len(ry), c[2])]), d,
                               ds.Y * sgn, (L / 2, 0.03, 0.04)))
        for s in np.arange(0.12, slope - 0.05, 0.28):
            q = base + d * s + nrm * 0.018
            purl.append(_bamboo_pole(q + (0.0, -Y, 0.0), q + (0.0, Y, 0.0), 0.02, 8, 0.45))
    for y in ry:  # rattan turns where each pair crosses
        ring = _xf(_torus(0.075, 0.007, 16, 6), _rx(math.pi / 2), (0.0, 0.0, 0.0))
        for k in range(3):
            lash.append(_xf(ring, None, (0.0, y - 0.016 + 0.016 * k, zr - 0.03)))
    m.add(sw.BELIAN, *_segmented(_cat(rafters), 0.5), piece="rafters")
    m.add(sw.BAMBOO, *_cat(purl), piece="purlins")
    m.add(sw.RATTAN, *_cat(lash), piece="lashings")
    th = []
    for sgn in (-1.0, 1.0):
        d = np.array([-sgn * math.cos(p), 0.0, math.sin(p)])
        U = ds.Y * (-sgn)
        O = np.array([sgn * xe, 0.0, ze]) + np.cross(U, d) * 0.045
        th.append(thatch_courses(-Y, Y, slope - 0.02, 0.13, THATCH, 70 + int(sgn > 0), _plane(O, U, d)))
    m.add(sw.ATAP, *_cat(th), piece="thatch roof")
    # the ridge: a thatch cap over the top rows, a bamboo ridge pole and crossed bamboo pins holding it
    caps = []
    for sgn in (-1.0, 1.0):
        d = np.array([-sgn * math.cos(p), 0.0, math.sin(p)])
        nrm = np.array([sgn * math.sin(p), 0.0, math.cos(p)])
        c = np.array([0.0, 0.0, zr]) - d * 0.16 + nrm * 0.12
        caps.append(_oboxes(c, ds.Y, d, (Y + 0.02, 0.2, 0.03)) if sgn < 0 else _oboxes(c, -ds.Y, d,
                                                                                       (Y + 0.02, 0.2, 0.03)))
    m.add(sw.ATAP, *_cat(caps), piece="ridge")
    zt = zr + 0.2
    m.add(sw.BAMBOO, *_bamboo_pole((0.0, -Y - 0.1, zt), (0.0, Y + 0.1, zt), 0.04, 10, 0.4), piece="ridge pole")
    pins = []
    for y in np.linspace(-Y + 0.2, Y - 0.2, max(2, int(2 * Y / 0.6) + 1)):
        for sgn in (-1.0, 1.0):
            pins.append(_rod((-sgn * 0.25, y, zt - 0.22), (sgn * 0.06, y, zt + 0.12), 0.012, 6))
    m.add(sw.BAMBOO, *_cat(pins), piece="ridge pins")
    # the gables: bark sheets closing the triangles over the end walls, and barge boards up their edges
    def roof_at(x):
        return WH + 0.1 + (W / 2 - np.abs(np.asarray(x, float))) * tp - 0.06

    gab = [_wall_boards(-W / 2, W / 2, y, WH, WH + 1.0, 69 + k, 0.02, 0.4, top=roof_at)
           for k, y in enumerate((-Lg / 2 + 0.03, Lg / 2 - 0.03))]
    m.add(sw.BARK, *_cat(gab), piece="gables")
    barge = []
    for y in (-Y, Y):
        for sgn in (-1.0, 1.0):
            d = np.array([-sgn * math.cos(p), 0.0, math.sin(p)])
            nrm = np.array([sgn * math.sin(p), 0.0, math.cos(p)])
            c = np.array([sgn * xe, y, ze]) + d * (slope + 0.2) / 2 + nrm * 0.04
            barge.append(_oboxes(c, d, nrm, ((slope + 0.2) / 2, 0.12, 0.02)))
    m.add(sw.BELIAN, *_segmented(_cat(barge), 0.5), piece="barge boards")
    # the removable notched step log up to the door
    climb = dz
    run = 0.4 * climb + 0.2
    lg = notched_log((0.0, yf - 0.06 - run, 0.0), (0.0, yf - 0.06, dz + 0.05), 0.1, max(2, int(round(climb / 0.3))))
    m.add(sw.BELIAN, *lg, piece="step log")


BUILDERS["ou_rice_barn_lepau"] = _rice_barn


# =========================================================================== the salong burial vault
VAULT_W, VAULT_H = 1.2, 1.3  # m: the vault's width (across) and the height of its walls
SALONG_OVER = 0.35  # m: the roof's overhang past the vault's sides and ends


def _salong_posts(n: int, L: float):
    """(x, y) of the posts under a salong vault *L* long, and their diameter."""
    if n == 1:
        pts = [(0.0, 0.0)]
    elif n == 2:
        pts = [(-0.3 * L, 0.0), (0.3 * L, 0.0)]
    elif n == 3:
        pts = [(-0.35 * L, 0.0), (0.0, 0.0), (0.35 * L, 0.0)]
    else:
        pts = [(x, y) for x in (-0.3 * L, 0.3 * L) for y in (-0.33, 0.33)]
    gaps = [math.dist(a, b) for i, a in enumerate(pts) for b in pts[i + 1:]]
    return pts, min(0.5, 0.75 * min(gaps)) if gaps else 0.55


def _lifted(f, lift):
    """to_world *f* with each point then raised by *lift*(x, v) (the eaves sweeping up at the ends)."""
    def g(P):
        W = f(P)
        W[:, 2] += lift(W[:, 0], P[:, 1])
        return W
    return g


def _salong(m, v):
    # Ref: Kayan and Kenyah salong (Long Segaham salong, Sarawak Museum; Long Pilah and Belaga; Baram Kenyah;
    # Kampung Tellian, Mukah): a closed belian vault about 1.2-3.5 x 1.2 x 1.4 m of thick upright planks set in a
    # sill frame with tenoned, painted end panels, raised on one to four tall belian posts 0.4-0.6 m thick carved
    # with spiral bands; a steep saddle roof of belian shingles whose eaves sweep up at the ends, aso-head horns
    # at the ridge ends, painted fascias and scroll fretwork eave boards. Shown empty.
    H, n, L, pitch, horn = v["height"], int(round(v["posts"])), v["length"], v["pitch"], v["horn"]
    p = math.radians(pitch)
    tp = math.tan(p)
    W = VAULT_W
    pts, dia = _salong_posts(n, L)
    R = dia / 2
    # the posts, each carved with spiral bands, and a capital on each
    posts = [_xf(sw.lathe([(0.0, 0.0), (1.04 * R, 0.0), (1.04 * R, 0.25), (R, 0.32), (0.94 * R, H), (0.0, H)], 20),
                 None, (x, y, 0.0)) for x, y in pts]
    m.add(sw.BELIAN, *_cat(posts), piece="posts")
    nb = 3 if H >= 4.0 else 2
    z_lo, z_hi = 0.3 * H, H - 0.5
    pitch_b = (z_hi - z_lo) / nb
    bh = min(0.55, 0.7 * pitch_b)
    zones = [(z_lo + (i + 0.5) * pitch_b - bh / 2, z_lo + (i + 0.5) * pitch_b + bh / 2) for i in range(nb)]
    for x, y in pts:
        sub = ds._Mesh()
        _carved_bands(sub, 0.96 * R, 20, zones, 0.012)
        for part in sub.parts("x"):
            m.add(part.color, *_xf((part.vertices, part.faces), None, (x, y, 0.0)), piece=part.name[2:])
    if n == 1:  # one post carries the vault on two crossed head beams
        heads = [_boxes((-0.45 * L, -0.3, H), (0.45 * L, 0.3, H + 0.12)),
                 _boxes((-0.3, -W / 2 - 0.05, H), (0.3, W / 2 + 0.05, H + 0.12))]
    else:  # a square capital on each post
        heads = [_boxes((x - 0.6 * dia, y - 0.6 * dia, H), (x + 0.6 * dia, y + 0.6 * dia, H + 0.12)) for x, y in pts]
    m.add(sw.BELIAN, *_cat(heads), piece="post heads")
    # the sill frame, the vault's floor, corner posts and plates
    zs0, zs1 = H + 0.12, H + 0.32
    sill = [_boxes((-L / 2 - 0.2, y - 0.08, zs0), (L / 2 + 0.2, y + 0.08, zs1)) for y in (-W / 2 + 0.08, W / 2 - 0.08)]
    sill += [_boxes((x - 0.08, -W / 2 - 0.1, zs0 + 0.04), (x + 0.08, W / 2 + 0.1, zs1 - 0.02))
             for x in (-L / 2 - 0.1, L / 2 + 0.1)]
    m.add(sw.BELIAN, *_cat(sill), piece="sill")
    zt = zs1 + 0.04 + VAULT_H  # the plates' bottom
    frame = [_boxes((-L / 2, -W / 2, zs1), (L / 2, W / 2, zs1 + 0.04))]
    frame += [_boxes((sx * L / 2 - (sx > 0) * 0.12, sy * W / 2 - (sy > 0) * 0.12, zs1 + 0.04),
                     (sx * L / 2 + (sx < 0) * 0.12, sy * W / 2 + (sy < 0) * 0.12, zt))
              for sx in (-1, 1) for sy in (-1, 1)]
    frame += [_boxes((-L / 2, y - 0.07, zt), (L / 2, y + 0.07, zt + 0.12)) for y in (-W / 2 + 0.07, W / 2 - 0.07)]
    frame += [_boxes((x - 0.06, -W / 2 + 0.14, zt), (x + 0.06, W / 2 - 0.14, zt + 0.1)) for x in (-L / 2 + 0.06,
                                                                                                   L / 2 - 0.06)]
    m.add(sw.BELIAN, *_cat(frame), piece="vault")
    pl = [_wall_boards(-L / 2 + 0.12, L / 2 - 0.12, y, zs1 + 0.04, zt, 80 + k, 0.06, 0.2)
          for k, y in enumerate((-W / 2 + 0.03, W / 2 - 0.03))]
    m.add(sw.BELIAN, *_cat(pl), piece="planks")
    # the painted end panels, facing out of each end, their tenons in the floor
    bag = _panel_bag(W - 0.24, VAULT_H + TENON, 0.0, 0.012, board="end panels")
    for sx in (-1.0, 1.0):
        bag.put(m, _rz(sx * math.pi / 2), (sx * (L / 2 - 0.07), 0.0, zs1 + 0.04 - TENON))
    # the roof: its rafters' top through the plates' outer top edges, the eaves sweeping up at the ends
    X = L / 2 + SALONG_OVER
    ye = W / 2 + SALONG_OVER
    zr = zt + 0.12 + (W / 2) * tp  # the rafters' top line at the ridge
    ze = zr - ye * tp
    slope = ye / math.cos(p)
    sweep = 0.1 + 0.5 * horn

    def lift(x, vv):  # how far the roof is raised at x, vv metres up the slope from the eave
        return sweep * (np.abs(x) / X) ** 3 * np.clip(1.0 - vv / slope, 0.0, 1.0)

    rafters, purl, sh = [], [], []
    for sgn in (-1.0, 1.0):
        d = np.array([0.0, -sgn * math.cos(p), math.sin(p)])
        U = ds.X if sgn < 0 else -ds.X
        nrm = np.cross(U, d)
        O = np.array([0.0, sgn * ye, ze])
        f = _lifted(_plane(O, U, d), lift)
        rxs = np.linspace(-X + 0.05, X - 0.05, max(3, int(2 * X / 0.45) + 1))
        hb = []
        for x in rxs:  # a rafter: a box in the slope's own (u, v, n), laid with the sweep
            u = x if sgn < 0 else -x
            hb.append(np.array([[u - 0.03, 0.0, -0.09], [u + 0.03, 0.0, -0.09], [u - 0.03, slope, -0.09],
                                [u + 0.03, slope, -0.09], [u - 0.03, 0.0, 0.0], [u + 0.03, 0.0, 0.0],
                                [u - 0.03, slope, 0.0], [u + 0.03, slope, 0.0]]))
        hb = np.asarray(hb)
        rafters.append(_hexes(f(hb.reshape(-1, 3)).reshape(-1, 8, 3)))
        segs = np.linspace(-X, X, 13)
        for s in np.arange(0.15, slope - 0.05, 0.32):  # purlins, bent with the sweep in short lengths
            P = np.array([[[a, s - 0.025, 0.0], [b, s - 0.025, 0.0], [a, s + 0.025, 0.0], [b, s + 0.025, 0.0],
                           [a, s - 0.025, 0.04], [b, s - 0.025, 0.04], [a, s + 0.025, 0.04], [b, s + 0.025, 0.04]]
                          for a, b in zip(segs[:-1], segs[1:])])
            purl.append(_hexes(f(P.reshape(-1, 3)).reshape(-1, 8, 3)))
        crs = shingle_courses(-X, X, 0.0, slope - 0.02, 0.1, 0.13, 90 + int(sgn > 0), 2600)
        sh.append(_shingle_mesh(crs, 0.02, lambda P, f=f: f(P + (0.0, 0.0, 0.04))))
    m.add(sw.BELIAN, *_cat(rafters), piece="rafters")
    m.add(sw.BELIAN, *_cat(purl), piece="purlins")
    m.add(sw.BELIAN, *_cat(sh), piece="shingle roof")
    caps = []
    for sgn in (-1.0, 1.0):
        d = np.array([0.0, -sgn * math.cos(p), math.sin(p)])
        nrm = np.array([0.0, sgn * math.sin(p), math.cos(p)])
        c = np.array([0.0, 0.0, zr]) - d * 0.13 + nrm * 0.09
        caps.append(_oboxes(c, ds.X if sgn < 0 else -ds.X, d, (X + 0.03, 0.14, 0.015)))
    zroll = zr + 0.16
    caps.append(_rod((-X - 0.05, 0.0, zroll), (X + 0.05, 0.0, zroll), 0.055, 16))  # a corner on its top
    m.add(sw.BELIAN, *_cat(caps), piece="ridge")
    top = zroll + 0.055  # the ridge's top: the highest point but for the horns
    # the fascias along the eaves (painted black with a white kelawit chain and red dots) and the fretwork boards
    xs = np.linspace(-X, X, 61)

    def sheared(g):
        return shapely.transform(g, lambda c: np.column_stack([c[:, 0], c[:, 1] + lift(c[:, 0], 0.0)]))

    fh = 0.2
    edge = np.column_stack([xs, ze - 0.02 + lift(xs, 0.0)])
    fascia = Polygon(np.vstack([edge, (edge - (0.0, fh))[::-1]]))
    unit = 0.34
    k = max(2, int(2 * X / unit))
    unit = 2 * X / k
    main, tend, buds = _kelawit(unit * 0.9, fh * 0.7)
    chain = shapely.unary_union([affinity.translate(g, -X + i * unit + 0.05 * unit, ze - 0.02 - 0.85 * fh)
                                 for i in range(k) for g in (main, tend)])
    dots = shapely.unary_union([affinity.translate(buds, -X + i * unit + 0.05 * unit, ze - 0.02 - 0.85 * fh)
                                for i in range(k)])
    fret_units = []
    for i in range(k):
        cx = -X + (i + 0.5) * unit
        for sg in (-1.0, 1.0):
            pts2 = np.vstack([_bezier((cx, ze - fh - 0.02), (cx + sg * 0.1 * unit, ze - fh - 0.09),
                                      (cx + sg * 0.25 * unit, ze - fh - 0.1)),
                              _spiral(cx + sg * 0.25 * unit, ze - fh - 0.16, 0.06, 0.015, math.pi / 2,
                                      math.pi / 2 - sg * 1.7 * math.pi, 22)[1:]])
            fret_units.append(_stroke(pts2, 0.025, 0.01))
        fret_units.append(Point(cx, ze - fh - 0.05).buffer(0.022, 10))
    fret = shapely.unary_union(fret_units + [box(-X, ze - fh - 0.06, X, ze - fh - 0.0)])
    for sgn in (-1.0, 1.0):
        y0 = sgn * ye
        lo_, hi_ = sorted((y0, y0 - sgn * 0.035))
        m.add(sw.BELIAN, *_xz(fascia, lo_, hi_), piece="fascia")
        out = (lo_ - 0.003, lo_ + 0.001) if sgn < 0 else (hi_ - 0.001, hi_ + 0.003)
        m.add(sw.MOTIF_BLACK, *_xz(sheared(box(-X + 0.02, ze - 0.02 - fh + 0.02, X - 0.02, ze - 0.04))
                                   .intersection(fascia), *out), piece="fascia ground")
        out2 = (out[0] - 0.003, out[1]) if sgn < 0 else (out[0], out[1] + 0.003)
        m.add(sw.MOTIF_WHITE, *_xz(sheared(chain).intersection(fascia.buffer(-0.01)), *out2), piece="fascia scrolls")
        m.add(sw.MOTIF_RED, *_xz(sheared(dots).intersection(fascia.buffer(-0.01)), *out2), piece="fascia dots")
        m.add(sw.BELIAN, *_xz(sheared(fret), lo_ + 0.005, hi_ - 0.005), piece="eave boards")
    # barge boards up the gable edges, curling into small scrolls at the swept-up corners
    barge = []
    for sx in (-1.0, 1.0):
        x = sx * X
        zc = ze + lift(np.array([x]), 0.0)[0]
        prof = Polygon([(-ye, zc - 0.02), (0.0, zr - 0.01), (ye, zc - 0.02), (ye, zc - 0.2), (0.0, zr - 0.22),
                        (-ye, zc - 0.2)])
        curls = [_stroke(_spiral(sy * (ye + 0.03), zc + 0.02, 0.07, 0.015, -math.pi / 2 if sy > 0 else -math.pi / 2,
                                 (-math.pi / 2) + sy * 1.7 * math.pi, 22), 0.045, 0.015) for sy in (-1.0, 1.0)]
        g = shapely.unary_union([prof] + curls)
        x0, x1 = sorted((x, x - sx * 0.035))
        barge.append(_yz(g, x0, x1))
    m.add(sw.BELIAN, *_cat(barge), piece="barge boards")
    # the gable boards over the end panels, with a painted spiral pair
    for sx in (-1.0, 1.0):
        tri = Polygon([(-W / 2 + 0.02, zt + 0.12), (W / 2 - 0.02, zt + 0.12), (0.0, zr - 0.06)])
        x0, x1 = sorted((sx * (L / 2 - 0.05), sx * (L / 2 - 0.09)))
        m.add(sw.BELIAN, *_yz(tri, x0, x1), piece="gable boards")
        gh = zr - 0.06 - zt - 0.12
        r = 0.22 * gh
        sp_ = np.vstack([_bezier((0.0, zt + 0.16), (0.1, zt + 0.2), (0.2 - r, zt + 0.12 + 0.4 * gh)),
                         _spiral(0.2, zt + 0.12 + 0.4 * gh, r, 0.2 * r, math.pi, -0.9 * math.pi, 26)[1:]])
        g = _mirror(_stroke(sp_, 0.3 * r, 0.1 * r)).intersection(tri.buffer(-0.02))
        g = affinity.scale(g, -1.0, 1.0, origin=(0.0, 0.0)) if sx < 0 else g
        p0, p1 = (x1, x1 + 0.004) if sx > 0 else (x0 - 0.004, x0)
        m.add(sw.MOTIF_WHITE, *_yz(g, p0, p1), piece="gable paint")
    # the aso-head horns standing on the ridge's ends, their tops *horn* over the ridge
    if horn > 0.01:
        g, eye, er = horn_shape(0.3 + 0.35 * horn, horn + 0.25)
        for sx in (-1.0, 1.0):
            _horn(m, g, eye, er, 0.07, None if sx > 0 else _rz(math.pi), (sx * (X - 0.05), 0.0, top - 0.25))


BUILDERS["ou_salong_mausoleum"] = _salong


# =========================================================================== the Kelabit engraved boulder
PROUD = 0.003  # m: a groove's dark worn line stands this far out of the stone's face (so it shows)
FIGURE_PIECES = 8  # the figure's outline, two spirals, the arc over it and four cup marks


def narit_face(L: float, H: float):
    """f(x, z) -> y of the engraved face of a batuh narit boulder *L* long and *H* high: a broad, gently domed
    face towards you (y < 0)."""
    D = 0.55 * L + 0.2 * H

    def f(x, z):
        u, w = np.asarray(x) / (L / 2), (np.asarray(z) - 0.5 * H) / (H / 2)
        return -0.4 * D + 0.1 * D * u ** 2 + 0.08 * D * w ** 2
    return f


def narit_figure():
    """The pecked design of a batuh narit, about 1.7 wide and 1.15 tall from (0, 0): the outline of a schematic
    spread-limbed figure (arms raised from the elbows, legs bent out, splayed fingers and toes, a round head with
    no face), a spiral each side, an arc over it and four cup marks. Returns its pieces as a list."""
    w = 0.06
    body = [affinity.scale(Point(0.0, 0.5).buffer(1.0, 24), 0.1, 0.2), Point(0.0, 0.83).buffer(0.09, 20),
            box(-0.03, 0.66, 0.03, 0.76)]
    for sx in (-1.0, 1.0):
        arm = [(sx * 0.06, 0.6), (sx * 0.34, 0.64), (sx * 0.42, 0.88)]
        leg = [(sx * 0.05, 0.34), (sx * 0.27, 0.22), (sx * 0.3, 0.04)]
        body += [LineString(arm).buffer(w / 2, 6), LineString(leg).buffer(w / 2, 6)]
        for a in (-25.0, 0.0, 25.0):  # three fingers and three toes
            t = math.radians(70.0 + a)
            hand = (sx * 0.42, 0.88)
            body.append(LineString([hand, (hand[0] + sx * 0.08 * math.cos(t), hand[1] + 0.08 * math.sin(t))])
                        .buffer(0.012, 4))
            t2 = math.radians(-60.0 + a)
            foot = (sx * 0.3, 0.04)
            body.append(LineString([foot, (foot[0] + sx * 0.07 * math.cos(t2), foot[1] + 0.07 * math.sin(t2))])
                        .buffer(0.012, 4))
    shape = shapely.unary_union(body)
    gw = 0.022
    outline = shape.buffer(gw / 2, 8).difference(shape.buffer(-gw / 2, 8))
    pieces = [outline]
    for sx in (-1.0, 1.0):
        sp_ = _spiral(sx * 0.68, 0.55, 0.16, 0.02, 0.0, sx * 2.3 * 2 * math.pi, 90)
        pieces.append(_stroke(sp_, gw, gw))
    t = np.linspace(math.radians(30), math.radians(150), 30)
    pieces.append(_stroke(np.column_stack([0.55 * np.cos(t), 0.95 + 0.22 * np.sin(t)]), gw, gw))
    pieces += [Point(x, z).buffer(0.03, 12) for x, z in ((-0.55, 0.12), (0.55, 0.15), (0.76, 0.92), (-0.74, 0.96))]
    return pieces


def _on_face(geoms, face, h0, h1):
    """The shapes *geoms* (drawn in (x, z)) laid onto the face y = face(x, z), from h0 in front of it to h1 into
    it, following its curve."""
    out = []
    for g in geoms:
        g = shapely.segmentize(g, 0.02)
        for V, F in _each(g, h0, h1):
            x, z, h = V[:, 0], V[:, 1], V[:, 2]
            out.append(_outward((np.column_stack([x, face(x, z) + h, z]), F)))
    return _cat(out)


def _boulder(m, v):
    # Ref: Kelabit batuh narit (Batuh Narit Arur Bilit, Pa' Umor; stones near Pa' Lungan): rounded boulders
    # 1.5-5 m long and 1-3 m high with one face carved with shallow pecked grooves (0.5-4 cm) showing human or
    # animal figures and symbols: a schematic spread-limbed outline figure, spirals and curves.
    L, H, gd, c = v["length"], v["height"], v["groove"], v["carving"]
    D = 0.55 * L + 0.2 * H
    V, F = _sit(_rock((L, D, 1.2 * H), 21, 0.09, 0.8, 128, 64, 3), 0.16)
    V = V.copy()
    V[:, 2] *= H / V[:, 2].max()
    face = narit_face(L, H)
    V[:, 1] = np.maximum(V[:, 1], face(V[:, 0], V[:, 2]))
    m.add(sw.GRANITE, V, F, piece="boulder")
    pieces = narit_figure()
    allg = shapely.unary_union(pieces)
    x0, z0, x1, z1 = allg.bounds
    c = min(c, 0.78 * H, 0.8 * L * (z1 - z0) / (x1 - x0))
    k = c / (z1 - z0)
    zb = 0.46 * (H - c)
    pieces = [affinity.translate(affinity.scale(g, k, k, origin=(0.0, z0)), 0.0, zb - z0) for g in pieces]
    m.add(STONE_GROOVE, *_on_face(pieces, face, -PROUD, gd), piece="grooves")
    _lichen(m, (V, F), 22, 14, 0.1 + 0.05 * L)
    rng = np.random.default_rng(23)
    peb = []
    for i in range(7):  # pebbles and small stones round its foot
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.08, 0.22)
        x, y = 0.55 * L * math.cos(a), 0.55 * D * math.sin(a)
        peb.append(_xf(_sit(_rock((2 * r, 1.6 * r, 1.2 * r), 100 + i, 0.1, 0.8, 16, 8), 0.25), None, (x, y, 0.0)))
    m.add(sw.GRANITE, *_cat(peb), piece="pebbles")


BUILDERS["kelabit_batuh_narit_boulder"] = _boulder


# =========================================================================== the Kelabit dolmen
SEAT = 0.04  # m the capstone sits down onto its supports


def _dolmen(m, v):
    # Ref: Kelabit dolmens (batuh nangan, "supported stone"; Batu Ritong at Pa' Lungan, near Pa' Dalih and
    # Pa' Umor): two to four rough upright slabs about 0.8-2.2 m high holding a flat capstone 1.5-4 m long and
    # 0.3-0.5 m thick (Batu Ritong's about 4.6 x 3 x 0.76 m on four slabs about 2 m high), sometimes tilted.
    L, h, n, tilt = v["length"], v["support"], int(round(v["supports"])), v["tilt"]
    Wc = 0.62 * L
    T = 0.3 + 0.06 * L
    cap = _sit(_rock((L, Wc, T * 1.25), 31, 0.1, 0.4, 96, 48, 9), 0.2)
    if n == 2:
        spots = [(-0.3 * L, 0.0), (0.3 * L, 0.0)]
    elif n == 3:
        spots = [(-0.3 * L, -0.2 * Wc), (-0.3 * L, 0.2 * Wc), (0.3 * L, 0.0)]
    else:
        spots = [(x, y) for x in (-0.3 * L, 0.3 * L) for y in (-0.2 * Wc, 0.2 * Wc)]
    a = math.radians(tilt)
    pivot = np.array([-0.3 * L, 0.0, h - SEAT])
    V, F = cap
    V = (V + (0.0, 0.0, h - SEAT) - pivot) @ _ry(a).T + pivot  # the low end towards +x
    lift = max(0.0, -V[:, 2].min())
    V[:, 2] += lift
    m.add(sw.GRANITE, V, F, piece="capstone")
    rng = np.random.default_rng(33)
    sup, chock = [], []
    for i, (x, y) in enumerate(spots):
        top = h + lift - (x - pivot[0]) * math.tan(a)  # the capstone's underside over it, and the seat
        if top < 0.35:
            continue  # the slab rests on the ground there
        S = _sit(_rock((0.32, 0.85, top + 0.1), 40 + i, 0.1, 0.4, 48, 32, 7), 0.08)
        S = (S[0] * (1.0, 1.0, top / S[0][:, 2].max()), S[1])
        sup.append(_xf(S, _rz(rng.uniform(-0.2, 0.2)), (x, y, 0.0)))
        for k in range(2):  # small stones wedged at its foot
            r = rng.uniform(0.08, 0.15)
            cx = x + rng.choice((-1.0, 1.0)) * rng.uniform(0.22, 0.32)
            cy = y + rng.uniform(-0.4, 0.4)
            chock.append(_xf(_sit(_rock((2 * r, 1.5 * r, 1.3 * r), 60 + 2 * i + k, 0.1, 0.7, 14, 8), 0.2), None,
                             (cx, cy, 0.0)))
    m.add(sw.GRANITE, *_cat(sup), piece="supports")
    m.add(sw.GRANITE, *_cat(chock), piece="chock stones")
    _lichen(m, (V, F), 34, 12, 0.12 + 0.04 * L)


BUILDERS["kelabit_dolmen_batuh_nangan"] = _dolmen


# =========================================================================== the Kelabit standing stone
BURIED = 0.3  # m of the standing stone in the ground


def _menhir(m, v):
    # Ref: Kelabit standing stones (batuh sinuped; Pa' Lungan, near Bario and Pa' Ukat): a rough upright stone
    # 1-5 m tall and 0.3-1.2 m wide, tapering a little, sometimes with shallow incised lines or a figure, alone
    # or with a row of small companion stones.
    H, w, lean, k = v["height"], v["width"], v["lean"], int(round(v["companions"]))
    V, F = _rock((w, 0.45 * w, H + BURIED), 51, 0.08, 0.5, 48, 64, 7)
    V = V.copy()
    t = (V[:, 2] - V[:, 2].min()) / np.ptp(V[:, 2])
    V[:, :2] *= (1.0 - 0.3 * t)[:, None]
    V[:, 0] = (V[:, 0] - (V[:, 0].max() + V[:, 0].min()) / 2) * w / np.ptp(V[:, 0])
    V[:, 2] = t * (H + BURIED) - BURIED
    th = 0.45 * w

    def face(x, z):
        tt = (np.asarray(z) + BURIED) / (H + BURIED)
        return -0.36 * th * (1.0 - 0.3 * tt) + 0.12 * th * (np.asarray(x) / (w / 2)) ** 2

    V[:, 1] = np.maximum(V[:, 1], face(V[:, 0], V[:, 2]))
    # the incised lines: a spine with chevrons down it and a ringed dot over it
    g = []
    z0, z1 = 0.3 * H, 0.72 * H
    gw = min(0.02, 0.04 * w)
    g.append(LineString([(0.0, z0), (0.0, z1)]).buffer(gw / 2, 4))
    for zc in np.linspace(z0 + 0.06 * H, z1 - 0.02 * H, 5):
        half = 0.22 * w * (1.0 - 0.3 * (zc + BURIED) / (H + BURIED))
        g.append(LineString([(-half, zc - 0.05 * H), (0.0, zc), (half, zc - 0.05 * H)]).buffer(gw / 2, 4))
    rc = min(0.12 * w, 0.06 * H)
    g.append(Point(0.0, 0.82 * H).buffer(rc + gw / 2, 20).difference(Point(0.0, 0.82 * H).buffer(rc - gw / 2, 20)))
    g.append(Point(0.0, 0.82 * H).buffer(0.35 * rc, 12))
    inc = _on_face([shapely.unary_union(g)], face, -PROUD, 0.008)
    R = _ry(math.radians(lean))
    V = V @ R.T
    V[:, 2] = np.maximum(V[:, 2], 0.0)
    m.add(sw.GRANITE, V, F, piece="stone")
    m.add(STONE_GROOVE, *_xf(inc, R), piece="incised lines")
    _lichen(m, (V, F), 52, 8, 0.06 + 0.04 * w, up_only=False)
    if k:
        rng = np.random.default_rng(53)
        comp = []
        x = w / 2 + 0.5
        for i in range(k):
            hh, ww = rng.uniform(0.35, 0.75), rng.uniform(0.25, 0.45)
            S = _sit(_rock((ww, 0.6 * ww, hh * 1.1), 70 + i, 0.12, 0.6, 32, 20, 5), 0.1)
            comp.append(_xf(S, _rz(rng.uniform(-0.3, 0.3)), (x + ww / 2, rng.uniform(-0.1, 0.1), 0.0)))
            x += ww + rng.uniform(0.25, 0.45)
        m.add(sw.GRANITE, *_cat(comp), piece="companion stones")


BUILDERS["kelabit_menhir_batuh_sinuped"] = _menhir

sw.register(DESIGNS, BUILDERS, words=WORDS)
