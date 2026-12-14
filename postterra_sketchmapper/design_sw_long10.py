"""Longhouse pieces, part 10 of the Sarawak kinds (design_sarawak.py): an Iban longhouse section (rumah panjai),
an atap thatch roof, a Bidayuh round head house (baruk) and an Orang Ulu painted aso panel.

Each is built the way it is really put together, member by member: round belian stilts, runners, joists and floor
planks with gaps between them, a tanju of split bamboo slats, plank walls on their frame, doors with raised
thresholds, hearths, scissor rafters lashed with rattan, bamboo battens and nipa thatch laid in overlapping rows
with a thick ragged eave, a folded ridge cap tied down along the ridge, notched log ladders; the aso panel is a
carved and painted relief in several depths. Small irregularities (leaf tips, plank lengths) come from a fixed
seed, so the same sizes always give the same model.

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front, z up, from the piece's bottom middle (for the panel, where its bottom middle meets the wall)."""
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
TOL = 2e-4  # m: outlines are simplified this much before they get depth

# --------------------------------------------------------------------------- sizes shared by the pieces
POST_LINES = 6  # stilts across the house at every room's side: tanju front, ruai front, ruai middle, the bilik
#                 wall (the tall main post), bilik middle, back wall
TANJU_DROP = 0.25  # m: the tanju is a step down from the ruai
NOTCH_STEP = 0.32  # m: a notched log ladder's rise per notch
SLAT_PITCH = 0.087  # m: 7.5 cm split bamboo slats with 1.2 cm gaps
MAX_SLATS = 1400
EXPOSURE = 0.33  # m: each row of atap shows this much of itself below the row over it
MAX_COURSES = 30
TOOTH = 0.18  # m: the leaf tips along a row's lower edge
FRINGE_TOOTH = 0.07  # m: the thicker tassels of the eave's edge
MAX_TEETH = 200
BARUK_WALL = 2.2  # m: the baruk's wall from its floor to its wall plate
FINIAL = 1.4  # m: the carved finial over the cone's tip
BOARD = 0.04  # m: the aso panel's board
PROUD = 0.012  # m: how far the black outlines stand out of the painted fills
MAX_UNITS = 10  # body scrolls each side of the aso's head
TEETH = 5  # the aso's teeth each side of the middle (two fangs and the small teeth between)


# =========================================================================== solid building blocks
_BOX_F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                   [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]], np.int64)
_SIGNS = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float)


def _closed(V, F):
    """(V, F) with its faces turned to face outwards (a positive volume)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _box(x0, y0, z0, x1, y1, z1):
    """An upright box (8 corners, 12 triangles), faster than ds.block for the many planks."""
    xs, ys, zs = sorted((x0, x1)), sorted((y0, y1)), sorted((z0, z1))
    V = np.array([[xs[i & 1], ys[(i >> 1) & 1], zs[(i >> 2) & 1]] for i in range(8)], float)
    return V, _BOX_F.copy()


def _obox(c, u, v, w):
    """A box round the middle *c* with half-axes *u*, *v*, *w* (any directions)."""
    u, v, w = (np.asarray(a, float) for a in (u, v, w))
    V = np.asarray(c, float) + _SIGNS[:, :1] * u + _SIGNS[:, 1:2] * v + _SIGNS[:, 2:] * w
    return _closed(V, _BOX_F)


def _basis(d):
    """(u, w, d): unit vectors at right angles with u x w = d."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    ref = ds.Z if abs(d[2]) < 0.9 else ds.X
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u), d


def _sweep(rings):
    """A closed ring-shaped solid from *rings* (m, k, 3): m cross-sections round a loop, each a closed loop of k
    points (a torus, a ring of thatch with a ragged edge)."""
    R = np.asarray(rings, float)
    m, k = R.shape[:2]
    idx = np.arange(m * k).reshape(m, k)
    a, b = idx, np.roll(idx, -1, axis=0)
    a1, b1 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    F = np.vstack([np.column_stack([a.ravel(), b.ravel(), b1.ravel()]),
                   np.column_stack([a.ravel(), b1.ravel(), a1.ravel()])])
    return _closed(R.reshape(-1, 3), F)


def _loft(stations):
    """A closed solid through *stations* (m, k, 3): cross-sections (closed convex loops of k points) one after
    another, its two ends closed by fans."""
    S = np.asarray(stations, float)
    m, k = S.shape[:2]
    idx = np.arange(m * k).reshape(m, k)
    a, b = idx[:-1], idx[1:]
    a1, b1 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    F = [np.column_stack([a.ravel(), b.ravel(), b1.ravel()]), np.column_stack([a.ravel(), b1.ravel(), a1.ravel()])]
    j = np.arange(1, k - 1)
    F += [np.column_stack([np.zeros(k - 2, np.int64), j, j + 1]),
          np.column_stack([np.full(k - 2, idx[-1][0]), idx[-1][j + 1], idx[-1][j]])]
    V = S.reshape(-1, 3)
    return _closed(V, np.vstack(F))


def _rod(p0, p1, r, n=12, r1=None, seg=1.0):
    """A round member from *p0* to *p1* (a post, a pole, a rafter), *r* in radius (tapering to *r1*), in lengths
    of at most *seg* (so a far-to-near drawing sorts it with what lies over it)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u, w, d = _basis(p1 - p0)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = np.outer(np.cos(a), u) + np.outer(np.sin(a), w)
    rr = r if r1 is None else r1
    k = int(min(24, max(1, math.ceil(np.linalg.norm(p1 - p0) / seg))))
    return _loft([p0 + (p1 - p0) * t + (r + (rr - r) * t) * ring for t in np.linspace(0.0, 1.0, k + 1)])


def _torus(c, axis, R, r, n=12, k=5):
    """A ring of rattan: a torus round *axis* through *c*, *R* to the middle of its cane, the cane *r* thick."""
    u, w, d = _basis(axis)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    b = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    out = np.cos(a)[:, None, None] * u + np.sin(a)[:, None, None] * w  # (n, 1, 3)
    rad = (R + r * np.cos(b))[None, :, None]
    up = (r * np.sin(b))[None, :, None] * d
    return _sweep(np.asarray(c, float) + rad * out + up)


def _lash(m, c, axis, r_member, turns=3, cane=0.011, n=8):
    """A rattan lashing: *turns* rings of cane round a member *r_member* thick at *c*."""
    d = np.asarray(axis, float) / np.linalg.norm(axis)
    for i in range(turns):
        off = (i - (turns - 1) / 2) * 2.1 * cane
        m.add(sw.RATTAN, *_torus(np.asarray(c, float) + off * d, d, r_member + cane * 0.8, cane, n, 3),
              piece="lashings")


def _long_box(x0, y0, z0, x1, y1, z1, seg=1.0, most=8):
    """A box cut into lengths along its longest side (a beam, a plank) so a far-to-near drawing sorts it well."""
    lo, hi = np.array([min(x0, x1), min(y0, y1), min(z0, z1)]), np.array([max(x0, x1), max(y0, y1), max(z0, z1)])
    k = int(np.argmax(hi - lo))
    n = int(min(most, max(1, math.ceil((hi[k] - lo[k]) / seg))))
    if n == 1:
        return _box(*lo, *hi)
    a, b = [i for i in range(3) if i != k]
    corners = [(lo[a], lo[b]), (hi[a], lo[b]), (hi[a], hi[b]), (lo[a], hi[b])]
    st = []
    for t in np.linspace(lo[k], hi[k], n + 1):
        ring = np.zeros((4, 3))
        ring[:, k] = t
        ring[:, a], ring[:, b] = [c[0] for c in corners], [c[1] for c in corners]
        st.append(ring)
    return _loft(st)


def _xbar(yz, x0, x1):
    """A member along x whose cross-section is the convex loop *yz* (a plank, a split bamboo slat)."""
    P = np.asarray(yz, float)
    k = len(P)
    a = np.column_stack([np.full(k, x0), P])
    b = np.column_stack([np.full(k, x1), P])
    return _loft([a, b])


def _ybar(xz, y0, y1):
    P = np.asarray(xz, float)
    k = len(P)
    a = np.column_stack([P[:, 0], np.full(k, y0), P[:, 1]])
    b = np.column_stack([P[:, 0], np.full(k, y1), P[:, 1]])
    return _loft([a, b])


def _zbar(xy, z0, z1):
    P = np.asarray(xy, float)
    k = len(P)
    return _loft([np.column_stack([P, np.full(k, z0)]), np.column_stack([P, np.full(k, z1)])])


def _chamfered(w, t, c):
    """The cross-section (across, up) of a plank *w* wide and *t* thick with its top edges chamfered *c*."""
    return [(-w / 2, 0.0), (w / 2, 0.0), (w / 2, t - c), (w / 2 - c, t), (-w / 2 + c, t), (-w / 2, t - c)]


def _half_round(w, t, n=7):
    """The cross-section of a split bamboo slat: flat underneath, rounded on top."""
    a = np.linspace(0.0, math.pi, n)
    return [(w / 2 * math.cos(x), t * math.sin(x)) for x in a]


def _put(m, colour, geom, y0, y1, piece, tol=TOL, strip=None):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1; with *strip*,
    big polygons are cut into upright strips that wide first (much quicker to triangulate)."""
    geom = shapely.make_valid(geom.simplify(tol, preserve_topology=False)).buffer(0)
    polys = _polygons(geom, 1e-7)
    if strip:
        cut = []
        for poly in polys:
            x0, z0, x1, z1 = poly.bounds
            if x1 - x0 <= 1.5 * strip:
                cut.append(poly)
                continue
            for xa in np.arange(x0, x1, strip):
                cut += _polygons(poly.intersection(box(xa, z0 - 1, min(x1, xa + strip), z1 + 1)), 1e-7)
        polys = cut
    for poly in polys:
        m.add(colour, *ds.front_profile(poly, y0, y1), piece=piece)


# =========================================================================== the notched log ladder
def ladder_notches(h: float) -> int:
    """How many treads are cut into a notched log ladder climbing *h*."""
    return max(2, round(h / NOTCH_STEP))


def notch_levels(h: float) -> list:
    """The heights of a notched ladder's treads (the top one a step below the deck it leads to)."""
    n = ladder_notches(h)
    g = h / (n + 0.35)
    return [g * (k + 0.65) for k in range(n)]


# Ref: Iban tangga - one log of belian about 25 cm thick, leaning on the tanju's edge, a flat tread chopped into
# it every 30-35 cm with a sloping cut above (Sarawak Cultural Village; eHRAF Iban summary "notched-log ladder")
def _notched_ladder(m, h: float, top_y: float, x: float = 0.0, r: float = 0.13, lean: float = 72.0):
    """A notched log leaning on a deck edge at *top_y* (the log on the -y side of it) and climbing *h*: cut level
    at its foot and its top, a horizontal tread and a sloping back cut for every step."""
    th = math.radians(lean)
    sx, sy = r, r / math.sin(th)  # a horizontal slice of the tilted log is an ellipse
    top = h + 0.06
    yb = top_y - 0.02 - sy - top / math.tan(th)  # the middle of the log at its foot

    def yc(z):
        return yb + z / math.tan(th)

    depth, nh = 0.55 * sy, 0.6 * NOTCH_STEP  # a notch's depth (horizontal) and the height of its back cut
    levels = notch_levels(h)
    stations = [(0.0, 0.0)]
    for z in levels:
        stations += [(z - 1e-4, 0.0), (z, depth), (min(z + nh, top - 0.01), 0.0)]
    stations.append((top, 0.0))
    a = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
    rings = []
    for z, cut in stations:
        X = x + sx * np.cos(a)
        Y = yc(z) + sy * np.sin(a)
        Y = np.maximum(Y, yc(z) - sy + cut)  # the notch: the climbing side cut flat
        rings.append(np.column_stack([X, Y, np.full(len(a), z)]))
    m.add(sw.BELIAN, *_loft(rings), piece="ladder")


# =========================================================================== the atap roof
def thatch_courses(slope: float, exposure: float = EXPOSURE) -> int:
    """How many rows of atap cover a slope *slope* long (eave to ridge), each showing *exposure* of itself."""
    return int(min(MAX_COURSES, max(3, round(slope / exposure))))


def fringe_teeth(length: float, tooth: float = FRINGE_TOOTH) -> int:
    """How many tassels hang along an eave *length* long."""
    return int(min(MAX_TEETH, max(8, round(length / tooth))))


def course_teeth(length: float, tooth: float = TOOTH) -> int:
    """How many leaf tips a row of thatch *length* long ends in."""
    return int(min(MAX_TEETH, max(6, round(length / tooth))))


def ridge_ties(length: float) -> int:
    """How many rattan ties hold the ridge cap down along a ridge *length* long (about every 80 cm)."""
    return int(min(80, max(2, round(length / 0.8) + 1)))


def rafter_pairs(length: float) -> int:
    """How many pairs of scissor rafters carry a roof *length* long (about every 60 cm)."""
    return int(min(100, max(2, round((length - 0.2) / 0.6) + 1)))


def _ragged(x0, x1, s_line, teeth, tip, rng, panel=1.8, top=None):
    """A row of thatch from x0 to x1 in (x, s): (xs, lower edge, top) - straight along s = *top* (up the slope),
    its lower edge leaf tips hanging past *s_line* by up to *tip*, each panel of the row a little different."""
    xs = np.linspace(x0, x1, 2 * teeth + 1)
    lo = np.empty(len(xs))
    edges = [x0]
    while edges[-1] < x1:
        edges.append(edges[-1] + panel * (0.85 + 0.3 * rng.random()))
    shift = rng.uniform(-0.02, 0.02, len(edges))
    which = np.searchsorted(edges, xs, side="right") - 1
    jitter = rng.random(len(xs))
    jitter[1::14] = 1.0  # the longest tips reach the full *tip*
    lo[0::2] = s_line + 0.15 * tip + shift[which[0::2]]  # the notches between the tips
    lo[1::2] = s_line + tip * (0.55 + 0.45 * jitter[1::2]) + shift[which[1::2]]
    lo[1::2] = np.minimum(lo[1::2], s_line + tip)
    return xs, lo, top


def _zip(ia, xa, ib, xb):
    """Triangles joining two rows of points (indices *ia*, *ib* at increasing x *xa*, *xb*), row a on top."""
    tris, i, j = [], 0, 0
    while i < len(ia) - 1 or j < len(ib) - 1:
        if j < len(ib) - 1 and (i == len(ia) - 1 or xb[j + 1] <= xa[i + 1]):
            tris.append((ia[i], ib[j], ib[j + 1]))
            j += 1
        else:
            tris.append((ia[i], ib[j], ia[i + 1]))
            i += 1
    return tris


def _ccw(P, tris):
    q = P[tris]
    area = ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1])
            - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])).sum()
    return tris if area > 0 else tris[:, ::-1]


def _row_shape(row, top_every=0.45, bands=3):
    """A row of thatch as (2D points, triangles, outline): lines of points across it from its straight top edge
    (points about every *top_every*) down to its ragged lower edge cut it into *bands*, the bands zipped together
    (no long triangles, so a far-to-near drawing of it sorts well)."""
    xs, lo, top = row
    M = int(min(40, max(1, round((xs[-1] - xs[0]) / top_every))))  # a very long row: longer bands
    tx = np.linspace(xs[0], xs[-1], M + 1)
    s_mid = float(np.mean(lo))
    P, rows, n = [], [], 0
    for k in range(bands):
        f = k / bands
        sk = np.full(M + 1, top + (s_mid - top) * f)
        sk[0], sk[-1] = top + (lo[0] - top) * f, top + (lo[-1] - top) * f  # on the row's straight ends
        P.append(np.column_stack([tx, sk]))
        rows.append(n + np.arange(M + 1))
        n += M + 1
    P.append(np.column_stack([xs, lo]))
    bi = n + np.arange(len(xs))
    P = np.vstack(P)
    tris = []
    for ra, rb in zip(rows, rows[1:] + [bi]):
        tris += _zip(ra, P[ra, 0], rb, P[rb, 0])
    left = [r[0] for r in rows]
    right = [r[-1] for r in rows[::-1]]
    loop = np.concatenate([left, bi, right, rows[0][-2:0:-1]])
    L = P[loop]
    if (L[:, 0] * np.roll(L[:, 1], -1) - np.roll(L[:, 0], -1) * L[:, 1]).sum() < 0:
        loop = loop[::-1]
    tris = _ccw(P, np.asarray(tris, np.int64))
    return P, tris, tris, loop


def _prism2d(P, under, over, loop, es, et, n0, n1):
    """The 2D shape (points *P*, CCW triangles *under* and *over* for its two faces, CCW *loop* round it) in the
    plane of *es*, *et* given depth n0..n1 along es x et. Points past the loop's are on the *over* face only."""
    es, et = np.asarray(es, float), np.asarray(et, float)
    en = np.cross(es, et)
    nb = int(max(under.max(), loop.max())) + 1
    base = P[:, :1] * es + P[:, 1:2] * et
    V = np.vstack([base[:nb] + n0 * en, base + n1 * en])
    i, j = loop, np.roll(loop, -1)
    F = np.vstack([under[:, ::-1], over + nb, np.column_stack([i, j, j + nb]), np.column_stack([i, j + nb, i + nb])])
    return V, F


class _Slope:
    """A gable roof's slope frame: x along the ridge, u out from the ridge, n up off the rafters' top plane."""

    def __init__(self, yc, z_ridge, pitch, side):
        self.yc, self.z0, self.p, self.side = yc, z_ridge, math.radians(pitch), side
        c, s = math.cos(self.p), math.sin(self.p)
        self.et = np.array([0.0, side * c, -s])  # down the slope
        self.en = np.array([0.0, side * s, c])  # out of the roof
        self.es = np.array([float(side), 0.0, 0.0])  # along the ridge (turned so es x et = en)
        self.O = np.array([0.0, yc, z_ridge])

    def at(self, x, s, n):
        return self.O + np.array([x, 0.0, 0.0]) + s * self.et + n * self.en

    def plate(self, row, n0, n1, taper=None, bands=3, top_every=0.45):
        """The row of thatch *row* (from _ragged) given depth n0..n1 off the slope; *taper* = (s_butt, length,
        t_butt, t_thin): thickest at its butt, thinning up the slope."""
        P, under, over, loop = _row_shape(row, top_every, bands)
        if self.side < 0:  # drawn with x turned, so es x et still points out of the roof
            P = P * (-1.0, 1.0)
            under, over, loop = under[:, ::-1], over[:, ::-1], loop[::-1]
        V, F = _prism2d(P, under, over, loop, self.es, self.et, n0, n1)
        if taper is not None:
            sb, L, tb, tt = taper
            n = V @ self.en
            s = V @ self.et
            top = n > (n0 + n1) / 2
            f = np.clip(1.0 - (sb - s) / L, 0.0, 1.0)
            V[top] += np.outer(n0 + tt + (tb - tt) * f[top] - n[top], self.en)
        return _closed(V + self.O, F)

    def section(self, poly_sn, xa, xb):
        """The (s, n) outline *poly_sn* swept along x from xa to xb (a barge board)."""
        V, F = ds.extrude(poly_sn, self.et, self.en, *sorted((self.side * xa, self.side * xb)))
        return _closed(V + self.O, F)


def _gable_roof(m, rng, x0, x1, yc, hw, zp, pitch, oh, plates="wall plates", barge=True, exposure=EXPOSURE,
                tooth=TOOTH, fringe=FRINGE_TOOTH, bands=3, top_every=0.45, rods=8):
    """A palm-thatched gable roof over walls *hw* each side of y = *yc* whose plates' tops are at *zp*, its ridge
    along x from x0 to x1 (the thatch's ends), *oh* of eave past the plates; its rows *exposure* apart, their leaf
    tips *tooth* apart, the eave's tassels *fringe* apart (a big roof: coarser, its texture shows the fine rows).
    Returns its slopes and the rafters' top over the ridge."""
    p = math.radians(pitch)
    c, s = math.cos(p), math.sin(p)
    rr, rb = 0.05, 0.022  # rafter and batten radii
    a = hw + oh
    z_ridge = zp + 2 * rr / c + hw * math.tan(p)  # the rafters' top plane over the ridge
    n0 = 2 * rb  # the thatch lies on the battens
    tb, tt = 0.13, 0.03  # a row's thickness at its butt and at its top
    n_top = n0 + tb + 0.1  # the eave's fringe stands this far off the rafters
    tip_max = 0.16
    s_e = (a - n_top * s) / c - tip_max  # the fringe's line, so its tips reach out a
    sides = [_Slope(yc, z_ridge, pitch, +1), _Slope(yc, z_ridge, pitch, -1)]
    L = x1 - x0
    xi0, xi1 = (x0 + 0.035, x1 - 0.035) if barge else (x0, x1)
    # the wall plates the rafters sit on
    if plates:
        for sg in (1, -1):
            m.add(sw.BELIAN, *_long_box(x0 + 0.25, yc + sg * (hw - 0.15), zp - 0.15, x1 - 0.25, yc + sg * hw, zp,
                                        most=12), piece=plates)
    # the scissor rafters, crossing over the ridge, lashed there and where they sit on the plates
    nr = rafter_pairs(L)
    xr = np.linspace(x0 + 0.12, x1 - 0.12, nr)
    for sl in sides:
        for xk in xr:
            xx = xk - sl.side * rr
            p0, p1 = sl.at(xx, -0.22, -rr), sl.at(xx, s_e - 0.12, -rr)
            m.add(sw.TIMBER_LIGHT, *_rod(p0, p1, rr, rods, seg=2.0), piece="rafters")
            _lash(m, sl.at(xx, (hw - 0.075) / c, -rr), sl.et, rr, turns=1, n=rods)
    for xk in xr:  # the crossing over the ridge, both rafters bound together
        _lash(m, sides[0].at(xk, -0.06, -rr), (1.0, 0.0, 0.0), 1.6 * rr, turns=2, n=rods)
    # the ridge beam under the rafters' crossing
    zr = z_ridge - rr / c - rr - 0.09
    m.add(sw.BELIAN, *_rod((x0 + 0.05, yc, zr), (x1 - 0.05, yc, zr), 0.09, 16), piece="ridge beam")
    # the rows of thatch, each on its batten, from the eave up to the ridge
    C = thatch_courses(a / c, exposure)
    exp = (s_e - 0.05 - 0.12) / C
    for sl in sides:
        for i in range(C):
            sb = s_e - 0.05 - i * exp
            Lc = min(3.0 * exp, sb + 0.06 - 0.004 * i)  # the top rows reach over the ridge, each a little less
            top = sb - Lc
            poly = _ragged(xi0, xi1, sb, course_teeth(xi1 - xi0, tooth), 0.07, rng, top=top)
            m.add(sw.ATAP, *sl.plate(poly, n0, n0 + tb, taper=(sb, Lc, tb, tt), bands=bands, top_every=top_every),
                  piece="thatch")
            sx = top + 0.1  # the batten the row is tied to
            m.add(sw.BAMBOO, *_rod(sl.at(x0 + 0.05, sx, rb), sl.at(x1 - 0.05, sx, rb), rb,
                                   rods, seg=max(2.5, L / 10)), piece="battens")
        # the thick ragged eave
        poly = _ragged(xi0, xi1, s_e, fringe_teeth(xi1 - xi0, fringe), tip_max, rng, panel=1.2, top=s_e - 0.32)
        m.add(sw.ATAP, *sl.plate(poly, n0 - 0.04, n_top), piece="eave fringe")
        # the folded ridge cap over the top rows
        poly = _ragged(xi0, xi1, 0.75, course_teeth(xi1 - xi0, tooth), 0.06, rng, top=-0.14)
        m.add(sw.ATAP, *sl.plate(poly, n0 + 0.6 * tb, n0 + tb + 0.06, bands=bands, top_every=top_every),
              piece="ridge cap")
    # the ridge roll and its rattan ties
    rc = 0.09
    zc = z_ridge + (n0 + tb + 0.02) / c + 0.02
    m.add(sw.ATAP, *_rod((xi0, yc, zc), (xi1, yc, zc), rc, 16), piece="ridge cap")
    for xt in np.linspace(xi0 + 0.15, xi1 - 0.15, ridge_ties(L)):
        ring = ds.circle(yc, zc, rc + 0.018, 14).difference(ds.circle(yc, zc, rc - 0.025, 14))
        m.add(sw.RATTAN, *ds.side_profile(ring, xt - 0.02, xt + 0.02), piece="ridge ties")
    if barge:  # barge boards over the thatch's ends, crossing over the ridge
        for sl in sides:
            prof = Polygon([(-0.5, n0 - 0.12), (s_e + 0.02, n0 - 0.12), (s_e + 0.02, n0 + tb + 0.03),
                            (-0.5, n0 + tb + 0.03)])
            for xa, xb in ((x0, x0 + 0.035), (x1 - 0.035, x1)):
                m.add(sw.BELIAN, *sl.section(prof, xa, xb), piece="barge boards")
    return sides, z_ridge


# Ref: nipa shingles laid in close rows, each tied to a batten, the closer the rows the longer the roof lasts;
# leaf tips point down; slope at least 1:1.5 (Shelter Cluster nipa key messages; FAO roofing); Iban atap of
# folded nipa sewn with rattan strips over a lath (sumai.org Iban); eaves 0.8-1.2 m past the walls
def _roof_atap(m, v):
    """A steep gable roof of nipa palm thatch on its frame: wall plates, scissor rafters lashed over a ridge beam,
    a bamboo batten under every row, the rows overlapping down the slope with their leaf tips ragged, a thick
    ragged eave, and a folded ridge cap tied down with rattan."""
    L, W, pitch, oh = v["length"], v["width"], v["pitch"], v["overhang"]
    tmp = ds._Mesh()
    _gable_roof(tmp, np.random.default_rng(1010), -L / 2, L / 2, 0.0, W / 2, 0.3, pitch, oh)
    _settle(m, tmp)


def _settle(m, tmp):
    """Every piece of *tmp* moved into *m* with the lowest of them on z = 0."""
    lo = min(float(np.vstack(vs)[:, 2].min()) for vs, _fs in tmp.groups.values())
    for (colour, piece), (vs, fs) in tmp.groups.items():
        base = 0
        for V, F in zip(vs, fs):
            m.add(colour, V - (0.0, 0.0, lo), F - base, piece=piece)
            base += len(V)


# =========================================================================== the Iban longhouse section
def tanju_slats(length: float) -> int:
    """How many split bamboo slats (7.5 cm, 1.2 cm apart) floor a tanju *length* long."""
    return int(min(MAX_SLATS, max(4, round(length / SLAT_PITCH))))


def _planks_x(m, rng, colour, piece, x0, x1, y0, y1, z, t, w=0.2, gap=0.008, run=(3.5, 5.0), chamfer=0.006):
    """Planks along x side by side from y0 to y1 (their tops at *z*, *t* thick, small gaps between them), each
    row in random lengths with its joints staggered from the next row's."""
    n = max(1, round((y1 - y0 + gap) / (w + gap)))
    w = (y1 - y0 - (n - 1) * gap) / n
    prof = np.array(_chamfered(w, t, chamfer))
    run = tuple(r * max(1.0, (x1 - x0) / 50.0) for r in run)  # a very long house: longer boards, fewer joints
    for i in range(n):
        yc = y0 + w / 2 + i * (w + gap)
        xa = x0
        first = True
        while xa < x1 - 1e-6:
            ln = rng.uniform(*run) * (rng.uniform(0.3, 1.0) if first else 1.0)
            first = False
            xb = min(x1, xa + ln)
            if x1 - xb < 0.6:
                xb = x1
            P = prof + (yc, z - t)
            m.add(colour, *_xbar(P, xa, xb - (0.004 if xb < x1 else 0.0)), piece=piece)
            xa = xb


def _plank_wall_x(m, colour, piece, x0, x1, y0, y1, z0, z1, holes=(), w=0.24, gap=0.006):
    """A wall of upright planks along x (from y0 to y1 thick), leaving out *holes* ((xa, xb, za, zb) openings)."""
    n = max(1, round((x1 - x0 + gap) / (w + gap)))
    w = (x1 - x0 - (n - 1) * gap) / n
    for i in range(n):
        xa = x0 + i * (w + gap)
        xb = xa + w
        spans = [(z0, z1)]
        for ha, hb, za, zb in holes:
            if xb > ha and xa < hb:
                spans = [s for sp in spans for s in ((sp[0], min(sp[1], za)), (max(sp[0], zb), sp[1]))
                         if s[1] - s[0] > 0.02]
        for za, zb in spans:
            m.add(colour, *_box(xa, y0, za, xb, y1, zb), piece=piece)


def _plank_wall_y(m, colour, piece, y0, y1, x0, x1, z0, z1, w=0.24, gap=0.006):
    n = max(1, round((y1 - y0 + gap) / (w + gap)))
    w = (y1 - y0 - (n - 1) * gap) / n
    for i in range(n):
        ya = y0 + i * (w + gap)
        m.add(colour, *_box(x0, ya, z0, x1, ya + w, z1), piece=piece)


def _grooved_leaf(w, t, grooves=5):
    """A plank door's outline seen from above: *w* wide, *t* thick, V-grooves down its front (-y) face where its
    boards meet."""
    pts = [(-w / 2, 0.0)]
    for k in range(1, grooves):
        x = -w / 2 + k * w / grooves
        pts += [(x - 0.008, 0.0), (x, 0.007), (x + 0.008, 0.0)]
    pts += [(w / 2, 0.0), (w / 2, t), (-w / 2, t)]
    return Polygon(pts)


# Ref: Iban rumah panjai - bilik and ruai about the same size, the wall between them splits the house in two
# halves; tanju an open platform beyond the ruai for drying rice, of hardwood or split bamboo/nibong slats;
# main posts of belian set deep in the ground, about 3 m up to the floor; a notched log ladder up to the tanju;
# each bilik with its hearth (Sather, "Posts, hearths and thresholds", ANU Inside Austronesian Houses; eHRAF Iban;
# BME habitatio Iban longhouse; Sarawak Cultural Village Iban longhouse)
def _longhouse_section(m, v):
    """A run of Iban family rooms (bilik) on round belian stilts behind a covered gallery (ruai), an open tanju of
    split bamboo slats in front, a notched log ladder up to it, and one long atap gable roof over the bilik and
    ruai: posts, runners, joists, plank floors, plank walls on their frame, a plank door over a raised threshold
    into each bilik, a hearth with its drying rack in each, a loft over them, a bamboo rail along the ruai."""
    rng = np.random.default_rng(1001)
    R, w, D, S, pitch = int(round(v["rooms"])), v["room_w"], v["depth"], v["stilt"], v["pitch"]
    L = R * w
    yf, y3 = -D / 2, D / 2
    y1 = yf + 0.2 * D  # the tanju's back edge, the ruai's front
    y2 = y1 + 0.4 * D  # the wall between ruai and bilik (under the ridge)
    zp = S + 2.3  # the wall plates' tops
    frames = [-L / 2 + i * w for i in range(R + 1)]
    lines = [yf + 0.12, y1, (y1 + y2) / 2, y2, (y2 + y3) / 2, y3 - 0.12]
    zt = S - TANJU_DROP  # the tanju's top
    zr_under = S - 0.355  # under the runners
    zt_beam = zt - 0.035 - 0.1 - 0.15  # under the tanju's cross beams
    # the roof first: its ridge beam is where the main posts stop
    hw, yc = (y3 - y1) / 2, (y1 + y3) / 2
    sides, z_ridge = _gable_roof(m, rng, -L / 2 - 0.7, L / 2 + 0.7, yc, hw, zp, pitch, 1.0, plates="roof frame",
                                 barge=False, exposure=0.5, tooth=0.3, fringe=0.14, bands=1, top_every=0.9, rods=6)
    p = math.radians(pitch)
    c = math.cos(p)
    rr = 0.05
    z_rb = z_ridge - rr / c - rr - 0.09  # the ridge beam's middle
    # the stilts: a line across the house at every room's side
    for x in frames:
        for k, y in enumerate(lines):
            top = {0: zt_beam, 1: zp - 0.32, 3: z_rb - 0.09, 5: zp - 0.32}.get(k, zr_under)
            m.add(sw.BELIAN, *_rod((x, y, 0.0), (x, y, top), 0.11, 16, r1=0.1, seg=2.0), piece="posts")
    # runners along the post lines under the floor, cross beams under the tanju, a brace across each frame
    for y in lines[1:]:
        m.add(sw.BELIAN, *_long_box(-L / 2 - 0.15, y - 0.08, zr_under, L / 2 + 0.15, y + 0.08, S - 0.155),
              piece="beams")
    for x in frames:
        m.add(sw.BELIAN, *_long_box(x - 0.075, yf + 0.02, zt_beam, x + 0.075, y1 + 0.1, zt_beam + 0.15),
              piece="beams")
        m.add(sw.BELIAN, *_long_box(x + 0.11, y1 - 0.1, S - 1.05, x + 0.2, y3 + 0.0, S - 0.9), piece="beams")
    # floor joists across the house, every half metre, and the plank floor of the ruai and bilik
    nj = max(2, round(L / 0.5) + 1)
    for x in np.linspace(-L / 2 + 0.04, L / 2 - 0.04, nj):
        m.add(sw.BELIAN, *_long_box(x - 0.035, y1 + 0.01, S - 0.155, x + 0.035, y3 - 0.01, S - 0.035, seg=3.0,
                                    most=4), piece="joists")
    _planks_x(m, rng, sw.TIMBER_LIGHT, "floor", -L / 2, L / 2, y1, y3, S, 0.035)
    # the tanju: round bearers along the house on the cross beams, split bamboo slats across them
    for y in np.linspace(yf + 0.15, y1 - 0.15, 4):
        zc = zt - 0.035 - 0.05
        m.add(sw.BAMBOO, *_rod((-L / 2, y, zc), (L / 2, y, zc), 0.05, 10, seg=2.0), piece="tanju joists")
    n = tanju_slats(L)
    prof = np.array(_half_round(0.075, 0.035, 5))
    for xc in np.linspace(-L / 2 + 0.0375, L / 2 - 0.0375, n):
        ya = yf + rng.uniform(0.0, 0.02)
        P = prof[:, ::-1] * (1.0, 1.0) + (zt - 0.035, xc)  # (z, x) -> swept along y
        m.add(sw.BAMBOO, *_ybar(np.column_stack([P[:, 1], P[:, 0]]), ya, y1 - 0.002), piece="tanju slats")
    # the walls: the ruai wall with a door into each bilik, the partitions, the back and the end walls
    dw, dh, th = 0.85, 1.75, 0.18  # a door's width and height, its threshold's height
    doors = [x0 + 0.3 * w for x0 in frames[:-1]]
    yw0, yw1 = y2 - 0.14, y2 - 0.115  # the ruai wall's planks, in front of the main posts
    holes = [(xd - dw / 2 - 0.09, xd + dw / 2 + 0.09, S, S + th + dh + 0.1) for xd in doors]
    _plank_wall_x(m, sw.TIMBER_LIGHT, "walls", -L / 2, L / 2, yw0, yw1, S, zp - 0.1, holes)
    _plank_wall_x(m, sw.TIMBER_LIGHT, "walls", -L / 2, L / 2, y3, y3 + 0.025, S, zp - 0.15)
    for x in frames[1:-1]:
        _plank_wall_y(m, sw.TIMBER_LIGHT, "walls", y2 - 0.03, y3, x + 0.12, x + 0.145, S, zp - 0.1)
    for x in (-L / 2 - 0.135, L / 2 + 0.11):
        _plank_wall_y(m, sw.TIMBER_LIGHT, "walls", y2 - 0.115, y3 + 0.025, x, x + 0.025, S, zp - 0.1)
    # the walls' frame: sills on the floor, head plates, studs behind the planks
    for ya, yb in ((yw1, yw1 + 0.08), (y3 - 0.08, y3)):
        m.add(sw.BELIAN, *_long_box(-L / 2, ya, S, L / 2, yb, S + 0.08), piece="wall frame")
        m.add(sw.BELIAN, *_long_box(-L / 2, ya, zp - 0.18, L / 2, yb, zp - 0.1), piece="wall frame")
        for x in np.linspace(-L / 2 + 0.2, L / 2 - 0.2, max(2, round(L / 1.2) + 1)):
            if any(abs(x - xd) < dw / 2 + 0.15 for xd in doors) and ya < y3 - 0.5:
                continue
            m.add(sw.BELIAN, *_box(x - 0.04, ya, S + 0.08, x + 0.04, yb, zp - 0.18), piece="wall frame")
    # a plank door over a raised threshold into each bilik, in its frame
    for xd in doors:
        m.add(sw.BELIAN, *_box(xd - dw / 2 - 0.1, yw0 - 0.03, S, xd + dw / 2 + 0.1, yw1 + 0.06, S + th),
              piece="thresholds")
        leaf = affinity.translate(_grooved_leaf(dw - 0.02, 0.035), xd, yw0 - 0.005)
        m.add(sw.TIMBER_LIGHT, *ds.prism(leaf, S + th + 0.005, S + th + dh), piece="doors")
        for sx in (-1, 1):
            xj = xd + sx * (dw / 2 + 0.045)
            m.add(sw.BELIAN, *_box(xj - 0.045, yw0 - 0.03, S + th, xj + 0.045, yw1 + 0.06, S + th + dh + 0.1),
                  piece="door frames")
        m.add(sw.BELIAN, *_box(xd - dw / 2 - 0.16, yw0 - 0.03, S + th + dh, xd + dw / 2 + 0.16, yw1 + 0.06,
                               S + th + dh + 0.12), piece="door frames")
        m.add(sw.BELIAN, *_rod((xd + dw / 2 - 0.12, yw0 - 0.005, S + th + 0.95), (xd + dw / 2 - 0.12, yw0 - 0.07,
                                                                                    S + th + 0.95), 0.018, 8),
              piece="door frames")  # the pull
    # a hearth in each bilik with three hearth stones and a bamboo drying rack hung over it
    for x0 in frames[:-1]:
        hx, hy = x0 + 0.68 * w, y2 + 0.62 * (y3 - y2)
        m.add(sw.TERRACOTTA, *_box(hx - 0.55, hy - 0.5, S, hx + 0.55, hy + 0.5, S + 0.22), piece="hearths")
        for k in range(3):
            a = 2 * math.pi * k / 3 + 0.3
            m.add(sw.GRANITE, *ds._ellipsoid(hx + 0.16 * math.cos(a), hy + 0.16 * math.sin(a), S + 0.27, 0.08,
                                            0.07, 0.06, 10, 6), piece="hearth stones")
        zr = S + 1.55
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.add(sw.BAMBOO, *_rod((hx + sx * 0.5, hy + sy * 0.45, zr - 0.04), (hx + sx * 0.5, hy + sy * 0.45,
                                                                                    zp + 0.1), 0.018, 8),
                      piece="drying racks")
        for sy in (-1, 1):
            m.add(sw.BAMBOO, *_rod((hx - 0.55, hy + sy * 0.45, zr), (hx + 0.55, hy + sy * 0.45, zr), 0.025, 8),
                  piece="drying racks")
        for yk in np.linspace(hy - 0.4, hy + 0.4, 9):
            m.add(sw.BAMBOO, *_box(hx - 0.52, yk - 0.03, zr + 0.025, hx + 0.52, yk + 0.03, zr + 0.045),
                  piece="drying racks")
    # the loft (sadau) over the bilik: joists on the wall heads, loose boards over them
    for x in np.linspace(-L / 2 + 0.1, L / 2 - 0.1, max(2, round(L / 0.6) + 1)):
        m.add(sw.TIMBER_LIGHT, *_box(x - 0.03, yw1, zp - 0.1, x + 0.03, y3, zp), piece="loft")
    _planks_x(m, rng, sw.TIMBER_LIGHT, "loft", -L / 2, L / 2, y2 + 0.15, y3 - 0.1, zp + 0.03, 0.03, w=0.22,
              gap=0.03)
    # the roof frame: tie beams on the posts, purlins on struts under the rafters' middles
    for x in frames:
        m.add(sw.BELIAN, *_long_box(x - 0.08, y1 - 0.05, zp - 0.32, x + 0.08, y3 + 0.05, zp - 0.15), piece="roof frame")
    for sl in sides:
        zq = sl.at(0.0, hw / 2 / c, -2 * rr - 0.07)[2]
        yq = sl.at(0.0, hw / 2 / c, -2 * rr - 0.07)[1]
        m.add(sw.BELIAN, *_rod((-L / 2 - 0.5, yq, zq), (L / 2 + 0.5, yq, zq), 0.07, 12), piece="roof frame")
        for x in frames:
            m.add(sw.BELIAN, *_rod((x + 0.12, yq, zp - 0.15), (x + 0.12, yq, zq - 0.05), 0.05, 10), piece="roof frame")
    # the gables: bark sheets between the plates and the rafters at each end
    for xe in (-L / 2, L / 2):
        zb = sides[0].at(0.0, 0.0, -2 * rr)[2] - 0.02
        tri = Polygon([(y1 + 0.02, zp), (y3 - 0.02, zp), (yc, zb)])
        nb = max(2, round((y3 - y1) / 0.5))
        for k in range(nb):
            ya = y1 + k * (y3 - y1) / nb
            sheet = tri.intersection(box(ya + 0.004, zp, ya + (y3 - y1) / nb - 0.004, zb))
            if sheet.area > 1e-4:
                yz = np.asarray(shapely.orient_polygons(sheet).exterior.coords)[:-1]
                m.add(sw.BARK, *_xbar(yz, xe - 0.012, xe + 0.012), piece="gable")
    # a bamboo rail along the ruai's front, open in front of each room to step down onto the tanju
    gaps = [x0 + 0.5 * w for x0 in frames[:-1]]
    cuts = [-L / 2] + [g for xg in gaps for g in (xg - 0.5, xg + 0.5)] + [L / 2]
    for xa, xb in zip(cuts[0::2], cuts[1::2]):
        if xb - xa < 0.3:
            continue
        posts = np.linspace(xa + 0.04, xb - 0.04, max(2, round((xb - xa) / 1.0) + 1))
        for x in posts:
            m.add(sw.BAMBOO, *_rod((x, y1 + 0.05, S), (x, y1 + 0.05, S + 0.85), 0.03, 10), piece="rail")
            _lash(m, (x, y1 + 0.05, S + 0.78), (0, 0, 1), 0.03, turns=1)
        for zz in (S + 0.45, S + 0.8):
            m.add(sw.BAMBOO, *_rod((xa, y1 + 0.05 - 0.055, zz), (xb, y1 + 0.05 - 0.055, zz), 0.028, 10),
                  piece="rail")
    # the notched log up to the tanju in front of the middle room
    _notched_ladder(m, zt, yf, x=-L / 2 + w * (R // 2 + 0.5))


# =========================================================================== the Bidayuh baruk
def baruk_posts(D: float) -> int:
    """How many stilts stand in the ring under a baruk *D* across (about every 1.8 m round)."""
    return int(max(6, round(math.pi * D / 1.8)))


def _baruk_sizes(D: float) -> tuple:
    """(gallery width, the wall's radius) of a baruk *D* across."""
    g = min(1.6, max(0.8, 0.15 * D))
    return g, D / 2 - g


def baruk_rafters(D: float) -> int:
    """How many rafters run up the baruk's cone (about every 55 cm round its wall)."""
    return int(min(60, max(12, round(2 * math.pi * _baruk_sizes(D)[1] / 0.55))))


class _Cone:
    """The rafters' top surface of a round roof: a polyline (r, z) from the apex down, turned about the middle.
    s runs down it from the apex; n off it, outwards."""

    def __init__(self, prof):
        self.P = np.asarray(prof, float)
        seg = np.diff(self.P, axis=0)
        self.len = np.linalg.norm(seg, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(self.len)])
        d = seg / self.len[:, None]
        self.nrm = np.column_stack([-d[:, 1], d[:, 0]])  # out and up
        if self.nrm[0, 1] < 0:
            self.nrm = -self.nrm

    def rz(self, s, n):
        """(r, z) at *s* down the surface, *n* off it (arrays)."""
        s, n = np.broadcast_arrays(np.asarray(s, float), np.asarray(n, float))
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.len) - 1)
        t = (s - self.s[i]) / self.len[i]
        p = self.P[i] + (self.P[i + 1] - self.P[i]) * t[..., None]
        nn = self.nrm[i].copy()
        at_kink = np.isclose(s, self.s[np.clip(i, 1, None)]) & (i > 0)
        if np.any(at_kink):  # on a bend: halfway between the two slopes' normals
            m = self.nrm[i[at_kink] - 1] + self.nrm[i[at_kink]]
            nn[at_kink] = m / np.linalg.norm(m, axis=-1, keepdims=True)
        return p + nn * n[..., None]

    def xyz(self, s, n, a):
        rz = self.rz(s, n)
        return np.stack([rz[..., 0] * np.cos(a), rz[..., 0] * np.sin(a), rz[..., 1]], axis=-1)


def _cone_row(cone, s_top, s_butt, tip, n0, tb, tt, teeth, rng, kinks=()):
    """A ring of thatch on *cone*: from s_top down to its butt at s_butt, its leaf tips hanging up to *tip* past
    it all round, *tb* thick at its butt thinning to *tt* at its top."""
    n_a = 2 * teeth
    a = np.linspace(0.0, 2.0 * math.pi, n_a, endpoint=False)
    jit = rng.random(n_a)
    s_lo = np.where(np.arange(n_a) % 2 == 0, s_butt + 0.15 * tip, s_butt + tip * (0.55 + 0.45 * jit))
    mids = [k for k in kinks if s_top < k < s_butt]

    def thick(s):
        f = np.clip(1.0 - (s_butt - s) / max(s_butt - s_top, 1e-6), 0.0, 1.0)
        return tt + (tb - tt) * f

    cols = []  # (s, n) of the cross-section, the same at every angle but its lower edge
    cols.append((np.full(n_a, s_top), np.full(n_a, n0)))
    cols += [(np.full(n_a, k), np.full(n_a, n0)) for k in mids]
    cols.append((s_lo, np.full(n_a, n0)))
    cols.append((s_lo, np.full(n_a, n0 + tb)))
    cols += [(np.full(n_a, k), np.full(n_a, n0 + thick(k))) for k in mids[::-1]]
    cols.append((np.full(n_a, s_top), np.full(n_a, n0 + tt)))
    rings = np.stack([cone.xyz(s, n, a) for s, n in cols], axis=1)  # (n_a, k, 3)
    return _sweep(rings)


def _bent_rod(points, r, n=8):
    """A round member through *points* (bending at each), its sections square to it."""
    P = np.asarray(points, float)
    d = np.diff(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    tang = np.vstack([d[:1], (d[:-1] + d[1:]) / 2, d[-1:]])
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    u0, w0, _ = _basis(tang[0])
    st = []
    for p, t in zip(P, tang):
        t = t / np.linalg.norm(t)
        u = u0 - t * (u0 @ t)
        u /= np.linalg.norm(u)
        w = np.cross(t, u)
        st.append(p + r * (np.outer(np.cos(a), u) + np.outer(np.sin(a), w)))
    return _loft(st)


def _arc_poly(r0, r1, a0, a1, n=None):
    """The ring sector between radii r0, r1 from angle a0 to a1 (in the floor plan)."""
    n = n or max(2, int(abs(a1 - a0) / 0.08) + 1)
    a = np.linspace(a0, a1, n)
    return Polygon(np.vstack([np.column_stack([r1 * np.cos(a), r1 * np.sin(a)]),
                              np.column_stack([r0 * np.cos(a[::-1]), r0 * np.sin(a[::-1])])]))


def hornbill_shapes() -> dict:
    """A carved rhinoceros hornbill (the baruk's crest) in its own (u, v), about 1 m from tail to beak, facing +u,
    its feet at (0, 0): "body" (the bird cut out of one board, its eye pierced through) and "relief" (the raised
    wing, feathers, casque and the ring round its eye)."""
    def stroke(pts, w0, w1):
        p = dc._smooth(np.asarray(pts, float), 3)
        return _band(p, w0, w1)

    body = affinity.translate(affinity.rotate(affinity.scale(Point(0.0, 0.0).buffer(1.0, 24), 0.21, 0.12), 18),
                              0.0, 0.2)
    head = Point(0.2, 0.33).buffer(0.075, 20)
    neck = stroke([(0.08, 0.22), (0.15, 0.3), (0.2, 0.33)], 0.11, 0.1)
    beak = stroke([(0.24, 0.33), (0.36, 0.31), (0.47, 0.25), (0.55, 0.16)], 0.075, 0.012)
    casque = stroke([(0.22, 0.39), (0.32, 0.41), (0.41, 0.42), (0.47, 0.47), (0.46, 0.53), (0.41, 0.52)], 0.05,
                    0.02)
    tail = stroke([(-0.12, 0.15), (-0.3, 0.07), (-0.5, -0.02)], 0.09, 0.14)
    feathers = [Point(-0.52, -0.03).buffer(0.035, 10)]
    for k in (-1, 0, 1):  # the tail's three feather ends
        feathers.append(stroke([(-0.47, -0.01 + 0.045 * k), (-0.58, -0.06 + 0.055 * k)], 0.04, 0.018))
    legs = [stroke([(x, 0.12), (x + 0.01, 0.0)], 0.03, 0.025) for x in (-0.03, 0.05)]
    bird = shapely.unary_union([body, head, neck, beak, casque, tail, *feathers, *legs])
    eye = Point(0.215, 0.345).buffer(0.017, 12)
    bird = bird.difference(eye)
    wing = affinity.translate(affinity.rotate(affinity.scale(Point(0, 0).buffer(1.0, 24), 0.17, 0.075), 20),
                              -0.03, 0.22)
    relief = [wing.exterior.buffer(0.009, 4)]
    for k in range(3):  # the wing's feather rows
        c = affinity.translate(affinity.scale(wing, 0.75 - 0.2 * k, 0.75 - 0.2 * k), -0.03 * k, -0.005 * k)
        relief.append(LineString(np.asarray(c.exterior.coords)[8:20]).buffer(0.006, 3))
    relief.append(stroke([(0.24, 0.4), (0.33, 0.42), (0.42, 0.44), (0.45, 0.48)], 0.012, 0.008))  # casque's ridge
    relief.append(Point(0.215, 0.345).buffer(0.03, 14).difference(eye.buffer(0.006)))
    for k in (-1, 0, 1):
        relief.append(stroke([(-0.18, 0.13 + 0.02 * k), (-0.46, 0.0 + 0.045 * k)], 0.008, 0.006))
    relief = shapely.unary_union(relief).intersection(bird.buffer(0.004))
    return {"body": bird, "relief": relief.difference(eye.buffer(0.004))}


def _band(p, w0, w1):
    """A stroke along the polyline *p*, *w0* wide at its start tapering to *w1* at its end."""
    p = np.asarray(p, float)
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = t / max(t[-1], 1e-9)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    w = (w0 + (w1 - w0) * t)[:, None] / 2
    poly = Polygon(np.vstack([p + nrm * w, (p - nrm * w)[::-1]]))
    return shapely.make_valid(poly).buffer(0)


# Ref: the Bidayuh baruk (head house) is round, unlike the longhouse, raised on hardwood posts 2-3 m up, its floor
# of bamboo or wood, walls of bamboo, a steep conical thatched roof that sheds rain quickly, a hornbill crest on
# top (Sarawak Cultural Village Bidayuh houses; Atlantis Press "Baruk, a traditional house of Bidayuh in Borneo";
# Lonely Planet Annah Rais headhouse; museum.sarawak.gov.my Bidayuh architecture)
def _baruk(m, v):
    """A Bidayuh round head house: a ring of belian stilts and a middle post, radial joists on a ring beam, a floor
    of split bamboo slats, round walls of upright bamboo strips bound with bamboo hoops, a door and three shuttered
    windows, a railed gallery round the walls, a tall cone of atap thatch on bamboo rafters flaring out over the
    gallery, a propped hatch, a carved hornbill finial on top, a hearth inside and a notched log ladder up."""
    rng = np.random.default_rng(1003)
    D, S, H = v["diameter"], v["stilt"], v["roof_h"]
    R = D / 2
    _g, Rw = _baruk_sizes(D)
    W = BARUK_WALL
    za = S + W + H  # the thatch's tip
    n_p = baruk_posts(D)
    ap = -math.pi / 2 + math.pi / n_p + 2 * math.pi * np.arange(n_p) / n_p  # posts clear of the ladder
    rp = R - 0.35
    # the stilts, the ring beam and the hub under the joists, the radial joists
    for a in ap:
        m.add(sw.BELIAN, *_rod((rp * math.cos(a), rp * math.sin(a), 0.0), (rp * math.cos(a), rp * math.sin(a),
                                                                           S - 0.355), 0.1, 16, r1=0.09), piece="posts")
    m.add(sw.BELIAN, *_rod((0.0, 0.0, 0.0), (0.0, 0.0, za - 0.3), 0.14, 16, r1=0.1, seg=1.5), piece="posts")
    ring = ds.circle(0, 0, rp + 0.09, 2 * n_p).difference(ds.circle(0, 0, rp - 0.09, 2 * n_p))
    m.add(sw.BELIAN, *ds.prism(ring, S - 0.355, S - 0.155), piece="ring beams")
    m.add(sw.BELIAN, *ds.prism(ds.circle(0, 0, 0.36, 16).difference(ds.circle(0, 0, 0.15, 16)), S - 0.355,
                               S - 0.155), piece="ring beams")
    for a in ap:
        u = np.array([math.cos(a), math.sin(a), 0.0])
        t = np.array([-math.sin(a), math.cos(a), 0.0])
        r0, r1 = 0.16, R - 0.05
        m.add(sw.BELIAN, *_obox(u * (r0 + r1) / 2 + (0, 0, S - 0.095), u * (r1 - r0) / 2, t * 0.04, (0, 0, 0.06)),
              piece="joists")
    # the floor: split bamboo slats across the joists, cut round
    wsl, gap = 0.07, 0.012
    n_s = int(round(D / (wsl + gap)))
    prof = np.array(_half_round(wsl, 0.03, 5))
    for yk in np.linspace(-R + wsl / 2, R - wsl / 2, n_s):
        hx = math.sqrt(max(R * R - yk * yk, 0.0))
        if hx < 0.15:
            continue
        hx -= rng.uniform(0.0, 0.015)
        m.add(sw.BAMBOO, *_xbar(prof + (yk, S - 0.03), -hx, hx), piece="floor")
    # the round wall of upright split bamboo, its door at the front and three windows
    door_a, dw, dh, th = -math.pi / 2, 0.85, 1.7, 0.15
    wins = [0.0, math.pi / 2, math.pi]
    win_w, win_lo, win_hi = 0.9, 0.8, 1.55
    n_w = int(round(2 * math.pi * Rw / 0.1))
    da = 2 * math.pi / n_w
    t_w = 0.03
    for k in range(n_w):
        a0, a1 = k * da + 0.04 * da, (k + 0.96) * da
        am = (a0 + a1) / 2
        spans = [(S, S + W - 0.12)]
        if abs(math.remainder(am - door_a, 2 * math.pi)) < (dw / 2 + 0.1) / Rw:
            spans = [(S + th + dh + 0.1, S + W - 0.12)]
        for wa in wins:
            if abs(math.remainder(am - wa, 2 * math.pi)) < (win_w / 2 + 0.06) / Rw:
                spans = [(S, S + win_lo), (S + win_hi, S + W - 0.12)]
        ri, ro = Rw - t_w / 2, Rw + t_w / 2
        ang = np.array([a0, am, a1])
        pts = np.vstack([np.column_stack([ri * np.cos(ang[[0, 2]]), ri * np.sin(ang[[0, 2]])])[::-1],
                         np.column_stack([ro * np.cos(ang), ro * np.sin(ang)])])
        pts[4] *= (ro + 0.008) / ro  # the strip's rounded outer face
        for za_, zb_ in spans:
            m.add(sw.BAMBOO, *_zbar(pts, za_, zb_), piece="walls")
    # bamboo hoops round the wall, lashed to it, open at the door
    gap_a = (dw / 2 + 0.12) / Rw
    for zb in (S + 0.35, S + 0.7, S + 2.0):
        arc = _arc_poly(Rw + t_w / 2, Rw + t_w / 2 + 0.045, door_a + gap_a, door_a + 2 * math.pi - gap_a)
        m.add(sw.BAMBOO, *ds.prism(arc, zb, zb + 0.045), piece="wall bands")
        for a in np.arange(door_a + gap_a + 0.2, door_a + 2 * math.pi - gap_a - 0.1, 1.1 / Rw):
            c = ((Rw + t_w / 2 + 0.022) * math.cos(a), (Rw + t_w / 2 + 0.022) * math.sin(a), zb + 0.0225)
            _lash(m, c, (-math.sin(a), math.cos(a), 0.0), 0.024, turns=2)
    m.add(sw.BELIAN, *ds.prism(ds.circle(0, 0, Rw + 0.07, 64).difference(ds.circle(0, 0, Rw - 0.06, 64)),
                               S + W - 0.12, S + W), piece="wall plate")
    # the door: a grooved plank leaf in its frame over a raised threshold
    yd = -Rw
    leaf = affinity.translate(_grooved_leaf(dw - 0.02, 0.035, 4), 0.0, yd - t_w / 2 - 0.04)
    m.add(sw.TIMBER_LIGHT, *ds.prism(leaf, S + th + 0.005, S + th + dh), piece="door")
    m.add(sw.BELIAN, *_box(-dw / 2 - 0.12, yd - 0.1, S, dw / 2 + 0.12, yd + 0.08, S + th), piece="door frame")
    for sx in (-1, 1):
        m.add(sw.BELIAN, *_box(sx * (dw / 2 + 0.01), yd - 0.08, S + th, sx * (dw / 2 + 0.09), yd + 0.06,
                               S + th + dh + 0.1), piece="door frame")
    m.add(sw.BELIAN, *_box(-dw / 2 - 0.15, yd - 0.08, S + th + dh, dw / 2 + 0.15, yd + 0.06, S + th + dh + 0.12),
          piece="door frame")
    # the windows: a sill and head in each, a plank shutter hung from the head and propped open on a stick
    for wa in wins:
        u = np.array([math.cos(wa), math.sin(wa), 0.0])
        t = np.array([-math.sin(wa), math.cos(wa), 0.0])
        base = u * (Rw + 0.03)
        for zz in (S + win_lo - 0.06, S + win_hi):
            m.add(sw.TIMBER_LIGHT, *_obox(base + (0, 0, zz + 0.03), u * 0.06, t * (win_w / 2 + 0.08), (0, 0, 0.03)),
                  piece="shutters")
        tilt = math.radians(55)
        hinge = base + u * 0.05 + (0, 0, S + win_hi)
        down = -math.cos(tilt) * np.array([0, 0, 1.0]) + math.sin(tilt) * u  # from the hinge to the bottom edge
        ln = win_hi - win_lo + 0.08
        out = np.cross(t, down)
        m.add(sw.TIMBER_LIGHT, *_obox(hinge + down * ln / 2, down * ln / 2, t * (win_w / 2 + 0.05), out * 0.015),
              piece="shutters")
        foot = base + u * 0.04 + (0, 0, S + win_lo - 0.03)
        m.add(sw.TIMBER_LIGHT, *_rod(foot, hinge + down * (ln - 0.05), 0.015, 6), piece="shutters")
    # the gallery's railing: bamboo posts round the floor's edge, two rails between them, open at the ladder
    rr_ = R - 0.07
    gap_r = 0.6 / rr_
    n_rp = max(6, int(round(2 * math.pi * rr_ / 1.2)))
    ar = np.linspace(door_a + gap_r, door_a + 2 * math.pi - gap_r, n_rp)
    pts = [np.array([rr_ * math.cos(a), rr_ * math.sin(a)]) for a in ar]
    for p in pts:
        m.add(sw.BAMBOO, *_rod((*p, S), (*p, S + 0.92), 0.03, 10), piece="railing")
        _lash(m, (*p, S + 0.86), (0, 0, 1), 0.03, turns=1)
    for p0, p1 in zip(pts[:-1], pts[1:]):
        for zz in (S + 0.48, S + 0.86):
            m.add(sw.BAMBOO, *_rod((*p0, zz), (*p1, zz), 0.024, 8), piece="railing")
    # the roof: rafters from the middle post over the wall plate, flaring out flatter over the gallery
    rr = 0.045
    z_w = S + W + 2 * rr
    z0r = za - 0.32
    Re = R - 0.25
    tan_main = (z0r - z_w) / Rw
    tan_skirt = min(tan_main, math.tan(math.radians(30)))
    cone = _Cone([(0.0, z0r), (Rw, z_w), (Re, z_w - (Re - Rw) * tan_skirt)])
    s_k, s_end = cone.s[1], cone.s[2]
    n_r = baruk_rafters(D)
    for k in range(n_r):
        a = 2 * math.pi * (k + 0.5) / n_r
        ss = np.array([0.25, s_k, s_end - 0.1])
        P = cone.xyz(ss, np.full(3, -rr), np.full(3, a))
        m.add(sw.BAMBOO, *_bent_rod(P, rr, 8), piece="rafters")
        _lash(m, cone.xyz(s_k - 0.08, -rr, a), P[1] - P[0], rr, turns=1)
    # the thatch: rings of atap from the eave up to the cap, each on its batten hoop
    rb = 0.02
    n0, tb, tt = 2 * rb, 0.13, 0.03
    s_cap = 0.55 / max(cone.rz(1.0, 0.0)[0], 1e-6)  # where r = 0.55
    s_cap = min(s_cap, s_k * 0.3)
    s_fr = s_end + 0.03
    C = thatch_courses(s_fr - s_cap)
    exp = (s_fr - 0.05 - s_cap) / C
    for i in range(C):
        sb = s_fr - 0.05 - i * exp
        st = max(s_cap - 0.1 + 0.004 * i, sb - 3 * exp)
        r_mid = float(cone.rz(sb, 0.0)[0])
        teeth = int(min(160, max(12, round(2 * math.pi * r_mid / TOOTH))))
        m.add(sw.ATAP, *_cone_row(cone, st, sb, 0.07, n0, tb, tt, teeth, rng, kinks=(s_k,)), piece="thatch")
        rh = float(cone.rz(st + 0.1, rb)[0])
        zh = float(cone.rz(st + 0.1, rb)[1])
        m.add(sw.BAMBOO, *_torus((0, 0, zh), (0, 0, 1), rh, rb, max(12, int(rh * 14)), 4), piece="battens")
    r_fr = float(cone.rz(s_fr, 0.0)[0])
    m.add(sw.ATAP, *_cone_row(cone, s_fr - 0.3, s_fr, 0.16, n0 - 0.04, tb + 0.14, tb + 0.14,
                              int(min(240, max(16, round(2 * math.pi * r_fr / FRINGE_TOOTH)))), rng),
          piece="eave fringe")
    # the cap over the cone's tip, bound with rattan
    rc, zc = cone.rz(s_cap, n0 + tb * 0.5)
    m.add(sw.ATAP, *sw.lathe([(0.0, zc - 0.12), (rc + 0.04, zc - 0.12), (rc + 0.06, zc + 0.05),
                              (0.6 * rc, zc + 0.5 * (za - zc)), (0.0, za)], 24), piece="thatch")
    for k in range(3):
        zz = zc + 0.1 + 0.12 * k
        rr_k = rc + 0.06 - (rc + 0.06 - 0.6 * rc) * (zz - zc - 0.05) / (0.5 * (za - zc) - 0.05)
        m.add(sw.RATTAN, *_torus((0, 0, zz), (0, 0, 1), rr_k, 0.014, 24, 5), piece="lashings")
    # the hatch: a panel of the thatch hinged at its top and propped open for light and smoke
    sh0, sh1 = s_k * 0.45, s_k * 0.45 + min(1.3, 0.35 * s_k)
    ah = 0.0
    p_top = cone.xyz(sh0, n0 + tb + 0.02, ah)
    p_bot = cone.xyz(sh1, n0 + tb + 0.02, ah)
    tng = np.array([-math.sin(ah), math.cos(ah), 0.0])
    down = p_bot - p_top
    ln = float(np.linalg.norm(down))
    down /= ln
    out = np.cross(tng, down)
    if out[2] < 0:
        out = -out
    lift = math.radians(28)
    d2 = down * math.cos(lift) + out * math.sin(lift)
    o2 = np.cross(tng, d2)
    o2 = o2 if o2 @ out > 0 else -o2
    m.add(sw.ATAP, *_obox(p_top + d2 * ln / 2 + o2 * 0.06, d2 * ln / 2, tng * 0.55, o2 * 0.06), piece="hatch")
    m.add(sw.BAMBOO, *_rod(p_bot, p_top + d2 * ln * 0.95, 0.018, 6), piece="battens")
    # the finial: a turned belian spire through the cap, a carved hornbill on it
    prof = [(0.0, za - 0.3), (0.09, za - 0.3), (0.09, za + 0.08), (0.13, za + 0.1), (0.13, za + 0.17),
            (0.08, za + 0.2), (0.065, za + 0.8), (0.1, za + 0.84), (0.1, za + 0.9), (0.06, za + 0.93),
            (0.05, za + 1.15), (0.075, za + 1.2), (0.0, za + FINIAL)]
    m.add(sw.BELIAN, *sw.lathe(prof, 20), piece="finial")
    hb = hornbill_shapes()
    sc = 0.85
    for geom, t2 in ((hb["body"], 0.025), (hb["relief"], 0.036)):
        geom = affinity.translate(affinity.scale(geom, sc, sc, origin=(0, 0)), 0.12, za + 0.2)  # perched by it
        _put(m, sw.BELIAN, geom, -t2, t2, "hornbill")
    # the hearth inside, three stones on it
    hx, hy = 0.75, 0.55
    m.add(sw.TERRACOTTA, *_box(hx - 0.45, hy - 0.45, S, hx + 0.45, hy + 0.45, S + 0.2), piece="hearth")
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        m.add(sw.GRANITE, *ds._ellipsoid(hx + 0.15 * math.cos(a), hy + 0.15 * math.sin(a), S + 0.25, 0.075, 0.065,
                                        0.055, 10, 6), piece="hearth stones")
    # the notched log up to the gallery
    _notched_ladder(m, S, -R)


# =========================================================================== the Orang Ulu aso panel
HEAD_W, UNIT_W, TAIL_W = 0.5, 0.5, 0.25  # the motif's half head, each body scroll and the tail, in motif heights


def _curl(start, heading, r0, turns, sense, lead=(), k=26):
    """The centre line of a curl: through the *lead* points to *start*, then a spiral leaving *start* along
    *heading* (degrees) and winding *turns* times (*sense* +1 anticlockwise, -1 clockwise) in to a quarter of its
    first radius *r0*."""
    h = math.radians(heading)
    hx, hz = math.cos(h), math.sin(h)
    nx, nz = (-hz, hx) if sense > 0 else (hz, -hx)  # towards the spiral's middle
    cx, cz = start[0] + r0 * nx, start[1] + r0 * nz
    a0 = math.atan2(start[1] - cz, start[0] - cx)
    t = np.linspace(0.0, 1.0, max(8, int(k * turns)))
    r = r0 * (1.0 - 0.75 * t)
    a = a0 + sense * t * turns * 2 * math.pi
    spiral = np.column_stack([cx + r * np.cos(a), cz + r * np.sin(a)])
    pts = np.vstack([np.asarray(lead, float).reshape(-1, 2), spiral]) if len(lead) else spiral
    return pts, (cx, cz)


def _scroll(start, heading, r0, turns, sense, w0, w1, lead=()):
    """(the stroke of a curl, its middle, its centre line)."""
    pts, c = _curl(start, heading, r0, turns, sense, lead)
    return _band(dc._smooth(pts, 2), w0, w1), c, pts


def aso_units(width: float, height: float) -> int:
    """How many body scrolls run out each side of the aso's head on a panel *width* by *height*."""
    b, mg = _aso_margins(width, height)
    hwi, hi = width / 2 - b - mg, height - 2 * (b + mg)
    return int(min(MAX_UNITS, max(0, math.floor((hwi / hi - HEAD_W - TAIL_W) / UNIT_W + 0.25))))


def _aso_margins(width, height):
    b = min(0.12, max(0.03, 0.06 * min(width, height)))  # the painted border
    return b, 0.02 * height


def _aso_half(n_units: int) -> dict:
    """The right half of the aso motif (x >= 0) in motif units (1 tall), its head's middle on x = 0: lists of
    shapes by layer, and the centre lines grooves are cut along."""
    fills, lines, accents, teeth, eyes = [], [], [], [], []
    # the eye: an almond with a spiral cut in it and a red pupil
    eye = affinity.scale(Point(0.17, 0.6).buffer(1.0, 24), 0.095, 0.075)
    fills.append(eye)
    eyes.append(Point(0.17, 0.6).buffer(0.03, 16))
    pts, _c = _curl((0.235, 0.6), 90, 0.05, 1.1, 1)
    lines.append(pts)
    # the brow curling down over the eye, the crest curling back off the top of the head
    st, _c, ln = _scroll((0.3, 0.73), -60, 0.07, 1.25, -1, 0.065, 0.02, lead=[(0.03, 0.74), (0.14, 0.79), (0.26, 0.77)])
    fills.append(st)
    lines.append(ln[: len(ln) // 2])
    st, c, ln = _scroll((0.32, 0.93), -15, 0.06, 1.3, -1, 0.05, 0.018, lead=[(0.05, 0.83), (0.16, 0.91), (0.27, 0.94)])
    fills.append(st)
    accents.append(Point(c).buffer(0.016, 10))
    # the snout and its curling nostril
    fills.append(_band(np.array([(0.0, 0.72), (0.0, 0.42)]), 0.09, 0.07))
    st, c, ln = _scroll((0.03, 0.42), 0, 0.05, 1.2, 1, 0.05, 0.015)
    fills.append(st)
    # the upper jaw curling up, the lower jaw curling down
    st, c, ln = _scroll((0.38, 0.37), 60, 0.075, 1.4, 1, 0.075, 0.02, lead=[(0.0, 0.33), (0.18, 0.31), (0.33, 0.33)])
    fills.append(st)
    lines.append(ln[: int(len(ln) * 0.55)])
    accents.append(Point(c).buffer(0.02, 10))
    st, c, ln = _scroll((0.37, 0.1), -50, 0.06, 1.3, -1, 0.065, 0.02, lead=[(0.0, 0.12), (0.18, 0.1), (0.32, 0.11)])
    fills.append(st)
    lines.append(ln[: int(len(ln) * 0.55)])
    # the teeth: small ones and a fang from the upper jaw, short ones up from the lower jaw
    for k, x in enumerate((0.045, 0.1, 0.155, 0.21)):
        teeth.append(Polygon([(x - 0.022, 0.3), (x + 0.022, 0.3), (x + 0.002, 0.235 - 0.006 * (k % 2))]))
    teeth.append(_band(dc._smooth(np.array([(0.27, 0.3), (0.275, 0.2), (0.25, 0.135)]), 2), 0.055, 0.012))
    for x in (0.08, 0.15, 0.22):
        teeth.append(Polygon([(x - 0.02, 0.13), (x + 0.02, 0.13), (x, 0.185)]))
    teeth.append(_band(dc._smooth(np.array([(0.32, 0.13), (0.315, 0.22), (0.335, 0.28)]), 2), 0.045, 0.01))
    # the tongue: a red curl lolling between the jaws
    pts, _c = _curl((0.07, 0.2), -20, 0.035, 1.0, 1, lead=[(0.0, 0.21)])
    accents.append(_band(dc._smooth(pts, 2), 0.035, 0.012))
    # the cheek running out into the body, a curl on it, and a curl over the ear
    fills.append(_band(dc._smooth(np.array([(0.33, 0.52), (0.44, 0.48), (0.52, 0.42)]), 2), 0.06, 0.05))
    st, c, _ln = _scroll((0.42, 0.5), 75, 0.07, 1.3, -1, 0.04, 0.012)
    fills.append(st)
    accents.append(Point(c).buffer(0.014, 8))
    st, c, _ln = _scroll((0.4, 0.82), 20, 0.045, 1.2, -1, 0.03, 0.01, lead=[(0.33, 0.76)])
    fills.append(st)
    # the body: a big scroll over a small counter-scroll in each unit, tendrils (kelawit) curling off them
    for i in range(n_units):
        x0 = HEAD_W + i * UNIT_W
        fills.append(_band(dc._smooth(np.array([(x0, 0.42), (x0 + 0.25, 0.37), (x0 + UNIT_W + 0.02, 0.42)]), 2),
                           0.055, 0.05))
        st, c, ln = _scroll((x0 + 0.02, 0.62), 80, 0.24, 1.3, -1, 0.09, 0.022, lead=[(x0 - 0.01, 0.44)])
        fills.append(st)
        lines.append(ln[: int(len(ln) * 0.6)])
        accents.append(Point(c).buffer(0.032, 14))
        st, c, ln = _scroll((x0 + 0.03, 0.21), -90, 0.1, 1.3, 1, 0.05, 0.015, lead=[(x0 + 0.01, 0.4)])
        fills.append(st)
        accents.append(Point(c).buffer(0.018, 10))
        for p, hd, r, sense in (((x0 + 0.1, 0.8), 125, 0.045, 1), ((x0 + 0.28, 0.86), 60, 0.035, 1),
                                ((x0 + 0.43, 0.77), 20, 0.045, -1), ((x0 + 0.49, 0.52), -25, 0.04, -1),
                                ((x0 + 0.28, 0.1), -30, 0.04, 1), ((x0 + 0.23, 0.2), 40, 0.03, -1),
                                ((x0 + 0.4, 0.3), -60, 0.035, 1)):
            st, c, _ln = _scroll(p, hd, r, 1.15, sense, 0.03, 0.008)  # the kelawit, long and very curly
            fills.append(st)
    # the tail: a last curl rolling up
    x0 = HEAD_W + n_units * UNIT_W
    st, c, ln = _scroll((x0 + 0.05, 0.42), 20, 0.11, 1.5, 1, 0.06, 0.015, lead=[(x0 - 0.02, 0.42)])
    fills.append(st)
    accents.append(Point(c).buffer(0.02, 10))
    st, c, _ln = _scroll((x0 + 0.12, 0.66), 70, 0.045, 1.1, -1, 0.025, 0.008, lead=[(x0 + 0.05, 0.5)])
    fills.append(st)
    return {"fills": fills, "lines": lines, "accents": accents, "teeth": teeth, "eyes": eyes}


def aso_shapes(width: float, height: float) -> dict:
    """The painted aso of a panel *width* by *height* in its own (x, z), symmetric about x = 0: "fills" (its body,
    grooves cut out of it), "grooves" (the cut-in lines along its scrolls, black), "outlines" (black round every
    shape), "accents" (red eyes, tongue and spiral centres), "teeth", "eyes", and the "border"."""
    b, mg = _aso_margins(width, height)
    hwi, hi = width / 2 - b - mg, height - 2 * (b + mg)
    n = aso_units(width, height)
    span = HEAD_W + n * UNIT_W + TAIL_W
    s = min(hi, hwi / span)
    fx = hwi / (span * s)
    z0 = b + mg + (hi - s) / 2
    half = _aso_half(n)

    def place(g):
        g = affinity.affine_transform(g, [s * fx, 0.0, 0.0, s, 0.0, z0])
        return shapely.unary_union([g, affinity.scale(g, -1.0, 1.0, origin=(0, 0))])

    inner = box(-width / 2 + b, b, width / 2 - b, height - b)
    body = shapely.unary_union(half["fills"] + half["teeth"]).simplify(0.0012, preserve_topology=False)
    fills = place(body).intersection(inner)
    ow = 0.012 * s
    grooves = place(shapely.unary_union([LineString(dc._smooth(np.asarray(p, float), 2)) for p in half["lines"]
                                         if len(p) > 1])).buffer(0.0065 * s, 4)
    grooves = grooves.intersection(fills.buffer(-0.01 * s))
    outlines = fills.buffer(ow, 6).difference(fills.buffer(-0.4 * ow, 6)).intersection(inner)
    accents = place(shapely.unary_union(half["accents"] + half["eyes"]))
    red_line = box(-width / 2 + b + 0.35 * b, 0.35 * b + b, width / 2 - b - 0.35 * b, height - b - 0.35 * b)
    red_line = red_line.difference(red_line.buffer(-0.012 * s))
    border = box(-width / 2, 0.0, width / 2, height).difference(inner)
    return {"fills": fills.difference(grooves), "grooves": grooves, "outlines": outlines,
            "accents": shapely.unary_union([accents, red_line]), "teeth": place(shapely.unary_union(half["teeth"])),
            "eyes": place(shapely.unary_union(half["eyes"])), "border": border, "size": s}


# Ref: the aso, the dog-dragon guardian of Kenyah and Kayan art, drawn as a stylised head with curling jaws and
# fangs, its body and the long curly kelawit tendrils spreading out symmetrically; painted by colouring the ground
# round the figure so the motif stands out as if carved; black outlines on a white or yellow ground with red
# (Met Museum Kenyah-Kayan architectural ornament; Art of the Ancestors "Kayanic art"; Sarawak Museum "The sense
# of order of Orang Ulu decorative arts"; Orang Ulu longhouse at Sarawak Cultural Village)
def _panel_aso(m, v):
    """A board of a few planks hung on the wall with the aso painted and carved on it in relief: the fills stand
    *relief* proud, cut-in grooves along the scrolls, black outlines standing a little prouder round every shape,
    red eyes, tongue and spiral centres, all inside a painted black border with a red line inside it."""
    W, H, rel = v["width"], v["height"], v["relief"]
    yellow = int(round(v["ground"])) == 1
    ground, fill = (sw.MOTIF_YELLOW, sw.MOTIF_WHITE) if yellow else (sw.MOTIF_WHITE, sw.MOTIF_YELLOW)
    # the board: planks edge to edge, their front edges chamfered
    n = max(3, math.ceil(H / 0.3))
    hp = H / n
    for k in range(n):
        za, zb = k * hp + (0.0008 if k else 0.0), (k + 1) * hp - (0.0008 if k < n - 1 else 0.0)  # hairline joints
        c = min(0.006, hp / 10)
        yz = [(0.0, za), (0.0, zb), (-BOARD + c, zb), (-BOARD, zb - c), (-BOARD, za + c), (-BOARD + c, za)]
        m.add(ground, *_xbar(yz, -W / 2, W / 2), piece="board")
    sh = aso_shapes(W, H)
    tol = max(TOL, 0.0012 * sh["size"])  # a small motif needs fewer points
    back = -BOARD + 0.002  # every raised layer starts just inside the board
    _put(m, sw.MOTIF_BLACK, sh["border"], -(BOARD + 0.8 * rel), 0.0, "border", tol)
    _put(m, sw.MOTIF_BLACK, sh["grooves"], -(BOARD + 0.45 * rel), back, "grooves", tol, strip=0.5)
    _put(m, fill, sh["fills"], -(BOARD + rel), back, "fills", tol, strip=0.5)
    _put(m, sw.MOTIF_BLACK, sh["outlines"], -(BOARD + rel + PROUD), back, "outlines", tol, strip=0.5)
    _put(m, sw.MOTIF_RED, sh["accents"], -(BOARD + rel + 0.5 * PROUD), back, "accents", tol)


DESIGNS = (
    ds.Design("longhouse_section", KIND, "Iban longhouse section", "ground",
              "A run of Iban longhouse (rumah panjai) family rooms on belian stilts, the covered ruai gallery, the "
              "open tanju deck of split bamboo, a notched log ladder and one long atap roof",
              (_P("rooms", "Rooms", 4, 1, 20, 1, "", 0), _P("room_w", "Room width", 4.5, 3.0, 6.0, 0.1),
               _P("depth", "Depth", 15.0, 10.0, 20.0, 0.5), _P("stilt", "Stilt height", 2.8, 1.5, 5.0, 0.1),
               _P("pitch", "Roof pitch", 42, 30, 55, 1, "°", 0))),
    ds.Design("roof_atap", KIND, "Atap thatch roof", "ground",
              "A steep gable roof of nipa palm thatch (atap): rows overlapping down the slope on bamboo battens, a "
              "thick ragged eave and a folded ridge cap tied down with rattan",
              (_P("length", "Length", 10.0, 2.0, 60.0, 0.5), _P("width", "Width", 8.0, 3.0, 16.0, 0.5),
               _P("pitch", "Pitch", 45, 30, 60, 1, "°", 0), _P("overhang", "Eaves overhang", 1.0, 0.3, 2.0, 0.1))),
    ds.Design("baruk", KIND, "Bidayuh head house", "ground",
              "A Bidayuh round head house (baruk) on a ring of stilts: round bamboo walls, a railed gallery, a tall "
              "cone of atap thatch with a hatch, a carved hornbill finial and a notched log ladder",
              (_P("diameter", "Diameter", 8.0, 5.0, 12.0, 0.5), _P("stilt", "Stilt height", 2.5, 1.5, 4.0, 0.1),
               _P("roof_h", "Roof height", 7.0, 4.0, 12.0, 0.5))),
    ds.Design("panel_aso", KIND, "Orang Ulu aso panel", "facade",
              "A Kenyah or Kayan board painted and carved with the aso dog-dragon: curling jaws and fangs in the "
              "middle, scrolls and kelawit tendrils spreading both ways, black outlines on white or yellow with red",
              (_P("width", "Width", 3.0, 0.8, 8.0), _P("height", "Height", 1.2, 0.4, 3.0),
               _P("relief", "Relief", 0.03, 0.02, 0.04, 0.005, "m", 3),
               _P("ground", "Ground (0 white, 1 yellow)", 0, 0, 1, 1, "", 0))),
)
BUILDERS: dict = {"longhouse_section": _longhouse_section, "roof_atap": _roof_atap, "baruk": _baruk,
                  "panel_aso": _panel_aso}

sw.register(DESIGNS, BUILDERS)
