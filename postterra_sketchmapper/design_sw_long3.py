"""Longhouse pieces, part 3 of the Sarawak kinds (design_sarawak.py): a Kenyalang festival pole with its carved
hornbill, an engkeramba guardian post, a pua motif relief panel, a pandong bamboo festival altar, a langkau farm hut,
tree bark wall sheets, a bilik door with its high threshold, a bamboo pole drying rack, a log rice mortar with its
pestles and an exposed longhouse roof frame.

Each is modelled the way it is really built: every post, beam, rafter, slat, bamboo culm (with its node rings and
hollow cut ends), rattan lashing, peg and thatch row is its own closed piece; carvings are relief in several depths
(raised shapes with cut-in grooves, openwork scrolls, painted parts per colour). Irregular pieces (thatch rows, bark
sheets, hewn surfaces) come from a fixed seed, so the same sizes always give the same model.

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front (into the wall for wall pieces), z up, from the piece's bottom (front-bottom) middle."""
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

# colours of this module's own (each gets a word below)
PUA_CLOTH = (128, 38, 30)  # the rust red-brown of an engkudu-dyed pua kumbu
PUA_PATTERN = (226, 206, 160)  # its cream ikat motifs
OFFERING = (236, 226, 196)  # rice cakes, eggs and rice
LEAF_GREEN = (92, 126, 58)  # betel leaves and leaf packets
ASH = (96, 92, 88)  # hearth ash and earth
CLOTH_BLUE = (52, 70, 110)  # a sarong drying on the rack
PAINT_GREEN = (46, 128, 84)  # the green and blue accents on a painted kenyalang
PAINT_BLUE = (40, 86, 150)
WORDS = {PUA_CLOTH: "pua cloth", PUA_PATTERN: "pua pattern", OFFERING: "offerings", LEAF_GREEN: "leaves",
         ASH: "ash", CLOTH_BLUE: "drying cloth", PAINT_GREEN: "green paint", PAINT_BLUE: "blue paint"}


# =========================================================================== shared pieces
def _solid(V, F):
    """(V, F) facing outwards (flipped if its volume came out negative)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _axes(d, up=ds.Z):
    """(e1, e2) unit vectors across the unit direction *d*, with e1 x e2 = d (e1 level when it can be)."""
    d = np.asarray(d, float)
    e1 = np.cross(d, up)
    if np.linalg.norm(e1) < 1e-9:
        e1 = np.cross(d, ds.X)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _place(VF, p0, d):
    """(V, F) built along +z from the origin, stood along unit direction *d* from *p0* (keeps it facing out)."""
    V, F = VF
    d = np.asarray(d, float) / np.linalg.norm(d)
    e1, e2 = _axes(d)
    return V[:, :1] * e1 + V[:, 1:2] * e2 + V[:, 2:3] * d + np.asarray(p0, float), F


def _round(p0, p1, prof, n=16):
    """A round piece from p0 to p1 whose radius follows *prof*: (t, r) pairs, t in metres from p0 (0 .. length)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    loop = [(0.0, 0.0)] + [(max(r, 1e-4), min(max(t, 0.0), L)) for t, r in prof] + [(0.0, L)]
    return _place(sw.lathe(loop, n), p0, (p1 - p0) / L)


def _rod(p0, p1, r0, r1=None, n=12):
    L = float(np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float)))
    return _round(p0, p1, [(0.0, r0), (L, r0 if r1 is None else r1)], n)


def _bamboo(p0, p1, r, n=12, node=0.32, hollow=True, seed=0):
    """A bamboo culm from p0 to p1, *r* in radius: raised node rings every *node* metres (a little uneven) and, with
    *hollow*, its cut ends hollow down to the first diaphragm. One closed piece."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    rng = np.random.default_rng(abs(int(seed)))
    ri, cut = 0.62 * r, min(0.04, 0.2 * L)
    out = []
    t = node * (0.45 + 0.3 * rng.random())
    while t < L - 0.06:
        out.append(t)
        t += node * (0.85 + 0.3 * rng.random())
    prof = [(0.0, r)]
    for t in out:
        rr = r * (1.0 - 0.06 * t / max(L, 1e-9))
        prof += [(t - 0.014, rr), (t - 0.005, rr * 1.07), (t + 0.005, rr * 1.07), (t + 0.014, rr)]
    prof.append((L, r * 0.94))
    if hollow and L > 0.15:
        loop = ([(0.0, cut), (ri, cut), (ri, 0.0)] + [(rr, tt) for tt, rr in prof]
                + [(ri * 0.94, L), (ri * 0.94, L - cut), (0.0, L - cut)])
        return _place(sw.lathe(loop, n), p0, (p1 - p0) / L)
    return _round(p0, p1, prof, n)


def _box_along(p0, p1, w, h, ch=0.0, up=ds.Z):
    """A sawn timber w x h (h towards *up*) from p0 to p1, its long edges chamfered by *ch*."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    d /= L
    es = np.cross(d, up)
    if np.linalg.norm(es) < 1e-9:
        es = np.cross(d, ds.Y if abs(d[1]) < 0.9 else ds.X)
    es /= np.linalg.norm(es)
    et = np.cross(d, es)
    a, b, c = w / 2, h / 2, min(ch, 0.45 * min(w, h))
    if c > 1e-6:
        sec = Polygon([(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c),
                       (-a, -b + c)])
    else:
        sec = box(-a, -b, a, b)
    V, F = ds.extrude(sec, es, et, 0.0, L)
    return _solid(V + p0, F)


def _torus(c, axis, R, r, n=14, k=6):
    """A closed ring (a rattan wrap) round *axis* through *c*: *R* to its middle, *r* thick."""
    e1, e2 = _axes(np.asarray(axis, float) / np.linalg.norm(axis))
    d = np.cross(e1, e2)
    u = np.linspace(0, 2 * math.pi, n, endpoint=False)
    v = np.linspace(0, 2 * math.pi, k, endpoint=False)
    U, W = np.meshgrid(u, v, indexing="ij")
    rad = R + r * np.cos(W)
    P = (rad[..., None] * (np.cos(U)[..., None] * e1 + np.sin(U)[..., None] * e2) + (r * np.sin(W))[..., None] * d)
    V = P.reshape(-1, 3) + np.asarray(c, float)
    i, j = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")
    a, b = i * k + j, ((i + 1) % n) * k + j
    cc, dd = ((i + 1) % n) * k + (j + 1) % k, i * k + (j + 1) % k
    F = np.vstack([np.column_stack([a.ravel(), b.ravel(), cc.ravel()]),
                   np.column_stack([a.ravel(), cc.ravel(), dd.ravel()])])
    return _solid(V, F)


def _lash(m, c, axis, r, wraps=3, thick=0.007, gap=None, piece="rattan ties", n=10):
    """A rattan lashing: *wraps* rings tight round a member *r* in radius along *axis* at *c* (each cane a ring
    *n* round and 4 across: lashings come by the hundred, so they stay light to draw)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    gap = 2.3 * thick if gap is None else gap
    for i in range(wraps):
        s = (i - (wraps - 1) / 2) * gap
        m.add(sw.RATTAN, *_torus(np.asarray(c, float) + s * axis, axis, r + 0.6 * thick, thick, n, 4), piece=piece)


def _cross_lash(m, c, a1, a2, r1, r2, thick=0.007, piece="rattan ties", n=10):
    """A rattan lashing where two members cross: wraps round each and two diagonal wraps round both."""
    a1, a2 = np.asarray(a1, float) / np.linalg.norm(a1), np.asarray(a2, float) / np.linalg.norm(a2)
    c = np.asarray(c, float)
    for s in (-1, 1):
        m.add(sw.RATTAN, *_torus(c + s * (r2 + 1.5 * thick) * a1, a1, r1 + 0.6 * thick, thick, n, 4), piece=piece)
    for diag in (a1 + a2, a1 - a2):
        if np.linalg.norm(diag) > 1e-6:
            m.add(sw.RATTAN, *_torus(c, np.cross(diag, np.cross(a1, a2)) if np.linalg.norm(np.cross(a1, a2)) > 1e-6
                                     else a1, 0.75 * (r1 + r2) + thick, thick, n, 4), piece=piece)


def _sheet(P, thick):
    """A closed slab *thick* thick round the grid of points *P* (ns, nt, 3): a curled sheet (bark, cloth)."""
    P = np.asarray(P, float)
    ns, nt = P.shape[:2]
    du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1)
    N = np.cross(du, dv)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    top, bot = P + N * thick / 2, P - N * thick / 2
    V = np.vstack([top.reshape(-1, 3), bot.reshape(-1, 3)])
    off = ns * nt
    idx = np.arange(off).reshape(ns, nt)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    F = [np.column_stack([a, b, c]), np.column_stack([a, c, d]),
         np.column_stack([a, c, b]) + off, np.column_stack([a, d, c]) + off]
    ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    p, q = ring, np.roll(ring, -1)
    F += [np.column_stack([p, p + off, q + off]), np.column_stack([p, q + off, q])]
    return _solid(V, np.vstack(F))


def _manifold(geom, area=1e-8):
    """The polygons of *geom*, any hole that touches the outline or another hole at a point opened out a hair
    (a valid shape, but given depth such a point would join faces along one edge more than twice)."""
    out = []
    for poly in _polygons(shapely.make_valid(geom).buffer(0), area):
        rings = list(poly.interiors)
        bad = [h for i, h in enumerate(rings)
               if h.distance(poly.exterior) < 1e-5 or any(h.distance(o) < 1e-5 for o in rings[:i] + rings[i + 1:])]
        if bad:
            poly = poly.difference(shapely.unary_union([Polygon(h).buffer(3e-5, 2) for h in bad]))
            out += _polygons(poly, area)
        else:
            out.append(poly)
    return out


def _relief(m, colour, geom, y0, y1, piece, xform=None, at=(0.0, 0.0, 0.0)):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1 (y0 < y1), then
    moved by *xform* (a 4x4 matrix, if given) and *at*."""
    for poly in _manifold(geom):
        V, F = ds.front_profile(poly, y0, y1)
        if xform is not None:
            V = V @ xform[:3, :3].T + xform[:3, 3]
            V, F = _solid(V, F)
        m.add(colour, V + np.asarray(at, float), F, piece=piece)


def _clean(geom, tol=TOL):
    return shapely.make_valid(geom.simplify(tol)).buffer(0)


def _spiral(cx, cz, r0, r1, turns, start=0.0, n=None, cw=False):
    """Points of a spiral round (cx, cz) from radius r0 (its outer end) in to r1, *turns* times round."""
    n = n or max(12, int(28 * turns))
    t = np.linspace(0.0, 1.0, n)
    a = start + (-1 if cw else 1) * 2 * math.pi * turns * t
    r = r0 + (r1 - r0) * t
    return np.column_stack([cx + r * np.cos(a), cz + r * np.sin(a)])


def _hook(p0, p1, curl, width, turns=1.1, cw=False, res=6):
    """A hooked scroll: a stroke from p0 to p1 that curls into a spiral *curl* across at p1, *width* thick."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    a0 = math.atan2(d[1], d[0]) + (-1 if cw else 1) * math.pi / 2
    c = p1 + (curl / 2) * np.array([math.cos(a0), math.sin(a0)])
    start = math.atan2(p1[1] - c[1], p1[0] - c[0])
    sp = _spiral(c[0], c[1], curl / 2, curl * 0.12, turns, start, cw=not cw)
    line = LineString(np.vstack([p0, sp]))
    return line.buffer(width / 2, res).union(Point(sp[-1]).buffer(width * 0.62, res))


def _rng(*key):
    return np.random.default_rng(abs(hash(tuple(round(float(k), 4) for k in key))) % (2 ** 32))


# =========================================================================== the lesung (log rice mortar)
# Ref: the lesung is one log hollowed into a bowl and waisted ("anvil-shaped" in the Cambridge MAA photograph of a
# Bidayuh mortar and risong pestles); two or three people pound with long alu pestles, thick at both ends; a mortar
# can weigh about 20 kg (Ngajat Lesong dance, JKKN). Rice is winnowed beside it on a round rattan tray (chapan).
def mortar_profile(H: float, D: float) -> list:
    """(r, z) loop of a lesung *H* tall and *D* across: a flared foot with a carved collar, a waist, a raised
    band, the wide top with a rounded lip and the bowl hollowed into it (its bottom on the axis)."""
    R = D / 2
    bowl = 0.45 * H  # how deep the bowl goes
    out = [(0.0, 0.0), (R * 0.96, 0.0), (R, 0.03 * H), (R * 0.98, 0.07 * H), (R * 0.86, 0.09 * H),
           (R * 0.88, 0.12 * H), (R * 0.86, 0.15 * H)]
    for t in np.linspace(0.0, 1.0, 9)[1:-1]:  # the waist, curved
        out.append((R * (0.86 - 0.26 * math.sin(math.pi * t)), 0.15 * H + t * 0.55 * H))
    out += [(R * 0.86, 0.70 * H), (R * 0.9, 0.72 * H), (R * 0.9, 0.76 * H), (R * 0.88, 0.78 * H),
            (R * 0.96, 0.84 * H), (R, 0.92 * H)]
    for a in np.radians(np.linspace(0.0, 90.0, 5))[1:]:  # the rounded lip
        out.append((R - 0.04 * D * (1 - math.cos(a)), 0.92 * H + 0.08 * H * math.sin(a)))
    inner = R * 0.66
    out += [(inner, H), (inner * 0.98, H - 0.02 * H)]
    for a in np.radians(np.linspace(0.0, 90.0, 7))[1:]:  # the bowl, rounded at the bottom
        out.append((inner * 0.98 * math.cos(a), H - 0.02 * H - (bowl - 0.02 * H) * math.sin(a)))
    out[-1] = (0.0, H - bowl)
    return out


def _lesung(m, v):
    H, D, n, L = v["height"], v["diameter"], int(round(v["pestles"])), v["length"]
    prof = mortar_profile(H, D)
    V, F = sw.lathe([(r, z) for r, z in prof], 40)
    r = np.hypot(V[:, 0], V[:, 1])
    a = np.arctan2(V[:, 1], V[:, 0])
    rough = 1.0 + 0.008 * np.sin(7 * a + 1.3) + 0.006 * np.sin(13 * a)  # adze facets round the log
    keep = (r > 1e-9) & (V[:, 2] < 0.9 * H) & (V[:, 2] > 0.0)
    V[keep, 0] *= rough[keep]
    V[keep, 1] *= rough[keep]
    m.add(sw.BELIAN, V, F, piece="mortar")
    # the carved rings: rattan-like bands cut round the collar and the waist
    for z, rr in ((0.105 * H, 0.87), (0.74 * H, 0.905)):
        m.add(sw.TIMBER_LIGHT, *_moved_rz(_torus((0, 0, 0), ds.Z, rr * D / 2, 0.006 + 0.004 * D, 40, 6), z),
              piece="carved rings")
    # padi in the bowl: a heap of grain
    inner = 0.66 * D / 2
    bowl_top = H - 0.18 * H
    rng = _rng(H, D)
    heap = [(0.0, H - 0.45 * H + 0.01), (inner * 0.8, bowl_top - 0.06 * H), (inner * 0.92, bowl_top),
            (inner * 0.5, bowl_top + 0.03 * H), (0.0, bowl_top + 0.045 * H)]
    m.add(OFFERING, *sw.lathe(heap, 24), piece="rice")
    for k in range(18):  # loose grains on the heap
        t, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0, inner * 0.7)
        c = (rr * math.cos(t), rr * math.sin(t), bowl_top + 0.045 * H * (1 - rr / inner) + 0.002)
        m.add(OFFERING, *ds._ellipsoid(*c, 0.006, 0.0035, 0.003, 6, 4), piece="rice")
    # the pestles lean side by side on the rim, their feet on the deck
    rp = 0.045
    t = math.radians(-30.0)
    out = np.array([math.cos(t), math.sin(t), 0.0])
    side = np.array([-math.sin(t), math.cos(t), 0.0])
    Rr = D / 2
    for k in range(n):
        off = (k - (n - 1) / 2) * 2.6 * rp
        along = math.sqrt(max(Rr ** 2 - off ** 2, 1e-6))
        rim = out * (along + rp * 0.8) + side * off + (0.0, 0.0, H + rp * 0.5)
        foot = out * (along + 0.62 * H + 0.1 + 0.04 * k) + side * off * 1.15 + (0.0, 0.0, rp)
        d = (rim - foot) / np.linalg.norm(rim - foot)
        bottom = foot - d * rp * 0.9  # so its round end touches the ground
        top = bottom + d * L
        m.add(sw.TIMBER_LIGHT, *_round(bottom, top, pestle_profile(L, rp), 18), piece="pestles")
        for s in (0.42, 0.58):  # finger grooves bound with rattan at the grip
            _lash(m, bottom + d * L * s, d, rp * 0.62, wraps=4, thick=0.004, piece="rattan grips", n=14)
    # the winnowing tray (chapan) on the deck close beside it: a shallow round tray of rattan strips woven over and
    # under, its rim a rattan hoop bound on with wraps of split cane
    R = 0.32
    c = np.array([-(D / 2 + R + 0.04), -0.12, 0.0])
    m.add(sw.RATTAN, *_moved_xyz(sw.lathe([(0.0, 0.0), (R * 0.95, 0.01), (R, 0.045), (R * 0.93, 0.05),
                                            (R * 0.93, 0.03), (0.0, 0.018)], 36), c), piece="winnowing tray")
    m.add(sw.RATTAN, *_moved_xyz(_torus((0, 0, 0), ds.Z, R * 0.98, 0.012, 36, 6), c + (0, 0, 0.047)), piece="tray rim")
    for k in range(28):  # the binding round the rim
        a = 2 * math.pi * k / 28
        d = np.array([math.cos(a), math.sin(a), 0.0])
        m.add(sw.BAMBOO, *_torus(c + d * R * 0.98 + (0, 0, 0.047), np.cross(ds.Z, d), 0.016, 0.0028, 8, 4),
              piece="rim binding")

    def floor(rr):  # the tray's inside floor, rising to the rim
        return 0.018 + 0.012 * min(1.0, rr / (0.93 * R))

    pitch, sw_ = 0.04, 0.032
    for axis in (0, 1):
        for i in range(-6, 7):
            o = i * pitch
            half = math.sqrt(max((0.9 * R) ** 2 - o * o, 0.0))
            if half < 0.05:
                continue
            u = np.linspace(-half, half, max(6, int(2 * half / 0.012)))
            # over and under: each strip rises over one crossing strip and dips under the next, the crossing
            # strips the other way round
            lift = 0.0016 * np.cos(math.pi * (u / pitch + i + axis))
            pts = []
            for v in (-sw_ / 2, sw_ / 2):
                xy = np.column_stack([u, np.full_like(u, o + v)]) if axis == 0 else np.column_stack(
                    [np.full_like(u, o + v), u])
                z = np.array([floor(math.hypot(*q)) for q in xy]) + 0.0022 + lift
                pts.append(np.column_stack([xy, z]) + c)
            m.add(sw.RATTAN, *_sheet(np.stack(pts, axis=1), 0.0024), piece="tray weave")


def pestle_profile(L: float, r: float) -> list:
    """(t, r) along an alu pestle *L* long: round ends, thick heads, a slim grip in the middle."""
    out = []
    for a in np.radians(np.linspace(0.0, 90.0, 5)):
        out.append((r * (1 - math.cos(a)) * 0.9, r * math.sin(a) + 1e-4))
    for t, k in ((0.12, 1.0), (0.18, 0.92), (0.3, 0.7), (0.5, 0.64), (0.7, 0.7), (0.82, 0.92), (0.88, 1.0)):
        out.append((t * L, k * r))
    for a in np.radians(np.linspace(90.0, 0.0, 5)):
        out.append((L - r * (1 - math.cos(a)) * 0.9, r * math.sin(a) + 1e-4))
    return out


def _moved_rz(VF, z):
    return ds._moved(VF, 0.0, 0.0, z)


def _moved_xyz(VF, c):
    return ds._moved(VF, *c)


# =========================================================================== the bamboo drying rack
# Ref: on the tanju (open deck) of Iban longhouses on the Lemanak, Skrang and Batang Ai, padi, pepper, cloth and
# rattan are dried on racks of crossed bamboo legs, about 1.5-2 m apart, carrying long bamboo poles lashed with
# split rattan; bamboo culms about 6-8 cm thick with nodes every 30-40 cm (catalogue research, longhouse photos).
def rack_frames(length: float, spacing: float) -> int:
    """How many crossed-leg frames carry a drying rack *length* long with frames about *spacing* apart."""
    return max(2, int(round(length / spacing)) + 1)


def _drying_rack(m, v):
    L, H, n_rails, sp = v["length"], v["height"], int(round(v["rails"])), v["spacing"]
    n = rack_frames(L, sp)
    xs = np.linspace(-L / 2 + 0.25, L / 2 - 0.25, n)
    r_leg, r_rail = 0.03, 0.032
    crotch = H - 0.2  # where the legs cross: the top rail lies in the fork
    spread = 0.38 * H  # half the legs' spread on the deck
    rail_z = [crotch + r_rail - 0.01]
    for k in range(1, n_rails):  # lower rails tied to the legs' outer faces, side by side
        rail_z.append(crotch - 0.32 * H * ((k + 1) // 2))
    for i, x in enumerate(xs):
        lean = 0.02 * math.sin(1.7 * i)  # each frame stands a little differently
        for s in (-1, 1):
            foot = np.array([x + (0.02 * s), s * spread, 0.0])
            cross = np.array([x - (0.02 * s), 0.0, crotch])
            d = (cross - foot) / np.linalg.norm(cross - foot)
            tip_len = (H - crotch) / d[2]
            top = cross + d * tip_len + (lean, 0, 0)
            top[2] = H
            m.add(sw.BAMBOO, *_bamboo(foot, top, r_leg, 12, 0.34, seed=int(31 * i + s)), piece="uprights")
        _cross_lash(m, (x, 0.0, crotch - 0.03), ds.Y, ds.Z, r_leg, r_leg, 0.006)  # the fork, bound
        # a foot block under each leg (belian off-cut, keeps the bamboo off the wet deck)
        for s in (-1, 1):
            m.add(sw.BELIAN, *_box_along((x - 0.08, s * spread, 0.0), (x + 0.08, s * spread, 0.0), 0.12, 0.05,
                                         0.008, up=ds.Z), piece="foot blocks")
    for k, z in enumerate(rail_z):
        if k == 0:
            y = 0.0
        else:
            side = -1 if k % 2 else 1
            # the legs' y at height z, outside them
            y = side * (spread * (1 - z / crotch) + r_leg + r_rail)
        m.add(sw.BAMBOO, *_bamboo((-L / 2, y, z), (L / 2, y, z), r_rail, 12, 0.36, seed=97 + k), piece="rails")
        for x in xs:
            if k == 0:
                _lash(m, (x + 0.06, 0.0, z), ds.X, r_rail, 3, 0.006)
            else:
                _cross_lash(m, (x, y - side * (r_rail * 0.3), z), ds.X, ds.Z, r_rail, r_leg, 0.006)
    # cloth and a rattan mat hung over the top rail to dry
    zc = rail_z[0] + r_rail
    for j, (x0, x1, drop, colour, piece) in enumerate(((xs[0] + 0.2, xs[0] + 0.2 + min(1.4, 0.7 * (xs[1] - xs[0])),
                                                        0.55 * H, CLOTH_BLUE, "drying cloth"),
                                                       (xs[-2] + 0.15, xs[-2] + 0.15 + min(1.1, 0.6 * (xs[1] - xs[0])),
                                                        0.4 * H, sw.RATTAN, "rattan mat"))):
        P = _draped(x0, x1, zc, drop, r_rail, seed=j)
        m.add(colour, *_sheet(P, 0.006 if j == 0 else 0.01), piece=piece)


def _draped(x0, x1, z_top, drop, r, seed=0):
    """A cloth hung over a level pole along x at height *z_top*: down both sides, folds rippling across."""
    rng = np.random.default_rng(seed)
    ns, nt = 18, 22
    s = np.linspace(x0, x1, ns)
    t = np.linspace(-1.0, 1.0, nt)
    P = np.zeros((ns, nt, 3))
    ph = rng.uniform(0, 6.28)
    for i, x in enumerate(s):
        for j, u in enumerate(t):
            if abs(u) <= 0.3:  # over the pole
                ang = u / 0.3 * math.pi / 2
                y, z = (r + 0.006) * math.sin(ang), z_top - r + (r + 0.006) * math.cos(ang)
            else:
                k = (abs(u) - 0.3) / 0.7
                y = math.copysign(r + 0.006 + 0.02 * k, u)
                z = z_top - r - k * drop
            fold = 0.025 * math.sin(9.0 * (x - x0) + ph) * min(1.0, abs(u) * 1.6)
            P[i, j] = (x, y + math.copysign(fold, u) if abs(u) > 0.3 else y, z)
    return P


# =========================================================================== the exposed roof frame
# Ref: Iban longhouses are built bay by bay, one bilik (family room) to a bay of about 3.5-6 m; a row of tall posts
# under the ridge (the tiang pemun line, the first post raised with ritual), wall posts under the wall plates, tie
# beams across each post row, purlins carried on struts, round-pole rafters (kasau) about 8-10 cm thick at about
# 0.5-0.6 m, and split-bamboo laths about 0.3 m apart that the atap is tied to; joints lashed with rattan (Sather,
# "Posts, hearths and thresholds"; Sarawak Museum longhouse model; Sarawak Cultural Village Iban longhouse).
FRAME_WALL_H = 3.2  # m: the tops of the wall plates above the ruai floor
FRAME_EAVE = 0.9  # m: how far the rafters run out past the wall plates
MAX_RAFTERS = 240  # rafters a side at most (a very long house gets them further apart)
LATH_STEP = 0.3


def frame_layout(length: float, bay: float, rafter: float) -> tuple:
    """(bays, rafters a side) of a roof frame *length* long, bays about *bay* long, rafters about *rafter* apart."""
    bays = max(1, int(round(length / bay)))
    per_side = min(MAX_RAFTERS, int(math.floor(length / rafter + 1e-9)) + 1)
    return bays, per_side


def _roof_frame(m, v):
    L, S, pitch, bay, sp = v["length"], v["span"], math.radians(v["pitch"]), v["bay"], v["rafter"]
    bays, per_side = frame_layout(L, bay, sp)
    tn = math.tan(pitch)
    half = S / 2
    ridge = FRAME_WALL_H + half * tn
    xs = np.linspace(-L / 2 + 0.12, L / 2 - 0.12, bays + 1)  # the post rows
    big = per_side > 120  # a very long frame: fewer sides to each round member
    nseg = 8 if big else 14
    post, tie = 0.22, (0.16, 0.24)
    for i, x in enumerate(xs):
        # the middle post (to the ridge) and the two wall posts, belian, hewn with chamfers
        m.add(sw.BELIAN, *_box_along((x, 0, 0.0), (x, 0, ridge - 0.2), post, post, 0.025), piece="posts")
        for s in (-1, 1):
            zt = FRAME_WALL_H - 0.16 + 0.1 * tn  # up to the wall plate
            m.add(sw.BELIAN, *_box_along((x, s * (half - 0.1), 0.0), (x, s * (half - 0.1), zt), post * 0.9,
                                         post * 0.9, 0.02), piece="posts")
        for y in (-(half - 0.1), 0.0, half - 0.1):
            m.add(sw.GRANITE, *_moved_xyz(sw.lathe([(0, 0), (0.2, 0), (0.17, 0.06), (0, 0.06)], 10), (x, y, -0.06)),
                  piece="footings")
        # the tie beam across the row, its ends run past the wall posts
        m.add(sw.BELIAN, *_box_along((x, -half - 0.25, FRAME_WALL_H - 0.42), (x, half + 0.25, FRAME_WALL_H - 0.42),
                                     tie[0], tie[1], 0.02, up=ds.Z), piece="tie beams")
        # pegs through the tie beam into each post
        for y in (-(half - 0.1), 0.0, half - 0.1):
            m.add(sw.TIMBER_LIGHT, *_rod((x - 0.12, y, FRAME_WALL_H - 0.42), (x + 0.12, y, FRAME_WALL_H - 0.42),
                                         0.018, 0.016, 8), piece="pegs")
        # struts from the middle post up to the purlins
        for s in (-1, 1):
            p0 = np.array([x, s * 0.11, FRAME_WALL_H + 0.1])
            p1 = np.array([x, s * half / 2, FRAME_WALL_H + half / 2 * tn - 0.14])
            m.add(sw.BELIAN, *_box_along(p0, p1, 0.1, 0.12, 0.012, up=ds.X), piece="struts")
    # wall plates along the top of the wall posts, the ridge beam and a purlin halfway up each slope
    for s in (-1, 1):
        zp = FRAME_WALL_H - 0.09 + 0.1 * tn  # its top just under the rafters
        m.add(sw.BELIAN, *_box_along((-L / 2, s * (half - 0.1), zp), (L / 2, s * (half - 0.1), zp), 0.2, 0.18, 0.02),
              piece="wall plates")
        zu = FRAME_WALL_H + half / 2 * tn - 0.07
        m.add(sw.BELIAN, *_box_along((-L / 2, s * half / 2, zu), (L / 2, s * half / 2, zu), 0.14, 0.14, 0.015),
              piece="purlins")
    m.add(sw.BELIAN, *_box_along((-L / 2, 0, ridge - 0.1), (L / 2, 0, ridge - 0.1), 0.18, 0.2, 0.02),
          piece="ridge beam")
    # the rafters: round poles over the wall plate, the purlin and the ridge, crossing at the top
    rx = np.linspace(-L / 2 + 0.06, L / 2 - 0.06, per_side)
    r = 0.045
    run = half + FRAME_EAVE
    cs = math.cos(pitch)
    for k, x in enumerate(rx):
        for s in (-1, 1):
            low = np.array([x, s * run, FRAME_WALL_H - FRAME_EAVE * tn + r / cs])
            high = np.array([x, -s * 0.18, ridge + r / cs + 0.18 * tn])
            Lr = float(np.linalg.norm(high - low))
            m.add(sw.TIMBER_LIGHT, *_round(low, high, [(0, r * 1.1), (0.5 * Lr, r), (Lr, r * 0.85)], nseg),
                  piece="rafters")
        if not big or k % 2 == 0:  # the crossing over the ridge, bound
            _lash(m, (x, 0.0, ridge + r * 0.9), ds.Y, r * 1.6, 2, 0.007, n=10)
        if not big:
            for s in (-1, 1):  # tied down to the purlins and the wall plates
                for yy, zz in ((s * half / 2, FRAME_WALL_H + half / 2 * tn), (s * (half - 0.1), FRAME_WALL_H)):
                    _lash(m, (x, yy, zz + 0.02), ds.Y, r * 1.2, 2, 0.006, gap=0.05, n=10)
    # split-bamboo laths across the rafters, for the atap
    run_len = run / cs
    for s in (-1, 1):
        for k in range(int((run_len - 0.4) / LATH_STEP) + 1):
            t = 0.2 + k * LATH_STEP
            y = s * (run - t * cs)
            z = FRAME_WALL_H - FRAME_EAVE * tn + t * math.sin(pitch) + 2 * r / cs + 0.012
            m.add(sw.BAMBOO, *_box_along((-L / 2, y, z), (L / 2, y, z), 0.045, 0.016, 0.004), piece="laths")


# =========================================================================== the Kenyalang festival pole
# Ref: the carved kenyalang (rhinoceros hornbill) is the centrepiece of the Gawai Kenyalang; at its climax the
# figure is set on a tall pole put through a hole in its body, adorned with offerings and ornaments, then kept in the
# loft (Met Museum 2007.359; NHB Singapore 1137932, a carving 79 x 99.7 cm). Carvings have a huge casque curling
# up into an openwork spiral, a long beak, a long upturned tail, openwork scrolls on the back and behind the head,
# and are painted all over in red, yellow, white and black with green or blue touches (Penn Museum 105576, 337348:
# "large openwork spiral for the horn", "round openwork crest"; Horniman 5.498: white beak, red upper spiral, painted
# three-feather wings; MOA Vancouver: blue-black, orange-pink, mint green and yellow). The bird is shown perched,
# its wings folded, on a short collar round the pole's top (Barbier-Mueller kenyalang).
BIRD_WORDS = ("bird", "neck", "head", "beak", "casque", "tail", "wings", "scrolls")


def _loft_x(xs, cz, ry, rz, cy=None, n=16):
    """A closed body through upright oval sections at each x (centre height *cz*, half-widths *ry*, *rz*)."""
    xs = np.asarray(xs, float)
    k = len(xs)
    cy = np.zeros(k) if cy is None else np.asarray(cy, float)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rings = [np.column_stack([np.full(n, x), y + r1 * np.cos(a), z + r2 * np.sin(a)])
             for x, y, z, r1, r2 in zip(xs, cy, cz, ry, rz)]
    V = np.vstack(rings + [np.array([[xs[0], cy[0], cz[0]], [xs[-1], cy[-1], cz[-1]]])])
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k - 1):
        lo, hi = s * n, (s + 1) * n
        F += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
    c0, c1 = k * n, k * n + 1
    F += [np.column_stack([np.full(n, c0), j, i]), np.column_stack([np.full(n, c1), (k - 1) * n + i, (k - 1) * n + j])]
    return _solid(V, np.vstack(F))


def _body_at(x):
    """(centre z, half-width, half-height) of the kenyalang's body at *x* (clamped to the body's length)."""
    u = min(1.0, max(0.0, (x + 0.2) / 0.3))
    f = math.sqrt(min(1.0, max(0.05, math.sin(math.pi * (0.08 + 0.84 * u)))))
    return 0.1 + 0.02 * u, 0.064 * f, 0.074 * f


def _wing_point(side, x, t, lift=0.0):
    """A point on the folded wing (side +1: the bird's left) at *x* along the body, *t* (0 its lower, scalloped
    edge, 1 its top edge) up it, *lift* out from its inner face: it hugs the body's side and runs back over the
    tail."""
    along = (0.06 - x) / 0.32
    cz, ry, rz = _body_at(x)
    feather = 0.18 * abs(math.sin(math.pi * along * 5))  # the scalloped ends of the primary feathers
    lo = -0.35 + 0.8 * along + feather * (1 - along)
    hi = 0.8 - 0.3 * along
    z = cz + rz * (lo + t * (hi - lo))
    q = min(0.97, abs(z - cz) / rz)
    y = ry * math.sqrt(1 - q * q) if x >= -0.2 else 0.0
    return np.array([x, side * (max(y, 0.022) + 0.004 + lift), z])


def _wing(m, side: int):
    """One folded wing: a carved green-painted sheet lying along the body, its primary feathers painted in yellow
    stripes, a red shoulder patch."""
    xs = np.linspace(0.06, -0.26, 28)
    P = np.array([[_wing_point(side, x, t) for t in np.linspace(0.0, 1.0, 8)] for x in xs])
    m.add(PAINT_GREEN, *_sheet(P, 0.008), piece="wings")
    for k in range(3):  # the feathers' painted stripes, running back to the tips
        t0 = 0.18 + 0.27 * k
        P = np.array([[_wing_point(side, x, t, 0.0055) for t in np.linspace(t0, t0 + 0.09, 3)]
                      for x in np.linspace(-0.02 - 0.03 * k, -0.24, 16)])
        m.add(sw.MOTIF_YELLOW, *_sheet(P, 0.002), piece="yellow paint")
    P = np.array([[_wing_point(side, x, t, 0.0055) for t in np.linspace(0.45, 0.95, 5)]
                  for x in np.linspace(0.05, -0.04, 6)])
    m.add(sw.MOTIF_RED, *_sheet(P, 0.002), piece="red paint")


def bird_shapes() -> dict:
    """The flat carved parts of a kenyalang 1 long (x from the tail's end at -0.5 to the beak's tip at 0.5), in
    (x, z): "casque", "tail", "scrolls" (a list), "feathers" (raised chevrons on the tail), "red" (the casque's
    painted spiral), "black" (tail bands), "white" (the tail's tips)."""
    spiral = _spiral(0.36, 0.355, 0.105, 0.018, 1.35, start=-math.pi / 2, cw=False)
    line = LineString(np.vstack([[(0.245, 0.25), (0.33, 0.25)], spiral]))
    casque = line.buffer(0.017, 6).union(Polygon([(0.235, 0.215), (0.4, 0.205), (0.39, 0.245), (0.25, 0.285)]))
    casque = casque.union(Point(spiral[-1]).buffer(0.024, 8))
    red = line.buffer(0.006, 4).intersection(casque.buffer(-0.006))
    # the tail: a long board rising from the body, ending in five scalloped feathers, hooks on its edges
    top = [(-0.15, 0.16), (-0.26, 0.2), (-0.38, 0.27), (-0.47, 0.34)]
    bottom = [(-0.44, 0.215), (-0.36, 0.16), (-0.26, 0.1), (-0.15, 0.06)]
    lobes = []
    for k in range(5):  # the feathers' rounded ends along the tail's end
        t = k / 4
        cx, cz = -0.47 + 0.03 * t, 0.34 - 0.125 * t
        lobes.append(Point(cx - 0.012, cz).buffer(0.019, 8))
    tail = Polygon(top + bottom).union(shapely.unary_union(lobes))
    tail = tail.union(_hook((-0.3, 0.225), (-0.33, 0.3), 0.045, 0.014, 1.1, res=5))
    tail = tail.union(_hook((-0.25, 0.11), (-0.3, 0.07), 0.04, 0.013, 1.1, cw=True, res=5))
    tail = tail.difference(shapely.unary_union([Point(-0.22, 0.13).buffer(0.012, 8),
                                                Point(-0.33, 0.2).buffer(0.013, 8)]))  # pierced
    feathers = []
    for k in range(6):
        x = -0.2 - k * 0.042
        zc = 0.11 + 0.75 * (-0.15 - x) * 0.55
        v = LineString([(x + 0.018, zc + 0.04), (x, zc), (x + 0.018, zc - 0.04)]).buffer(0.0045, 3)
        feathers.append(v)
    feathers = shapely.unary_union(feathers).intersection(tail.buffer(-0.008))
    black = shapely.unary_union([box(x, 0.0, x + 0.014, 0.5) for x in (-0.24, -0.33, -0.42)]).intersection(
        tail.buffer(-0.004))
    white = tail.intersection(box(-0.55, 0.0, -0.455, 0.6)).buffer(-0.003)
    scrolls = [_hook((x, 0.155), (x + 0.025, 0.25), 0.05, 0.012, 1.15, cw=True, res=5) for x in (-0.13, -0.06, 0.01)]
    scrolls += [_hook((x, 0.05), (x - 0.02, -0.025), 0.04, 0.011, 1.1, res=5) for x in (-0.15, 0.075)]
    scrolls.append(_hook((0.17, 0.27), (0.1, 0.34), 0.055, 0.012, 1.2, res=5))
    scrolls.append(_hook((0.07, 0.2), (0.03, 0.28), 0.04, 0.01, 1.1, res=5))
    return {"casque": _clean(casque, 3e-4), "tail": _clean(tail, 3e-4), "scrolls": [_clean(s, 3e-4) for s in scrolls],
            "feathers": _clean(feathers, 3e-4), "red": _clean(red, 3e-4), "black": _clean(black, 3e-4),
            "white": _clean(white, 3e-4)}


def _bird(m):
    """A kenyalang 1 long, beak towards +x, its feet's perch at about (-0.03, 0, 0), carved and painted all over:
    a yellow body ringed in red and black with red carved scales, a red neck and head, a white beak banded in black,
    a red casque with a yellow spiral, a red tail banded yellow with black feathers and white tips, green folded
    wings and red openwork scrolls inlaid in green."""
    s = bird_shapes()
    # body, neck and head
    u = np.linspace(0.0, 1.0, 13)
    xs = -0.2 + 0.3 * u
    f = np.sqrt(np.clip(np.sin(math.pi * (0.08 + 0.84 * u)), 0.05, 1.0))
    m.add(sw.MOTIF_YELLOW, *_loft_x(xs, 0.1 + 0.02 * u, 0.064 * f, 0.074 * f, n=20), piece="bird")
    for x0, x1, col, pc in ((-0.13, -0.1, sw.MOTIF_RED, "red paint"), (-0.04, -0.01, sw.MOTIF_RED, "red paint"),
                            (-0.095, -0.085, sw.MOTIF_BLACK, "black paint"), (-0.005, 0.005, sw.MOTIF_BLACK,
                                                                               "black paint"),
                            (0.05, 0.075, PAINT_BLUE, "blue paint")):  # painted rings round the body
        xb = np.linspace(x0, x1, 3)
        cz, ry, rz = zip(*[_body_at(x) for x in xb])
        m.add(col, *_loft_x(xb, cz, np.array(ry) + 0.003, np.array(rz) + 0.003, n=20), piece=pc)
    un = np.linspace(0.0, 1.0, 8)
    m.add(sw.MOTIF_RED, *_loft_x(0.05 + 0.15 * un, 0.125 + 0.09 * un ** 1.2, 0.04 - 0.004 * un, 0.046 - 0.004 * un,
                                 n=18), piece="neck")
    xw = np.linspace(0.08, 0.1, 3)  # a white collar where the neck leaves the body
    uw = (xw - 0.05) / 0.15
    m.add(sw.MOTIF_WHITE, *_loft_x(xw, 0.125 + 0.09 * uw ** 1.2, 0.04 - 0.004 * uw + 0.003,
                                   0.046 - 0.004 * uw + 0.003, n=18), piece="white paint")
    m.add(sw.MOTIF_RED, *ds._ellipsoid(0.205, 0.0, 0.228, 0.066, 0.05, 0.062, 18, 10), piece="head")
    # the beak: upper and lower bills with a groove between, curving down to a point, white banded in black
    ub = np.linspace(0.0, 1.0, 14)
    xb = 0.24 + 0.26 * ub
    m.add(sw.MOTIF_WHITE, *_loft_x(xb, 0.222 - 0.085 * ub ** 1.5, 0.028 * (1 - ub) + 0.003, 0.03 * (1 - ub) + 0.003,
                                   n=16), piece="beak")
    ul = np.linspace(0.0, 1.0, 10)
    m.add(sw.MOTIF_WHITE, *_loft_x(0.24 + 0.19 * ul, 0.19 - 0.065 * ul ** 1.5, 0.024 * (1 - ul) + 0.003,
                                   0.014 * (1 - ul) + 0.002, n=14), piece="beak")
    for x0, x1, col, pc in ((0.25, 0.27, sw.MOTIF_YELLOW, "yellow paint"), (0.33, 0.35, sw.MOTIF_BLACK, "black paint"),
                            (0.4, 0.415, sw.MOTIF_BLACK, "black paint"), (0.455, 0.465, sw.MOTIF_BLACK,
                                                                           "black paint")):
        xk = np.linspace(x0, x1, 3)
        uk = (xk - 0.24) / 0.26
        m.add(col, *_loft_x(xk, 0.222 - 0.085 * uk ** 1.5, 0.028 * (1 - uk) + 0.0055, 0.03 * (1 - uk) + 0.0055,
                            n=16), piece=pc)
    # the casque: a big openwork spiral rising off the beak, red with a yellow spiral painted along it
    _relief(m, sw.MOTIF_RED, s["casque"], -0.016, 0.016, "casque")
    for y0, y1 in ((-0.019, -0.0155), (0.0155, 0.019)):
        _relief(m, sw.MOTIF_YELLOW, s["red"], y0, y1, "yellow paint")
    # the tail board: red, with raised black feather chevrons, yellow bands and white tips on both faces
    _relief(m, sw.MOTIF_RED, s["tail"], -0.01, 0.01, "tail")
    for sg in (-1, 1):
        lo, hi = sorted((sg * 0.0095, sg * 0.0145))
        _relief(m, sw.MOTIF_BLACK, s["feathers"], lo, hi, "feather carving")
        lo, hi = sorted((sg * 0.0095, sg * 0.0125))
        _relief(m, sw.MOTIF_YELLOW, s["black"], lo, hi, "yellow paint")
        _relief(m, sw.MOTIF_WHITE, s["white"], lo, hi, "white paint")
        dots = shapely.unary_union([Point(x, 0.205 + 0.62 * (-0.15 - x) * 0.55).buffer(0.008, 8)
                                    for x in (-0.205, -0.29, -0.375)]).intersection(s["tail"].buffer(-0.006))
        _relief(m, PAINT_BLUE, dots, lo, hi, "blue paint")
    # the wings, folded along the body
    for side in (-1, 1):
        _wing(m, side)
    # openwork scrolls on the back, under the belly, behind the head and on the neck: red, inlaid in green
    for sc in s["scrolls"]:
        _relief(m, sw.MOTIF_RED, sc, -0.008, 0.008, "scrolls")
        inlay = sc.buffer(-0.0035, 3)
        for y0, y1 in ((-0.0105, -0.0075), (0.0075, 0.0105)):
            _relief(m, PAINT_GREEN, inlay, y0, y1, "green paint")
    # carved scales on the body: rows of little raised ovals, painted red
    for row in range(3):
        for k in range(6):
            x = -0.16 + k * 0.045 + 0.02 * (row % 2)
            cz, ry, rz = _body_at(x)
            a = math.radians(-35 + row * 30)
            for sg in (-1, 1):
                c = (x, sg * ry * math.cos(a) * 0.97, cz + rz * math.sin(a) * 0.97)
                m.add(sw.MOTIF_RED, *ds._ellipsoid(*c, 0.02, 0.008, 0.012, 8, 5), piece="scale carving")
    # the eyes: raised rings with painted white and black pupils
    for sg in (-1, 1):
        y0, y1 = sorted((sg * 0.036, sg * 0.054))
        m.add(sw.MOTIF_WHITE, *_rod((0.222, y0, 0.24), (0.222, y1, 0.24), 0.017, 0.017, 16), piece="eyes")
        m.add(sw.MOTIF_YELLOW, *_torus((0.222, sg * 0.052, 0.24), ds.Y, 0.019, 0.004, 18, 5), piece="eye rings")
        y0, y1 = sorted((sg * 0.05, sg * 0.058))
        m.add(sw.MOTIF_BLACK, *_rod((0.222, y0, 0.24), (0.222, y1, 0.24), 0.008, 0.008, 12), piece="pupils")


def _kenyalang_pole(m, v):
    H, Lb, n, plat = v["height"], v["bird"], int(round(v["poles"])), v["platform"] >= 0.5
    bird = ds._Mesh()
    _bird(bird)
    words = set(BIRD_WORDS)
    pts = np.vstack([np.vstack(vs) for (c, p), (vs, fs) in bird.groups.items() if p in words])
    sc = Lb / float(np.ptp(pts[:, 0]))
    zlow = float(pts[:, 2].min())
    x_pole = -0.03 * sc
    gap = max(1.2, 0.75 * Lb)
    ys = (np.arange(n) - (n - 1) / 2) * gap
    rp = 0.075  # the pole's radius at the foot
    for y in ys:
        lift = H - 0.04 - zlow * sc  # the bird's lowest point just under the pole's top
        for (c, p), (vs, fs) in bird.groups.items():
            base = 0
            for V, F in zip(vs, fs):
                m.add(c, V * sc + (-x_pole, y, lift), F - base, piece=p)
                base += len(V)
        # the pole: a long round pole, slightly swelling, its top in the bird
        prof = [(0.0, rp), (0.25 * H, rp * 0.97), (0.6 * H, rp * 0.88), (H - 0.01, rp * 0.78), (H, rp * 0.7)]
        m.add(sw.TIMBER_LIGHT, *_round((0, y, 0.0), (0, y, H), prof, 18), piece="pole")
        # the perch: a short carved collar round the pole's top, under the bird's belly, the feet gripping it
        body_low = lift + (0.1 - 0.074 * 0.6) * sc
        zc0, zc1 = body_low - 0.075, body_low + 0.02
        rc = rp * 1.12
        m.add(sw.BELIAN, *_round((0, y, zc0), (0, y, zc1),
                                 [(0.0, rp * 0.92), (0.012, rc), (0.03, rc * 1.06), (0.05, rc), (zc1 - zc0, rp * 0.95)],
                                 18), piece="perch")
        for k in range(2):  # red-painted rings carved round it
            m.add(sw.MOTIF_RED, *_torus((0, y, zc0 + 0.02 + 0.026 * k), ds.Z, rc * 1.01, 0.006, 20, 5),
                  piece="red paint")
        zp = zc0 - 0.12  # where the ornaments hang from
        for sg in (-1, 1):
            for t in (-0.6, 0.0, 0.6):  # three toes a foot, curled round the collar
                p0 = np.array([0.0, y + sg * 0.03 * sc, body_low + 0.01 * sc])
                p1 = np.array([rc * 1.05 * math.cos(t), y + sg * (0.03 * sc + rc * 0.3) + rc * 1.05 * math.sin(t),
                               zc0 + 0.03])
                m.add(sw.BELIAN, *_rod(p0, p1, 0.012 * sc ** 0.5, 0.006, 8), piece="feet")
        # the stand: two crossed belian sleepers and four raking props lashed to the pole
        for d in (ds.X, ds.Y):
            m.add(sw.BELIAN, *_box_along(-0.55 * d + (0, y, 0.07), 0.55 * d + (0, y, 0.07), 0.14, 0.14, 0.015),
                  piece="stand")
        for k in range(4):
            a = k * math.pi / 2
            foot = np.array([0.5 * math.cos(a), y + 0.5 * math.sin(a), 0.14])
            top = np.array([(rp + 0.03) * math.cos(a), y + (rp + 0.03) * math.sin(a), 1.15])
            m.add(sw.BELIAN, *_box_along(foot, top, 0.07, 0.07, 0.01), piece="stand")
        for z in (0.2, 1.1):
            _lash(m, (0, y, z), ds.Z, rp * (1 - 0.1 * z / H) + (0.065 if z > 1 else 0.0), 4, 0.009)
        # ornaments: a ring of beaded tassels hanging from the perch (the bird is dressed for the feast)
        zr = zp + 0.02
        rk = rp * 0.8 + 0.012  # a rattan ring tied round the pole under the collar
        m.add(sw.RATTAN, *_torus((0, y, zr), ds.Z, rk, 0.01, 22, 6), piece="ornaments")
        for k in range(8):
            a = k * math.pi / 4 + 0.2
            c = np.array([rk * math.cos(a), y + rk * math.sin(a), zr])
            drop = 0.28 + 0.08 * (k % 3)
            m.add(sw.RATTAN, *_rod(c, c - (0, 0, drop), 0.004, 0.004, 6), piece="ornaments")
            for b in range(3):
                m.add(sw.MOTIF_YELLOW, *ds._ellipsoid(c[0], c[1], c[2] - 0.06 - 0.05 * b, 0.013, 0.013, 0.016, 10, 6),
                      piece="beads")
            m.add(sw.MOTIF_RED, *_moved_xyz(sw.lathe([(0, 0), (0.028, 0.0), (0.008, 0.09), (0, 0.095)], 12),
                                            c - (0, 0, drop + 0.08)), piece="tassels")
        if plat:
            _offering_platform(m, y, H - 0.45 - 0.3 * Lb, rp)


def _offering_platform(m, y, z, rp):
    """A small offering platform round the pole at height *z* (its top): two bamboo bearers through the pole, a
    frame, split-bamboo slats, rattan hangers up to the pole, and the offerings on it."""
    a = 0.36  # half its size
    for d in (ds.X, ds.Y):
        for s in (-1, 1):
            o = np.cross(d, ds.Z) * s * (rp + 0.025)
            m.add(sw.BAMBOO, *_bamboo(-a * d + o + (0, y, z - 0.07), a * d + o + (0, y, z - 0.07), 0.022, 10, 0.25,
                                      hollow=True, seed=5), piece="offering platform")
    for k in range(4):  # the frame round the edge
        t = k * math.pi / 2
        d = np.array([math.cos(t), math.sin(t), 0])
        e = np.cross(ds.Z, d)
        m.add(sw.BAMBOO, *_bamboo(a * d - a * e + (0, y, z - 0.035), a * d + a * e + (0, y, z - 0.035), 0.018, 10,
                                  0.3, seed=k), piece="offering platform")
    for k in range(13):  # split-bamboo slats with gaps
        x = -a + 0.02 + k * (2 * a - 0.04) / 12
        m.add(sw.BAMBOO, *_box_along((x, y - a, z - 0.008), (x, y + a, z - 0.008), 0.045, 0.016, 0.004),
              piece="offering platform")
    for k in range(4):  # hangers from the corners up to the pole, bound round it
        t = math.pi / 4 + k * math.pi / 2
        c = np.array([a * math.cos(t) * 1.3, y + a * math.sin(t) * 1.3, z - 0.035])
        m.add(sw.RATTAN, *_rod(c, (rp * 0.8 * math.cos(t), y + rp * 0.8 * math.sin(t), z + 0.5), 0.006, 0.006, 6),
              piece="rattan ties")
    _lash(m, (0, y, z + 0.5), ds.Z, rp * 0.85, 4, 0.008)
    _lash(m, (0, y, z - 0.07), ds.Z, rp * 0.9, 3, 0.008)
    # the offerings: a woven tray with rice cakes, eggs, betel-leaf packets and a little jar of tuak
    m.add(sw.RATTAN, *_moved_xyz(sw.lathe([(0, 0), (0.15, 0), (0.17, 0.05), (0.155, 0.05), (0.14, 0.012),
                                           (0, 0.012)], 24), (0.16, y - 0.12, z)), piece="offering tray")
    rng = _rng(y, z)
    for k in range(5):
        t = k * 2 * math.pi / 5
        m.add(OFFERING, *_moved_xyz(sw.lathe([(0, 0), (0.035, 0), (0.035, 0.03), (0, 0.032)], 14),
                                    (0.16 + 0.08 * math.cos(t), y - 0.12 + 0.08 * math.sin(t), z + 0.012)),
              piece="offerings")
    for k in range(3):
        m.add(OFFERING, *ds._ellipsoid(-0.18 + 0.06 * k, y + 0.16, z + 0.025, 0.02, 0.02, 0.026, 12, 8),
              piece="offerings")
    for k in range(4):
        c = (-0.2 + rng.uniform(0, 0.1), y - 0.2 + 0.07 * k, z + 0.012)
        V, F = _box_along(c, np.array(c) + (0.1, 0.02, 0.0), 0.05, 0.02, 0.006)
        m.add(LEAF_GREEN, V, F, piece="betel leaves")
    m.add(sw.TERRACOTTA, *_moved_xyz(sw.lathe([(0, 0), (0.05, 0), (0.07, 0.06), (0.05, 0.12), (0.025, 0.14),
                                               (0.03, 0.16), (0, 0.16)], 18), (0.2, y + 0.2, z)), piece="tuak jar")


# =========================================================================== the engkeramba guardian post
# Ref: the engkeramba is a guardian figure carved from belian at the entrance of rural Iban longhouses, about five to
# six feet tall, standing beside the entrance steps to ward off evil spirits and to welcome visitors (DayakDaily,
# Rumah Sambau); Iban and Dayak guardian figures (NHB Singapore 1082226, 1081380, 1081557) are frontal and squat: a big
# head on a short neck, arms bent at the elbow with the hands on the belly, knees bent and forward, a loincloth,
# often a hornbill-feather headdress; carved from one log, so the body flows from hips to head without joints; the
# face is stylised (round eyes, a bar mouth), never naturalistic.
def _superellipse(rx, ry, p, n):
    """(n, 2) points round a superellipse rx x ry: p = 2 an ellipse, higher p squarer with rounded corners."""
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    e = 2.0 / p
    return np.column_stack([rx * np.sign(c) * np.abs(c) ** e, ry * np.sign(s) * np.abs(s) ** e])


def _rings_solid(rings, c0, c1):
    """(V, F): one closed solid through the closed rings (k, n, 3) in order, capped at the points c0 and c1."""
    rings = np.asarray(rings, float)
    k, n = rings.shape[:2]
    V = np.vstack([rings.reshape(-1, 3), [c0, c1]])
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k - 1):
        lo, hi = s * n, (s + 1) * n
        F += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
    F += [np.column_stack([np.full(n, k * n), j, i]), np.column_stack([np.full(n, k * n + 1), (k - 1) * n + i,
                                                                       (k - 1) * n + j])]
    return _solid(V, np.vstack(F))


def _loft_z(levels, p, n=24):
    """A closed carving through level superellipse sections: *levels* rows of (z, cx, cy, rx, ry), bottom up."""
    L = np.asarray(levels, float)
    rings = [np.column_stack([cx + q[:, 0], cy + q[:, 1], np.full(n, z)])
             for (z, cx, cy, rx, ry), q in ((row, _superellipse(row[3], row[4], p, n)) for row in L)]
    return _rings_solid(rings, L[0, :3][[1, 2, 0]], L[-1, :3][[1, 2, 0]])


def _sweep(path, radii, p=2.0, n=16):
    """A closed limb along *path* (k, 3) whose sections, square to it, are superellipses *radii* across (no twist:
    each section's frame is carried along from the last)."""
    P = np.asarray(path, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    e1 = np.cross(T[0], ds.Z if abs(T[0][2]) < 0.9 else ds.X)
    e1 /= np.linalg.norm(e1)
    q = _superellipse(1.0, 1.0, p, n)
    rings = []
    for pt, t, r in zip(P, T, radii):
        e1 = e1 - np.dot(e1, t) * t
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t, e1)
        rings.append(pt + r * (q[:, :1] * e1 + q[:, 1:] * e2))
    return _rings_solid(rings, P[0] - T[0] * 0.3 * radii[0], P[-1] + T[-1] * 0.3 * radii[-1])


def _figure_levels(T, style):
    """(t, cy, rx, ry) up the engkeramba's body (t: the share of the figure's height, widths in post thicknesses):
    hips, waist, belly, chest, broad shoulders, a short neck, the big head and its crown."""
    rows = ((0.285, 0.0, 0.36, 0.3), (0.3, 0.0, 0.41, 0.35), (0.33, 0.0, 0.43, 0.37), (0.37, 0.0, 0.39, 0.34),
            (0.41, 0.0, 0.34, 0.31), (0.46, -0.01, 0.35, 0.33), (0.52, -0.01, 0.37, 0.33), (0.57, 0.0, 0.41, 0.32),
            (0.605, 0.0, 0.46, 0.31), (0.63, 0.0, 0.44, 0.28), (0.645, 0.0, 0.3, 0.22), (0.66, 0.0, 0.2, 0.19),
            (0.675, -0.01, 0.2, 0.19), (0.69, -0.02, 0.32, 0.31), (0.715, -0.02, 0.39, 0.37),
            (0.76, -0.02, 0.42, 0.4), (0.81, -0.02, 0.42, 0.4), (0.845, -0.02, 0.38, 0.36), (0.87, -0.01, 0.28, 0.26),
            (0.885, 0.0, 0.1, 0.09))
    out = []
    for t, cy, rx, ry in rows:
        if style >= 2 and t > 0.68:  # the rounded style: an oval head, taller than wide, its crown domed
            rx, ry = rx * 0.93, ry * 0.95
        out.append((t, cy * T, rx * T, ry * T))
    return out


def _engkeramba(m, v):
    H, T, f, style = v["height"], v["thick"], v["figure"], int(round(v["style"]))
    z0, hf = H * (1 - f), H * f
    rnd = style >= 2
    p = 2.0 if rnd else 5.0  # the sections' shape: round, or a square with rounded corners
    plump = 1.12 if rnd else 1.0  # the rounded style's limbs are fuller

    def zz(t):
        return z0 + t * hf

    # the post: a hewn belian post, its edges chamfered (rounded in the rounded style), carved bands on its faces
    if rnd:
        sec = box(-T / 2, -T / 2, T / 2, T / 2).buffer(-0.18 * T, 8, join_style=1).buffer(0.18 * T, 8, join_style=1)
    else:
        c = 0.06 * T
        sec = Polygon([(-T / 2 + c, -T / 2), (T / 2 - c, -T / 2), (T / 2, -T / 2 + c), (T / 2, T / 2 - c),
                       (T / 2 - c, T / 2), (-T / 2 + c, T / 2), (-T / 2, T / 2 - c), (-T / 2, -T / 2 + c)])
    m.add(sw.BELIAN, *ds.prism(sec, 0.0, z0), piece="post")
    band = []
    zb = z0 - 0.06 * H
    w = 0.42 * T
    zig = [(-w + k * w / 4, zb - (0.035 * H if k % 2 else 0.0)) for k in range(9)]
    band.append(LineString(zig).buffer(0.012 * T + 0.004, 3))
    band.append(box(-w, zb + 0.012, w, zb + 0.012 + 0.03 * T))
    band.append(box(-w, zb - 0.07 * H, w, zb - 0.07 * H + 0.03 * T))
    zv0, zv1 = zb - 0.08 * H, zb - 0.34 * H  # a climbing vine below the band: a wavy stem, hooks either side
    stem = [(0.06 * T * math.sin(math.pi * (z - zv1) / (0.065 * H)), z) for z in np.linspace(zv1, zv0, 40)]
    band.append(LineString(stem).buffer(0.028 * T, 3))
    for i, z in enumerate(np.linspace(zv1 + 0.03 * H, zv0 - 0.03 * H, 5)):
        side = 1 if i % 2 else -1
        band.append(_hook((0.0, z), (side * 0.22 * T, z + 0.035 * H), 0.2 * T, 0.04 * T, 1.3, cw=side > 0,
                          res=5))
    for k in range(4):  # a ladder of diamonds down the face
        zc = zb - 0.38 * H - k * 0.09 * H
        if zc < 0.12 * H:
            break
        dm = Polygon([(0, zc - 0.04 * H), (0.12 * T, zc), (0, zc + 0.04 * H), (-0.12 * T, zc)])
        band.append(dm.difference(dm.buffer(-0.022 * T)))
    carving = _clean(shapely.unary_union(band).intersection(box(-0.45 * T, 0.05 * H, 0.45 * T, z0 - 0.01)))
    e = 0.012 + 0.03 * T  # how far the carving stands out
    _relief(m, sw.BELIAN, carving, -T / 2 + 0.003 - e, -T / 2 + 0.003, "post carving")
    _relief(m, sw.BELIAN, carving, T / 2 - 0.003, T / 2 - 0.003 + e, "post carving")

    # the body: hips, waist, belly, chest, shoulders, neck and head carved as one flowing piece
    levels = _figure_levels(T, style)
    m.add(sw.BELIAN, *_loft_z([(zz(t), 0.0, cy, rx, ry) for t, cy, rx, ry in levels], p, 28), piece="figure")
    lv = np.array(levels)

    def at(t):
        """(cy, rx, ry) of the body's section at *t*."""
        return tuple(np.interp(t, lv[:, 0], lv[:, k]) for k in (1, 2, 3))

    def front(x, t, out=0.0):
        """The y of the body's front at *x* across and *t* up (*out* further forward)."""
        cy, rx, ry = at(t)
        u = min(0.98, abs(x) / rx)
        return cy - ry * (1 - u ** p) ** (1 / p) - out

    def on_front(xs, t, out=0.0):
        return np.array([[x, front(x, t, out), zz(t)] for x in xs])

    # the legs: bent at the knee, the knees forward, the feet flat on the post's top, a gap between them
    for sg in (-1, 1):
        rows = ((0.0, 0.0, 0.13), (0.04, -0.01, 0.12), (0.08, -0.04, 0.14), (0.12, -0.1, 0.155), (0.165, -0.19, 0.16),
                (0.2, -0.18, 0.165), (0.25, -0.12, 0.17), (0.3, -0.05, 0.17), (0.335, -0.02, 0.16))
        m.add(sw.BELIAN, *_loft_z([(zz(t), sg * 0.25 * T, cy * T, r * T * plump, r * T * plump)
                                   for t, cy, r in rows], p, 20), piece="legs")
        # the foot: a flat rounded foot with three carved toes
        m.add(sw.BELIAN, *_loft_z([(z0, sg * 0.25 * T, -0.12 * T, 0.13 * T, 0.24 * T),
                                   (z0 + 0.025 * hf, sg * 0.25 * T, -0.12 * T, 0.13 * T, 0.24 * T),
                                   (z0 + 0.04 * hf, sg * 0.25 * T, -0.08 * T, 0.1 * T, 0.16 * T)], p, 20),
              piece="feet")
        for k in range(3):
            x = sg * (0.17 + 0.08 * k) * T
            m.add(sw.BELIAN, *ds._ellipsoid(x, -0.35 * T, z0 + 0.018 * hf, 0.035 * T, 0.05 * T, 0.018 * hf, 10, 6),
                  piece="feet")
        # a band round each calf
        m.add(sw.BELIAN, *_torus((sg * 0.25 * T, -0.06 * T, zz(0.1)), ds.Z, 0.15 * T * plump, 0.018 * T, 20, 5),
              piece="leg bands")
    # the loincloth (sirat) hanging in front between the knees, with a carved zigzag
    yl = front(0.0, 0.33)
    lc = box(-0.12 * T, zz(0.17), 0.12 * T, zz(0.36))
    m.add(sw.BELIAN, *ds.front_profile(lc, yl - 0.08 * T, yl + 0.04 * T), piece="loincloth")
    zz_line = LineString([(-0.08 * T + 0.16 * T * (k % 2), zz(0.2) + k * 0.03 * hf) for k in range(6)])
    _relief(m, sw.BELIAN, zz_line.buffer(0.015 * T, 3), yl - 0.1 * T, yl - 0.079 * T, "loincloth")
    # the belt: three coils of rattan round the waist, following its section
    for k in range(3):
        t = 0.355 + k * 0.022
        cy, rx, ry = at(t)
        ring = Polygon(_superellipse(rx + 0.03 * T, ry + 0.03 * T, p, 32)).difference(
            Polygon(_superellipse(rx - 0.02 * T, ry - 0.02 * T, p, 32)))
        m.add(sw.RATTAN, *ds._moved(ds.prism(ring, zz(t) - 0.008 * hf, zz(t) + 0.008 * hf), 0.0, cy), piece="belt")
    # chest: raised ribs following the chest's curve, and a navel
    for k in range(3):
        t = 0.49 + 0.035 * k
        xs = np.linspace(-0.25 * T, 0.25 * T, 9)
        m.add(sw.BELIAN, *_sweep(on_front(xs, t, -0.004 * T), np.full(9, 0.018 * T), 4.0, 8), piece="body carving")
    m.add(sw.BELIAN, *_torus((0, front(0.0, 0.44), zz(0.44)), ds.Y, 0.04 * T, 0.012 * T, 14, 5),
          piece="body carving")
    # the arms: upper arms down the sides, bent elbows tucked back, forearms forward with the hands on the belly
    for sg in (-1, 1):
        sh = np.array([sg * 0.38 * T, 0.0, zz(0.6)])
        el = np.array([sg * 0.42 * T, 0.05 * T, zz(0.47)])
        hand = np.array([sg * 0.13 * T, front(0.13 * T, 0.445, 0.05 * T), zz(0.445)])
        path = [sh, sh + (el - sh) * 0.5, el, el + (0, -0.12 * T, -0.01 * hf),
                el + (hand - el) * 0.55 + (sg * 0.06 * T, 0, 0), hand]
        radii = np.array([0.095, 0.085, 0.07, 0.068, 0.062, 0.055]) * T * plump
        m.add(sw.BELIAN, *_sweep(path, radii, p, 16), piece="arms")
        m.add(sw.BELIAN, *ds._ellipsoid(*(hand + (0, -0.01 * T, 0)), 0.08 * T * plump, 0.05 * T * plump,
                                        0.06 * T * plump, 12, 7), piece="arms")
        for k in range(3):  # carved fingers, square-cut or rounded
            f0 = hand + (sg * (0.02 - 0.03 * k) * T, -0.05 * T * plump, -0.04 * T)
            f1 = f0 + ((-sg) * 0.06 * T, 0.0, 0.0)
            if rnd:
                m.add(sw.BELIAN, *_round(f0, f1, [(0.0, 0.004 * T), (0.006 * T, 0.014 * T), (0.05 * T, 0.013 * T),
                                                  (0.06 * T, 0.005 * T)], 10), piece="arms")
            else:
                m.add(sw.BELIAN, *_box_along(f0, f1, 0.02 * T, 0.03 * T, 0.004 * T), piece="arms")
        # an armlet round each upper arm
        m.add(sw.BELIAN, *_torus(sh + (el - sh) * 0.45, el - sh, 0.085 * T * plump, 0.012 * T, 14, 5),
              piece="armlets")
    # the stylised face on the head's front: a brow ridge, round staring eyes, a flat nose and a bar mouth with teeth
    m.add(sw.BELIAN, *_sweep(on_front(np.linspace(-0.3 * T, 0.3 * T, 11), 0.815, -0.006 * T), np.full(11, 0.03 * T),
                             4.0, 8), piece="face carving")
    for sg in (-1, 1):
        x = sg * 0.17 * T
        c = np.array([x, front(x, 0.785), zz(0.785)])
        m.add(sw.BELIAN, *_torus(c, ds.Y, 0.075 * T, 0.022 * T, 18, 6), piece="face carving")
        m.add(sw.BELIAN, *_rod(c + (0, 0.03 * T, 0), c - (0, 0.03 * T, 0), 0.045 * T, 0.04 * T, 14),
              piece="face carving")
        sp = _spiral(0.0, 0.0, 0.035 * T, 0.005 * T, 1.4, n=24)  # a spiral cut on each eyeball
        groove = LineString(sp).buffer(0.006 * T, 3)
        _relief(m, sw.MOTIF_WHITE, groove, c[1] - 0.03 * T - 0.002, c[1] - 0.03 * T + 0.002, "eye paint",
                at=(x, 0.0, c[2]))
        # long earlobes with ear plugs, as Iban men wore them
        _cy, rx, _ry = at(0.76)
        ear = np.array([sg * (rx - 0.02 * T), _cy, zz(0.76)])
        m.add(sw.BELIAN, *_rod(ear, ear - (0, 0, 0.07 * hf), 0.035 * T, 0.03 * T, 10), piece="ears")
        m.add(sw.BELIAN, *_torus(ear + (sg * 0.02 * T, 0, -0.07 * hf), ds.X, 0.03 * T, 0.01 * T, 12, 5), piece="ears")
    yf = front(0.0, 0.77)
    m.add(sw.BELIAN, *ds.side_profile(Polygon([(yf + 0.02 * T, zz(0.81)), (front(0.0, 0.73) - 0.07 * T, zz(0.73)),
                                               (front(0.0, 0.72) + 0.02 * T, zz(0.72))]), -0.06 * T, 0.06 * T),
          piece="face carving")
    m.add(sw.BELIAN, *_sweep(on_front(np.linspace(-0.2 * T, 0.2 * T, 9), 0.705, -0.004 * T), np.full(9, 0.022 * T),
                             4.0, 8), piece="face carving")
    for k in range(6):
        x = -0.15 * T + k * 0.06 * T
        y = front(x, 0.705)
        m.add(sw.MOTIF_WHITE, *ds.block(x - 0.018 * T, y - 0.032 * T, zz(0.69), x + 0.018 * T, y + 0.01 * T,
                                        zz(0.72)), piece="teeth")
    # the headdress: a band round the head and hornbill tail feathers standing up in a fan, the tallest at the top
    cyb, rxb, ryb = at(0.845)
    hb = Polygon(_superellipse(rxb + 0.025 * T, ryb + 0.025 * T, p, 32))
    m.add(sw.BELIAN, *ds._moved(ds.prism(hb, zz(0.84), zz(0.88)), 0.0, cyb), piece="headdress")
    for k in range(12):  # a row of beads round the band
        a = 2 * math.pi * k / 12
        q = _superellipse(rxb + 0.03 * T, ryb + 0.03 * T, p, 12)[k]
        m.add(sw.MOTIF_YELLOW, *ds._ellipsoid(q[0], cyb + q[1], zz(0.86), 0.02 * T, 0.02 * T, 0.02 * T, 8, 5),
              piece="beads")
    for k in range(5):
        t = (k - 2) / 2  # -1 .. 1
        top = H - (0.0 if k == 2 else 0.025 * hf * abs(t) + 0.01 * hf)
        xc = t * 0.3 * T
        fw = 0.08 * T
        feather = Polygon([(xc - fw / 2, zz(0.86)), (xc + fw / 2, zz(0.86)),
                           (xc + fw / 2 + t * 0.04 * T, top - 0.03 * hf), (xc + t * 0.05 * T, top),
                           (xc - fw / 2 + t * 0.04 * T, top - 0.03 * hf)])
        _relief(m, sw.BELIAN, feather, -0.012 * T - 0.01, 0.012 * T + 0.01, "headdress")
        for b in range(2):  # the black and white bands of a hornbill feather, painted
            zb2 = top - (0.04 + 0.03 * b) * hf
            bnd = feather.intersection(box(-T, zb2 - 0.008 * hf, T, zb2))
            col = sw.MOTIF_BLACK if b == 0 else sw.MOTIF_WHITE
            _relief(m, col, bnd, -0.012 * T - 0.013, -0.012 * T - 0.009, "black paint" if b == 0 else "white paint")
    # bunga terung tattoo rosettes carved on the shoulders and the throat, and a bead necklace
    ang = np.linspace(0, 2 * math.pi, 97)[:-1]
    for (cx, t), R in (((-0.24 * T, 0.56), 0.075 * T), ((0.24 * T, 0.56), 0.075 * T), ((0.0, 0.6), 0.06 * T)):
        rr = R * (0.78 + 0.22 * np.cos(8 * ang))
        flower = Polygon(np.column_stack([cx + rr * np.cos(ang), zz(t) + rr * np.sin(ang)]))
        sp = LineString(_spiral(cx, zz(t), 0.5 * R, 0.08 * R, 1.6)).buffer(0.06 * R, 4)
        ring = flower.difference(flower.buffer(-0.16 * R)).union(sp)
        yr = max(front(cx - R, t), front(cx + R, t), front(cx, t))  # the deepest point of the body under it
        _relief(m, sw.BELIAN, _clean(ring, 1e-5), front(cx, t) - 0.012 * T, yr + 0.006 * T, "tattoo carving")
    cyn, rxn, ryn = at(0.628)
    for k in range(15):
        a = math.pi * (0.12 + 0.76 * k / 14)
        q = np.array([rxn * math.cos(a), -ryn * math.sin(a)])
        q = q / max(1e-9, (abs(q[0] / rxn) ** p + abs(q[1] / ryn) ** p) ** (1 / p))  # on the section's outline
        c = (q[0], cyn + q[1], zz(0.628) - 0.01 * hf * math.sin(a))
        m.add(sw.MOTIF_YELLOW if k % 2 else sw.MOTIF_WHITE, *ds._ellipsoid(*c, 0.03 * T, 0.03 * T, 0.03 * T, 10, 6),
              piece="beads" if k % 2 else "white beads")
    # river stones packed round the foot of the post
    rng = _rng(H, T)
    for k in range(10):
        a = k * 2 * math.pi / 10 + rng.uniform(-0.2, 0.2)
        rr = T * 0.72 + rng.uniform(0, 0.06)
        m.add(sw.GRANITE, *ds._ellipsoid(rr * math.cos(a), rr * math.sin(a), 0.015, 0.07, 0.055, 0.045, 10, 6),
              piece="base stones")


# =========================================================================== pua kumbu motifs (carved and painted)
# Ref: pua kumbu designs are built from repeats that mirror and turn (frieze geometry: translation, reflection,
# rotation); the main motifs are the crocodile (buaya, in rows facing each other), the hornbill, hooked vine scrolls,
# diamonds with iron hooks (buah ginti) and stepped zigzag bands, with a border of tumpal triangles (ISEAS glossary;
# Cornell pua with crocodile pattern; Logo Pusaka collection notes; WovenSouls motif guide). Carved bilik and gable
# boards are cut in low relief, the ground often painted black with the motifs left light and touched with red.
MOTIF_ASPECT = {1: 1.0, 2: 2.0, 3: 1.4, 4: 1.0, 5: 2.0}  # width / height of one motif's own cell
MOTIF_GAP = 0.035  # the dark ground left between raised strokes, in cell heights


def _scroll(c, r, start, width, turns=1.25, cw=False):
    """A spiral scroll *r* round about *c*, its outer end at angle *start*, *width* thick, a knob at its heart:
    the hooked tendril pua fills its spaces with."""
    sp = _spiral(c[0], c[1], r, 0.16 * r, turns, start, n=max(10, int(15 * turns)), cw=cw)
    return LineString(sp).buffer(width / 2, 3).union(Point(sp[-1]).buffer(width * 0.7, 6)), sp[-1]


def _fill_gaps(geom, cell, gap=MOTIF_GAP, rmin=0.05, most=16):
    """(scrolls, hearts, diamonds): the empty spaces round *geom* inside *cell* filled the way pua leaves no ground
    bare: the biggest space first, a hooked scroll sprouting from the nearest stroke curls into each space big
    enough; little diamonds (buah) go in the smaller ones left."""
    free = cell.buffer(-gap, join_style=2).difference(geom.buffer(gap, 3))
    scrolls, hearts, diamonds = [], [], []
    for i in range(most + 10):
        if free.is_empty:
            break
        (cx, cz), (bx, bz) = shapely.maximum_inscribed_circle(free, 0.004).coords
        r = math.hypot(bx - cx, bz - cz)
        if r < 0.45 * rmin:
            break
        if r >= rmin and len(scrolls) < most:
            w = min(0.06, max(0.024, 0.3 * r))
            s, heart = _scroll((cx, cz), r + gap + 0.3 * w, math.atan2(bz - cz, bx - cx), w, 1.1 + 0.3 * (i % 2),
                               cw=bool(i % 2))
            scrolls.append(s)
            hearts.append(Point(heart).buffer(0.45 * w, 6))
            free = free.difference(s.buffer(gap, 3))
        else:
            d = Polygon([(cx, cz - r), (cx + 0.8 * r, cz), (cx, cz + r), (cx - 0.8 * r, cz)])
            diamonds.append(d.difference(d.buffer(-0.35 * r, join_style=2)).union(d.buffer(-0.6 * r, join_style=2)))
            free = free.difference(d.buffer(gap, 3))
    return scrolls, hearts, diamonds


def _fit(g, a, w0, h0, fill=0.94):
    """*g* (drawn w0 wide and h0 tall about the origin) scaled evenly to fill a cell *a* x 1."""
    k = fill * min(a / w0, 1.0 / h0)
    return affinity.scale(g, k, k, origin=(0, 0))


def motif_shapes(kind: int, aspect: float | None = None) -> dict:
    """One motif filling a cell *aspect* wide (its own MOTIF_ASPECT when not given) and 1 high, centred on (0, 0):
    "raise" (the relief, its grooves cut in as holes), "detail" (a second, higher layer: eyes, ridges, buds, the
    scrolls' hearts) and "paint" (red touches). The main figure fills about 90 % of the cell and hooked scrolls and
    little diamonds fill the spaces round it, so the board is covered edge to edge like a real pua kumbu."""
    a = float(aspect or MOTIF_ASPECT[kind])
    raise_, detail, paint = [], [], []
    if kind == 1:  # a vine: one meandering stem along the whole cell, scrolls hanging off it in mirrored pairs
        A = 0.22

        def zs(x):  # level at the cell's edges, so it runs on smoothly into the next cell (mirrored or not)
            return A * np.cos(2 * math.pi * np.asarray(x) / a)

        x = np.linspace(-a / 2 - 0.03, a / 2 + 0.03, 64)
        raise_.append(LineString(np.column_stack([x, zs(x)])).buffer(0.032, 4))
        for side in (-1, 1):
            cw = side > 0
            # a big scroll hanging off the crest, curling in under it
            p, q = np.array([side * 0.05 * a, float(zs(side * 0.05 * a))]), np.array([side * 0.2 * a, -0.08])
            raise_.append(_hook(p, q, 0.3, 0.052, 1.3, cw=cw, res=4))
            a0 = math.atan2(*(q - p)[::-1]) + (-1 if cw else 1) * math.pi / 2
            heart = q + 0.15 * np.array([math.cos(a0), math.sin(a0)])  # the scroll's heart (as _hook curls it)
            detail.append(Point(*heart).buffer(0.032, 8))  # a bud there, touched with red
            paint.append(Point(*heart).buffer(0.018, 6))
            # a tendril rising off the stem's slope into the upper corner, and one dropping below the trough
            t = side * 0.3 * a
            p2 = np.array([t, float(zs(t))])
            raise_.append(_hook(p2, p2 + (side * 0.1 * a, 0.2), 0.2, 0.04, 1.25, cw=not cw, res=4))
            t = side * 0.42 * a
            p3 = np.array([t, float(zs(t))])
            raise_.append(_hook(p3, p3 + (-side * 0.06 * a, -0.14), 0.12, 0.032, 1.2, cw=not cw, res=4))
            for t, dz in ((side * 0.13 * a, 0.09), (side * 0.36 * a, -0.08)):  # pointed leaves with cut veins
                c = np.array([t, float(zs(t)) + dz])
                ang = math.degrees(math.atan2(dz, side * 0.05))
                leaf = affinity.rotate(affinity.scale(Point(0, 0).buffer(0.06, 10), 1.0, 0.42), ang, origin=(0, 0))
                vein = affinity.rotate(LineString([(-0.045, 0.0), (0.045, 0.0)]), ang, origin=(0, 0))
                raise_.append(affinity.translate(leaf.difference(vein.buffer(0.006, 2)), *c))
        detail.append(Point(0.0, A).buffer(0.035, 8))  # a bud where the pair springs from the crest
    elif kind == 2:  # a crocodile: long body, open jaws with teeth, bent legs with claws, a hooked tail, scutes
        body = affinity.scale(Point(0, 0).buffer(0.5, 24), 0.95, 0.17)
        head = Polygon([(0.38, -0.08), (0.62, -0.06), (0.86, -0.02), (0.88, 0.0), (0.66, 0.02), (0.86, 0.06),
                        (0.84, 0.09), (0.62, 0.1), (0.38, 0.1)])
        tail = LineString([(-0.4, 0.0), (-0.62, 0.05), (-0.78, 0.0)]).buffer(0.05, 6)
        tail = tail.union(_hook((-0.78, 0.0), (-0.86, -0.12), 0.16, 0.04, 1.25, res=6))
        legs = []
        for x0, up in ((0.22, 1), (-0.25, 1), (0.22, -1), (-0.25, -1)):
            knee = (x0 + 0.1, up * 0.25)
            foot = (x0 - 0.02, up * 0.4)
            legs.append(LineString([(x0, up * 0.05), knee, foot]).buffer(0.045, 6))
            for k in range(3):
                legs.append(LineString([foot, (foot[0] - 0.07 + 0.07 * k, foot[1] + up * 0.07)]).buffer(0.016, 4))
        croc = shapely.unary_union([body, head, tail] + legs)
        teeth = [Polygon([(0.62 + 0.05 * k, 0.02), (0.645 + 0.05 * k, 0.05), (0.67 + 0.05 * k, 0.02)])
                 for k in range(4)]
        scales = [affinity.translate(Polygon([(0, -0.025), (0.03, 0), (0, 0.025), (-0.03, 0)]), x, 0.0)
                  for x in np.linspace(-0.32, 0.3, 9)]
        fig = croc.difference(shapely.unary_union(scales + [Point(0.52, 0.06).buffer(0.025, 10)]))
        fig = fig.union(shapely.unary_union(teeth))
        raise_.append(_fit(fig, a, 1.78, 0.96))
        detail.append(_fit(shapely.unary_union(
            [Point(0.52, 0.06).buffer(0.012, 10)] + [affinity.translate(Polygon([(-0.02, 0.0), (0.0, 0.045),
                                                                                  (0.02, 0.0)]), x, 0.075)
                                                     for x in np.linspace(-0.34, 0.32, 10)]), a, 1.78, 0.96))
        paint.append(_fit(shapely.unary_union([s.buffer(-0.008) for s in scales[::2]]), a, 1.78, 0.96))
    elif kind == 3:  # a hornbill: body, head with the great casque spiral, long beak, banded tail, hooked wing
        body = affinity.scale(Point(0, 0).buffer(0.5, 24), 0.42, 0.26)
        head = Point(0.26, 0.2).buffer(0.08, 16)
        beak = Polygon([(0.3, 0.17), (0.62, 0.0), (0.64, 0.02), (0.33, 0.24)])
        casque = LineString(np.vstack([[(0.3, 0.26)], _spiral(0.44, 0.34, 0.1, 0.02, 1.2, start=math.pi * 1.1,
                                                              cw=True)])).buffer(0.025, 6)
        tail = Polygon([(-0.18, 0.02), (-0.62, 0.3), (-0.68, 0.22), (-0.62, 0.12), (-0.18, -0.08)])
        bands = shapely.unary_union([box(x, -0.5, x + 0.025, 0.5) for x in (-0.36, -0.46, -0.56)])
        wing = _hook((-0.05, 0.05), (0.08, -0.2), 0.16, 0.05, 1.2, res=6)
        legs = [LineString([(x, -0.1), (x - 0.02, -0.38)]).buffer(0.02, 4).union(
            LineString([(x - 0.08, -0.4), (x + 0.06, -0.4)]).buffer(0.016, 4)) for x in (-0.04, 0.08)]
        bird = shapely.unary_union([body, head, beak, casque, tail] + legs)
        fig = bird.difference(bands.intersection(tail)).difference(Point(0.27, 0.21).buffer(0.025, 10))
        raise_.append(_fit(fig, a, 1.36, 0.9))
        detail.append(_fit(shapely.unary_union([wing.intersection(body.buffer(0.08)),
                                                Point(0.27, 0.21).buffer(0.012, 10)]), a, 1.36, 0.9))
        paint.append(_fit(casque.buffer(-0.012), a, 1.36, 0.9))
    elif kind == 4:  # nested diamonds with iron hooks (buah ginti) along their sides and at their corners
        def diamond(r):
            return Polygon([(0, -r), (r, 0), (0, r), (-r, 0)])
        un = [diamond(0.48).difference(diamond(0.42)), diamond(0.3).difference(diamond(0.24)), diamond(0.11)]
        dt = []
        for k in range(4):
            t = k * math.pi / 2
            d = np.array([math.cos(t), math.sin(t)])
            e = np.array([-d[1], d[0]])
            un.append(_hook(d * 0.42, d * 0.42 + e * 0.12 + d * 0.02, 0.07, 0.022, 1.2, res=5))
            for s in (0.3, 0.6):  # hooks on the outer diamond's sides, pointing in
                p = d * 0.45 * (1 - s) + e * 0.45 * s
                un.append(_hook(p, p - (d + e) * 0.08, 0.06, 0.018, 1.1, cw=True, res=5))
            for s in (0.25, 0.75):  # and between the two diamonds, hooks curling round
                p = d * 0.27 * (1 - s) + e * 0.27 * s
                un.append(_hook(p, p + (d + e) * 0.06, 0.05, 0.016, 1.1, res=5))
            dt.append(Point(*(d * 0.2)).buffer(0.025, 8))
        stretch = a * 0.98  # the lozenge stretched to the cell's width, as woven diamonds are
        raise_.append(affinity.scale(shapely.unary_union(un), stretch, 0.98, origin=(0, 0)))
        detail.append(affinity.scale(shapely.unary_union(dt), stretch, 0.98, origin=(0, 0)))
        paint.append(affinity.scale(diamond(0.07), stretch, 0.98, origin=(0, 0)))
    else:  # one unit of a stepped warp band: a stepped zigzag along the whole cell, hooked spirals in its hollows
        steps = 4
        dx = (a / 2) / steps
        pts = [(-a / 2 - 0.03, -0.26)]
        for k in range(steps):  # up from the left edge to the middle in steps
            x = -a / 2 + k * dx
            z = -0.26 + k * 0.52 / steps
            pts += [(x + dx, z), (x + dx, z + 0.52 / steps)]
        half = np.array(pts)
        line = np.vstack([half, (half * (-1, 1))[::-1][1:]])  # and down again to the right edge
        raise_.append(LineString(line).buffer(0.055, 2, join_style=2))
        raise_.append(LineString(line - (0, 0.24)).buffer(0.03, 2, join_style=2))  # a thinner echo below it
        raise_.append(box(-a / 2, 0.44, a / 2, 0.49))  # the band's warp lines, top and bottom
        raise_.append(box(-a / 2, -0.49, a / 2, -0.44))
        for sg in (-1, 1):
            raise_.append(_hook((sg * 0.16 * a, 0.44), (sg * 0.3 * a, 0.25), 0.18, 0.045, 1.3, cw=sg > 0, res=4))
            detail.append(Point(sg * 0.24 * a, -0.05).buffer(0.03, 8))
        detail.append(Polygon([(0, 0.32), (0.06, 0.38), (0, 0.44), (-0.06, 0.38)]))
        paint.append(Polygon([(0, 0.345), (0.035, 0.38), (0, 0.415), (-0.035, 0.38)]))
    clip = box(-a / 2, -0.5, a / 2, 0.5)
    fig = shapely.unary_union(raise_)
    scrolls, hearts, diamonds = _fill_gaps(fig, clip)
    raise_ = shapely.unary_union([fig] + scrolls + diamonds)
    detail = shapely.unary_union(detail + hearts)
    paint = shapely.unary_union(paint + [h.buffer(-0.004) for h in hearts[::3]])
    out = {"raise": raise_, "detail": detail, "paint": paint}
    if kind == 5:  # the unit mirrors about its middle: clean one half, then mirror it exactly
        half = box(0, -0.5, a / 2, 0.5)
        out = {k: _clean(g.intersection(half), 8e-4) for k, g in out.items()}
        return {k: shapely.make_valid(g.union(affinity.scale(g, -1, 1, origin=(0, 0)))) for k, g in out.items()}
    return {k: _clean(g.intersection(clip), 8e-4) for k, g in out.items()}


def pua_cells(width: float, height: float, motif: int, repeats: int, border: int) -> list:
    """(cx, cz, w, h, mirrored) of each motif cell on a pua panel *width* x *height* (from its bottom middle): a row
    of *repeats* motifs (more rows on a tall panel), or for stepped warp bands (motif 5) *repeats* bands, one row a
    band, each a run of units. Cells right of the middle are mirrored, so the pattern mirrors about it."""
    fr = PANEL_FRAME
    bh = border_h(height) if border else 0.0
    iw, ih = width - 2 * fr, height - 2 * fr - 2 * bh
    asp = MOTIF_ASPECT[int(motif)]
    n = max(1, int(round(repeats)))
    if int(motif) == 5:
        rows, ch = n, ih / n
        cols = max(1, int(round(iw / (ch * asp))))
        if cols * rows > MAX_CELLS:
            cols = max(1, MAX_CELLS // rows)
        cw = iw / cols
    else:
        cols, cw = n, iw / n
        rows = max(1, int(round(ih / (cw / asp))))
        rows = min(rows, max(1, MAX_CELLS // cols))
        ch = ih / rows
    out = []
    for r in range(rows):
        cz = fr + bh + (r + 0.5) * ch
        for c in range(cols):
            cx = -iw / 2 + (c + 0.5) * cw
            out.append((cx, cz, cw, ch, cx > 1e-9))
    return out


PANEL_FRAME = 0.05  # m: the moulded frame round a pua panel
BOARD = 0.03  # m: the board's thickness
STANDOFF = 0.06  # m: the battens the board is fixed on, between it and the wall
PAINT = 0.003  # m: a motif painted on (no relief) stands this proud of the board
COAT = 0.0015  # m: a coat of paint (the black ground, red touches)
MAX_CELLS = 96


def border_h(height: float) -> float:
    return min(0.25, max(0.06, 0.14 * height))


def _motif_meshes(kind, aspect, k, y_face, relief):
    """[(colour, piece, V, F)] of one motif of *kind* filling a cell *aspect* x 1 scaled by *k*, standing *relief*
    out of the face at y = *y_face* (painted on when 0): its relief, a higher detail layer and red paint on top."""
    s = motif_shapes(kind, aspect)
    d = relief if relief > 1e-4 else PAINT
    hi = max(0.004, 0.35 * d)
    out = []
    for key, y0, y1, col, pc in (("raise", y_face - d, y_face, sw.TIMBER_LIGHT, "motif"),
                                 ("detail", y_face - d - hi, y_face - d + 1e-4, sw.TIMBER_LIGHT, "motif detail"),
                                 ("paint", y_face - d - COAT, y_face - d + 1e-4, sw.MOTIF_RED, "red paint")):
        for poly in _manifold(affinity.scale(s[key], k, k, origin=(0, 0)), 1e-9):
            V, F = ds.front_profile(poly, y0, y1)
            out.append((col, pc, V, F))
    return out


def _motif_cells(m, cells, kind, y_face, relief):
    """The motif of *kind* filling every cell (cx, cz, w, h, mirrored) on the face at y = *y_face*."""
    cache = {}
    for cx, cz, cw, ch, mir in cells:
        key = (round(cw, 9), round(ch, 9))
        if key not in cache:
            cache[key] = _motif_meshes(kind, cw / ch, ch, y_face, relief)
        for col, pc, V, F in cache[key]:
            if mir:
                m.add(col, V * (-1, 1, 1) + (cx, 0, cz), F[:, ::-1], piece=pc)
            else:
                m.add(col, V + (cx, 0, cz), F, piece=pc)


def _tumpal(width, bh, z0, up=True):
    """A row of tumpal triangles across *width*, *bh* tall from z0 (pointing up, or down), each with a hook inside."""
    n = max(2, int(round(width / (bh * 0.9))))
    w = width / n
    out = []
    for k in range(n):
        x0 = -width / 2 + k * w
        if up:
            tri = Polygon([(x0 + 0.04 * w, z0), (x0 + 0.96 * w, z0), (x0 + w / 2, z0 + 0.9 * bh)])
        else:
            tri = Polygon([(x0 + 0.04 * w, z0 + bh), (x0 + 0.96 * w, z0 + bh), (x0 + w / 2, z0 + 0.1 * bh)])
        inner = tri.buffer(-0.12 * min(w, bh))
        out.append(tri.difference(inner).union(inner.buffer(-0.12 * min(w, bh))))
    return shapely.unary_union(out)


# =========================================================================== the pua motif relief panel
# Ref: carved and painted pua panels on modern Iban longhouse fronts (Sri Aman, Kapit), Sarawak Cultural Village
# and Borneo Cultures Museum walls: a board in shallow relief 1-4 cm deep, motifs repeated and mirrored, a tumpal
# border top and bottom; framed with a moulded edge (catalogue research). Real pua is covered edge to edge: its
# figures interlock with hooked scrolls and small diamonds, and repeats mirror and turn (frieze geometry: Penn,
# Horniman and Met pua; "Frieze patterns in Pua Kumbu", EAI 2021). The board is fixed on battens off the wall.
def _pua_panel(m, v):
    W, H, rel, kind, n, border = (v["width"], v["height"], v["relief"], int(round(v["motif"])),
                                  int(round(v["repeats"])), int(round(v["border"])))
    fr = PANEL_FRAME
    face = -(STANDOFF + BOARD)  # the board's front
    # the battens: level belian cleats pegged to the wall, the board fixed on them
    zb = [fr + 0.05, H - fr - 0.05] if H < 1.2 else list(np.linspace(fr + 0.05, H - fr - 0.05,
                                                                        int(math.ceil(H / 0.6)) + 1))
    for z in zb:
        m.add(sw.BELIAN, *_box_along((-W / 2 + fr + 0.02, -STANDOFF / 2, z), (W / 2 - fr - 0.02, -STANDOFF / 2, z),
                                     0.05, STANDOFF, 0.004, up=ds.Y), piece="battens")
    # the board, in vertical planks with thin joints over a backing, its ground painted black on each plank
    planks = max(1, int(math.ceil((W - 2 * fr) / 0.3)))
    pw = (W - 2 * fr) / planks
    for k in range(planks):
        x0 = -W / 2 + fr + k * pw
        m.add(sw.BELIAN, *ds.block(x0 + 0.0015, face, fr - 0.01, x0 + pw - 0.0015, -STANDOFF - 0.004,
                                   H - fr + 0.01), piece="board")
        m.add(sw.MOTIF_BLACK, *ds.block(x0 + 0.0015, face - COAT, fr, x0 + pw - 0.0015, face + 0.0004, H - fr),
              piece="black paint")
    m.add(sw.BELIAN, *ds.block(-W / 2 + fr, -STANDOFF - 0.004, fr - 0.01, W / 2 - fr, -STANDOFF, H - fr + 0.01),
          piece="board")
    # the frame: a deep moulded box frame back to the wall (hiding the battens), mitred, a bead along its inside
    ft = STANDOFF + BOARD + max(rel, 0.006) + 0.012
    sides = (((-W / 2, 0), (W / 2, 0), (W / 2 - fr, fr), (-W / 2 + fr, fr)),
             ((W / 2, 0), (W / 2, H), (W / 2 - fr, H - fr), (W / 2 - fr, fr)),
             ((W / 2, H), (-W / 2, H), (-W / 2 + fr, H - fr), (W / 2 - fr, H - fr)),
             ((-W / 2, H), (-W / 2, 0), (-W / 2 + fr, fr), (-W / 2 + fr, H - fr)))
    for quad in sides:
        trap = Polygon(quad)
        _relief(m, sw.BELIAN, trap, -ft + 0.01, 0.0, "frame")
        _relief(m, sw.BELIAN, trap.buffer(-0.01, 2, join_style=2), -ft, -ft + 0.0102, "frame")
        bead = LineString(quad[2:]).buffer(0.006, 4, cap_style=2)
        _relief(m, sw.TIMBER_LIGHT, bead.intersection(trap.buffer(-0.001)), -ft - 0.005, -ft + 0.0102, "frame bead")
    # the motifs
    cells = pua_cells(W, H, kind, n, border)
    _motif_cells(m, cells, kind, face, rel)
    # the tumpal borders, top and bottom
    if border:
        bh = border_h(H)
        d = rel if rel > 1e-4 else PAINT
        for z0, up in ((fr, True), (H - fr - bh, False)):
            _relief(m, sw.TIMBER_LIGHT, _tumpal(W - 2 * fr - 0.02, bh, z0, up), face - d, face, "border")
            _relief(m, sw.MOTIF_WHITE, box(-W / 2 + fr, z0 + (bh - 0.008 if up else 0.0), W / 2 - fr,
                                           z0 + (bh if up else 0.008)), face - 0.5 * d - PAINT, face,
                    "white paint")
    # wooden pegs through the board into the battens
    for zc in zb:
        for xc in (-W / 4, W / 4):
            m.add(sw.BELIAN, *_rod((xc, face - 0.0035, zc), (xc, -STANDOFF + 0.01, zc), 0.009, 0.008, 10),
                  piece="pegs")


# =========================================================================== the bilik door
# Ref: each family's bilik opens onto the ruai through one plank door in the partition wall, over a raised belian
# threshold (the threshold is a ritual boundary of the bilik: Sather, "Posts, hearths and thresholds"); doors are
# about 0.75-0.9 m wide and 1.7-1.9 m high, of vertical planks on back ledges, pivoting on pins, barred inside with a
# sliding wooden latch, often with a carved or painted pua motif and a pierced vent panel above (Batang Ai and Kapit
# longhouses, Sarawak Cultural Village; catalogue research).
DOOR_FRAME = 0.07  # m: the jambs' and head's width
TRANSOM = 0.04  # m: the rail between the leaf and the vent panel
VENT_MIN, VENT_MAX = 0.12, 0.4  # m: the vent panel's height


def _bilik_door(m, v):
    w, h, thr, dep, kind = v["width"], v["height"], v["threshold"], v["depth"], int(round(v["motif"]))
    f = DOOR_FRAME
    has_thr = thr > 1e-3
    # the raised threshold: a belian beam with chamfered top edges, pegged to the jambs
    if has_thr:
        c = min(0.02, 0.3 * thr)
        prof = Polygon([(0, 0), (dep, 0), (dep, thr - c), (dep - c, thr), (c, thr), (0, thr - c)])
        m.add(sw.BELIAN, *ds.side_profile(prof, -w / 2, w / 2), piece="threshold")
        for sg in (-1, 1):
            m.add(sw.TIMBER_LIGHT, *_rod((sg * (w / 2 - f / 2), 0.0, thr * 0.55),
                                         (sg * (w / 2 - f / 2), 0.012, thr * 0.55), 0.011, 0.011, 10),
                  piece="pegs")
    z_in = thr if has_thr else 0.0
    # the frame: two jambs and a head, chamfered on the room side
    ch = min(0.012, 0.15 * dep)
    yc = min(0.012, 0.2 * dep)  # the frame stands back this much: its carving fills the front
    for sg in (-1, 1):
        x0, x1 = sorted((sg * w / 2, sg * (w / 2 - f)))
        sec = Polygon([(x0, yc), (x1, yc), (x1, dep), (x0, dep)])
        if ch > 1e-4:
            xi = x0 if sg > 0 else x1  # the inner edge
            sec = sec.difference(Polygon([(xi - ch, yc - 0.001), (xi + ch, yc - 0.001), (xi, yc + ch)]))
        m.add(sw.BELIAN, *ds.prism(_clean(sec, 1e-6), z_in, h - f), piece="frame")
    m.add(sw.BELIAN, *ds.block(-w / 2, yc, h - f, w / 2, dep, h), piece="frame")
    # the carved fronts of the jambs (a climbing vine of hooks) and the head (tumpal triangles)
    vine = []
    for sg in (-1, 1):
        xc = sg * (w / 2 - f / 2)
        zs_ = np.arange(z_in + 0.08, h - f - 0.08, 0.16)
        vine.append(LineString([(xc + 0.012 * math.sin(3 * z), z) for z in np.linspace(z_in + 0.04, h - f - 0.04,
                                                                                         30)]).buffer(0.006, 3))
        for i, z in enumerate(zs_):
            side = 1 if i % 2 else -1
            vine.append(_hook((xc, z), (xc + side * 0.018, z + 0.05), 0.03, 0.007, 1.2, cw=side > 0, res=4))
    vine.append(_tumpal(w - 0.04, f - 0.02, h - f + 0.01, up=True))
    carve = _clean(shapely.unary_union(vine).intersection(
        shapely.unary_union([box(-w / 2 + 0.004, z_in, -w / 2 + f - 0.004, h - f), box(w / 2 - f + 0.004, z_in,
                                                                                         w / 2 - 0.004, h - f),
                             box(-w / 2 + 0.004, h - f + 0.004, w / 2 - 0.004, h - 0.004)])), 1e-5)
    if yc > 1e-4:
        _relief(m, sw.BELIAN, carve, 0.0, yc + 0.001, "frame carving")
        m.add(sw.BELIAN, *ds.block(-w / 2, yc * 0.4, z_in, -w / 2 + 0.004, yc + 0.001, h), piece="frame")
        m.add(sw.BELIAN, *ds.block(w / 2 - 0.004, yc * 0.4, z_in, w / 2, yc + 0.001, h), piece="frame")
    # the leaf: vertical planks with thin gaps, on ledges and a brace behind
    iw = w - 2 * f
    yf = min(0.035, 0.3 * dep)  # the leaf's front
    t = min(0.03, 0.4 * dep)
    yb = yf + t
    avail = h - f - z_in
    # the leaf about 1.8 m; the pierced vent panel over its transom takes what is left (at least VENT_MIN, at most
    # VENT_MAX: a very tall opening gets a taller leaf)
    vent_h = min(VENT_MAX, max(VENT_MIN, avail - 1.8 - TRANSOM))
    hd = avail - vent_h - TRANSOM
    zb, zt = z_in + 0.006, z_in + hd - 0.006
    n = max(4, int(round(iw / 0.15)))
    pw = (iw - 0.01) / n
    rng = _rng(w, h, thr)
    for k in range(n):
        x0 = -iw / 2 + 0.005 + k * pw
        top = zt - (rng.uniform(0, 0.004) if k % 2 else 0.0)
        m.add(sw.TIMBER_LIGHT, *_box_along((x0 + pw / 2, yf + t / 2, zb), (x0 + pw / 2, yf + t / 2, top), pw - 0.003,
                                           t, min(0.004, 0.1 * t), up=ds.Y), piece="door planks")
    lt = max(0.006, min(0.025, dep - yb - 1e-4))
    zl = [zb + 0.18, zb + hd / 2 + 0.12, zt - 0.18]
    for z in (zl[0], zl[2]):
        m.add(sw.TIMBER_LIGHT, *ds.block(-iw / 2 + 0.03, yb, z - 0.05, iw / 2 - 0.03, yb + lt, z + 0.05),
              piece="ledges")
    brace = Polygon([(-iw / 2 + 0.06, zl[0] + 0.05), (-iw / 2 + 0.06, zl[0] + 0.14), (iw / 2 - 0.06, zl[2] - 0.05),
                     (iw / 2 - 0.06, zl[2] - 0.14)])
    _relief(m, sw.TIMBER_LIGHT, brace.difference(box(-iw, zl[1] - 0.07, iw, zl[1] + 0.07)), yb, yb + lt * 0.9,
            "ledges")
    for z in (zl[0], zl[2]):  # treenails through the ledges, showing on the front
        for k in range(n):
            x = -iw / 2 + 0.005 + (k + 0.5) * pw
            m.add(sw.BELIAN, *_rod((x, yf - 0.002, z), (x, yb + lt * 0.5, z), 0.008, 0.008, 8), piece="treenails")
    # pivots: pins at the hinge side turning in the threshold and the head
    xh = -iw / 2 + 0.03
    m.add(sw.CAST_IRON, *_rod((xh, yf + t / 2, z_in - 0.03 if has_thr else 0.002), (xh, yf + t / 2, zb + 0.03),
                              0.01, 0.01, 10), piece="pivots")
    m.add(sw.CAST_IRON, *_rod((xh, yf + t / 2, zt - 0.03), (xh, yf + t / 2, zt + 0.03), 0.01, 0.01, 10),
          piece="pivots")
    # the latch bar: a wooden bar sliding in two keepers on the leaf into a third on the jamb
    zm = zl[1]
    m.add(sw.BELIAN, *_box_along((-0.05, yb + lt / 2, zm), (iw / 2 + 0.04, yb + lt / 2, zm), 0.035,
                                 lt * 0.8, 0.004, up=ds.Z), piece="latch bar")
    m.add(sw.BELIAN, *_rod((0.02, yb + lt * 0.5, zm + 0.017), (0.02, yb + lt * 0.5, zm + 0.06), 0.008, 0.007, 8),
          piece="latch bar")  # its knob
    for x in (-0.03, 0.18):
        m.add(sw.TIMBER_LIGHT, *ds.block(x - 0.025, yb, zm - 0.035, x + 0.025, yb + lt, zm - 0.0195),
              piece="keepers")
        m.add(sw.TIMBER_LIGHT, *ds.block(x - 0.025, yb, zm + 0.0195, x + 0.025, yb + lt, zm + 0.035),
              piece="keepers")
    m.add(sw.TIMBER_LIGHT, *ds.block(iw / 2 + 0.005, yb, zm - 0.04, iw / 2 + 0.06, yb + lt, zm + 0.04),
          piece="keepers")
    # a rattan pull loop on the front
    m.add(sw.RATTAN, *_torus((iw / 2 - 0.1, max(0.006, yf - 0.006), zm - 0.03), ds.Y, 0.03, 0.005, 20, 6),
          piece="pull")
    # the motif panel on the front, its motif carved (or painted) in relief
    if kind > 0:
        pt = min(0.012, 0.4 * yf)
        face = yf - pt
        pw2, ph = 0.62 * iw, min(0.36, 0.3 * hd)
        zc = zt - 0.12 - ph / 2
        m.add(sw.BELIAN, *ds.block(-pw2 / 2, face, zc - ph / 2, pw2 / 2, yf + 0.001, zc + ph / 2), piece="motif panel")
        rel = min(0.008, 0.5 * face)
        _motif_cells(m, [(0.0, zc, pw2 * 0.9, ph * 0.86, False)], kind, face, rel)
        m.add(sw.MOTIF_BLACK, *ds.block(-pw2 / 2 + 0.01, face - COAT, zc - ph / 2 + 0.01, pw2 / 2 - 0.01,
                                        face + 0.0004, zc + ph / 2 - 0.01), piece="black paint")
    # the vent panel above: a transom rail, then a board pierced with diamonds and crosses in turn
    z0, z1 = z_in + hd + TRANSOM, h - f
    m.add(sw.BELIAN, *ds.block(-iw / 2, 0.0, z_in + hd, iw / 2, dep * 0.7, z0), piece="transom")
    board = box(-iw / 2 + 0.002, z0, iw / 2 - 0.002, z1)
    holes = []
    cols = max(4, int(iw / 0.11))
    rows = max(1, int((z1 - z0 - 0.03) / 0.1))
    for i in range(cols):
        for j in range(rows):
            cx = -iw / 2 + (i + 0.5) * iw / cols
            cz = z0 + 0.015 + (j + 0.5) * (z1 - z0 - 0.03) / rows
            r = min(0.035, 0.4 * (z1 - z0 - 0.03) / rows, 0.4 * iw / cols)
            if (i + j) % 2:  # a cross
                holes.append(box(cx - 0.22 * r, cz - r, cx + 0.22 * r, cz + r).union(
                    box(cx - 0.8 * r, cz - 0.22 * r, cx + 0.8 * r, cz + 0.22 * r)))
            else:  # a diamond
                holes.append(Polygon([(cx, cz - r), (cx + r * 0.8, cz), (cx, cz + r), (cx - r * 0.8, cz)]))
    _relief(m, sw.TIMBER_LIGHT, board.difference(shapely.unary_union(holes)), yf, yb, "vent")


# =========================================================================== the pandong festival altar
# Ref: at Gawai the Iban raise offering shrines of bamboo poles on the ruai, hung with pua kumbu (the pua itself is
# "used as a pandong, a place to put the sacrifices"; its poles stand for the poles of a shaman's shrine) and with
# woven ornaments; offerings of rice cakes, eggs, betel and tuak are laid on a tray; the bamboo tops are split and
# frayed into fringes (Low 2008 on pua kumbu; Cambridge MAA photograph of a bamboo sangar altar; Gawai Dayak
# accounts; catalogue research: poles 2.2-3 m, an open box 1.0-1.5 m square).
FRAY = 8  # frayed strips at each pole's top
FRAY_LEN = 0.32  # m


def pandong_poles(width: float, n: int) -> list:
    """(x, y) of *n* poles round a square *width* across (their centres): the corners, then along the sides."""
    a = width / 2 - 0.035
    pts = [(-a, -a), (a, -a), (a, a), (-a, a)]
    extra = [0, 0, 0, 0]
    for k in range(max(0, n - 4)):
        extra[k % 4] += 1  # front, back, left, right in turn
    sides = (((-a, -a), (a, -a)), ((-a, a), (a, a)), ((-a, -a), (-a, a)), ((a, -a), (a, a)))
    for (p, q), e in zip(sides, extra):
        for i in range(e):
            t = (i + 1) / (e + 1)
            pts.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return pts


def _ribbon(path, across, width, thick):
    """A thin strip *width* wide along the points *path* (k, 3), its width along *across* (k, 3) at each point."""
    path, across = np.asarray(path, float), np.asarray(across, float)
    P = np.stack([path - across * width / 2, path + across * width / 2], axis=1)
    return _sheet(P, thick)


def _pandong(m, v):
    H, W, n, cloth = v["height"], v["width"], int(round(v["poles"])), v["cloth"] >= 0.5
    r, rc = 0.035, 0.022
    pts = pandong_poles(W, n)
    top = H - FRAY_LEN + 0.06  # the culm's cut top
    for k, (x, y) in enumerate(pts):
        m.add(sw.BAMBOO, *_bamboo((x, y, 0.0), (x, y, top), r, 14, 0.34, hollow=False, seed=11 + k),
              piece="bamboo poles")
        # the top split into a fringe of strips curling out, their tips at the full height
        for j in range(FRAY):
            a = 2 * math.pi * j / FRAY + 0.3 * k
            ca, sa = math.cos(a), math.sin(a)
            s = np.linspace(0.0, 1.0, 9)
            z0 = top - 0.06
            rad = 0.8 * r + 0.06 * s + 0.12 * s ** 2.2 * (0.8 + 0.4 * ((j * 7 + k) % 3) / 2)
            zs = z0 + (H - z0) * (1 - (1 - s) ** 1.6)
            path = np.column_stack([x + rad * ca, y + rad * sa, zs])
            across = np.tile([-sa, ca, 0.0], (len(s), 1)) * (1 - 0.55 * s)[:, None]
            m.add(sw.BAMBOO, *_ribbon(path, across, 0.018, 0.0025), piece="frayed tops")
        _lash(m, (x, y, top - 0.09), ds.Z, r * 1.02, 4, 0.006)  # a binding stops the split running down
    # crossbars round the sides at three levels, lashed to the poles' outsides
    a = W / 2 - 0.035
    levels = (0.3 * H, 0.58 * H, H - FRAY_LEN - 0.12)
    sides = (((-a, -a), (a, -a), (0, -1)), ((a, -a), (a, a), (1, 0)), ((a, a), (-a, a), (0, 1)),
             ((-a, a), (-a, -a), (-1, 0)))
    for li, z in enumerate(levels):
        for si, (p, q, o) in enumerate(sides):
            zz = z + (2.2 * rc if si % 2 else 0.0)
            off = np.array([o[0], o[1], 0.0]) * (r + rc)
            p0 = np.array([p[0], p[1], zz]) + off
            p1 = np.array([q[0], q[1], zz]) + off
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            m.add(sw.BAMBOO, *_bamboo(p0 - d * 0.08, p1 + d * 0.08, rc, 12, 0.3, seed=50 + 4 * li + si),
                  piece="crossbars")
            for (x, y) in pts:  # a lashing where the bar passes each pole on this side
                c = np.array([x, y, zz])
                rel = c - np.array([p[0], p[1], zz])
                if abs(np.dot(rel, d) - np.linalg.norm(rel)) < 1e-6 or np.linalg.norm(rel) < 1e-6:
                    along = np.dot(rel, d)
                    if -1e-6 <= along <= np.linalg.norm(p1 - p0) + 1e-6:
                        _cross_lash(m, c + off * 0.55, ds.Z, d, r, rc, 0.006)
    # a shelf inside on the lowest bars: slats on two bearers, with the offerings on it
    zs = levels[0] + 2 * rc + 0.01
    for sg in (-1, 1):
        m.add(sw.BAMBOO, *_bamboo((-a, sg * (a - 0.15), zs - 0.02), (a, sg * (a - 0.15), zs - 0.02), 0.018, 10, 0.3,
                                  seed=70 + sg), piece="shelf")
    ns = max(6, int((2 * a - 0.1) / 0.06))
    for k in range(ns):
        x = -a + 0.08 + k * (2 * a - 0.16) / (ns - 1)
        m.add(sw.BAMBOO, *_box_along((x, -a + 0.08, zs), (x, a - 0.08, zs), 0.04, 0.012, 0.003), piece="shelf")
    zt = zs + 0.006
    m.add(sw.RATTAN, *_moved_xyz(sw.lathe([(0, 0), (0.22, 0), (0.25, 0.06), (0.235, 0.06), (0.21, 0.014),
                                           (0, 0.014)], 32), (0, 0, zt)), piece="offering tray")
    m.add(sw.RATTAN, *_torus((0, 0, zt + 0.06), ds.Z, 0.243, 0.008, 32, 5), piece="offering tray")
    rng = _rng(H, W, n)
    for k in range(7):  # rice cakes in a ring
        t = k * 2 * math.pi / 7
        m.add(OFFERING, *_moved_xyz(sw.lathe([(0, 0), (0.035, 0), (0.035, 0.028), (0.02, 0.034), (0, 0.034)], 14),
                                    (0.14 * math.cos(t), 0.14 * math.sin(t), zt + 0.014)), piece="offerings")
    for k in range(3):  # eggs in the middle
        m.add(OFFERING, *ds._ellipsoid(0.03 * (k - 1), 0.02 * (k % 2), zt + 0.04, 0.021, 0.021, 0.028, 12, 8),
              piece="offerings")
    for k in range(5):  # betel-leaf packets round the edge of the shelf
        c = np.array([-a + 0.18 + rng.uniform(0, 0.05), -a + 0.15 + k * (2 * a - 0.3) / 4, zs + 0.006])
        m.add(LEAF_GREEN, *_box_along(c, c + (0.09, 0.01, 0), 0.05, 0.018, 0.006), piece="betel leaves")
    m.add(sw.TERRACOTTA, *_moved_xyz(sw.lathe([(0, 0), (0.06, 0), (0.09, 0.08), (0.07, 0.16), (0.035, 0.19),
                                               (0.04, 0.22), (0, 0.22)], 20), (a - 0.2, a - 0.2, zs + 0.006)),
          piece="tuak jar")
    # ornaments: woven tassels with beads and plaited rattan rings hanging from the top bars
    zh = levels[2]
    for k in range(2 * len(sides)):
        si = k % 4
        p, q, o = sides[si]
        t = 0.3 + 0.4 * (k // 4)
        c = np.array([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), zh + (2.2 * rc if si % 2 else 0.0)])
        c += np.array([o[0], o[1], 0.0]) * (r + rc)
        drop = 0.35 + 0.1 * ((k * 5) % 3)
        m.add(sw.RATTAN, *_rod(c - (0, 0, rc), c - (0, 0, drop), 0.003, 0.003, 6), piece="ornaments")
        m.add(sw.RATTAN, *_torus(c - (0, 0, rc + 0.005), ds.Y if si % 2 == 0 else ds.X, rc + 0.006, 0.004, 12, 4),
              piece="ornaments")
        for b in range(4):
            m.add(sw.MOTIF_YELLOW if b % 2 else sw.MOTIF_RED,
                  *ds._ellipsoid(c[0], c[1], c[2] - 0.08 - 0.055 * b, 0.014, 0.014, 0.018, 10, 6),
                  piece="beads" if b % 2 else "red beads")
        m.add(sw.MOTIF_WHITE, *_moved_xyz(sw.lathe([(0, 0), (0.04, 0.0), (0.01, 0.12), (0, 0.125)], 14),
                                          c - (0, 0, drop + 0.1)), piece="tassels")
        m.add(sw.RATTAN, *_torus(c - (0, 0, drop * 0.55), ds.Z, 0.05, 0.006, 16, 5), piece="ornaments")
    # the pua cloths draped over the top bars of three sides, hanging outside in folds, their ikat diamonds raised
    if cloth:
        for si in (1, 2, 3):
            p, q, o = sides[si]
            zt0 = levels[2] + (2.2 * rc if si % 2 else 0.0) + rc
            drop = zt0 - levels[0] - 0.05
            _pua_drape(m, np.array([*p, zt0]), np.array([*q, zt0]), np.array([o[0], o[1], 0.0]), r + 2 * rc + 0.008,
                       drop, seed=si)
    # a woven mat under it
    m.add(sw.RATTAN, *ds.block(-a - 0.25, -a - 0.25, 0.0, a + 0.25, a + 0.25, 0.006), piece="mat")


def _pua_drape(m, p, q, out, off, drop, seed=0):
    """A pua kumbu hung from the bar p-q (outside it by *off* along *out*), *drop* long, in folds; diamonds of its
    ikat pattern raised on its outer face."""
    ph = seed * 1.3
    L = float(np.linalg.norm(q - p))
    d = (q - p) / L

    def at(s, t, lift=0.0):
        """The cloth's outer surface at (s along the bar, t down from it), *lift* out from it."""
        fold = 0.03 * math.sin(2 * math.pi * s / 0.2 + ph) * (0.4 + 0.6 * t / drop)
        sag = 0.02 * math.sin(math.pi * s / L)
        return p + d * s + out * (off + fold + lift + 0.01 * t / drop) - (0, 0, t + sag * (1 - t / drop))

    ns, nt = 64, 14  # fine enough across the folds that the cloth's facets stay close to its curve
    S, Tt = np.linspace(0.02, L - 0.02, ns), np.linspace(0.0, drop, nt)
    P = np.array([[at(s, t) for t in Tt] for s in S])
    m.add(PUA_CLOTH, *_sheet(P, 0.004), piece="pua cloth")

    def stroke(path, width, lift=0.0055, thick=0.002):
        """A woven line of the pattern along *path* ((s, t) points on the cloth), lying on its outer face (well
        clear of the cloth's 4 mm, so it never shows through on the inside)."""
        path = np.asarray(path, float)
        d = np.gradient(path, axis=0)
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        grid = [[at(*(q + n_ * v * width / 2), lift) for v in (-1.0, 1.0)] for q, n_ in zip(path, n)]
        m.add(PUA_PATTERN, *_sheet(np.array(grid), thick), piece="pua pattern")

    # the ikat pattern: rows of diamonds (buah) outlined in cream, an iron hook curling off each side corner and a
    # small solid diamond at each heart
    rows = max(2, int(drop / 0.3))
    cols = max(2, int(L / 0.28))
    for i in range(cols):
        for j in range(rows):
            sc = 0.02 + (i + 0.5) * (L - 0.04) / cols
            tc = (j + 0.5) * drop / rows
            hw, hh = 0.36 * (L - 0.04) / cols, 0.36 * drop / rows
            corners = [(sc, tc - hh), (sc + hw, tc), (sc, tc + hh), (sc - hw, tc)]
            for k in range(4):  # the outline, one woven line a side
                a, b = np.array(corners[k]), np.array(corners[(k + 1) % 4])
                stroke(np.linspace(a - 0.04 * (b - a), b + 0.04 * (b - a), 5), 0.014)
            for sg in (-1, 1):  # a hook off each side corner, curling out and back
                c0 = np.array([sc + sg * hw, tc])
                stroke(_spiral(c0[0] + sg * 0.035, c0[1] - 0.035, 0.0495, 0.008, 1.1,
                               start=math.atan2(0.035, -sg * 0.035), n=12, cw=sg < 0), 0.011)
            heart = [[at(sc + v * 0.3 * hw * max(0.15, 1 - abs(u)), tc + u * 0.3 * hh, 0.0055)
                      for v in (-1.0, 0.0, 1.0)] for u in np.linspace(-1.0, 1.0, 5)]
            m.add(PUA_PATTERN, *_sheet(np.array(heart), 0.002), piece="pua pattern")
    # its fringe along the bottom
    for i in range(int(L / 0.03)):
        s = 0.03 + i * 0.03
        if s > L - 0.03:
            break
        a0 = at(s, drop - 0.01)
        m.add(PUA_CLOTH, *_rod(a0, a0 - (0, 0, 0.05), 0.0035, 0.002, 5), piece="fringe")


# =========================================================================== bark sheets (shared)
def _bark_sheet(origin, es, et, en, w, h, seed, n0=0.006, curl=0.035, thick=0.008, rag_top=True, rag_bottom=True,
                step=0.025):
    """(V, F): a sheet of tree bark *w* wide and *h* tall from *origin* in the plane (es across, et up), standing
    out along *en* by *n0* and curling out towards its long edges by up to *curl*, with fibre ridges down it and
    ragged top and bottom edges (from *seed*); its points about *step* apart across it."""
    rng = np.random.default_rng(abs(int(seed)))
    ns = max(8, int(w / step) + 1)
    nt = max(6, int(h / 0.16) + 1)
    s = np.linspace(0.0, w, ns)
    jb = rng.uniform(0.0, 0.035, ns) * rag_bottom
    jt = rng.uniform(0.0, 0.035, ns) * rag_top
    jb[0] = 0.0
    jt[-1] = 0.0
    ridge = 0.003 * np.sin(2 * math.pi * s / 0.028 + rng.uniform(0, 6)) + 0.002 * np.sin(2 * math.pi * s / 0.011)
    ph = rng.uniform(0, 6.28)
    es, et, en = (np.asarray(a, float) for a in (es, et, en))
    P = np.zeros((ns, nt, 3))
    for j in range(nt):
        u = j / (nt - 1)
        t = jb + u * (h - jt - jb)
        n = n0 + curl * (2 * s / w - 1) ** 2 + ridge + 0.006 * math.sin(3 * u + ph) * np.sin(math.pi * s / w)
        P[:, j] = origin + s[:, None] * es + t[:, None] * et + n[:, None] * en
    return _sheet(P, thick)


# =========================================================================== the bark wall
# Ref: older Iban bilik and ruai walls were clad in large sheets of tree bark (kulit kayu), peeled soft from felled
# trees ("Puduh" bark at Rumah Sambau, DayakDaily) and drying hard, held flat by split-pole battens tied with rattan;
# sheets 0.6-1.0 m wide and 1.5-2.5 m tall, overlapping, rough and ridged (catalogue research; Iban longhouse at
# Sarawak Cultural Village).
def bark_layout(width: float, height: float, sheet: float, batten: float) -> tuple:
    """(sheets across, rows of sheets, battens) of a bark wall: sheets about *sheet* wide, at most 2.5 m tall, and
    level battens about *batten* apart up it."""
    n = max(1, int(math.ceil(width / sheet - 1e-9)))
    rows = max(1, int(math.ceil(height / 2.5 - 1e-9)))
    battens = max(2, int(math.floor(height / batten + 1e-9)))
    return n, rows, battens


RAIL_D = 0.06  # m: the wall rails the bark is fixed on, out from the wall behind


def _bark_wall(m, v):
    W, H, sheet, bat = v["width"], v["height"], v["sheet"], v["batten"]
    n, rows, nb = bark_layout(W, H, sheet, bat)
    sw_ = W / n
    rh = H / rows
    lap = min(0.08, 0.3 * sw_)
    # the wall rails: level round poles against the wall, the bark sheets fixed on their fronts
    rr = RAIL_D / 2
    nr = max(3, int(math.ceil(H / 0.8)) + 1)
    for z in np.linspace(0.12, H - 0.12, nr):
        m.add(sw.TIMBER_LIGHT, *_round((-W / 2, -rr, z), (W / 2, -rr, z), [(0.0, rr * 0.97), (W / 2, rr),
                                                                          (W, rr * 0.93)], 12), piece="wall rails")
    for r in range(rows):
        z0 = r * rh - (0.1 if r > 0 else 0.0)
        z1 = (r + 1) * rh
        for k in range(n):
            x0 = max(-W / 2, -W / 2 + k * sw_ - lap / 2)
            x1 = min(W / 2, -W / 2 + (k + 1) * sw_ + lap / 2)
            n0 = RAIL_D + 0.02 + 0.012 * (k % 2) + 0.02 * r
            V, F = _bark_sheet((x0, 0.0, z0), ds.X, ds.Z, -ds.Y, x1 - x0, z1 - z0, seed=1000 * r + k, n0=n0,
                               rag_bottom=r > 0, rag_top=r < rows - 1)
            V[:, 2] = np.clip(V[:, 2], 0.0, H)  # the wall's bottom and top edges cut level
            m.add(sw.BARK, V, F, piece="bark sheets")
    # level battens: split poles across the whole width, tied with rattan at every sheet joint
    rb = 0.02
    yb = -(RAIL_D + 0.02 + 0.012 + 0.02 * (rows - 1) + 0.008 + rb)
    for i in range(nb):
        z = (i + 0.5) * H / nb
        m.add(sw.TIMBER_LIGHT, *_round((-W / 2, yb, z), (W / 2, yb, z), [(0.0, rb * 0.95), (W / 2, rb), (W, rb * 0.9)],
                                       12), piece="battens")
        for k in range(n + 1):
            x = min(W / 2 - 0.03, max(-W / 2 + 0.03, -W / 2 + k * sw_))
            _lash(m, (x, yb, z), ds.X, rb, 3, 0.005, n=10)
        # a tie through the bark: a rattan stitch either side of the batten at the sheet's middles, back to the rails
        for k in range(n):
            x = -W / 2 + (k + 0.5) * sw_
            for dz in (-1, 1):
                m.add(sw.RATTAN, *_rod((x, yb + rb * 0.3, z + dz * (rb + 0.006)), (x, -RAIL_D + 0.004,
                                                                                   z + dz * (rb + 0.006)),
                                       0.004, 0.004, 6), piece="rattan ties")


# =========================================================================== the langkau farm hut
# Ref: Iban hill-padi farmers live in a langkau beside the umai during the farming season: a small hut raised on
# round posts, its floor of split bamboo or split nibong ("still used for the flooring of open gallery or temporary
# shed"), walls of bark or bamboo, a steep atap (nipah or sago leaf) roof with deep eaves, an open front platform and
# a notched-log ladder (tangga); a hearth with three stones and a smoking rack inside (Sarawak Museum longhouse
# notes; Freeman, Report on the Iban; catalogue research: 3-5 x 3-4 m, raised 1-2 m).
FLOOR_T = 0.22  # m: from the stilts' tops to the top of the floor (bearer, joist, slat)
WALL_H = 1.8  # m: the bark walls' height above the floor
EAVE = 0.6  # m: how far the roof runs out past the walls (level)
ROW = 0.2  # m: the atap rows' spacing up the slope


def hut_stilts(length: float, width: float, platform: float) -> int:
    """How many stilts carry a langkau *length* x *width* with a front platform *platform* deep."""
    nx, ny = _hut_grid(length, width)
    return nx * ny + (nx if platform > 0.05 else 0)


def _hut_grid(length, width):
    return max(2, int(math.ceil(length / 2.0 - 1e-9)) + 1), max(2, int(math.ceil(width / 2.0 - 1e-9)) + 1)


def ladder_notches(stilts: float) -> int:
    """How many notches the ladder up to a floor on stilts *stilts* high has (a step about every 0.3 m)."""
    return max(2, int(round((stilts + FLOOR_T) / 0.3)))


def _thatch(m, E, es, eu, en, x_half, length, seed, piece="atap roof"):
    """Overlapping rows of atap up a slope *length* long from the eave point *E* (es along the eave, eu up the
    slope, en out of it), each row a layer with a ragged lower edge, the eave row thick."""
    rng = np.random.default_rng(abs(int(seed)))
    rows = max(2, int(math.ceil(length / ROW)))
    xs = np.arange(-x_half, x_half + 1e-9, 0.045)
    xs[-1] = x_half
    for k in range(rows):
        u0 = k * ROW
        u1 = min(length, u0 + ROW + 0.12)
        jag = rng.uniform(0.0, 0.05 if k else 0.07, len(xs))
        bottom = [(x, u0 - j) for x, j in zip(xs, jag)]
        poly = Polygon(bottom + [(x_half, u1), (-x_half, u1)])
        n0 = 0.006 + 0.012 * (k % 2)
        t = 0.06 if k == 0 else 0.03
        V, F = ds.extrude(poly, es, eu, n0, n0 + t)
        m.add(sw.ATAP, *_solid(V + E, F), piece=piece)


def _langkau(m, v):
    L, W, S, pitch, P = v["length"], v["width"], v["stilts"], math.radians(v["pitch"]), v["platform"]
    tn = math.tan(pitch)
    zf = S + FLOOR_T  # the floor's top
    zw = zf + WALL_H  # the walls' top (and the roof's eave line)
    ridge = zw + (W / 2 + EAVE) * tn
    nx, ny = _hut_grid(L, W)
    xs = np.linspace(-L / 2 + 0.1, L / 2 - 0.1, nx)
    ys = np.linspace(-W / 2 + 0.1, W / 2 - 0.1, ny)
    rng = _rng(L, W, S)
    plat = P > 0.05
    yfp = -W / 2 - P  # the platform's front edge
    # ------------------------------------------------ stilts on flat stones, bearers across, joists along
    rows_y = list(ys) + ([yfp + 0.12] if plat else [])
    for j, y in enumerate(rows_y):
        top = S if j < len(ys) else S - 0.1
        for i, x in enumerate(xs):
            r = 0.07 + 0.01 * rng.random()
            lean = rng.uniform(-0.015, 0.015, 2)
            m.add(sw.BELIAN, *_round((x + lean[0], y + lean[1], 0.0), (x, y, top),
                                     [(0.0, r * 1.08), (0.15, r), (0.6 * top, r * 0.95), (top, r * 0.9)], 14),
                  piece="stilts")
            m.add(sw.GRANITE, *ds._ellipsoid(x, y, -0.01, 0.16, 0.13, 0.04, 10, 5), piece="footing stones")
    for x in xs:  # bearers along y on each row of stilts
        m.add(sw.BELIAN, *_round((x, -W / 2 - 0.05, S + 0.06), (x, W / 2 + 0.05, S + 0.06),
                                 [(0.0, 0.06), (W + 0.1, 0.055)], 12), piece="floor beams")
        for y in ys:
            _cross_lash(m, (x, y, S + 0.02), ds.Z, ds.Y, 0.075, 0.06, 0.007)
    nj = max(3, int(round(W / 0.45)) + 1)
    for y in np.linspace(-W / 2 + 0.04, W / 2 - 0.04, nj):  # joists along x on the bearers
        m.add(sw.BAMBOO, *_bamboo((-L / 2, y, S + 0.155), (L / 2, y, S + 0.155), 0.035, 12, 0.4, seed=int(100 * y) + 7),
              piece="joists")
    # split-bamboo floor slats across the width, small gaps between, the first and last flush with the ends
    sw_w, gap = 0.07, 0.012
    n_sl = max(2, int(round((L + gap) / (sw_w + gap))))
    step = (L - sw_w) / (n_sl - 1)
    for k in range(n_sl):
        x = -L / 2 + sw_w / 2 + k * step
        m.add(sw.BAMBOO, *_box_along((x, -W / 2, zf - 0.015), (x, W / 2, zf - 0.015), sw_w, 0.03, 0.006),
              piece="bamboo floor")
    # ------------------------------------------------ the walls: posts, plates, bark panels, battens
    rail_z = zw + EAVE * tn - 0.05  # the wall plates the rafters sit on
    wx = np.linspace(-L / 2 + 0.04, L / 2 - 0.04, max(2, int(math.ceil(L / 1.3))) + 1)
    wy = np.linspace(-W / 2 + 0.04, W / 2 - 0.04, max(2, int(math.ceil(W / 1.3))) + 1)
    posts = set()
    for x in wx:
        posts |= {(x, -W / 2 + 0.04), (x, W / 2 - 0.04)}
    for y in wy:
        posts |= {(-L / 2 + 0.04, y), (L / 2 - 0.04, y)}
    for x, y in sorted(posts):
        m.add(sw.BELIAN, *_rod((x, y, zf), (x, y, rail_z - 0.05), 0.045, 0.04, 10), piece="wall posts")
    for sg in (-1, 1):
        m.add(sw.BELIAN, *_round((-L / 2 - 0.15, sg * (W / 2 - 0.04), rail_z), (L / 2 + 0.15, sg * (W / 2 - 0.04),
                                                                               rail_z),
                                 [(0.0, 0.05), (L + 0.3, 0.05)], 12), piece="wall plates")
        m.add(sw.BELIAN, *_round((sg * (L / 2 - 0.04), -W / 2, zw), (sg * (L / 2 - 0.04), W / 2, zw),
                                 [(0.0, 0.045), (W, 0.045)], 12), piece="wall plates")
    for sg in (-1, 1):  # the long walls' tops
        m.add(sw.BELIAN, *_round((-L / 2, sg * (W / 2 - 0.04), zw), (L / 2, sg * (W / 2 - 0.04), zw),
                                 [(0.0, 0.045), (L, 0.045)], 12), piece="wall plates")
    door_w, door_h = 0.75, 1.6
    seed = 0
    # bark panels outside the posts: the back and both ends whole, the front either side of the doorway
    spans = [(np.array([L / 2, W / 2, zf]), -ds.X, ds.Y, L),  # back, seen from behind
             (np.array([-L / 2, W / 2, zf]), -ds.Y, -ds.X, W),  # left end
             (np.array([L / 2, -W / 2, zf]), ds.Y, ds.X, W)]  # right end
    for x0, x1 in ((-L / 2, -door_w / 2 - 0.05), (door_w / 2 + 0.05, L / 2)):
        spans.append((np.array([x0, -W / 2, zf]), ds.X, -ds.Y, x1 - x0))
    for origin, es, en, length in spans:
        n = max(1, int(math.ceil(length / 0.75)))
        w = length / n
        for k in range(n):
            lap = 0.05
            s0 = max(0.0, k * w - lap / 2)
            s1 = min(length, (k + 1) * w + lap / 2)
            o = origin + es * s0 + en * 0.04
            V, F = _bark_sheet(o, es, ds.Z, en, s1 - s0, WALL_H - 0.03, seed=500 + seed, n0=0.004 + 0.01 * (k % 2),
                               curl=0.025, thick=0.008, step=0.035)
            seed += 1
            m.add(sw.BARK, V, F, piece="bark walls")
        for zb in (zf + 0.45, zf + 1.35):  # battens over the bark, tied at each post
            p0 = origin + en * 0.1 + (0, 0, zb - zf)
            m.add(sw.TIMBER_LIGHT, *_rod(p0, p0 + es * length, 0.018, 0.018, 8), piece="wall battens")
            for k in range(n + 1):
                _lash(m, p0 + es * min(length - 0.03, max(0.03, k * w)), es, 0.018, 2, 0.005, n=10)
    # the doorway: a frame, a threshold log and a woven bamboo door standing open
    for sg in (-1, 1):
        m.add(sw.BELIAN, *_box_along((sg * door_w / 2, -W / 2 - 0.02, zf), (sg * door_w / 2, -W / 2 - 0.02,
                                                                           zf + door_h + 0.08),
                                     0.08, 0.08, 0.01), piece="door frame")
    m.add(sw.BELIAN, *_box_along((-door_w / 2 - 0.1, -W / 2 - 0.02, zf + door_h + 0.04),
                                 (door_w / 2 + 0.1, -W / 2 - 0.02, zf + door_h + 0.04), 0.08, 0.08, 0.01),
          piece="door frame")
    m.add(sw.BELIAN, *_round((-door_w / 2, -W / 2 - 0.02, zf + 0.06), (door_w / 2, -W / 2 - 0.02, zf + 0.06),
                             [(0.0, 0.06), (door_w, 0.06)], 12), piece="door frame")
    hinge = np.array([door_w / 2 + 0.02, -W / 2 - 0.08, zf + 0.12])
    dd = np.array([math.cos(math.radians(-60)), math.sin(math.radians(-60)), 0.0])
    for k in range(9):  # the door: split bamboo laid upright, two cross ties
        o = hinge + dd * (0.04 + k * 0.08)
        m.add(sw.BAMBOO, *_box_along(o, o + (0, 0, door_h - 0.1), 0.07, 0.02, 0.005), piece="door")
    for zz in (0.3, door_h - 0.4):
        m.add(sw.BAMBOO, *_box_along(hinge + (0, 0, zz) + dd * 0.0, hinge + dd * 0.74 + (0, 0, zz), 0.05, 0.025,
                                     0.005), piece="door")
        _lash(m, hinge + (0, 0, zz), ds.Z, 0.03, 3, 0.006)
    # ------------------------------------------------ the roof: king posts, ridge, rafters, purlins, laths, atap
    for sg in (-1, 1):
        m.add(sw.BELIAN, *_rod((sg * (L / 2 - 0.04), 0.0, zf), (sg * (L / 2 - 0.04), 0.0, ridge - 0.06), 0.06, 0.05,
                               12), piece="posts")
    m.add(sw.BAMBOO, *_bamboo((-L / 2 - 0.35, 0.0, ridge - 0.06), (L / 2 + 0.35, 0.0, ridge - 0.06), 0.05, 14, 0.4,
                              seed=3), piece="ridge pole")
    cs, sn = math.cos(pitch), math.sin(pitch)
    slope = (W / 2 + EAVE) / cs
    nr = max(3, int(round((L + 0.6) / 0.6)) + 1)
    for sg in (-1, 1):
        E = np.array([0.0, sg * (W / 2 + EAVE), zw])
        eu = np.array([0.0, -sg * cs, sn])
        en = np.array([0.0, sg * sn, cs])
        rr = 0.03
        for x in np.linspace(-L / 2 - 0.25, L / 2 + 0.25, nr):  # bamboo rafters, under the laths
            p0 = E + (x, 0, 0) - en * (rr + 0.03)
            p1 = p0 + eu * (slope + 0.12)
            m.add(sw.BAMBOO, *_bamboo(p0, p1, rr, 10, 0.4, seed=int(50 * x) + sg), piece="rafters")
            _lash(m, E + eu * (slope - 0.05) + (x, 0, 0) - en * (rr + 0.03), eu, rr, 2, 0.006, n=10)
        for k in range(int(slope / 0.3)):  # split-bamboo laths the atap is tied to
            q = E + eu * (0.1 + k * 0.3) - en * 0.012
            m.add(sw.BAMBOO, *_box_along(q - (L / 2 + 0.33, 0, 0), q + (L / 2 + 0.33, 0, 0), 0.035, 0.012, 0.003),
                  piece="laths")
        es = -sg * ds.X
        _thatch(m, E, es, eu, en, L / 2 + 0.35, slope, seed=7 + sg)
    # the ridge cap: atap bent over the ridge, pinned with crossed sticks
    xs_c = np.linspace(-L / 2 - 0.36, L / 2 + 0.36, 24)
    yc = np.linspace(-0.32, 0.32, 9)
    Pc = np.array([[(x, y, ridge + 0.075 - abs(y) * tn + 0.03 * (1 - min(1, abs(y) / 0.08)) ** 2) for y in yc]
                   for x in xs_c])
    m.add(sw.ATAP, *_sheet(Pc, 0.05), piece="ridge")
    for x in np.linspace(-L / 2 - 0.2, L / 2 + 0.2, max(3, int(L / 0.6))):
        for sg in (-1, 1):
            p0 = np.array([x, -sg * 0.05, ridge + 0.05])
            m.add(sw.BAMBOO, *_rod(p0, p0 + (0, sg * 0.32, 0.32 * 0.9), 0.008, 0.008, 6), piece="ridge pins")
    # the gables: split bamboo screens between the wall top and the roof, a smoke gap at the top
    for sg in (-1, 1):
        x0 = sg * (L / 2 - 0.04)
        tri = Polygon([(-W / 2, zw), (W / 2, zw), (0.0, ridge - 0.35)])
        slats = []
        for k in range(int(W / 0.09)):
            y = -W / 2 + 0.05 + k * 0.09
            slats.append(box(y - 0.035, zw, y + 0.035, ridge))
        screen = shapely.unary_union(slats).intersection(tri)
        lo, hi = sorted((x0 + sg * 0.05, x0 + sg * 0.07))
        for poly in _polygons(_clean(screen, 1e-4), 1e-6):
            m.add(sw.BAMBOO, *ds.side_profile(poly, lo, hi), piece="gables")
    # ------------------------------------------------ the hearth, a smoking rack and a water gourd inside
    hx, hy = -L / 2 + 0.75, W / 2 - 0.75
    for k in range(4):
        t = k * math.pi / 2
        d = np.array([math.cos(t), math.sin(t), 0])
        e = np.cross(ds.Z, d)
        c = np.array([hx, hy, zf + 0.05]) + d * 0.42
        m.add(sw.BELIAN, *_box_along(c - e * 0.47, c + e * 0.47, 0.08, 0.1, 0.01), piece="hearth")
    m.add(ASH, *ds.block(hx - 0.38, hy - 0.38, zf, hx + 0.38, hy + 0.38, zf + 0.08), piece="ash")
    for k in range(3):
        t = k * 2 * math.pi / 3 + 0.3
        m.add(sw.GRANITE, *ds._ellipsoid(hx + 0.13 * math.cos(t), hy + 0.13 * math.sin(t), zf + 0.13, 0.07, 0.06,
                                         0.07, 10, 6), piece="hearth stones")
    m.add(sw.CAST_IRON, *_moved_xyz(sw.lathe([(0, 0), (0.08, 0.0), (0.14, 0.08), (0.13, 0.16), (0.12, 0.17),
                                              (0.12, 0.15), (0, 0.15)], 20), (hx, hy, zf + 0.18)), piece="pot")
    zr = zf + 1.2
    for sg in (-1, 1):  # the rack: two bearers hung from the plates, slats across
        m.add(sw.BAMBOO, *_bamboo((hx + sg * 0.4, hy - 0.45, zr), (hx + sg * 0.4, W / 2 - 0.02, zr), 0.022, 10, 0.3,
                                  seed=40 + sg), piece="smoking rack")
        m.add(sw.RATTAN, *_rod((hx + sg * 0.4, hy - 0.42, zr), (hx + sg * 0.4, hy - 0.42, rail_z - 0.3), 0.005,
                               0.005, 6), piece="rack hangers")
    for k in range(9):
        y = hy - 0.42 + k * 0.1
        m.add(sw.BAMBOO, *_box_along((hx - 0.46, y, zr + 0.03), (hx + 0.46, y, zr + 0.03), 0.05, 0.015, 0.003),
              piece="smoking rack")
    m.add(sw.BAMBOO, *_moved_xyz(sw.lathe([(0, 0), (0.1, 0.0), (0.13, 0.12), (0.07, 0.25), (0.04, 0.3),
                                           (0.045, 0.36), (0, 0.36)], 18), (L / 2 - 0.4, W / 2 - 0.35, zf)),
          piece="water gourd")
    # ------------------------------------------------ the front platform and the notched ladder
    zl = zf  # the ladder's top: the floor (or the platform) top
    yl = -W / 2
    if plat:
        zp = zf - 0.115
        yb = yfp + 0.12
        m.add(sw.BELIAN, *_round((-L / 2 + 0.05, yb, S - 0.1 + 0.05), (L / 2 - 0.05, yb, S - 0.1 + 0.05),
                                 [(0.0, 0.05), (L - 0.1, 0.05)], 12), piece="platform bearer")
        for x in xs:
            m.add(sw.BAMBOO, *_bamboo((x, yfp + 0.02, S + 0.04), (x, -W / 2 + 0.02, S + 0.04), 0.035,
                                      12, 0.4, seed=int(10 * x) + 99), piece="platform")
        n_sp = max(2, int(round(L / 0.08)))
        for k in range(n_sp):
            x = -L / 2 + 0.04 + k * (L - 0.08) / (n_sp - 1)
            m.add(sw.BAMBOO, *_box_along((x, yfp, zp - 0.015), (x, -W / 2 - 0.01, zp - 0.015), 0.065, 0.03, 0.006),
                  piece="platform")
        zl, yl = zp, yfp
    rise = zl
    notches = ladder_notches(S)
    foot = np.array([0.0, yl - 0.42 * rise, 0.0])
    head = np.array([0.0, yl + 0.06, zl + 0.15])
    m.add(sw.BELIAN, *_notched_log(foot, head, 0.2, 0.17, notches, zl), piece="ladder")
    m.add(sw.BELIAN, *_moved_xyz(sw.lathe([(0, 0), (0.06, 0), (0.08, 0.05), (0.05, 0.1), (0.07, 0.15), (0, 0.2)],
                                          16), head - (0, 0.03, 0.01)), piece="ladder top")
    hr0 = np.array([0.32, yl - 0.42 * rise + 0.05, 0.0])
    hr1 = np.array([0.32, yl + 0.02, zl + 0.9])
    m.add(sw.BAMBOO, *_bamboo(hr0, hr1, 0.025, 10, 0.4, seed=5), piece="handrail")
    _lash(m, hr0 + (hr1 - hr0) * 0.98, hr1 - hr0, 0.025, 3, 0.006)


def _notched_log(foot, head, d, w, notches, z_top):
    """(V, F): a notched-log ladder (tangga): a round log from *foot* to *head* (in a plane x = const), *d* thick
    up and down and *w* across, tapering a little, with a step notch adzed into its top for each rung (a sloping
    cut in, a level tread, a short riser); one piece."""
    foot, head = np.asarray(foot, float), np.asarray(head, float)
    ax = (head - foot) / np.linalg.norm(head - foot)
    Lg = float(np.linalg.norm(head - foot))
    nrm = np.cross(ds.X, ax)  # square to the log, towards its upper (step) side
    if nrm[2] < 0:
        nrm = -nrm
    r = d / 2
    cuts = []
    for i in range(1, notches + 1):
        tz = z_top * i / (notches + 0.4)
        t = (tz - foot[2]) / ax[2] if abs(ax[2]) > 1e-9 else Lg * i / (notches + 1)
        cuts.append(min(max(t, 0.12), Lg - 0.1))

    def cut(t):
        """How far up from the log's axis the wood is left at *t* (r where there is no notch)."""
        o = r
        for tc in cuts:
            o = min(o, float(np.interp(t, (tc - 0.09, tc - 0.02, tc + 0.025, tc + 0.03),
                                       (r, r - 0.075, r - 0.075, r), left=r, right=r)))
        return o

    ts = set(np.linspace(0.0, Lg, int(Lg / 0.12) + 2))
    for tc in cuts:
        ts.update(tc + dt for dt in (-0.09, -0.065, -0.04, -0.02, 0.0, 0.025, 0.03))
    ts = sorted(t for t in ts if 0.0 <= t <= Lg)
    a = np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
    rng = np.random.default_rng(7)
    rough = 1.0 + 0.025 * rng.standard_normal(len(a))  # adze facets round the log
    rings = []
    for t in ts:
        k = (1.0 - 0.12 * t / Lg) * rough
        across, up = 0.5 * w * k * np.cos(a), r * k * np.sin(a)
        up = np.minimum(up, cut(t) * (1.0 - 0.12 * t / Lg))
        rings.append(foot + ax * t + across[:, None] * ds.X + up[:, None] * nrm)
    return _rings_solid(rings, foot - ax * 0.01, head + ax * 0.01)


# =========================================================================== the pieces
DESIGNS = (
    ds.Design("iban_kenyalang_pole", KIND, "Kenyalang festival pole", "ground",
              "A Gawai Kenyalang pole: a tall pole beside the tanju with the carved, painted kenyalang (rhinoceros "
              "hornbill) on top, its offering platform, ornaments and a lashed timber stand.",
              (_P("height", "Pole height", 8.0, 3.0, 14.0, 0.5),
               _P("bird", "Bird length", 1.5, 0.8, 2.5, 0.1),
               _P("poles", "Poles", 1, 1, 5, 1, "", 0),
               _P("platform", "Offering platform (0 off, 1 on)", 1, 0, 1, 1, "", 0))),
    ds.Design("iban_engkeramba_guardian_post", KIND, "Engkeramba guardian post", "ground",
              "An engkeramba: a belian guardian post carved with a stylised figure, set by the entrance ladder to "
              "ward off evil spirits.",
              (_P("height", "Height", 1.8, 1.0, 3.0, 0.05),
               _P("thick", "Post thickness", 0.25, 0.15, 0.4, 0.01),
               _P("figure", "Figure share", 0.5, 0.3, 0.8, 0.05, "", 2),
               _P("style", "Style (1 blocky, 2 rounded)", 1, 1, 2, 1, "", 0))),
    ds.Design("iban_pua_motif_relief_panel", KIND, "Pua motif relief panel", "facade",
              "A pua kumbu motif panel: a board carved in shallow relief and painted with repeating, mirrored Iban "
              "motifs (vine scrolls, crocodiles, hornbills, diamonds or stepped warp bands) for bilik fronts, gables "
              "and feature walls.",
              (_P("width", "Length", 2.4, 0.5, 6.0, 0.1),
               _P("height", "Height", 0.6, 0.3, 8.0, 0.05),
               _P("relief", "Relief depth", 0.02, 0.0, 0.08, 0.005, "m", 3),
               _P("motif", "Motif (1 vine, 2 crocodile, 3 hornbill, 4 diamond, 5 bands)", 1, 1, 5, 1, "", 0),
               _P("repeats", "Repeats or bands", 3, 1, 12, 1, "", 0),
               _P("border", "Tumpal border (0 off, 1 on)", 0, 0, 1, 1, "", 0))),
    ds.Design("iban_pandong_altar", KIND, "Pandong bamboo festival altar", "ground",
              "A pandong: the Gawai offering altar of tied bamboo poles with split, frayed tops, hung with pua kumbu "
              "cloths and woven ornaments, its offerings on a tray inside.",
              (_P("height", "Height", 2.6, 1.8, 3.5, 0.05),
               _P("width", "Width", 1.2, 0.8, 2.0, 0.05),
               _P("poles", "Poles", 4, 4, 8, 1, "", 0),
               _P("cloth", "Draped cloth (0 off, 1 on)", 1, 0, 1, 1, "", 0))),
    ds.Design("iban_langkau_farm_hut", KIND, "Langkau rice-farm hut", "ground",
              "A langkau: the small Iban hill-padi farm hut on round stilts, with a split-bamboo floor, bark walls, a "
              "steep atap roof, a hearth inside, an open front platform and a notched-log ladder.",
              (_P("length", "Length", 4.0, 2.5, 6.0, 0.1),
               _P("width", "Width", 3.5, 2.5, 5.0, 0.1),
               _P("stilts", "Stilt height", 1.5, 0.5, 2.5, 0.1),
               _P("pitch", "Roof pitch", 45, 35, 60, 1, "°", 0),
               _P("platform", "Front platform depth", 1.2, 0.0, 2.0, 0.1))),
    ds.Design("iban_bark_wall", KIND, "Tree bark wall sheets", "facade",
              "Kulit kayu walling: large curled sheets of tree bark, overlapping, held flat by split-pole battens "
              "tied with rattan, as on older Iban bilik and ruai walls.",
              (_P("width", "Width", 4.0, 1.0, 10.0, 0.1),
               _P("height", "Height", 2.4, 1.0, 4.0, 0.1),
               _P("sheet", "Sheet width", 0.8, 0.4, 1.2, 0.05),
               _P("batten", "Batten spacing", 0.5, 0.3, 1.0, 0.05))),
    ds.Design("iban_bilik_door", KIND, "Bilik door with high sill", "wall",
              "A bilik door (pintu bilik): a plank door over a raised belian threshold, with a carved pua motif "
              "panel, a sliding latch bar inside and a pierced vent panel above.",
              (_P("width", "Width", 0.8, 0.6, 1.0, 0.05),
               _P("height", "Height", 2.2, 1.6, 2.6, 0.05),
               _P("threshold", "Threshold height", 0.2, 0.0, 0.35, 0.01),
               _P("depth", "Push in", 0.15, 0.05, 0.3, 0.01),
               _P("motif", "Motif (0 none, 1 vine, 2 crocodile, 3 hornbill, 4 diamond)", 1, 0, 4, 1, "", 0))),
    ds.Design("iban_drying_rack", KIND, "Bamboo pole drying rack", "ground",
              "A tanju drying rack: crossed bamboo legs in a row carrying long bamboo poles lashed with rattan, for "
              "drying padi mats, cloth and pepper.",
              (_P("length", "Length", 6.0, 2.0, 20.0, 0.5),
               _P("height", "Height", 1.6, 1.0, 2.5, 0.05),
               _P("rails", "Rails", 2, 1, 4, 1, "", 0),
               _P("spacing", "Upright spacing", 1.8, 1.0, 3.0, 0.1))),
    ds.Design("iban_lesung_mortar", KIND, "Rice mortar and pestles", "ground",
              "A lesung: a waisted single-log rice mortar with its bowl hollowed in the top, long alu pestles "
              "leaning on it and a winnowing tray beside it.",
              (_P("height", "Height", 0.6, 0.4, 0.9, 0.05),
               _P("diameter", "Diameter", 0.5, 0.3, 0.7, 0.05),
               _P("pestles", "Pestles", 2, 0, 3, 1, "", 0),
               _P("length", "Pestle length", 1.8, 1.2, 2.2, 0.1))),
    ds.Design("iban_longhouse_roof_frame", KIND, "Longhouse roof frame", "ground",
              "The exposed roof frame of a rumah panjai seen from the ruai: post rows (the tiang pemun line), tie "
              "beams, wall plates, purlins on struts, a ridge beam and round-pole rafters (kasau), bay after bay.",
              (_P("length", "Length", 20.0, 4.0, 200.0, 1.0),
               _P("span", "Span", 12.0, 6.0, 24.0, 0.5),
               _P("pitch", "Pitch", 35, 25, 50, 1, "°", 0),
               _P("bay", "Bay length", 5.0, 3.0, 8.0, 0.1),
               _P("rafter", "Rafter spacing", 0.6, 0.4, 1.0, 0.05))),
)
BUILDERS: dict = {
    "iban_kenyalang_pole": _kenyalang_pole, "iban_engkeramba_guardian_post": _engkeramba,
    "iban_pua_motif_relief_panel": _pua_panel, "iban_pandong_altar": _pandong, "iban_langkau_farm_hut": _langkau,
    "iban_bark_wall": _bark_wall, "iban_bilik_door": _bilik_door, "iban_drying_rack": _drying_rack,
    "iban_lesung_mortar": _lesung, "iban_longhouse_roof_frame": _roof_frame,
}

# the bilik door is placed like a window (centred on the click): designs.opening_place rounds a DOORLIKE piece of
# another kind down onto the wall's bottom edge, where it no longer fits, so it is not registered as DOORLIKE
sw.register(DESIGNS, BUILDERS, words=WORDS)
