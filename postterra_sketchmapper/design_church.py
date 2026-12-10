"""Church ornaments copied from the user's drawing sheet (12-09): a budded cross on its plinth (or high on a shaft),
a cross finial for a roof top, a crocketed pinnacle with a cross on top, a fleur-de-lis cresting, a wheel rose
window, a trefoil window in a toothed ring and a double flying buttress. They make the Designs panel's Church kind,
which also shows the Gothic pieces of design_gothic.py (designs.ALSO).

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front, z up, from the design's bottom middle. Imported at the end of design_gothic.py, once the Gothic pieces are in
(so the library comes out the same whichever module is imported first); adds its designs and builders to
designs.DESIGNS, BY_KEY, BUILDERS, ROUND (round openings) and ALSO."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from . import design_gothic as dg
from . import designs as ds
from .solid import _polygons

_P = ds.Param
KIND = "Church"
TOL = 2e-4  # m: outlines are simplified this much before they get depth (no slivers between near points)


def _put(m, colour, geom, y0: float, y1: float, piece: str | None = None, turn: float = 0.0, at=(0.0, 0.0, 0.0)):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1, then turned
    *turn* about the upright and moved to *at*."""
    geom = shapely.make_valid(geom.simplify(TOL)).buffer(0)
    for poly in _polygons(geom, 1e-7):
        VF = ds.front_profile(poly, y0, y1)
        if turn:
            VF = ds._turned(VF, turn)
        m.add(colour, *ds._moved(VF, *at), piece=piece)


def _ring(cx: float, cz: float, r_out: float, r_in: float, n: int = 48):
    return ds.circle(cx, cz, r_out, n).difference(ds.circle(cx, cz, r_in, n))


def _square_frustum(half0: float, half1: float, z0: float, z1: float):
    """(V, F): a square block, *half0* wide (half) at z0 tapering to *half1* at z1, sides facing x and y."""
    return ds._turned(ds.frustum(half0 * math.sqrt(2), half1 * math.sqrt(2), z0, z1, 4), math.pi / 4)


# =========================================================================== the budded cross
def cross_shapes(H: float) -> dict:
    """The parts of a budded cross *H* tall in its own (x, z), its stem's foot at (0, 0): "arms" (the stem and the
    cross bar), "buds" (three round buds at the top and each side end), "rims" (their raised rims), "ring" (the
    ring round the crossing and a roundel in each corner), "ribs" (raised ribs along the arms)."""
    a, zc, rb = 0.12 * H, 0.60 * H, 0.065 * H  # the arms' width, the crossing's height, a bud's radius
    L = 0.40 * H - 1.95 * rb  # the crossing to the knot where an end's three buds meet
    arms = box(-a / 2, 0.0, a / 2, zc + L).union(box(-L, zc - a / 2, L, zc + a / 2))
    buds, rims = [], []
    for kx, kz, dx, dz in ((0.0, zc + L, 0.0, 1.0), (L, zc, 1.0, 0.0), (-L, zc, -1.0, 0.0)):
        px, pz = -dz, dx  # across the arm
        for ox, oz in ((dx, dz), (px, pz), (-px, -pz)):
            cx, cz = kx + 0.95 * rb * ox, kz + 0.95 * rb * oz
            buds.append(ds.circle(cx, cz, rb, 28))
            rims.append(_ring(cx, cz, 0.9 * rb, 0.58 * rb, 28))
    R, w = 0.19 * H, 0.04 * H  # the ring's middle and width
    inner = R - w / 2
    c = (inner + a / 2) / (1 + math.sqrt(0.5))  # a roundel touches the ring and the two arms of its corner
    rho = 1.08 * (inner - c)  # a little over, so it joins them
    ring = [_ring(0.0, zc, R + w / 2, inner, 64)]
    for k in range(4):
        t = math.pi / 4 + k * math.pi / 2
        ring.append(_ring(c * math.cos(t), zc + c * math.sin(t), rho, 0.55 * rho, 28))
    ribs = box(-0.14 * a, 0.1 * H, 0.14 * a, zc + L - rb).union(box(-L + rb, zc - 0.14 * a, L - rb, zc + 0.14 * a))
    return {"arms": arms, "buds": shapely.unary_union(buds), "rims": shapely.unary_union(rims),
            "ring": shapely.unary_union(ring).difference(arms), "ribs": ribs}


def _cross(m, H: float, t: float, at=(0.0, 0.0, 0.0), turn: float = 0.0, colour=ds.STONE, tag: str = ""):
    """A budded cross *H* tall and *t* thick standing at *at*, in the x-z plane turned *turn* about the upright."""
    s = cross_shapes(H)
    e = 0.18 * t  # how far the ribs and the buds' rims stand out of the arms
    _put(m, colour, s["arms"], -t / 2, t / 2, "cross" + tag, turn, at)
    _put(m, colour, s["buds"], -t / 2, t / 2, "buds" + tag, turn, at)
    _put(m, colour, s["rims"], -t / 2 - e, t / 2 + e, "buds" + tag, turn, at)
    _put(m, colour, s["ring"], -0.35 * t, 0.35 * t, "ring" + tag, turn, at)
    _put(m, colour, s["ribs"], -t / 2 - e, t / 2 + e, "ribs" + tag, turn, at)


def _cross_budded(m, v):
    """A budded cross on a stepped stone plinth (the sheet's 3D cross), or high on a shaft with collars (its
    drawing) when *shaft* is given."""
    H, t, shaft = v["height"], v["thick"], v["shaft"]
    P = 0.34 * H  # the plinth's top
    m.add(ds.STONE, *ds.block(-0.3 * H, -0.3 * H, 0.0, 0.3 * H, 0.3 * H, 0.05 * H), piece="plinth")
    m.add(ds.STONE, *_square_frustum(0.28 * H, 0.14 * H, 0.05 * H, 0.16 * H), piece="plinth")
    m.add(ds.STONE, *ds.block(-0.13 * H, -0.13 * H, 0.16 * H, 0.13 * H, 0.13 * H, P - 0.03 * H), piece="plinth")
    m.add(ds.STONE, *ds.block(-0.15 * H, -0.15 * H, P - 0.03 * H, 0.15 * H, 0.15 * H, P), piece="plinth")
    top = P
    if shaft > 0.01:
        sa, ca, ch = 0.07 * H, 0.1 * H, min(0.04 * H, shaft / 6)  # the shaft's half width, a collar's, its height
        m.add(ds.STONE, *ds.block(-sa, -sa, P, sa, sa, P + shaft), piece="shaft")
        for z in (P + 0.3 * shaft, P + shaft - ch):
            m.add(ds.STONE, *ds.block(-ca, -ca, z, ca, ca, z + ch), piece="collars")
        top = P + shaft
    _cross(m, H, t, at=(0.0, 0.0, top - 0.02 * H))


# =========================================================================== crockets and leaves
def crocket_shape(k: float) -> Polygon:
    """A crocket (a curled leaf) about *k* across, drawn in (s, t): s out from the edge it grows on, t up. Its stem
    starts a little inside the edge so it is joined to it."""
    a = np.radians(np.linspace(-110.0, 200.0, 18))
    curl = np.column_stack([0.5 * k + 0.22 * k * np.cos(a), 0.45 * k + 0.22 * k * np.sin(a)])
    line = LineString(np.vstack([[[-0.06 * k, -0.04 * k], [0.2 * k, 0.1 * k]], curl]))
    end = Point(curl[-1]).buffer(0.1 * k, 12)
    return line.buffer(0.07 * k, 8).union(end)


def _leaf(m, shape: Polygon, point, out_dir, thick: float, colour=ds.STONE, piece: str = "crockets"):
    """*shape* (drawn in (s, t): s along *out_dir*, t up) made *thick* across and stood with its (0, 0) at *point*."""
    es = np.array([out_dir[0], out_dir[1], 0.0], float)
    es /= np.linalg.norm(es)
    x0, z0, x1, z1 = shape.bounds
    shape = shapely.make_valid(shape.simplify(0.01 * max(x1 - x0, z1 - z0))).buffer(0)
    for poly in _polygons(shape, 1e-8):
        V, F = ds.extrude(poly, es, ds.Z, -thick / 2, thick / 2)
        m.add(colour, V + np.asarray(point, float), F, piece=piece)


# =========================================================================== the crocketed pinnacle
def drum_profile(R: float, H: float) -> list:
    """(z, r) up the round drum of a crocketed pinnacle *H* tall, *R* in radius: a base course, the drum, a big
    rounded moulding on top and the ledge the needle stands on."""
    out = [(0.0, 1.1 * R), (0.03 * H, 1.1 * R), (0.03 * H, R), (0.15 * H, R)]
    for t in np.radians(np.linspace(-60.0, 90.0, 7)):  # the rounded moulding (half a torus)
        out.append((0.175 * H + 0.025 * H * math.sin(t), R + 0.16 * R * math.cos(t)))
    return out + [(0.2 * H, 0.85 * R), (0.21 * H, 0.85 * R)]


def _pinnacle_crocketed_at(m, x: float, y: float, z: float, W: float, H: float):
    """A crocketed pinnacle *H* tall standing at (x, y, z): a round moulded drum *W* across, a four-sided needle
    with curled crockets close up its four edges and a budded cross on top (its top at exactly z + H)."""
    R = W / 2
    prof = drum_profile(R, H)
    m.add(ds.STONE, *ds._tube([(x, y, z + zz) for zz, _r in prof], [r for _z, r in prof], 32), piece="drum")
    hc = min(0.17 * H, 1.2 * W)  # the cross
    zb = H - hc
    z0, z1 = prof[-1][0], zb + 0.03 * hc  # the needle's foot and its point (inside the cross's stem)
    rn = 0.62 * R  # the needle's corners from its middle at its foot
    m.add(ds.STONE, *ds._moved(dg._pyramid(rn, z0, z1, 4), x, y, z), piece="needle")
    k = min(0.035 * H, 0.45 * R)  # a crocket's size
    lo, hi = z0 + 0.04 * H, zb - 0.05 * H
    n = min(40, max(3, int((hi - lo) / (1.1 * k)) + 1))
    for i in range(n):
        zz = lo + i * (hi - lo) / max(1, n - 1)
        r = rn * (z1 - zz) / (z1 - z0)
        size = k * (0.8 + 0.2 * r / rn)  # a little smaller up the needle
        for q in range(4):
            d = (math.cos(q * math.pi / 2), math.sin(q * math.pi / 2))
            _leaf(m, crocket_shape(size), (x + r * d[0], y + r * d[1], z + zz), d, 0.35 * size)
    m.add(ds.STONE, *ds._ellipsoid(x, y, z + zb + 0.02 * hc, 0.09 * hc, 0.09 * hc, 0.06 * hc, 10, 6), piece="knot")
    _cross(m, hc, 0.12 * hc, at=(x, y, z + zb))


def _pinnacle_crocketed(m, v):
    _pinnacle_crocketed_at(m, 0.0, 0.0, 0.0, v["width"], v["height"])


# =========================================================================== the cross finial
def _cross_finial(m, v):
    """Two budded crosses crossing on an eight-sided shaft, curled leaves at its foot, on a little square base
    (the sheet's 3D finial)."""
    H, t = v["height"], v["thick"]
    hc = 0.55 * H
    zs = H - hc  # where the crosses stand
    b = 0.16 * H
    m.add(ds.STONE, *ds.block(-b, -b, 0.0, b, b, 0.06 * H), piece="base")
    r = 0.075 * H / math.cos(math.pi / 8)
    m.add(ds.STONE, *ds._turned(ds.frustum(1.05 * r, 0.9 * r, 0.06 * H, zs + 0.02 * H, 8), math.pi / 8),
          piece="shaft")
    m.add(ds.STONE, *ds._turned(ds.frustum(1.4 * r, 1.2 * r, zs - 0.05 * H, zs, 8), math.pi / 8), piece="collar")
    leaf = affinity.rotate(fleur_shape(0.22 * H), -62.0, origin=(0.0, 0.0))  # a fleur-de-lis splayed out and up
    for q in range(4):
        d = (math.cos(math.pi / 4 + q * math.pi / 2), math.sin(math.pi / 4 + q * math.pi / 2))
        _leaf(m, leaf, (0.8 * r * d[0], 0.8 * r * d[1], 0.06 * H), d, 0.05 * H, piece="leaves")
    a = 0.12 * hc
    t2 = t if abs(a - t) > 1e-4 else t + 1e-3  # the second cross's sides never on the first's
    _cross(m, hc, t, at=(0.0, 0.0, zs))
    _cross(m, hc, t2, at=(0.0, 0.0, zs), turn=math.pi / 2, tag=" across")


# =========================================================================== the fleur-de-lis cresting
def _smooth(pts, rounds: int = 3) -> np.ndarray:
    """A polyline's corners cut off *rounds* times (Chaikin), its ends kept: a smooth curve through its middle."""
    p = np.asarray(pts, float)
    for _ in range(rounds):
        q = np.empty((2 * len(p) - 2, 2))
        q[0::2] = 0.75 * p[:-1] + 0.25 * p[1:]
        q[1::2] = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q, p[-1:]])
    return p


def fleur_shape(hf: float, q: int = 8) -> Polygon:
    """A fleur-de-lis *hf* tall in (x, z), its foot at (0, 0): a pointed middle petal, two side petals curling out
    and down, a band across and a short stem under it."""
    t = np.linspace(0.0, 1.0, 17)
    z = 0.30 * hf + t * 0.70 * hf
    half = 0.13 * hf * np.sin(np.pi * t) ** 0.7 * (1 - 0.35 * t)
    middle = Polygon(np.vstack([np.column_stack([half, z]), np.column_stack([-half[::-1], z[::-1]])]))
    parts = [middle, box(-0.17 * hf, 0.33 * hf, 0.17 * hf, 0.41 * hf),
             Polygon([(-0.06 * hf, 0.0), (0.06 * hf, 0.0), (0.035 * hf, 0.34 * hf), (-0.035 * hf, 0.34 * hf)])]
    side = np.array([(0.04, 0.40), (0.12, 0.56), (0.22, 0.65), (0.31, 0.65), (0.37, 0.57), (0.37, 0.46),
                     (0.32, 0.38)]) * hf
    low = np.array([(0.03, 0.33), (0.10, 0.28), (0.15, 0.20), (0.13, 0.12)]) * hf
    for sx in (1.0, -1.0):
        for pts, w, ball in ((side, 0.045, 0.055), (low, 0.03, 0.04)):
            p = _smooth(pts * (sx, 1.0))
            parts.append(LineString(p).buffer(w * hf, q))
            parts.append(Point(p[-1]).buffer(ball * hf, q + 2))
    return shapely.unary_union(parts)


def cresting_shape(w: float, h: float):
    """A cresting *w* long and *h* tall in (x, z) from its bottom middle: a stone rail with fleurs-de-lis along it
    and a scroll between each two (a U curling out at both ends, its foot on the rail)."""
    r0 = 0.14 * h  # the rail
    hf = h - r0
    n = max(1, int(round(w / (0.75 * h))))
    u = w / n
    fh = min(hf, 1.6 * u)  # a fleur's height
    q = 6  # quarter-circle segments of the buffers
    parts = [box(-w / 2, 0.0, w / 2, r0)]
    fleur = fleur_shape(fh, q)
    rho = max(0.06 * fh, min(0.36 * u - 0.1 * fh, 0.3 * fh))  # a scroll's radius
    a = np.radians(np.linspace(165.0, 375.0, 15))  # down round the bottom and up: a U, its ends curling out
    for i in range(n + 1):
        x = -w / 2 + i * u
        if i < n:
            parts.append(affinity.translate(fleur, x + u / 2, r0 - 0.005 * h))
        cx, cz = x, r0 + rho - 0.02 * fh
        arc = np.column_stack([cx + rho * np.cos(a), cz + rho * np.sin(a)])
        parts.append(LineString(arc).buffer(0.035 * fh, q))
        parts.extend(Point(p).buffer(0.05 * fh, q) for p in (arc[0], arc[-1]))
    geom = shapely.unary_union(parts).intersection(box(-w / 2, 0.0, w / 2, 2 * h))
    return geom.simplify(0.004 * fh)


def _cresting_fleur(m, v):
    w, h = v["width"], v["height"]
    tk = min(0.08, max(0.02, 0.1 * h))
    _put(m, ds.STONE, cresting_shape(w, h), -tk, 0.0, "cresting")


# =========================================================================== round church windows
def _round(R: float, cx: float, cz: float, n: int = 48):
    return ds.circle(cx, cz, R, n)


def wheel_rose_tracery(R: float, lights: int, b: float) -> shapely.Geometry:
    """The stone tracery of a wheel rose window inside a circle *R* in radius (centred at (0, 0)), its bars *b*
    wide: *lights* round lobes standing on a thick hub ring and crossing each other (interlaced), a spoke up the
    middle of each lobe, a bar out to the rim between each two, and inside the hub a ring and a cross."""
    N = max(6, int(round(lights)))
    rh, wh = 0.5 * R, max(1.5 * b, 0.07 * R)  # the hub ring's outside and its width
    rho = R - rh  # a lobe's radius: its crown touches the rim
    parts = [_round(rh, 0.0, 0.0, 64).difference(_round(rh - wh, 0.0, 0.0, 64))]
    outside = _round(R + b, 0.0, 0.0, 96).difference(_round(rh - b / 2, 0.0, 0.0, 64))
    for j in range(N):
        t = math.pi / 2 + j * 2 * math.pi / N
        c, s = math.cos(t), math.sin(t)
        lobe = _round(rho + b / 2, rh * c, rh * s, 48).difference(_round(rho - b / 2, rh * c, rh * s, 48))
        parts.append(lobe.intersection(outside))
        parts.append(LineString([(rh * c, rh * s), ((R + b) * c, (R + b) * s)]).buffer(b / 2, cap_style=2))
        t2 = t + math.pi / N  # between two lobes: from where they cross out to the rim
        half = 2 * rh * math.sin(math.pi / N) / 2  # half the distance between their middles
        cross_r = rh * math.cos(math.pi / N) + math.sqrt(max(0.0, rho * rho - half * half))
        if cross_r < R:
            parts.append(LineString([(cross_r * math.cos(t2), cross_r * math.sin(t2)),
                                     ((R + b) * math.cos(t2), (R + b) * math.sin(t2))]).buffer(b / 2, cap_style=2))
    ri = 0.6 * (rh - wh)  # the inner ring, and the cross through everything inside the hub
    parts.append(_round(ri + b / 2, 0.0, 0.0, 48).difference(_round(ri - b / 2, 0.0, 0.0, 48)))
    inside = rh - wh / 2
    parts += [box(-b / 2, -inside, b / 2, inside), box(-inside, -b / 2, inside, b / 2)]
    return shapely.unary_union(parts).intersection(_round(R, 0.0, 0.0, 96))


def _window_rose_wheel(m, v):
    w, h, d = v["width"], v["height"], v["depth"]
    D = min(w, h)
    f, b = max(0.08, D / 30), max(0.035, D / 40)
    outer = Polygon(ds.opening_outline("window_rose_foiled", w, h))
    inner = outer.buffer(-f, join_style=2)
    tracery = affinity.translate(affinity.scale(wheel_rose_tracery(D / 2 - f, v["lights"], b), w / D, h / D,
                                                origin=(0.0, 0.0)), 0.0, h / 2)
    _put(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), "frame")
    bead = outer.buffer(-0.3 * f, join_style=2).difference(outer.buffer(-0.7 * f, join_style=2))
    _put(m, ds.STONE, bead, 0.0, 0.02, "frame")  # the frame's second ring stands out
    _put(m, ds.STONE, tracery.intersection(inner), 0.02, d * 0.5, "tracery")
    _put(m, ds.STAINED_GLASS, inner, d * 0.5, d * 0.5 + 0.01, "glass")


def trefoil_shape(R: float) -> Polygon:
    """A trefoil light inside a circle *R* in radius (centred at (0, 0)): three overlapping round lobes, one up and
    two down, their cusps pointing in (one points up from the bottom)."""
    dl, rl = 0.40 * R, 0.56 * R
    lobes = [Point(dl * math.cos(t), dl * math.sin(t)).buffer(rl, 32) for t in np.radians((90.0, 210.0, 330.0))]
    return shapely.unary_union(lobes)


def _window_trefoil(m, v):
    """A round window with a trefoil light in a stone plate, a bead round the light and a thin ring inside the
    frame, in a frame with teeth (dentils) all round its front."""
    w, h, d = v["width"], v["height"], v["depth"]
    D = min(w, h)
    f, b = max(0.08, D / 12), max(0.035, D / 32)
    sx, sy = w / D, h / D

    def placed(g):
        return affinity.translate(affinity.scale(g, sx, sy, origin=(0.0, 0.0)), 0.0, h / 2)

    outer = Polygon(ds.opening_outline("window_trefoil", w, h))
    inner = outer.buffer(-f, join_style=2)
    _put(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), "frame")
    n = max(16, int(round(math.pi * D / (0.045 * max(D, 1.0)))))  # about 4.5 cm a tooth at 1 m across
    r0, r1 = D / 2 - 0.85 * f, D / 2 - 0.12 * f
    teeth = []
    for k in range(n):
        a = np.linspace(2 * math.pi * k / n, 2 * math.pi * (k + 0.55) / n, 4)
        teeth.append(Polygon(np.vstack([np.column_stack([r1 * np.cos(a), r1 * np.sin(a)]),
                                        np.column_stack([r0 * np.cos(a[::-1]), r0 * np.sin(a[::-1])])])))
    _put(m, ds.STONE, placed(shapely.unary_union(teeth)), 0.0, 0.02, "dentils")
    Ri = D / 2 - f  # the plate inside the frame
    ring = placed(_round(Ri - 0.6 * b, 0.0, 0.0, 64).difference(_round(Ri - 1.2 * b, 0.0, 0.0, 64)))
    hole = trefoil_shape(Ri - 1.6 * b)
    bead = placed(hole.buffer(0.7 * b).difference(hole))
    hole = placed(hole)
    _put(m, ds.STONE, inner.difference(hole), 0.02, d * 0.5, "tracery")
    _put(m, ds.STONE, shapely.unary_union([ring, bead]).intersection(inner), 0.0, 0.02, "mouldings")
    _put(m, ds.STAINED_GLASS, inner, d * 0.5, d * 0.5 + 0.01, "glass")


# =========================================================================== the double flying buttress
LOWER = 0.62  # the lower arm meets the wall this share of the upper one's height up


def _flying_buttress_double(m, v):
    """A pier with a crocketed pinnacle (at y 0 to 1.5 x its width) and two arms reaching *reach* on to the wall
    (the model's far end, +y), the upper one meeting it *height* up and the lower one LOWER of that."""
    wp, t = v["pier"], v["width"]
    dp = 1.5 * wp
    arms = [dg.arm_lines(v), dg.arm_lines(dict(v, height=LOWER * v["height"]))]
    for coping, under in arms:
        arm = Polygon(list(coping.coords) + list(under.coords)[::-1])
        for p in _polygons(arm.buffer(0)):
            m.add(ds.STONE, *ds.side_profile(p, -t / 2, t / 2), piece="arms")
    top = arms[0][0].coords[-1][1] + 0.4
    m.add(ds.STONE, *ds.block(-wp / 2 - 0.1, -0.1, 0.0, wp / 2 + 0.1, dp + 0.1, 0.6), piece="plinth")
    m.add(ds.STONE, *ds.block(-wp / 2, 0.0, 0.6, wp / 2, dp, top), piece="pier")
    W = 0.8 * wp
    _pinnacle_crocketed_at(m, 0.0, dp / 2, top, W, 4.0 * W)


# =========================================================================== on a roof's ridge
ON_RIDGE = {"cross_budded", "cross_finial"}  # pieces that go on top of a pitched roof


def snap_to_ridge(prj, key: str, hit, end: float = 1.5) -> np.ndarray | None:
    """Where a cross goes when a pitched roof is clicked: up the slope onto the ridge above the click, and onto
    the ridge's end (a gable's apex) when the click is within *end* m of it. A pyramid roof's peak counts as a
    ridge of no length. None for other designs and for walls, flat tops and the ground."""
    if key not in ON_RIDGE or not hit or hit.get("bid") is None:
        return None
    n = np.asarray(hit["normal"], float)
    if not 0.05 < n[2] < 0.98:  # a wall, or a flat top: the usual floor rule
        return None
    b = prj.building(int(hit["bid"]))
    if b is None or (getattr(b, "solid", None) is None and getattr(b, "roof", None) is None):
        return None
    from .roofs import whole

    s = whole(b)  # its walls and its roof piece
    V = np.asarray(s.vertices, float)
    p = np.asarray(hit["pos"], float)
    up = -n[:2] / max(float(np.hypot(*n[:2])), 1e-9)  # up the slope, seen from above
    segs = [(V[a], V[c]) for a, c in s.edges() if abs(V[a][2] - V[c][2]) < 0.01]  # level edges
    segs += [(v, v) for v in V]  # and single points (a pyramid's peak)
    best, best_d = None, math.inf
    for a, c in segs:
        if min(a[2], c[2]) <= p[2] + 0.01:
            continue  # not above the click
        ab = c[:2] - a[:2]
        t = float(np.clip(np.dot(p[:2] - a[:2], ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
        q = a + t * (c - a)
        if float(np.dot(q[:2] - p[:2], up)) <= 0.0:
            continue  # behind the click, down the slope
        d = float(np.hypot(*(q[:2] - p[:2])))
        if d < best_d - 1e-9:
            best, best_d = (a, c, q), d
    if best is None:
        return None
    a, c, q = best
    tip = min((a, c), key=lambda e: float(np.hypot(*(e[:2] - q[:2]))))
    return tip.copy() if float(np.hypot(*(tip[:2] - q[:2]))) <= end else q


# =========================================================================== the catalogue
DESIGNS = (
    ds.Design("cross_budded", KIND, "Budded cross", "ground",
              "Church cross: a stone cross with a ring, round buds at its ends and raised ribs, on a stepped "
              "plinth; give it a shaft to stand it up high, or click a pitched roof and it sits on the ridge",
              (_P("height", "Cross height", 1.5, 0.4, 6.0), _P("thick", "Thickness", 0.15, 0.04, 0.6, step=0.01),
               _P("shaft", "Shaft", 0.0, 0.0, 8.0))),
    ds.Design("cross_finial", KIND, "Cross finial", "ground",
              "Church cross finial: two budded crosses crossing on an eight-sided shaft with curled leaves at its "
              "foot; click a pitched roof and it goes on the ridge (on the gable's apex when you click near it)",
              (_P("height", "Height", 1.6, 0.5, 6.0), _P("thick", "Thickness", 0.1, 0.04, 0.4, step=0.01))),
    ds.Design("pinnacle_crocketed", KIND, "Crocketed pinnacle", "ground",
              "Church pinnacle: a slender needle with curled leaves (crockets) up its edges and a budded cross on "
              "top, on a round moulded drum",
              (_P("width", "Drum width", 1.0, 0.3, 2.5), _P("height", "Height", 3.2, 1.0, 15.0))),
    ds.Design("cresting_fleur", KIND, "Fleur-de-lis cresting", "facade",
              "Church cresting: a row of fleurs-de-lis with scrolls between them on a stone rail; click the top of "
              "a wall and it runs along it",
              (_P("width", "Length", 3.0, 0.5, 20.0), _P("height", "Height", 0.5, 0.2, 1.5, step=0.05))),
    ds.Design("window_rose_foiled", KIND, "Wheel rose window", "wall",
              "Church rose window: round-headed lights round a hub like a wheel's spokes, a cross in the middle "
              "light and stained glass",
              (_P("width", "Width", 2.4, 1.0, 8.0), _P("height", "Height", 2.4, 1.0, 8.0),
               _P("depth", "Push in", 0.3, 0.05, 0.8, step=0.05),
               _P("lights", "Lights", 8, 6, 16, step=1, unit="", decimals=0))),
    ds.Design("window_trefoil", KIND, "Trefoil window", "wall",
              "Church trefoil window: a round window with a three-lobed light, in a stone ring with teeth (dentils)",
              (_P("width", "Width", 1.2, 0.5, 4.0), _P("height", "Height", 1.2, 0.5, 4.0),
               _P("depth", "Push in", 0.25, 0.05, 0.6, step=0.05))),
    ds.Design("flying_buttress_double", KIND, "Double flying buttress", "ground",
              "Church double flying buttress: a pier with a crocketed pinnacle and two half-arches reaching to the "
              "wall, one over the other (turn it to face the wall)",
              (_P("reach", "Reach", 3.5, 2.0, 6.0), _P("height", "Height at the wall", 12.5, 4.0, 25.0, step=0.5),
               _P("width", "Arm width", 0.5, 0.3, 1.0), _P("pier", "Pier width", 0.9, 0.6, 1.4))),
)
BUILDERS = {
    "cross_budded": _cross_budded, "cross_finial": _cross_finial, "pinnacle_crocketed": _pinnacle_crocketed,
    "cresting_fleur": _cresting_fleur, "window_rose_foiled": _window_rose_wheel, "window_trefoil": _window_trefoil,
    "flying_buttress_double": _flying_buttress_double,
}

ds.DESIGNS = ds.DESIGNS + DESIGNS
ds.BY_KEY.update({d.key: d for d in DESIGNS})
ds.BUILDERS.update(BUILDERS)
ds.ROUND.update({"window_rose_foiled", "window_trefoil"})
ds.ALSO[KIND] = tuple(d.key for d in dg.DESIGNS)  # the Church kind shows the Gothic pieces too, after its own

from . import design_sarawak  # noqa: E402,F401  the Sarawak kind and the extra Church pieces (design_sarawak.py)
