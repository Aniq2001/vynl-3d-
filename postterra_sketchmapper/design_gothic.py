"""The Gothic pieces of the design library: pointed (lancet) windows, a rose window, a pointed door, pinnacles, an
octagonal spire, a flying buttress and a spire roof. They sit in the Designs panel's usual tabs (each tip starts
"Gothic") and are built like the rest of designs.py: closed pieces gathered by colour into named parts.

Imported at the end of designs.py; adds its designs and builders to designs.DESIGNS, BY_KEY and BUILDERS (so it
works whichever of the two modules is imported first)."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient

from . import designs as ds
from .solid import _polygons

_P = ds.Param
F = 0.07  # the stone surround of a pointed opening


def _add_all(m, colour, geom, y0: float, y1: float, piece: str | None = None):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1."""
    for poly in _polygons(geom):
        m.add(colour, *ds.front_profile(poly, y0, y1), piece=piece)


# =========================================================================== windows
def _window_lancet(m, v):
    w, h, d = v["width"], v["height"], v["depth"]
    ring, spring, _rise = ds._pointed_ring(w, h, ds.ARCH_RATIO["window_lancet"])
    outer = Polygon(ring)
    inner = outer.buffer(-F, join_style=2)
    _add_all(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), piece="frame")
    mid = d * 0.5
    _add_all(m, ds.STAINED_GLASS, inner, mid, mid + 0.01, piece="glass")
    for k in (1, 2):  # two saddle bars: the lead (iron) bars across the glass, below where the arch springs
        z = F + (spring - F) * k / 3
        if F + 0.03 < z < spring - 0.03:
            m.add(ds.LEAD, *ds.block(-w / 2 + F, mid - 0.012, z - 0.01, w / 2 - F, mid + 0.022, z + 0.01))
    ds._sill(m, w)


def _window_twin_lancet(m, v):
    """Plate tracery: two pointed lights (k 1.25) side by side and a round eye over them, cut through a stone plate
    inside one pointed arch (k 1)."""
    w, h, d = v["width"], v["height"], v["depth"]
    b, k_light = 0.1, 1.25  # the mullion between the lights, the lights' sharpness
    ring, spring, rise = ds._pointed_ring(w, h, ds.ARCH_RATIO["window_twin_lancet"])
    outer = Polygon(ring)
    inner = outer.buffer(-F, join_style=2)
    wi = w - 2 * F
    a = (wi - b) / 2  # each light's width
    tall = spring + min(a * math.sqrt(k_light - 0.25), 0.6 * rise)  # a low, wide window gets blunter lights
    lights = [Polygon(ds._pointed_ring(a, tall, k_light)[0] + (sx * (a + b) / 2, 0.0)) for sx in (-1, 1)]
    K, ac = 1.0, wi / 2  # the eye touches the inner arch and both lights (taken on the centrelines)
    rho = wi * (K - 0.25) / (2 * K + k_light)
    up = math.sqrt((k_light * ac + rho) ** 2 - (k_light * ac) ** 2)
    eye = ds.circle(0.0, spring + up, rho - b / 2, 32)
    holes = shapely.unary_union(lights).intersection(inner)
    if 2 * (rho - b / 2) >= 0.12 and inner.contains(eye.buffer(b / 2)):  # stone at least b/2 round it
        holes = holes.union(eye)
    _add_all(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), piece="frame")
    _add_all(m, ds.STONE, inner.difference(holes), 0.02, d * 0.5, piece="tracery")
    _add_all(m, ds.STAINED_GLASS, holes, d * 0.5, d * 0.5 + 0.01, piece="glass")
    ds._sill(m, w)


def rose_layout(w: float, h: float, lights: int) -> tuple:
    """(roundels, lights): the glass holes of a rose window *w* x *h* in its (x, z), centred at (0, h/2): 2N round
    roundels touching the frame and N pointed lights fanning out from the hub. N is *lights*, lowered (down to 6)
    while a light's head would be under 0.30 m wide. Laid out for a circle, then stretched to an oval."""
    D = min(w, h)
    f, b = max(0.08, D / 30), max(0.05, D / 33)
    R = D / 2 - f
    N = max(6, int(round(lights)))

    def roundel_r(n):
        s = math.sin(math.pi / (2 * n))
        return R * s / (1 + s)

    while N > 6 and 2 * (R - 2 * roundel_r(N)) * math.sin(math.pi / N) - b < 0.30:
        N -= 1
    rho = roundel_r(N)
    roundels = []
    if rho - b / 2 > 0.01:
        for j in range(2 * N):
            t = j * math.pi / N
            roundels.append(ds.circle((R - rho) * math.cos(t), (R - rho) * math.sin(t), rho - b / 2, 20))
    hub = max(0.16 * R, (b + 0.15) / (2 * math.sin(math.pi / N)))
    r1 = R - 2 * rho
    out = []
    if r1 - hub > 0.02:
        sn = math.sin(math.pi / N)
        head = 2 * r1 * sn - b
        if r1 - hub > 0.1:
            ring = ds._pointed_ring(head, r1 - hub, 1.0)[0]
        else:  # a small rose: the hub leaves room only for a pointed tip
            ring = np.array([[-head / 2, 0.0], [head / 2, 0.0], [0.0, r1 - hub]])
        r = hub + ring[:, 1]  # along the light, out from the middle
        u = ring[:, 0] / (head / 2) * np.maximum(0.0, r * sn - b / 2)  # across: tapering with its sector
        for j in range(N):
            t = (j + 0.5) * 2 * math.pi / N
            out.append(Polygon(np.column_stack([r * math.cos(t) - u * math.sin(t), r * math.sin(t) + u * math.cos(t)])))
    sx, sy = w / D, h / D

    def place(p):
        return affinity.translate(affinity.scale(p, sx, sy, origin=(0.0, 0.0)), 0.0, h / 2)

    return [place(p) for p in roundels], [place(p) for p in out]


def _window_rose(m, v):
    w, h, d = v["width"], v["height"], v["depth"]
    D = min(w, h)
    f = max(0.08, D / 30)
    outer = Polygon(ds.opening_outline("window_rose", w, h))
    inner = outer.buffer(-f, join_style=2)
    roundels, lights = rose_layout(w, h, v["lights"])
    holes = shapely.unary_union(roundels + lights).intersection(inner)
    _add_all(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), piece="frame")
    _add_all(m, ds.STONE, inner.difference(holes), 0.02, d * 0.5, piece="tracery")
    _add_all(m, ds.STAINED_GLASS, inner, d * 0.5, d * 0.5 + 0.01, piece="glass")


# =========================================================================== doors
ORDER = 0.15  # how far each stone order of a portal steps in
DOORWAY = 0.5  # the narrowest doorway the orders may leave


def _door_opening(outer: Polygon, w: float, inset: float) -> Polygon:
    """The doorway *inset* in from a door's *outer* outline at the sides and over the arch, still on the floor."""
    if inset <= 0:
        return outer
    return outer.buffer(-inset, join_style=2).union(box(-w / 2 + inset, -0.01, w / 2 - inset, inset + 0.05))         .intersection(outer)


def _door_pointed(m, v):
    """A plank door under a pointed arch, in a stone frame, with *orders*: stone rings stepped back into the
    doorway (a church portal), each ORDER further in and further back."""
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.1
    ring, spring, _rise = ds._pointed_ring(w, h, ds.ARCH_RATIO["door_pointed"])
    outer = Polygon(ring)
    _add_all(m, ds.STONE, outer.difference(_door_opening(outer, w, f)), 0.02, max(0.06, d - 0.01), piece="frame")
    n = 0
    for i in range(1, int(round(v["orders"])) + 1):
        if w - 2 * ORDER * i < DOORWAY - 1e-9:
            break
        rim = _door_opening(outer, w, ORDER * (i - 1)).difference(_door_opening(outer, w, ORDER * i))
        if rim.is_empty or rim.geom_type != "Polygon":
            break
        _add_all(m, ds.STONE, rim, d * i / (int(round(v["orders"])) + 1), d, piece="orders")
        n = i
    inset = max(f, ORDER * n)
    leaf = _door_opening(outer, w, inset)
    lw = w - 2 * inset
    front = d * 0.5 if n <= 1 else d * n / (int(round(v["orders"])) + 1)
    m.add(ds.WOOD, *ds.front_profile(leaf, front, front + 0.05))
    k = max(2, int(round(lw / 0.15)))
    for i in range(1, k):  # the joints between the planks
        x = -lw / 2 + i * lw / k
        strip = leaf.intersection(box(x - 0.008, 0.0, x + 0.008, h))
        if strip.geom_type == "Polygon" and strip.area > 1e-6:
            m.add(ds.WOOD_DARK, *ds.front_profile(strip, front - 0.006, front))
    for z in (0.35, max(0.5, min(h * 0.5, spring - 0.15))):  # iron straps
        m.add(ds.DARK, *ds.block(-lw / 2, front - 0.012, z, lw / 2 - 0.02, front, z + 0.05))
    m.add(ds.BRASS, *ds.block(lw / 2 - 0.2, front - 0.06, 1.0, lw / 2 - 0.14, front, 1.08))


# =========================================================================== pinnacles and spires
def _pyramid(r: float, z0: float, z1: float, n: int, turn: float = 0.0) -> tuple:
    """(V, F): an *n*-sided pyramid, its base corners *r* from the middle at z0 (turned by *turn*), one apex at z1."""
    a = turn + 2 * math.pi * np.arange(n) / n
    V = np.vstack([np.column_stack([r * np.cos(a), r * np.sin(a), np.full(n, z0)]), [[0, 0, z0], [0, 0, z1]]])
    i = np.arange(n)
    j = (i + 1) % n
    F = np.vstack([np.column_stack([i, j, np.full(n, n + 1)]), np.column_stack([np.full(n, n), j, i])])
    return V, F


def _gablets(m, s: float, z: float, gw: float, gh: float, at, t: float = 0.06):
    """A little gable on each face of a square shaft *s* from its middle (at *at*), its foot at z."""
    gable = Polygon([(-gw / 2, z), (gw / 2, z), (gw / 2, z + 0.02), (0.0, z + gh), (-gw / 2, z + 0.02)])
    for k in range(4):
        m.add(ds.STONE, *ds._moved(ds._turned(ds.front_profile(gable, -s - t, -s + t), k * math.pi / 2), *at),
              piece="gablets")


def _pinnacle_at(m, x: float, y: float, z: float, p: float, h: float):
    """A pinnacle *p* wide and *h* tall, its base's middle at (x, y, z): a plinth, a square shaft with a little
    gable on each face, a pointed cap and a finial at exactly z + h."""
    s = p / 2
    plinth = 0.3 * p
    shaft = plinth + max(0.3, 0.38 * (h - plinth))
    fin = min(0.4 * p, 0.4 * (h - shaft))  # the finial's height
    cap = h - fin
    at = (x, y, z)
    m.add(ds.STONE, *ds._moved(ds.block(-0.55 * p, -0.55 * p, 0.0, 0.55 * p, 0.55 * p, plinth), *at))
    m.add(ds.STONE, *ds._moved(ds.block(-s, -s, plinth, s, s, shaft), *at))
    _gablets(m, s, shaft - 0.05, 0.9 * p, max(0.05, min(0.78 * p, cap - shaft)), at)
    m.add(ds.STONE, *ds._moved(_pyramid(s * math.sqrt(2), shaft, cap, 4, math.pi / 4), *at), piece="cap")
    m.add(ds.STONE, *ds._ellipsoid(x, y, z + h - fin / 2, 0.18 * p, 0.18 * p, fin / 2, 8, 6), piece="finial")


def _pinnacle(m, v):
    _pinnacle_at(m, 0.0, 0.0, 0.0, v["width"], v["height"])


def _spire_octagon(m, v):
    """An eight-sided lead spire on a stone base course, with a gabled lucarne on four faces and a cross on top."""
    across, H = v["diameter"], v["height"]
    r = across / 2 / math.cos(math.pi / 8)  # to the corners (*across* is across the flats)
    hb = min(0.6, 0.05 * H)
    top = 0.94 * H
    m.add(ds.STONE, *ds._turned(ds.frustum(1.08 * r, 1.08 * r, 0.0, hb, 8), math.pi / 8), piece="base")
    m.add(ds.LEAD, *_pyramid(r, hb, top, 8, math.pi / 8), piece="spire")
    zl = hb + 0.15 * (H - hb)  # the lucarnes (gabled openings) on the four faces that look N, E, S, W
    apo = across / 2 * (1 - (zl - hb) / (top - hb))  # the face's distance from the middle there
    lw = 0.45 * 2 * apo * math.tan(math.pi / 8)
    lh = 2.2 * lw
    front = Polygon([(-lw / 2, zl), (lw / 2, zl), (lw / 2, zl + 0.7 * lh), (0.0, zl + lh), (-lw / 2, zl + 0.7 * lh)])
    for k in range(4):
        m.add(ds.STONE, *ds._turned(ds.front_profile(front, -apo - 0.15, -0.4 * apo), k * math.pi / 2),
              piece="lucarnes")
    arm, bar = min(0.3, 0.03 * H), min(0.05, 0.005 * H)
    m.add(ds.BRASS, *ds.block(-bar, -bar, top - 0.1, bar, bar, H), piece="cross")
    m.add(ds.BRASS, *ds.block(-arm, -bar, H - 0.015 * H - 2 * bar, arm, bar, H - 0.015 * H), piece="cross")


# =========================================================================== the flying buttress
COPING_SLOPE = math.radians(33)  # the arm's top, falling from the wall to the pier
MAX_SAG = 0.12  # how far the arm's underside arches up, as a share of its length


def _arc3(a, b, sag: float, n: int = 16) -> np.ndarray:
    """(n, 2) points from *a* to *b* along a circular arc bowing up by *sag* x their distance (straight if 0)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    if sag < 1e-6:
        return a + t * (b - a)
    ch = float(np.linalg.norm(b - a))
    nrm = np.array([-(b - a)[1], (b - a)[0]]) / ch
    nrm = nrm if nrm[1] > 0 else -nrm
    s = sag * ch
    r = (ch * ch / 4 + s * s) / (2 * s)  # the circle through a, b and the top of the bow
    centre = (a + b) / 2 + nrm * (s - r)
    a0, a1 = (math.atan2(*(q - centre)[::-1]) for q in (a, b))
    sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi  # the short way round, over the top
    ang = a0 + t[:, 0] * sweep
    return centre + r * np.column_stack([np.cos(ang), np.sin(ang)])


def arm_lines(values: dict) -> tuple:
    """(coping, underside) of a flying buttress's arm in the model's (y, z), both from the wall end to the pier end.
    The coping falls at 33 degrees (its pier end at least 0.4 of the height up); the underside is an arc that bows up
    at most MAX_SAG of its length; the sag is lowered, then the arm's ends deepened, until the arm is nowhere thinner
    than max(0.35, reach / 8)."""
    L, H, wp = values["reach"], values["height"], values["pier"]
    dp = 1.5 * wp
    hp_top = max(H - L * math.tan(COPING_SLOPE), 0.4 * H)
    coping = LineString([(dp + L, H), (dp, hp_top)])
    thin = max(0.35, L / 8)
    sag, hw, hp = MAX_SAG, min(1.0, 0.1 * H), min(1.6, 0.15 * H)
    for _ in range(400):
        under = LineString(_arc3((dp + L, H - hw), (dp, hp_top - hp), sag))
        if coping.distance(under) >= thin:
            break
        if sag > 0:
            sag = max(0.0, sag - 0.02)
        else:
            hw, hp = hw + 0.05, min(hp + 0.05, hp_top - 0.3)
    return coping, under


def _flying_buttress(m, v):
    """A pier (at y 0 to 1.5 x its width) with a pinnacle, and an arm reaching *reach* on to the wall (at the
    model's far end, +y) and meeting it *height* up."""
    wp, t = v["pier"], v["width"]
    dp = 1.5 * wp
    coping, under = arm_lines(v)
    arm = Polygon(list(coping.coords) + list(under.coords)[::-1])
    for p in _polygons(arm.buffer(0)):
        m.add(ds.STONE, *ds.side_profile(p, -t / 2, t / 2), piece="arm")
    top = coping.coords[-1][1] + 0.4
    m.add(ds.STONE, *ds.block(-wp / 2 - 0.1, -0.1, 0.0, wp / 2 + 0.1, dp + 0.1, 0.6), piece="plinth")
    m.add(ds.STONE, *ds.block(-wp / 2, 0.0, 0.6, wp / 2, dp, top), piece="pier")
    p = 0.65 * wp
    _pinnacle_at(m, 0.0, dp / 2, top, p, 6.6 * p)


# =========================================================================== the spire roof
def _plane3(p, q, r) -> tuple:
    """(a, b, c) of the plane z = a x + b y + c through three 3D points."""
    A = np.array([[p[0], p[1], 1.0], [q[0], q[1], 1.0], [r[0], r[1], 1.0]])
    return tuple(float(x) for x in np.linalg.solve(A, [p[2], q[2], r[2]]))


SPIRE_MERGE = 1e-5  # corners of the spire's base closer than this are one (a thinner roof sliver would be lost)
SPIRE_TINY = 1e-5  # m²: a flat corner of the top smaller than this goes under the spire instead


def _clip(ring: list, o, nrm) -> list:
    """The part of *ring* [(xy, on)] where (x - o)·nrm >= 0 (Sutherland–Hodgman). *on* is the frozenset of the
    footprint's edges a corner lies on: two for a footprint corner, one where a cut crosses an edge, none inside."""
    out = []
    for i in range(len(ring)):
        (s, ls), (e, le) = ring[i - 1], ring[i]
        d_s, d_e = float((s - o) @ nrm), float((e - o) @ nrm)
        if (d_s >= 0) != (d_e >= 0):
            out.append((s + d_s / (d_s - d_e) * (e - s), ls & le))
        if d_e >= 0:
            out.append((e, le))
    return out


def _merged(ring: list) -> list:
    """*ring* with corners closer than SPIRE_MERGE made one (the one on more footprint edges stays)."""
    out = []
    for xy, on in ring:
        if out and np.hypot(*(xy - out[-1][0])) < SPIRE_MERGE:
            if len(on) > len(out[-1][1]):
                out[-1] = (xy, on)
            continue
        out.append((xy, on))
    while len(out) > 1 and np.hypot(*(out[0][0] - out[-1][0])) < SPIRE_MERGE:
        xy, on = out.pop()
        if len(on) > len(out[0][1]):
            out[0] = (xy, on)
    return out


def spire_roof_facets(poly: Polygon, values: dict, eave: float) -> list:
    """[(2D polygon, (a, b, c))] for Solid.from_roof: an N-sided spire *height* over the eaves, its sides square to
    the footprint's longest edge and touching the footprint's edges nearest the middle; what the spire leaves of the
    top (a square tower's corners) stays flat at the eaves, for pinnacles.

    Every piece is made from one list of corners (the footprint cut by each side of the spire), so neighbouring
    pieces share their corners exactly: a roof made from separately clipped pieces came out open on some towers."""
    if poly.convex_hull.area > poly.area * 1.001:
        raise ValueError("A spire roof needs a building with no inward corners.")
    n = max(3, int(round(values.get("sides", 8))))
    height = float(values.get("height", 10.0))
    fp = np.asarray(orient(poly, 1.0).exterior.coords)[:-1]
    m = len(fp)
    e = np.roll(fp, -1, axis=0) - fp
    k = int(np.argmax(np.hypot(e[:, 0], e[:, 1])))
    theta = math.atan2(e[k, 1], e[k, 0])
    cp = poly.centroid
    c = np.array([cp.x, cp.y])
    # a hair over the distance to the nearest edges: the spire's sides there fall just outside them, so the base
    # takes those edges exactly (a side lying on an edge left slivers)
    R = (poly.exterior.distance(cp) + 1e-6) / math.cos(math.pi / n)
    ang = theta - math.pi / 2 + 2 * math.pi * np.arange(n) / n - math.pi / n
    ngon = c + R * np.column_stack([np.cos(ang), np.sin(ang)])
    ring = [(fp[i], frozenset({(i - 1) % m, i})) for i in range(m)]
    for i in range(n):
        a, b = ngon[i], ngon[(i + 1) % n]
        ring = _clip(ring, a, np.array([a[1] - b[1], b[0] - a[0]]))
    ring = _merged(ring)
    if len(ring) < 3:
        raise ValueError("The building is too small for a spire roof.")

    def where(on, start):  # (edge, place along it or None) of a corner on the footprint's edge
        if len(on) == 2:  # a footprint corner: the start of the next edge, or the end of the one before
            i = next(j for j in on if (j - 1) % m in on)
            return (i, 0.0) if start else ((i - 1) % m, 1.0)
        return next(iter(on)), None

    def stretches(ring):  # where the base's edge leaves the footprint's edge: (corner it leaves at, corner it meets)
        out, N = [], len(ring)
        for i in range(N):
            j = (i + 1) % N
            if not ring[i][1] or (ring[j][1] and ring[i][1] & ring[j][1]):
                continue
            while not ring[j][1]:
                j = (j + 1) % N
            out.append((i, j))
        return out

    def flat(ring, i, j):  # (footprint corners walked, outline) of the flat corner beyond ring[i] .. ring[j]
        (p, lp), (q, lq) = ring[i], ring[j]
        (ei, ti), (ej, tj) = where(lp, True), where(lq, False)
        ti = float((p - fp[ei]) @ e[ei] / (e[ei] @ e[ei])) if ti is None else ti
        tj = float((q - fp[ej]) @ e[ej] / (e[ej] @ e[ej])) if tj is None else tj
        walk = []
        if not (ei == ej and tj >= ti):
            s = (ei + 1) % m
            while True:
                walk.append(s)
                if s == ej:
                    break
                s = (s + 1) % m
        inner = [ring[(i + d) % len(ring)][0] for d in range(1, (j - i) % len(ring))]
        return walk, [p] + [fp[s] for s in walk] + [q] + inner[::-1]

    while True:  # a flat corner too small to keep goes under the spire: the base follows the footprint there
        tiny = next(((i, j, walk) for i, j in stretches(ring) for walk, pts in [flat(ring, i, j)]
                     if Polygon(pts).area < SPIRE_TINY), None)
        if tiny is None:
            break
        i, j, walk = tiny
        N = len(ring)
        ring = _merged([ring[(j + d) % N] for d in range((i - j) % N + 1)]
                       + [(fp[s], frozenset({(s - 1) % m, s})) for s in walk])
    apex = (c[0], c[1], eave + height)
    out = []
    for d in range(len(ring)):
        p, q = ring[d][0], ring[(d + 1) % len(ring)][0]
        out.append((Polygon([tuple(c), tuple(p), tuple(q)]), _plane3((*p, eave), (*q, eave), apex)))
    for i, j in stretches(ring):
        out.append((Polygon([tuple(x) for x in flat(ring, i, j)[1]]), (0.0, 0.0, eave)))
    return out


def snap_to_tower(prj, key: str, hit) -> np.ndarray | None:
    """Where a spire goes when a tower's flat top is clicked: (x, y) the middle of its footprint, z the click's.
    None for any other design or click."""
    if key != "spire_octagon" or not hit or hit.get("bid") is None:
        return None
    b = prj.building(int(hit["bid"]))
    if b is None or float(np.asarray(hit["normal"], float)[2]) <= 0.7:
        return None
    c = b.polygon.centroid
    return np.array([c.x, c.y, float(np.asarray(hit["pos"], float)[2])])


DESIGNS = (
    ds.Design("window_lancet", "Windows", "Lancet window", "wall",
              "Gothic lancet: a tall window with a pointed top, stained glass and lead bars, in a stone surround",
              (_P("width", "Width", 0.7, 0.3, 2.0), _P("height", "Height", 2.8, 0.8, 8.0),
               _P("depth", "Push in", 0.25, 0.05, 0.6, step=0.05))),
    ds.Design("window_twin_lancet", "Windows", "Twin lancets", "wall",
              "Gothic twin lancets: two pointed lights and a round eye under one pointed arch (plate tracery)",
              (_P("width", "Width", 1.4, 0.9, 4.0), _P("height", "Height", 2.9, 1.6, 9.0),
               _P("depth", "Push in", 0.25, 0.05, 0.6, step=0.05))),
    ds.Design("window_rose", "Windows", "Rose window", "wall",
              "Gothic rose window: a round window of stone tracery, pointed lights round a hub and a ring of roundels",
              (_P("width", "Width", 2.4, 1.0, 8.0), _P("height", "Height", 2.4, 1.0, 8.0),
               _P("depth", "Push in", 0.3, 0.05, 0.8, step=0.05),
               _P("lights", "Lights", 12, 6, 24, step=1, unit="", decimals=0))),
    ds.Design("door_pointed", "Doors", "Pointed door", "wall",
              "Gothic pointed door: a plank door with iron straps under a pointed arch, with stone orders stepped "
              "back into the doorway",
              (_P("width", "Width", 1.2, 0.8, 3.0), _P("height", "Height", 2.8, 2.0, 5.0),
               _P("depth", "Push in", 0.3, 0.05, 0.8, step=0.05),
               _P("orders", "Orders", 1, 0, 3, step=1, unit="", decimals=0))),
    ds.Design("pinnacle", "Pillars", "Pinnacle", "ground",
              "Gothic pinnacle: a slender stone shaft with little gables, a pointed cap and a finial",
              (_P("width", "Width", 0.6, 0.3, 1.5), _P("height", "Height", 4.0, 1.0, 10.0))),
    ds.Design("spire_octagon", "Pillars", "Spire", "ground",
              "Gothic spire: an eight-sided spire with dormers and a cross; click a tower's flat top and it goes in "
              "the middle",
              (_P("diameter", "Across", 3.0, 1.0, 10.0), _P("height", "Height", 12.0, 3.0, 40.0, step=0.5))),
    ds.Design("flying_buttress", "Pillars", "Flying buttress", "ground",
              "Gothic flying buttress: a pier with a pinnacle and a half-arch reaching to the wall (turn it to face "
              "the wall)",
              (_P("reach", "Reach", 3.5, 2.0, 6.0), _P("height", "Height at the wall", 12.5, 4.0, 25.0, step=0.5),
               _P("width", "Arm width", 0.5, 0.3, 1.0), _P("pier", "Pier width", 0.9, 0.6, 1.4))),
    ds.Design("roof_spire", "Roofs", "Spire roof", "roof",
              "Gothic spire roof: a tall pointed spire rising from a tower top; on a square tower its corners stay "
              "flat for pinnacles",
              (_P("height", "Spire height", 10.0, 2.0, 40.0, step=0.5),
               _P("sides", "Sides", 8, 4, 12, step=1, unit="", decimals=0))),
)
BUILDERS = {
    "window_lancet": _window_lancet, "window_twin_lancet": _window_twin_lancet, "window_rose": _window_rose,
    "door_pointed": _door_pointed, "pinnacle": _pinnacle, "spire_octagon": _spire_octagon,
    "flying_buttress": _flying_buttress,
}

ds.DESIGNS = ds.DESIGNS + DESIGNS
ds.BY_KEY.update({d.key: d for d in DESIGNS})
ds.BUILDERS.update(BUILDERS)

from . import design_church  # noqa: E402,F401  the Church kind's ornaments, after the Gothic pieces (design_church.py)
