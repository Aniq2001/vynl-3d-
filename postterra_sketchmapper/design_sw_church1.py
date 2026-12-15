"""Church pieces, part 1 (design_sarawak.py): the four crosses (Latin, Celtic, Maltese, Sarawak motif), three rose
windows (six-petal, twelve-petal, eight-star) and thirteen liturgical & architectural furnishings (wall memorial
tablet, choir stalls, gable bellcote, timber chancel screen, lychgate, bishop throne, confessional booth, holy-water
wall stoup, side altar with niche, Stations of the Cross, tabernacle, votive candle stand, and altar canopy).

Every part is a closed, outward-facing mesh with a unique descriptive name. Coordinates match designs.py: x across,
y into the wall (or y <= 0 for facade pieces), z up from bottom-middle."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
KIND = "Church"

CRIMSON = (146, 26, 32)
BRONZE = (138, 108, 62)
RUBY_GLASS = (166, 28, 38)
AMBER_GLASS = (224, 168, 42)
WAX = (248, 244, 228)
FLAME = (255, 196, 54)
WATER_BLUE = (132, 184, 212)
MARBLE = (238, 234, 224)


def _clean(geom, tol: float = 4e-4):
    if geom is None or geom.is_empty:
        return geom
    return shapely.make_valid(geom.simplify(tol, preserve_topology=True)).buffer(0)


def _ring2d(cx: float, cz: float, r_out: float, r_in: float, n: int = 40):
    return ds.circle(cx, cz, r_out, n).difference(ds.circle(cx, cz, max(1e-4, r_in), n))


def _stepped_base(m: ds._Mesh, col, steps: int, bw: float, bh: float, cy: float = 0.0,
                  piece: str = "plinth", cap_col=None, cap_piece: str | None = None) -> float:
    n = max(1, int(round(steps)))
    sh = bh / n
    z = 0.0
    for i in range(n):
        f = 1.0 - 0.52 * (i / max(1, n))
        hw = bw * 0.5 * f
        m.add(col, *g.box(-hw, cy - hw, z, hw, cy + hw, z + sh), piece=piece)
        z += sh
    if cap_col is not None and cap_piece:
        hw = bw * 0.5 * (1.0 - 0.52 * ((n - 1) / max(1, n))) + 0.02
        m.add(cap_col, *g.box(-hw, cy - hw, z, hw, cy + hw, z + 0.03), piece=cap_piece)
        z += 0.03
    return z


def _pointed_panel(w: float, h: float, thick: float, y0: float, y1: float):
    outer = g.arch_poly(w, h, kind="pointed", n=20)
    inner = _clean(outer.buffer(-thick, join_style=2))
    return _clean(outer.difference(inner)), inner


# =========================================================================== 1-4: Four Crosses
def _cross_latin(m: ds._Mesh, v):
    h, t, steps = v["height"], v["thick"], int(round(v["steps"]))
    base_h = max(0.16, min(0.55, 0.22 * h))
    base_w = max(0.35, 0.42 * h)
    z0 = _stepped_base(m, sw.GRANITE, steps, base_w, base_h, piece="plinth",
                       cap_col=ds.STONE, cap_piece="plinth moulding")
    ch = max(0.3, h - z0)
    arm_t = max(t, 0.13 * ch)
    body = _clean(g.cross_poly(ch, arm_t, style="latin"))
    body = affinity.translate(body, 0.0, z0)
    g.add_poly_y(m, ds.STONE, body, -t * 0.5, t * 0.5, piece="cross arms")
    inner = _clean(body.buffer(-arm_t * 0.22, join_style=2))
    if not inner.is_empty:
        g.add_poly_y(m, MARBLE, inner, -t * 0.62, t * 0.62, piece="chamfered face")
    arm_z = z0 + ch * 0.68
    arm_w = ch * 0.68
    r_boss = max(0.03, arm_t * 0.40)
    m.add(ds.BRASS, *g.cyl((0.0, -t * 0.74, arm_z), (0.0, t * 0.74, arm_z), r_boss, n=16), piece="crossing boss")
    # radiant golden glory rays behind crossing + trefoil budded arm end caps
    for k in range(8):
        ang = math.pi / 8.0 + k * math.pi / 4.0
        rlen = arm_t * (1.28 if k % 2 == 0 else 0.95)
        m.add(sw.GOLD, *g.cyl((0.0, 0.0, arm_z),
                              (rlen * math.cos(ang), 0.0, arm_z + rlen * math.sin(ang)),
                              max(0.010, arm_t * 0.09), max(0.003, arm_t * 0.02), n=6), piece="glory rays")
    # moulded arm-end caps & plinth dedication plaque
    for px, pz, ax in ((0.0, z0 + ch, (0, 0, 1)), (-arm_w * 0.5, arm_z, (-1, 0, 0)), (arm_w * 0.5, arm_z, (1, 0, 0))):
        a_v = np.array(ax, float)
        p0 = np.array([px, 0.0, pz])
        m.add(ds.BRASS, *g.cyl(p0, p0 + a_v * (arm_t * 0.24), arm_t * 0.52, arm_t * 0.20, n=8), piece="crossing boss")
    pl_w = base_w * 0.30
    m.add(sw.GOLD, *g.box(-pl_w * 0.5, -base_w * 0.52, base_h * 0.14, pl_w * 0.5, -base_w * 0.44, base_h * 0.46),
          piece="glory rays")


def _cross_celtic(m: ds._Mesh, v):
    h, t, steps = v["height"], v["thick"], int(round(v["steps"]))
    base_h = max(0.18, min(0.60, 0.22 * h))
    base_w = max(0.38, 0.44 * h)
    z0 = _stepped_base(m, sw.GRANITE, steps, base_w, base_h, piece="plinth",
                       cap_col=ds.STONE, cap_piece="plinth collar")
    ch = max(0.35, h - z0)
    arm_t = max(t, 0.125 * ch)
    arm_w = ch * 0.68
    arm_z = z0 + ch * 0.68
    cross_arms = _clean(affinity.translate(g.cross_poly(ch, arm_t, style="latin"), 0.0, z0))
    g.add_poly_y(m, ds.STONE, cross_arms, -t * 0.5, t * 0.5, piece="cross arms")
    rr = arm_w * 0.37
    ring_w = max(0.03, arm_t * 0.55)
    ring = _clean(_ring2d(0.0, arm_z, rr, rr - ring_w, n=36).difference(cross_arms))
    g.add_poly_y(m, sw.GRANITE, ring, -t * 0.38, t * 0.38, piece="nimbus ring")
    bead = _clean(_ring2d(0.0, arm_z, rr - ring_w * 0.22, rr - ring_w * 0.78, n=36))
    g.add_poly_y(m, sw.GOLD, bead, -t * 0.58, t * 0.58, piece="ring carving")
    panel = _clean(sbox(-arm_t * 0.28, z0 + ch * 0.08, arm_t * 0.28, arm_z - rr * 0.55))
    g.add_poly_y(m, MARBLE, panel, -t * 0.60, t * 0.60, piece="shaft relief")
    # carved gilded knotwork diamond lozenges ascending the shaft
    z_lo, z_hi = z0 + ch * 0.14, arm_z - rr * 0.70
    if z_hi > z_lo + 0.08:
        n_k = max(3, int(round((z_hi - z_lo) / max(0.08, arm_t * 0.9))))
        dz_k = (z_hi - z_lo) / n_k
        for k in range(n_k):
            kz = z_lo + (k + 0.5) * dz_k
            kr = min(arm_t * 0.22, dz_k * 0.38)
            dia = Polygon([(0.0, kz + kr), (kr, kz), (0.0, kz - kr), (-kr, kz)])
            g.add_poly_y(m, sw.GOLD, dia, -t * 0.68, t * 0.68, piece="ring carving")
    # 4 diagonal quadrant bosses around nimbus ring + central brass boss with surround ring
    for k in range(4):
        ang = math.pi / 4.0 + k * math.pi / 2.0
        bx = (rr - ring_w * 0.5) * math.cos(ang)
        bz = arm_z + (rr - ring_w * 0.5) * math.sin(ang)
        m.add(ds.BRASS, *g.cyl((bx, -t * 0.62, bz), (bx, t * 0.62, bz), max(0.018, ring_w * 0.42), n=10),
              piece="centre boss")
    m.add(ds.BRASS, *g.cyl((0.0, -t * 0.72, arm_z), (0.0, t * 0.72, arm_z), max(0.032, arm_t * 0.45), n=16),
          piece="centre boss")
    m.add(sw.GOLD, *g.torus((0.0, -t * 0.68, arm_z), (0, 1, 0), max(0.04, arm_t * 0.52), max(0.010, arm_t * 0.12),
                            n1=16, n2=6), piece="ring carving")


def _cross_maltese(m: ds._Mesh, v):
    h, t, steps = v["height"], v["thick"], int(round(v["steps"]))
    base_h = max(0.16, min(0.50, 0.22 * h))
    base_w = max(0.36, 0.42 * h)
    z0 = _stepped_base(m, sw.GRANITE, steps, base_w, base_h, piece="pedestal")
    stem_h = max(0.08, 0.14 * h)
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, z0, z0 + stem_h, base_w * 0.17, base_w * 0.12, n=8), piece="stem")
    z1 = z0 + stem_h
    ch = max(0.3, h - z1)
    poly = _clean(affinity.translate(g.cross_poly(ch, t, style="maltese"), 0.0, z1))
    g.add_poly_y(m, ds.STONE, poly, -t * 0.5, t * 0.5, piece="maltese arms")
    inner = _clean(poly.buffer(-ch * 0.045, join_style=2))
    if not inner.is_empty:
        g.add_poly_y(m, sw.LIME_WHITE, inner, -t * 0.62, t * 0.62, piece="bevel face")
    cz = z1 + ch * 0.5
    m.add(CRIMSON, *g.cyl((0.0, -t * 0.70, cz), (0.0, t * 0.70, cz), ch * 0.145, n=18), piece="enamel ring")
    m.add(sw.GOLD, *g.cyl((0.0, -t * 0.78, cz), (0.0, t * 0.78, cz), ch * 0.105, n=16), piece="centre medallion")
    for ang in (0, 90, 180, 270):
        rad = math.radians(ang)
        c_a, s_a = math.cos(rad), math.sin(rad)
        p0 = (0.0, -t * 0.66, cz)
        p1 = (ch * 0.35 * c_a, -t * 0.66, cz + ch * 0.35 * s_a)
        m.add(ds.BRASS, *g.cyl(p0, p1, max(0.012, t * 0.14), n=6), piece="face ribs")
        p0b = (0.0, t * 0.66, cz)
        p1b = (ch * 0.35 * c_a, t * 0.66, cz + ch * 0.35 * s_a)
        m.add(ds.BRASS, *g.cyl(p0b, p1b, max(0.012, t * 0.14), n=6), piece="face ribs")
        # 8 gilded pearl finial balls at the outer V-notch tips
        for sgn in (-1.0, 1.0):
            lx, lz = ch * 0.49, sgn * ch * 0.21
            px = lx * c_a - lz * s_a
            pz = cz + lx * s_a + lz * c_a
            pr = max(0.016, ch * 0.035)
            m.add(sw.GOLD, *g.lathe([(0, -pr), (pr, 0), (0, pr)], n=10, cx=px, cy=0.0, cz=pz), piece="centre medallion")
    # 4 diagonal gilt fleur rays tucked in corners between Maltese arms
    for ang in (45, 135, 225, 315):
        rad = math.radians(ang)
        m.add(ds.BRASS, *g.cyl((0.0, 0.0, cz), (ch * 0.26 * math.cos(rad), 0.0, cz + ch * 0.26 * math.sin(rad)),
                               max(0.014, t * 0.16), max(0.004, t * 0.04), n=6), piece="face ribs")


def _cross_motif(m: ds._Mesh, v):
    h, t, steps = v["height"], v["thick"], int(round(v["steps"]))
    base_h = max(0.18, min(0.55, 0.22 * h))
    base_w = max(0.38, 0.44 * h)
    z0 = _stepped_base(m, sw.GRANITE, steps, base_w, base_h, piece="plinth")
    ch = max(0.35, h - z0)
    arm_t = max(t, 0.125 * ch)
    poly = _clean(affinity.translate(g.cross_poly(ch, arm_t, style="motif"), 0.0, z0))
    g.add_poly_y(m, sw.BELIAN, poly, -t * 0.5, t * 0.5, piece="carved cross")
    arm_w = ch * 0.68
    arm_z = z0 + ch * 0.68
    r = arm_t * 0.62
    for px, pz in ((0.0, z0 + ch), (-arm_w * 0.5, arm_z), (arm_w * 0.5, arm_z)):
        m.add(sw.MOTIF_RED, *g.cyl((px, -t * 0.64, pz), (px, t * 0.64, pz), r * 0.65, n=12), piece="scroll bosses")
        m.add(sw.GOLD, *g.cyl((px, -t * 0.72, pz), (px, t * 0.72, pz), r * 0.32, n=10), piece="gold centres")
    dia = Polygon([(0.0, arm_z + arm_t * 0.9), (arm_t * 0.9, arm_z),
                   (0.0, arm_z - arm_t * 0.9), (-arm_t * 0.9, arm_z)])
    g.add_poly_y(m, sw.MOTIF_WHITE, dia, -t * 0.62, t * 0.62, piece="aso diamond")
    inner_dia = Polygon([(0.0, arm_z + arm_t * 0.48), (arm_t * 0.48, arm_z),
                         (0.0, arm_z - arm_t * 0.48), (-arm_t * 0.48, arm_z)])
    g.add_poly_y(m, sw.MOTIF_YELLOW, inner_dia, -t * 0.70, t * 0.70, piece="diamond motif")
    # carved golden Orang Ulu fern-scroll ribs along shaft & plinth collar trim
    m.add(sw.GOLD, *g.cyl((0.0, -t * 0.56, z0 + ch * 0.06), (0.0, -t * 0.56, arm_z - arm_t * 0.9),
                          max(0.012, arm_t * 0.11), n=8), piece="gold centres")
    m.add(sw.GOLD, *g.cyl((0.0, t * 0.56, z0 + ch * 0.06), (0.0, t * 0.56, arm_z - arm_t * 0.9),
                          max(0.012, arm_t * 0.11), n=8), piece="gold centres")
    for k in range(3):
        sz = z0 + ch * (0.14 + 0.16 * k)
        if sz < arm_z - arm_t * 1.1:
            for sx in (-1.0, 1.0):
                m.add(sw.MOTIF_RED, *g.torus((sx * arm_t * 0.66, 0.0, sz), (0, 1, 0),
                                             arm_t * 0.24, max(0.010, arm_t * 0.08), n1=10, n2=6),
                      piece="scroll bosses")
    m.add(sw.BELIAN, *g.box(-base_w * 0.28, -base_w * 0.28, z0, base_w * 0.28, base_w * 0.28, z0 + ch * 0.06),
          piece="carved cross")


# =========================================================================== 5-7: Rose Windows
def _rose_frame(m: ds._Mesh, w: float, h: float, d: float, key: str):
    D = min(w, h)
    f = max(0.07, D / 18.0)
    outer = Polygon(ds.opening_outline(key, w, h))
    inner = _clean(outer.buffer(-f, join_style=2))
    g.add_poly_y(m, ds.STONE, _clean(outer.difference(inner)), 0.02, max(0.07, d - 0.01), piece="frame")
    bead = _clean(outer.buffer(-0.22 * f, join_style=2).difference(outer.buffer(-0.68 * f, join_style=2)))
    g.add_poly_y(m, MARBLE, bead, -0.02, 0.025, piece="outer moulding")
    return D, f, inner


def _window_flower_six(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    D, f, inner = _rose_frame(m, w, h, d, "window_flower_six")
    R = D * 0.5 - f
    b = max(0.028, D / 42.0)
    sx, sy = w / D, h / D
    place = lambda gm: _clean(affinity.translate(affinity.scale(gm, sx, sy, origin=(0.0, 0.0)), 0.0, h * 0.5))

    hub_r = 0.24 * R
    parts = [_ring2d(0.0, 0.0, hub_r + b * 0.6, hub_r - b * 0.5, 36),
             _ring2d(0.0, 0.0, R + b * 0.5, R - b * 0.7, 48)]
    petals_glass = []
    for k in range(6):
        ang = math.pi / 2.0 + k * math.pi / 3.0
        ca, sa = math.cos(ang), math.sin(ang)
        # Petal ring centred halfway out
        pc_r = 0.57 * R
        pr = 0.36 * R
        pet = ds.circle(pc_r * ca, pc_r * sa, pr, 28)
        parts.append(pet.buffer(b * 0.5).difference(pet.buffer(-b * 0.5)))
        petals_glass.append(pet.buffer(-b * 0.5))
        # Radial spoke between petals
        ang2 = ang + math.pi / 6.0
        parts.append(LineString([(hub_r * math.cos(ang2), hub_r * math.sin(ang2)),
                                 (R * math.cos(ang2), R * math.sin(ang2))]).buffer(b * 0.48, cap_style=2))
        # Small spandrel oculus
        parts.append(_ring2d(0.84 * R * math.cos(ang2), 0.84 * R * math.sin(ang2), 0.11 * R, 0.11 * R - b * 0.6, 18))
    tracery = place(unary_union(parts)).intersection(inner)
    g.add_poly_y(m, ds.STONE, _clean(tracery), 0.02, d * 0.52, piece="stone tracery")
    centre_g = place(ds.circle(0.0, 0.0, hub_r, 32))
    g.add_poly_y(m, AMBER_GLASS, centre_g, d * 0.52, d * 0.52 + 0.012, piece="centre glass")
    outer_g = _clean(inner.difference(centre_g))
    g.add_poly_y(m, ds.STAINED_GLASS, outer_g, d * 0.52, d * 0.52 + 0.012, piece="petal glass")


def _window_flower_twelve(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    D, f, inner = _rose_frame(m, w, h, d, "window_flower_twelve")
    R = D * 0.5 - f
    b = max(0.025, D / 52.0)
    sx, sy = w / D, h / D
    place = lambda gm: _clean(affinity.translate(affinity.scale(gm, sx, sy, origin=(0.0, 0.0)), 0.0, h * 0.5))

    hub_r, mid_r = 0.22 * R, 0.72 * R
    parts = [
        _ring2d(0.0, 0.0, hub_r + b * 0.6, hub_r - b * 0.5, 36),
        _ring2d(0.0, 0.0, mid_r + b * 0.55, mid_r - b * 0.55, 48),
        _ring2d(0.0, 0.0, R + b * 0.4, R - b * 0.6, 48),
    ]
    for k in range(12):
        ang = math.pi / 2.0 + k * math.pi / 6.0
        ca, sa = math.cos(ang), math.sin(ang)
        parts.append(LineString([(hub_r * ca, hub_r * sa), (mid_r * ca, mid_r * sa)]).buffer(b * 0.45, cap_style=2))
        ang_mid = ang + math.pi / 12.0
        cm, sm = math.cos(ang_mid), math.sin(ang_mid)
        # Inner petal cusp arch
        parts.append(_ring2d(0.61 * R * cm, 0.61 * R * sm, 0.13 * R, max(0.01, 0.13 * R - b * 0.6), 16))
        # Outer ring of 12 small circles
        oc_r = 0.85 * R
        rad_o = 0.115 * R
        parts.append(_ring2d(oc_r * cm, oc_r * sm, rad_o, max(0.01, rad_o - b * 0.65), 18))
    tracery = place(unary_union(parts)).intersection(inner)
    g.add_poly_y(m, ds.STONE, _clean(tracery), 0.02, d * 0.52, piece="stone tracery")
    centre_g = place(ds.circle(0.0, 0.0, hub_r, 32))
    mid_g = _clean(place(ds.circle(0.0, 0.0, mid_r, 40)).difference(centre_g))
    rim_g = _clean(inner.difference(place(ds.circle(0.0, 0.0, mid_r, 40))))
    g.add_poly_y(m, AMBER_GLASS, centre_g, d * 0.52, d * 0.52 + 0.012, piece="hub glass")
    g.add_poly_y(m, RUBY_GLASS, mid_g, d * 0.52, d * 0.52 + 0.012, piece="petal glass")
    g.add_poly_y(m, ds.STAINED_GLASS, rim_g, d * 0.52, d * 0.52 + 0.012, piece="outer glass")


def _window_star(m: ds._Mesh, v):
    w, h, d, pts = v["width"], v["height"], v["depth"], int(round(v["points"]))
    D, f, inner = _rose_frame(m, w, h, d, "window_star")
    R = D * 0.5 - f
    b = max(0.026, D / 48.0)
    sx, sy = w / D, h / D
    place = lambda gm: _clean(affinity.translate(affinity.scale(gm, sx, sy, origin=(0.0, 0.0)), 0.0, h * 0.5))

    hub_r = 0.25 * R
    star_pts = []
    for k in range(2 * pts):
        ang = math.pi / 2.0 + k * math.pi / pts
        rad = 0.96 * R if k % 2 == 0 else 0.48 * R
        star_pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    star_poly = Polygon(star_pts)
    parts = [
        _ring2d(0.0, 0.0, hub_r + b * 0.55, hub_r - b * 0.55, 32),
        _ring2d(0.0, 0.0, R + b * 0.4, R - b * 0.65, 48),
        star_poly.buffer(b * 0.55).difference(star_poly.buffer(-b * 0.55)),
    ]
    for k in range(pts):
        ang = math.pi / 2.0 + k * 2.0 * math.pi / pts
        parts.append(LineString([(hub_r * math.cos(ang), hub_r * math.sin(ang)),
                                 (R * math.cos(ang), R * math.sin(ang))]).buffer(b * 0.4, cap_style=2))
        ang2 = ang + math.pi / pts
        parts.append(_ring2d(0.76 * R * math.cos(ang2), 0.76 * R * math.sin(ang2),
                             0.11 * R, max(0.01, 0.11 * R - b * 0.6), 16))
    tracery = place(unary_union(parts)).intersection(inner)
    g.add_poly_y(m, ds.STONE, _clean(tracery), 0.02, d * 0.52, piece="star tracery")
    star_g = place(star_poly).intersection(inner)
    bg_g = _clean(inner.difference(star_g))
    g.add_poly_y(m, AMBER_GLASS, _clean(star_g), d * 0.52, d * 0.52 + 0.012, piece="star glass")
    g.add_poly_y(m, ds.STAINED_GLASS, bg_g, d * 0.52, d * 0.52 + 0.012, piece="field glass")


# =========================================================================== #1: Wall memorial tablet (facade)
def _ch_memorial_tablet(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    hw = w * 0.5
    apron_h = h * 0.14
    ped_h = h * 0.18
    body_z0, body_z1 = apron_h, h - ped_h
    # Main stone backing slab (y in [-d*0.6, 0])
    m.add(sw.GRANITE, *g.box(-hw, -d * 0.55, body_z0, hw, 0.0, body_z1), piece="back slab")
    # Dark marble inscribed face
    pw = max(0.05, w * 0.11)
    m.add(ds.DARK, *g.box(-hw + pw, -d * 0.72, body_z0 + 0.04, hw - pw, -d * 0.52, body_z1 - 0.04),
          piece="inscription plate")
    # Side pilasters with bases & caps
    for sx in (-1.0, 1.0):
        px0, px1 = (sx * (hw - pw), sx * hw) if sx > 0 else (sx * hw, sx * (hw - pw))
        m.add(MARBLE, *g.box(px0, -d * 0.90, body_z0, px1, 0.0, body_z1), piece="pilasters")
        m.add(ds.STONE, *g.box(px0 - 0.015, -d, body_z1 - 0.05, px1 + 0.015, 0.0, body_z1 + 0.02), piece="capitals")
    # Triangular classical pediment at top with stepped cornice & corner urn acroteria
    m.add(ds.STONE, *g.box(-hw - 0.06, -d * 1.04, body_z1 - 0.02, hw + 0.06, 0.0, body_z1 + 0.03), piece="capitals")
    ped = Polygon([(-hw - 0.05, body_z1 + 0.02), (hw + 0.05, body_z1 + 0.02), (0.0, h)])
    g.add_poly_y(m, ds.STONE, ped, -d, 0.0, piece="pediment")
    ped_in = Polygon([(-hw * 0.76, body_z1 + 0.06), (hw * 0.76, body_z1 + 0.06), (0.0, h - ped_h * 0.30)])
    g.add_poly_y(m, MARBLE, ped_in, -d * 1.05, -d * 0.85, piece="pilasters")
    for sx in (-1.0, 1.0):
        m.add(sw.GOLD, *g.cyl((sx * (hw + 0.02), -d * 0.52, body_z1 + 0.03),
                              (sx * (hw + 0.02), -d * 0.52, body_z1 + ped_h * 0.58),
                              min(0.036, d * 0.42), 0.008, n=8), piece="lettering")
    # Lower bracket apron with side scroll corbels
    apron = Polygon([(-hw * 0.94, body_z0), (hw * 0.94, body_z0), (hw * 0.45, 0.0), (-hw * 0.45, 0.0)])
    g.add_poly_y(m, ds.STONE, apron, -d * 0.82, 0.0, piece="apron bracket")
    for sx in (-1.0, 1.0):
        m.add(sw.GRANITE, *g.box(sx * hw * 0.78 - 0.04, -d * 0.96, body_z0 - apron_h * 0.65,
                                 sx * hw * 0.78 + 0.04, 0.0, body_z0), piece="back slab")
    # Raised brass cross with gilded laurel wreath & inscription lines
    cz = body_z1 - (body_z1 - body_z0) * 0.22
    m.add(ds.BRASS, *g.box(-0.018, -d * 0.82, cz - 0.09, 0.018, -d * 0.70, cz + 0.09), piece="emblem")
    m.add(ds.BRASS, *g.box(-0.065, -d * 0.82, cz + 0.01, 0.065, -d * 0.70, cz + 0.045), piece="emblem")
    m.add(sw.GOLD, *g.torus((0.0, -d * 0.76, cz), (0, 1, 0), min(0.11, (hw - pw) * 0.48), 0.014, n1=14, n2=6),
          piece="lettering")
    for k in range(4):
        lz = body_z0 + (body_z1 - body_z0) * (0.16 + 0.13 * k)
        lw = (hw - pw - 0.06) * (0.85 if k != 3 else 0.55)
        if lw > 0.03:
            m.add(sw.GOLD, *g.box(-lw, -d * 0.78, lz, lw, -d * 0.71, lz + 0.018), piece="lettering")


# =========================================================================== #2: Choir stalls (ground)
def _ch_choir_stalls(m: ds._Mesh, v):
    L, tiers, h, gap = v["length"], int(round(v["tiers"])), v["height"], v["gap"]
    hl = L * 0.5
    row_d = 0.82
    step_h = 0.17
    for side in (-1.0, 1.0):
        y_inner = side * (gap * 0.5)
        for t in range(tiers):
            z_fl = t * step_h
            y0 = y_inner + side * (t * row_d)
            y1 = y0 + side * row_d
            ya, yb = min(y0, y1), max(y0, y1)
            # Platform
            if z_fl > 0.01 or t == 0:
                m.add(sw.TIMBER_LIGHT, *g.box(-hl, ya, 0.0, hl, yb, max(0.06, z_fl)), piece="platforms")
            # Desk front on inner edge
            yd = y0 + side * 0.12
            m.add(sw.BELIAN, *g.box(-hl, min(y0, yd), z_fl, hl, max(y0, yd), z_fl + 0.86), piece="desk fronts")
            # Slanted book ledge
            m.add(ds.WOOD, *g.box(-hl - 0.02, min(y0, yd + side * 0.18), z_fl + 0.84,
                                  hl + 0.02, max(y0, yd + side * 0.18), z_fl + 0.91), piece="book ledges")
            # Seat bench
            ys0 = y0 + side * 0.36
            ys1 = y0 + side * 0.74
            m.add(ds.WOOD, *g.box(-hl, min(ys0, ys1), z_fl + 0.42, hl, max(ys0, ys1), z_fl + 0.48), piece="seats")
            # Stall ends & dividers
            n_div = max(2, int(round(L / 0.75)) + 1)
            for i in range(n_div):
                x = -hl + L * i / (n_div - 1)
                eh = 1.05 if i in (0, n_div - 1) else 0.82
                m.add(sw.BELIAN, *g.box(x - 0.03, ya, z_fl, x + 0.03, yb, z_fl + eh), piece="stall ends")
                if i in (0, n_div - 1):
                    # Poppy-head finial on outer ends
                    m.add(ds.BRASS, *g.cyl((x, y0 + side * 0.06, z_fl + eh),
                                           (x, y0 + side * 0.06, z_fl + eh + 0.22), 0.055, 0.012, n=8),
                          piece="poppy heads")
        # Tall panelled rear back screen on outermost tier
        y_back = y_inner + side * (tiers * row_d)
        z_top = max(h, tiers * step_h + 1.15)
        m.add(sw.BELIAN, *g.box(-hl - 0.04, min(y_back, y_back + side * 0.08), 0.0,
                                hl + 0.04, max(y_back, y_back + side * 0.08), z_top), piece="back panels")
        # Overhanging cornice canopy
        yc0 = y_back - side * 0.35
        yc1 = y_back + side * 0.10
        m.add(ds.WOOD_DARK, *g.box(-hl - 0.08, min(yc0, yc1), z_top - 0.12,
                                   hl + 0.08, max(yc0, yc1), z_top + 0.06), piece="canopy cornice")


# =========================================================================== #3: Gable bellcote (facade)
def _ch_bellcote(m: ds._Mesh, v):
    w, h, d, nb = v["width"], v["height"], v["depth"], int(round(v["bells"]))
    hw = w * 0.5
    corbel_h = h * 0.14
    gable_h = h * 0.26
    body_z0, body_z1 = corbel_h, h - gable_h
    # Corbelled stone base (y in [-d, 0])
    for i in range(3):
        f = 0.65 + 0.35 * (i / 2.0)
        zb0 = corbel_h * i / 3.0
        zb1 = corbel_h * (i + 1) / 3.0
        m.add(sw.GRANITE, *g.box(-hw * f, -d * f, zb0, hw * f, 0.0, zb1), piece="corbel base")
    # Main masonry frame with arched bell openings
    frame_poly = Polygon([(-hw, body_z0), (hw, body_z0), (hw, body_z1), (0.0, h), (-hw, body_z1)])
    pier_w = max(0.14, w * 0.12)
    bay_w = (w - (nb + 1) * pier_w) / nb
    bay_h = (body_z1 - body_z0) * 0.84
    holes = []
    for i in range(nb):
        cx = -hw + pier_w + bay_w * (i + 0.5) + i * pier_w
        arch = affinity.translate(g.arch_poly(bay_w, bay_h, kind="pointed", n=16), cx, body_z0 + 0.06)
        holes.append(arch)
        # Bronze bell + timber headstock inside arch
        br = min(bay_w * 0.34, bay_h * 0.24, d * 0.44)
        bh = br * 1.45
        bz = body_z0 + 0.06 + bay_h * 0.24
        bell_prof = [
            (0.0, 0.0), (br, 0.0), (br * 0.82, bh * 0.22), (br * 0.58, bh * 0.62),
            (br * 0.48, bh * 0.88), (br * 0.18, bh), (0.0, bh),
        ]
        m.add(BRONZE, *g.lathe(bell_prof, n=16, cx=cx, cy=-d * 0.5, cz=bz), piece="bells")
        m.add(sw.BELIAN, *g.box(cx - bay_w * 0.48, -d * 0.62, bz + bh, cx + bay_w * 0.48, -d * 0.38, bz + bh + 0.08),
              piece="headstocks")
    wall_geom = _clean(frame_poly.difference(unary_union(holes)))
    g.add_poly_y(m, ds.STONE, wall_geom, -d, 0.0, piece="masonry frame")
    # Gable coping & apex cross
    coping = Polygon([(-hw - 0.08, body_z1 - 0.05), (0.0, h + 0.10), (hw + 0.08, body_z1 - 0.05),
                      (hw + 0.02, body_z1 - 0.14), (0.0, h - 0.02), (-hw - 0.02, body_z1 - 0.14)])
    g.add_poly_y(m, sw.GRANITE, _clean(coping), -d - 0.04, 0.0, piece="gable coping")
    cr_h = max(0.32, h * 0.16)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.045, cr_h * 0.15), style="latin"), 0.0, h + 0.04))
    g.add_poly_y(m, sw.GOLD, cr, -d * 0.62, -d * 0.38, piece="apex cross")


# =========================================================================== #4: Timber chancel screen (ground)
def _ch_chancel_screen(m: ds._Mesh, v):
    w, h, bays = v["width"], v["height"], int(round(v["bays"]))
    if bays % 2 == 0:
        bays += 1
    hw = w * 0.5
    dado_h = min(1.12, h * 0.34)
    corn_h = 0.24
    door_w = min(w * 0.30, max(1.2, w / bays * 1.45))
    side_bays = (bays - 1) // 2
    side_w = (w - door_w) * 0.5
    bay_w = side_w / max(1, side_bays)
    # Side dado walls with raised panels
    for sx in (-1.0, 1.0):
        x0 = sx * (door_w * 0.5)
        x1 = sx * hw
        xa, xb = min(x0, x1), max(x0, x1)
        m.add(sw.BELIAN, *g.box(xa, -0.09, 0.0, xb, 0.09, dado_h), piece="dado")
        m.add(ds.WOOD, *g.box(xa - 0.02, -0.12, dado_h - 0.06, xb + 0.02, 0.12, dado_h + 0.04), piece="dado rail")
        # Upper open bays with mullions & cusped pointed arches
        for i in range(side_bays + 1):
            mx = xa + side_w * i / max(1, side_bays)
            m.add(sw.BELIAN, *g.box(mx - 0.045, -0.07, dado_h, mx + 0.045, 0.07, h - corn_h), piece="mullions")
        for i in range(side_bays):
            bx = xa + bay_w * (i + 0.5)
            # Tracery arch head
            head_h = min(0.75, (h - corn_h - dado_h) * 0.36)
            rect = sbox(bx - bay_w * 0.48, h - corn_h - head_h, bx + bay_w * 0.48, h - corn_h)
            arch = affinity.translate(g.arch_poly(bay_w * 0.84, head_h * 0.92, kind="pointed", n=14),
                                      bx, h - corn_h - head_h)
            g.add_poly_y(m, ds.WOOD, _clean(rect.difference(arch)), -0.05, 0.05, piece="arch tracery")
            # Dado decorative panel
            m.add(sw.TIMBER_LIGHT, *g.box(bx - bay_w * 0.34, -0.105, 0.16, bx + bay_w * 0.34, 0.105, dado_h - 0.16),
                  piece="dado panels")
    # Central wide doorway piers & arch head
    for sx in (-1.0, 1.0):
        m.add(sw.BELIAN, *g.box(sx * door_w * 0.5 - 0.08, -0.11, 0.0, sx * door_w * 0.5 + 0.08, 0.11, h - corn_h),
              piece="door piers")
    door_head_h = min(1.0, (h - corn_h) * 0.32)
    drect = sbox(-door_w * 0.5, h - corn_h - door_head_h, door_w * 0.5, h - corn_h)
    darch = affinity.translate(g.arch_poly(door_w * 0.90, door_head_h * 0.94, kind="pointed", n=18),
                               0.0, h - corn_h - door_head_h)
    g.add_poly_y(m, ds.WOOD, _clean(drect.difference(darch)), -0.08, 0.08, piece="door arch")
    # Cornice beam & gilded cresting
    m.add(sw.BELIAN, *g.box(-hw - 0.10, -0.16, h - corn_h, hw + 0.10, 0.16, h - 0.06), piece="cornice")
    n_cr = max(6, int(round(w / 0.35)))
    for i in range(n_cr):
        cx = -hw + w * (i + 0.5) / n_cr
        m.add(sw.GOLD, *g.prism_n(cx, 0.0, h - 0.06, h + 0.12, 0.055, 0.008, n=4), piece="cresting")


# =========================================================================== #5: Lychgate (ground)
def _ch_lychgate(m: ds._Mesh, v):
    w, d, eave, pitch = v["width"], v["depth"], v["eave"], v["pitch"]
    hw, hd = w * 0.5, d * 0.5
    plinth_h = 0.58
    # Low stone dwarf walls along left and right sides
    for sx in (-1.0, 1.0):
        m.add(sw.GRANITE, *g.box(sx * hw - 0.18, -hd, 0.0, sx * hw + 0.18, hd, plinth_h), piece="plinth walls")
        # Side wooden benches inside the lychgate
        bx0, bx1 = (sx * (hw - 0.52), sx * (hw - 0.16)) if sx > 0 else (sx * (hw - 0.16), sx * (hw - 0.52))
        m.add(sw.TIMBER_LIGHT, *g.box(bx0, -hd * 0.72, 0.45, bx1, hd * 0.72, 0.52), piece="benches")
        # 3 belian posts per side + knee braces
        for fy in (-0.88, 0.0, 0.88):
            py = fy * hd
            m.add(sw.BELIAN, *g.box(sx * hw - 0.085, py - 0.085, plinth_h, sx * hw + 0.085, py + 0.085, eave),
                  piece="posts")
            # Knee brace inward
            m.add(ds.WOOD_DARK, *g.cyl((sx * hw, py, eave - 0.52), (sx * (hw - 0.42), py, eave - 0.05), 0.055, n=6),
                  piece="knee braces")
        # Wall plate
        m.add(sw.BELIAN, *g.box(sx * hw - 0.09, -hd - 0.18, eave - 0.14, sx * hw + 0.09, hd + 0.18, eave + 0.04),
              piece="wall plates")
    # Tie beams across gable ends
    for sy in (-hd, hd):
        m.add(sw.BELIAN, *g.box(-hw - 0.08, sy - 0.08, eave - 0.12, hw + 0.08, sy + 0.08, eave + 0.06),
              piece="tie beams")
    # Low double timber gates centrally
    gate_h = 1.05
    for sx in (-1.0, 1.0):
        gx0 = sx * 0.03
        gx1 = sx * (hw - 0.20)
        ga, gb = min(gx0, gx1), max(gx0, gx1)
        m.add(ds.WOOD, *g.box(ga, -0.035, 0.10, gb, 0.035, 0.22), piece="gate rails")
        m.add(ds.WOOD, *g.box(ga, -0.035, gate_h - 0.12, gb, 0.035, gate_h), piece="gate rails")
        for k in range(5):
            px = ga + (gb - ga) * (k + 0.5) / 5.0
            m.add(sw.TIMBER_LIGHT, *g.box(px - 0.03, -0.025, 0.18, px + 0.03, 0.025, gate_h - 0.06),
                  piece="gate palings")
    # Steep shingled gable roof (ridge along y)
    top_z = g.add_gable_roof(m, sw.BELIAN, 0.0, 0.0, eave, w, d, pitch, thick=0.11, overhang=0.32,
                             ridge_along_x=False, piece="shingle roof")
    # Carved front & back bargeboards + ridge cross
    span = hw + 0.32
    rise = span * math.tan(math.radians(pitch))
    for sy in (-hd - 0.34, hd + 0.30):
        bb = Polygon([(-span, eave - 0.18), (0.0, eave + rise - 0.14), (span, eave - 0.18),
                      (span, eave + 0.04), (0.0, eave + rise + 0.08), (-span, eave + 0.04)])
        g.add_poly_y(m, sw.LIME_WHITE, _clean(bb), sy, sy + 0.04, piece="bargeboards")
    cr = _clean(affinity.translate(g.cross_poly(0.55, 0.06, style="latin"), 0.0, top_z - 0.04))
    g.add_poly_y(m, sw.GOLD, cr, -0.03, 0.03, piece="ridge cross")


# =========================================================================== #6: Bishop throne (ground)
def _ch_bishops_throne(m: ds._Mesh, v):
    w, h, steps = v["width"], v["height"], int(round(v["steps"]))
    hw = w * 0.5
    z0 = 0.0
    if steps > 0:
        dais_w = w + 0.5 + 0.25 * steps
        dais_d = w * 0.9 + 0.5 + 0.25 * steps
        sh = 0.16
        for i in range(steps):
            dw = dais_w - 0.36 * i
            dd = dais_d - 0.36 * i
            m.add(sw.TIMBER_LIGHT, *g.box(-dw * 0.5, -dd * 0.5, z0, dw * 0.5, dd * 0.5, z0 + sh), piece="dais steps")
            # crimson ceremonial carpet runner climbing steps
            m.add(CRIMSON, *g.box(-hw * 0.88, -dd * 0.51, z0 + 0.01, hw * 0.88, dd * 0.48, z0 + sh + 0.015),
                  piece="back tapestry")
            z0 += sh
    sd = max(0.55, w * 0.65)
    # Seat box, cushion, carved armrests with turned front poppy-head finials
    m.add(sw.BELIAN, *g.box(-hw, -sd * 0.5, z0, hw, sd * 0.5, z0 + 0.46), piece="chair base")
    m.add(CRIMSON, *g.box(-hw + 0.07, -sd * 0.44, z0 + 0.46, hw - 0.07, sd * 0.42, z0 + 0.58), piece="seat cushion")
    for sx in (-1.0, 1.0):
        m.add(ds.WOOD_DARK, *g.box(sx * (hw - 0.09), -sd * 0.48, z0 + 0.46, sx * hw, sd * 0.48, z0 + 0.78),
              piece="armrests")
        m.add(sw.GOLD, *g.lathe([(0, -0.045), (0.045, 0), (0, 0.045)], n=10,
                                cx=sx * (hw - 0.045), cy=-sd * 0.46, cz=z0 + 0.83), piece="pinnacles")
    # Tall panelled Gothic back with pointed arch tracery frame & gilded mitre emblem
    canopy_z = max(z0 + 1.55, h * 0.66)
    m.add(sw.BELIAN, *g.box(-hw, sd * 0.36, z0, hw, sd * 0.50, canopy_z), piece="throne back")
    m.add(CRIMSON, *g.box(-hw + 0.12, sd * 0.32, z0 + 0.56, hw - 0.12, sd * 0.38, canopy_z - 0.22),
          piece="back tapestry")
    # pointed Gothic arch frame over tapestry
    back_h = max(0.5, canopy_z - 0.22 - (z0 + 0.56))
    arch_o = affinity.translate(g.arch_poly(w * 0.82, back_h, kind="pointed", n=14), 0.0, z0 + 0.56)
    arch_i = _clean(arch_o.buffer(-0.055, join_style=2))
    g.add_poly_y(m, sw.GOLD, _clean(arch_o.difference(arch_i)), sd * 0.28, sd * 0.35, piece="gothic tracery")
    # gilded emblem cross on tapestry
    cr_b = _clean(affinity.translate(g.cross_poly(min(0.45, back_h * 0.42), 0.036, style="latin"),
                                     0.0, z0 + 0.56 + back_h * 0.32))
    g.add_poly_y(m, sw.GOLD, cr_b, sd * 0.27, sd * 0.33, piece="gothic tracery")
    # Four slender turned canopy posts with moulded collars & Gothic front arch spandrel
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(ds.WOOD, *g.cyl((sx * (hw - 0.05), sy * (sd * 0.44), z0 + 0.76 if sy < 0 else z0),
                                  (sx * (hw - 0.05), sy * (sd * 0.44), canopy_z), 0.038, n=10), piece="canopy posts")
            m.add(sw.GOLD, *g.torus((sx * (hw - 0.05), sy * (sd * 0.44), canopy_z - 0.08), (0, 0, 1),
                                    0.048, 0.014, n1=10, n2=5), piece="pinnacles")
    # Carved canopy cornice with crimson valance, ribbed crocketed spirelet & corner pinnacles
    m.add(sw.BELIAN, *g.box(-hw - 0.10, -sd * 0.58, canopy_z, hw + 0.10, sd * 0.58, canopy_z + 0.18),
          piece="canopy hood")
    m.add(CRIMSON, *g.box(-hw - 0.04, -sd * 0.54, canopy_z - 0.12, hw + 0.04, sd * 0.54, canopy_z),
          piece="back tapestry")
    spire_h = max(0.35, h - canopy_z - 0.18)
    m.add(ds.WOOD_DARK, *g.prism_n(0.0, 0.0, canopy_z + 0.18, canopy_z + 0.18 + spire_h * 0.78,
                                   max(hw, sd * 0.52) * 0.98, 0.03, n=4, phase=math.pi / 4.0), piece="spire canopy")
    # gilded corner ribs & crockets climbing spire
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(sw.GOLD, *g.prism_n(sx * hw, sy * sd * 0.50, canopy_z + 0.18, canopy_z + 0.18 + spire_h * 0.44,
                                      0.052, 0.008, n=4), piece="pinnacles")
            m.add(sw.GOLD, *g.cyl((sx * hw * 0.68, sy * sd * 0.36, canopy_z + 0.20),
                                  (0.0, 0.0, canopy_z + 0.18 + spire_h * 0.78), 0.018, 0.008, n=6), piece="pinnacles")
    cr_z = canopy_z + 0.18 + spire_h * 0.76
    cr = _clean(affinity.translate(g.cross_poly(max(0.22, spire_h * 0.30), 0.034, style="latin"), 0.0, cr_z))
    g.add_poly_y(m, sw.GOLD, cr, -0.02, 0.02, piece="spire cross")


# =========================================================================== #7: Confessional booth (ground)
def _ch_confessional(m: ds._Mesh, v):
    w, d, h, bays = v["width"], v["depth"], v["height"], int(round(v["bays"]))
    hw, hd = w * 0.5, d * 0.5
    # Floor plinth & main back wall + roof cornice
    m.add(sw.BELIAN, *g.box(-hw, -hd, 0.0, hw, hd, 0.08), piece="base")
    m.add(sw.BELIAN, *g.box(-hw, hd - 0.07, 0.08, hw, hd, h - 0.16), piece="back wall")
    m.add(ds.WOOD_DARK, *g.box(-hw - 0.06, -hd - 0.06, h - 0.16, hw + 0.06, hd + 0.06, h), piece="cornice")
    # Partition walls dividing bays
    bay_w = w / bays
    for i in range(bays + 1):
        x = -hw + i * bay_w
        m.add(sw.BELIAN, *g.box(x - 0.035, -hd, 0.08, x + 0.035, hd, h - 0.16), piece="partitions")
        if 0 < i < bays:
            # Pierced confession grille between priest and penitent
            g.add_lattice(m, ds.BRASS, x - 0.042, x + 0.042, 0.95, 1.38, -0.18, 0.18, nx=2, nz=4, bar=0.014,
                          style="grid", piece="grilles")
    # Central (or left if 2 bays) priest door + penitent bays with curtains & kneelers
    priest_idx = 1 if bays == 3 else 0
    for i in range(bays):
        xa = -hw + i * bay_w + 0.04
        xb = -hw + (i + 1) * bay_w - 0.04
        cx = 0.5 * (xa + xb)
        if i == priest_idx:
            # Full panelled priest door & small gable crest
            m.add(ds.WOOD, *g.box(xa, -hd, 0.08, xb, -hd + 0.055, h - 0.22), piece="priest door")
            m.add(sw.TIMBER_LIGHT, *g.box(xa + 0.08, -hd - 0.015, 0.24, xb - 0.08, -hd + 0.01, h * 0.45),
                  piece="door panels")
            m.add(sw.TIMBER_LIGHT, *g.box(xa + 0.08, -hd - 0.015, h * 0.52, xb - 0.08, -hd + 0.01, h - 0.36),
                  piece="door panels")
            ped = Polygon([(xa - 0.06, h), (xb + 0.06, h), (cx, h + 0.32)])
            g.add_poly_y(m, sw.BELIAN, ped, -hd - 0.04, -hd + 0.08, piece="crest gable")
            cr = _clean(affinity.translate(g.cross_poly(0.24, 0.03, style="latin"), cx, h + 0.28))
            g.add_poly_y(m, sw.GOLD, cr, -hd, -hd + 0.04, piece="crest cross")
        else:
            # Crimson hanging curtain + kneeler bench inside
            m.add(CRIMSON, *g.box(xa, -hd + 0.02, 0.22, xb, -hd + 0.07, h - 0.26), piece="curtains")
            m.add(ds.WOOD, *g.box(xa + 0.04, -0.15, 0.08, xb - 0.04, 0.24, 0.22), piece="kneelers")


# =========================================================================== #8: Holy-water wall stoup (facade)
def _ch_holy_water_stoup(m: ds._Mesh, v):
    w, h, reach = v["width"], v["height"], v["reach"]
    hw = w * 0.5
    # Pointed stone wall backplate (width w, y in [-0.06, 0])
    plate = g.arch_poly(w, h, kind="pointed", n=20)
    g.add_poly_y(m, ds.STONE, plate, -0.055, 0.0, piece="backplate")
    inner_p = _clean(plate.buffer(-max(0.035, w * 0.09), join_style=2))
    if not inner_p.is_empty:
        g.add_poly_y(m, MARBLE, inner_p, -0.075, -0.04, piece="recessed panel")
    # Small brass cross above basin
    cr_h = min(0.28, h * 0.26)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.024, cr_h * 0.16), style="latin"), 0.0, h * 0.62))
    g.add_poly_y(m, ds.BRASS, cr, -0.10, -0.065, piece="wall cross")
    # Carved corbel bracket under the basin
    bz = h * 0.44
    bw = min(w * 0.72, reach * 1.65)
    corb = Polygon([(0.0, h * 0.08), (-reach * 0.55, bz - 0.06), (0.0, bz - 0.06)])
    g.add_poly_x(m, sw.GRANITE, corb, -bw * 0.22, bw * 0.22, piece="corbel bracket")
    # Fluted half-bowl scallop shell basin projecting to y = -reach
    r_out = min(bw * 0.5, reach)
    r_in = r_out * 0.78
    bh = max(0.11, reach * 0.42)
    a = np.linspace(math.pi, 2.0 * math.pi, 17)
    outer_pts = [(0.0, 0.0)] + [(r_out * math.cos(t), r_out * math.sin(t)) for t in a]
    shell_poly = _clean(Polygon(outer_pts))
    g.add_poly_z(m, MARBLE, shell_poly, bz - bh * 0.5, bz + 0.02, piece="shell rim")
    # Lower tapering bowl ribs (kept strictly at y <= 0)
    r_flute = max(0.014, min(r_out * 0.09, reach * 0.12))
    for k in range(7):
        ang = math.pi + 0.22 + (math.pi - 0.44) * k / 6.0
        p0 = (r_out * 0.25 * math.cos(ang), min(-r_flute * 1.25, r_out * 0.25 * math.sin(ang)), bz - bh)
        p1 = (r_out * 0.90 * math.cos(ang), min(-r_flute * 1.25, r_out * 0.90 * math.sin(ang)), bz - 0.02)
        m.add(ds.STONE, *g.cyl(p0, p1, r_flute, n=8), piece="shell flutes")
    # Holy water surface disc inside basin
    w_pts = [(0.0, -0.01)] + [(r_in * math.cos(t), r_in * math.sin(t)) for t in a]
    g.add_poly_z(m, WATER_BLUE, _clean(Polygon(w_pts)), bz - 0.015, bz + 0.012, piece="holy water")


# =========================================================================== #9: Side altar with niche (facade)
def _ch_side_altar_niche(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    hw = w * 0.5
    altar_h = 0.96
    # Altar base & mensa slab (all y <= 0)
    m.add(sw.GRANITE, *g.box(-hw * 0.94, -d, 0.0, hw * 0.94, 0.0, 0.10), piece="altar plinth")
    m.add(ds.STONE, *g.box(-hw * 0.88, -d * 0.90, 0.10, hw * 0.88, 0.0, altar_h - 0.08), piece="altar body")
    m.add(CRIMSON, *g.box(-hw * 0.72, -d * 0.93, 0.22, hw * 0.72, -d * 0.88, altar_h - 0.16), piece="altar frontal")
    m.add(MARBLE, *g.box(-hw, -d * 1.02, altar_h - 0.08, hw, 0.0, altar_h), piece="mensa slab")
    # Gradine shelf & candlesticks
    m.add(ds.STONE, *g.box(-hw * 0.90, -d * 0.42, altar_h, hw * 0.90, 0.0, altar_h + 0.14), piece="gradine")
    for sx in (-1.0, 1.0):
        cx = sx * hw * 0.68
        m.add(ds.BRASS, *g.cyl((cx, -d * 0.22, altar_h + 0.14), (cx, -d * 0.22, altar_h + 0.46), 0.032, 0.018, n=10),
              piece="candlesticks")
        m.add(WAX, *g.cyl((cx, -d * 0.22, altar_h + 0.46), (cx, -d * 0.22, altar_h + 0.68), 0.018, n=8), piece="candles")
    # Recessed pointed-arch statue niche rising above the altar
    nz0 = altar_h + 0.14
    nh = max(1.1, h - nz0)
    nw = w * 0.62
    niche_d = min(d * 0.62, 0.36)
    outer_n = sbox(-nw * 0.5 - 0.14, nz0, nw * 0.5 + 0.14, h - 0.22)
    arch_n = affinity.translate(g.arch_poly(nw, nh - 0.32, kind="pointed", n=18), 0.0, nz0 + 0.08)
    g.add_poly_y(m, ds.STONE, _clean(outer_n.difference(arch_n)), -niche_d, 0.0, piece="niche surround")
    g.add_poly_y(m, sw.LIME_WHITE, arch_n, -0.04, 0.0, piece="niche back")
    # Empty statue corbel plinth inside niche
    pr_lo = min(nw * 0.16, niche_d * 0.36)
    pr_hi = min(nw * 0.22, niche_d * 0.42)
    m.add(MARBLE, *g.prism_n(0.0, -niche_d * 0.50, nz0 + 0.08, nz0 + 0.26, pr_lo, pr_hi, n=6),
          piece="statue plinth")
    # Flanking pinnacled pilasters & canopy gable
    pin_r = min(0.065, niche_d * 0.44)
    for sx in (-1.0, 1.0):
        px = sx * (nw * 0.5 + 0.14)
        m.add(sw.GRANITE, *g.box(px - 0.06, -niche_d - 0.06, nz0, px + 0.06, 0.0, h - 0.18), piece="niche piers")
        m.add(sw.GOLD, *g.prism_n(px, -niche_d * 0.52, h - 0.18, h + 0.22, pin_r, 0.01, n=4), piece="pinnacles")
    gab = Polygon([(-nw * 0.5 - 0.20, h - 0.26), (nw * 0.5 + 0.20, h - 0.26), (0.0, h + 0.24)])
    g.add_poly_y(m, ds.STONE, gab, -niche_d - 0.05, 0.0, piece="canopy gable")


# =========================================================================== #10: Stations of the Cross (facade)
def _ch_stations_cross(m: ds._Mesh, v):
    w, h, count = v["width"], v["height"], int(round(v["count"]))
    hw = w * 0.5
    slot = w / max(1, count)
    pw = min(slot * 0.78, h * 0.75)
    pd = min(0.09, max(0.045, pw * 0.12))
    for i in range(count):
        cx = -hw + slot * (i + 0.5)
        frame_h = h * 0.80
        # Moulded Gothic timber frame (all y <= 0)
        outer = affinity.translate(g.arch_poly(pw, frame_h, kind="pointed", n=14), cx, h * 0.08)
        inner = _clean(outer.buffer(-max(0.025, pw * 0.12), join_style=2))
        g.add_poly_y(m, sw.BELIAN, _clean(outer.difference(inner)), -pd, 0.0, piece="panel frames")
        g.add_poly_y(m, ds.STONE, inner, -pd * 0.45, 0.0, piece="relief plaques")
        # Raised relief silhouette inside plaque
        m.add(sw.TERRACOTTA, *g.box(cx - pw * 0.22, -pd * 0.65, h * 0.22, cx + pw * 0.22, -pd * 0.42, h * 0.58),
              piece="carved scenes")
        # Roman numeral brass plate below
        m.add(ds.BRASS, *g.box(cx - pw * 0.28, -pd * 0.85, 0.0, cx + pw * 0.28, 0.0, h * 0.08),
              piece="numeral plates")
        # Small cross on apex
        cr_h = h * 0.15
        cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.018, cr_h * 0.16), style="latin"),
                                       cx, h * 0.08 + frame_h - 0.02))
        g.add_poly_y(m, sw.GOLD, cr, -pd * 0.82, -pd * 0.18, piece="apex crosses")


# =========================================================================== #11: Tabernacle (ground)
def _ch_tabernacle(m: ds._Mesh, v):
    w, h, pl = v["width"], v["height"], v["plinth"]
    hw = w * 0.5
    hd = w * 0.42
    z0 = 0.0
    if pl > 0.01:
        m.add(MARBLE, *g.box(-hw * 1.25, -hd * 1.25, 0.0, hw * 1.25, hd * 1.25, pl * 0.18), piece="plinth base")
        m.add(ds.STONE, *g.box(-hw * 1.08, -hd * 1.08, pl * 0.18, hw * 1.08, hd * 1.08, pl), piece="plinth shaft")
        z0 = pl
    box_h = h * 0.62
    # Main gilded brass safe
    m.add(ds.BRASS, *g.box(-hw, -hd, z0, hw, hd, z0 + box_h), piece="safe body")
    # Corner colonnettes
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(sw.GOLD, *g.cyl((sx * hw, sy * hd, z0), (sx * hw, sy * hd, z0 + box_h), w * 0.055, n=10),
                  piece="colonnettes")
    # Embossed double doors & cross relief on front (-y)
    m.add(sw.GOLD, *g.box(-hw * 0.78, -hd - 0.025, z0 + 0.06, -0.008, -hd + 0.01, z0 + box_h - 0.06),
          piece="tabernacle doors")
    m.add(sw.GOLD, *g.box(0.008, -hd - 0.025, z0 + 0.06, hw * 0.78, -hd + 0.01, z0 + box_h - 0.06),
          piece="tabernacle doors")
    cr_h = box_h * 0.55
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.018, w * 0.06), style="latin"),
                                   0.0, z0 + box_h * 0.22))
    g.add_poly_y(m, CRIMSON, cr, -hd - 0.042, -hd - 0.02, piece="door cross")
    # Moulded cornice, fluted dome & orb-cross
    m.add(ds.BRASS, *g.box(-hw * 1.12, -hd * 1.12, z0 + box_h, hw * 1.12, hd * 1.12, z0 + box_h + 0.06),
          piece="cornice")
    dome_z = z0 + box_h + 0.06
    dome_h = h * 0.24
    g.add_dome(m, sw.GOLD, hw * 0.85, dome_h, z0=dome_z, kind="bell", n=20, ribs=8, rib_col=ds.BRASS, piece="dome")
    cr_top = _clean(affinity.translate(g.cross_poly(h * 0.16, max(0.016, w * 0.045), style="latin"),
                                       0.0, dome_z + dome_h - 0.01))
    g.add_poly_y(m, sw.GOLD, cr_top, -0.016, 0.016, piece="finial cross")


# =========================================================================== #12: Votive candle stand (ground)
def _ch_votive_stand(m: ds._Mesh, v):
    w, h, rows, cups = v["width"], v["height"], int(round(v["rows"])), int(round(v["cups"]))
    hw = w * 0.5
    d = max(0.36, 0.10 * rows + 0.16)
    hd = d * 0.5
    tray_z = h * 0.54
    # Cast-iron side legs & stretcher bars
    for sx in (-1.0, 1.0):
        px = sx * (hw - 0.06)
        m.add(sw.CAST_IRON, *g.cyl((px, -hd, 0.0), (px, -hd * 0.65, tray_z), 0.024, n=8), piece="frame legs")
        m.add(sw.CAST_IRON, *g.cyl((px, hd, 0.0), (px, hd * 0.65, h * 0.90), 0.024, n=8), piece="frame legs")
        m.add(sw.CAST_IRON, *g.box(px - 0.025, -hd, 0.0, px + 0.025, hd, 0.04), piece="base feet")
    m.add(sw.CAST_IRON, *g.box(-hw + 0.04, -0.02, 0.22, hw - 0.04, 0.02, 0.26), piece="stretcher")
    # Sand tray & brass offering coin box
    m.add(ds.DARK, *g.box(-hw, -hd * 0.72, tray_z - 0.07, hw, hd * 0.72, tray_z), piece="sand tray")
    m.add(ds.BRASS, *g.box(-0.14, -hd * 0.58, 0.26, 0.14, -hd * 0.18, tray_z - 0.07), piece="offering box")
    # Tiered candle bars & brass votive cups with glowing flames
    for r in range(rows):
        frac = r / max(1, rows - 1) if rows > 1 else 0.5
        ry = -hd * 0.55 + d * 0.58 * frac
        rz = tray_z + 0.05 + (h * 0.88 - tray_z - 0.05) * frac
        m.add(sw.CAST_IRON, *g.box(-hw, ry - 0.02, rz - 0.025, hw, ry + 0.02, rz), piece="tier rails")
        for c in range(cups):
            cx = -hw + 0.06 + (w - 0.12) * (c + 0.5) / max(1, cups)
            cr = min(0.024, (w - 0.12) / (cups * 2.8))
            m.add(ds.BRASS, *g.cyl((cx, ry, rz), (cx, ry, rz + 0.04), cr * 0.8, cr, n=8), piece="candle cups")
            m.add(WAX, *g.cyl((cx, ry, rz + 0.04), (cx, ry, rz + 0.095), cr * 0.65, n=8), piece="votive candles")
            m.add(FLAME, *g.cyl((cx, ry, rz + 0.095), (cx, ry, rz + 0.125), cr * 0.42, 0.002, n=6), piece="flames")
    # Rear cross crest
    cr = _clean(affinity.translate(g.cross_poly(0.28, 0.032, style="latin"), 0.0, h * 0.88))
    g.add_poly_y(m, sw.GOLD, cr, hd * 0.62, hd * 0.68, piece="crest cross")


# =========================================================================== #13: Baldacchino / altar canopy (ground)
def _ch_baldacchino(m: ds._Mesh, v):
    w, h, dome_h = v["width"], v["height"], v["dome"]
    hw = w * 0.5
    pl_h = min(0.85, h * 0.14)
    ent_h = min(0.65, h * 0.11)
    dome_h = min(dome_h, h * 0.34)
    col_z1 = max(pl_h + 1.5, h - dome_h - ent_h - 0.45)
    col_r = max(0.12, w * 0.055)
    # Four corner plinths, fluted columns & capitals
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cx, cy = sx * (hw - col_r * 1.4), sy * (hw - col_r * 1.4)
            m.add(sw.GRANITE, *g.box(cx - col_r * 1.7, cy - col_r * 1.7, 0.0,
                                     cx + col_r * 1.7, cy + col_r * 1.7, pl_h), piece="column plinths")
            # Twisted / ringed column shaft
            m.add(MARBLE, *g.cyl((cx, cy, pl_h), (cx, cy, col_z1), col_r, col_r * 0.88, n=14), piece="columns")
            for k in range(3):
                rz = pl_h + (col_z1 - pl_h) * (0.25 + 0.25 * k)
                m.add(sw.GOLD, *g.torus((cx, cy, rz), (0, 0, 1), col_r * 0.96, col_r * 0.18, n1=14, n2=6),
                      piece="column rings")
            m.add(sw.GOLD, *g.cyl((cx, cy, col_z1 - 0.18), (cx, cy, col_z1), col_r * 0.95, col_r * 1.55, n=12),
                  piece="capitals")
    # Four arched fascia beams, overhanging entablature cornice, hanging gold tassels & baroque corner scroll ribs
    m.add(ds.STONE, *g.box(-hw - 0.12, -hw - 0.12, col_z1, hw + 0.12, hw + 0.12, col_z1 + ent_h), piece="entablature")
    m.add(CRIMSON, *g.box(-hw + 0.04, -hw + 0.04, col_z1 - 0.20, hw - 0.04, hw - 0.04, col_z1), piece="valence")
    # gilded hanging valance tassels along all 4 sides
    n_tas = max(5, int(round(w / 0.45)))
    for i in range(n_tas):
        off = -hw + 0.20 + (w - 0.40) * i / max(1, n_tas - 1)
        for sgn in (-1.0, 1.0):
            m.add(sw.GOLD, *g.cyl((off, sgn * (hw - 0.03), col_z1 - 0.20),
                                  (off, sgn * (hw - 0.03), col_z1 - 0.32), 0.028, 0.008, n=6), piece="tassels")
            m.add(sw.GOLD, *g.cyl((sgn * (hw - 0.03), off, col_z1 - 0.20),
                                  (sgn * (hw - 0.03), off, col_z1 - 0.32), 0.028, 0.008, n=6), piece="tassels")
    m.add(sw.GOLD, *g.box(-hw - 0.20, -hw - 0.20, col_z1 + ent_h - 0.08, hw + 0.20, hw + 0.20, col_z1 + ent_h + 0.06),
          piece="cornice trim")
    # Ribbed copper dome + 4 sweeping baroque corner volute scroll ribs + corner urn finials + lantern cupola + cross
    dz = col_z1 + ent_h + 0.06
    g.add_dome(m, sw.COPPER, hw * 0.88, dome_h, z0=dz, kind="bell", n=24, ribs=8, rib_col=sw.GOLD, piece="canopy dome")
    lan_z = dz + dome_h - 0.04
    lan_h = max(0.32, dome_h * 0.26)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cx, cy = sx * hw * 0.96, sy * hw * 0.96
            # corner gilded finial urn
            m.add(sw.GOLD, *g.lathe([(0, 0), (0.14, 0), (0.09, 0.14), (0.16, 0.32), (0.08, 0.46), (0, 0.58)],
                                    n=10, cx=cx, cy=cy, cz=dz), piece="corner finials")
            # sweeping baroque S-scroll rib arching from corner cornice to dome lantern
            spts = [
                (cx * 0.92, cy * 0.92, dz + 0.12),
                (cx * 0.72, cy * 0.72, dz + dome_h * 0.56),
                (cx * 0.36, cy * 0.36, dz + dome_h * 0.82),
                (sx * hw * 0.18, sy * hw * 0.18, lan_z + 0.08),
            ]
            m.add(ds.BRASS, *g.pipe(spts, max(0.045, w * 0.018), n=8), piece="scroll ribs")
    m.add(ds.BRASS, *g.prism_n(0.0, 0.0, lan_z, lan_z + lan_h, hw * 0.20, hw * 0.14, n=8), piece="lantern")
    cr_h = max(0.42, h * 0.11)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.035, cr_h * 0.14), style="latin"),
                                   0.0, lan_z + lan_h - 0.02))
    g.add_poly_y(m, sw.GOLD, cr, -0.025, 0.025, piece="finial cross")


# =========================================================================== catalogue & registration
DESIGNS = (
    ds.Design("cross_latin", KIND, "Latin cross", "ground",
              "Plain chamfered stone Latin cross with a brass crossing boss standing on a stepped granite plinth.",
              (_P("height", "Height", 1.6, 0.5, 6.0), _P("thick", "Thickness", 0.14, 0.05, 0.5, step=0.01),
               _P("steps", "Base steps", 3, 1, 5, step=1, unit="", decimals=0))),
    ds.Design("cross_celtic", KIND, "Celtic cross", "ground",
              "Celtic stone cross with a carved nimbus ring round the crossing, raised shaft relief and stepped base.",
              (_P("height", "Height", 1.8, 0.6, 6.0), _P("thick", "Thickness", 0.14, 0.05, 0.5, step=0.01),
               _P("steps", "Base steps", 2, 1, 4, step=1, unit="", decimals=0))),
    ds.Design("cross_maltese", KIND, "Maltese cross", "ground",
              "Maltese cross of four flared V-notched arms with brass ribs and medallion on an octagonal pedestal.",
              (_P("height", "Height", 1.5, 0.5, 5.0), _P("thick", "Thickness", 0.14, 0.05, 0.45, step=0.01),
               _P("steps", "Base steps", 2, 1, 4, step=1, unit="", decimals=0))),
    ds.Design("cross_motif", KIND, "Sarawak cross", "ground",
              "Belian timber cross whose arm ends curl like Orang Ulu aso scrolls with painted bosses on granite.",
              (_P("height", "Height", 1.8, 0.6, 6.0), _P("thick", "Thickness", 0.14, 0.05, 0.5, step=0.01),
               _P("steps", "Base steps", 2, 1, 4, step=1, unit="", decimals=0))),
    ds.Design("window_flower_six", KIND, "Six-petal rose window", "wall",
              "Round church rose window with six stone petal lights, spandrel oculi and stained glass.",
              (_P("width", "Width", 2.0, 0.8, 6.0), _P("height", "Height", 2.0, 0.8, 6.0),
               _P("depth", "Push in", 0.3, 0.08, 0.8, step=0.05))),
    ds.Design("window_flower_twelve", KIND, "Twelve-petal rose window", "wall",
              "Large rose window with twelve radiating petal lights, an outer ring of twelve oculi and stained glass.",
              (_P("width", "Width", 2.8, 1.0, 7.0), _P("height", "Height", 2.8, 1.0, 7.0),
               _P("depth", "Push in", 0.32, 0.08, 0.8, step=0.05))),
    ds.Design("window_star", KIND, "Eight-star rose window", "wall",
              "Round rose window with pointed star stone tracery, spandrel circles and jewel-toned stained glass.",
              (_P("width", "Width", 2.4, 0.8, 6.5), _P("height", "Height", 2.4, 0.8, 6.5),
               _P("depth", "Push in", 0.3, 0.08, 0.8, step=0.05),
               _P("points", "Star points", 8, 6, 12, step=1, unit="", decimals=0))),
    ds.Design("ch_memorial_tablet", KIND, "Wall memorial tablet", "facade",
              "Classical stone wall memorial plaque with side pilasters, pediment cap, apron bracket and brass lettering.",
              (_P("width", "Width", 0.9, 0.4, 1.6), _P("height", "Height", 1.3, 0.5, 2.0),
               _P("depth", "Projection", 0.14, 0.06, 0.28, step=0.02))),
    ds.Design("ch_choir_stalls", KIND, "Choir stalls", "ground",
              "Two facing tiered timber choir stall banks with panelled desks, poppy-head ends and tall canopied backs.",
              (_P("length", "Length", 4.0, 2.0, 8.0, step=0.25),
               _P("tiers", "Seat tiers", 2, 1, 3, step=1, unit="", decimals=0),
               _P("height", "Back height", 2.2, 1.2, 3.5), _P("gap", "Aisle gap", 2.8, 1.8, 5.0, step=0.2))),
    ds.Design("ch_bellcote", KIND, "Gable bellcote", "facade",
              "Corbelled masonry gable bellcote pierced with pointed bell arches holding bronze bells under a cross.",
              (_P("width", "Width", 1.8, 1.0, 3.5), _P("height", "Height", 3.0, 1.5, 5.0),
               _P("depth", "Thickness", 0.45, 0.2, 0.7, step=0.05),
               _P("bells", "Bells", 2, 1, 3, step=1, unit="", decimals=0))),
    ds.Design("ch_chancel_screen", KIND, "Timber chancel screen", "ground",
              "Carved belian chancel rood screen with panelled dado, open traceried pointed bays and crested cornice.",
              (_P("width", "Width", 7.0, 4.0, 14.0, step=0.5), _P("height", "Height", 3.8, 2.5, 6.0),
               _P("bays", "Bays", 7, 3, 13, step=2, unit="", decimals=0))),
    ds.Design("ch_lychgate", KIND, "Lychgate", "ground",
              "Roofed timber churchyard lychgate on low granite plinth walls with benches, double gates and steep gable.",
              (_P("width", "Width", 3.6, 2.5, 6.0), _P("depth", "Depth", 2.4, 1.5, 4.0),
               _P("eave", "Eave height", 2.4, 2.0, 3.0), _P("pitch", "Roof pitch", 45, 35, 60, step=1, unit="°", decimals=0))),
    ds.Design("ch_bishops_throne", KIND, "Bishop throne", "ground",
              "High-backed cathedral bishop throne on a stepped timber dais under a pinnacled spire canopy.",
              (_P("width", "Width", 1.1, 0.7, 1.6), _P("height", "Height", 3.6, 2.0, 6.0),
               _P("steps", "Dais steps", 2, 0, 3, step=1, unit="", decimals=0))),
    ds.Design("ch_confessional", KIND, "Confessional booth", "ground",
              "Belian timber confessional booth with central priest door, curtained kneeling bays and brass grilles.",
              (_P("width", "Width", 2.4, 1.5, 3.5), _P("depth", "Depth", 1.0, 0.8, 1.4),
               _P("height", "Height", 2.6, 2.2, 3.5), _P("bays", "Bays", 3, 2, 3, step=1, unit="", decimals=0))),
    ds.Design("ch_holy_water_stoup", KIND, "Holy-water wall stoup", "facade",
              "Pointed stone wall plaque and corbel supporting a fluted scallop-shell holy-water basin with brass cross.",
              (_P("width", "Plaque width", 0.8, 0.35, 1.2, step=0.05), _P("height", "Plaque height", 1.1, 0.5, 1.6),
               _P("reach", "Basin reach", 0.36, 0.2, 0.6, step=0.02))),
    ds.Design("ch_side_altar_niche", KIND, "Side altar with niche", "facade",
              "Wall-mounted stone side altar table with frontal and candlesticks below a canopied pointed statue niche.",
              (_P("width", "Width", 1.8, 1.2, 2.5), _P("height", "Height", 3.2, 2.2, 4.5),
               _P("depth", "Altar depth", 0.55, 0.35, 0.8, step=0.05))),
    ds.Design("ch_stations_cross", KIND, "Stations of the Cross", "facade",
              "Row of Gothic-framed Stations of the Cross wall panels with relief scenes, numeral plates and crosses.",
              (_P("width", "Total width", 4.2, 1.2, 10.0, step=0.2), _P("height", "Panel height", 1.1, 0.5, 2.5),
               _P("count", "Panels", 7, 1, 14, step=1, unit="", decimals=0))),
    ds.Design("ch_tabernacle", KIND, "Tabernacle", "ground",
              "Gilded brass church tabernacle with corner colonnettes, embossed double doors, fluted dome and plinth.",
              (_P("width", "Width", 0.65, 0.4, 1.0, step=0.05), _P("height", "Box height", 0.85, 0.5, 1.2, step=0.05),
               _P("plinth", "Plinth height", 0.4, 0.0, 1.4, step=0.1))),
    ds.Design("ch_votive_stand", KIND, "Votive candle stand", "ground",
              "Tiered cast-iron votive candle stand with sand tray, brass offering box and rows of lit candle cups.",
              (_P("width", "Width", 1.2, 0.6, 2.0), _P("height", "Height", 1.15, 0.9, 1.5, step=0.05),
               _P("rows", "Tier rows", 4, 2, 6, step=1, unit="", decimals=0),
               _P("cups", "Cups per row", 10, 6, 16, step=1, unit="", decimals=0))),
    ds.Design("ch_baldacchino", KIND, "Altar canopy", "ground",
              "Freestanding baldacchino canopy on four marble columns with crimson valence, ribbed copper dome and cross.",
              (_P("width", "Width", 3.8, 2.5, 6.0), _P("height", "Height", 6.5, 4.0, 10.0),
               _P("dome", "Dome rise", 1.6, 0.8, 3.0))),
)

BUILDERS = {
    "cross_latin": _cross_latin,
    "cross_celtic": _cross_celtic,
    "cross_maltese": _cross_maltese,
    "cross_motif": _cross_motif,
    "window_flower_six": _window_flower_six,
    "window_flower_twelve": _window_flower_twelve,
    "window_star": _window_star,
    "ch_memorial_tablet": _ch_memorial_tablet,
    "ch_choir_stalls": _ch_choir_stalls,
    "ch_bellcote": _ch_bellcote,
    "ch_chancel_screen": _ch_chancel_screen,
    "ch_lychgate": _ch_lychgate,
    "ch_bishops_throne": _ch_bishops_throne,
    "ch_confessional": _ch_confessional,
    "ch_holy_water_stoup": _ch_holy_water_stoup,
    "ch_side_altar_niche": _ch_side_altar_niche,
    "ch_stations_cross": _ch_stations_cross,
    "ch_tabernacle": _ch_tabernacle,
    "ch_votive_stand": _ch_votive_stand,
    "ch_baldacchino": _ch_baldacchino,
}

sw.register(
    DESIGNS,
    BUILDERS,
    round_=("window_flower_six", "window_flower_twelve", "window_star"),
    on_ridge=("cross_latin", "cross_celtic", "cross_maltese", "cross_motif"),
)
