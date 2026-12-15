"""Modern Sarawak civic, waterfront and contemporary architectural pieces, part 1 (items 1-16):
Kuching cat monuments (cat column with hibiscus, cat statue on plinth, KM0 twin-cat monument),
stepped pangkalan batu river landing, boat-roof and hornbill-casque bus shelters, Pintu Gerbang
road gateway arch, viewing tower with flared hat roof, DUN star-plan podium, golden payung
umbrella roof, tiered assembly chamber seating, Darul Hana inclined cable-stay mast, Sarawak
River barrage with radial gates and ship lock, S-curve footbridge, diamond motif screen facade,
and riverside motif railing.

Every solid is closed and faces outwards (using design_sw_geo helpers). Coordinates match
designs.py: x across, y away from front (y <= 0 for facade pieces), z up from bottom-middle."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon, box as sbox
from shapely.ops import unary_union

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
CAT = "Modern"

# Subtle extra colours for modern Sarawak civic structures
WATER_BLUE = (76, 152, 198)
CHARCOAL = (52, 56, 64)
CREAM_STONE = (232, 224, 206)
EXTRA_WORDS = {
    WATER_BLUE: "water",
    CHARCOAL: "dark steel",
    CREAM_STONE: "cream stone",
}


# =========================================================================== shared local helpers
def _add_sitting_cat(m: ds._Mesh, cx: float, cy: float, cz: float, h: float, yaw: float,
                     body_p: str, feature_p: str, collar_p: str, tail_p: str,
                     waving: bool = False, bell_p: str | None = None):
    """Add a stylised Kuching white sitting cat at (cx, cy, cz) facing direction *yaw* (rad, 0 = -y)."""
    # Local coords: +x right, -y front (facing viewer at yaw=0), +z up
    c, s = math.cos(yaw), math.sin(yaw)

    def xform(VF):
        V, F = VF
        V = np.asarray(V, float).copy()
        nx = c * V[:, 0] - s * V[:, 1] + cx
        ny = s * V[:, 0] + c * V[:, 1] + cy
        V[:, 0], V[:, 1], V[:, 2] = nx, ny, V[:, 2] + cz
        return V, F

    # Smooth pear-shaped sitting body with sculpted chest swell
    bh = h * 0.68
    br = h * 0.24
    prof = [
        (0.0, 0.0), (br * 0.94, 0.0), (br * 1.08, bh * 0.18),
        (br * 1.04, bh * 0.36), (br * 0.92, bh * 0.56),
        (br * 0.72, bh * 0.78), (br * 0.48, bh * 0.96), (0.0, bh),
    ]
    m.add(sw.LIME_WHITE, *xform(g.lathe(prof, n=18)), piece=body_p)

    # Haunch flank pads for a natural seated silhouette
    for sx in (-1.0, 1.0):
        hprof = [(0.0, -br * 0.42), (br * 0.48, -br * 0.12), (br * 0.44, br * 0.22), (0.0, br * 0.44)]
        m.add(sw.LIME_WHITE, *xform(g.lathe(hprof, n=12, cx=sx * br * 0.66, cy=br * 0.12, cz=bh * 0.24)),
              piece=body_p)

    # Front legs & paws: optional raised waving right paw (Kuching welcome wave)
    paw_r = h * 0.062
    for sx in (-1.0, 1.0):
        px = sx * br * 0.46
        if waving and sx > 0:
            # Raised welcoming right foreleg & soft curved paw
            arm_pts = [
                (px * 0.85, -br * 0.34, bh * 0.72),
                (px * 1.28, -br * 0.56, bh * 0.88),
                (px * 1.48, -br * 0.68, bh * 1.12),
            ]
            m.add(sw.LIME_WHITE, *xform(g.pipe(arm_pts, [paw_r * 0.82, paw_r * 0.76, paw_r * 0.86], n=10)),
                  piece=body_p)
            pprof = [(0.0, -paw_r * 0.75), (paw_r * 1.05, -paw_r * 0.15), (paw_r * 0.95, paw_r * 0.35),
                     (0.0, paw_r * 0.75)]
            m.add(sw.LIME_WHITE, *xform(g.lathe(pprof, n=10, cx=px * 1.52, cy=-br * 0.70, cz=bh * 1.16)),
                  piece=body_p)
        else:
            m.add(sw.LIME_WHITE, *xform(g.cyl((px, -br * 0.62, paw_r), (px * 0.85, -br * 0.34, bh * 0.72),
                                              paw_r * 0.95, paw_r * 0.74, n=10)), piece=body_p)
            pprof = [(0.0, -paw_r * 0.7), (paw_r * 1.15, -paw_r * 0.2), (paw_r * 1.0, paw_r * 0.4),
                     (0.0, paw_r * 0.7)]
            m.add(sw.LIME_WHITE, *xform(g.lathe(pprof, n=10, cx=px, cy=-br * 0.78, cz=paw_r * 0.75)),
                  piece=body_p)

    # Smooth rounded head + subtle sculpted cheek muzzle
    hr = h * 0.178
    hz = bh + hr * 0.68
    hy = -br * 0.14
    ts = np.linspace(-math.pi / 2, math.pi / 2, 13)
    hprof = [(0.0, -hr)] + [(hr * 1.06 * math.cos(t), hr * math.sin(t)) for t in ts] + [(0.0, hr)]
    m.add(sw.LIME_WHITE, *xform(g.lathe(hprof, n=18, cx=0.0, cy=hy, cz=hz)), piece=body_p)
    # Soft cheek puffs on lower front of face
    for sx in (-1.0, 1.0):
        mprof = [(0.0, -hr * 0.28), (hr * 0.34, 0.0), (0.0, hr * 0.28)]
        m.add(sw.LIME_WHITE, *xform(g.lathe(mprof, n=10, cx=sx * hr * 0.26, cy=hy - hr * 0.78, cz=hz - hr * 0.22)),
              piece=body_p)

    # Pointed triangular ears with neat inner red-accent ear triangles
    ear_h = h * 0.145
    for sx in (-1.0, 1.0):
        p0 = (sx * hr * 0.54, hy + hr * 0.05, hz + hr * 0.60)
        p1 = (sx * hr * 0.84, hy - hr * 0.02, hz + hr * 0.60 + ear_h)
        m.add(sw.LIME_WHITE, *xform(g.cyl(p0, p1, hr * 0.38, 0.0, n=8)), piece=body_p)
        ip0 = (sx * hr * 0.56, hy - hr * 0.10, hz + hr * 0.64)
        ip1 = (sx * hr * 0.78, hy - hr * 0.12, hz + hr * 0.62 + ear_h * 0.76)
        m.add(sw.LACQUER_RED, *xform(g.cyl(ip0, ip1, hr * 0.18, 0.0, n=6)), piece=collar_p)

    # Red collar ring + neat front bow-tie flaps (+ optional golden collar bell)
    m.add(sw.LACQUER_RED, *xform(g.torus((0.0, hy * 0.6, bh * 0.95), (0, 0, 1), br * 0.54, h * 0.026,
                                         n1=18, n2=8)), piece=collar_p)
    for sx in (-1.0, 1.0):
        b0 = (sx * hr * 0.06, hy - br * 0.52, bh * 0.94)
        b1 = (sx * hr * 0.44, hy - br * 0.58, bh * 0.94)
        m.add(sw.LACQUER_RED, *xform(g.cyl(b0, b1, h * 0.018, h * 0.044, n=6)), piece=collar_p)
    if bell_p:
        bprof = [(0.0, -h * 0.036), (h * 0.038, 0.0), (0.0, h * 0.036)]
        m.add(sw.GOLD, *xform(g.lathe(bprof, n=10, cx=0.0, cy=hy - br * 0.62, cz=bh * 0.90)), piece=bell_p)

    # Flush compact eyes, dainty nose button and fine delicate whiskers
    for sx in (-1.0, 1.0):
        ex, ey, ez = sx * hr * 0.36, hy - hr * 0.92, hz + hr * 0.16
        m.add(sw.MOTIF_BLACK, *xform(g.cyl((ex, ey + hr * 0.04, ez), (ex, ey - hr * 0.05, ez),
                                           hr * 0.085, hr * 0.072, n=10)), piece=feature_p)
        # Three delicate sleek whiskers swept gently along each cheek
        for dz in (-0.07, 0.0, 0.07):
            w0 = (sx * hr * 0.44, hy - hr * 0.86, hz - hr * 0.20 + dz * hr)
            w1 = (sx * hr * 0.94, hy - hr * 0.66, hz - hr * 0.23 + dz * hr * 1.35)
            m.add(sw.MOTIF_BLACK, *xform(g.cyl(w0, w1, max(0.004, h * 0.0034), max(0.0025, h * 0.0020), n=6)),
                  piece=feature_p)
    # Dainty nose button
    m.add(sw.MOTIF_BLACK, *xform(g.cyl((0.0, hy - hr * 0.98, hz - hr * 0.08),
                                       (0.0, hy - hr * 1.05, hz - hr * 0.08), hr * 0.08, hr * 0.055, n=8)),
          piece=feature_p)

    # Smooth curled fluffy tail sweeping around right flank
    t_ang = np.linspace(0.0, math.pi * 1.20, 13)
    t_pts = []
    for a in t_ang:
        rr = br * (1.02 + 0.14 * math.sin(a))
        tx = rr * math.sin(a)
        ty = rr * math.cos(a)
        tz = max(h * 0.04, h * (0.05 + 0.10 * (a / (math.pi * 1.20)) ** 1.4))
        t_pts.append((tx, ty, tz))
    r_tail = np.linspace(h * 0.046, h * 0.028, len(t_pts))
    m.add(sw.LIME_WHITE, *xform(g.pipe(t_pts, r_tail, n=10)), piece=tail_p)


def _add_hibiscus(m: ds._Mesh, centre, normal, r: float, petal_p: str, stamen_p: str):
    """Add a 5-petal 3D hibiscus flower centred at *centre* facing outward along *normal*."""
    c = np.asarray(centre, float)
    n = np.asarray(normal, float)
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    u, v, _ = g._basis(n)
    thick = max(0.02, r * 0.14)
    for k in range(5):
        ang = 2.0 * math.pi * k / 5.0
        d = math.cos(ang) * u + math.sin(ang) * v
        t = -math.sin(ang) * u + math.cos(ang) * v
        p0 = c + d * (r * 0.56) + n * (thick * 0.5)
        m.add(sw.LACQUER_RED, *g.obox(p0, d * (r * 0.44), t * (r * 0.32), n * (thick * 0.5)), piece=petal_p)
    # Central golden stamen column + tip pollen bulb
    p_tip = c + n * (r * 0.65)
    m.add(sw.GOLD, *g.cyl(c, p_tip, max(0.015, r * 0.10), max(0.010, r * 0.06), n=8), piece=stamen_p)
    m.add(sw.GOLD, *g.cyl(p_tip - n * (r * 0.08), p_tip + n * (r * 0.10), max(0.025, r * 0.15), n=8), piece=stamen_p)


def _star_polygon(r_out: float, r_in: float, points: int, phase: float = 0.0) -> Polygon:
    pts = []
    n = max(3, int(points))
    for k in range(2 * n):
        a = phase + k * math.pi / n
        r = r_out if k % 2 == 0 else r_in
        pts.append((r * math.cos(a), r * math.sin(a)))
    return Polygon(pts).buffer(0)


# =========================================================================== 1. Cat column with hibiscus
def _cat_column(m: ds._Mesh, v):
    H, dia = v["height"], v["diameter"]
    n_cats, n_fl = int(round(v["cats"])), int(round(v["flowers"]))
    r = dia / 2.0
    plinth_h = max(0.55, min(1.5, H * 0.14))
    plinth_r = max(r * 2.1, r + 0.85)

    # 3-step round granite plinth
    for k in range(3):
        z0 = plinth_h * k / 3.0
        z1 = plinth_h * (k + 1) / 3.0
        rk = plinth_r * (1.0 - 0.14 * k)
        m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, z0, z1, rk, rk * 0.97, n=24), piece="plinth")

    # Main tapered round column shaft
    cap_z = H - max(0.55, dia * 0.65)
    m.add(sw.LIME_WHITE, *g.cyl((0, 0, plinth_h), (0, 0, cap_z), r, r * 0.84, n=24), piece="column shaft")

    # Moulded golden collar bands along shaft
    for frac in (0.04, 0.34, 0.68, 0.96):
        z = plinth_h + (cap_z - plinth_h) * frac
        rf = r * (1.0 - 0.16 * frac)
        m.add(sw.GOLD, *g.torus((0, 0, z), (0, 0, 1), rf * 1.03, max(0.03, r * 0.09), n1=20, n2=8),
              piece="collar rings")

    # Flared lotus capital + crown orb finial
    cap_h = H - cap_z
    cprof = [
        (0.0, 0.0), (r * 0.86, 0.0), (r * 1.32, cap_h * 0.42),
        (r * 1.42, cap_h * 0.58), (r * 0.95, cap_h * 0.72), (0.0, cap_h * 0.74),
    ]
    m.add(CREAM_STONE, *g.lathe(cprof, n=20, cz=cap_z), piece="capital")
    fprof = [
        (0.0, 0.0), (r * 0.36, 0.0), (r * 0.56, cap_h * 0.12),
        (r * 0.48, cap_h * 0.22), (0.0, cap_h * 0.30),
    ]
    m.add(sw.GOLD, *g.lathe(fprof, n=16, cz=cap_z + cap_h * 0.70), piece="crown finial")

    # Ring of stylised sitting cats facing outward around the plinth terrace
    if n_cats > 0:
        cat_h = min(1.35, max(0.55, plinth_r * 0.55))
        cat_r = plinth_r * 0.68
        for k in range(n_cats):
            ang = 2.0 * math.pi * k / n_cats - math.pi / 2.0
            cx, cy = cat_r * math.cos(ang), cat_r * math.sin(ang)
            # yaw=0 faces -y (ang = -pi/2), so yaw = ang + pi/2
            _add_sitting_cat(m, cx, cy, plinth_h, cat_h, ang + math.pi / 2.0,
                             "sitting cats", "cat features", "cat collars", "cat tails")

    # Ring of 5-petal hibiscus sculptures around the upper shaft
    if n_fl > 0:
        fl_z = plinth_h + (cap_z - plinth_h) * 0.78
        rf = r * (1.0 - 0.16 * 0.78)
        fl_r = max(0.18, min(0.55, r * 0.65))
        for k in range(n_fl):
            ang = 2.0 * math.pi * k / n_fl
            nx, ny = math.cos(ang), math.sin(ang)
            _add_hibiscus(m, (rf * nx, rf * ny, fl_z), (nx, ny, 0.0), fl_r,
                          "hibiscus petals", "hibiscus stamens")


# =========================================================================== 2. Cat statue on plinth
def _cat_statue(m: ds._Mesh, v):
    cat_h, pw, ph = v["height"], v["plinth_w"], v["plinth_h"]
    pr = pw / 2.0

    # Stepped octagonal granite plinth with floral kerb, gold moulding & cornice cap
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, ph * 0.22, pr * 1.08, pr * 1.04, n=8, phase=math.pi / 8), piece="plinth")
    m.add(sw.GRANITE, *g.prism_n(0, 0, ph * 0.22, ph * 0.84, pr * 0.84, pr * 0.80, n=8, phase=math.pi / 8),
          piece="plinth")
    m.add(sw.GOLD, *g.prism_n(0, 0, ph * 0.80, ph * 0.86, pr * 0.88, pr * 0.88, n=8, phase=math.pi / 8),
          piece="plinth trim")
    m.add(CREAM_STONE, *g.prism_n(0, 0, ph * 0.86, ph, pr * 0.94, pr * 0.90, n=8, phase=math.pi / 8),
          piece="plinth cap")

    # Sculpted green civic flower-bed ring + 4 corner hibiscus blooms on plinth step
    fol_poly = Point(0, 0).buffer(pr * 1.00, quad_segs=16).difference(Point(0, 0).buffer(pr * 0.80, quad_segs=16))
    g.add_poly_z(m, sw.GLAZED_GREEN, fol_poly, ph * 0.20, ph * 0.30, piece="planter bed")
    fl_r = max(0.11, min(0.24, pw * 0.09))
    for k in range(4):
        ang = math.pi / 4.0 + k * math.pi / 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        _add_hibiscus(m, (ca * pr * 0.90, sa * pr * 0.90, ph * 0.32), (ca * 0.55, sa * 0.55, 0.83),
                      fl_r, "hibiscus blooms", "hibiscus stamens")

    # Brass commemorative plaque with recessed charcoal backing on front face
    pl_w = min(pw * 0.44, 0.92)
    pl_h = min(ph * 0.44, 0.46)
    py = -pr * 0.78
    m.add(CHARCOAL, *g.box(-pl_w / 2 - 0.04, py - 0.03, ph * 0.34, pl_w / 2 + 0.04, py + 0.04, ph * 0.34 + pl_h + 0.04),
          piece="plaque frame")
    m.add(ds.BRASS, *g.box(-pl_w / 2, py - 0.055, ph * 0.36, pl_w / 2, py - 0.01, ph * 0.36 + pl_h), piece="plaque")

    # Main sitting Kuching white cat sculpture with iconic welcoming raised paw & gold bell
    _add_sitting_cat(m, 0.0, 0.0, ph, cat_h, 0.0, "cat body", "eyes and whiskers", "collar", "tail",
                     waving=True, bell_p="collar bell")


# =========================================================================== 3. KM0 monument
def _km0_monument(m: ds._Mesh, v):
    ch, sw_w, dia = v["cat_height"], v["sign_width"], v["plinth_dia"]
    r = dia / 2.0
    base_h = max(0.32, min(0.75, dia * 0.07))

    # Circular paved granite plinth + outer step kerb
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, base_h * 0.5, r, r * 0.99, n=28), piece="plinth")
    m.add(CREAM_STONE, *g.prism_n(0, 0, base_h * 0.5, base_h, r * 0.90, r * 0.89, n=28), piece="paving")

    # 8 perimeter heritage bollards around plinth edge
    bol_h = max(0.45, min(0.85, ch * 0.26))
    for k in range(8):
        ang = math.pi / 8.0 + k * math.pi / 4.0
        bx, by = r * 0.86 * math.cos(ang), r * 0.86 * math.sin(ang)
        m.add(sw.CAST_IRON, *g.cyl((bx, by, base_h), (bx, by, base_h + bol_h), 0.075, 0.06, n=8),
              piece="bollards")
        m.add(sw.GOLD, *g.cyl((bx, by, base_h + bol_h), (bx, by, base_h + bol_h + 0.09), 0.085, 0.04, n=8),
              piece="bollard caps")

    # 8-point compass-rose star inlay on plinth top
    star_big = _star_polygon(r * 0.76, r * 0.28, 4, phase=0.0)
    star_sm = _star_polygon(r * 0.56, r * 0.22, 4, phase=math.pi / 4.0)
    g.add_poly_z(m, sw.GOLD, star_big, base_h, base_h + 0.025, piece="compass inlay")
    g.add_poly_z(m, sw.LACQUER_RED, star_sm, base_h, base_h + 0.020, piece="compass accent")
    m.add(sw.CAST_IRON, *g.torus((0, 0, base_h + 0.015), (0, 0, 1), r * 0.78, 0.03, n1=28, n2=8),
          piece="compass ring")

    # Sign plate held upright between two standing cats + central plinth post
    sign_h = max(0.65, min(ch * 0.45, sw_w * 0.55))
    sign_z0 = base_h + ch * 0.52
    sign_z1 = sign_z0 + sign_h
    sth = 0.09
    m.add(sw.GRANITE, *g.cyl((0.0, 0.0, base_h), (0.0, 0.0, sign_z0), max(0.14, sw_w * 0.07),
                             max(0.10, sw_w * 0.05), n=12), piece="sign post")
    m.add(sw.LACQUER_RED, *g.box(-sw_w / 2, -sth / 2, sign_z0, sw_w / 2, sth / 2, sign_z1), piece="sign plate")
    # Gold border frame around sign + crowning 9-point Sarawak star crest
    fb = max(0.05, sign_h * 0.08)
    m.add(sw.GOLD, *g.box(-sw_w / 2 - fb, -sth * 0.75, sign_z0 - fb, sw_w / 2 + fb, sth * 0.75, sign_z0),
          piece="sign frame")
    m.add(sw.GOLD, *g.box(-sw_w / 2 - fb, -sth * 0.75, sign_z1, sw_w / 2 + fb, sth * 0.75, sign_z1 + fb),
          piece="sign frame")
    m.add(sw.GOLD, *g.box(-sw_w / 2 - fb, -sth * 0.75, sign_z0, -sw_w / 2, sth * 0.75, sign_z1), piece="sign frame")
    m.add(sw.GOLD, *g.box(sw_w / 2, -sth * 0.75, sign_z0, sw_w / 2 + fb, sth * 0.75, sign_z1), piece="sign frame")
    cr_r = max(0.16, min(0.45, sign_h * 0.28))
    cr_star = _star_polygon(cr_r, cr_r * 0.45, 9, phase=math.pi / 2.0)
    cr_star = Polygon([(x, sign_z1 + fb + cr_r * 0.86 + y) for x, y in cr_star.exterior.coords])
    g.add_poly_y(m, sw.GOLD, cr_star, -sth * 0.55, sth * 0.55, piece="sign frame")
    # Raised 3D "KM 0" lettering on both front and back faces
    lz0, lz1 = sign_z0 + sign_h * 0.22, sign_z1 - sign_h * 0.22
    lm = 0.5 * (lz0 + lz1)
    bt = max(0.035, sw_w * 0.032)
    for sy in (-1.0, 1.0):
        yf = sy * (sth / 2 + 0.015)
        # "K" at x ~ -0.34 * sw_w
        kx = -0.34 * sw_w
        m.add(sw.LIME_WHITE, *g.box(kx - bt, yf - 0.015, lz0, kx, yf + 0.015, lz1), piece="lettering")
        m.add(sw.LIME_WHITE, *g.cyl((kx, yf, lm), (kx + sw_w * 0.12, yf, lz1), bt * 0.55, n=6), piece="lettering")
        m.add(sw.LIME_WHITE, *g.cyl((kx, yf, lm), (kx + sw_w * 0.12, yf, lz0), bt * 0.55, n=6), piece="lettering")
        # "M" at x ~ -0.06 * sw_w
        mx = -0.06 * sw_w
        mw = sw_w * 0.18
        m.add(sw.LIME_WHITE, *g.box(mx - mw / 2, yf - 0.015, lz0, mx - mw / 2 + bt, yf + 0.015, lz1), piece="lettering")
        m.add(sw.LIME_WHITE, *g.box(mx + mw / 2 - bt, yf - 0.015, lz0, mx + mw / 2, yf + 0.015, lz1), piece="lettering")
        m.add(sw.LIME_WHITE, *g.cyl((mx - mw / 2 + bt * 0.5, yf, lz1), (mx, yf, lm), bt * 0.55, n=6), piece="lettering")
        m.add(sw.LIME_WHITE, *g.cyl((mx + mw / 2 - bt * 0.5, yf, lz1), (mx, yf, lm), bt * 0.55, n=6), piece="lettering")
        # "0" ring at x ~ +0.28 * sw_w
        ox = 0.28 * sw_w
        m.add(sw.LIME_WHITE, *g.torus((ox, yf, lm), (0, 1, 0), (lz1 - lz0) * 0.42, bt * 0.55, n1=16, n2=6),
              piece="lettering")

    # Two mirrored standing cats holding the left and right edges of the sign
    cat_x = min(r * 0.72, sw_w / 2.0 + ch * 0.26)
    for sx in (-1.0, 1.0):
        cx = sx * cat_x
        br = ch * 0.17
        # Hind legs & paws standing on plinth
        for dy in (-br * 0.5, br * 0.5):
            m.add(sw.LIME_WHITE, *g.cyl((cx, dy, base_h), (cx - sx * br * 0.15, dy * 0.7, base_h + ch * 0.34),
                                        br * 0.38, br * 0.32, n=10), piece="cat statues")
            m.add(sw.LIME_WHITE, *g.cyl((cx - sx * br * 0.25, dy, base_h + br * 0.14),
                                        (cx + sx * br * 0.12, dy, base_h + br * 0.14), br * 0.24, br * 0.28, n=8),
                  piece="cat statues")
        # Upright torso
        tprof = [
            (0.0, 0.0), (br * 0.85, 0.0), (br * 1.06, ch * 0.22),
            (br * 0.82, ch * 0.46), (br * 0.52, ch * 0.56), (0.0, ch * 0.58),
        ]
        m.add(sw.LIME_WHITE, *g.lathe(tprof, n=16, cx=cx - sx * br * 0.12, cy=0.0, cz=base_h + ch * 0.24),
              piece="cat statues")
        # Raised arms reaching inward to grip the sign plate
        for sy in (-1.0, 1.0):
            p0 = (cx - sx * br * 0.22, sy * br * 0.55, base_h + ch * 0.66)
            p1 = (sx * (sw_w / 2.0 + fb * 0.4), sy * sth * 0.65, sign_z0 + sign_h * (0.28 if sy < 0 else 0.72))
            m.add(sw.LIME_WHITE, *g.cyl(p0, p1, br * 0.28, br * 0.22, n=8), piece="cat statues")
        # Head facing forward-inward
        hr = ch * 0.15
        hx = cx - sx * br * 0.22
        hz = base_h + ch * 0.88
        ts = np.linspace(-math.pi / 2, math.pi / 2, 11)
        hprof = [(0.0, -hr)] + [(hr * 1.05 * math.cos(t), hr * math.sin(t)) for t in ts] + [(0.0, hr)]
        m.add(sw.LIME_WHITE, *g.lathe(hprof, n=16, cx=hx, cy=0.0, cz=hz), piece="cat statues")
        # Pointed ears + inner red accent
        for sy in (-1.0, 1.0):
            m.add(sw.LIME_WHITE, *g.cyl((hx, sy * hr * 0.5, hz + hr * 0.55),
                                        (hx, sy * hr * 0.74, hz + hr * 1.46), hr * 0.36, 0.0, n=8),
                  piece="cat statues")
        # Subtle black eyes & nose facing -y (viewer front)
        for ex_o in (-hr * 0.34, hr * 0.34):
            m.add(sw.MOTIF_BLACK, *g.cyl((hx + ex_o, -hr * 0.90, hz + hr * 0.14),
                                         (hx + ex_o, -hr * 1.00, hz + hr * 0.14), hr * 0.085, n=8),
                  piece="cat features")
        m.add(sw.MOTIF_BLACK, *g.cyl((hx, -hr * 0.94, hz - hr * 0.08),
                                     (hx, -hr * 1.04, hz - hr * 0.08), hr * 0.08, n=8), piece="cat features")
        # Red scarf/collar + golden bell
        m.add(sw.LACQUER_RED, *g.torus((hx, 0.0, base_h + ch * 0.76), (0, 0, 1), br * 0.56, ch * 0.024,
                                       n1=16, n2=6), piece="cat collars")
        m.add(sw.GOLD, *g.cyl((hx, -br * 0.54, base_h + ch * 0.71), (hx, -br * 0.64, base_h + ch * 0.71),
                              ch * 0.032, ch * 0.024, n=8), piece="collar bells")
        # Smooth S-curved outward tail
        tail_pts = [
            (cx + sx * br * 0.65, 0.0, base_h + ch * 0.30),
            (cx + sx * br * 1.25, 0.0, base_h + ch * 0.22),
            (cx + sx * br * 1.72, 0.0, base_h + ch * 0.34),
            (cx + sx * br * 1.84, 0.0, base_h + ch * 0.54),
            (cx + sx * br * 1.50, 0.0, base_h + ch * 0.68),
        ]
        m.add(sw.LIME_WHITE, *g.pipe(tail_pts, np.linspace(br * 0.25, br * 0.14, 5), n=8), piece="cat tails")


# =========================================================================== 4. Stepped river landing
def _river_landing(m: ds._Mesh, v):
    W = v["width"]
    n = int(round(v["steps"]))
    riser, tread = v["riser"], v["tread"]
    hw = W / 2.0
    total_h = n * riser
    run = n * tread
    apron_d = max(1.2, tread * 3.0)
    cheek_w = max(0.32, min(0.55, W * 0.08))

    # Stepped concrete stairs running up from riverfront (y=0) to quay (y=run)
    for i in range(n):
        m.add(ds.CONCRETE, *g.box(-hw, i * tread, 0.0, hw, (i + 1) * tread, (i + 1) * riser), piece="steps")
    # Top quay landing apron
    m.add(ds.CONCRETE, *g.box(-hw - cheek_w, run, 0.0, hw + cheek_w, run + apron_d, total_h), piece="quay deck")

    # Stepped masonry cheek walls on both sides + granite coping caps
    wall_h_over = 0.42
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * hw, sx * (hw + cheek_w)))
        for i in range(n):
            z_top = (i + 1) * riser + wall_h_over
            m.add(sw.GRANITE, *g.box(x0, i * tread, 0.0, x1, (i + 1) * tread, z_top), piece="cheek walls")
            m.add(CREAM_STONE, *g.box(x0 - 0.03, i * tread, z_top, x1 + 0.03, (i + 1) * tread, z_top + 0.07),
                  piece="coping")
        # Quay wing parapet
        m.add(sw.GRANITE, *g.box(x0, run, total_h, x1, run + apron_d, total_h + wall_h_over), piece="cheek walls")
        m.add(CREAM_STONE, *g.box(x0 - 0.03, run, total_h + wall_h_over, x1 + 0.03, run + apron_d,
                                  total_h + wall_h_over + 0.07), piece="coping")

    # Steel handrails along the cheek walls (plus central rail if wide >= 6m)
    rail_xs = [-hw - cheek_w / 2.0, hw + cheek_w / 2.0]
    if W >= 6.0:
        rail_xs.append(0.0)
    for rx in rail_xs:
        z_start = riser + (wall_h_over + 0.07 if abs(rx) > hw else 0.0)
        z_end = total_h + (wall_h_over + 0.07 if abs(rx) > hw else 0.0)
        g.add_balustrade(m, ds.STEEL, (rx, tread * 0.5, z_start), (rx, run - tread * 0.5, z_end),
                         h=0.85, spacing=max(1.2, run / 4.0), post_r=0.035, piece="handrails")

    # Mooring bollards on quay corners and timber river fender piles at water edge
    for sx in (-1.0, 1.0):
        bx = sx * (hw + cheek_w * 0.5)
        by = run + apron_d * 0.55
        m.add(sw.CAST_IRON, *g.cyl((bx, by, total_h + wall_h_over + 0.07),
                                   (bx, by, total_h + wall_h_over + 0.52), 0.12, 0.10, n=12), piece="bollards")
        m.add(sw.CAST_IRON, *g.cyl((bx, by, total_h + wall_h_over + 0.46),
                                   (bx, by, total_h + wall_h_over + 0.56), 0.16, 0.15, n=12), piece="bollards")
        # Timber river fender post at bottom edge
        m.add(sw.BELIAN, *g.cyl((sx * (hw + cheek_w * 0.5), -0.18, 0.0),
                                (sx * (hw + cheek_w * 0.5), -0.18, riser + 0.95), 0.11, 0.10, n=10),
              piece="fender posts")


# =========================================================================== 5. Boat-roof bus shelter
def _boat_shelter(m: ds._Mesh, v):
    L, W, H, up = v["length"], v["width"], v["height"], v["upsweep"]
    n_posts = int(round(v["posts"]))
    hl, hw = L / 2.0, W / 2.0

    # Concrete waiting pad
    pad_h = 0.14
    m.add(ds.CONCRETE, *g.box(-hl - 0.25, -hw - 0.15, 0.0, hl + 0.25, hw + 0.15, pad_h), piece="base slab")

    # Slanted support posts along rear + front-setback struts
    eave_z = H - max(0.55, W * 0.30)
    xs = np.linspace(-hl * 0.72, hl * 0.72, max(2, n_posts))
    for x in xs:
        m.add(CHARCOAL, *g.cyl((x, hw * 0.62, pad_h), (x, hw * 0.28, eave_z + 0.08), 0.075, 0.065, n=10),
              piece="posts")
        # Knee strut toward front eave
        m.add(CHARCOAL, *g.cyl((x, hw * 0.42, eave_z - 0.55), (x, -hw * 0.52, eave_z + 0.05), 0.045, n=8),
              piece="struts")
        # Longitudinal top tie beam
    m.add(CHARCOAL, *g.box(-hl * 0.78, hw * 0.20, eave_z - 0.06, hl * 0.78, hw * 0.36, eave_z + 0.08), piece="struts")

    # Upturned penambang boat hull roof lofted along X with pointed upswept ends
    n_sec = 17
    hull_len = L + 0.8 + up * 0.45
    xs_r = np.linspace(-hull_len / 2.0, hull_len / 2.0, n_sec)
    boat_d = W + 0.55
    arch_h = H - eave_z
    thick = 0.09
    rings = []
    for x in xs_r:
        u = abs(x) / (hull_len / 2.0)  # 0 at midship, 1 at prow tip
        beam = max(0.06, (boat_d / 2.0) * math.sqrt(max(0.0, 1.0 - (u ** 2.2) * 0.96)))
        lift = up * (u ** 2.3)
        crown = arch_h * (1.0 - 0.48 * (u ** 1.8))
        ys = np.linspace(-beam, beam, 7)
        top_p, bot_p = [], []
        for y in ys:
            uy = abs(y) / max(beam, 1e-6)
            # Inverted boat hull curve: highest at central keel (uy=0), curving smoothly down to gunwales
            z = eave_z + lift + crown * math.cos(uy * math.pi * 0.48) ** 0.85
            top_p.append([x, y, z + thick])
            bot_p.append([x, y, z])
        rings.append(np.array(top_p + list(reversed(bot_p)), float))
    m.add(sw.TIMBER_LIGHT, *g.loft(rings, closed=False), piece="boat roof")

    # External keel ridge rib + golden prow tips
    keel_pts = [(x, 0.0, eave_z + up * (abs(x) / (hull_len / 2.0)) ** 2.3
                 + arch_h * (1.0 - 0.48 * (abs(x) / (hull_len / 2.0)) ** 1.8) + thick + 0.04) for x in xs_r]
    m.add(sw.BELIAN, *g.pipe(keel_pts, 0.055, n=8), piece="keel ridge")
    for sx in (-1.0, 1.0):
        px = sx * hull_len / 2.0
        pz = eave_z + up + arch_h * 0.52 + thick
        m.add(sw.GOLD, *g.cyl((px, 0.0, pz), (px + sx * 0.28, 0.0, pz + 0.24), 0.065, 0.0, n=8), piece="prow trim")

    # Rear glass windbreak + timber waiting bench
    m.add(ds.GLASS, *g.box(-hl * 0.70, hw * 0.56, pad_h + 0.35, hl * 0.70, hw * 0.62, eave_z - 0.25),
          piece="back screen")
    seat_z = pad_h + 0.46
    m.add(sw.WOOD if hasattr(sw, "WOOD") else ds.WOOD,
          *g.box(-hl * 0.64, hw * 0.05, seat_z - 0.06, hl * 0.64, hw * 0.50, seat_z), piece="bench")
    for sx in (-0.52, 0.0, 0.52):
        m.add(CHARCOAL, *g.box(sx * hl - 0.04, hw * 0.14, pad_h, sx * hl + 0.04, hw * 0.44, seat_z - 0.06),
              piece="posts")


# =========================================================================== 6. Hornbill-casque bus shelter
def _hornbill_shelter(m: ds._Mesh, v):
    L, D, H, upswing = v["length"], v["depth"], v["height"], v["upswing"]
    hl, hd = L / 2.0, D / 2.0
    pad_h = 0.14

    # Waiting platform
    m.add(ds.CONCRETE, *g.box(-hl - 0.2, -hd - 0.15, 0.0, hl + 0.2, hd + 0.2, pad_h), piece="platform")

    # Rear tapered steel cantilever columns
    n_col = max(2, int(round(L / 2.6)) + 1)
    cxs = np.linspace(-hl * 0.78, hl * 0.78, n_col)
    rear_z = H - 0.35
    for x in cxs:
        m.add(CHARCOAL, *g.cyl((x, hd * 0.62, pad_h), (x, hd * 0.54, rear_z), 0.11, 0.085, n=10), piece="columns")
        # Curved cantilever rib under casque roof
        rib_pts = []
        for s in np.linspace(0.0, 1.0, 8):
            ry = hd * 0.60 - s * (D * 1.15)
            rz = rear_z + (H - rear_z) * s + upswing * 0.55 * (s ** 2.4)
            rib_pts.append((x, ry, rz - 0.05))
        m.add(CHARCOAL, *g.pipe(rib_pts, np.linspace(0.065, 0.035, 8), n=8), piece="roof ribs")

    # Sculpted hornbill-casque roof: thin tapering rear tail sweeping forward to a thick curved upturned casque tip
    ny = 12
    ys_t = np.linspace(0.0, 1.0, ny)
    prof_yz = []
    # Top curve from rear (s=0) to front beak tip (s=1)
    top_yz, bot_yz = [], []
    for s in ys_t:
        y = hd * 0.90 - s * (D * 1.45)
        # Hornbill casque silhouette: slender back, dramatic upward curl & bulbous thickness near front tip
        z_bot = rear_z + 0.32 * s + upswing * (s ** 2.6)
        thick = 0.07 + 0.34 * (s ** 2.2) * (1.0 - 0.28 * max(0.0, (s - 0.85) / 0.15))
        # Extra sculpted casque ridge swell near front
        casque_swell = 0.22 * math.exp(-((s - 0.78) / 0.18) ** 2) * (0.4 + 0.6 * min(1.0, upswing))
        top_yz.append((y, z_bot + thick + casque_swell))
        bot_yz.append((y, z_bot))
    prof_poly = Polygon(top_yz + list(reversed(bot_yz))).buffer(0)
    g.add_poly_x(m, sw.LIME_WHITE, prof_poly, -hl, hl, piece="casque roof")

    # Bold red-and-gold Sarawak hornbill beak crest stripe along front upturned nose
    front_top = top_yz[-5:]
    front_bot = [(y, z - 0.08) for y, z in top_yz[-5:]]
    crest_poly = Polygon([(y, z + 0.04) for y, z in front_top] + list(reversed(front_bot))).buffer(0)
    g.add_poly_x(m, sw.LACQUER_RED, crest_poly, -hl - 0.03, hl + 0.03, piece="crest trim")
    # Yellow beak tip highlight
    tip_y, tip_z = top_yz[-1]
    m.add(sw.MOTIF_YELLOW, *g.box(-hl - 0.04, tip_y - 0.06, tip_z - 0.18, hl + 0.04, tip_y + 0.12, tip_z + 0.06),
          piece="beak tip")

    # Rear glazed panel with steel mullion frame, Sarawak gold diamond frieze, slatted bench & bus-stop totem
    gz0, gz1 = pad_h + 0.30, rear_z - 0.20
    m.add(ds.GLASS, *g.box(-hl * 0.76, hd * 0.58, gz0, hl * 0.76, hd * 0.64, gz1),
          piece="back panel")
    m.add(ds.STEEL, *g.box(-hl * 0.78, hd * 0.55, gz0 - 0.04, hl * 0.78, hd * 0.67, gz0 + 0.02), piece="screen frame")
    m.add(ds.STEEL, *g.box(-hl * 0.78, hd * 0.55, gz1 - 0.02, hl * 0.78, hd * 0.67, gz1 + 0.04), piece="screen frame")
    # Golden Sarawak diamond motif frieze along upper glass panel
    n_dia = max(3, int(round(L * 1.3)))
    fz = gz1 - 0.28
    for k in range(n_dia):
        dx = -hl * 0.68 + (hl * 1.36) * (k + 0.5) / n_dia
        dpoly = Polygon([(dx, fz + 0.12), (dx + 0.14, fz), (dx, fz - 0.12), (dx - 0.14, fz)])
        g.add_poly_y(m, sw.GOLD, dpoly, hd * 0.55, hd * 0.67, piece="motif frieze")
    # Slatted timber bench with steel legs & armrests
    bz = pad_h + 0.46
    for s_idx in range(3):
        sy = hd * (0.06 + s_idx * 0.14)
        m.add(sw.TIMBER_LIGHT, *g.box(-hl * 0.68, sy, bz - 0.04, hl * 0.68, sy + 0.11, bz), piece="waiting bench")
    for lx in np.linspace(-hl * 0.60, hl * 0.60, max(2, n_col)):
        m.add(CHARCOAL, *g.box(lx - 0.035, hd * 0.10, pad_h, lx + 0.035, hd * 0.44, bz - 0.04), piece="columns")
        m.add(ds.STEEL, *g.box(lx - 0.025, hd * 0.10, bz, lx + 0.025, hd * 0.44, bz + 0.22), piece="screen frame")
    # Freestanding bus-stop route sign totem at right end of shelter
    tx = hl + 0.02
    ty = -hd * 0.62
    m.add(CHARCOAL, *g.cyl((tx, ty, pad_h), (tx, ty, pad_h + 2.15), 0.045, n=8), piece="columns")
    m.add(sw.LACQUER_RED, *g.cyl((tx, ty - 0.04, pad_h + 2.02), (tx, ty + 0.04, pad_h + 2.02), 0.26, n=14),
          piece="crest trim")
    m.add(sw.GOLD, *g.torus((tx, ty, pad_h + 2.02), (0, 1, 0), 0.26, 0.025, n1=16, n2=6), piece="motif frieze")


# =========================================================================== 7. Road gateway arch (Pintu Gerbang)
def _pintu_gerbang(m: ds._Mesh, v):
    span, H, pw, rise = v["span"], v["height"], v["pylon"], v["arch_rise"]
    px_off = span / 2.0 + pw / 2.0
    hp = pw / 2.0
    base_h = max(0.7, min(2.2, H * 0.16))
    beam_h = max(1.0, min(2.6, H * 0.18))
    beam_z0 = max(H * 0.56, H - beam_h - rise - 0.6)

    # Twin ceremonial pylons with 2-step granite plinths, pilasters, lanterns & 2-tier Malay pavilion caps
    for sx in (-1.0, 1.0):
        cx = sx * px_off
        m.add(sw.GRANITE, *g.box(cx - hp * 1.28, -hp * 1.28, 0.0, cx + hp * 1.28, hp * 1.28, base_h * 0.45),
              piece="pylon bases")
        m.add(sw.GRANITE, *g.box(cx - hp * 1.14, -hp * 1.14, base_h * 0.45, cx + hp * 1.14, hp * 1.14, base_h),
              piece="pylon bases")
        m.add(sw.LIME_WHITE, *g.prism_n(cx, 0.0, base_h, H - 0.6, hp * 1.38, hp * 1.24, n=4, phase=math.pi / 4),
              piece="pylons")
        # Cream-stone corner pilasters & brass lantern sconce on inner pylon face
        for dx in (-1.0, 1.0):
            for dy in (-1.0, 1.0):
                m.add(CREAM_STONE, *g.box(cx + dx * hp * 0.92 - hp * 0.12, dy * hp * 0.92 - hp * 0.12, base_h,
                                          cx + dx * hp * 0.92 + hp * 0.12, dy * hp * 0.92 + hp * 0.12, H - 0.72),
                      piece="pylon pilasters")
        lx = cx - sx * (hp * 1.05)
        lz = base_h + (beam_z0 - base_h) * 0.58
        m.add(ds.LIGHT, *g.cyl((lx, 0.0, lz - 0.25), (lx, 0.0, lz + 0.25), max(0.12, pw * 0.09), max(0.16, pw * 0.12),
                               n=8), piece="pylon lanterns")
        # Red motif bands wrapping each pylon
        for frac in (0.35, 0.68):
            bz = base_h + (H - 0.6 - base_h) * frac
            m.add(sw.LACQUER_RED, *g.box(cx - hp * 1.08, -hp * 1.08, bz, cx + hp * 1.08, hp * 1.08, bz + 0.26),
                  piece="pylon bands")
        # Two-tier flared hipped Malay/Sarawak pavilion cap atop each pylon + turned gold puncak finial
        z_cap = H - 0.6
        t1_h = pw * 0.36
        g.add_hip_roof(m, sw.GLAZED_GREEN, cx, 0.0, z_cap, pw * 1.56, pw * 1.56, t1_h, piece="pylon caps")
        m.add(sw.LIME_WHITE, *g.box(cx - hp * 0.62, -hp * 0.62, z_cap + t1_h * 0.75,
                                    cx + hp * 0.62, hp * 0.62, z_cap + t1_h * 1.18), piece="pylons")
        z_cap2 = z_cap + t1_h * 1.15
        t2_h = pw * 0.32
        g.add_hip_roof(m, sw.GLAZED_GREEN, cx, 0.0, z_cap2, pw * 1.04, pw * 1.04, t2_h, piece="pylon caps")
        fh = max(0.55, pw * 0.45)
        fprof = [(0.0, 0.0), (pw * 0.11, 0.0), (pw * 0.14, fh * 0.22), (pw * 0.07, fh * 0.52), (0.0, fh)]
        m.add(sw.GOLD, *g.lathe(fprof, n=10, cx=cx, cy=0.0, cz=z_cap2 + t2_h - 0.04), piece="central crest")

    # Arched or flat spanning crossbeam + carved gold spandrel brackets
    n_seg = 17
    xs = np.linspace(-span / 2.0 - hp * 0.3, span / 2.0 + hp * 0.3, n_seg)
    top_pts, bot_pts = [], []
    for x in xs:
        u = abs(x) / (span / 2.0 + hp * 0.3)
        arch = rise * max(0.0, 1.0 - u * u)
        bot_pts.append((x, beam_z0 + arch))
        top_pts.append((x, beam_z0 + arch + beam_h * (1.0 + 0.16 * (1.0 - u * u))))
    beam_poly = Polygon(top_pts + list(reversed(bot_pts))).buffer(0)
    g.add_poly_y(m, sw.LIME_WHITE, beam_poly, -hp * 0.58, hp * 0.58, piece="crossbeam")

    # Curved golden knee-brace spandrel brackets under beam ends
    br_l = min(span * 0.16, 2.2)
    for sx in (-1.0, 1.0):
        px_in = sx * (span / 2.0)
        bpts = [
            (px_in, 0.0, beam_z0 - br_l * 0.78),
            (px_in - sx * br_l * 0.36, 0.0, beam_z0 - br_l * 0.26),
            (px_in - sx * br_l, 0.0, beam_z0 + rise * 0.18),
        ]
        m.add(sw.GOLD, *g.pipe(bpts, max(0.09, pw * 0.065), n=8), piece="fascia")

    # Gold cornice fascia strips along top and bottom edges of crossbeam
    top_strip = Polygon([(x, z + 0.16) for x, z in top_pts] + [(x, z - 0.04) for x, z in reversed(top_pts)]).buffer(0)
    bot_strip = Polygon([(x, z + 0.09) for x, z in bot_pts] + [(x, z - 0.09) for x, z in reversed(bot_pts)]).buffer(0)
    g.add_poly_y(m, sw.GOLD, top_strip, -hp * 0.68, hp * 0.68, piece="fascia")
    g.add_poly_y(m, sw.GOLD, bot_strip, -hp * 0.68, hp * 0.68, piece="fascia")

    # Central signboard name panel on both faces + flanking golden medallions + crowning Sarawak star crest
    nw = min(span * 0.56, max(2.8, span * 0.42))
    nz0 = beam_z0 + rise + beam_h * 0.18
    nz1 = beam_z0 + rise + beam_h * 0.96
    m.add(CHARCOAL, *g.box(-nw / 2, -hp * 0.68, nz0, nw / 2, hp * 0.68, nz1), piece="name board")
    m.add(sw.GOLD, *g.box(-nw / 2 - 0.12, -hp * 0.72, nz0 - 0.10, nw / 2 + 0.12, hp * 0.72, nz0), piece="board frame")
    m.add(sw.GOLD, *g.box(-nw / 2 - 0.12, -hp * 0.72, nz1, nw / 2 + 0.12, hp * 0.72, nz1 + 0.10), piece="board frame")
    for sx in (-1.0, 1.0):
        mx = sx * (nw / 2.0 + min(1.2, (span / 2.0 - nw / 2.0) * 0.50))
        if abs(mx) < span / 2.0 - 0.35:
            m.add(sw.GOLD, *g.cyl((mx, -hp * 0.68, 0.5 * (nz0 + nz1)), (mx, hp * 0.68, 0.5 * (nz0 + nz1)),
                                  min(0.45, beam_h * 0.26), n=12), piece="board frame")
    # Central Sarawak 9-point star crest with red shield backing disc atop crossbeam
    cz = beam_z0 + rise + beam_h * 1.16 + 0.16
    cr = max(0.65, min(2.2, beam_h * 0.72))
    m.add(sw.LACQUER_RED, *g.cyl((0.0, -0.10, cz + cr * 0.85), (0.0, 0.10, cz + cr * 0.85), cr * 0.88, n=18),
          piece="pylon bands")
    crest_poly = _star_polygon(cr, cr * 0.44, 9, phase=math.pi / 2.0)
    crest_poly = Polygon([(x, cz + cr * 0.85 + y) for x, y in crest_poly.exterior.coords])
    g.add_poly_y(m, sw.GOLD, crest_poly, -0.18, 0.18, piece="central crest")


# =========================================================================== 8. Viewing tower with flared hat roof
def _viewing_tower(m: ds._Mesh, v):
    H, shaft_d, drum_d = v["height"], v["shaft"], v["drum"]
    sides = int(round(v["sides"]))
    r_sh = shaft_d / 2.0
    r_dr = max(r_sh * 1.35, drum_d / 2.0)

    pod_h = max(1.6, min(4.5, H * 0.11))
    hat_h = max(2.0, min(8.5, H * 0.17))
    drum_h = max(2.6, min(6.5, H * 0.16))
    drum_z0 = H - hat_h - drum_h
    if drum_z0 < pod_h + 2.0:
        drum_z0 = pod_h + 2.0
        drum_h = max(1.8, (H - drum_z0) * 0.48)
        hat_h = max(1.5, H - drum_z0 - drum_h)

    # Stepped polygonal podium base + front entrance canopy
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, pod_h * 0.45, r_sh * 1.75, r_sh * 1.65, n=sides), piece="base podium")
    m.add(CREAM_STONE, *g.prism_n(0, 0, pod_h * 0.45, pod_h, r_sh * 1.48, r_sh * 1.42, n=sides), piece="base podium")
    m.add(sw.LACQUER_RED, *g.box(-r_sh * 0.6, -r_sh * 2.05, pod_h * 0.65, r_sh * 0.6, -r_sh * 1.2, pod_h * 0.82),
          piece="entrance porch")

    # Slender tapered concrete shaft + vertical structural rib fins
    m.add(ds.CONCRETE, *g.prism_n(0, 0, pod_h, drum_z0, r_sh, r_sh * 0.88, n=sides), piece="tower shaft")
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = (ca * r_sh * 0.98, sa * r_sh * 0.98, pod_h)
        p1 = (ca * r_sh * 0.88, sa * r_sh * 0.88, drum_z0)
        m.add(CREAM_STONE, *g.cyl(p0, p1, max(0.08, r_sh * 0.07), max(0.06, r_sh * 0.055), n=6), piece="shaft ribs")

    # Flared corbel bracket cone supporting wider observation drum
    corbel_h = min(2.8, max(0.9, (drum_z0 - pod_h) * 0.22))
    m.add(ds.CONCRETE, *g.prism_n(0, 0, drum_z0 - corbel_h, drum_z0, r_sh * 0.88, r_dr * 0.98, n=sides),
          piece="drum brackets")

    # Observation drum floor slab, glazed window ring, mullions, guardrail & ceiling slab
    m.add(CREAM_STONE, *g.prism_n(0, 0, drum_z0, drum_z0 + 0.45, r_dr * 1.05, r_dr * 1.05, n=sides),
          piece="drum decks")
    m.add(ds.GLASS, *g.prism_n(0, 0, drum_z0 + 0.45, drum_z0 + drum_h - 0.35, r_dr * 0.90, r_dr * 0.92, n=sides),
          piece="drum glazing")
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        ca, sa = math.cos(ang), math.sin(ang)
        m.add(CHARCOAL, *g.cyl((ca * r_dr * 0.92, sa * r_dr * 0.92, drum_z0 + 0.45),
                               (ca * r_dr * 0.94, sa * r_dr * 0.94, drum_z0 + drum_h - 0.35),
                               max(0.06, r_dr * 0.025), n=6), piece="mullions")
    m.add(ds.STEEL, *g.torus((0, 0, drum_z0 + 1.35), (0, 0, 1), r_dr * 1.02, max(0.04, r_dr * 0.015),
                             n1=max(16, sides * 2), n2=6), piece="balustrade")
    m.add(CREAM_STONE, *g.prism_n(0, 0, drum_z0 + drum_h - 0.35, drum_z0 + drum_h, r_dr * 1.06, r_dr * 1.06, n=sides),
          piece="drum decks")

    # Broad flared hat roof (concave shallow swept cone with overhanging upturned eave)
    roof_z0 = drum_z0 + drum_h
    hat_r = r_dr * 1.48
    hat_core_h = hat_h * 0.72
    rprof = [
        (0.0, 0.0), (hat_r, 0.12 * hat_core_h),
        (hat_r * 0.84, 0.24 * hat_core_h),
        (hat_r * 0.56, 0.48 * hat_core_h),
        (hat_r * 0.28, 0.78 * hat_core_h),
        (0.0, hat_core_h),
    ]
    m.add(sw.TERRACOTTA, *g.lathe(rprof, n=max(16, sides * 2), cz=roof_z0), piece="hat roof")
    # Radial roof ribs
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(ca * rr, sa * rr, roof_z0 + zz + 0.05) for rr, zz in rprof[1:-1]]
        m.add(sw.GOLD, *g.pipe(pts, max(0.05, hat_r * 0.018), n=6), piece="roof ribs")
    # Crowning spire finial reaching H
    m.add(sw.GOLD, *g.cyl((0, 0, roof_z0 + hat_core_h - 0.1), (0, 0, H),
                          max(0.14, r_dr * 0.08), 0.0, n=12), piece="spire finial")


# =========================================================================== 9. Star-plan podium
def _star_podium(m: ds._Mesh, v):
    W = v["width"]
    pts = int(round(v["points"]))
    levels = int(round(v["levels"]))
    lh = v["level_h"]
    ratio = v["inner_ratio"]
    r_max = W / 2.0

    # Granite plinth base beneath the lowest star tier
    pl_poly = _star_polygon(r_max * 1.04, r_max * ratio * 1.04, pts, phase=math.pi / 2.0)
    g.add_poly_z(m, sw.GRANITE, pl_poly, 0.0, lh * 0.16, piece="top deck")

    z = 0.0
    fin_r = max(0.12, min(0.45, r_max * 0.018))
    for lv in range(levels):
        scale = 1.0 - 0.11 * lv
        ro = r_max * scale
        ri = ro * ratio
        poly = _star_polygon(ro, ri, pts, phase=math.pi / 2.0)
        # Main masonry wall tier
        g.add_poly_z(m, CREAM_STONE, poly, z, z + lh * 0.86, piece="podium tiers")
        # Contrasting glazed curtain-wall ribbon slightly proud on mid-height
        poly_gl = _star_polygon(ro * 1.008, ri * 1.008, pts, phase=math.pi / 2.0)
        g.add_poly_z(m, ds.GLASS, poly_gl, z + lh * 0.22, z + lh * 0.76, piece="wall glazing")
        # Vertical golden structural sun-fins at every star tip & inner valley
        for k in range(2 * pts):
            ang = math.pi / 2.0 + k * math.pi / pts
            rr = ro * 1.022 if k % 2 == 0 else ri * 1.022
            fx, fy = rr * math.cos(ang), rr * math.sin(ang)
            m.add(sw.GOLD, *g.cyl((fx, fy, z + lh * 0.10), (fx, fy, z + lh * 0.90), fin_r, n=6),
                  piece="tier cornices")
        # Projecting golden cornice & parapet collar
        poly_cor = _star_polygon(ro * 1.045, ri * 1.045, pts, phase=math.pi / 2.0)
        g.add_poly_z(m, sw.GOLD, poly_cor, z + lh * 0.86, z + lh, piece="tier cornices")
        z += lh

    # Top roof terrace slab + central octagonal glazed ceremonial lantern deck
    top_ro = r_max * (1.0 - 0.11 * (levels - 1)) * 0.92
    top_poly = _star_polygon(top_ro, top_ro * ratio, pts, phase=math.pi / 2.0)
    g.add_poly_z(m, sw.GRANITE, top_poly, z, z + 0.35, piece="top deck")
    lan_r = top_ro * ratio * 0.62
    lan_h = max(0.8, lh * 0.34)
    m.add(ds.GLASS, *g.prism_n(0, 0, z + 0.35, z + 0.35 + lan_h * 0.78, lan_r, lan_r * 0.95, n=pts),
          piece="wall glazing")
    m.add(sw.GOLD, *g.prism_n(0, 0, z + 0.35 + lan_h * 0.78, z + 0.35 + lan_h, lan_r * 1.08, lan_r * 0.72, n=pts),
          piece="tier cornices")

    # Grand ceremonial entrance stair flight on front (-y) with flanking granite cheek walls & gold rails
    sw_w = max(2.6, min(W * 0.24, 12.0))
    st_h = min(lh * 0.85, 3.6)
    st_d = max(2.2, st_h * 1.4)
    y_front = -r_max * ratio
    g.add_stairs(m, sw.GRANITE, -sw_w / 2.0, sw_w / 2.0, y_front - st_d, y_front + 0.4, 0.0, st_h,
                 steps=max(6, int(round(st_h / 0.25))), piece="front stairs")
    cw = max(0.32, sw_w * 0.07)
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * sw_w / 2.0, sx * (sw_w / 2.0 + cw)))
        ch_poly = Polygon([(y_front - st_d, 0.0), (y_front + 0.4, 0.0),
                           (y_front + 0.4, st_h + 0.55), (y_front - st_d, 0.55)])
        g.add_poly_x(m, sw.GRANITE, ch_poly, x0, x1, piece="front stairs")
        rx = sx * (sw_w / 2.0 + cw * 0.5)
        m.add(sw.GOLD, *g.cyl((rx, y_front - st_d, 0.62), (rx, y_front + 0.4, st_h + 0.62), 0.07, n=8),
              piece="tier cornices")


# =========================================================================== 10. Golden umbrella roof (payung)
def _dun_payung_roof(m: ds._Mesh, v):
    dia, rise = v["diameter"], v["rise"]
    n_ribs = int(round(v["ribs"]))
    scallop = v["scallop"]
    R = dia / 2.0

    # Supporting polygonal clerestory drum base with mullions & golden lattice frieze
    drum_h = max(1.4, min(4.5, rise * 0.32))
    drum_r = R * 0.72
    m.add(CREAM_STONE, *g.prism_n(0, 0, 0.0, drum_h * 0.35, drum_r * 1.04, drum_r * 1.02, n=n_ribs * 2),
          piece="base drum")
    m.add(ds.GLASS, *g.prism_n(0, 0, drum_h * 0.35, drum_h * 0.92, drum_r * 0.96, drum_r * 0.96, n=n_ribs * 2),
          piece="drum glazing")
    for k in range(n_ribs * 2):
        a = 2.0 * math.pi * k / (n_ribs * 2)
        mx, my = drum_r * 0.98 * math.cos(a), drum_r * 0.98 * math.sin(a)
        m.add(CHARCOAL, *g.cyl((mx, my, drum_h * 0.35), (mx, my, drum_h * 0.94), max(0.06, R * 0.014), n=6),
              piece="drum mullions")
    m.add(sw.GOLD, *g.prism_n(0, 0, drum_h * 0.88, drum_h, drum_r * 1.05, drum_r * 1.05, n=n_ribs * 2),
          piece="eave trim")
    m.add(sw.GOLD, *g.torus((0, 0, drum_h * 0.64), (0, 0, 1), drum_r * 0.99, max(0.045, R * 0.010),
                            n1=max(18, n_ribs * 2), n2=6), piece="eave trim")

    # Folded golden payung umbrella canopy: lofted scalloped rings from star-shaped eaves up to crown
    sub = 4  # subdivisions per bay between ribs
    n_ang = n_ribs * sub
    angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    n_rad = 9
    canopy_h = rise * 0.72
    rings = []
    for k in range(n_rad):
        t = k / (n_rad - 1)  # 0 at outer eave, 1 near central crown
        r_base = max(R * 0.10, R * (1.0 - 0.90 * t))
        # Subtle upward concave dome curve + gentle eave flare
        z_base = drum_h + canopy_h * (t ** 0.82) + rise * 0.06 * ((1.0 - t) ** 3)
        ring = []
        for idx, a in enumerate(angs):
            bay_u = (idx % sub) / float(sub)  # 0 at rib, 0.5 mid-bay
            mid = math.sin(bay_u * math.pi)  # 0 at ribs, 1 at bay midpoint
            rr = r_base * (1.0 - scallop * mid * (1.0 - 0.75 * t))
            zz = z_base - rise * 0.065 * mid * (1.0 - t)
            ring.append([rr * math.cos(a), rr * math.sin(a), zz])
        rings.append(np.array(ring, float))
    m.add(sw.GOLD, *g.loft(rings, closed=False), piece="golden canopy")

    # Prominent radial structural ribs + upturned eave corner finials along every umbrella fold
    rib_r = max(0.075, R * 0.024)
    for k in range(n_ribs):
        a = 2.0 * math.pi * k / n_ribs
        ca, sa = math.cos(a), math.sin(a)
        pts = []
        for j in range(n_rad):
            t = j / (n_rad - 1)
            rr = max(R * 0.10, R * (1.0 - 0.90 * t))
            zz = drum_h + canopy_h * (t ** 0.82) + rise * 0.06 * ((1.0 - t) ** 3) + rib_r * 0.9
            pts.append((rr * ca, rr * sa, zz))
        m.add(sw.COPPER, *g.pipe(pts, rib_r, n=6), piece="radial ribs")
        # Upturned golden eave finial tip at outer end of every radial rib
        ex, ey, ez = pts[0]
        m.add(sw.GOLD, *g.cyl((ex, ey, ez - 0.02), (ex + ca * rib_r * 3.2, ey + sa * rib_r * 3.2, ez + rib_r * 3.4),
                              rib_r * 1.05, 0.0, n=8), piece="eave trim")

    # Central tiered golden crown lantern with glazed clerestory + multi-tier puncak spire finial
    crown_z0 = drum_h + canopy_h
    crown_h = rise - canopy_h
    m.add(ds.GLASS, *g.prism_n(0, 0, crown_z0 - 0.10, crown_z0 + crown_h * 0.34,
                               R * 0.145, R * 0.125, n=n_ribs), piece="drum glazing")
    m.add(sw.COPPER, *g.prism_n(0, 0, crown_z0 + crown_h * 0.28, crown_z0 + crown_h * 0.42,
                                R * 0.17, R * 0.11, n=n_ribs), piece="crown lantern")
    fprof = [
        (0.0, 0.0), (R * 0.12, 0.0), (R * 0.14, crown_h * 0.12),
        (R * 0.07, crown_h * 0.26), (R * 0.10, crown_h * 0.36),
        (R * 0.04, crown_h * 0.50), (0.0, crown_h * 0.64),
    ]
    m.add(sw.GOLD, *g.lathe(fprof, n=16, cz=crown_z0 + crown_h * 0.38), piece="spire finial")


# =========================================================================== 11. Tiered assembly chamber seating
def _assembly_seating(m: ds._Mesh, v):
    r_in = v["inner_r"]
    rows = int(round(v["rows"]))
    step_h = v["step_h"]
    arc_deg = v["arc_deg"]
    row_d = 1.15
    desk_h = 0.75
    desk_d = 0.56
    arc_rad = math.radians(arc_deg)
    # Open end faces -y (front) so horseshoe wraps around the back (+y)
    a0 = math.pi / 2.0 - arc_rad / 2.0
    a1 = math.pi / 2.0 + arc_rad / 2.0
    n_seg = max(12, int(round(arc_deg / 12.0)))
    angs = np.linspace(a0, a1, n_seg + 1)

    # Central chamber floor slab
    floor_h = 0.18
    m.add(CREAM_STONE, *g.prism_n(0, 0, 0.0, floor_h, r_in + 0.15, r_in + 0.15, n=28), piece="chamber floor")

    # Raised Speaker's dais & lectern near the open front
    dais_y = -r_in * 0.48
    dw = min(3.2, r_in * 0.72)
    m.add(sw.BELIAN, *g.box(-dw / 2, dais_y - 0.9, floor_h, dw / 2, dais_y + 0.7, floor_h + 0.45), piece="speaker dais")
    m.add(sw.GOLD, *g.box(-dw * 0.35, dais_y + 0.45, floor_h + 0.45, dw * 0.35, dais_y + 0.65, floor_h + 1.25),
          piece="desk trim")

    # Concentric horseshoe stepped tiers, curved desks and upholstered seats
    for row in range(rows):
        ra = r_in + row * row_d
        rb = ra + row_d
        z_fl = floor_h + row * step_h
        # Tier step slab polygon
        if arc_deg >= 359.0:
            tier_poly = Point(0, 0).buffer(rb, quad_segs=24).difference(Point(0, 0).buffer(ra, quad_segs=24))
            desk_poly = Point(0, 0).buffer(ra + desk_d, quad_segs=24).difference(Point(0, 0).buffer(ra, quad_segs=24))
        else:
            out_pts = [(rb * math.cos(a), rb * math.sin(a)) for a in angs]
            in_pts = [(ra * math.cos(a), ra * math.sin(a)) for a in reversed(angs)]
            tier_poly = Polygon(out_pts + in_pts).buffer(0)
            do_pts = [((ra + desk_d) * math.cos(a), (ra + desk_d) * math.sin(a)) for a in angs]
            desk_poly = Polygon(do_pts + in_pts).buffer(0)
        g.add_poly_z(m, ds.CONCRETE, tier_poly, 0.0, z_fl, piece="tier risers")
        # Curved continuous desk front & worktop
        g.add_poly_z(m, sw.TIMBER_LIGHT, desk_poly, z_fl + desk_h - 0.06, z_fl + desk_h, piece="curved desks")
        # Front modesty skirt
        if arc_deg >= 359.0:
            skirt = Point(0, 0).buffer(ra + 0.08, quad_segs=24).difference(Point(0, 0).buffer(ra, quad_segs=24))
        else:
            sk_out = [((ra + 0.08) * math.cos(a), (ra + 0.08) * math.sin(a)) for a in angs]
            skirt = Polygon(sk_out + in_pts).buffer(0)
        g.add_poly_z(m, sw.BELIAN, skirt, z_fl, z_fl + desk_h - 0.06, piece="desk fronts")

        # Upholstered seats behind each desk
        r_seat = ra + desk_d + 0.30
        arc_len = r_seat * arc_rad
        n_seats = max(3, min(28, int(round(arc_len / 0.85))))
        s_angs = np.linspace(a0 + 0.08, a1 - 0.08, n_seats) if arc_deg < 359.0 else np.linspace(
            0.0, 2.0 * math.pi, n_seats, endpoint=False)
        for a in s_angs:
            ca, sa = math.cos(a), math.sin(a)
            sx, sy = r_seat * ca, r_seat * sa
            rad_v = np.array([ca, sa, 0.0])
            tan_v = np.array([-sa, ca, 0.0])
            # Seat cushion + backrest
            m.add(sw.LACQUER_RED, *g.obox((sx, sy, z_fl + 0.44), tan_v * 0.22, rad_v * 0.20, (0, 0, 0.05)),
                  piece="chamber seats")
            m.add(sw.LACQUER_RED, *g.obox((sx + ca * 0.18, sy + sa * 0.18, z_fl + 0.72),
                                          tan_v * 0.22, rad_v * 0.04, (0, 0, 0.26)), piece="chamber seats")


# =========================================================================== 12. Inclined cable-stay mast (Darul Hana)
def _darul_hana_mast(m: ds._Mesh, v):
    H, lean_deg = v["height"], v["lean_deg"]
    n_cables = int(round(v["cables"]))
    span = v["span"]
    lean = math.radians(lean_deg)
    pier_h = max(1.4, min(3.8, H * 0.10))

    # Stepped concrete river pier foundation + steel mast base collar
    m.add(ds.CONCRETE, *g.prism_n(0.0, 0.0, 0.0, pier_h * 0.45, 2.55, 2.35, n=12), piece="pier base")
    m.add(ds.CONCRETE, *g.prism_n(0.0, 0.0, pier_h * 0.45, pier_h, 2.1, 1.85, n=12), piece="pier base")
    m.add(CHARCOAL, *g.prism_n(0.0, 0.0, pier_h, pier_h + 0.42, 1.35, 1.15, n=12), piece="pier collar")

    # Curved deck ribbon passing alongside the pylon with timber walkway & glass balustrades
    deck_z = pier_h + 0.85
    deck_w = max(2.8, min(5.5, span * 0.11))
    n_dk = 17
    xs_d = np.linspace(-span / 2.0, span / 2.0, n_dk)
    deck_rings, plank_rings = [], []
    rail_l_rings, rail_r_rings = [], []
    rail_l_pts, rail_r_pts = [], []
    for x in xs_d:
        u = x / (span / 2.0)
        dy = -2.2 - 1.8 * math.cos(u * math.pi * 0.5)
        dz = deck_z + 0.9 * (1.0 - u * u)
        deck_rings.append(np.array([
            [x, dy - deck_w / 2, dz],
            [x, dy + deck_w / 2, dz],
            [x, dy + deck_w / 2, dz + 0.36],
            [x, dy - deck_w / 2, dz + 0.36],
        ], float))
        pw = deck_w * 0.42
        plank_rings.append(np.array([
            [x, dy - pw, dz + 0.36], [x, dy + pw, dz + 0.36],
            [x, dy + pw, dz + 0.43], [x, dy - pw, dz + 0.43],
        ], float))
        for sy, r_rings, r_pts in ((-1.0, rail_l_rings, rail_l_pts), (1.0, rail_r_rings, rail_r_pts)):
            ry = dy + sy * (deck_w * 0.46)
            r_rings.append(np.array([
                [x, ry - 0.04, dz + 0.36], [x, ry + 0.04, dz + 0.36],
                [x, ry + 0.04, dz + 1.38], [x, ry - 0.04, dz + 1.38],
            ], float))
            r_pts.append((x, ry, dz + 1.42))
    m.add(ds.CONCRETE, *g.loft(deck_rings, closed=False), piece="bridge deck")
    m.add(sw.TIMBER_LIGHT, *g.loft(plank_rings, closed=False), piece="walkway planks")
    m.add(ds.GLASS, *g.loft(rail_l_rings, closed=False), piece="glass railings")
    m.add(ds.GLASS, *g.loft(rail_r_rings, closed=False), piece="glass railings")
    m.add(ds.STEEL, *g.pipe(rail_l_pts, 0.055, n=6), piece="stay cables")
    m.add(ds.STEEL, *g.pipe(rail_r_pts, 0.055, n=6), piece="stay cables")
    for idx in (0, n_dk // 4, n_dk // 2, (3 * n_dk) // 4, n_dk - 1):
        for rx, ry, rz in (rail_l_pts[idx], rail_r_pts[idx]):
            m.add(CHARCOAL, *g.cyl((rx, ry, rz - 1.06), (rx, ry, rz + 0.18), 0.06, n=6), piece="pier collar")
            m.add(ds.LIGHT, *g.cyl((rx, ry, rz + 0.18), (rx, ry, rz + 0.38), 0.095, 0.07, n=8), piece="deck lamps")

    # Leaning tapered steel mast curving gently backward (+y) as it rises
    n_m = 10
    mast_pts = []
    mast_r = []
    r0 = max(0.45, min(1.15, H * 0.036))
    r1 = max(0.20, r0 * 0.34)
    for k in range(n_m):
        t = k / (n_m - 1)
        mz = pier_h + (H - pier_h) * 0.86 * t
        my = math.tan(lean) * (mz - pier_h) * (0.75 + 0.25 * t)
        mast_pts.append((0.0, my, mz))
        mast_r.append(r0 * (1.0 - t) + r1 * t)
    m.add(sw.LIME_WHITE, *g.pipe(mast_pts, mast_r, n=14), piece="steel mast")

    # Sculpted curved hornbill-casque crown tip + crimson crest spine
    top_y, top_z = mast_pts[-1][1], mast_pts[-1][2]
    tip_h = H - top_z
    casque_pts = [
        (0.0, top_y, top_z - 0.15),
        (0.0, top_y + tip_h * 0.18, top_z + tip_h * 0.42),
        (0.0, top_y - tip_h * 0.12, top_z + tip_h * 0.82),
        (0.0, top_y - tip_h * 0.55, H),
    ]
    m.add(sw.GOLD, *g.pipe(casque_pts, [r1 * 1.12, r1 * 0.92, r1 * 0.62, max(0.06, r1 * 0.25)], n=10),
          piece="casque tip")
    crest_pts = [(0.0, y + r1 * 0.45, z + r1 * 0.25) for _, y, z in casque_pts[:3]]
    m.add(sw.LACQUER_RED, *g.pipe(crest_pts, [r1 * 0.48, r1 * 0.38, r1 * 0.22], n=8), piece="anchor collars")

    # Fanning stay cables from upper mast collars to curved deck edge with anchor gussets
    half = max(1, n_cables // 2)
    rem = n_cables - half
    sides_counts = [(-1.0, half), (1.0, rem)]
    for sx, cnt in sides_counts:
        for k in range(cnt):
            frac = (k + 1) / float(cnt + 0.4)
            # Anchor height along upper 55% of mast
            mt = 0.40 + 0.56 * frac
            mz = pier_h + (H - pier_h) * 0.86 * mt
            my = math.tan(lean) * (mz - pier_h) * (0.75 + 0.25 * mt)
            # Deck anchor point
            dx = sx * (span * 0.46) * frac
            du = dx / (span / 2.0)
            dy = -2.2 - 1.8 * math.cos(du * math.pi * 0.5) + deck_w * 0.44
            dz = deck_z + 0.9 * (1.0 - du * du) + 0.30
            m.add(ds.STEEL, *g.cyl((0.0, my, mz), (dx, dy, dz), max(0.038, H * 0.0024), n=6), piece="stay cables")
            m.add(sw.LACQUER_RED, *g.cyl((0.0, my, mz - 0.18), (0.0, my, mz + 0.18),
                                         (r0 * (1.0 - mt) + r1 * mt) * 1.14, n=10), piece="anchor collars")
            m.add(CHARCOAL, *g.cyl((dx, dy, dz - 0.04), (dx, dy, dz + 0.32), max(0.11, H * 0.006), n=8),
                  piece="pier collar")


# =========================================================================== 13. River barrage with radial gates & lock
def _river_barrage(m: ds._Mesh, v):
    W = v["width"]
    bays = int(round(v["bays"]))
    gate_h = v["gate_h"]
    lock_w = min(v["lock_w"], W * 0.32)

    pier_w = max(1.8, min(3.2, W * 0.032))
    barrage_w = W - lock_w - pier_w
    bay_w = max(4.0, (barrage_w - (bays + 1) * pier_w) / bays)
    total_w = (bays + 1) * pier_w + bays * bay_w + lock_w + pier_w
    x_start = -total_w / 2.0

    pier_d = max(10.0, gate_h * 1.65)
    pier_h = gate_h + 3.6
    sill_h = 0.8

    # Submerged concrete apron sill
    m.add(ds.CONCRETE, *g.box(x_start, -pier_d * 0.65, 0.0, x_start + total_w, pier_d * 0.65, sill_h),
          piece="apron sill")

    # Thick bull-nosed concrete piers + radial Tainter gates between them
    x = x_start
    for i in range(bays + 1):
        cx = x + pier_w / 2.0
        # Main rectangular pier body + rounded upstream/downstream cutwaters
        m.add(ds.CONCRETE, *g.box(x, -pier_d / 2.0, sill_h, x + pier_w, pier_d / 2.0, pier_h), piece="concrete piers")
        m.add(ds.CONCRETE, *g.cyl((cx, -pier_d / 2.0, sill_h), (cx, -pier_d / 2.0, pier_h), pier_w / 2.0, n=12),
              piece="concrete piers")
        m.add(ds.CONCRETE, *g.cyl((cx, pier_d / 2.0, sill_h), (cx, pier_d / 2.0, pier_h), pier_w / 2.0, n=12),
              piece="concrete piers")
        if i < bays:
            gx0 = x + pier_w
            gx1 = gx0 + bay_w
            # Curved steel radial (Tainter) gate skin plate
            rad = gate_h * 1.15
            trun_y = rad * 0.65
            trun_z = sill_h + gate_h * 0.56
            angs = np.linspace(-0.48, 0.44, 8)
            outer = [(trun_y - rad * math.cos(a), trun_z + rad * math.sin(a)) for a in angs]
            inner = [(trun_y - (rad - 0.35) * math.cos(a), trun_z + (rad - 0.35) * math.sin(a))
                     for a in reversed(angs)]
            gate_poly = Polygon(outer + inner).buffer(0)
            g.add_poly_x(m, CHARCOAL, gate_poly, gx0 + 0.06, gx1 - 0.06, piece="radial gates")
            # Steel radial arm frames reaching back to trunnion pins on both piers
            for gx in (gx0 + 0.25, gx1 - 0.25):
                for a in (-0.36, 0.32):
                    py = trun_y - (rad - 0.2) * math.cos(a)
                    pz = trun_z + (rad - 0.2) * math.sin(a)
                    m.add(ds.STEEL, *g.cyl((gx, py, pz), (gx, trun_y, trun_z), 0.16, n=8), piece="gate arms")
                m.add(sw.GOLD, *g.cyl((gx - 0.25, trun_y, trun_z), (gx + 0.25, trun_y, trun_z), 0.28, n=10),
                      piece="trunnions")
        x += pier_w + (bay_w if i < bays else 0.0)

    # Ship lock chamber at right end + mitre lock gates
    lx0 = x
    lx1 = lx0 + lock_w
    lock_d = pier_d * 1.55
    m.add(ds.CONCRETE, *g.box(lx1, -lock_d / 2.0, sill_h, lx1 + pier_w, lock_d / 2.0, pier_h), piece="lock walls")
    m.add(ds.CONCRETE, *g.box(lx0 - pier_w, -lock_d / 2.0, sill_h, lx0, -pier_d / 2.0, pier_h), piece="lock walls")
    m.add(ds.CONCRETE, *g.box(lx0 - pier_w, pier_d / 2.0, sill_h, lx0, lock_d / 2.0, pier_h), piece="lock walls")
    # V-angled mitre lock gates at both ends of lock chamber
    lmx = 0.5 * (lx0 + lx1)
    for sy in (-1.0, 1.0):
        gy = sy * (lock_d * 0.40)
        for sx in (-1.0, 1.0):
            gx_edge = lx0 if sx < 0 else lx1
            p0 = (gx_edge, gy, sill_h + gate_h * 0.52)
            p1 = (lmx, gy - sy * (lock_w * 0.22), sill_h + gate_h * 0.52)
            dv = np.array([p1[0] - p0[0], p1[1] - p0[1], 0.0])
            L = float(np.linalg.norm(dv))
            u = dv / max(L, 1e-6)
            nv = np.array([-u[1], u[0], 0.0])
            c = 0.5 * (np.array(p0) + np.array(p1))
            m.add(sw.LACQUER_RED, *g.obox(c, u * (L * 0.5), nv * 0.22, (0, 0, gate_h * 0.48)), piece="lock gates")

    # Service roadway bridge deck, parapets & control house across barrage
    deck_z0, deck_z1 = pier_h, pier_h + 0.85
    m.add(CREAM_STONE, *g.box(x_start, -pier_d * 0.36, deck_z0, lx0, pier_d * 0.36, deck_z1), piece="service deck")
    for sy in (-1.0, 1.0):
        py = sy * (pier_d * 0.34)
        m.add(ds.STEEL, *g.box(x_start, py - 0.14, deck_z1, lx0, py + 0.14, deck_z1 + 1.1), piece="parapets")
    # Control house perched over lock-side pier
    ch_w = min(pier_w * 2.2, 5.0)
    m.add(sw.LIME_WHITE, *g.box(lx0 - ch_w, -2.2, deck_z1, lx0, 2.2, deck_z1 + 3.2), piece="control house")
    g.add_hip_roof(m, sw.TERRACOTTA, lx0 - ch_w / 2.0, 0.0, deck_z1 + 3.2, ch_w + 0.8, 5.2, 1.4,
                   piece="control roof")


# =========================================================================== 14. S-curve footbridge deck with railings
def _scurve_bridge(m: ds._Mesh, v):
    L, W, off, camber, rh = v["length"], v["width"], v["offset"], v["camber"], v["rail_h"]
    hw = W / 2.0
    n_seg = 24
    ts = np.linspace(-1.0, 1.0, n_seg)
    deck_t = max(0.55, min(1.05, L * 0.022))
    end_z = deck_t + 0.45

    # Centreline of S-curve in plan + parabolic camber arch in elevation
    pts = []
    for t in ts:
        x = t * (L / 2.0)
        y = (off / 2.0) * math.sin(t * math.pi)
        z = end_z + camber * (1.0 - t * t)
        pts.append([x, y, z])
    P = np.array(pts, float)
    # Horizontal normal along curve
    seg = np.diff(P[:, :2], axis=0)
    seg = seg / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
    T2 = np.vstack([seg[:1], seg[:-1] + seg[1:], seg[-1:]])
    T2 = T2 / np.maximum(np.linalg.norm(T2, axis=1, keepdims=True), 1e-9)
    N2 = np.column_stack([-T2[:, 1], T2[:, 0], np.zeros(n_seg)])

    # Lofted structural box-girder deck + timber boardwalk plank centre strip
    deck_rings, plank_rings = [], []
    for i in range(n_seg):
        c, n = P[i], N2[i]
        deck_rings.append(np.array([
            c - n * hw - (0, 0, deck_t),
            c + n * hw - (0, 0, deck_t),
            c + n * hw,
            c - n * hw,
        ], float))
        pw = hw * 0.84
        plank_rings.append(np.array([
            c - n * pw,
            c + n * pw,
            c + n * pw + (0, 0, 0.09),
            c - n * pw + (0, 0, 0.09),
        ], float))
    m.add(ds.CONCRETE, *g.loft(deck_rings, closed=False), piece="bridge deck")
    m.add(sw.TIMBER_LIGHT, *g.loft(plank_rings, closed=False), piece="walkway planks")

    # End abutments & intermediate piers down to z=0
    pier_idxs = [0, n_seg // 4, n_seg // 2, (3 * n_seg) // 4, n_seg - 1]
    for idx in pier_idxs:
        c = P[idx]
        z_bot = max(0.35, c[2] - deck_t)
        rad = hw * (0.62 if idx in (0, n_seg - 1) else 0.48)
        m.add(sw.GRANITE, *g.cyl((c[0], c[1], 0.0), (c[0], c[1], z_bot + 0.12), rad, rad * 0.85, n=12),
              piece="piers")

    # Continuous swept glass balustrades + steel top handrails on both sides
    for side in (-1.0, 1.0):
        edge = P + side * N2 * (hw - 0.12)
        g_rings = []
        for i in range(n_seg):
            c, n = edge[i], N2[i]
            g_rings.append(np.array([
                c - n * 0.04 + (0, 0, 0.08),
                c + n * 0.04 + (0, 0, 0.08),
                c + n * 0.04 + (0, 0, rh - 0.06),
                c - n * 0.04 + (0, 0, rh - 0.06),
            ], float))
        m.add(ds.GLASS, *g.loft(g_rings, closed=False), piece="glass railing")
        m.add(ds.STEEL, *g.pipe(edge + (0, 0, rh), 0.055, n=8), piece="handrails")
        # Vertical posts with warm glowing top lamps every few segments
        for i in range(0, n_seg, 3):
            c = edge[i]
            m.add(CHARCOAL, *g.cyl(c, c + (0, 0, rh + 0.14), 0.065, n=8), piece="lamp posts")
            m.add(ds.LIGHT, *g.cyl(c + (0, 0, rh + 0.14), c + (0, 0, rh + 0.34), 0.10, 0.075, n=8),
                  piece="lamp globes")


# =========================================================================== 15. Diamond motif screen facade
def _diamond_screen(m: ds._Mesh, v):
    W, H, tile = v["width"], v["height"], v["tile"]
    rings = int(round(v["rings"]))
    depth = v["depth"]
    hw = W / 2.0

    # All vertices strictly y <= 0.0!
    back_t = min(0.035, depth * 0.25)
    m.add(sw.MOTIF_BLACK, *g.box(-hw, -back_t, 0.0, hw, 0.0, H), piece="backplate")

    # Perimeter mullion frame
    ft = min(0.07, min(W, H) * 0.06)
    m.add(CHARCOAL, *g.box(-hw, -depth, 0.0, hw, 0.0, ft), piece="outer frame")
    m.add(CHARCOAL, *g.box(-hw, -depth, H - ft, hw, 0.0, H), piece="outer frame")
    m.add(CHARCOAL, *g.box(-hw, -depth, ft, -hw + ft, 0.0, H - ft), piece="outer frame")
    m.add(CHARCOAL, *g.box(hw - ft, -depth, ft, hw, 0.0, H - ft), piece="outer frame")

    # Grid of two-tone black-and-gold nested diamond lozenges
    nx = max(1, min(14, int(round((W - 2 * ft) / tile))))
    nz = max(1, min(12, int(round((H - 2 * ft) / tile))))
    cw = (W - 2 * ft) / nx
    ch = (H - 2 * ft) / nz
    rx_max = cw * 0.46
    rz_max = ch * 0.46

    for ix in range(nx):
        cx = -hw + ft + (ix + 0.5) * cw
        for iz in range(nz):
            cz = ft + (iz + 0.5) * ch
            # Nested diamond rings stepping progressively forward toward -y
            for rk in range(rings):
                frac = 1.0 - rk * (0.76 / max(1, rings))
                rx, rz = rx_max * frac, rz_max * frac
                r_in_f = max(0.0, frac - 0.42 / max(1, rings))
                outer = Polygon([(cx, cz + rz), (cx + rx, cz), (cx, cz - rz), (cx - rx, cz)])
                if rk < rings - 1 and r_in_f > 0.08:
                    rxi, rzi = rx_max * r_in_f, rz_max * r_in_f
                    inner = Polygon([(cx, cz + rzi), (cx + rxi, cz), (cx, cz - rzi), (cx - rxi, cz)])
                    poly = outer.difference(inner).buffer(0)
                else:
                    poly = outer
                y_front = -back_t - (depth - back_t) * ((rk + 1) / float(rings))
                col = sw.GOLD if (ix + iz + rk) % 2 == 0 else sw.MOTIF_BLACK
                pname = "gold lozenges" if col == sw.GOLD else "black lozenges"
                g.add_poly_y(m, col, poly, y_front, -back_t, piece=pname)
            # Corner Dayak hook studs in each tile cell
            hk = min(cw, ch) * 0.09
            for sx in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    hx = cx + sx * (cw * 0.36)
                    hz = cz + sz * (ch * 0.36)
                    m.add(sw.GOLD, *g.box(hx - hk, -depth * 0.82, hz - hk, hx + hk, -back_t, hz + hk),
                          piece="hook motifs")


# =========================================================================== 16. Riverside railing with motif panels
def _river_railing(m: ds._Mesh, v):
    W, H, bay, depth = v["width"], v["height"], v["bay"], v["depth"]
    hw = W / 2.0
    n_bays = max(1, min(16, int(round(W / bay))))
    bw = W / n_bays
    post_w = min(0.16, bw * 0.14)
    kerb_h = 0.14

    # All vertices strictly y <= 0.0!
    # Continuous granite kerb plinth along base
    m.add(sw.GRANITE, *g.box(-hw, -depth, 0.0, hw, 0.0, kerb_h), piece="kerb base")

    # Posts every bay with moulded stone pyramid caps
    for i in range(n_bays + 1):
        px = -hw + i * bw
        x0 = max(-hw, px - post_w / 2.0)
        x1 = min(hw, px + post_w / 2.0)
        m.add(CREAM_STONE, *g.box(x0, -depth * 0.90, kerb_h, x1, 0.0, H - 0.06), piece="posts")
        m.add(sw.GRANITE, *g.box(x0 - 0.02 if i > 0 else x0, -depth, H - 0.06,
                                 x1 + 0.02 if i < n_bays else x1, 0.0, H + 0.03), piece="post caps")

    # Top and bottom continuous steel rails
    ym = -depth * 0.46
    m.add(CHARCOAL, *g.box(-hw, ym - 0.04, H - 0.12, hw, ym + 0.04, H - 0.04), piece="rails")
    m.add(CHARCOAL, *g.box(-hw, ym - 0.03, kerb_h + 0.04, hw, ym + 0.03, kerb_h + 0.10), piece="rails")

    # Cut-metal Dayak diamond/kerawang motif infill panels inside each bay
    pz0 = kerb_h + 0.10
    pz1 = H - 0.12
    pzm = 0.5 * (pz0 + pz1)
    ph = pz1 - pz0
    bar = 0.028
    for i in range(n_bays):
        xa = -hw + i * bw + post_w * 0.55
        xb = -hw + (i + 1) * bw - post_w * 0.55
        if xb - xa < 0.15:
            continue
        xm = 0.5 * (xa + xb)
        # Inner bay lattice bars (vertical + X diamond frame)
        m.add(CHARCOAL, *g.cyl((xa, ym, pzm), (xm, ym, pz1), bar, n=6), piece="motif infill")
        m.add(CHARCOAL, *g.cyl((xm, ym, pz1), (xb, ym, pzm), bar, n=6), piece="motif infill")
        m.add(CHARCOAL, *g.cyl((xb, ym, pzm), (xm, ym, pz0), bar, n=6), piece="motif infill")
        m.add(CHARCOAL, *g.cyl((xm, ym, pz0), (xa, ym, pzm), bar, n=6), piece="motif infill")
        # Side vertical stiles
        for xk in (xa + (xb - xa) * 0.22, xb - (xb - xa) * 0.22):
            m.add(CHARCOAL, *g.cyl((xk, ym, pz0), (xk, ym, pz1), bar * 0.85, n=6), piece="motif infill")
        # Central golden kerawang floral medallion boss
        med_r = min(ph * 0.34, (xb - xa) * 0.24)
        flower = _star_polygon(med_r, med_r * 0.52, 8, phase=0.0)
        flower = Polygon([(xm + x, pzm + z) for x, z in flower.exterior.coords])
        g.add_poly_y(m, sw.GOLD, flower, ym - 0.035, ym + 0.035, piece="motif bosses")


# =========================================================================== library registration
DESIGNS = (
    ds.Design("md_cat_column", CAT, "Cat column", "ground",
              "Kuching round civic column on a stepped plinth ringed by sitting cats and sculpted hibiscus blooms.",
              (_P("height", "Height", 8.0, 4.0, 15.0, 0.5),
               _P("diameter", "Diameter", 1.0, 0.5, 2.0, 0.1),
               _P("cats", "Sitting cats", 4, 0, 8, 1, "", 0),
               _P("flowers", "Hibiscus", 4, 0, 8, 1, "", 0))),
    ds.Design("md_cat_statue", CAT, "Cat statue", "ground",
              "Stylised white sitting cat sculpture with curled tail and whiskers on a stepped granite civic plinth.",
              (_P("height", "Cat height", 2.4, 0.5, 5.0, 0.1),
               _P("plinth_w", "Plinth width", 2.2, 1.0, 4.0, 0.2),
               _P("plinth_h", "Plinth height", 1.0, 0.4, 2.5, 0.1))),
    ds.Design("md_km0_monument", CAT, "KM0 monument", "ground",
              "Kuching Kilometre Zero monument with two mirrored standing cats holding a sign on a compass plinth.",
              (_P("cat_height", "Cat height", 2.6, 1.0, 5.0, 0.2),
               _P("sign_width", "Sign width", 2.4, 1.0, 5.0, 0.2),
               _P("plinth_dia", "Plinth dia", 6.0, 3.0, 12.0, 0.5))),
    ds.Design("md_river_landing", CAT, "River landing", "ground",
              "Stepped concrete pangkalan batu river landing with cheek walls, bollards and steel handrails.",
              (_P("width", "Width", 6.0, 2.0, 20.0, 0.5),
               _P("steps", "Steps", 8, 4, 16, 1, "", 0),
               _P("riser", "Step rise", 0.18, 0.12, 0.25, 0.01),
               _P("tread", "Step tread", 0.42, 0.30, 0.60, 0.02))),
    ds.Design("md_boat_shelter", CAT, "Boat-roof bus shelter", "ground",
              "Roadside bus shelter topped by an upturned penambang boat hull with upswept prows and timber bench.",
              (_P("length", "Length", 5.5, 3.0, 10.0, 0.5),
               _P("width", "Width", 2.2, 1.5, 3.0, 0.1),
               _P("height", "Height", 3.0, 2.4, 4.0, 0.1),
               _P("upsweep", "End upsweep", 0.7, 0.0, 1.5, 0.1),
               _P("posts", "Posts", 4, 2, 4, 1, "", 0))),
    ds.Design("md_hornbill_shelter", CAT, "Hornbill bus shelter", "ground",
              "Cantilevered Sarawak bus shelter with an upswept hornbill-casque roof, red crest stripe and seat.",
              (_P("length", "Length", 6.0, 3.0, 12.0, 0.5),
               _P("depth", "Depth", 2.2, 1.5, 3.0, 0.1),
               _P("height", "Height", 3.2, 2.5, 4.2, 0.1),
               _P("upswing", "Roof upswing", 1.1, 0.2, 2.0, 0.1))),
    ds.Design("md_pintu_gerbang", CAT, "Pintu Gerbang", "ground",
              "Ceremonial Sarawak road gateway arch with twin pylons, curved crossbeam, name board and crest.",
              (_P("span", "Road span", 12.0, 6.0, 40.0, 1.0),
               _P("height", "Pylon height", 9.0, 5.0, 25.0, 0.5),
               _P("pylon", "Pylon width", 2.0, 1.0, 5.0, 0.2),
               _P("arch_rise", "Arch rise", 2.0, 0.0, 6.0, 0.2))),
    ds.Design("md_viewing_tower", CAT, "Viewing tower", "ground",
              "Slender observation tower with a glazed viewing drum and broad flared traditional hat roof.",
              (_P("height", "Height", 24.0, 10.0, 80.0, 1.0),
               _P("shaft", "Shaft dia", 3.6, 2.0, 10.0, 0.2),
               _P("drum", "Drum dia", 9.0, 5.0, 20.0, 0.5),
               _P("sides", "Sides", 12, 6, 16, 1, "", 0))),
    ds.Design("md_star_podium", CAT, "Star podium", "ground",
              "Multi-tiered star-plan civic podium with glazed curtain bands, golden parapets and grand stairs.",
              (_P("width", "Outer span", 28.0, 10.0, 120.0, 2.0),
               _P("points", "Star points", 9, 5, 16, 1, "", 0),
               _P("levels", "Levels", 3, 1, 6, 1, "", 0),
               _P("level_h", "Level height", 4.0, 3.0, 8.0, 0.5),
               _P("inner_ratio", "Inner ratio", 0.68, 0.35, 0.90, 0.05, ""))),
    ds.Design("md_dun_payung_roof", CAT, "Payung roof", "ground",
              "Iconic Sarawak nine-pointed golden payung umbrella roof with scalloped eaves and ribbed spire.",
              (_P("diameter", "Diameter", 24.0, 6.0, 80.0, 1.0),
               _P("rise", "Roof rise", 8.0, 2.0, 25.0, 0.5),
               _P("ribs", "Radial ribs", 9, 6, 16, 1, "", 0),
               _P("scallop", "Scallop dip", 0.16, 0.04, 0.30, 0.02, ""))),
    ds.Design("md_assembly_seating", CAT, "Chamber tiers", "ground",
              "Horseshoe tiered assembly chamber seating with stepped curved timber desks around a central dais.",
              (_P("inner_r", "Inner radius", 5.0, 2.5, 12.0, 0.5),
               _P("rows", "Tier rows", 4, 1, 10, 1, "", 0),
               _P("step_h", "Step rise", 0.30, 0.10, 0.50, 0.05),
               _P("arc_deg", "Arc sweep", 240, 90, 360, 15, "°", 0))),
    ds.Design("md_darul_hana_mast", CAT, "Darul Hana bridge mast", "ground",
              "Inclined tapered steel bridge pylon with hornbill-casque crown and fanning stay cables to a deck.",
              (_P("height", "Mast height", 28.0, 8.0, 60.0, 1.0),
               _P("lean_deg", "Mast lean", 18, 0, 30, 1, "°", 0),
               _P("cables", "Stay cables", 10, 2, 20, 1, "", 0),
               _P("span", "Deck span", 36.0, 12.0, 80.0, 2.0))),
    ds.Design("md_river_barrage", CAT, "River barrage", "ground",
              "Concrete river barrage with thick piers, curved steel radial gates, service bridge and ship lock.",
              (_P("width", "Total width", 75.0, 50.0, 300.0, 5.0),
               _P("bays", "Gate bays", 4, 2, 10, 1, "", 0),
               _P("gate_h", "Gate height", 7.0, 5.0, 10.0, 0.5),
               _P("lock_w", "Lock width", 12.0, 6.0, 22.0, 1.0))),
    ds.Design("md_scurve_bridge", CAT, "S-curve bridge", "ground",
              "Sweeping S-curve pedestrian footbridge with arched camber deck, glazed balustrades and lit posts.",
              (_P("length", "Length", 28.0, 20.0, 400.0, 2.0),
               _P("width", "Deck width", 4.5, 2.0, 8.0, 0.2),
               _P("offset", "S-curve bend", 7.0, 0.0, 80.0, 1.0),
               _P("camber", "Arch camber", 3.5, 0.0, 12.0, 0.5),
               _P("rail_h", "Rail height", 1.2, 0.9, 1.5, 0.05))),
    ds.Design("md_diamond_screen", CAT, "Diamond screen", "facade",
              "Two-tone black and gold Sarawak craft facade screen with nested diamond lozenges and edge hooks.",
              (_P("width", "Width", 4.8, 1.2, 16.0, 0.2),
               _P("height", "Height", 3.6, 1.2, 12.0, 0.2),
               _P("tile", "Lozenge size", 1.2, 0.6, 4.0, 0.1),
               _P("rings", "Nested rings", 3, 1, 5, 1, "", 0),
               _P("depth", "Relief depth", 0.18, 0.08, 0.40, 0.02))),
    ds.Design("md_river_railing", CAT, "Motif railing", "facade",
              "Waterfront promenade railing with stone-capped posts, top handrail and Dayak motif infill panels.",
              (_P("width", "Width", 4.8, 1.2, 20.0, 0.2),
               _P("height", "Height", 1.1, 0.9, 1.5, 0.05),
               _P("bay", "Post spacing", 1.6, 1.0, 3.0, 0.1),
               _P("depth", "Depth", 0.22, 0.12, 0.45, 0.02))),
)

BUILDERS = {
    "md_cat_column": _cat_column,
    "md_cat_statue": _cat_statue,
    "md_km0_monument": _km0_monument,
    "md_river_landing": _river_landing,
    "md_boat_shelter": _boat_shelter,
    "md_hornbill_shelter": _hornbill_shelter,
    "md_pintu_gerbang": _pintu_gerbang,
    "md_viewing_tower": _viewing_tower,
    "md_star_podium": _star_podium,
    "md_dun_payung_roof": _dun_payung_roof,
    "md_assembly_seating": _assembly_seating,
    "md_darul_hana_mast": _darul_hana_mast,
    "md_river_barrage": _river_barrage,
    "md_scurve_bridge": _scurve_bridge,
    "md_diamond_screen": _diamond_screen,
    "md_river_railing": _river_railing,
}

sw.register(DESIGNS, BUILDERS, words=EXTRA_WORDS)
