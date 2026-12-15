"""Colonial pieces, part 2 of the Sarawak design library (items 21-38 of the Colonial catalogue plus
the 3 planned Colonial pieces: battlement, clock_tower, bracket_timber):
cannon port embrasure, eight-sided gun redoubt, fort gateway with date stone, old cannon on wooden
carriage, rifle slit loophole, round castle drum tower, belian stake palisade, coat of arms
cartouche, ornate cast-iron lamp post, mooring bollard, Bailey steel panel truss bridge, Queen Anne
roof dormer window, machicolation parapet on corbels, ceiling rose medallion, grand timber stair
with newel posts, cast-iron lace frieze and brackets, cast-iron spiral staircase, cast-iron lace
railing, battlement parapet, colonial clock tower, and carved timber eave bracket.

Built like the rest of designs.py: closed, outward-facing meshes gathered by colour and descriptive
piece name; x across, y away from the front (y <= 0 for facade pieces, y >= 0 into the wall for
wall pieces), z up from the bottom middle."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon, box as sbox
from shapely.geometry.polygon import orient

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
KIND = "Colonial"

LIME = sw.LIME_WHITE
GRANITE = sw.GRANITE
STONE = ds.STONE
PLASTER = ds.PLASTER
IRON = sw.CAST_IRON
STEEL = ds.STEEL
BELIAN = sw.BELIAN
TIMBER = sw.TIMBER_LIGHT
WOOD = ds.WOOD
COPPER = sw.COPPER
GOLD = sw.GOLD
BRASS = ds.BRASS
TILE = sw.TERRACOTTA
GLASS = ds.GLASS
LIGHT = ds.LIGHT
DARK = ds.DARK
RED = sw.LACQUER_RED
YELLOW = sw.MOTIF_YELLOW
BLACK = sw.MOTIF_BLACK
GREEN = sw.GLAZED_GREEN


# =========================================================================== shared helper
def _clock_face_on(m: ds._Mesh, cx: float, cy: float, cz: float, r: float, facing: str,
                   bezel_piece="clock bezels", dial_piece="clock dials",
                   marks_piece="hour marks", hands_piece="clock hands"):
    """Add a crisp 3D clock dial on one of four faces ('-y', '+y', '-x', '+x')."""
    axis_map = {
        "-y": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),
        "+y": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
        "-x": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])),
        "+x": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
    }
    ex, ez, en = axis_map[facing]
    c = np.array([cx, cy, cz], float)
    t_face = max(0.015, r * 0.06)
    t_bez = max(0.03, r * 0.14)
    m.add(PLASTER, *g.cyl(c, c + en * t_face, r * 0.94, n=20), piece=dial_piece)
    m.add(IRON, *g.torus(c + en * (t_bez * 0.5), en, r * 0.96, t_bez * 0.5, n1=22, n2=8), piece=bezel_piece)
    for k in range(12):
        ang = math.pi / 2.0 - k * (2.0 * math.pi / 12.0)
        rad_d = math.cos(ang) * ex + math.sin(ang) * ez
        tan_d = -math.sin(ang) * ex + math.cos(ang) * ez
        major = (k % 3 == 0)
        mlen = r * (0.18 if major else 0.12)
        mw = max(0.008, r * (0.04 if major else 0.024))
        mc = c + en * (t_face + 0.01) + rad_d * (r * 0.74)
        m.add(BLACK, *g.obox(mc, rad_d * (mlen * 0.5), tan_d * (mw * 0.5), en * 0.01), piece=marks_piece)
    for ang, frac, hw, off in ((math.radians(145), 0.50, 0.045, 0.022), (math.radians(30), 0.74, 0.030, 0.036)):
        hdir = math.cos(ang) * ex + math.sin(ang) * ez
        tdir = -math.sin(ang) * ex + math.cos(ang) * ez
        hc = c + en * (t_face + off) + hdir * (r * frac * 0.42)
        m.add(BRASS, *g.obox(hc, hdir * (r * frac * 0.52), tdir * max(0.008, r * hw), en * 0.009),
              piece=hands_piece)


# =========================================================================== 21. Cannon port (embrasure)
def _cannon_port(m: ds._Mesh, v):
    w, h, d, splay = v["width"], v["height"], v["depth"], v["splay"]
    hw = w * 0.5
    throat_hw = max(0.14, hw * (1.0 - min(0.65, splay)))
    # left & right splayed granite cheek walls narrowing from outer face (y=0) to inner throat (y=d)
    l_cheek = Polygon([(-hw, 0.0), (-hw + 0.08, 0.0), (-throat_hw, d), (-hw, d)])
    r_cheek = Polygon([(hw, 0.0), (hw, d), (throat_hw, d), (hw - 0.08, 0.0)])
    g.add_poly_z(m, GRANITE, l_cheek, 0.08, h - 0.08, piece="splayed cheeks")
    g.add_poly_z(m, GRANITE, r_cheek, 0.08, h - 0.08, piece="splayed cheeks")
    # sloped drainage sill dipping gently toward outside (-y)
    sill_prof = Polygon([(0.0, 0.0), (d, 0.0), (d, 0.14), (0.0, 0.06)])
    g.add_poly_x(m, STONE, sill_prof, -hw, hw, piece="sloped sill")
    # dressed exterior sill apron & stone lintel head with proud keystone
    m.add(GRANITE, *g.box(-hw - 0.14, -0.09, -0.04, hw + 0.14, 0.04, 0.06), piece="outer sill")
    m.add(STONE, *g.box(-hw - 0.16, -0.08, h - 0.10, hw + 0.16, d, h + 0.12), piece="lintel")
    m.add(GRANITE, *g.box(-0.14, -0.13, h - 0.12, 0.14, 0.02, h + 0.18), piece="keystone")
    # exterior dressed stone alternating jamb quoins
    n_q = max(3, int(round((h - 0.16) / 0.22)))
    qz = (h - 0.16) / n_q
    for i in range(n_q):
        za = 0.06 + i * qz + 0.008
        zb = 0.06 + (i + 1) * qz - 0.008
        qw = 0.19 if i % 2 == 0 else 0.13
        m.add(STONE, *g.box(-hw - qw, -0.09, za, -hw + 0.04, 0.04, zb), piece="jambs")
        m.add(STONE, *g.box(hw - 0.04, -0.09, za, hw + qw, 0.04, zb), piece="jambs")
    # flat arch voussoir lintel blocks flanking the proud keystone
    for sx in (-1.0, 1.0):
        for k, (f0, f1) in enumerate(((0.16, 0.44), (0.46, 0.74), (0.76, 1.04))):
            xa, xb = sx * (hw * f0), sx * (hw * f1)
            lo, hi = min(xa, xb), max(xa, xb)
            m.add(GRANITE if k == 1 else STONE,
                  *g.box(lo, -0.105, h - 0.10, hi, 0.02, h + 0.14),
                  piece="keystone" if k == 1 else "lintel")
    # timber recoil hurter beam at inner throat + iron port shutter ring bolts
    m.add(BELIAN, *g.box(-throat_hw - 0.06, d - 0.12, 0.12, throat_hw + 0.06, d, 0.24), piece="hurter beam")
    for sx in (-1.0, 1.0):
        m.add(IRON, *g.torus((sx * (hw + 0.06), -0.09, h * 0.52), (0, 1, 0), 0.055, 0.014, n1=10, n2=6),
              piece="port rings")
    # cast-iron cannon muzzle peering out from inner throat
    mr = min(0.11, throat_hw * 0.42, (h - 0.28) * 0.28)
    mz = 0.18 + (h - 0.28) * 0.46
    m.add(IRON, *g.cyl((0.0, d, mz), (0.0, d * 0.22, mz), mr * 1.12, mr * 0.96, n=14), piece="cannon muzzle")
    m.add(IRON, *g.torus((0.0, d * 0.26, mz), (0, 1, 0), mr * 1.04, mr * 0.20, n1=14, n2=6), piece="cannon muzzle")


# =========================================================================== 22. Eight-sided gun redoubt
def _gun_redoubt(m: ds._Mesh, v):
    diam, wh, n_emb, banq = v["diameter"], v["wall_h"], int(v["embrasures"]), v["banquette"]
    r_out = diam * 0.5
    wall_t = 0.78
    r_in = max(1.6, r_out - wall_t)
    ph = math.pi / 8.0
    ang8 = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False) + ph

    def _oct(rad):
        return orient(Polygon([(rad * math.cos(a), rad * math.sin(a)) for a in ang8]), 1.0)

    # battered granite foundation ring + inner stone gun deck floor
    m.add(GRANITE, *g.prism_n(0, 0, 0.0, 0.55, r_out * 1.08, r_out * 1.02, n=8, phase=ph), piece="scarp plinth")
    g.add_poly_z(m, STONE, _oct(r_in + 0.05), 0.55, 0.72, piece="platform floor")
    # raised inner firing banquette step ring around inside of wall
    r_banq = max(1.0, r_in - min(banq, (r_in - 1.0) * 0.75))
    g.add_poly_z(m, GRANITE, _oct(r_in + 0.02).difference(_oct(r_banq)), 0.72, 1.22, piece="banquette")
    # main perimeter parapet wall (leaving side 0 open at bottom as sally-port entrance)
    par_low = wh * 0.62
    g.add_poly_z(m, LIME, _oct(r_out).difference(_oct(r_in)), 0.55, par_low, piece="lower wall")
    # upper merlon segments separated by splayed cannon embrasures on up to 8 sides
    for k in range(8):
        a0 = ph + k * math.pi / 4.0
        a1 = a0 + math.pi / 4.0
        p0 = np.array([r_out * math.cos(a0), r_out * math.sin(a0)])
        p1 = np.array([r_out * math.cos(a1), r_out * math.sin(a1)])
        q0 = np.array([r_in * math.cos(a0), r_in * math.sin(a0)])
        q1 = np.array([r_in * math.cos(a1), r_in * math.sin(a1)])
        if k < n_emb:
            # leave splayed central cannon notch between two solid merlon cheeks
            for u0, u1, v0, v1 in ((0.0, 0.28, 0.0, 0.38), (0.72, 1.0, 0.62, 1.0)):
                poly = Polygon([
                    p0 + (p1 - p0) * u0, p0 + (p1 - p0) * u1,
                    q0 + (q1 - q0) * v1, q0 + (q1 - q0) * v0,
                ])
                g.add_poly_z(m, LIME, poly, par_low, wh - 0.14, piece="parapet merlons")
                g.add_poly_z(m, STONE, poly.buffer(0.03), wh - 0.14, wh, piece="coping")
        else:
            poly = Polygon([p0, p1, q1, q0])
            g.add_poly_z(m, LIME, poly, par_low, wh - 0.14, piece="parapet merlons")
            g.add_poly_z(m, STONE, poly.buffer(0.03), wh - 0.14, wh, piece="coping")
    # central stone gun pivot ring & ammunition chest
    m.add(GRANITE, *g.cyl((0, 0, 0.72), (0, 0, 0.86), min(1.2, r_banq * 0.55), n=16), piece="pivot ring")
    m.add(IRON, *g.torus((0, 0, 0.88), (0, 0, 1), min(1.05, r_banq * 0.48), 0.04, n1=20, n2=6), piece="traverse rail")
    m.add(BELIAN, *g.box(-0.65, -0.38, 0.86, 0.65, 0.38, 1.50), piece="ammo locker")


# =========================================================================== 23. Fort gateway with date stone (doorlike wall)
def _fort_gateway(m: ds._Mesh, v):
    w, h, d, nv = v["width"], v["height"], v["depth"], int(v["voussoirs"])
    hw = w * 0.5
    r = min(hw, h * 0.48)
    sp = h - r
    fw = min(0.14, w * 0.065)
    # arched stone inner reveal lining inside wall opening
    outer = g.arch_poly(w, h, "round", n=24)
    inner = outer.buffer(-fw, join_style=2)
    g.add_poly_y(m, GRANITE, outer.difference(inner), 0.0, max(0.12, d - 0.02), piece="arch lining")
    # rusticated stone jamb piers flanking gateway on front face (y <= 0)
    n_q = max(4, int(round(sp / 0.38)))
    qz = sp / n_q
    for i in range(n_q):
        bw = 0.44 if (i % 2 == 0) else 0.30
        za, zb = i * qz + 0.015, (i + 1) * qz - 0.015
        m.add(STONE, *g.box(-hw - bw, -0.14, za, -hw + 0.02, 0.02, zb), piece="rusticated jambs")
        m.add(STONE, *g.box(hw - 0.02, -0.14, za, hw + bw, 0.02, zb), piece="rusticated jambs")
    # radiating wedge stone voussoirs + bold keystone
    nv = max(7, nv | 1)
    da = math.pi / nv
    mid = nv // 2
    for i in range(nv):
        a0, a1 = i * da + 0.01, (i + 1) * da - 0.01
        is_key = (i == mid)
        r_in = r * 0.98
        r_out = r + (0.42 if is_key else (0.30 if i % 2 == 0 else 0.24))
        yp = -0.18 if is_key else (-0.12 if i % 2 == 0 else -0.09)
        pts = [
            (r_in * math.cos(a0), sp + r_in * math.sin(a0)),
            (r_out * math.cos(a0), sp + r_out * math.sin(a0)),
            (r_out * math.cos(a1), sp + r_out * math.sin(a1)),
            (r_in * math.cos(a1), sp + r_in * math.sin(a1)),
        ]
        g.add_poly_y(m, GRANITE if is_key else STONE, Polygon(pts), yp, 0.02,
                     piece="keystone" if is_key else "voussoirs")
    # framed date / coat-of-arms stone tablet & pedimented cornice above arch
    z_tab = h + 0.36
    tw = min(w * 0.62, 1.65)
    m.add(STONE, *g.box(-tw * 0.56, -0.14, z_tab, tw * 0.56, 0.02, z_tab + 0.58), piece="tablet frame")
    m.add(PLASTER, *g.box(-tw * 0.44, -0.17, z_tab + 0.09, tw * 0.44, -0.10, z_tab + 0.49), piece="date stone")
    m.add(GOLD, *g.box(-tw * 0.28, -0.19, z_tab + 0.22, tw * 0.28, -0.16, z_tab + 0.36), piece="date plaque")
    m.add(GRANITE, *g.box(-hw - 0.48, -0.22, z_tab + 0.58, hw + 0.48, 0.02, z_tab + 0.78), piece="hood cornice")
    # heavy recessed double belian timber doors with wrought-iron strap hinges & studs
    yd = max(0.12, d * 0.55)
    left_leaf = inner.intersection(sbox(-hw, 0.0, -0.018, h))
    right_leaf = inner.intersection(sbox(0.018, 0.0, hw, h))
    g.add_poly_y(m, BELIAN, left_leaf, yd - 0.05, yd + 0.05, piece="gate leaves")
    g.add_poly_y(m, BELIAN, right_leaf, yd - 0.05, yd + 0.05, piece="gate leaves")
    for zh in (0.45, sp * 0.55, sp - 0.22):
        m.add(IRON, *g.box(-hw + fw, yd - 0.07, zh - 0.04, -0.12, yd - 0.04, zh + 0.04), piece="iron straps")
        m.add(IRON, *g.box(0.12, yd - 0.07, zh - 0.04, hw - fw, yd - 0.04, zh + 0.04), piece="iron straps")
    for sx in (-1.0, 1.0):
        m.add(BRASS, *g.torus((sx * 0.18, yd - 0.08, 1.25), (0, 1, 0), 0.09, 0.016, n1=12, n2=6),
              piece="ring handles")


# =========================================================================== 24. Old cannon on wooden carriage
def _cannon(m: ds._Mesh, v):
    L, cal, wd, elev = v["length"], v["calibre"], v["wheel_d"], v["elev"]
    wr = wd * 0.5
    br_breech = max(cal * 1.18, 0.14)
    br_muzzle = br_breech * 0.66
    # naval/fortress wooden truck carriage centred around x=0, pointing toward -y!
    track = max(0.68, br_breech * 3.8)
    ax_y_f = -L * 0.24
    ax_y_r = L * 0.28
    ax_z = wr
    # 4 heavy wooden truck wheels with iron tyres, hub rings & axle linchpins
    for ay in (ax_y_f, ax_y_r):
        m.add(BELIAN, *g.box(-track * 0.58, ay - 0.08, ax_z - 0.07, track * 0.58, ay + 0.08, ax_z + 0.07),
              piece="axletrees")
        for sx in (-1.0, 1.0):
            wx0, wx1 = sx * track * 0.44, sx * (track * 0.44 + 0.11)
            m.add(WOOD, *g.cyl((wx0, ay, ax_z), (wx1, ay, ax_z), wr, wr, n=18), piece="wheels")
            m.add(IRON, *g.torus((0.5 * (wx0 + wx1), ay, ax_z), (1, 0, 0), wr * 0.98, 0.024, n1=20, n2=6),
                  piece="wheel tyres")
            m.add(IRON, *g.cyl((wx1, ay, ax_z), (wx1 + sx * 0.055, ay, ax_z), wr * 0.26, wr * 0.20, n=12),
                  piece="wheel tyres")
            m.add(BRASS, *g.cyl((wx1 + sx * 0.04, ay, ax_z - 0.04), (wx1 + sx * 0.04, ay, ax_z + 0.04), 0.012, n=6),
                  piece="brass fittings")
    # carriage bed transom & stepped timber side cheeks with iron bolts & breeching rings
    z_bed = ax_z + 0.06
    cheek_h = max(0.36, br_breech * 2.4)
    cw = track * 0.34
    m.add(TIMBER, *g.box(-cw, ax_y_f - 0.10, z_bed, cw, ax_y_r + 0.14, z_bed + 0.12), piece="carriage bed")
    cheek_poly = Polygon([
        (ax_y_f - 0.12, z_bed), (ax_y_r + 0.20, z_bed),
        (ax_y_r + 0.20, z_bed + cheek_h * 0.42), (ax_y_r + 0.02, z_bed + cheek_h * 0.42),
        (ax_y_r + 0.02, z_bed + cheek_h * 0.68), (ax_y_f + 0.25, z_bed + cheek_h * 0.68),
        (ax_y_f + 0.25, z_bed + cheek_h), (ax_y_f - 0.12, z_bed + cheek_h),
    ])
    for sx in (-1.0, 1.0):
        xa, xb = (cw - 0.09, cw + 0.03) if sx > 0 else (-cw - 0.03, -cw + 0.09)
        g.add_poly_x(m, BELIAN, cheek_poly, xa, xb, piece="carriage cheeks")
        # breeching eye-ring on each cheek
        m.add(IRON, *g.torus((sx * (cw + 0.055), ax_y_r - 0.06, z_bed + cheek_h * 0.34), (0, 1, 0),
                             0.055, 0.014, n1=12, n2=6), piece="breeching rings")
        # bolt heads along carriage cheek
        for by in (ax_y_f + 0.02, 0.5 * (ax_y_f + ax_y_r), ax_y_r + 0.08):
            m.add(BRASS, *g.cyl((sx * (cw + 0.02), by, z_bed + cheek_h * 0.22),
                                (sx * (cw + 0.055), by, z_bed + cheek_h * 0.22), 0.022, n=8), piece="brass fittings")
    # elevation quoin wedge with timber handle under breech
    m.add(WOOD, *g.box(-cw * 0.55, ax_y_r - 0.14, z_bed + 0.12, cw * 0.55, ax_y_r + 0.12, z_bed + 0.28),
          piece="quoin wedge")
    m.add(TIMBER, *g.cyl((0.0, ax_y_r + 0.12, z_bed + 0.20), (0.0, ax_y_r + 0.26, z_bed + 0.20), 0.026, n=8),
          piece="quoin wedge")
    # lathe-turned tapered cast-iron cannon barrel pivoted at trunnions & tilted by elev
    z_trun = z_bed + cheek_h + br_breech * 0.15
    y_trun = ax_y_f + 0.08
    prof = [
        (0.0, -0.46 * L), (br_breech * 0.34, -0.44 * L), (br_breech * 0.36, -0.39 * L),
        (br_breech * 0.22, -0.36 * L), (br_breech * 1.04, -0.32 * L), (br_breech * 1.12, -0.28 * L),
        (br_breech * 1.00, -0.26 * L), (br_breech * 0.90, -0.02 * L), (br_breech * 0.98, 0.01 * L),
        (br_breech * 0.85, 0.04 * L), (br_muzzle * 1.02, 0.42 * L), (br_muzzle * 1.24, 0.50 * L),
        (br_muzzle * 1.12, 0.56 * L), (cal * 0.52, 0.56 * L), (cal * 0.48, 0.42 * L), (0.0, 0.42 * L),
    ]
    Vb, Fb = sw.lathe(prof, n=24)
    a = math.radians(elev)
    ca, sa = math.cos(a), math.sin(a)
    Vx = Vb[:, 0]
    Vy = y_trun - Vb[:, 2] * ca - Vb[:, 1] * sa
    Vz = z_trun + Vb[:, 2] * sa - Vb[:, 1] * ca
    Vb_rot = np.column_stack([Vx, Vy, Vz])
    m.add(IRON, *g.orient_out(Vb_rot, Fb), piece="cannon barrel")
    # decorative brass reinforcing astragal rings around barrel
    b_axis = np.array([0.0, -ca, sa])
    for frac, rad in ((-0.28, br_breech * 1.10), (0.01, br_breech * 0.96), (0.49, br_muzzle * 1.22)):
        rc = np.array([0.0, y_trun, z_trun]) + b_axis * (frac * L)
        m.add(BRASS, *g.torus(rc, b_axis, rad, max(0.012, br_breech * 0.08), n1=20, n2=6), piece="brass fittings")
    # trunnions + iron cap-squares clamping barrel to cheeks
    m.add(IRON, *g.cyl((-cw - 0.08, y_trun, z_trun), (cw + 0.08, y_trun, z_trun), br_breech * 0.34, n=12),
          piece="trunnions")
    for sx in (-1.0, 1.0):
        m.add(DARK, *g.box(sx * cw - 0.07, y_trun - 0.12, z_trun - 0.04,
                           sx * cw + 0.07, y_trun + 0.12, z_trun + br_breech * 0.45), piece="cap squares")
    # pyramid stack of 4 iron cannonballs resting neatly beside carriage
    ball_r = max(0.065, cal * 0.48)
    bx0, by0 = track * 0.72 + ball_r, ax_y_r * 0.5
    ts_b = np.linspace(-math.pi / 2.0, math.pi / 2.0, 8)
    ball_p = [(0.0, -ball_r)] + [(ball_r * math.cos(t), ball_r * math.sin(t)) for t in ts_b[1:-1]] + [(0.0, ball_r)]
    for dx_b, dy_b, dz_b in (
        (-ball_r, -ball_r * 0.6, ball_r), (ball_r, -ball_r * 0.6, ball_r),
        (0.0, ball_r * 1.12, ball_r), (0.0, 0.0, ball_r * 2.62),
    ):
        m.add(DARK, *g.lathe(ball_p, n=12, cx=bx0 + dx_b, cy=by0 + dy_b, cz=dz_b), piece="cannonballs")


# =========================================================================== 25. Rifle slit (loophole) (wall)
def _rifle_slit(m: ds._Mesh, v):
    w, h, d, cross = v["width"], v["height"], v["depth"], int(v["cross"])
    hw = w * 0.5
    slit_hw = min(0.055, hw * 0.32)
    # splayed masonry inner cheeks narrowing from inside (y=d) to narrow exterior slit (y=0)
    l_poly = Polygon([(-hw, 0.0), (-slit_hw, 0.0), (-hw + 0.05, d), (-hw, d)])
    r_poly = Polygon([(hw, 0.0), (hw, d), (hw - 0.05, d), (slit_hw, 0.0)])
    g.add_poly_z(m, STONE, l_poly, 0.05, h - 0.05, piece="splayed cheeks")
    g.add_poly_z(m, STONE, r_poly, 0.05, h - 0.05, piece="splayed cheeks")
    # top & bottom stone framing blocks
    m.add(GRANITE, *g.box(-hw - 0.06, -0.05, -0.02, hw + 0.06, d, 0.08), piece="sill")
    m.add(GRANITE, *g.box(-hw - 0.06, -0.05, h - 0.08, hw + 0.06, d, h + 0.04), piece="lintel")
    # dressed outer stone surround plate with narrow rifle slit (and optional cross-slit)
    outer = sbox(-hw - 0.05, 0.0, hw + 0.05, h)
    slit = sbox(-slit_hw, 0.10, slit_hw, h - 0.10)
    if cross:
        slit = slit.union(sbox(-hw * 0.65, h * 0.46, hw * 0.65, h * 0.54))
    slit = slit.union(Point(0.0, 0.16).buffer(slit_hw * 1.45, resolution=10))
    slit = slit.union(Point(0.0, h - 0.16).buffer(slit_hw * 1.45, resolution=10))
    g.add_poly_y(m, STONE, outer.difference(slit), -0.05, 0.06, piece="face stone")
    # dark shadow backdrop inside deep recess
    m.add(DARK, *g.box(-hw + 0.04, d - 0.04, 0.08, hw - 0.04, d, h - 0.08), piece="recess shadow")


# =========================================================================== 26. Round castle tower (drum tower)
def _drum_tower(m: ds._Mesh, v):
    diam, h, bat, nm = v["diameter"], v["height"], v["batter"], int(v["merlons"])
    r_top = diam * 0.5
    r_bot = r_top + bat
    par_h = 1.05
    body_h = max(2.8, h - par_h)
    pl_h = min(1.0, body_h * 0.14)
    n_seg = 24
    # stone base plinth
    m.add(GRANITE, *g.prism_n(0, 0, 0.0, pl_h, r_bot * 1.06, r_bot * 1.01, n=n_seg), piece="base plinth")
    # battered cylindrical whitewashed tower shaft
    m.add(LIME, *g.prism_n(0, 0, pl_h, body_h, r_bot, r_top, n=n_seg), piece="tower wall")
    # moulded string course & corbel ring below parapet
    m.add(STONE, *g.torus((0, 0, body_h * 0.52), (0, 0, 1), 0.5 * (r_bot + r_top) + 0.02, 0.08, n1=24, n2=6),
          piece="string course")
    r_par = r_top + 0.22
    m.add(GRANITE, *g.prism_n(0, 0, body_h - 0.35, body_h, r_top * 1.01, r_par, n=n_seg), piece="parapet corbel")
    # parapet breastwork ring + crenellated merlons around circumference
    ring_out = Point(0, 0).buffer(r_par, resolution=14)
    ring_in = Point(0, 0).buffer(max(0.4, r_par - 0.36), resolution=14)
    g.add_poly_z(m, LIME, ring_out.difference(ring_in), body_h, body_h + par_h * 0.45, piece="parapet wall")
    da = 2.0 * math.pi / nm
    for k in range(nm):
        a0 = k * da
        a1 = a0 + da * 0.56
        ts = np.linspace(a0, a1, 5)
        pts = ([(r_par * math.cos(t), r_par * math.sin(t)) for t in ts]
               + [((r_par - 0.36) * math.cos(t), (r_par - 0.36) * math.sin(t)) for t in reversed(ts)])
        poly = Polygon(pts)
        g.add_poly_z(m, LIME, poly, body_h + par_h * 0.45, body_h + par_h - 0.10, piece="merlons")
        g.add_poly_z(m, STONE, poly.buffer(0.02), body_h + par_h - 0.10, body_h + par_h, piece="merlon caps")
    # recessed arched entry door at ground (-y)
    m.add(STONE, *g.box(-0.72, -r_bot - 0.08, 0.0, 0.72, -r_bot + 0.24, 2.25), piece="door surround")
    m.add(BELIAN, *g.box(-0.52, -r_bot - 0.10, 0.0, 0.52, -r_bot + 0.06, 2.05), piece="door")
    # two tiers of dark narrow slit/arched windows around tower
    for tier, zf in enumerate((0.36, 0.74)):
        zw = body_h * zf
        rw = r_bot + (r_top - r_bot) * zf
        for k in range(6):
            ang = math.pi / 6.0 + k * math.pi / 3.0
            ca, sa = math.cos(ang), math.sin(ang)
            u = np.array([ca, sa, 0.0])
            tan = np.array([-sa, ca, 0.0])
            m.add(DARK, *g.obox(u * rw + np.array([0, 0, zw]), u * 0.10, tan * 0.18, np.array([0, 0, 0.52])),
                  piece="windows")
    # low tiled conical roof + central turret cap inside battlements
    m.add(TILE, *g.prism_n(0, 0, body_h + 0.05, body_h + 1.35, r_par - 0.34, 0.0, n=n_seg), piece="roof cone")


# =========================================================================== 27. Belian stake palisade
def _palisade(m: ds._Mesh, v):
    L, h, sd, has_walk = v["length"], v["height"], v["stake_d"], int(v["walkway"])
    hl = L * 0.5
    n_st = max(6, int(round(L / (sd * 1.02))))
    step = L / n_st
    r = sd * 0.5
    # row of close-set cylindrical belian stakes with sharpened conical tips
    for i in range(n_st):
        x = -hl + (i + 0.5) * step
        # deterministic natural height variation
        jitter = 0.08 * math.sin(i * 1.7 + 0.4)
        hi = max(1.2, h + jitter)
        tip_h = sd * 1.65
        m.add(BELIAN, *g.cyl((x, 0.0, 0.0), (x, 0.0, hi - tip_h), r, r * 0.96, n=10), piece="stakes")
        m.add(TIMBER, *g.cyl((x, 0.0, hi - tip_h), (x, 0.0, hi), r * 0.96, 0.0, n=10), piece="stake tips")
    # two heavy horizontal rear binding rails + iron tie bolts
    for zr in (h * 0.28, h * 0.68):
        m.add(TIMBER, *g.box(-hl, r * 0.85, zr - 0.09, hl, r * 0.85 + 0.14, zr + 0.09), piece="binding rails")
    # diagonal rear timber buttress braces
    n_br = max(2, int(round(L / 2.2)) + 1)
    for bx in np.linspace(-hl + 0.45, hl - 0.45, n_br):
        m.add(BELIAN, *g.cyl((bx, r + 0.08, h * 0.68), (bx, r + 1.15, 0.0), 0.08, n=8), piece="buttresses")
    # optional raised timber sentry firing step / walkway behind palisade
    if has_walk:
        zh = max(0.85, h - 1.35)
        m.add(TIMBER, *g.box(-hl + 0.1, r + 0.14, zh - 0.08, hl - 0.1, r + 1.05, zh), piece="walkway deck")
        for bx in np.linspace(-hl + 0.35, hl - 0.35, n_br):
            m.add(BELIAN, *g.cyl((bx, r + 0.92, 0.0), (bx, r + 0.92, zh - 0.06), 0.075, n=8), piece="walkway posts")


# =========================================================================== 28. Coat of arms cartouche (facade)
def _coat_of_arms(m: ds._Mesh, v):
    w, h, rel, has_crown = v["width"], v["height"], v["relief"], int(v["crown"])
    hw = w * 0.5
    # ALL vertices strictly y <= 0!
    # ornate scalloped stone backing cartouche flush at y = 0
    cz = h * 0.52
    back = (Point(0.0, cz).buffer(min(hw * 0.78, h * 0.36), resolution=16)
            .union(sbox(-hw * 0.82, cz - h * 0.18, hw * 0.82, cz + h * 0.18)))
    g.add_poly_y(m, STONE, back, -rel * 0.38, 0.0, piece="cartouche plate")
    # heraldic heater shield (pointed bottom) protruding forward
    sw_h = hw * 0.56
    sh_top = h * (0.74 if has_crown else 0.84)
    sh_bot = h * 0.24
    sh_mid = sh_bot + (sh_top - sh_bot) * 0.46
    shield_pts = [
        (-sw_h, sh_top), (sw_h, sh_top), (sw_h, sh_mid),
        (sw_h * 0.65, sh_bot + (sh_mid - sh_bot) * 0.42), (0.0, sh_bot),
        (-sw_h * 0.65, sh_bot + (sh_mid - sh_bot) * 0.42), (-sw_h, sh_mid),
    ]
    shield = Polygon(shield_pts)
    g.add_poly_y(m, YELLOW, shield, -rel * 0.82, -rel * 0.34, piece="shield field")
    # raised Brooke-style heraldic cross (left black / right red quarters)
    cw = sw_h * 0.28
    mid_z = 0.5 * (sh_top + sh_bot) + 0.04 * h
    cross_l = sbox(-sw_h, mid_z - cw, 0.0, mid_z + cw).union(sbox(-cw, sh_bot, 0.0, sh_top)).intersection(shield)
    cross_r = sbox(0.0, mid_z - cw, sw_h, mid_z + cw).union(sbox(0.0, sh_bot, cw, sh_top)).intersection(shield)
    g.add_poly_y(m, BLACK, cross_l, -rel, -rel * 0.78, piece="heraldic cross left")
    g.add_poly_y(m, RED, cross_r, -rel, -rel * 0.78, piece="heraldic cross right")
    # gilded centre crown boss on cross
    m.add(GOLD, *g.cyl((0.0, -rel * 0.90, mid_z), (0.0, -rel * 1.15, mid_z), cw * 0.85, n=12), piece="shield boss")
    # curling leafy mantling plumes left & right of shield (strictly y <= 0)
    for sx in (-1.0, 1.0):
        for k, (zf, rx) in enumerate(((0.66, 0.76), (0.50, 0.86), (0.34, 0.72))):
            plume = Point(sx * hw * rx, h * zf).buffer(min(hw, h) * 0.16, resolution=10)
            g.add_poly_y(m, LIME, plume, -rel * 0.78, -rel * 0.32, piece="mantling")
    # optional crown / helmet crest above shield
    if has_crown:
        cw_cr = sw_h * 0.75
        cr_pts = [
            (-cw_cr, sh_top + 0.03), (cw_cr, sh_top + 0.03),
            (cw_cr * 1.15, h * 0.94), (cw_cr * 0.55, sh_top + (h * 0.94 - sh_top) * 0.55),
            (0.0, h * 0.99), (-cw_cr * 0.55, sh_top + (h * 0.94 - sh_top) * 0.55),
            (-cw_cr * 1.15, h * 0.94),
        ]
        g.add_poly_y(m, GOLD, Polygon(cr_pts), -rel * 0.92, -rel * 0.32, piece="crest crown")
    # curved motto scroll ribbon below shield
    rib_pts = [
        (-hw * 0.92, h * 0.14), (-hw * 0.45, h * 0.04), (0.0, h * 0.08),
        (hw * 0.45, h * 0.04), (hw * 0.92, h * 0.14),
        (hw * 0.85, h * 0.24), (hw * 0.42, h * 0.15), (0.0, h * 0.19),
        (-hw * 0.42, h * 0.15), (-hw * 0.85, h * 0.24),
    ]
    g.add_poly_y(m, PLASTER, Polygon(rib_pts), -rel * 0.86, -rel * 0.30, piece="motto ribbon")


# =========================================================================== 29. Ornate cast-iron lamp post
def _lamp_post(m: ds._Mesh, v):
    h, na, reach, lan = v["height"], int(v["arms"]), v["reach"], v["lantern"]
    # substantial octagonal moulded pedestal base + decorative collar
    ped_h = min(1.20, h * 0.30)
    m.add(GRANITE, *g.prism_n(0, 0, 0.0, 0.22, 0.44, 0.38, n=8, phase=math.pi / 8), piece="plinth")
    m.add(IRON, *g.prism_n(0, 0, 0.22, ped_h * 0.72, 0.32, 0.25, n=8, phase=math.pi / 8), piece="pedestal")
    m.add(IRON, *g.lathe([
        (0.0, 0.0), (0.27, 0.0), (0.23, 0.08), (0.16, 0.18), (0.13, ped_h * 0.28), (0.0, ped_h * 0.28),
    ], n=14, cz=ped_h * 0.72), piece="base moulding")
    # fluted tapered cast-iron column shaft + ladder rest cross-bar
    z_top = h - lan * 0.95
    m.add(IRON, *g.cyl((0, 0, ped_h), (0, 0, z_top), 0.12, 0.08, n=14), piece="post shaft")
    m.add(IRON, *g.cyl((-0.34, 0.0, z_top - 0.55), (0.34, 0.0, z_top - 0.55), 0.022, n=8), piece="ladder bar")
    m.add(IRON, *g.torus((0, 0, z_top - 0.08), (0, 0, 1), 0.11, 0.032, n1=16, n2=6), piece="capital")

    def _add_lantern(cx, cy, cz):
        lr = lan * 0.42
        # cast-iron frog cradle + glowing hexagonal glass lantern + copper pagoda cap & finial
        m.add(IRON, *g.prism_n(cx, cy, cz, cz + lan * 0.18, lr * 0.45, lr * 0.82, n=6), piece="lantern cradles")
        m.add(LIGHT, *g.prism_n(cx, cy, cz + lan * 0.18, cz + lan * 0.72, lr * 0.78, lr * 0.96, n=6),
              piece="lantern glass")
        for k in range(6):
            ang = k * math.pi / 3.0
            ca, sa = math.cos(ang), math.sin(ang)
            m.add(IRON, *g.cyl((cx + lr * 0.80 * ca, cy + lr * 0.80 * sa, cz + lan * 0.18),
                               (cx + lr * 0.98 * ca, cy + lr * 0.98 * sa, cz + lan * 0.72), 0.014, n=6),
                  piece="lantern ribs")
        m.add(COPPER, *g.prism_n(cx, cy, cz + lan * 0.72, cz + lan * 1.05, lr * 1.16, lr * 0.16, n=6),
              piece="lantern caps")
        m.add(GOLD, *g.cyl((cx, cy, cz + lan * 1.05), (cx, cy, cz + lan * 1.24), 0.028, 0.006, n=8),
              piece="finials")

    if na == 1:
        _add_lantern(0.0, 0.0, z_top)
    else:
        # central small finial + na scrolled brackets carrying lantern heads
        m.add(GOLD, *g.cyl((0, 0, z_top), (0, 0, z_top + 0.35), 0.045, 0.01, n=8), piece="finials")
        for k in range(na):
            ang = k * 2.0 * math.pi / na
            ca, sa = math.cos(ang), math.sin(ang)
            # S-curved cast-iron scroll arm
            pts = [
                [0.06 * ca, 0.06 * sa, z_top - 0.32],
                [reach * 0.45 * ca, reach * 0.45 * sa, z_top - 0.20],
                [reach * 0.85 * ca, reach * 0.85 * sa, z_top - 0.05],
                [reach * ca, reach * sa, z_top + 0.05],
            ]
            m.add(IRON, *g.pipe(pts, 0.028, n=8), piece="scroll arms")
            # decorative scroll volute ring under each arm
            vc = np.array([reach * 0.42 * ca, reach * 0.42 * sa, z_top - 0.34])
            m.add(IRON, *g.torus(vc, (-sa, ca, 0.0), min(0.14, reach * 0.22), 0.016, n1=12, n2=6),
                  piece="scroll arms")
            _add_lantern(reach * ca, reach * sa, z_top + 0.04)


# =========================================================================== 30. Mooring bollard
def _bollard(m: ds._Mesh, v):
    h, diam, bitts, pl = v["height"], v["diameter"], int(v["bitts"]), v["plate"]
    r = diam * 0.5
    plate_h = 0.07
    pw = pl if bitts == 2 else max(diam * 1.8, pl * 0.65)
    pd = max(diam * 1.75, 0.44)
    # heavy bevelled cast-iron base plate + anchor bolts
    m.add(IRON, *g.box(-pw * 0.5, -pd * 0.5, 0.0, pw * 0.5, pd * 0.5, plate_h), piece="base plate")
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(STEEL, *g.prism_n(sx * (pw * 0.5 - 0.08), sy * (pd * 0.5 - 0.08), plate_h, plate_h + 0.045,
                                    0.035, 0.035, n=6), piece="anchor bolts")
    # single or double-bitt waisted turned bollard posts
    xs = (-pw * 0.25, pw * 0.25) if bitts == 2 else (0.0,)
    bh = h - plate_h
    prof = [
        (0.0, 0.0), (r * 1.18, 0.0), (r * 1.10, bh * 0.14), (r * 0.80, bh * 0.32),
        (r * 0.74, bh * 0.60), (r * 0.88, bh * 0.74), (r * 1.16, bh * 0.82),
        (r * 1.12, bh * 0.92), (r * 0.72, bh * 0.98), (0.0, bh),
    ]
    for cx in xs:
        m.add(IRON, *g.lathe(prof, n=20, cx=cx, cy=0.0, cz=plate_h), piece="bollard body")
    if bitts == 2:
        # horizontal cross warping bar between double bitts
        m.add(DARK, *g.cyl((xs[0], 0.0, plate_h + bh * 0.44), (xs[1], 0.0, plate_h + bh * 0.44),
                           r * 0.28, n=10), piece="cross bar")
    else:
        # single bollard side warping horns
        m.add(DARK, *g.cyl((-r * 1.55, 0.0, plate_h + bh * 0.58), (r * 1.55, 0.0, plate_h + bh * 0.58),
                           r * 0.24, n=10), piece="warping horns")


# =========================================================================== 31. Steel panel truss bridge (Bailey)
def _bailey_bridge(m: ds._Mesh, v):
    span, w, tiers, th = v["span"], v["width"], int(v["tiers"]), v["truss_h"]
    hs = span * 0.5
    hw = w * 0.5
    bay_n = max(3, int(round(span / 3.0)))
    bay_l = span / bay_n
    z_deck = 0.65
    # granite abutments + concrete bearing blocks + sloped approach ramps at both ends
    for sx in (-1.0, 1.0):
        xa, xb = (hs - 0.5, hs + 0.95) if sx > 0 else (-hs - 0.95, -hs + 0.5)
        m.add(GRANITE, *g.box(xa, -hw - 0.52, 0.0, xb, hw + 0.52, z_deck), piece="abutments")
        # stone abutment wing-wall end piers
        for sy in (-1.0, 1.0):
            wx0, wx1 = (hs + 0.25, hs + 0.95) if sx > 0 else (-hs - 0.95, -hs - 0.25)
            m.add(STONE, *g.box(wx0, sy * (hw + 0.20) - 0.24, z_deck, wx1, sy * (hw + 0.20) + 0.24, z_deck + 0.72),
                  piece="abutment piers")
        # sloped timber approach ramp descending from abutment
        ramp_poly = Polygon([(hs + 0.40, z_deck + 0.10), (hs + 1.85, 0.04), (hs + 1.85, 0.0), (hs + 0.40, z_deck)]) if sx > 0 else Polygon([(-hs - 0.40, z_deck + 0.10), (-hs - 0.40, z_deck), (-hs - 1.85, 0.0), (-hs - 1.85, 0.04)])
        g.add_poly_y(m, TIMBER, ramp_poly, -hw + 0.12, hw - 0.12, piece="timber deck")
    # underslung steel transoms & longitudinal stringers supporting timber deck
    for i in range(bay_n + 1):
        x = -hs + i * bay_l
        m.add(STEEL, *g.box(x - 0.08, -hw - 0.34, z_deck - 0.24, x + 0.08, hw + 0.34, z_deck), piece="transoms")
    for sy in (-0.75, -0.25, 0.25, 0.75):
        m.add(STEEL, *g.box(-hs, sy * hw - 0.05, z_deck - 0.12, hs, sy * hw + 0.05, z_deck), piece="stringers")
    # timber plank deck + steel wheel kerbs
    m.add(TIMBER, *g.box(-hs - 0.4, -hw + 0.10, z_deck, hs + 0.4, hw - 0.10, z_deck + 0.10), piece="timber deck")
    for sy in (-1.0, 1.0):
        m.add(BELIAN, *g.box(-hs - 0.4, sy * (hw - 0.18) - 0.08, z_deck + 0.10,
                             hs + 0.4, sy * (hw - 0.18) + 0.08, z_deck + 0.24), piece="deck kerbs")
    # modular Bailey steel truss side panels (1 or 2 tiers stacked) + pin gusset joints
    cr = 0.058
    dr = 0.038
    for sy in (-1.0, 1.0):
        yt = sy * (hw + 0.16)
        for t in range(tiers):
            z0 = z_deck + t * th
            z1 = z0 + th
            m.add(STEEL, *g.box(-hs, yt - cr, z0 - cr, hs, yt + cr, z0 + cr), piece="truss chords")
            m.add(STEEL, *g.box(-hs, yt - cr, z1 - cr, hs, yt + cr, z1 + cr), piece="truss chords")
            for i in range(bay_n):
                xa = -hs + i * bay_l
                xb = xa + bay_l
                xm = 0.5 * (xa + xb)
                m.add(STEEL, *g.cyl((xa, yt, z0), (xa, yt, z1), cr * 0.85, n=8), piece="truss verticals")
                m.add(STEEL, *g.cyl((xm, yt, z0), (xm, yt, z1), dr, n=6), piece="truss verticals")
                m.add(DARK, *g.cyl((xa, yt, z0), (xm, yt, z1), dr, n=6), piece="truss diagonals")
                m.add(DARK, *g.cyl((xm, yt, z1), (xb, yt, z0), dr, n=6), piece="truss diagonals")
                m.add(DARK, *g.cyl((xa, yt, z1), (xm, yt, z0), dr, n=6), piece="truss diagonals")
                m.add(DARK, *g.cyl((xm, yt, z0), (xb, yt, z1), dr, n=6), piece="truss diagonals")
                # horizontal mid-height chord tie bar & joint pin gussets
                m.add(IRON, *g.box(xa - 0.09, yt - cr * 1.25, z0 - 0.09, xa + 0.09, yt + cr * 1.25, z0 + 0.09),
                      piece="sway rakers")
                m.add(IRON, *g.box(xa - 0.09, yt - cr * 1.25, z1 - 0.09, xa + 0.09, yt + cr * 1.25, z1 + 0.09),
                      piece="sway rakers")
            m.add(STEEL, *g.cyl((hs, yt, z0), (hs, yt, z1), cr * 0.85, n=8), piece="truss verticals")
        # diagonal sway rakers tying truss verticals down to transom ends
        for i in range(0, bay_n + 1, max(1, bay_n // 5)):
            x = -hs + i * bay_l
            m.add(IRON, *g.cyl((x, yt, z_deck + th * 0.82), (x, sy * (hw + 0.34), z_deck - 0.12), 0.032, n=6),
                  piece="sway rakers")
    # overhead end portal bracing when 2 tiers tall, else steel entrance warning posts
    z_top_t = z_deck + tiers * th
    if tiers >= 2:
        for sx in (-1.0, 1.0):
            px = sx * hs
            m.add(STEEL, *g.box(px - 0.08, -hw - 0.20, z_top_t - 0.08, px + 0.08, hw + 0.20, z_top_t + 0.08),
                  piece="portal bracing")
            for sy in (-1.0, 1.0):
                m.add(STEEL, *g.cyl((px, sy * (hw + 0.16), z_top_t - 0.72), (px, sy * (hw - 0.55), z_top_t),
                                    0.04, n=6), piece="portal bracing")
    else:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                m.add(YELLOW, *g.cyl((sx * (hs + 0.60), sy * (hw + 0.20), z_deck + 0.72),
                                     (sx * (hs + 0.60), sy * (hw + 0.20), z_deck + 1.15), 0.045, n=8),
                      piece="end markers")


# =========================================================================== 32. Roof dormer window (Queen Anne)
def _dormer_window(m: ds._Mesh, v):
    w, h, d, pitch = v["width"], v["height"], v["depth"], v["pitch"]
    hw, hd = w * 0.5, d * 0.5
    # pitched roof apron base showing the dormer emerging cleanly out of a roof slope
    slope_rad = math.radians(pitch)
    apron_h = min(0.55, d * 0.32 * math.tan(slope_rad))
    apron_prof = Polygon([(-hd - 0.35, 0.0), (hd + 0.35, 0.0), (hd + 0.35, apron_h + 0.14),
                          (-hd - 0.35, 0.14)])
    g.add_poly_x(m, TILE, apron_prof, -hw - 0.45, hw + 0.45, piece="roof apron")
    # dormer side cheeks & rear enclosure
    z_base = 0.14
    z_eave = z_base + h * 0.72
    m.add(LIME, *g.box(-hw, -hd, z_base, -hw + 0.14, hd, z_eave), piece="cheeks")
    m.add(LIME, *g.box(hw - 0.14, -hd, z_base, hw, hd, z_eave), piece="cheeks")
    m.add(LIME, *g.box(-hw + 0.14, hd - 0.14, z_base, hw - 0.14, hd, z_eave), piece="cheeks")
    # front surround with stepped sill, moulded corner pilasters, louvered shutters & multi-pane sash window
    m.add(STONE, *g.box(-hw - 0.08, -hd - 0.11, z_base, hw + 0.08, -hd + 0.06, z_base + 0.11), piece="sill")
    for sx in (-1.0, 1.0):
        m.add(LIME, *g.box(sx * hw - 0.09, -hd - 0.06, z_base + 0.11, sx * hw + 0.09, -hd + 0.08, z_eave),
              piece="pilasters")
        m.add(STONE, *g.box(sx * hw - 0.11, -hd - 0.08, z_eave - 0.09, sx * hw + 0.11, -hd + 0.09, z_eave),
              piece="pilaster caps")
        # folded-back louvered colonial shutters on left & right of dormer face
        sh_w = min(0.28, w * 0.18)
        m.add(GREEN, *g.box(sx * (hw + sh_w * 0.52) - sh_w * 0.45, -hd - 0.05, z_base + 0.12,
                            sx * (hw + sh_w * 0.52) + sh_w * 0.45, -hd + 0.03, z_eave - 0.08), piece="shutters")
    # moulded eaves cornice with dentils
    m.add(STONE, *g.box(-hw - 0.14, -hd - 0.12, z_eave - 0.02, hw + 0.14, -hd + 0.08, z_eave + 0.07),
          piece="eave cornice")
    # recessed sash frame & glass panes
    m.add(TIMBER, *g.box(-hw + 0.12, -hd + 0.02, z_base + 0.10, hw - 0.12, -hd + 0.14, z_eave - 0.06),
          piece="window frame")
    m.add(GLASS, *g.box(-hw + 0.18, -hd + 0.04, z_base + 0.16, hw - 0.18, -hd + 0.10, z_eave - 0.12),
          piece="glazing")
    # sash glazing bars (2x3 Queen Anne panes)
    m.add(LIME, *g.box(-0.02, -hd + 0.01, z_base + 0.14, 0.02, -hd + 0.09, z_eave - 0.10), piece="glazing bars")
    for zf in (0.38, 0.68):
        zb = z_base + 0.14 + (z_eave - z_base - 0.24) * zf
        m.add(LIME, *g.box(-hw + 0.16, -hd + 0.01, zb - 0.02, hw - 0.16, -hd + 0.09, zb + 0.02),
              piece="glazing bars")
    # triangular front pediment gable + carved sunburst vent + scalloped bargeboards + pitched roof + ridge cap + finial
    ped_h = max(0.45, hw * math.tan(slope_rad))
    ped = Polygon([(-hw, z_eave), (hw, z_eave), (0.0, z_eave + ped_h)])
    g.add_poly_y(m, PLASTER, ped, -hd, hd, piece="gable pediment")
    m.add(GOLD, *g.cyl((0.0, -hd + 0.01, z_eave + ped_h * 0.36), (0.0, -hd - 0.05, z_eave + ped_h * 0.36),
                       min(0.16, ped_h * 0.24), n=12), piece="gable medallion")
    z_top = g.add_gable_roof(m, TILE, 0.0, 0.0, z_eave, w, d, pitch, thick=0.08, overhang=0.22,
                             ridge_along_x=False, piece="dormer roof")
    # white fretwork bargeboard trim & scalloped pendants under front roof verge
    for sx in (-1.0, 1.0):
        m.add(LIME, *g.cyl((sx * (hw + 0.20), -hd - 0.18, z_eave - 0.04),
                           (0.0, -hd - 0.18, z_top - 0.06), 0.036, n=8), piece="bargeboards")
        for k in range(1, 4):
            t = k / 4.0
            bx = sx * (hw + 0.20) * (1.0 - t)
            bz = (z_eave - 0.04) * (1.0 - t) + (z_top - 0.06) * t
            m.add(LIME, *g.cyl((bx, -hd - 0.18, bz - 0.08), (bx, -hd - 0.18, bz), 0.022, 0.028, n=6),
                  piece="bargeboards")
    # copper ridge cap + turned gilded spike finial
    m.add(COPPER, *g.cyl((0.0, -hd - 0.22, z_top - 0.02), (0.0, hd + 0.22, z_top - 0.02), 0.045, n=8),
          piece="ridge cap")
    m.add(GOLD, *g.cyl((0.0, -hd - 0.18, z_top - 0.06), (0.0, -hd - 0.18, z_top + 0.42), 0.036, 0.008, n=10),
          piece="finial")
    m.add(GOLD, *g.lathe([(0, -0.055), (0.055, 0), (0, 0.055)], n=10, cx=0.0, cy=-hd - 0.18, cz=z_top + 0.16),
          piece="finial")


# =========================================================================== 33. Parapet on corbels (machicolation) (facade)
def _machicolation(m: ds._Mesh, v):
    w, h, proj, sp = v["width"], v["height"], v["proj"], v["spacing"]
    hw = w * 0.5
    corb_h = min(h * 0.42, 0.62)
    par_h = max(0.45, h - corb_h)
    # ALL vertices strictly y <= 0!
    # rear backing strip flush at y = 0
    m.add(LIME, *g.box(-hw, -0.08, 0.0, hw, 0.0, corb_h + par_h * 0.45), piece="backing")
    # row of 3-stepped stone corbel brackets projecting forward to -proj
    nc = max(2, int(round(w / sp)) + 1)
    xs = np.linspace(-hw + 0.16, hw - 0.16, nc)
    cw = min(0.26, sp * 0.36)
    for cx in xs:
        for step_i in range(3):
            za = corb_h * step_i / 3.0
            zb = corb_h * (step_i + 1) / 3.0
            yi = -proj * (0.40 + 0.30 * step_i)
            m.add(GRANITE, *g.box(cx - cw * 0.5, yi, za, cx + cw * 0.5, 0.0, zb), piece="corbels")
    # miniature pointed/segmental corbel arches spanning between brackets (forming drop openings!)
    for i in range(nc - 1):
        xa, xb = xs[i] + cw * 0.45, xs[i + 1] - cw * 0.45
        if xb - xa > 0.08:
            xm = 0.5 * (xa + xb)
            arch_out = sbox(xa, corb_h * 0.55, xb, corb_h)
            cut = Point(xm, corb_h * 0.55).buffer((xb - xa) * 0.42, resolution=8)
            g.add_poly_y(m, STONE, arch_out.difference(cut), -proj, -proj + 0.14, piece="corbel arches")
    # projecting string cornice & breastwork parapet wall (strictly y <= 0!)
    m.add(STONE, *g.box(-hw, -proj - 0.06, corb_h, hw, 0.0, corb_h + 0.12), piece="cornice")
    z_p0 = corb_h + 0.12
    z_p1 = z_p0 + par_h * 0.42
    y_back = min(0.0, -proj + min(0.22, proj * 0.85))
    y_cop_back = min(0.0, y_back + 0.03)
    m.add(LIME, *g.box(-hw, -proj, z_p0, hw, y_back, z_p1), piece="parapet wall")
    # crenellated merlons & coping caps along parapet top
    n_mer = max(2, int(round(w / 0.95)))
    mw = w / (2 * n_mer - 1)
    for i in range(n_mer):
        xa = -hw + 2 * i * mw
        xb = min(hw, xa + mw)
        m.add(LIME, *g.box(xa, -proj, z_p1, xb, y_back, h - 0.08), piece="merlons")
        m.add(STONE, *g.box(xa - 0.02, -proj - 0.03, h - 0.08, xb + 0.02, y_cop_back, h), piece="coping")


# =========================================================================== 34. Ceiling rose and centre medallion
def _ceiling_rose(m: ds._Mesh, v):
    diam, petals, drop, rel = v["diameter"], int(v["petals"]), v["drop"], v["relief"]
    r = diam * 0.5
    # turned stepped plaster medallion disc resting cleanly at z >= 0 (visible clearly from above!)
    prof = [
        (0.0, 0.0), (r, 0.0), (r, rel * 0.35), (r * 0.90, rel * 0.58),
        (r * 0.80, rel * 0.46), (r * 0.72, rel * 0.74), (r * 0.54, rel * 0.55),
        (r * 0.32, rel * 0.82), (r * 0.18, rel), (0.0, rel),
    ]
    m.add(LIME, *g.lathe(prof, n=28, cz=0.0), piece="medallion base")
    # beaded outer moulding ring
    m.add(STONE, *g.torus((0, 0, rel * 0.58), (0, 0, 1), r * 0.88, rel * 0.18, n1=28, n2=8), piece="outer ring")
    # radial sculpted acanthus leaf petals around the medallion
    for k in range(petals):
        ang = k * 2.0 * math.pi / petals
        rad_d = np.array([math.cos(ang), math.sin(ang), 0.0])
        tan_d = np.array([-math.sin(ang), math.cos(ang), 0.0])
        pc = rad_d * (r * 0.56) + np.array([0, 0, rel * 0.72])
        plen = r * 0.26
        pw = max(0.015, (2.0 * math.pi * r * 0.52 / petals) * 0.42)
        m.add(PLASTER, *g.obox(pc, rad_d * plen, tan_d * pw, np.array([0, 0, rel * 0.28])), piece="petals")
    # gilded inner flower boss + optional brass pendant drop rod
    m.add(GOLD, *g.cyl((0, 0, rel * 0.75), (0, 0, rel * 1.25), r * 0.20, r * 0.12, n=14), piece="centre boss")
    if drop > 0.04:
        m.add(BRASS, *g.cyl((0, 0, rel * 1.20), (0, 0, rel * 1.20 + drop), 0.022, 0.022, n=10), piece="drop rod")
        m.add(GOLD, *g.lathe([(0, 0), (0.08, 0), (0.06, 0.06), (0.02, 0.11), (0, 0.13)], n=12,
                             cz=rel * 1.20 + drop), piece="pendant canopy")


# =========================================================================== 35. Grand timber stair with newel posts
def _grand_stair(m: ds._Mesh, v):
    w, h, land_d, n_st = v["width"], v["height"], v["landing"], int(v["steps"])
    n1 = max(4, n_st // 2)
    n2 = max(4, n_st - n1)
    riser = h / (n1 + n2)
    going = 0.28
    z_land = n1 * riser
    run1 = n1 * going
    run2 = n2 * going
    gap = 0.24  # open stair well between lower & upper dog-leg flights
    # lower flight (x in [-w - gap/2, -gap/2], climbing along +y from -run1/2 to +run1/2)
    y0 = -max(run1, run2) * 0.5
    y_land0 = y0 + run1
    y_land1 = y_land0 + land_d
    x_l0, x_l1 = -w - gap * 0.5, -gap * 0.5
    x_r0, x_r1 = gap * 0.5, w + gap * 0.5

    # lower flight treads, risers & closed side stringers
    for i in range(n1):
        ya, yb = y0 + i * going, y0 + (i + 1) * going
        zb = (i + 1) * riser
        m.add(TIMBER, *g.box(x_l0, ya, max(0.0, zb - riser - 0.06), x_l1, yb + 0.02, zb - 0.04), piece="risers")
        m.add(BELIAN, *g.box(x_l0 - 0.02, ya - 0.03, zb - 0.04, x_l1 + 0.02, yb + 0.02, zb), piece="treads")
    # closed stringer beams on lower flight
    str_l = Polygon([(y0, 0.0), (y_land0, z_land), (y_land0, z_land + 0.18), (y0, 0.24)])
    g.add_poly_x(m, WOOD, str_l, x_l0 - 0.06, x_l0, piece="stringers")
    g.add_poly_x(m, WOOD, str_l, x_l1, x_l1 + 0.06, piece="stringers")

    # half-landing deck & turned support posts down to ground
    m.add(BELIAN, *g.box(x_l0 - 0.06, y_land0, z_land - 0.18, x_r1 + 0.06, y_land1, z_land), piece="landing")
    for px in (x_l0 + 0.08, 0.0, x_r1 - 0.08):
        for py in (y_land0 + 0.12, y_land1 - 0.12):
            m.add(WOOD, *g.cyl((px, py, 0.0), (px, py, z_land - 0.18), 0.085, n=12), piece="landing posts")

    # upper flight climbing back along -y from y_land0 to y_land0 - run2
    for i in range(n2):
        ya = y_land0 - (i + 1) * going
        yb = y_land0 - i * going
        zb = z_land + (i + 1) * riser
        m.add(TIMBER, *g.box(x_r0, ya - 0.02, zb - riser - 0.06, x_r1, yb, zb - 0.04), piece="risers")
        m.add(BELIAN, *g.box(x_r0 - 0.02, ya - 0.02, zb - 0.04, x_r1 + 0.02, yb + 0.03, zb), piece="treads")
    str_u = Polygon([(y_land0, z_land - 0.14), (y_land0 - run2, h - 0.14),
                     (y_land0 - run2, h + 0.16), (y_land0, z_land + 0.16)])
    g.add_poly_x(m, WOOD, str_u, x_r0 - 0.06, x_r0, piece="stringers")
    g.add_poly_x(m, WOOD, str_u, x_r1, x_r1 + 0.06, piece="stringers")

    # carved square newel posts with turned ball finials
    rh = 0.92
    newels = [
        (x_l0, y0, 0.0), (x_l1, y0, 0.0),
        (x_l0, y_land0, z_land), (x_l1, y_land0, z_land),
        (x_l0, y_land1, z_land), (x_r1, y_land1, z_land),
        (x_r0, y_land0, z_land), (x_r1, y_land0, z_land),
        (x_r0, y_land0 - run2, h), (x_r1, y_land0 - run2, h),
    ]
    for nx, ny, nz in newels:
        m.add(BELIAN, *g.box(nx - 0.08, ny - 0.08, nz, nx + 0.08, ny + 0.08, nz + rh + 0.08), piece="newel posts")
        m.add(GOLD, *g.lathe([(0, 0), (0.06, 0), (0.04, 0.04), (0.075, 0.11), (0.05, 0.17), (0, 0.20)], n=10,
                             cx=nx, cy=ny, cz=nz + rh + 0.08), piece="newel finials")
    # sweeping handrails & turned balusters along flights and landing
    rail_runs = [
        ((x_l0, y0, rh), (x_l0, y_land0, z_land + rh)),
        ((x_l1, y0, rh), (x_l1, y_land0, z_land + rh)),
        ((x_l0, y_land0, z_land + rh), (x_l0, y_land1, z_land + rh)),
        ((x_l0, y_land1, z_land + rh), (x_r1, y_land1, z_land + rh)),
        ((x_r1, y_land1, z_land + rh), (x_r1, y_land0, z_land + rh)),
        ((x_r0, y_land0, z_land + rh), (x_r0, y_land0 - run2, h + rh)),
        ((x_r1, y_land0, z_land + rh), (x_r1, y_land0 - run2, h + rh)),
    ]
    for p0, p1 in rail_runs:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        m.add(BELIAN, *g.cyl(p0, p1, 0.042, n=10), piece="handrails")
        L = float(np.linalg.norm(p1 - p0))
        nb = max(3, int(round(L / 0.18)))
        for k in range(1, nb):
            pt = p0 + (p1 - p0) * (k / nb)
            m.add(TIMBER, *g.cyl(pt - np.array([0, 0, rh]), pt, 0.018, n=8), piece="balusters")


# =========================================================================== 36. Cast-iron lace frieze and brackets (facade)
def _iron_frieze(m: ds._Mesh, v):
    w, drop, bays, has_br = v["width"], v["drop"], int(v["bays"]), int(v["brackets"])
    hw = w * 0.5
    # ALL vertices strictly y <= 0! Frieze sits at y in [-0.06, 0.0], top at z = drop + extra
    z_top = drop + (drop * 0.75 if has_br else 0.0)
    z_bot = z_top - drop
    ym = -0.03
    # top beam rail & bottom scalloped rail
    m.add(IRON, *g.box(-hw, -0.06, z_top - 0.05, hw, 0.0, z_top), piece="top rail")
    m.add(IRON, *g.box(-hw, -0.055, z_bot, hw, -0.005, z_bot + 0.045), piece="bottom rail")
    bay_w = w / max(1, bays)
    for i in range(bays + 1):
        px = -hw + i * bay_w
        m.add(IRON, *g.box(px - 0.022, -0.055, z_bot, px + 0.022, -0.005, z_top), piece="dividers")
    # repeating filigree scroll circles, diamond lace & drop pendants in each bay
    for i in range(bays):
        xa = -hw + i * bay_w
        xb = xa + bay_w
        xm = 0.5 * (xa + xb)
        zm = 0.5 * (z_bot + z_top)
        rad = min(bay_w * 0.34, drop * 0.36)
        m.add(IRON, *g.torus((xm, ym, zm), (0, 1, 0), rad, 0.016, n1=16, n2=6), piece="lace rings")
        m.add(GOLD, *g.cyl((xm, ym - 0.02, zm), (xm, ym + 0.02, zm), rad * 0.28, n=8), piece="rosettes")
        # corner mini-rings & diagonal lace spokes
        for sx in (-1.0, 1.0):
            m.add(IRON, *g.torus((xm + sx * bay_w * 0.32, ym, zm), (0, 1, 0), rad * 0.45, 0.013, n1=12, n2=6),
                  piece="lace rings")
            m.add(IRON, *g.cyl((xa + 0.03, ym, z_bot + 0.04), (xb - 0.03, ym, z_top - 0.04), 0.012, n=6),
                  piece="lace bars")
            m.add(IRON, *g.cyl((xa + 0.03, ym, z_top - 0.04), (xb - 0.03, ym, z_bot + 0.04), 0.012, n=6),
                  piece="lace bars")
        # hanging cast-iron drop finial under each bay center
        m.add(IRON, *g.cyl((xm, ym, z_bot), (xm, ym, z_bot - 0.09), 0.024, 0.0, n=6), piece="pendants")
    # optional triangular scrolled corner spandrel brackets dropping below frieze ends
    if has_br:
        br_h = z_bot
        br_w = min(bay_w * 0.85, drop * 1.1)
        for sx in (-1.0, 1.0):
            x_edge = sx * hw
            x_in = x_edge - sx * br_w
            m.add(IRON, *g.box(min(x_edge, x_edge - sx * 0.05), -0.055, 0.0,
                               max(x_edge, x_edge - sx * 0.05), -0.005, z_bot), piece="corner brackets")
            ts = np.linspace(0.0, 1.0, 8)
            arc = [[x_edge - sx * br_w * (1.0 - math.cos(t * math.pi / 2.0)), ym,
                    z_bot * math.sin(t * math.pi / 2.0)] for t in ts]
            m.add(IRON, *g.pipe(arc, 0.018, n=8), piece="corner brackets")
            m.add(IRON, *g.torus((x_edge - sx * br_w * 0.30, ym, z_bot * 0.64), (0, 1, 0),
                                 min(br_w, br_h) * 0.22, 0.014, n1=12, n2=6), piece="corner brackets")


# =========================================================================== 37. Cast-iron spiral staircase
def _spiral_stair(m: ds._Mesh, v):
    diam, h, turns, n_st = v["diameter"], v["height"], v["turns"], int(v["steps"])
    r_out = diam * 0.5
    r_pole = max(0.07, r_out * 0.11)
    # moulded base flange & central cast-iron column with decorative finial
    m.add(IRON, *g.cyl((0, 0, 0.0), (0, 0, 0.10), r_pole * 2.2, r_pole * 1.8, n=16), piece="base flange")
    m.add(IRON, *g.cyl((0, 0, 0.10), (0, 0, h + 1.05), r_pole, r_pole * 0.92, n=16), piece="centre column")
    m.add(GOLD, *g.lathe([(0, 0), (r_pole * 1.25, 0), (r_pole * 0.85, 0.08), (r_pole * 1.35, 0.18), (0, 0.32)],
                         n=12, cz=h + 1.05), piece="pole finial")
    # radially fanned patterned cast-iron treads, decorative risers & outer balusters
    tot_ang = turns * 2.0 * math.pi
    da = tot_ang / n_st
    dz = h / n_st
    rail_pts = []
    rh = 0.92
    for i in range(n_st):
        a0 = i * da
        a1 = a0 + da * 1.12
        zi = (i + 1) * dz
        # wedge tread polygon
        ts = np.linspace(a0, a1, 5)
        pts = ([(r_pole * math.cos(t), r_pole * math.sin(t)) for t in ts]
               + [(r_out * math.cos(t), r_out * math.sin(t)) for t in reversed(ts)])
        g.add_poly_z(m, IRON, Polygon(pts), zi - 0.035, zi, piece="treads")
        # raised decorative brass/iron tread bar rib
        am = 0.5 * (a0 + a1)
        m.add(DARK, *g.cyl((r_pole * math.cos(am), r_pole * math.sin(am), zi + 0.005),
                           (r_out * 0.94 * math.cos(am), r_out * 0.94 * math.sin(am), zi + 0.005), 0.012, n=6),
              piece="tread ribs")
        # slim vertical baluster at outer edge
        bx, by = (r_out - 0.05) * math.cos(am), (r_out - 0.05) * math.sin(am)
        m.add(IRON, *g.cyl((bx, by, zi), (bx, by, zi + rh), 0.015, n=6), piece="balusters")
        rail_pts.append([bx, by, zi + rh])
    # helical cast-iron/brass handrail swept smoothly along outer baluster tops
    m.add(BRASS, *g.pipe(rail_pts, 0.028, n=8), piece="handrail")
    # top square landing sector platform
    a_end = tot_ang
    ts_l = np.linspace(a_end, a_end + math.pi * 0.45, 6)
    l_pts = [(0.0, 0.0)] + [(r_out * 1.05 * math.cos(t), r_out * 1.05 * math.sin(t)) for t in ts_l]
    g.add_poly_z(m, IRON, Polygon(l_pts), h - 0.05, h, piece="top landing")


# =========================================================================== 38. Cast-iron lace railing
def _iron_railing(m: ds._Mesh, v):
    L, h, npan, ball = v["length"], v["height"], int(v["panels"]), int(v["ball_caps"])
    hl = L * 0.5
    pl_h = 0.10
    # low stone plinth kerb
    m.add(GRANITE, *g.box(-hl - 0.08, -0.10, 0.0, hl + 0.08, 0.10, pl_h), piece="stone kerb")
    # moulded top & bottom horizontal cast-iron rails
    m.add(IRON, *g.box(-hl, -0.032, h - 0.05, hl, 0.032, h), piece="top rail")
    m.add(IRON, *g.box(-hl, -0.026, pl_h + 0.04, hl, 0.026, pl_h + 0.085), piece="bottom rail")
    # posts between panels with optional turned promenade ball caps
    pw = L / max(1, npan)
    for i in range(npan + 1):
        px = -hl + i * pw
        is_end = (i in (0, npan))
        pr = 0.042 if is_end else 0.028
        m.add(IRON, *g.box(px - pr, -pr, pl_h, px + pr, pr, h + (0.06 if is_end else 0.0)), piece="posts")
        if ball:
            br = 0.065 if is_end else 0.045
            ts = np.linspace(-math.pi / 2.0, math.pi / 2.0, 8)
            prof = [(0, -br)] + [(br * math.cos(t), br * math.sin(t)) for t in ts[1:-1]] + [(0, br)]
            m.add(GOLD, *g.lathe(prof, n=10, cx=px, cy=0.0, cz=h + (0.06 if is_end else 0.0) + br),
                  piece="ball caps")
    # pierced cast-iron lace filigree inside each panel bay
    z0, z1 = pl_h + 0.085, h - 0.05
    zm = 0.5 * (z0 + z1)
    ph = z1 - z0
    for i in range(npan):
        xa = -hl + i * pw + 0.04
        xb = -hl + (i + 1) * pw - 0.04
        xm = 0.5 * (xa + xb)
        bw = xb - xa
        rad = min(bw * 0.30, ph * 0.32)
        # central medallion ring + brass rosette + X-diagonals + vertical side pickets
        m.add(IRON, *g.torus((xm, 0.0, zm), (0, 1, 0), rad, 0.015, n1=16, n2=6), piece="lace rings")
        m.add(BRASS, *g.cyl((xm, -0.018, zm), (xm, 0.018, zm), rad * 0.30, n=8), piece="rosettes")
        m.add(IRON, *g.cyl((xa, 0.0, z0), (xb, 0.0, z1), 0.012, n=6), piece="lace diagonals")
        m.add(IRON, *g.cyl((xa, 0.0, z1), (xb, 0.0, z0), 0.012, n=6), piece="lace diagonals")
        for frac in (0.20, 0.50, 0.80):
            vx = xa + bw * frac
            m.add(IRON, *g.cyl((vx, 0.0, z0), (vx, 0.0, z1), 0.011, n=6), piece="pickets")
        # top & bottom scalloped scroll rings
        for sx in (-0.28, 0.28):
            m.add(IRON, *g.torus((xm + sx * bw, 0.0, z1 - 0.08), (0, 1, 0), 0.06, 0.011, n1=10, n2=6),
                  piece="lace rings")
            m.add(IRON, *g.torus((xm + sx * bw, 0.0, z0 + 0.08), (0, 1, 0), 0.06, 0.011, n1=10, n2=6),
                  piece="lace rings")


# =========================================================================== 39. Planned: Battlement parapet (facade)
def _battlement(m: ds._Mesh, v):
    w, h, tw, d = v["width"], v["height"], v["tooth"], v["depth"]
    hw = w * 0.5
    # ALL vertices strictly y <= 0!
    # stepped moulded cornice + rhythmic granite corbel teeth at base of parapet (strictly y <= 0!)
    c_h = min(0.28, h * 0.24)
    m.add(GRANITE, *g.box(-hw, -d * 0.62, 0.0, hw, 0.0, c_h * 0.52), piece="corbel band")
    n_cb = max(4, int(round(w / 0.42)))
    for i in range(n_cb):
        cx = -hw + 0.12 + (w - 0.24) * i / max(1, n_cb - 1)
        m.add(GRANITE, *g.box(cx - 0.06, -d * 1.02, c_h * 0.16, cx + 0.06, -d * 0.55, c_h * 0.54), piece="corbel band")
    m.add(STONE, *g.box(-hw, -d * 1.14, c_h * 0.52, hw, 0.0, c_h), piece="cornice")
    # continuous lower parapet breastwork wall + raised mid-stringcourse band
    z_em = c_h + (h - c_h) * 0.46
    m.add(LIME, *g.box(-hw, -d, c_h, hw, 0.0, z_em), piece="parapet wall")
    m.add(STONE, *g.box(-hw, -d - 0.035, z_em - 0.06, hw, 0.0, z_em), piece="embrasure sill")
    # alternating crenellated merlons with stepped stone coping caps & cross-slit arrow loops
    n_mer = max(2, int(round((w + tw * 0.7) / (tw * 1.7))))
    pitch = w / max(1, n_mer)
    mw = min(tw, pitch * 0.62)
    for i in range(n_mer):
        xm = -hw + (i + 0.5) * pitch
        xa, xb = max(-hw, xm - mw * 0.5), min(hw, xm + mw * 0.5)
        m.add(LIME, *g.box(xa, -d, z_em, xb, 0.0, h - 0.11), piece="merlons")
        m.add(STONE, *g.box(xa - 0.03, -d - 0.04, h - 0.11, xb + 0.03, 0.0, h - 0.04), piece="coping")
        m.add(STONE, *g.box(xa - 0.01, -d - 0.02, h - 0.04, xb + 0.01, 0.0, h), piece="coping")
        if xb - xa > 0.24:
            zm = 0.5 * (z_em + h - 0.11)
            sl_h = max(0.08, (h - 0.11 - z_em) * 0.68)
            m.add(DARK, *g.box(xm - 0.032, -d - 0.018, zm - sl_h * 0.5, xm + 0.032, -d + 0.03, zm + sl_h * 0.5),
                  piece="slit loops")
            m.add(DARK, *g.box(xm - 0.085, -d - 0.018, zm - 0.028, xm + 0.085, -d + 0.03, zm + 0.028),
                  piece="slit loops")
            m.add(DARK, *g.cyl((xm, -d - 0.018, zm - sl_h * 0.48), (xm, -d + 0.02, zm - sl_h * 0.48), 0.052, n=8),
                  piece="slit loops")


# =========================================================================== 40. Planned: Clock tower (ground)
def _clock_tower(m: ds._Mesh, v):
    w, h, rh, lh = v["width"], v["height"], v["roof_h"], v["lantern_h"]
    hw = w * 0.5
    shaft_h = max(4.2, h - rh - lh)
    pl_h = min(1.1, shaft_h * 0.14)
    clk_h = min(2.6, shaft_h * 0.32)
    z_clk = shaft_h - clk_h
    # stepped granite plinth base + battered stone skirt
    m.add(GRANITE, *g.box(-hw * 1.14, -hw * 1.14, 0.0, hw * 1.14, hw * 1.14, pl_h * 0.45), piece="base plinth")
    m.add(GRANITE, *g.box(-hw * 1.08, -hw * 1.08, pl_h * 0.45, hw * 1.08, hw * 1.08, pl_h), piece="base plinth")
    # square lime-white colonial tower shaft with corner pilasters & alternating corner quoins
    m.add(LIME, *g.box(-hw, -hw, pl_h, hw, hw, shaft_h), piece="tower walls")
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(STONE, *g.box(sx * hw - 0.19, sy * hw - 0.19, pl_h, sx * hw + 0.19, sy * hw + 0.19, shaft_h),
                  piece="pilasters")
    # moulded string courses below & above clock stage + dentil eaves brackets
    m.add(STONE, *g.box(-hw - 0.18, -hw - 0.18, z_clk - 0.14, hw + 0.18, hw + 0.18, z_clk + 0.06),
          piece="string courses")
    m.add(STONE, *g.box(-hw - 0.24, -hw - 0.24, shaft_h - 0.16, hw + 0.24, hw + 0.24, shaft_h + 0.06),
          piece="eaves cornice")
    for i in range(6):
        dp = -hw + 0.24 + (w - 0.48) * i / 5.0
        m.add(GRANITE, *g.box(dp - 0.06, -hw - 0.18, shaft_h - 0.30, dp + 0.06, hw + 0.18, shaft_h - 0.16),
              piece="corbels")
        m.add(GRANITE, *g.box(-hw - 0.18, dp - 0.06, shaft_h - 0.30, hw + 0.18, dp + 0.06, shaft_h - 0.16),
              piece="corbels")
    # arched entrance doorway with pediment hood & entry steps on front (-y)
    g.add_stairs(m, GRANITE, -0.92, 0.92, -hw - 0.72, -hw - 0.08, 0.0, pl_h * 0.45, 2, piece="entry steps")
    g.add_poly_y(m, STONE, g.arch_poly(1.56, 2.38, "round", n=16), -hw - 0.12, -hw + 0.04, piece="door surround")
    m.add(STONE, *g.box(-0.92, -hw - 0.18, 2.36, 0.92, -hw + 0.02, 2.52), piece="door surround")
    g.add_poly_y(m, BELIAN, g.arch_poly(1.14, 2.12, "round", n=16), -hw - 0.14, -hw - 0.01, piece="door")
    # arched recessed windows with stone sills & hoods on all 4 sides
    z_win = 0.5 * (pl_h + z_clk)
    m.add(DARK, *g.box(-0.32, -hw - 0.05, z_win - 0.65, 0.32, hw + 0.05, z_win + 0.65), piece="windows")
    m.add(DARK, *g.box(-hw - 0.05, -0.32, z_win - 0.65, hw + 0.05, 0.32, z_win + 0.65), piece="windows")
    m.add(STONE, *g.box(-0.44, -hw - 0.11, z_win - 0.75, 0.44, hw + 0.11, z_win - 0.64), piece="window sills")
    m.add(STONE, *g.box(-hw - 0.11, -0.44, z_win - 0.75, hw + 0.11, 0.44, z_win - 0.64), piece="window sills")
    m.add(STONE, *g.box(-0.44, -hw - 0.11, z_win + 0.64, 0.44, hw + 0.11, z_win + 0.75), piece="window sills")
    m.add(STONE, *g.box(-hw - 0.11, -0.44, z_win + 0.64, hw + 0.11, 0.44, z_win + 0.75), piece="window sills")
    # 4 large clock faces + gilded outer crown rings & 4 corner cornice urn finials
    dr = min(hw * 0.66, clk_h * 0.36)
    cz = z_clk + clk_h * 0.52
    for face, (cx, cy) in (("-y", (0.0, -hw)), ("+y", (0.0, hw)), ("-x", (-hw, 0.0)), ("+x", (hw, 0.0))):
        _clock_face_on(m, cx, cy, cz, dr, face)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(STONE, *g.lathe([(0, 0), (0.14, 0), (0.09, 0.14), (0.15, 0.32), (0.07, 0.46), (0, 0.56)],
                                  n=10, cx=sx * (hw + 0.06), cy=sy * (hw + 0.06), cz=shaft_h + 0.06),
                  piece="corner finials")
    # steep pyramid roof with generous eaves overhang
    z_rf_top = g.add_hip_roof(m, TILE, 0.0, 0.0, shaft_h + 0.06, w + 0.80, w + 0.80, rh, piece="pyramid roof")
    # open belfry lantern cupola with hanging brass bell, copper dome roof & weathervane finial
    lw = w * 0.40
    hlw = lw * 0.5
    z_lan = z_rf_top - rh * 0.24
    m.add(STONE, *g.box(-hlw * 1.16, -hlw * 1.16, z_lan, hlw * 1.16, hlw * 1.16, z_lan + 0.24),
          piece="lantern base")
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(LIME, *g.cyl((sx * hlw * 0.85, sy * hlw * 0.85, z_lan + 0.24),
                               (sx * hlw * 0.85, sy * hlw * 0.85, z_lan + lh * 0.72), 0.075, n=8),
                  piece="lantern posts")
    m.add(GLASS, *g.box(-hlw * 0.62, -hlw * 0.62, z_lan + 0.26, hlw * 0.62, hlw * 0.62, z_lan + lh * 0.66),
          piece="lantern glass")
    # hanging bronze bell visible inside cupola
    br = min(0.32, hlw * 0.46)
    m.add(BRASS, *g.lathe([(0, 0), (br, 0), (br * 0.68, lh * 0.22), (br * 0.52, lh * 0.38), (0, lh * 0.42)],
                          n=12, cz=z_lan + 0.30), piece="bell")
    m.add(STONE, *g.box(-hlw * 1.18, -hlw * 1.18, z_lan + lh * 0.68, hlw * 1.18, hlw * 1.18, z_lan + lh * 0.78),
          piece="lantern base")
    z_cap = g.add_hip_roof(m, COPPER, 0.0, 0.0, z_lan + lh * 0.78, lw * 1.32, lw * 1.32, lh * 0.48,
                           piece="lantern roof")
    m.add(GOLD, *g.cyl((0, 0, z_cap - 0.04), (0, 0, z_cap + 0.72), 0.042, 0.008, n=8), piece="finial")
    m.add(GOLD, *g.cyl((-0.34, 0, z_cap + 0.46), (0.34, 0, z_cap + 0.46), 0.020, n=6), piece="finial")
    m.add(GOLD, *g.cyl((0.34, 0, z_cap + 0.46), (0.48, 0, z_cap + 0.46), 0.06, 0.0, n=6), piece="finial")


# =========================================================================== 41. Planned: Carved timber bracket (facade)
def _bracket_timber(m: ds._Mesh, v):
    w, h, reach, th = v["width"], v["height"], v["reach"], v["thick"]
    hw = w * 0.5
    # ALL vertices strictly y <= 0!
    # horizontal eave fascia / wall-plate beam spanning width at top (z = h - 0.14 .. h)
    m.add(TIMBER, *g.box(-hw, -reach, h - 0.12, hw, 0.0, h), piece="eave fascia")
    m.add(BELIAN, *g.box(-hw, -0.09, h - 0.24, hw, 0.0, h - 0.12), piece="wall plate")
    # pair of carved S-scroll colonial belian brackets supporting the eave fascia
    b_xs = (-hw * 0.64, hw * 0.64) if w >= 0.6 else (0.0,)
    z_top = h - 0.12
    for bx in b_xs:
        # vertical back post against wall (y in [-0.11, 0]) & top horizontal arm (y in [-reach, 0])
        m.add(BELIAN, *g.box(bx - th * 0.5, -0.11, 0.0, bx + th * 0.5, 0.0, z_top), piece="bracket posts")
        m.add(BELIAN, *g.box(bx - th * 0.5, -reach, z_top - 0.10, bx + th * 0.5, 0.0, z_top), piece="bracket arms")
        # carved concave S-curve knee brace web extruded across x (strictly y <= 0!)
        ts = np.linspace(0.0, 1.0, 12)
        curve = []
        for t in ts:
            y = -reach * (0.92 * (1.0 - t) + 0.14 * math.sin(t * math.pi * 2.0) * (1.0 - t * 0.3))
            y = min(-0.04, max(-reach, y))
            z = z_top - 0.08 - (z_top - 0.14) * (t ** 1.15)
            curve.append((y, z))
        web_pts = [(0.0, z_top - 0.06), (-reach * 0.92, z_top - 0.06)] + curve + [(0.0, 0.06)]
        web = Polygon(web_pts).buffer(0)
        # carve circular decorative fretwork hole in spandrel center
        hole_r = min(reach, z_top) * 0.14
        if hole_r > 0.03:
            hole = Point(-reach * 0.32, z_top * 0.64).buffer(hole_r, resolution=12)
            diff = web.difference(hole)
            if not diff.is_empty and diff.area > 1e-4:
                web = diff
        g.add_poly_x(m, WOOD, web, bx - th * 0.42, bx + th * 0.42, piece="carved webs")
        # moulded pendant drop & scroll medallion at outer bracket nose
        m.add(GOLD, *g.cyl((bx, -reach * 0.88, z_top - 0.10), (bx, -reach * 0.88, z_top - 0.22),
                           th * 0.35, 0.01, n=8), piece="pendants")


# =========================================================================== design table & registration
DESIGNS = (
    ds.Design("co_cannon_port", KIND, "Cannon port", "wall",
              "Splayed granite fort parapet cannon port with sloped sill, stone lintel, keystone and hurter.",
              (_P("width", "Width", 1.2, 0.6, 2.0, 0.1), _P("height", "Height", 0.9, 0.5, 1.4, 0.1),
               _P("depth", "Wall thickness", 0.6, 0.3, 1.2, 0.05), _P("splay", "Splay ratio", 0.35, 0.15, 0.6, 0.05))),
    ds.Design("co_gun_redoubt", KIND, "Gun redoubt", "ground",
              "Octagonal walled gun redoubt with battered plinth, splayed cannon embrasures and banquette step.",
              (_P("diameter", "Diameter", 9.0, 6.0, 18.0, 0.5), _P("wall_h", "Wall height", 3.0, 2.0, 5.0, 0.2),
               _P("embrasures", "Embrasures", 6, 2, 8, 1, "", 0), _P("banquette", "Step width", 1.2, 0.8, 2.0, 0.1))),
    ds.Design("co_fort_gateway", KIND, "Fort gateway", "wall",
              "Arched fort gateway with rusticated jambs, stone voussoirs, date tablet and iron-strapped doors.",
              (_P("width", "Width", 2.8, 1.8, 4.5, 0.1), _P("height", "Height", 3.6, 2.5, 4.5, 0.1),
               _P("depth", "Wall thickness", 0.55, 0.3, 1.0, 0.05), _P("voussoirs", "Voussoirs", 13, 7, 21, 1, "", 0))),
    ds.Design("co_cannon", KIND, "Fort cannon", "ground",
              "Muzzle-loading cast-iron colonial cannon with ringed barrel on a stepped wooden truck carriage.",
              (_P("length", "Barrel length", 2.2, 1.2, 3.2, 0.1), _P("calibre", "Bore size", 0.18, 0.10, 0.28, 0.02),
               _P("wheel_d", "Wheel size", 0.48, 0.30, 0.70, 0.02), _P("elev", "Elevation", 8, 0, 20, 2, "°", 0))),
    ds.Design("co_rifle_slit", KIND, "Rifle loophole", "wall",
              "Narrow fort rifle loophole splaying wide inside a masonry wall with optional cross-slit opening.",
              (_P("width", "Inner width", 0.45, 0.25, 0.8, 0.05), _P("height", "Height", 1.1, 0.5, 1.6, 0.1),
               _P("depth", "Wall thickness", 0.4, 0.2, 0.8, 0.05), _P("cross", "Cross slit", 1, 0, 1, 1, "", 0))),
    ds.Design("co_drum_tower", KIND, "Drum tower", "ground",
              "Battered cylindrical colonial castle tower with slit windows, corbelled parapet and battlements.",
              (_P("diameter", "Diameter", 5.0, 2.5, 8.0, 0.2), _P("height", "Height", 8.5, 4.0, 15.0, 0.5),
               _P("batter", "Base batter", 0.25, 0.0, 0.6, 0.05), _P("merlons", "Merlons", 12, 6, 20, 1, "", 0))),
    ds.Design("co_palisade", KIND, "Stake palisade", "ground",
              "Defensive colonial wall of pointed belian timber stakes bound by rear rails, braces and walkway.",
              (_P("length", "Length", 6.0, 2.0, 16.0, 0.5), _P("height", "Height", 3.2, 2.0, 5.0, 0.2),
               _P("stake_d", "Stake size", 0.20, 0.14, 0.30, 0.02), _P("walkway", "Sentry step", 1, 0, 1, 1, "", 0))),
    ds.Design("co_coat_of_arms", KIND, "Coat of arms", "facade",
              "Sculpted colonial heraldic cartouche with cross shield, crest crown, leafy mantling and motto scroll.",
              (_P("width", "Width", 1.4, 0.8, 3.5, 0.1), _P("height", "Height", 1.6, 0.8, 3.5, 0.1),
               _P("relief", "Projection", 0.14, 0.06, 0.30, 0.02), _P("crown", "Crest crown", 1, 0, 1, 1, "", 0))),
    ds.Design("co_lamp_post", KIND, "Iron lamp post", "ground",
              "Ornate fluted cast-iron colonial lamp post with scroll brackets and copper-capped lantern heads.",
              (_P("height", "Height", 3.8, 2.5, 7.0, 0.2), _P("arms", "Lanterns", 2, 1, 4, 1, "", 0),
               _P("reach", "Arm reach", 0.72, 0.3, 1.2, 0.05), _P("lantern", "Lantern size", 0.52, 0.3, 0.7, 0.05))),
    ds.Design("co_bollard", KIND, "Wharf bollard", "ground",
              "Heavy waisted cast-iron wharf mooring bollard with mushroom cap on a bolted base plate.",
              (_P("height", "Height", 0.65, 0.3, 1.0, 0.05), _P("diameter", "Post width", 0.34, 0.2, 0.55, 0.02),
               _P("bitts", "Bitts", 2, 1, 2, 1, "", 0), _P("plate", "Plate length", 0.9, 0.5, 1.5, 0.1))),
    ds.Design("co_bailey_bridge", KIND, "Bailey bridge", "ground",
              "Single-lane modular steel Bailey panel truss bridge with diamond diagonals and timber plank deck.",
              (_P("span", "Span", 15.0, 9.0, 36.0, 3.0), _P("width", "Deck width", 3.6, 3.0, 4.5, 0.2),
               _P("tiers", "Truss tiers", 1, 1, 2, 1, "", 0), _P("truss_h", "Panel height", 1.6, 1.2, 2.2, 0.1))),
    ds.Design("co_dormer_window", KIND, "Dormer window", "ground",
              "Queen Anne colonial roof dormer window with timber cheeks, multi-pane sash, pediment and gable roof.",
              (_P("width", "Width", 1.5, 0.8, 2.5, 0.1), _P("height", "Height", 1.8, 1.0, 2.8, 0.1),
               _P("depth", "Depth", 1.6, 1.0, 2.6, 0.1), _P("pitch", "Roof pitch", 35, 20, 50, 5, "°", 0))),
    ds.Design("co_machicolation", KIND, "Machicolation", "facade",
              "Projecting crenellated stone parapet supported on stepped corbel brackets and small drop arches.",
              (_P("width", "Width", 3.2, 1.0, 8.0, 0.2), _P("height", "Height", 1.5, 0.8, 2.5, 0.1),
               _P("proj", "Projection", 0.45, 0.2, 0.7, 0.05), _P("spacing", "Corbel gap", 0.8, 0.5, 1.4, 0.1))),
    ds.Design("co_ceiling_rose", KIND, "Ceiling rose", "ground",
              "Round moulded plaster ceiling medallion with radial acanthus petals, centre boss and brass drop rod.",
              (_P("diameter", "Diameter", 1.1, 0.4, 1.8, 0.1), _P("petals", "Petals", 16, 8, 32, 1, "", 0),
               _P("drop", "Drop rod", 0.45, 0.0, 1.2, 0.05), _P("relief", "Relief", 0.10, 0.05, 0.20, 0.01))),
    ds.Design("co_grand_stair", KIND, "Grand stair", "ground",
              "Dog-leg colonial grand timber staircase with half-landing, carved newel posts and turned balusters.",
              (_P("width", "Flight width", 1.6, 0.9, 2.2, 0.1), _P("height", "Total rise", 3.2, 2.4, 5.0, 0.2),
               _P("landing", "Landing depth", 1.4, 0.9, 2.0, 0.1), _P("steps", "Steps", 16, 10, 24, 1, "", 0))),
    ds.Design("co_iron_frieze", KIND, "Lace frieze", "facade",
              "Pierced cast-iron colonial verandah lace frieze of scroll rings with matching corner brackets.",
              (_P("width", "Width", 2.8, 1.0, 6.0, 0.2), _P("drop", "Frieze drop", 0.5, 0.2, 0.8, 0.05),
               _P("bays", "Panel bays", 4, 2, 8, 1, "", 0), _P("brackets", "End brackets", 1, 0, 1, 1, "", 0))),
    ds.Design("co_spiral_stair", KIND, "Iron spiral stair", "ground",
              "Victorian cast-iron spiral staircase with central column, fanned treads, balusters and brass rail.",
              (_P("diameter", "Diameter", 1.8, 1.2, 2.6, 0.1), _P("height", "Height", 3.4, 2.4, 6.0, 0.2),
               _P("turns", "Turns", 1.0, 0.5, 2.0, 0.25, "", 2), _P("steps", "Steps", 16, 10, 32, 1, "", 0))),
    ds.Design("co_iron_railing", KIND, "Iron lace rail", "ground",
              "Colonial cast-iron promenade railing of filigree scroll panels on a stone kerb with ball-topped posts.",
              (_P("length", "Length", 3.6, 1.2, 10.0, 0.2), _P("height", "Height", 1.05, 0.8, 1.3, 0.05),
               _P("panels", "Panels", 4, 1, 10, 1, "", 0), _P("ball_caps", "Ball finials", 1, 0, 1, 1, "", 0))),
    # ---- 3 planned Colonial pieces (exact keys from design spec) ----
    ds.Design("battlement", KIND, "Battlement", "facade",
              "Crenellated colonial fort battlement parapet with moulded cornice, merlons, coping and loop slits.",
              (_P("width", "Length", 4.0, 1.2, 12.0, 0.2), _P("height", "Height", 1.2, 0.6, 2.2, 0.1),
               _P("tooth", "Tooth width", 0.7, 0.4, 1.2, 0.05), _P("depth", "Depth", 0.35, 0.18, 0.6, 0.05))),
    ds.Design("clock_tower", KIND, "Clock tower", "ground",
              "Square whitewashed colonial clock tower with four dials, pyramid tiled roof and glazed cupola lantern.",
              (_P("width", "Width", 3.6, 2.2, 6.0, 0.2), _P("height", "Total height", 12.0, 7.0, 20.0, 0.5),
               _P("roof_h", "Roof height", 2.6, 1.4, 4.5, 0.2), _P("lantern_h", "Lantern", 1.6, 0.8, 3.0, 0.1))),
    ds.Design("bracket_timber", KIND, "Timber bracket", "facade",
              "Carved colonial belian eave fascia and paired S-scroll timber brackets with pierced fretwork webs.",
              (_P("width", "Width", 0.9, 0.6, 2.0, 0.1), _P("height", "Height", 0.85, 0.4, 1.5, 0.05),
               _P("reach", "Reach", 0.7, 0.3, 1.2, 0.05), _P("thick", "Thickness", 0.10, 0.06, 0.18, 0.01))),
)

BUILDERS = {
    "co_cannon_port": _cannon_port,
    "co_gun_redoubt": _gun_redoubt,
    "co_fort_gateway": _fort_gateway,
    "co_cannon": _cannon,
    "co_rifle_slit": _rifle_slit,
    "co_drum_tower": _drum_tower,
    "co_palisade": _palisade,
    "co_coat_of_arms": _coat_of_arms,
    "co_lamp_post": _lamp_post,
    "co_bollard": _bollard,
    "co_bailey_bridge": _bailey_bridge,
    "co_dormer_window": _dormer_window,
    "co_machicolation": _machicolation,
    "co_ceiling_rose": _ceiling_rose,
    "co_grand_stair": _grand_stair,
    "co_iron_frieze": _iron_frieze,
    "co_spiral_stair": _spiral_stair,
    "co_iron_railing": _iron_railing,
    "battlement": _battlement,
    "clock_tower": _clock_tower,
    "bracket_timber": _bracket_timber,
}

OUTLINES = {
    "co_fort_gateway": lambda w, h: g.arch_outline(w, h, "round", n=24),
}

DOORLIKE = ("co_fort_gateway",)

sw.register(DESIGNS, BUILDERS, outlines=OUTLINES, doorlike=DOORLIKE)
