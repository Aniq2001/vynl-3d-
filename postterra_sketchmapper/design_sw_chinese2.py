"""Chinese architecture pieces, part 2 (items 20-38): Bagua mirror plaques, carved ping feng screens, medicine drawer
cabinets, pan-and-cover clay tile roofs, old provision shop counters, green glazed ceramic vent tiles, removable plank
shopfronts, doorway drum stones, dragon-and-tiger porch panels, imperial dragon step slabs, dragon spirit walls, chiwen
ridge ends, flaming pearls, gilded deity shrines, granite temple balustrades, hanging spiral incense coils, heaven
censers, hexagonal palace lanterns, and hip ridge scrolls."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon, box as sbox
from shapely.geometry.polygon import orient

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
KIND = "Chinese"

CREAM_PLASTER = (238, 230, 210)
ROOF_GREY = (92, 96, 102)
BRONZE = (118, 94, 58)
VERMILION = (196, 48, 36)
SILK_GLOW = (250, 214, 130)
INCENSE_BROWN = (142, 104, 62)
MIRROR_SILVER = (212, 224, 234)
SAND = (206, 190, 154)
WORDS = {
    CREAM_PLASTER: "cream plaster",
    ROOF_GREY: "grey tiles",
    BRONZE: "bronze",
    VERMILION: "vermilion",
    SILK_GLOW: "lantern silk",
    INCENSE_BROWN: "incense",
    MIRROR_SILVER: "mirror",
    SAND: "sand",
}


# =========================================================================== 20. Bagua mirror plaque over door
def _bagua_plaque(m: ds._Mesh, v):
    w, d, r_frac = v["width"], v["depth"], v["plaque_ratio"]
    hw = w / 2.0
    # Decorative red-and-gold mounting lintel board (y <= 0)
    bh = max(0.20, w * 0.34)
    m.add(sw.LACQUER_RED, *g.box(-hw, -d * 0.45, -bh / 2, hw, 0.0, bh / 2), piece="lintel board")
    m.add(sw.GOLD, *g.box(-hw + 0.03, -d * 0.55, -bh / 2 + 0.025, hw - 0.03, -d * 0.42, bh / 2 - 0.025),
          piece="lintel border")
    # Octagonal Bagua plaque at centre
    r = max(0.10, min(hw * 0.88, w * r_frac * 0.5))
    angs = np.linspace(math.pi / 8, 2 * math.pi + math.pi / 8, 8, endpoint=False)
    oct_out = Polygon([(r * math.cos(a), r * math.sin(a)) for a in angs])
    oct_in = Polygon([(r * 0.84 * math.cos(a), r * 0.84 * math.sin(a)) for a in angs])
    g.add_poly_y(m, sw.LACQUER_RED, oct_out, -d, -d * 0.35, piece="bagua body")
    g.add_poly_y(m, sw.GOLD, oct_out.difference(oct_in), -d - 0.015, -d + 0.01, piece="bagua rim")
    # Central convex mirror disc
    mr = r * 0.34
    m.add(MIRROR_SILVER, *g.cyl((0.0, -d, 0.0), (0.0, -d - 0.028, 0.0), mr, mr * 0.72, n=16), piece="mirror")
    m.add(sw.GOLD, *g.torus((0.0, -d - 0.01, 0.0), (0.0, 1.0, 0.0), mr, max(0.01, r * 0.045), n1=16, n2=6),
          piece="mirror ring")
    # 8 sets of 3 solid/broken trigram bars around the mirror
    patterns = [(1, 1, 1), (0, 0, 0), (1, 0, 1), (0, 1, 0), (1, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0)]
    for k, pat in enumerate(patterns):
        ang = k * math.pi / 4.0
        ca, sa = math.cos(ang), math.sin(ang)
        tx, tz = -sa, ca
        for row, solid in enumerate(pat):
            rr = r * (0.48 + 0.11 * row)
            cx, cz = rr * ca, rr * sa
            bar_l = r * 0.22
            bar_t = max(0.008, r * 0.032)
            if solid:
                p0 = (cx - tx * bar_l * 0.5, -d - 0.012, cz - tz * bar_l * 0.5)
                p1 = (cx + tx * bar_l * 0.5, -d - 0.012, cz + tz * bar_l * 0.5)
                m.add(sw.MOTIF_BLACK, *g.cyl(p0, p1, bar_t, n=6), piece="trigrams")
            else:
                for sgn in (-1.0, 1.0):
                    p0 = (cx + sgn * tx * bar_l * 0.14, -d - 0.012, cz + sgn * tz * bar_l * 0.14)
                    p1 = (cx + sgn * tx * bar_l * 0.50, -d - 0.012, cz + sgn * tz * bar_l * 0.50)
                    m.add(sw.MOTIF_BLACK, *g.cyl(p0, p1, bar_t, n=6), piece="trigrams")


# =========================================================================== 21. Carved timber screen partition (ping feng)
def _ping_feng_screen(m: ds._Mesh, v):
    w, h, panels, fold = v["width"], v["height"], int(round(v["panels"])), v["fold"]
    panels = max(2, panels)
    pw = w / panels
    t = 0.055
    ht = t / 2.0
    # Optional slight accordion zigzag
    for i in range(panels):
        xa = -w / 2.0 + i * pw
        xb = xa + pw
        xm = 0.5 * (xa + xb)
        ya = fold * (0.5 if i % 2 == 0 else -0.5)
        yb = fold * (-0.5 if i % 2 == 0 else 0.5)
        ym = 0.5 * (ya + yb)
        # Feet blocks under panel ends
        m.add(sw.BELIAN, *g.box(xa, ya - 0.14, 0.0, xa + 0.08, ya + 0.14, 0.12), piece="feet")
        if i == panels - 1:
            m.add(sw.BELIAN, *g.box(xb - 0.08, yb - 0.14, 0.0, xb, yb + 0.14, 0.12), piece="feet")
        # Panel frame (stiles + rails)
        ang = math.atan2(yb - ya, xb - xa)
        plen = math.hypot(xb - xa, yb - ya)
        u = np.array([math.cos(ang), math.sin(ang), 0.0])
        n = np.array([-math.sin(ang), math.cos(ang), 0.0])
        c = np.array([xm, ym, 0.0])
        # Bottom wainscot panel (0.12 to 0.38*h)
        z_low = h * 0.36
        z_mid = h * 0.52
        m.add(sw.BELIAN, *g.obox(c + (0, 0, (0.12 + z_low) * 0.5), u * (plen * 0.48), n * ht,
                                 (0, 0, (z_low - 0.12) * 0.5)), piece="wainscot")
        # Raised red lacquer lower panel inset
        m.add(sw.LACQUER_RED, *g.obox(c + (0, 0, (0.18 + z_low - 0.06) * 0.5), u * (plen * 0.38), n * (ht + 0.01),
                                      (0, 0, (z_low - 0.24) * 0.5)), piece="lower panels")
        # Carved gilded middle frieze band
        m.add(sw.GOLD, *g.obox(c + (0, 0, (z_low + z_mid) * 0.5), u * (plen * 0.44), n * (ht * 0.9),
                               (0, 0, (z_mid - z_low) * 0.44)), piece="carved frieze")
        # Side stiles & top/mid rails
        for sgn in (-1.0, 1.0):
            m.add(sw.BELIAN, *g.obox(c + u * (sgn * plen * 0.46) + (0, 0, (0.12 + h) * 0.5),
                                     u * (plen * 0.045), n * (ht * 1.15), (0, 0, (h - 0.12) * 0.5)), piece="stiles")
        for rz in (0.14, z_low, z_mid, h - 0.05):
            m.add(sw.BELIAN, *g.obox(c + (0, 0, rz), u * (plen * 0.5), n * (ht * 1.15), (0, 0, 0.045)), piece="rails")
        # Upper openwork lattice bars (z_mid to h - 0.08)
        uh = h - 0.08 - z_mid
        if uh > 0.2:
            for k in (1, 2):
                p_off = -0.32 + 0.64 * k / 3.0
                m.add(sw.TIMBER_LIGHT, *g.obox(c + u * (p_off * plen) + (0, 0, z_mid + uh * 0.5),
                                               u * 0.014, n * (ht * 0.6), (0, 0, uh * 0.48)), piece="lattice")
            for k in range(1, 4):
                lz = z_mid + uh * k / 4.0
                m.add(sw.TIMBER_LIGHT, *g.obox(c + (0, 0, lz), u * (plen * 0.42), n * (ht * 0.6), (0, 0, 0.014)),
                      piece="lattice")


# =========================================================================== 22. Chinese medicine drawer cabinet (bai zi gui)
def _medicine_cabinet(m: ds._Mesh, v):
    w, h, d, cols, rows = v["width"], v["height"], v["depth"], int(round(v["cols"])), int(round(v["rows"]))
    hw, hd = w / 2.0, d / 2.0
    plinth_h = 0.12
    cup_h = min(0.62, h * 0.28)
    crown_h = 0.14
    # Main dark belian carcase & plinth & overhanging cornice crown
    m.add(sw.BELIAN, *g.box(-hw, -hd, 0.0, hw, hd, h - crown_h), piece="carcase")
    m.add(sw.BELIAN, *g.box(-hw - 0.05, -hd - 0.05, h - crown_h, hw + 0.05, hd + 0.02, h), piece="cornice")
    # Lower storage cupboard doors
    ncup = max(2, cols // 2)
    cw = (w - 0.10) / ncup
    for i in range(ncup):
        cx = -hw + 0.05 + cw * (i + 0.5)
        m.add(sw.LACQUER_RED, *g.box(cx - cw * 0.44, -hd - 0.022, plinth_h + 0.04,
                                     cx + cw * 0.44, -hd + 0.005, plinth_h + cup_h - 0.04), piece="cupboard doors")
        m.add(sw.GOLD, *g.cyl((cx, -hd - 0.02, plinth_h + cup_h * 0.55),
                              (cx, -hd - 0.045, plinth_h + cup_h * 0.55), 0.022, n=8), piece="cupboard pulls")
    # Grid of herbal medicine drawers with brass ring pulls & cream labels
    z0 = plinth_h + cup_h + 0.04
    z1 = h - crown_h - 0.05
    dw = (w - 0.12) / max(2, cols)
    dh = (z1 - z0) / max(2, rows)
    for c in range(max(2, cols)):
        dx = -hw + 0.06 + dw * (c + 0.5)
        for r in range(max(2, rows)):
            dz = z0 + dh * (r + 0.5)
            m.add(sw.TIMBER_LIGHT, *g.box(dx - dw * 0.43, -hd - 0.024, dz - dh * 0.42,
                                          dx + dw * 0.43, -hd + 0.004, dz + dh * 0.42), piece="drawers")
            m.add(CREAM_PLASTER, *g.box(dx - dw * 0.28, -hd - 0.028, dz + dh * 0.05,
                                        dx + dw * 0.28, -hd - 0.020, dz + dh * 0.30), piece="drawer labels")
            pr = min(0.022, dw * 0.14, dh * 0.16)
            m.add(sw.GOLD, *g.cyl((dx, -hd - 0.022, dz - dh * 0.15),
                                  (dx, -hd - 0.042, dz - dh * 0.15), pr, pr * 0.85, n=8), piece="brass pulls")


# =========================================================================== 23. Chinese pan-and-cover clay tile roof
def _pan_cover_roof(m: ds._Mesh, v):
    L, w, pitch, tile_w = v["length"], v["width"], v["pitch"], v["tile_w"]
    hl, hw = L / 2.0, w / 2.0
    ang = math.radians(pitch)
    rise = hw * math.tan(ang)
    # Structural roof substrate deck (gable)
    top_z = g.add_gable_roof(m, sw.BELIAN, 0.0, 0.0, 0.0, L, w, pitch, thick=0.10, overhang=0.0,
                             ridge_along_x=True, piece="deck")
    # Alternating concave pan tiles & raised half-round cover tile ribs down both slopes
    ncols = max(4, min(48, int(round(L / max(0.14, tile_w)))))
    col_sp = L / ncols
    r_cov = min(0.055, col_sp * 0.28)
    slope_len = math.hypot(hw, rise)
    for i in range(ncols + 1):
        x = -hl + i * col_sp
        for sy in (-1.0, 1.0):
            p0 = (x, sy * hw, 0.12)
            p1 = (x, 0.0, rise + 0.12)
            m.add(ROOF_GREY, *g.cyl(p0, p1, r_cov, r_cov, n=8), piece="cover tiles")
            # White eave drip end-disc (wadang)
            m.add(sw.LIME_WHITE, *g.cyl((x, sy * (hw + 0.03), 0.12), (x, sy * hw, 0.12),
                                        r_cov * 1.08, r_cov * 1.08, n=8), piece="eave discs")
    # Mortar-banded white plaster ridge beam + upturned ridge end blocks
    m.add(sw.LIME_WHITE, *g.box(-hl - 0.04, -0.10, rise + 0.10, hl + 0.04, 0.10, rise + 0.28), piece="ridge")
    m.add(ROOF_GREY, *g.box(-hl - 0.06, -0.12, rise + 0.28, hl + 0.06, 0.12, rise + 0.34), piece="ridge tiles")
    for sx in (-1.0, 1.0):
        m.add(sw.LIME_WHITE, *g.box(sx * hl - 0.12, -0.12, rise + 0.24, sx * hl + 0.12, 0.12, rise + 0.48),
              piece="end blocks")
    # Gable verge bargeboards
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(sw.LIME_WHITE, *g.cyl((sx * hl, sy * hw, 0.14), (sx * hl, 0.0, rise + 0.16), 0.065, n=8),
                  piece="gable verges")


# =========================================================================== 24. Old provision shop counter
def _shop_counter(m: ds._Mesh, v):
    L, d, h, bays = v["length"], v["depth"], v["height"], int(round(v["bays"]))
    hl, hd = L / 2.0, d / 2.0
    base_h = h * 0.62
    # Kick plinth, panelled timber lower counter body & carved corner pilasters
    m.add(sw.BELIAN, *g.box(-hl + 0.04, -hd + 0.04, 0.0, hl - 0.04, hd - 0.02, 0.10), piece="plinth")
    m.add(sw.TIMBER_LIGHT, *g.box(-hl, -hd, 0.10, hl, hd, base_h), piece="counter body")
    for sx in (-1.0, 1.0):
        m.add(sw.BELIAN, *g.box(sx * hl - 0.06, -hd - 0.025, 0.10, sx * hl + 0.06, -hd + 0.04, base_h),
              piece="corner pilasters")
    # Moulded hardwood countertop ledge with brass front rail
    m.add(sw.BELIAN, *g.box(-hl - 0.04, -hd - 0.05, base_h, hl + 0.04, hd + 0.04, base_h + 0.05), piece="countertop")
    # Recessed decorative front panels with gilded mouldings & central medallion per bay
    nb = max(2, bays)
    bw = (L - 0.18) / nb
    for i in range(nb):
        cx = -hl + 0.09 + bw * (i + 0.5)
        m.add(sw.BELIAN, *g.box(cx - bw * 0.43, -hd - 0.02, 0.15, cx + bw * 0.43, -hd + 0.005, base_h - 0.05),
              piece="front panels")
        m.add(sw.LACQUER_RED, *g.box(cx - bw * 0.35, -hd - 0.028, 0.20, cx + bw * 0.35, -hd - 0.015, base_h - 0.10),
              piece="panel insets")
        m.add(sw.GOLD, *g.cyl((cx, -hd - 0.026, (base_h + 0.10) * 0.5),
                              (cx, -hd - 0.040, (base_h + 0.10) * 0.5), min(bw * 0.14, 0.09), min(bw * 0.10, 0.07), n=8),
              piece="panel medallions")
        # Rear cash drawer fronts with brass ring pulls on shopkeeper side (+y)
        m.add(sw.BELIAN, *g.box(cx - bw * 0.38, hd - 0.01, base_h - 0.24, cx + bw * 0.38, hd + 0.02, base_h - 0.06),
              piece="cash drawers")
        m.add(sw.GOLD, *g.cyl((cx, hd + 0.015, base_h - 0.15), (cx, hd + 0.042, base_h - 0.15), 0.022, n=8),
              piece="drawer pulls")
    # Glass display vitrine on top of counter with brass corner frames, shelf & provision jars
    vh = h - base_h - 0.05
    if vh > 0.12:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                m.add(sw.BELIAN, *g.box(sx * (hl - 0.03) - 0.025, sy * (hd - 0.03) - 0.025, base_h + 0.05,
                                        sx * (hl - 0.03) + 0.025, sy * (hd - 0.03) + 0.025, h), piece="vitrine frame")
        m.add(sw.BELIAN, *g.box(-hl, -hd, h - 0.04, hl, -hd + 0.04, h), piece="vitrine frame")
        m.add(sw.BELIAN, *g.box(-hl, hd - 0.04, h - 0.04, hl, hd, h), piece="vitrine frame")
        m.add(sw.BELIAN, *g.box(-hl, -hd, h - 0.04, -hl + 0.04, hd, h), piece="vitrine frame")
        m.add(sw.BELIAN, *g.box(hl - 0.04, -hd, h - 0.04, hl, hd, h), piece="vitrine frame")
        m.add(ds.GLASS, *g.box(-hl + 0.04, -hd + 0.01, base_h + 0.06, hl - 0.04, -hd + 0.03, h - 0.04), piece="glass")
        m.add(ds.GLASS, *g.box(-hl + 0.04, -hd + 0.04, h - 0.03, hl - 0.04, hd - 0.04, h - 0.01), piece="glass")
        m.add(ds.GLASS, *g.box(-hl + 0.04, -hd + 0.06, base_h + 0.05 + vh * 0.5,
                               hl - 0.04, hd - 0.06, base_h + 0.07 + vh * 0.5), piece="glass")
        # Provision tin canisters & ceramic tea jars displayed inside vitrine
        n_j = max(3, min(6, nb + 1))
        jr = min(0.075, d * 0.16, L / (n_j * 3.5))
        jh = min(vh * 0.38, 0.16)
        for k in range(n_j):
            jx = -hl * 0.72 + (hl * 1.44) * k / max(1, n_j - 1)
            m.add(sw.TERRACOTTA, *g.cyl((jx, 0.0, base_h + 0.05), (jx, 0.0, base_h + 0.05 + jh), jr, jr * 0.85, n=10),
                  piece="provision jars")
            m.add(sw.GOLD, *g.cyl((jx, 0.0, base_h + 0.05 + jh), (jx, 0.0, base_h + 0.075 + jh),
                                  jr * 0.72, jr * 0.65, n=10), piece="jar lids")


# =========================================================================== 25. Green glazed ceramic vent tiles
def _ceramic_vent_tiles(m: ds._Mesh, v):
    w, h, d, cols, rows = v["width"], v["height"], v["depth"], int(round(v["cols"])), int(round(v["rows"]))
    hw = w / 2.0
    fr = min(0.055, min(w, h) * 0.14)
    # Moulded stepped outer plaster surround + projecting cornice & sill ledges
    outer = sbox(-hw - 0.035, -0.02, hw + 0.035, h + 0.035)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.LIME_WHITE, outer.difference(inner), -0.030, d, piece="frame")
    m.add(CREAM_PLASTER, *g.box(-hw - 0.055, -0.055, h + 0.025, hw + 0.055, 0.03, h + 0.075), piece="head cornice")
    m.add(CREAM_PLASTER, *g.box(-hw - 0.055, -0.055, -0.055, hw + 0.055, 0.03, -0.015), piece="sill ledge")
    # Grid of pierced green glazed ceramic vent tiles with coin rings, gold hubs & ceramic mortar strips
    tw = (w - 2.0 * fr) / max(1, cols)
    th = (h - 2.0 * fr) / max(1, rows)
    ym = d * 0.38
    yt = min(0.08, d * 0.52)
    for c in range(max(1, cols)):
        xa = -hw + fr + c * tw
        xb = xa + tw
        xm = 0.5 * (xa + xb)
        for r in range(max(1, rows)):
            za = fr + r * th
            zb = za + th
            zm = 0.5 * (za + zb)
            tile_out = sbox(xa + 0.005, za + 0.005, xb - 0.005, zb - 0.005)
            rad = min(tw, th) * 0.34
            hole = Point(xm, zm).buffer(rad, resolution=12)
            g.add_poly_y(m, sw.GLAZED_GREEN, tile_out.difference(hole), ym - yt / 2, ym + yt / 2, piece="vent tiles")
            # Raised turquoise glazed bezel ring + gilded centre coin boss inside cutout
            m.add(sw.GLAZED_GREEN, *g.torus((xm, ym - yt * 0.15, zm), (0.0, 1.0, 0.0), rad * 0.72,
                                            max(0.012, rad * 0.16), n1=12, n2=6), piece="tile motif")
            m.add(sw.GLAZED_GREEN, *g.cyl((xa + 0.01, ym, zm), (xb - 0.01, ym, zm), max(0.009, rad * 0.11), n=6),
                  piece="tile motif")
            m.add(sw.GLAZED_GREEN, *g.cyl((xm, ym, za + 0.01), (xm, ym, zb - 0.01), max(0.009, rad * 0.11), n=6),
                  piece="tile motif")
            m.add(sw.GOLD, *g.torus((xm, ym - yt * 0.32, zm), (0.0, 1.0, 0.0), rad * 0.24,
                                    max(0.008, rad * 0.10), n1=10, n2=6), piece="tile bosses")


# =========================================================================== 26. Removable timber plank shopfront
def _plank_shopfront(m: ds._Mesh, v):
    w, h, d, nplanks = v["width"], v["height"], v["depth"], int(round(v["planks"]))
    hw = w / 2.0
    fr = 0.09
    trans_h = min(0.45, h * 0.18)
    door_h = h - trans_h
    # Heavy belian outer surround jambs, transom rail & grooved sill/head slots
    m.add(sw.BELIAN, *g.box(-hw, -0.02, 0.0, -hw + fr, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(hw - fr, -0.02, 0.0, hw, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-hw, -0.02, h - fr, hw, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-hw + fr, -0.02, door_h - 0.07, hw - fr, d, door_h + 0.05), piece="transom rail")
    m.add(sw.GRANITE, *g.box(-hw, -0.03, 0.0, hw, d + 0.02, 0.08), piece="grooved sill")
    # Slotted removable vertical timber planks with visible seams & brass number plates
    inner_w = w - 2.0 * fr
    pw = inner_w / max(4, nplanks)
    for i in range(max(4, nplanks)):
        xa = -hw + fr + i * pw + 0.006
        xb = -hw + fr + (i + 1) * pw - 0.006
        xm = 0.5 * (xa + xb)
        col = sw.TIMBER_LIGHT if i % 2 == 0 else ds.WOOD
        m.add(col, *g.box(xa, d * 0.35, 0.08, xb, d * 0.58, door_h - 0.07),
              piece="planks" if i % 2 == 0 else "alternate planks")
        # Number tag near top of each plank
        m.add(sw.GOLD, *g.box(xm - 0.025, d * 0.32, door_h - 0.32, xm + 0.025, d * 0.36, door_h - 0.24),
              piece="number plates")
    # Horizontal locking bar across middle of planks
    m.add(sw.CAST_IRON, *g.box(-hw + fr, d * 0.26, door_h * 0.46, hw - fr, d * 0.34, door_h * 0.46 + 0.05),
          piece="lock bar")
    # Transom lattice grille above
    g.add_lattice(m, sw.TIMBER_LIGHT, -hw + fr, hw - fr, door_h + 0.05, h - fr, d * 0.38, d * 0.54,
                  nx=max(4, nplanks), nz=2, bar=0.024, style="grid", piece="transom lattice")


# =========================================================================== 27. Doorway drum stones (pair)
def _drum_stones(m: ds._Mesh, v):
    gap, h, diam = v["gap"], v["height"], v["diameter"]
    r = min(diam / 2.0, h * 0.42)
    base_h = max(0.24, h - 2.0 * r)
    # Pair of granite drum stones flanking doorway at x = +- gap/2
    for sx in (-1.0, 1.0):
        cx = sx * (gap / 2.0 + r * 0.55)
        bw = r * 1.15
        bd = r * 1.95
        # Stepped carved pedestal base with cloth-drape apron
        m.add(sw.GRANITE, *g.box(cx - bw * 0.58, -bd * 0.55, 0.0, cx + bw * 0.58, bd * 0.55, base_h * 0.45),
              piece="plinths")
        m.add(ds.STONE, *g.box(cx - bw * 0.46, -bd * 0.46, base_h * 0.45, cx + bw * 0.46, bd * 0.46, base_h),
              piece="pedestals")
        # Upright circular stone drum standing on edge (axis along x)
        cz = base_h + r * 0.92
        m.add(sw.GRANITE, *g.cyl((cx - bw * 0.36, 0.0, cz), (cx + bw * 0.36, 0.0, cz), r, r, n=20), piece="drums")
        # Raised drum rim & carved spiral medallion bosses on both faces
        for fx in (-1.0, 1.0):
            m.add(ds.STONE, *g.torus((cx + fx * bw * 0.36, 0.0, cz), (1.0, 0.0, 0.0), r * 0.78, max(0.018, r * 0.07),
                                     n1=16, n2=6), piece="drum rims")
            m.add(sw.GOLD, *g.cyl((cx + fx * bw * 0.35, 0.0, cz), (cx + fx * (bw * 0.36 + 0.03), 0.0, cz),
                                  r * 0.28, r * 0.16, n=12), piece="bosses")
        # Small sculpted lion / cloud finial crest atop each drum
        m.add(ds.STONE, *g.cyl((cx, 0.0, cz + r * 0.92), (cx, 0.0, cz + r * 1.24), r * 0.28, r * 0.14, n=10),
              piece="crests")


# =========================================================================== 28. Dragon and tiger porch wall panels
def _dragon_tiger_panels(m: ds._Mesh, v):
    w, h, d, gap = v["width"], v["height"], v["depth"], v["gap"]
    pw = max(0.35, (w - gap) / 2.0)
    hw = w / 2.0
    for idx, sx in enumerate((-1.0, 1.0)):
        cx = sx * (gap / 2.0 + pw / 2.0)
        # Moulded granite outer frame & dark recessed relief field (y <= 0)
        outer = sbox(cx - pw / 2, 0.0, cx + pw / 2, h)
        inner = sbox(cx - pw / 2 + 0.10, 0.10, cx + pw / 2 - 0.10, h - 0.10)
        g.add_poly_y(m, sw.GRANITE, outer.difference(inner), -d, 0.0, piece="frames")
        g.add_poly_y(m, sw.CAST_IRON, inner, -d * 0.45, 0.0, piece="fields")
        # Stylized 3D relief creature inside panel (left = coiled golden dragon, right = prowling tiger)
        iw, ih = pw - 0.24, h - 0.24
        if idx == 0:  # Dragon (S-curved sinuous body + head + pearl)
            ts = np.linspace(0.0, 1.0, 13)
            pts = [[cx - iw * 0.34 + iw * 0.68 * t, -d * 0.72,
                    0.16 + ih * (0.20 + 0.62 * t + 0.18 * math.sin(2.4 * math.pi * t))] for t in ts]
            rr = [min(iw, ih) * (0.04 + 0.05 * math.sin(math.pi * t)) for t in ts]
            m.add(sw.GLAZED_YELLOW, *g.pipe(pts, rr, n=8), piece="dragon relief")
            # Flaming pearl in upper corner
            m.add(sw.MOTIF_RED, *g.cyl((cx + iw * 0.24, -d * 0.45, 0.12 + ih * 0.78),
                                       (cx + iw * 0.24, -d * 0.88, 0.12 + ih * 0.78), min(iw, ih) * 0.09,
                                       min(iw, ih) * 0.07, n=10), piece="pearl")
        else:  # Tiger (compact striding body + head + raised tail)
            ts = np.linspace(0.0, 1.0, 11)
            pts = [[cx - iw * 0.34 + iw * 0.68 * t, -d * 0.72,
                    0.16 + ih * (0.42 + 0.22 * math.sin(math.pi * t))] for t in ts]
            rr = [min(iw, ih) * (0.06 + 0.04 * math.sin(math.pi * t)) for t in ts]
            m.add(sw.TERRACOTTA, *g.pipe(pts, rr, n=8), piece="tiger relief")
            # Tiger head & paws
            m.add(sw.TERRACOTTA, *g.cyl((cx - iw * 0.28, -d * 0.45, 0.16 + ih * 0.50),
                                        (cx - iw * 0.28, -d * 0.90, 0.16 + ih * 0.50), min(iw, ih) * 0.11,
                                        min(iw, ih) * 0.09, n=10), piece="tiger relief")
            # Pine / cloud accents
            for cx_c, cz_c in ((cx + iw * 0.24, 0.12 + ih * 0.80), (cx - iw * 0.22, 0.12 + ih * 0.22)):
                m.add(sw.GLAZED_GREEN, *g.cyl((cx_c, -d * 0.45, cz_c), (cx_c, -d * 0.78, cz_c),
                                              min(iw, ih) * 0.08, n=8), piece="cloud accents")


# =========================================================================== 29. Dragon carriageway step slab
def _dragon_step_slab(m: ds._Mesh, v):
    w, L, h, steps = v["width"], v["length"], v["height"], int(round(v["steps"]))
    hw = w / 2.0
    ramp_w = w * 0.44
    stair_w = (w - ramp_w) / 2.0
    # Solid sloped central granite carriageway slab (y from 0 to L, rising 0 to h)
    prof = Polygon([(0.0, 0.0), (L, 0.0), (L, h), (0.0, 0.10)])
    g.add_poly_x(m, sw.GRANITE, prof, -ramp_w / 2, ramp_w / 2, piece="dragon slab")
    # Flanking side granite stairs
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * ramp_w / 2, sx * hw))
        g.add_stairs(m, ds.STONE, x0, x1, 0.0, L, 0.0, h, steps=max(3, steps), piece="side steps")
        # Low sloped granite cheek walls along outer edges
        c_prof = Polygon([(0.0, 0.0), (L, 0.0), (L, h + 0.55), (0.0, 0.55)])
        cx0, cx1 = sorted((sx * hw, sx * (hw + 0.18)))
        g.add_poly_x(m, sw.GRANITE, c_prof, cx0, cx1, piece="cheek walls")
    # Carved relief dragon coiling up the sloped slab + pearl at top
    ts = np.linspace(0.08, 0.88, 15)
    pts = [[ramp_w * 0.28 * math.sin(2.5 * math.pi * t), L * t, 0.10 + (h - 0.10) * t + 0.05] for t in ts]
    rr = [min(0.08, ramp_w * 0.09) * (0.65 + 0.45 * math.sin(math.pi * t)) for t in ts]
    m.add(sw.GOLD, *g.pipe(pts, rr, n=8), piece="dragon relief")
    # Cloud & wave border frame along slab edges
    for sx in (-1.0, 1.0):
        m.add(sw.LIME_WHITE, *g.cyl((sx * ramp_w * 0.44, 0.05, 0.14),
                                    (sx * ramp_w * 0.44, L - 0.05, h + 0.04), 0.035, n=8), piece="slab border")
    # Flaming pearl near top of slab
    m.add(sw.MOTIF_RED, *g.cyl((0.0, L * 0.90, h * 0.91), (0.0, L * 0.90, h * 0.91 + 0.12),
                               min(0.11, ramp_w * 0.12), min(0.07, ramp_w * 0.08), n=10), piece="pearl")


# =========================================================================== 30. Dragon relief wall (spirit screen)
def _dragon_spirit_wall(m: ds._Mesh, v):
    L, h, t, dragons = v["length"], v["height"], v["thick"], int(round(v["dragons"]))
    hl, ht = L / 2.0, t / 2.0
    plinth_h = min(0.55, h * 0.22)
    roof_h = min(0.65, h * 0.24)
    wall_top = h - roof_h
    # Stepped granite sumeru pedestal base
    m.add(sw.GRANITE, *g.box(-hl - 0.18, -ht - 0.18, 0.0, hl + 0.18, ht + 0.18, plinth_h * 0.55), piece="base plinth")
    m.add(ds.STONE, *g.box(-hl - 0.08, -ht - 0.08, plinth_h * 0.55, hl + 0.08, ht + 0.08, plinth_h), piece="sumeru waist")
    # Main wall core with crimson / teal glazed relief field
    m.add(sw.LACQUER_RED, *g.box(-hl, -ht, plinth_h, hl, ht, wall_top), piece="wall body")
    m.add(sw.GLAZED_GREEN, *g.box(-hl + 0.22, -ht - 0.025, plinth_h + 0.18, hl - 0.22, -ht + 0.005, wall_top - 0.18),
          piece="glazed field")
    # Sculpted sinuous relief dragons chasing pearls across the front face
    nd = max(1, dragons)
    span = L - 0.56
    dw = span / nd
    fh = max(0.3, wall_top - plinth_h - 0.44)
    for i in range(nd):
        cx = -span / 2.0 + dw * (i + 0.5)
        ts = np.linspace(0.0, 1.0, 11)
        pts = [[cx - dw * 0.36 + dw * 0.72 * s, -ht - 0.06,
                plinth_h + 0.26 + fh * (0.5 + 0.32 * math.sin(2.0 * math.pi * s))] for s in ts]
        rr = [min(0.07, fh * 0.08, dw * 0.08) * (0.65 + 0.45 * math.sin(math.pi * s)) for s in ts]
        m.add(sw.GLAZED_YELLOW, *g.pipe(pts, rr, n=8), piece="dragons")
        m.add(sw.MOTIF_RED, *g.cyl((cx, -ht - 0.02, plinth_h + 0.26 + fh * 0.78),
                                   (cx, -ht - 0.09, plinth_h + 0.26 + fh * 0.78), min(0.08, fh * 0.09), n=10),
              piece="pearls")
    # Glazed yellow curved double-slope tiled roof coping with swallowtail ends
    g.add_curved_roof(m, sw.GLAZED_YELLOW, 0.0, 0.0, wall_top - 0.04, L + 0.65, t + 0.65,
                      roof_h * 0.78, curve=0.35, swallowtail=roof_h * 0.25, thick=0.07, nx=8, ny=5, piece="roof coping")
    m.add(sw.GOLD, *g.box(-hl - 0.25, -0.05, wall_top + roof_h * 0.74, hl + 0.25, 0.05, wall_top + roof_h * 0.88),
          piece="ridge")


# =========================================================================== 31. Fish-tail ridge end (chiwen)
def _chiwen_ridge_end(m: ds._Mesh, v):
    h, L, t = v["height"], v["length"], v["thick"]
    ht = t / 2.0
    # Ridge saddle block that bites the ridge beam
    m.add(sw.GLAZED_YELLOW, *g.box(-L * 0.42, -ht * 1.15, 0.0, L * 0.36, ht * 1.15, h * 0.24), piece="jaw saddle")
    # Open dragon mouth & snout gripping ridge
    m.add(sw.LACQUER_RED, *g.box(-L * 0.50, -ht * 0.9, h * 0.08, -L * 0.26, ht * 0.9, h * 0.20), piece="mouth")
    # Sweeping curved scaly dragon-fish body curling up and back into tall tail
    ts = np.linspace(0.0, 1.0, 14)
    pts = []
    rr = []
    for s in ts:
        # Curves up from (-0.18*L, 0.2*h), sweeps back (+x) then curls inward at the top
        x = L * (-0.18 + 0.52 * math.sin(s * math.pi * 0.82) - 0.14 * (s ** 2))
        z = h * (0.18 + 0.78 * (s ** 0.85) - 0.06 * math.sin(s * math.pi))
        pts.append([x, 0.0, z])
        rr.append(max(ht * 0.28, ht * (1.15 - 0.68 * s)))
    m.add(sw.GLAZED_GREEN, *g.pipe(pts, rr, n=10), piece="body")
    # Fanning gilded dorsal crest & tail fin spines along back edge
    for k in range(5):
        s = 0.25 + 0.65 * k / 4.0
        idx = min(len(pts) - 1, int(s * (len(pts) - 1)))
        p0 = np.array(pts[idx])
        p1 = p0 + np.array([L * 0.18, 0.0, h * 0.08])
        m.add(sw.GOLD, *g.cyl(p0, p1, ht * 0.26, ht * 0.08, n=6), piece="dorsal fins")
    # Prominent dragon eyes on sides of head
    for sy in (-1.0, 1.0):
        m.add(sw.GOLD, *g.cyl((-L * 0.22, sy * ht * 0.85, h * 0.26), (-L * 0.22, sy * ht * 1.35, h * 0.26),
                              ht * 0.26, ht * 0.18, n=8), piece="eyes")


# =========================================================================== 32. Flaming pearl ridge centre
def _flaming_pearl(m: ds._Mesh, v):
    h, diam, flames = v["height"], v["diameter"], int(round(v["flames"]))
    r = min(diam / 2.0, h * 0.34)
    base_h = max(0.12, h * 0.26)
    # Cloud & lotus saddle base sitting on ridge
    prof_b = [(0.0, 0.0), (r * 1.25, 0.0), (r * 1.15, base_h * 0.35), (r * 0.72, base_h * 0.65),
              (r * 0.92, base_h * 0.88), (r * 0.55, base_h), (0.0, base_h)]
    m.add(sw.GLAZED_GREEN, *g.lathe(prof_b, n=16, cx=0.0, cy=0.0, cz=0.0), piece="lotus base")
    # Turned golden pearl orb
    cz = base_h + r * 0.92
    ts = np.linspace(-math.pi / 2, math.pi / 2, 13)
    prof_p = [(0.0, -r)] + [(r * math.cos(a), r * math.sin(a)) for a in ts] + [(0.0, r)]
    m.add(sw.GOLD, *g.lathe(prof_p, n=18, cx=0.0, cy=0.0, cz=cz), piece="pearl")
    # Ring of curling red-and-gold flame tongues radiating out and upward
    nf = max(5, flames)
    for k in range(nf):
        ang = -math.radians(55) + math.radians(290) * k / max(1, nf - 1)
        s_pts = []
        s_r = []
        flame_l = max(0.14, h - cz - r * 0.3) * (0.72 + 0.28 * math.sin(math.pi * k / max(1, nf - 1)))
        for j in range(6):
            u = j / 5.0
            rad_d = r * 0.92 + flame_l * u
            curl = 0.22 * math.sin(u * math.pi) * (1.0 if k % 2 == 0 else -1.0)
            px = rad_d * math.cos(ang + curl)
            pz = cz + rad_d * math.sin(ang + curl) + flame_l * 0.18 * (u ** 1.6)
            s_pts.append([px, 0.0, max(base_h * 0.4, pz)])
            s_r.append(max(0.012, r * 0.20 * (1.0 - 0.78 * u)))
        col = VERMILION if k % 2 == 0 else sw.GLAZED_YELLOW
        m.add(col, *g.pipe(s_pts, s_r, n=6), piece="red flames" if k % 2 == 0 else "gold flames")


# =========================================================================== 33. Gilded deity shrine cabinet (shen kan)
def _deity_shrine_cabinet(m: ds._Mesh, v):
    w, h, d, bays = v["width"], v["height"], v["depth"], int(round(v["bays"]))
    hw, hd = w / 2.0, d / 2.0
    plinth_h = min(0.75, h * 0.28)
    roof_h = min(0.85, h * 0.28)
    niche_h = h - plinth_h - roof_h
    # Carved red-and-gold altar cabinet base
    m.add(sw.LACQUER_RED, *g.box(-hw, -hd, 0.0, hw, hd, plinth_h), piece="base cabinet")
    m.add(sw.GOLD, *g.box(-hw + 0.08, -hd - 0.025, 0.10, hw - 0.08, -hd + 0.005, plinth_h - 0.10),
          piece="base carving")
    # Back wall & openwork side panels of shrine niche
    m.add(sw.LACQUER_RED, *g.box(-hw, hd - 0.08, plinth_h, hw, hd, plinth_h + niche_h), piece="back wall")
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * hw, sx * (hw - 0.06)))
        m.add(sw.GOLD, *g.box(x0, -hd * 0.65, plinth_h, x1, hd - 0.08, plinth_h + niche_h), piece="side screens")
    # Front columns dividing 1-3 bays & gilded carved beam valance
    nb = max(1, bays)
    bw = w / nb
    cr = max(0.035, min(0.07, w * 0.03))
    for i in range(nb + 1):
        px = -hw + 0.06 + (w - 0.12) * i / nb
        m.add(sw.LACQUER_RED, *g.cyl((px, -hd + 0.08, plinth_h), (px, -hd + 0.08, plinth_h + niche_h), cr, n=10),
              piece="columns")
    # Gilded openwork valance hanging across front top
    m.add(sw.GOLD, *g.box(-hw + 0.06, -hd + 0.04, plinth_h + niche_h - 0.24,
                          hw - 0.06, -hd + 0.11, plinth_h + niche_h), piece="gilded valance")
    # Raised inner deity dais & golden halo tablet per bay
    for i in range(nb):
        cx = -hw + bw * (i + 0.5)
        tw = min(bw * 0.45, 0.36)
        m.add(sw.GOLD, *g.box(cx - tw, hd - 0.34, plinth_h, cx + tw, hd - 0.10, plinth_h + 0.18), piece="deity dais")
        m.add(sw.GOLD, *g.box(cx - tw * 0.55, hd - 0.18, plinth_h + 0.18, cx + tw * 0.55, hd - 0.10,
                              plinth_h + niche_h * 0.72), piece="deity tablets")
    # Miniature sweeping Chinese swallowtail canopy roof
    g.add_curved_roof(m, sw.GLAZED_YELLOW, 0.0, 0.0, plinth_h + niche_h - 0.03,
                      w * 1.24, d * 1.32, roof_h * 0.72, curve=0.38, swallowtail=roof_h * 0.30,
                      thick=0.06, nx=8, ny=5, piece="canopy roof")
    m.add(sw.GOLD, *g.box(-hw * 0.9, -0.04, plinth_h + niche_h + roof_h * 0.68,
                          hw * 0.9, 0.04, plinth_h + niche_h + roof_h * 0.82), piece="ridge")


# =========================================================================== 34. Granite temple balustrade
def _granite_balustrade(m: ds._Mesh, v):
    L, h, bays = v["length"], v["height"], int(round(v["bays"]))
    hl = L / 2.0
    plinth_h = 0.16
    rail_h = 0.10
    # Stepped granite plinth & moulded top handrail
    m.add(sw.GRANITE, *g.box(-hl, -0.14, 0.0, hl, 0.14, plinth_h), piece="plinth")
    m.add(sw.GRANITE, *g.box(-hl, -0.11, h - rail_h, hl, 0.11, h), piece="handrail")
    # Square granite posts with lotus-bud finials
    nb = max(1, bays)
    bw = L / nb
    for i in range(nb + 1):
        px = -hl + i * bw
        m.add(sw.GRANITE, *g.box(px - 0.10, -0.10, 0.0, px + 0.10, 0.10, h + 0.12), piece="posts")
        m.add(ds.STONE, *g.box(px - 0.12, -0.12, h + 0.10, px + 0.12, 0.12, h + 0.16), piece="post caps")
        # Carved lotus bud finial
        prof = [(0.0, 0.0), (0.08, 0.0), (0.09, 0.06), (0.055, 0.13), (0.0, 0.18)]
        m.add(ds.STONE, *g.lathe(prof, n=10, cx=px, cy=0.0, cz=h + 0.16), piece="lotus finials")
    # Carved relief infill panels + central green ceramic medallion per bay
    for i in range(nb):
        xa = -hl + i * bw + 0.11
        xb = -hl + (i + 1) * bw - 0.11
        xm = 0.5 * (xa + xb)
        if xb - xa > 0.18:
            m.add(ds.STONE, *g.box(xa, -0.055, plinth_h, xb, 0.055, h - rail_h), piece="infill panels")
            rad = min((xb - xa) * 0.28, (h - plinth_h - rail_h) * 0.34)
            zm = 0.5 * (plinth_h + h - rail_h)
            m.add(sw.GLAZED_GREEN, *g.cyl((xm, -0.072, zm), (xm, 0.072, zm), rad, rad, n=12), piece="ceramic insets")


# =========================================================================== 35. Hanging spiral incense coils
def _spiral_incense_coils(m: ds._Mesh, v):
    w, d, h, cols, rows = v["width"], v["depth"], v["height"], int(round(v["cols"])), int(round(v["rows"]))
    hw, hd = w / 2.0, d / 2.0
    # Overhead red-lacquer hanging frame beams & corner hanger rods
    m.add(sw.LACQUER_RED, *g.box(-hw, -hd, h - 0.07, hw, -hd + 0.07, h), piece="rack frame")
    m.add(sw.LACQUER_RED, *g.box(-hw, hd - 0.07, h - 0.07, hw, hd, h), piece="rack frame")
    m.add(sw.LACQUER_RED, *g.box(-hw, -hd, h - 0.07, -hw + 0.07, hd, h), piece="rack frame")
    m.add(sw.LACQUER_RED, *g.box(hw - 0.07, -hd, h - 0.07, hw, hd, h), piece="rack frame")
    # Grid of conical spiral incense coils hanging on wire hooks with red wishing tags
    nc, nr = max(1, cols), max(1, rows)
    cw, cd = w / nc, d / nr
    coil_r = min(0.32, cw * 0.38, cd * 0.38)
    coil_h = min(0.72, h * 0.58)
    for c in range(nc):
        cx = -hw + cw * (c + 0.5)
        for r in range(nr):
            cy = -hd + cd * (r + 0.5)
            # Support bar & brass hanging wire
            m.add(sw.GOLD, *g.cyl((cx, cy, h - 0.04), (cx, cy, h - 0.20), 0.008, n=6), piece="hangers")
            # 3D helical conical spiral coil (pipe along descending helix)
            turns = 4.0
            npts = 28
            ts = np.linspace(0.0, 1.0, npts)
            pts = []
            for s in ts:
                ang = 2.0 * math.pi * turns * s
                rad = coil_r * (0.14 + 0.86 * s)
                zz = h - 0.20 - coil_h * s
                pts.append([cx + rad * math.cos(ang), cy + rad * math.sin(ang), zz])
            m.add(INCENSE_BROWN, *g.pipe(pts, max(0.011, coil_r * 0.055), n=6), piece="incense coils")
            # Dangling red wishing tag below each coil
            tag_z1 = h - 0.20 - coil_h * 0.35
            tag_z0 = max(0.08, tag_z1 - min(0.34, h * 0.26))
            m.add(VERMILION, *g.box(cx - 0.04, cy - 0.006, tag_z0, cx + 0.04, cy + 0.006, tag_z1), piece="red tags")


# =========================================================================== 36. Heaven censer / incense cauldron (Tian Gong)
def _heaven_censer(m: ds._Mesh, v):
    w, h, canopy = v["width"], v["height"], int(round(v["canopy"]))
    r = w / 2.0
    plinth_h = min(0.45, h * 0.22)
    belly_z0 = plinth_h + h * 0.22
    belly_z1 = plinth_h + h * (0.56 if canopy else 0.82)
    # Octagonal granite base pedestal
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, plinth_h, r * 1.18, r * 1.08, n=8), piece="stone base")
    # Three bronze beast-paw tripod legs
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0 + math.pi / 6.0
        p0 = (r * 0.74 * math.cos(ang), r * 0.74 * math.sin(ang), plinth_h)
        p1 = (r * 0.56 * math.cos(ang), r * 0.56 * math.sin(ang), belly_z0 + 0.06)
        m.add(BRONZE, *g.cyl(p0, p1, r * 0.16, r * 0.14, n=10), piece="legs")
    # Turned bronze cauldron belly with flared rim
    bh = belly_z1 - belly_z0
    prof = [(0.0, 0.0), (r * 0.62, 0.0), (r * 0.96, bh * 0.32), (r * 1.0, bh * 0.58),
            (r * 0.78, bh * 0.80), (r * 0.94, bh * 0.94), (r * 0.86, bh), (0.0, bh)]
    m.add(BRONZE, *g.lathe(prof, n=24, cx=0.0, cy=0.0, cz=belly_z0), piece="cauldron body")
    # Golden relief waist band & ash sand bed inside rim
    m.add(sw.GOLD, *g.torus((0.0, 0.0, belly_z0 + bh * 0.52), (0.0, 0.0, 1.0), r * 0.98, max(0.02, r * 0.045),
                            n1=20, n2=6), piece="relief band")
    m.add(SAND, *g.cyl((0.0, 0.0, belly_z1 - 0.06), (0.0, 0.0, belly_z1 + 0.02), r * 0.72, r * 0.72, n=18),
          piece="ash bed")
    # Twin upright dragon loop handles
    for sx in (-1.0, 1.0):
        pts = [
            [sx * r * 0.86, 0.0, belly_z0 + bh * 0.65],
            [sx * r * 1.16, 0.0, belly_z0 + bh * 0.82],
            [sx * r * 1.18, 0.0, belly_z1 + bh * 0.36],
            [sx * r * 0.92, 0.0, belly_z1 + bh * 0.38],
            [sx * r * 0.86, 0.0, belly_z1 - 0.02],
        ]
        m.add(BRONZE, *g.pipe(pts, max(0.028, r * 0.07), n=8), piece="handles")
    # Optional tiered pagoda bronze canopy roof over censer
    if canopy:
        cz0 = belly_z1 + (h - belly_z1) * 0.44
        for k in range(4):
            ang = math.pi / 4 + k * math.pi / 2
            px, py = r * 0.78 * math.cos(ang), r * 0.78 * math.sin(ang)
            m.add(BRONZE, *g.cyl((px, py, belly_z1 - 0.04), (px, py, cz0 + 0.04), max(0.025, r * 0.06), n=8),
                  piece="canopy posts")
        ch = max(0.24, h - cz0 - 0.14)
        top_z = g.add_curved_pyramidal_roof(m, BRONZE, 0.0, 0.0, cz0, r * 1.16, ch, sides=6, curve=0.35,
                                            up=min(0.08, ch * 0.14), piece="canopy roof")
        m.add(sw.GOLD, *g.cyl((0.0, 0.0, top_z - 0.03), (0.0, 0.0, top_z + 0.16), r * 0.10, 0.015, n=10),
              piece="finial")


# =========================================================================== 37. Hexagonal palace lantern
def _palace_lantern(m: ds._Mesh, v):
    h, diam, sides = v["height"], v["diameter"], int(round(v["sides"]))
    sides = max(4, sides)
    r = diam / 2.0
    tassel_h = h * 0.22
    crown_h = h * 0.20
    body_z0 = tassel_h + h * 0.08
    body_z1 = h - crown_h - h * 0.08
    # Central beaded hanging tassel pendant at bottom
    m.add(VERMILION, *g.cyl((0.0, 0.0, 0.0), (0.0, 0.0, tassel_h * 0.85), r * 0.16, r * 0.06, n=12),
          piece="bottom tassel")
    m.add(sw.GOLD, *g.prism_n(0.0, 0.0, tassel_h * 0.82, body_z0, r * 0.13, r * 0.18, n=10), piece="tassel cap")
    # Carved stepped wooden lower & upper polygonal collars with gilded bands
    m.add(sw.LACQUER_RED, *g.prism_n(0.0, 0.0, body_z0 - 0.05, body_z0 + 0.04, r * 0.68, r * 0.88, n=sides),
          piece="lower collar")
    m.add(sw.GOLD, *g.prism_n(0.0, 0.0, body_z0 + 0.03, body_z0 + 0.065, r * 0.86, r * 0.86, n=sides),
          piece="collar bands")
    m.add(sw.LACQUER_RED, *g.prism_n(0.0, 0.0, body_z1 - 0.04, body_z1 + 0.045, r * 0.96, r * 1.16, n=sides),
          piece="upper collar")
    m.add(sw.GOLD, *g.prism_n(0.0, 0.0, body_z1 - 0.075, body_z1 - 0.035, r * 0.97, r * 0.97, n=sides),
          piece="collar bands")
    # Translucent glowing silk hexagonal lantern body
    m.add(SILK_GLOW, *g.prism_n(0.0, 0.0, body_z0 + 0.02, body_z1 - 0.02, r * 0.78, r * 0.92, n=sides),
          piece="silk panels")
    # Carved wooden corner ribs, lattice face frets, curved dragon-head brackets & corner tassels
    body_zm = 0.5 * (body_z0 + body_z1)
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides + math.pi / sides
        nang = 2.0 * math.pi * ((k + 1) % sides) / sides + math.pi / sides
        ca, sa = math.cos(ang), math.sin(ang)
        nca, nsa = math.cos(nang), math.sin(nang)
        p0 = (r * 0.84 * ca, r * 0.84 * sa, body_z0)
        p1 = (r * 0.98 * ca, r * 0.98 * sa, body_z1)
        m.add(sw.LACQUER_RED, *g.cyl(p0, p1, max(0.016, r * 0.065), n=8), piece="corner ribs")
        # Decorative lattice rails across each translucent silk panel face
        q0 = (r * 0.84 * nca, r * 0.84 * nsa, body_z0)
        q1 = (r * 0.98 * nca, r * 0.98 * nsa, body_z1)
        for fz in (0.28, 0.72):
            ra = (p0[0] * (1 - fz) + p1[0] * fz, p0[1] * (1 - fz) + p1[1] * fz, body_z0 + (body_z1 - body_z0) * fz)
            rb = (q0[0] * (1 - fz) + q1[0] * fz, q0[1] * (1 - fz) + q1[1] * fz, body_z0 + (body_z1 - body_z0) * fz)
            m.add(sw.LACQUER_RED, *g.cyl(ra, rb, max(0.010, r * 0.036), n=6), piece="face lattice")
        # Mid-panel gilded central floral boss
        ma = 0.5 * (ang + nang)
        if nang < ang:
            ma += math.pi
        m.add(sw.GOLD, *g.cyl((r * 0.82 * math.cos(ma), r * 0.82 * math.sin(ma), body_zm),
                              (r * 0.90 * math.cos(ma), r * 0.90 * math.sin(ma), body_zm),
                              max(0.02, r * 0.14), max(0.015, r * 0.10), n=8), piece="face bosses")
        # Upturned dragon-head crown bracket + mini beaded tassel at every corner
        bx, by = r * 1.28 * ca, r * 1.28 * sa
        m.add(sw.GOLD, *g.cyl(p1, (bx, by, body_z1 + crown_h * 0.38),
                              max(0.015, r * 0.058), max(0.010, r * 0.032), n=6), piece="dragon brackets")
        m.add(VERMILION, *g.cyl((bx, by, body_z1 - tassel_h * 0.62), (bx, by, body_z1 + crown_h * 0.24),
                                max(0.014, r * 0.048), max(0.008, r * 0.022), n=6), piece="corner tassels")
    # Flared carved canopy crown, gilded crest lotus & hanging ring
    top_z = g.add_curved_pyramidal_roof(m, sw.LACQUER_RED, 0.0, 0.0, body_z1 + 0.02, r * 1.08, crown_h,
                                        sides=sides, curve=0.38, up=min(0.045, crown_h * 0.18), piece="crown")
    m.add(sw.GOLD, *g.prism_n(0.0, 0.0, top_z - 0.02, top_z + r * 0.12, r * 0.24, r * 0.10, n=sides),
          piece="crown finial")
    m.add(sw.GOLD, *g.torus((0.0, 0.0, top_z + r * 0.22), (0.0, 1.0, 0.0), r * 0.15, max(0.012, r * 0.042),
                            n1=14, n2=6), piece="hanging ring")


# =========================================================================== 38. Hip ridge end scroll
def _hip_ridge_scroll(m: ds._Mesh, v):
    L, h, t = v["length"], v["height"], v["thick"]
    ht = t / 2.0
    # Tile saddle base resting along hip ridge
    m.add(sw.GLAZED_GREEN, *g.box(-L * 0.5, -ht * 1.15, 0.0, L * 0.28, ht * 1.15, h * 0.24), piece="ridge base")
    # Rising volute cloud scroll sweeping forward and curling inward
    ts = np.linspace(0.0, 1.0, 18)
    pts, rr = [], []
    for s in ts:
        if s < 0.45:
            u = s / 0.45
            x = -L * 0.42 + L * 0.72 * u
            z = h * (0.20 + 0.45 * (u ** 1.7))
        else:
            u = (s - 0.45) / 0.55
            ang = -math.pi * 0.25 + u * math.pi * 1.65
            rad = min(L, h) * 0.30 * (1.0 - 0.52 * u)
            x = L * 0.18 + rad * math.cos(ang)
            z = h * 0.68 + rad * math.sin(ang)
        pts.append([x, 0.0, max(0.08, z)])
        rr.append(max(ht * 0.22, ht * (0.95 - 0.58 * s)))
    m.add(sw.GLAZED_YELLOW, *g.pipe(pts, rr, n=10), piece="scroll curl")
    # Gilded lotus bud & crest leaves on top of curl
    m.add(sw.GOLD, *g.cyl((L * 0.14, 0.0, h * 0.72), (L * 0.22, 0.0, h), ht * 0.45, ht * 0.10, n=8), piece="bud crest")


DESIGNS = (
    ds.Design("cn_bagua_plaque", KIND, "Bagua plaque", "facade",
              "An octagonal Chinese Bagua mirror plaque with eight trigrams mounted on a gilded red door lintel.",
              (_P("width", "Width", 0.8, 0.3, 1.2, 0.05), _P("depth", "Thickness", 0.08, 0.04, 0.15, 0.01),
               _P("plaque_ratio", "Octagon ratio", 0.62, 0.4, 0.85, 0.05))),
    ds.Design("cn_ping_feng_screen", KIND, "Carved timber screen", "ground",
              "A multi-panel Chinese ping feng timber screen partition with upper latticework, gilded frieze and wainscot.",
              (_P("width", "Width", 3.6, 1.8, 6.0, 0.2), _P("height", "Height", 2.8, 2.0, 4.0, 0.1),
               _P("panels", "Panels", 6, 2, 10, 1, "", 0), _P("fold", "Fold depth", 0.18, 0.0, 0.5, 0.02))),
    ds.Design("cn_medicine_cabinet", KIND, "Bai Zi Gui cabinet", "ground",
              "A traditional Chinese apothecary medicine cabinet with a grid of labelled drawers, brass pulls and cupboards.",
              (_P("width", "Width", 2.6, 1.2, 5.0, 0.2), _P("height", "Height", 2.2, 1.5, 2.8, 0.1),
               _P("depth", "Depth", 0.48, 0.38, 0.65, 0.02), _P("cols", "Drawer columns", 8, 4, 16, 1, "", 0),
               _P("rows", "Drawer rows", 6, 3, 10, 1, "", 0))),
    ds.Design("cn_pan_cover_roof", KIND, "Clay tile roof", "ground",
              "A pitched Chinese pan-and-cover clay tile roof with half-round roll ribs, white ridge and eave discs.",
              (_P("length", "Length", 6.0, 2.0, 14.0, 0.5), _P("width", "Span width", 4.5, 2.0, 10.0, 0.5),
               _P("pitch", "Roof pitch", 26, 15, 38, 1, "°", 0), _P("tile_w", "Tile row width", 0.24, 0.16, 0.35, 0.02))),
    ds.Design("cn_shop_counter", KIND, "Shop counter", "ground",
              "An old Sarawak Chinese provision shop timber counter with panelled front and top glass display vitrine.",
              (_P("length", "Length", 2.8, 1.2, 6.0, 0.2), _P("depth", "Depth", 0.68, 0.5, 0.9, 0.05),
               _P("height", "Total height", 1.12, 0.85, 1.4, 0.05), _P("bays", "Front panels", 4, 2, 8, 1, "", 0))),
    ds.Design("cn_ceramic_vent_tiles", KIND, "Ceramic vent tiles", "wall",
              "A recessed wall panel of green-glazed ceramic pierced vent tiles with coin and quatrefoil motifs.",
              (_P("width", "Width", 1.2, 0.4, 3.0, 0.1), _P("height", "Height", 0.6, 0.25, 1.5, 0.05),
               _P("depth", "Push in", 0.2, 0.12, 0.4, 0.02), _P("cols", "Tile columns", 5, 2, 12, 1, "", 0),
               _P("rows", "Tile rows", 2, 1, 6, 1, "", 0))),
    ds.Design("cn_plank_shopfront", KIND, "Timber plank front", "wall",
              "A removable slotted timber plank shopfront with numbered boards, iron lock bar and lattice transom.",
              (_P("width", "Width", 3.2, 2.0, 4.5, 0.2), _P("height", "Height", 2.6, 2.0, 3.6, 0.1),
               _P("depth", "Push in", 0.25, 0.15, 0.5, 0.05), _P("planks", "Timber planks", 10, 5, 18, 1, "", 0))),
    ds.Design("cn_drum_stones", KIND, "Drum stones", "ground",
              "A pair of carved granite temple doorway drum stones on pedestals flanking a main entrance.",
              (_P("gap", "Doorway gap", 1.8, 0.9, 3.6, 0.1), _P("height", "Total height", 1.1, 0.7, 1.5, 0.05),
               _P("diameter", "Drum diameter", 0.65, 0.4, 0.9, 0.05))),
    ds.Design("cn_dragon_tiger_panels", KIND, "Dragon & tiger", "facade",
              "A pair of framed granite porch relief panels depicting a coiled dragon on the left and tiger on the right.",
              (_P("width", "Total width", 2.6, 1.2, 4.5, 0.1), _P("height", "Panel height", 1.4, 0.8, 2.4, 0.1),
               _P("depth", "Relief depth", 0.14, 0.06, 0.24, 0.02), _P("gap", "Centre gap", 0.4, 0.1, 1.2, 0.1))),
    ds.Design("cn_dragon_step_slab", KIND, "Imperial ramp slab", "ground",
              "A sloped carved granite dragon carriageway slab flanked by flights of temple steps and cheek walls.",
              (_P("width", "Total width", 3.2, 1.6, 6.0, 0.2), _P("length", "Run length", 3.0, 1.4, 6.0, 0.2),
               _P("height", "Climb height", 1.1, 0.5, 2.2, 0.1), _P("steps", "Side steps", 7, 3, 14, 1, "", 0))),
    ds.Design("cn_dragon_spirit_wall", KIND, "Spirit screen", "ground",
              "A freestanding Chinese dragon relief spirit wall on a granite base under a curved yellow-tiled coping.",
              (_P("length", "Length", 6.0, 3.0, 16.0, 0.5), _P("height", "Height", 2.8, 1.5, 4.0, 0.1),
               _P("thick", "Wall thickness", 0.48, 0.35, 0.65, 0.02), _P("dragons", "Relief dragons", 3, 1, 7, 1, "", 0))),
    ds.Design("cn_chiwen_ridge_end", KIND, "Chiwen finial", "ground",
              "A glazed ceramic chiwen dragon-fish ridge-end ornament biting the roof ridge with a tall curled tail.",
              (_P("height", "Height", 1.1, 0.5, 2.0, 0.1), _P("length", "Length", 0.72, 0.35, 1.2, 0.05),
               _P("thick", "Thickness", 0.24, 0.12, 0.42, 0.02))),
    ds.Design("cn_flaming_pearl", KIND, "Flaming pearl", "ground",
              "A gilded temple ridge-centre flaming pearl on a lotus base encircled by curling red and gold flames.",
              (_P("height", "Total height", 0.95, 0.4, 1.6, 0.05), _P("diameter", "Pearl diameter", 0.42, 0.2, 0.8, 0.04),
               _P("flames", "Flame tongues", 9, 5, 14, 1, "", 0))),
    ds.Design("cn_deity_shrine_cabinet", KIND, "Deity shrine", "ground",
              "A gilded interior Chinese deity shrine cabinet with carved valance, red pillars and swallowtail canopy.",
              (_P("width", "Width", 2.0, 0.9, 3.5, 0.1), _P("height", "Height", 2.6, 1.4, 4.0, 0.1),
               _P("depth", "Depth", 0.95, 0.5, 1.6, 0.05), _P("bays", "Shrine bays", 3, 1, 3, 1, "", 0))),
    ds.Design("cn_granite_balustrade", KIND, "Granite rail", "ground",
              "A carved granite temple balustrade with lotus-capped posts, stone infill panels and green ceramic insets.",
              (_P("length", "Length", 4.0, 1.2, 12.0, 0.2), _P("height", "Height", 0.9, 0.6, 1.2, 0.05),
               _P("bays", "Bays", 3, 1, 8, 1, "", 0))),
    ds.Design("cn_spiral_incense_coils", KIND, "Incense coils", "ground",
              "A suspended temple frame of conical spiral incense coils hanging on brass hooks with red wishing tags.",
              (_P("width", "Frame width", 2.0, 0.6, 4.5, 0.2), _P("depth", "Frame depth", 1.4, 0.6, 3.5, 0.2),
               _P("height", "Hang height", 1.3, 0.8, 2.2, 0.1), _P("cols", "Columns", 3, 1, 5, 1, "", 0),
               _P("rows", "Rows", 2, 1, 4, 1, "", 0))),
    ds.Design("cn_heaven_censer", KIND, "Heaven censer", "ground",
              "A large courtyard Tian Gong bronze incense cauldron on paw legs with loop handles and optional canopy.",
              (_P("width", "Cauldron width", 1.2, 0.55, 2.0, 0.1), _P("height", "Total height", 2.1, 1.0, 3.5, 0.1),
               _P("canopy", "Canopy roof (0/1)", 1, 0, 1, 1, "", 0))),
    ds.Design("cn_palace_lantern", KIND, "Palace lantern", "ground",
              "A polygonal Chinese palace lantern with red carved ribs, glowing silk panels, dragon brackets and tassels.",
              (_P("height", "Total height", 1.0, 0.45, 1.6, 0.05), _P("diameter", "Diameter", 0.55, 0.25, 0.9, 0.05),
               _P("sides", "Sides", 6, 4, 8, 2, "", 0))),
    ds.Design("cn_hip_ridge_scroll", KIND, "Hip ridge curl", "ground",
              "An upturned glazed ceramic hip-ridge end ornament curling into a cloud scroll with a gilded bud crest.",
              (_P("length", "Length", 0.72, 0.3, 1.2, 0.05), _P("height", "Height", 0.65, 0.25, 1.2, 0.05),
               _P("thick", "Thickness", 0.18, 0.10, 0.32, 0.02))),
)

BUILDERS = {
    "cn_bagua_plaque": _bagua_plaque,
    "cn_ping_feng_screen": _ping_feng_screen,
    "cn_medicine_cabinet": _medicine_cabinet,
    "cn_pan_cover_roof": _pan_cover_roof,
    "cn_shop_counter": _shop_counter,
    "cn_ceramic_vent_tiles": _ceramic_vent_tiles,
    "cn_plank_shopfront": _plank_shopfront,
    "cn_drum_stones": _drum_stones,
    "cn_dragon_tiger_panels": _dragon_tiger_panels,
    "cn_dragon_step_slab": _dragon_step_slab,
    "cn_dragon_spirit_wall": _dragon_spirit_wall,
    "cn_chiwen_ridge_end": _chiwen_ridge_end,
    "cn_flaming_pearl": _flaming_pearl,
    "cn_deity_shrine_cabinet": _deity_shrine_cabinet,
    "cn_granite_balustrade": _granite_balustrade,
    "cn_spiral_incense_coils": _spiral_incense_coils,
    "cn_heaven_censer": _heaven_censer,
    "cn_palace_lantern": _palace_lantern,
    "cn_hip_ridge_scroll": _hip_ridge_scroll,
}

sw.register(
    DESIGNS,
    BUILDERS,
    doorlike=("cn_plank_shopfront",),
    on_ridge=("cn_chiwen_ridge_end", "cn_flaming_pearl", "cn_hip_ridge_scroll"),
    words=WORDS,
)
