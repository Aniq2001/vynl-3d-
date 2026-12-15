"""Chinese architecture pieces, part 3 (items 39-57): altar incense urns, joss paper furnaces, lotus column bases,
pierced gilded beam valances, ridge gourd/pagoda finials, spiral caisson ceilings, stone couplet pillars, temple bell
and drum stands, tile eave edges, ridge dragons with pearl, porcelain mosaic ridge bands, gable end plaster reliefs,
granite bamboo-bar windows, leaping ridge carp, Hokkien swallowtail ridge tips, temple triple doorways, giant dragon
joss sticks, guardian stone lions, and upturned eave corners."""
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
BRONZE = (118, 94, 58)
VERMILION = (196, 48, 36)
SAND = (206, 190, 154)
PORCELAIN_BLUE = (46, 98, 152)
DRUM_SKIN = (234, 216, 178)
INCENSE_TAN = (182, 138, 86)
WORDS = {
    CREAM_PLASTER: "cream plaster",
    BRONZE: "bronze",
    VERMILION: "vermilion",
    SAND: "sand",
    PORCELAIN_BLUE: "porcelain blue",
    DRUM_SKIN: "drum skin",
    INCENSE_TAN: "incense",
}


# =========================================================================== 39. Incense urn with joss sticks (ding)
def _incense_urn(m: ds._Mesh, v):
    w, h, sticks = v["width"], v["height"], int(round(v["sticks"]))
    r = w / 2.0
    plinth_h = min(0.14, h * 0.10)
    leg_h = h * 0.32
    belly_h = h * 0.56
    # Octagonal carved stone base plinth ring supporting the bronze cauldron
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, plinth_h, r * 0.96, r * 0.88, n=8, phase=math.pi / 8),
          piece="stone plinth")
    # Three sculpted bronze tripod legs with flared lion-paw feet & golden monster-mask knee bosses
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0 + math.pi / 6.0
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = (r * 0.68 * ca, r * 0.68 * sa, plinth_h)
        p1 = (r * 0.52 * ca, r * 0.52 * sa, leg_h + belly_h * 0.16)
        m.add(BRONZE, *g.cyl(p0, p1, r * 0.15, r * 0.19, n=12), piece="legs")
        m.add(BRONZE, *g.prism_n(p0[0], p0[1], plinth_h, plinth_h + leg_h * 0.24, r * 0.22, r * 0.16, n=8),
              piece="paw feet")
        m.add(sw.GOLD, *g.cyl((r * 0.56 * ca, r * 0.56 * sa, leg_h * 0.95),
                              (r * 0.72 * ca, r * 0.72 * sa, leg_h * 0.95), r * 0.14, r * 0.09, n=8),
              piece="leg masks")
    # Turned bronze ding urn belly with flared lip & neck constriction
    prof = [(0.0, 0.0), (r * 0.60, 0.0), (r * 0.96, belly_h * 0.32), (r * 1.02, belly_h * 0.58),
            (r * 0.80, belly_h * 0.80), (r * 0.95, belly_h * 0.94), (r * 0.84, belly_h), (0.0, belly_h)]
    m.add(BRONZE, *g.lathe(prof, n=26, cx=0.0, cy=0.0, cz=leg_h), piece="urn body")
    # Dual gilded relief bands & raised auspicious studs encircling the cauldron belly
    for fz, rr in ((0.44, r * 1.01), (0.72, r * 0.88)):
        m.add(sw.GOLD, *g.torus((0.0, 0.0, leg_h + belly_h * fz), (0.0, 0.0, 1.0),
                                rr, max(0.012, r * 0.048), n1=24, n2=6), piece="relief band")
    for k in range(12):
        ang = 2.0 * math.pi * k / 12.0
        m.add(sw.GOLD, *g.cyl((r * 0.96 * math.cos(ang), r * 0.96 * math.sin(ang), leg_h + belly_h * 0.58),
                              (r * 1.08 * math.cos(ang), r * 1.08 * math.sin(ang), leg_h + belly_h * 0.58),
                              r * 0.06, r * 0.035, n=6), piece="belly studs")
    # Sculpted upright loop dragon-ear handles with gilded top scroll crests
    for sx in (-1.0, 1.0):
        pts = [[sx * r * 0.85, 0.0, leg_h + belly_h * 0.68],
               [sx * r * 1.18, 0.0, leg_h + belly_h * 0.88],
               [sx * r * 1.16, 0.0, leg_h + belly_h * 1.28],
               [sx * r * 0.86, 0.0, leg_h + belly_h * 1.26],
               [sx * r * 0.82, 0.0, leg_h + belly_h * 0.94]]
        m.add(BRONZE, *g.pipe(pts, max(0.015, r * 0.078), n=10), piece="handles")
        m.add(sw.GOLD, *g.prism_n(sx * r * 1.02, 0.0, leg_h + belly_h * 1.24, leg_h + belly_h * 1.42,
                                  r * 0.14, r * 0.04, n=8), piece="handle crests")
    # Ash/sand bed & bristling joss sticks
    z_top = leg_h + belly_h
    m.add(SAND, *g.cyl((0.0, 0.0, z_top - 0.04), (0.0, 0.0, z_top + 0.018), r * 0.72, r * 0.68, n=18), piece="sand bed")
    rng = np.random.default_rng(39)
    n_st = min(40, max(0, sticks))
    sr = max(0.004, r * 0.018)
    for k in range(n_st):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = r * 0.52 * math.sqrt(rng.random())
        bx, by = rad * math.cos(ang), rad * math.sin(ang)
        tilt = rng.uniform(0.04, 0.16)
        sl = h * rng.uniform(0.45, 0.78)
        tx, ty = bx + sl * tilt * math.cos(ang), by + sl * tilt * math.sin(ang)
        m.add(VERMILION, *g.cyl((bx, by, z_top), (bx + (tx - bx) * 0.25, by + (ty - by) * 0.25, z_top + sl * 0.25),
                                sr, sr, n=5), piece="stick stems")
        m.add(INCENSE_TAN, *g.cyl((bx + (tx - bx) * 0.25, by + (ty - by) * 0.25, z_top + sl * 0.25),
                                  (tx, ty, z_top + sl), sr * 1.25, sr * 1.1, n=5), piece="joss sticks")


# =========================================================================== 40. Joss paper furnace (jin lu)
def _joss_paper_furnace(m: ds._Mesh, v):
    w, h, tiers = v["width"], v["height"], int(round(v["tiers"]))
    r = w / 2.0
    base_h = min(0.55, h * 0.18)
    chamber_h = h * 0.36
    # Stepped octagonal granite plinth
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, base_h * 0.55, r * 1.18, r * 1.14, n=8), piece="plinth")
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, base_h * 0.55, base_h, r * 1.04, r * 1.02, n=8), piece="plinth")
    # Main octagonal brick/red-stucco firebox chamber
    m.add(sw.TERRACOTTA, *g.prism_n(0.0, 0.0, base_h, base_h + chamber_h, r * 0.95, r * 0.90, n=8), piece="firebox")
    # Arched fire mouth opening & iron bars on front face (-y)
    mw, mh = r * 0.84, chamber_h * 0.62
    mouth_out = g.arch_poly(mw + 0.14, mh + 0.08, "round", n=14)
    mouth_in = g.arch_poly(mw, mh, "round", n=14)
    g.add_poly_y(m, sw.GRANITE, mouth_out.difference(mouth_in), -r * 0.98, -r * 0.80, piece="mouth surround")
    g.add_poly_y(m, sw.MOTIF_BLACK, mouth_in, -r * 0.92, -r * 0.78, piece="fire mouth")
    # Horizontal iron grate bars across mouth
    for k in range(3):
        gz = base_h + 0.08 + mh * (k + 0.5) / 4.0
        m.add(sw.CAST_IRON, *g.cyl((-mw * 0.45, -r * 0.93, gz), (mw * 0.45, -r * 0.93, gz), 0.015, n=6),
              piece="grate bars")
    # Stacked pagoda roof tiers (1-3) tapering to chimney gourd finial
    z = base_h + chamber_h
    rem_h = max(0.6, h - z - h * 0.14)
    nt = max(1, tiers)
    th = rem_h / nt
    for k in range(nt):
        sc = 1.0 - 0.24 * k
        eave_r = r * 1.24 * sc
        top_z = g.add_curved_pyramidal_roof(m, sw.GLAZED_GREEN, 0.0, 0.0, z - 0.03,
                                            eave_r, th * 0.55, sides=8, curve=0.35, up=min(0.09, th * 0.15),
                                            piece="eave roofs")
        if k < nt - 1:
            m.add(sw.LACQUER_RED, *g.prism_n(0.0, 0.0, z + th * 0.42, z + th, r * 0.68 * sc, r * 0.62 * sc, n=8),
                  piece="upper tiers")
        z += th
    # Gourd chimney finial
    fh = h * 0.16
    prof = [(0.0, 0.0), (r * 0.26, 0.0), (r * 0.16, fh * 0.30), (r * 0.22, fh * 0.55),
            (r * 0.09, fh * 0.76), (r * 0.14, fh * 0.88), (0.0, fh)]
    m.add(sw.GOLD, *g.lathe(prof, n=14, cx=0.0, cy=0.0, cz=z - th * 0.42), piece="finial")


# =========================================================================== 41. Lotus / drum column base
def _lotus_column_base(m: ds._Mesh, v):
    w, h, petals = v["width"], v["height"], int(round(v["petals"]))
    hw = w / 2.0
    plinth_h = h * 0.30
    drum_h = h * 0.58
    neck_h = h * 0.12
    # Square chamfered granite footing plinth
    m.add(sw.GRANITE, *g.box(-hw, -hw, 0.0, hw, hw, plinth_h * 0.72), piece="plinth")
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, plinth_h * 0.72, plinth_h, hw * 1.04, hw * 0.92, n=8, phase=math.pi / 8),
          piece="plinth")
    # Bulging turned granite drum body
    r = hw * 0.86
    prof = [(0.0, 0.0), (r * 0.78, 0.0), (r * 1.0, drum_h * 0.40), (r * 0.96, drum_h * 0.72),
            (r * 0.76, drum_h), (r * 0.72, drum_h + neck_h), (0.0, drum_h + neck_h)]
    m.add(ds.STONE, *g.lathe(prof, n=24, cx=0.0, cy=0.0, cz=plinth_h), piece="drum body")
    # Upturned carved lotus petals around the drum perimeter
    np_ct = max(8, min(24, petals))
    pr = max(0.02, 2.0 * math.pi * r / (np_ct * 2.6))
    for k in range(np_ct):
        ang = 2.0 * math.pi * k / np_ct
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = (r * 0.92 * ca, r * 0.92 * sa, plinth_h + drum_h * 0.15)
        p1 = (r * 1.05 * ca, r * 1.05 * sa, plinth_h + drum_h * 0.78)
        m.add(sw.GRANITE, *g.cyl(p0, p1, pr, pr * 0.45, n=6), piece="lotus petals")
    # Bead/nail-head collar ring at top of drum
    m.add(sw.GRANITE, *g.torus((0.0, 0.0, plinth_h + drum_h), (0.0, 0.0, 1.0),
                               r * 0.76, max(0.015, h * 0.045), n1=20, n2=6), piece="bead ring")


# =========================================================================== 42. Pierced gilded beam valance
def _gilded_beam_valance(m: ds._Mesh, v):
    w, h, d, bays = v["width"], v["height"], v["depth"], int(round(v["bays"]))
    hw = w / 2.0
    # Top red lacquer header beam & moulded trim (y <= 0)
    m.add(sw.LACQUER_RED, *g.box(-hw, -d, h - 0.10, hw, 0.0, h), piece="header beam")
    m.add(sw.GOLD, *g.box(-hw, -d - 0.02, h - 0.13, hw, -0.01, h - 0.09), piece="top moulding")
    # Scalloped cloud-arch lower valance border with pierced openwork bays
    nb = max(2, bays)
    bw = w / nb
    for i in range(nb):
        xa = -hw + i * bw
        xb = xa + bw
        xm = 0.5 * (xa + xb)
        # Cloud-scalloped side drops + arched bottom cutout per bay
        ts = np.linspace(0.0, math.pi, 11)
        arch_z0 = h * 0.18
        arch_rise = h * 0.42
        pts = [(xa, h - 0.12), (xb, h - 0.12), (xb, arch_z0)] + [
            (xm + (bw * 0.42) * math.cos(a), arch_z0 + arch_rise * math.sin(a)) for a in ts
        ] + [(xa, arch_z0)]
        g.add_poly_y(m, sw.GOLD, orient(Polygon(pts).buffer(0), 1.0), -d * 0.85, -d * 0.18, piece="gilded apron")
        # Scrollwork filigree rods & central medallion in each bay
        rod_r = min(0.016, d * 0.32)
        for sx in (-1.0, 1.0):
            m.add(sw.LACQUER_RED, *g.cyl((xm + sx * bw * 0.35, -d * 0.55, h * 0.25),
                                         (xm + sx * bw * 0.16, -d * 0.55, h * 0.72), rod_r, n=6), piece="scrollwork")
        m.add(VERMILION, *g.cyl((xm, -d * 0.15, h * 0.74), (xm, -d * 0.96, h * 0.74),
                                min(bw * 0.14, h * 0.14), min(bw * 0.11, h * 0.11), n=10), piece="medallions")
        # Hanging carved drop finial between bays
        if 0 < i < nb:
            drop_r = min(0.032, d * 0.42)
            m.add(sw.GOLD, *g.cyl((xa, -d * 0.52, 0.0), (xa, -d * 0.52, arch_z0 + 0.08), drop_r, drop_r * 0.5, n=8),
                  piece="drop finials")


# =========================================================================== 43. Ridge gourd / mini pagoda finial
def _ridge_gourd_finial(m: ds._Mesh, v):
    h, diam, style = v["height"], v["diameter"], int(round(v["style"]))
    r = diam / 2.0
    base_h = h * 0.24
    # Glazed lotus pedestal saddle
    prof_b = [(0.0, 0.0), (r * 1.12, 0.0), (r * 0.95, base_h * 0.45), (r * 0.65, base_h * 0.75),
              (r * 0.85, base_h), (0.0, base_h)]
    m.add(sw.GLAZED_GREEN, *g.lathe(prof_b, n=16, cx=0.0, cy=0.0, cz=0.0), piece="lotus base")
    if style == 1:  # 3-tier miniature pagoda finial
        z = base_h
        rem = h - base_h
        for k in range(3):
            sc = 1.0 - 0.22 * k
            sh = rem * 0.26
            m.add(sw.LACQUER_RED, *g.prism_n(0.0, 0.0, z, z + sh * 0.55, r * 0.52 * sc, r * 0.48 * sc, n=6),
                  piece="pagoda core")
            g.add_curved_pyramidal_roof(m, sw.GLAZED_YELLOW, 0.0, 0.0, z + sh * 0.50,
                                        r * 0.92 * sc, sh * 0.55, sides=6, curve=0.35, up=min(0.05, sh * 0.14),
                                        piece="pagoda eaves")
            z += sh
        m.add(sw.GOLD, *g.cyl((0.0, 0.0, z - 0.03), (0.0, 0.0, h), r * 0.14, 0.012, n=10), piece="spire")
    else:  # Classic double-bulb auspicious gourd (hulu)
        gh = h - base_h
        ts = np.linspace(0.0, 1.0, 22)
        prof = [(0.0, 0.0)]
        for s in ts:
            if s < 0.50:
                u = s / 0.50
                rad = r * (0.42 + 0.58 * math.sin(u * math.pi))
            elif s < 0.84:
                u = (s - 0.50) / 0.34
                rad = r * (0.36 + 0.38 * math.sin(u * math.pi))
            else:
                u = (s - 0.84) / 0.16
                rad = r * 0.32 * (1.0 - u)
            prof.append((max(0.0, rad), gh * s))
        prof.append((0.0, gh))
        m.add(sw.GOLD, *g.lathe(prof, n=20, cx=0.0, cy=0.0, cz=base_h), piece="gourd body")
        m.add(sw.LACQUER_RED, *g.torus((0.0, 0.0, base_h + gh * 0.50), (0.0, 0.0, 1.0),
                                       r * 0.42, max(0.015, r * 0.08), n1=16, n2=6), piece="waist ribbon")


# =========================================================================== 44. Spiral caisson ceiling (zao jing)
def _caisson_ceiling(m: ds._Mesh, v):
    w, h, rings = v["width"], v["height"], int(round(v["rings"]))
    hw = w / 2.0
    # Outer square timber ceiling coffer border
    outer = sbox(-hw, -hw, hw, hw)
    inner = sbox(-hw * 0.84, -hw * 0.84, hw * 0.84, hw * 0.84)
    g.add_poly_z(m, sw.LACQUER_RED, outer.difference(inner), 0.0, h * 0.22, piece="outer frame")
    # Concentric stepped octagonal bracket rings spiralling upward & inward
    nr = max(3, min(10, rings))
    dz = (h * 0.72) / nr
    for k in range(nr):
        frac = k / nr
        r_out = hw * (0.86 - 0.56 * frac)
        r_in = r_out * 0.82
        rot = k * math.radians(15.0)
        angs = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False) + rot
        p_out = Polygon([(r_out * math.cos(a), r_out * math.sin(a)) for a in angs])
        p_in = Polygon([(r_in * math.cos(a), r_in * math.sin(a)) for a in angs])
        z0 = h * 0.18 + k * dz
        col = sw.LACQUER_RED if k % 2 == 0 else sw.GOLD
        g.add_poly_z(m, col, p_out.difference(p_in), z0, z0 + dz * 1.15,
                     piece="red tiers" if k % 2 == 0 else "gold tiers")
        # Miniature projecting bracket arms around each ring
        for a in angs:
            p0 = (r_out * 0.94 * math.cos(a), r_out * 0.94 * math.sin(a), z0 + dz * 0.5)
            p1 = (r_in * 0.90 * math.cos(a), r_in * 0.90 * math.sin(a), z0 + dz * 0.8)
            m.add(sw.GLAZED_GREEN, *g.cyl(p0, p1, max(0.018, w * 0.012), n=6), piece="bracket arms")
    # Top recessed dome cap with central gilded dragon/pearl boss
    r_cap = hw * 0.34
    m.add(sw.LACQUER_RED, *g.cyl((0.0, 0.0, h * 0.88), (0.0, 0.0, h), r_cap, r_cap * 0.92, n=16), piece="crown cap")
    m.add(sw.GOLD, *g.cyl((0.0, 0.0, h * 0.80), (0.0, 0.0, h * 0.90), r_cap * 0.55, r_cap * 0.42, n=14),
          piece="central boss")


# =========================================================================== 45. Stone pillar with couplet panels
def _couplet_pillar(m: ds._Mesh, v):
    h, w, base_h = v["height"], v["width"], v["base_h"]
    r = w / 2.0
    cap_h = min(0.46, h * 0.13)
    # Stepped carved lotus/drum stone base with raised petal collar
    m.add(sw.GRANITE, *g.box(-r * 1.32, -r * 1.32, 0.0, r * 1.32, r * 1.32, base_h * 0.44), piece="footing")
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, base_h * 0.44, base_h * 0.88, r * 1.24, r * 1.06, n=8, phase=math.pi / 8),
          piece="drum base")
    for k in range(8):
        ang = k * math.pi / 4.0 + math.pi / 8.0
        m.add(sw.GRANITE, *g.prism_n(r * 1.14 * math.cos(ang), r * 1.14 * math.sin(ang),
                                     base_h * 0.48, base_h * 0.86, r * 0.22, r * 0.08, n=6), piece="lotus petals")
    m.add(sw.GOLD, *g.torus((0.0, 0.0, base_h * 0.94), (0, 0, 1), r * 1.02, max(0.015, r * 0.08), n1=16, n2=6),
          piece="base collar")
    # Chamfered octagonal granite shaft
    z0, z1 = base_h, h - cap_h
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, z0, z1, r, r * 0.96, n=8, phase=math.pi / 8), piece="shaft")
    # Vertical sunken/framed curved couplet inscription panels on front (-y) & rear (+y) faces with gilt borders
    pw = r * 0.92
    pz0 = z0 + (z1 - z0) * 0.10
    pz1 = z1 - (z1 - z0) * 0.10
    nchar = max(5, min(11, int(round((pz1 - pz0) / 0.24))))
    ch = (pz1 - pz0 - 0.18) / nchar
    for sy in (-1.0, 1.0):
        m.add(sw.GOLD, *g.box(-pw * 0.56, sy * r * 0.94, pz0 - 0.05, pw * 0.56, sy * r * 1.04, pz1 + 0.05),
              piece="couplet borders")
        m.add(sw.LACQUER_RED, *g.box(-pw * 0.46, sy * r * 0.98, pz0, pw * 0.46, sy * r * 1.06, pz1),
              piece="couplet frame")
        # Stylized gilded vertical calligraphy character strokes
        for k in range(nchar):
            cz = pz0 + 0.09 + ch * (k + 0.5)
            y_out = sy * r * 1.09
            y_in = sy * r * 1.04
            m.add(sw.GOLD, *g.box(-pw * 0.28, min(y_in, y_out), cz + ch * 0.14,
                                  pw * 0.28, max(y_in, y_out), cz + ch * 0.28), piece="calligraphy")
            m.add(sw.GOLD, *g.box(-pw * 0.08, min(y_in, y_out), cz - ch * 0.28,
                                  pw * 0.08, max(y_in, y_out), cz + ch * 0.28), piece="calligraphy")
            m.add(sw.GOLD, *g.box(-pw * 0.24, min(y_in, y_out), cz - ch * 0.28,
                                  pw * 0.24, max(y_in, y_out), cz - ch * 0.14), piece="calligraphy")
    # Moulded neck collar, tiered dougong-style cushion capital & carved granite abacus
    m.add(sw.GOLD, *g.torus((0.0, 0.0, z1), (0, 0, 1), r * 0.98, max(0.015, r * 0.08), n1=16, n2=6),
          piece="neck collar")
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, z1, z1 + cap_h * 0.62, r * 1.02, r * 1.32, n=8, phase=math.pi / 8),
          piece="capital")
    m.add(sw.GRANITE, *g.box(-r * 1.40, -r * 1.40, z1 + cap_h * 0.62, r * 1.40, r * 1.40, h), piece="abacus")


# =========================================================================== 46. Temple bell and drum stands
def _bell_drum_stands(m: ds._Mesh, v):
    h, span, diam = v["height"], v["span"], v["bell_diam"]
    # Left side (x = -span/2): carved red lacquer bell frame + hanging bronze temple bell
    bx = -span * 0.42
    fw = max(diam * 1.65, 1.0)
    # Foot trestles, uprights & carved arched top crossbeam with upturned dragon tips
    for sx in (-1.0, 1.0):
        px = bx + sx * fw * 0.46
        m.add(sw.BELIAN, *g.box(px - 0.08, -0.45, 0.0, px + 0.08, 0.45, 0.14), piece="bell feet")
        m.add(sw.LACQUER_RED, *g.cyl((px, 0.0, 0.14), (px, 0.0, h), 0.06, 0.055, n=10), piece="bell frame")
    m.add(sw.LACQUER_RED, *g.box(bx - fw * 0.66, -0.07, h - 0.14, bx + fw * 0.66, 0.07, h), piece="bell beam")
    m.add(sw.GOLD, *g.box(bx - fw * 0.52, -0.08, h - 0.26, bx + fw * 0.52, 0.08, h - 0.14), piece="frame valance")
    # Turned bronze temple bell hanging from dragon loop
    br = diam / 2.0
    bh = min(h * 0.56, diam * 1.35)
    bz0 = h - 0.26 - bh
    m.add(BRONZE, *g.cyl((bx, 0.0, bz0 + bh), (bx, 0.0, h - 0.12), br * 0.16, br * 0.12, n=8), piece="bell hanger")
    prof_bell = [(0.0, 0.0), (br * 1.05, 0.0), (br * 0.94, bh * 0.14), (br * 0.86, bh * 0.60),
                 (br * 0.72, bh * 0.84), (br * 0.42, bh * 0.96), (0.0, bh)]
    m.add(BRONZE, *g.lathe(prof_bell, n=20, cx=bx, cy=0.0, cz=bz0), piece="bronze bell")
    m.add(sw.GOLD, *g.torus((bx, 0.0, bz0 + bh * 0.42), (0.0, 0.0, 1.0), br * 0.90, 0.018, n1=16, n2=6),
          piece="bell bands")
    # Right side (x = +span/2): temple barrel drum on carved cradle stand
    dx = span * 0.42
    dr = diam * 0.62
    dlen = diam * 1.08
    dz = max(dr * 1.35, h * 0.42)
    # Crossed X-cradle timber stand
    for sy in (-1.0, 1.0):
        m.add(sw.BELIAN, *g.cyl((dx - dr * 0.85, sy * dlen * 0.34, 0.0), (dx + dr * 0.55, sy * dlen * 0.34, dz),
                                0.048, n=8), piece="drum stand")
        m.add(sw.BELIAN, *g.cyl((dx + dr * 0.85, sy * dlen * 0.34, 0.0), (dx - dr * 0.55, sy * dlen * 0.34, dz),
                                0.048, n=8), piece="drum stand")
    m.add(sw.BELIAN, *g.cyl((dx, -dlen * 0.36, dz * 0.36), (dx, dlen * 0.36, dz * 0.36), 0.045, n=8), piece="drum stand")
    # Horizontal barrel drum (axis along y) with red lacquered staves & taut cream drumheads
    ts = np.linspace(-0.5, 0.5, 11)
    rings = []
    angs = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
    for s in ts:
        rr = dr * (0.86 + 0.16 * math.cos(math.pi * s))
        rings.append(np.column_stack([dx + rr * np.cos(angs), np.full(len(angs), s * dlen), dz + rr * np.sin(angs)]))
    m.add(sw.LACQUER_RED, *g.loft(rings, closed=False), piece="drum shell")
    for sy in (-1.0, 1.0):
        m.add(DRUM_SKIN, *g.cyl((dx, sy * dlen * 0.49, dz), (dx, sy * (dlen * 0.50 + 0.025), dz),
                                dr * 0.83, dr * 0.82, n=18), piece="drum heads")
        m.add(sw.GOLD, *g.torus((dx, sy * dlen * 0.48, dz), (0.0, 1.0, 0.0), dr * 0.86, 0.018, n1=16, n2=6),
              piece="drum studs")


# =========================================================================== 47. Tile eave edge (end discs + drip tiles)
def _tile_eave_edge(m: ds._Mesh, v):
    w, d, pitch, pitch_sp = v["width"], v["depth"], v["pitch"], v["tile_sp"]
    hw = w / 2.0
    ang = math.radians(pitch)
    rise = d * math.tan(ang)
    # Structural eave fascia board & rafter tails (y from -d to 0)
    m.add(sw.BELIAN, *g.box(-hw, -d * 0.86, -0.14, hw, 0.0, 0.0), piece="eave fascia")
    ncols = max(4, min(32, int(round(w / max(0.12, pitch_sp)))))
    sp = w / ncols
    r_cov = min(0.065, sp * 0.32)
    # Sloped pan roof substrate
    prof = Polygon([(0.0, rise), (-d, 0.0), (-d, 0.06), (0.0, rise + 0.06)])
    g.add_poly_x(m, sw.GLAZED_GREEN, prof, -hw, hw, piece="pan tiles")
    # Barrel cover tiles ending in circular relief discs (wadang) + triangular drip tiles (dishui)
    y_back = -r_cov * math.sin(ang) - 0.01
    z_back = rise * max(0.1, (d + y_back) / max(d, 1e-4))
    for i in range(ncols):
        x = -hw + sp * (i + 0.5)
        m.add(sw.GLAZED_GREEN, *g.cyl((x, -d, 0.07), (x, y_back, z_back + 0.07), r_cov, r_cov, n=10), piece="barrel tiles")
        # Circular embossed wadang end-disc facing front (-y)
        m.add(sw.GLAZED_YELLOW, *g.cyl((x, -d - 0.03, 0.07), (x, -d + 0.01, 0.07),
                                       r_cov * 1.08, r_cov * 1.08, n=12), piece="wadang discs")
        # Triangular drip tile (dishui) between barrel rows
        if i < ncols - 1:
            xm = x + sp * 0.5
            drip = Polygon([(xm - sp * 0.34, 0.04), (xm + sp * 0.34, 0.04), (xm, -0.09)])
            g.add_poly_y(m, sw.GLAZED_YELLOW, drip, -d - 0.025, -d + 0.01, piece="drip tiles")
        # Exposed red rafter tail underneath every second row
        if i % 2 == 0:
            yr_back = -0.035 * math.sin(ang) - 0.01
            zr_back = rise * max(0.1, (d + yr_back) / max(d, 1e-4))
            m.add(sw.LACQUER_RED, *g.cyl((x, -d * 0.92, -0.09), (x, yr_back, zr_back - 0.09), 0.032, n=8),
                  piece="rafter tails")


# =========================================================================== 48. Ridge dragons with pearl (pair)
def _ridge_dragons(m: ds._Mesh, v):
    L, h, pearl_d = v["length"], v["height"], v["pearl_d"]
    hl = L / 2.0
    # Ridge saddle strip
    m.add(sw.GLAZED_GREEN, *g.box(-hl, -0.14, 0.0, hl, 0.14, 0.14), piece="ridge saddle")
    # Central flaming pearl
    pr = min(pearl_d / 2.0, h * 0.32)
    pz = 0.14 + h * 0.45
    m.add(sw.GLAZED_YELLOW, *g.cyl((0.0, 0.0, 0.14), (0.0, 0.0, pz - pr * 0.7), pr * 0.45, pr * 0.30, n=10),
          piece="pearl stem")
    ts_p = np.linspace(-math.pi / 2, math.pi / 2, 11)
    prof_p = [(0.0, -pr)] + [(pr * math.cos(a), pr * math.sin(a)) for a in ts_p] + [(0.0, pr)]
    m.add(sw.GOLD, *g.lathe(prof_p, n=16, cx=0.0, cy=0.0, cz=pz), piece="flaming pearl")
    # Two mirrored S-curved sinuous dragons flanking the pearl
    for sx in (-1.0, 1.0):
        ts = np.linspace(0.0, 1.0, 18)
        pts, rr = [], []
        for s in ts:
            # Tail at outer end (s=0), arching high in mid-body, head facing pearl (s=1)
            x = sx * (hl * 0.94 - (hl * 0.94 - pr * 1.8) * s)
            y = 0.08 * math.sin(2.0 * math.pi * s)
            z = 0.16 + h * (0.22 + 0.56 * math.sin(s * math.pi * 1.15) ** 2 + 0.18 * s)
            pts.append([x, y, z])
            rr.append(max(0.03, min(0.14, h * 0.10) * (0.45 + 0.85 * (s ** 0.5))))
        m.add(sw.GLAZED_YELLOW, *g.pipe(pts, rr, n=10), piece="dragon bodies")
        # Dorsal fin crest spikes along spine
        for k in range(2, len(pts) - 2, 2):
            p0 = np.array(pts[k])
            p1 = p0 + np.array([sx * 0.04, 0.0, h * 0.16])
            m.add(VERMILION, *g.cyl(p0, p1, rr[k] * 0.45, 0.012, n=6), piece="dorsal crests")
        # Sculpted dragon head + whiskers/horns facing pearl
        head = np.array(pts[-1])
        m.add(VERMILION, *g.cyl(head, head + (-sx * pr * 0.65, 0.0, -0.02), rr[-1] * 1.15, rr[-1] * 0.72, n=10),
              piece="dragon heads")
        for sy in (-1.0, 1.0):
            m.add(sw.GOLD, *g.cyl(head, head + (sx * pr * 0.45, sy * pr * 0.45, h * 0.22),
                                  0.022, 0.008, n=6), piece="dragon horns")


# =========================================================================== 49. Porcelain mosaic ridge band (jian nian)
def _jian_nian_band(m: ds._Mesh, v):
    w, h, d, mods = v["width"], v["height"], v["depth"], int(round(v["modules"]))
    hw = w / 2.0
    # Lower & upper moulded white plaster ridge rails (y <= 0)
    m.add(sw.LIME_WHITE, *g.box(-hw, -d, 0.0, hw, 0.0, h * 0.18), piece="lower rail")
    m.add(sw.LIME_WHITE, *g.box(-hw, -d, h * 0.82, hw, 0.0, h), piece="upper rail")
    # Recessed mosaic frieze backing
    m.add(CREAM_PLASTER, *g.box(-hw, -d * 0.55, h * 0.18, hw, 0.0, h * 0.82), piece="frieze backing")
    # Repeating cut-porcelain floral peony rosettes, green stems & blue cloud scrolls
    nm = max(2, mods)
    mw = w / nm
    zm = h * 0.50
    for i in range(nm):
        cx = -hw + mw * (i + 0.5)
        fr = min(mw * 0.28, h * 0.24)
        # Central colourful peony flower medallion (red outer + yellow pistil)
        m.add(VERMILION, *g.cyl((cx, -d * 0.55, zm), (cx, -d * 1.05, zm), fr, fr * 0.82, n=10), piece="peonies")
        m.add(sw.GLAZED_YELLOW, *g.cyl((cx, -d * 0.95, zm), (cx, -d * 1.14, zm), fr * 0.42, fr * 0.30, n=8),
              piece="flower centres")
        # Flanking porcelain green leaves & cobalt blue cloud curls
        for sx in (-1.0, 1.0):
            m.add(sw.GLAZED_GREEN, *g.cyl((cx + sx * fr * 0.9, -d * 0.72, zm - fr * 0.25),
                                          (cx + sx * mw * 0.42, -d * 0.72, zm + fr * 0.28), fr * 0.28, fr * 0.14, n=6),
                  piece="foliage")
            m.add(PORCELAIN_BLUE, *g.torus((cx + sx * mw * 0.34, -d * 0.78, zm - fr * 0.38),
                                           (0.0, 1.0, 0.0), fr * 0.36, max(0.012, fr * 0.16), n1=10, n2=6),
                  piece="cloud scrolls")


# =========================================================================== 50. Gable end plaster relief (xuanyu)
def _gable_plaster_relief(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    hw = w / 2.0
    # Gable chevron border following roof slope (y <= 0)
    outer = Polygon([(-hw, h * 0.18), (0.0, h), (hw, h * 0.18), (hw * 0.84, 0.0),
                     (0.0, h * 0.76), (-hw * 0.84, 0.0)])
    g.add_poly_y(m, sw.LIME_WHITE, orient(outer.buffer(0), 1.0), -d, 0.0, piece="gable border")
    # Hanging central medallion (xuanyu: auspicious fish / cloud pendant)
    mr = min(hw * 0.36, h * 0.28)
    mz = h * 0.50
    m.add(CREAM_PLASTER, *g.cyl((0.0, 0.0, mz), (0.0, -d * 0.95, mz), mr, mr * 0.90, n=16), piece="medallion")
    # Stylized carved red/gold cloud scroll wings flanking medallion
    wing_r = min(d * 0.45, max(0.018, mr * 0.20))
    for sx in (-1.0, 1.0):
        pts = [[sx * mr * 0.65, -d * 0.78, mz + mr * 0.30],
               [sx * hw * 0.56, -d * 0.85, mz + mr * 0.05],
               [sx * hw * 0.48, -d * 0.82, mz - mr * 0.45]]
        m.add(sw.GLAZED_GREEN, *g.pipe(pts, wing_r, n=8), piece="scroll wings")
    # Hanging stylized fish / bat tassel drop below medallion
    drop = Polygon([(-mr * 0.42, mz - mr * 0.6), (mr * 0.42, mz - mr * 0.6),
                    (mr * 0.25, h * 0.12), (mr * 0.52, 0.0), (0.0, h * 0.08), (-mr * 0.52, 0.0), (-mr * 0.25, h * 0.12)])
    g.add_poly_y(m, sw.TERRACOTTA, orient(drop.buffer(0), 1.0), -d * 0.92, -d * 0.10, piece="pendant drop")


# =========================================================================== 51. Granite bamboo-bar window
def _bamboo_bar_window(m: ds._Mesh, v):
    w, h, d, bars = v["width"], v["height"], v["depth"], int(round(v["bars"]))
    hw = w / 2.0
    fr = min(0.12, w * 0.14, h * 0.14)
    # Bevelled granite window frame surround
    outer = sbox(-hw - 0.03, -0.03, hw + 0.03, h + 0.03)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.GRANITE, outer.difference(inner), -0.03, d, piece="granite frame")
    # Vertical granite bars carved as jointed bamboo culms with raised node rings
    nb = max(3, bars)
    span = w - 2.0 * fr
    br = min(0.032, span / (nb * 3.0))
    ym = d * 0.48
    n_nodes = max(2, int(round((h - 2.0 * fr) / 0.24)))
    for i in range(nb):
        bx = -span / 2.0 + span * (i + 0.5) / nb
        m.add(ds.STONE, *g.cyl((bx, ym, fr - 0.01), (bx, ym, h - fr + 0.01), br, br, n=10), piece="bamboo bars")
        for k in range(1, n_nodes):
            nz = fr + (h - 2.0 * fr) * k / n_nodes
            m.add(sw.GRANITE, *g.torus((bx, ym, nz), (0.0, 0.0, 1.0), br * 1.06, br * 0.34, n1=10, n2=6),
                  piece="bamboo nodes")


# =========================================================================== 52. Ridge carp (leaping fish)
def _ridge_carp(m: ds._Mesh, v):
    L, h, pair = v["length"], v["height"], int(round(v["pair"]))

    def add_one(cx: float, sgn: float):
        # Sculpted curling wave base
        m.add(PORCELAIN_BLUE, *g.box(cx - L * 0.42, -L * 0.16, 0.0, cx + L * 0.42, L * 0.16, h * 0.20),
              piece="wave base")
        # Arched leaping carp body curving head-down to upturned split tail
        ts = np.linspace(0.0, 1.0, 14)
        pts, rr = [], []
        for s in ts:
            # Head near base at front, arching back and soaring tail up
            x = cx + sgn * L * (-0.32 + 0.64 * s - 0.14 * (s ** 2.2))
            z = h * (0.20 + 0.68 * (s ** 1.15) + 0.14 * math.sin(math.pi * s))
            pts.append([x, 0.0, z])
            rr.append(max(L * 0.035, L * 0.14 * math.sin(math.pi * (0.15 + 0.78 * s))))
        m.add(sw.GLAZED_GREEN, *g.pipe(pts, rr, n=10), piece="carp body")
        # Flared golden pectoral fins & dorsal ridge crest
        mid = np.array(pts[4])
        for sy in (-1.0, 1.0):
            m.add(sw.GOLD, *g.cyl(mid, mid + (sgn * L * 0.10, sy * L * 0.22, -h * 0.10), L * 0.06, L * 0.02, n=6),
                  piece="fins")
        # Split forked tail fins at tip
        tip = np.array(pts[-1])
        m.add(sw.GLAZED_YELLOW, *g.cyl(tip, tip + (sgn * L * 0.14, 0.0, h * 0.14), L * 0.055, L * 0.015, n=6),
              piece="tail fin")
        m.add(sw.GLAZED_YELLOW, *g.cyl(tip, tip + (-sgn * L * 0.12, 0.0, h * 0.10), L * 0.05, L * 0.015, n=6),
              piece="tail fin")

    if pair:
        add_one(-L * 0.62, -1.0)
        add_one(L * 0.62, 1.0)
    else:
        add_one(0.0, 1.0)


# =========================================================================== 53. Swallowtail ridge tip (split curl)
def _swallowtail_tip(m: ds._Mesh, v):
    L, h, double = v["length"], v["height"], int(round(v["double_layer"]))
    # Ridge base beam sweeping gently upward
    m.add(sw.LIME_WHITE, *g.box(-L * 0.5, -0.10, 0.0, 0.0, 0.10, h * 0.22), piece="ridge base")
    # Main upswept ridge curve forking into twin slender swallowtail prongs
    ts = np.linspace(0.0, 1.0, 14)
    spine_pts, spine_r = [], []
    for s in ts:
        x = -L * 0.45 + L * 0.55 * s
        z = h * (0.14 + 0.34 * (s ** 1.8))
        spine_pts.append([x, 0.0, z])
        spine_r.append(0.095 - 0.03 * s)
    m.add(sw.GLAZED_YELLOW, *g.pipe(spine_pts, spine_r, n=8), piece="ridge curve")
    # Split fork: upper & lower slender upturned prongs (classic Hokkien swallowtail)
    fork_origin = np.array(spine_pts[-1])
    for idx, (dz_mult, dy_off) in enumerate(((1.0, 0.055), (0.76, -0.055))):
        pts, rr = [], []
        for s in np.linspace(0.0, 1.0, 12):
            x = fork_origin[0] + L * 0.45 * s
            y = dy_off * (s ** 0.7)
            z = fork_origin[2] + (h - fork_origin[2]) * dz_mult * (s ** 1.35)
            pts.append([x, y, z])
            rr.append(max(0.015, 0.055 * (1.0 - 0.72 * s)))
        m.add(sw.GLAZED_YELLOW, *g.pipe(pts, rr, n=8), piece="swallowtail prongs")
    # Optional second lower layer curl
    if double:
        pts2, rr2 = [], []
        for s in np.linspace(0.0, 1.0, 10):
            pts2.append([fork_origin[0] + L * 0.34 * s, 0.0, fork_origin[2] * 0.78 + h * 0.28 * (s ** 1.4)])
            rr2.append(max(0.014, 0.042 * (1.0 - 0.65 * s)))
        m.add(sw.GLAZED_GREEN, *g.pipe(pts2, rr2, n=8), piece="lower curl")


# =========================================================================== 54. Temple triple doorway with high threshold
def _temple_triple_door(m: ds._Mesh, v):
    w, h, d, th = v["width"], v["height"], v["depth"], v["threshold"]
    hw = w / 2.0
    fr = 0.14
    board_h = min(0.50, h * 0.18)
    door_top = h - board_h - 0.08
    # Heavy granite outer jambs, lintel, inner mullions dividing 3 bays (centre wider)
    m.add(sw.GRANITE, *g.box(-hw, -0.03, 0.0, -hw + fr, d, h), piece="granite frame")
    m.add(sw.GRANITE, *g.box(hw - fr, -0.03, 0.0, hw, d, h), piece="granite frame")
    m.add(sw.GRANITE, *g.box(-hw, -0.03, h - 0.14, hw, d, h), piece="granite frame")
    m.add(sw.GRANITE, *g.box(-hw + fr, -0.03, door_top, hw - fr, d, door_top + 0.12), piece="granite lintel")
    # High raised granite threshold step across doorway
    m.add(sw.GRANITE, *g.box(-hw, -0.04, 0.0, hw, d + 0.03, th), piece="threshold")
    # Inner mullions separating central bay (44% width) and two side bays (28% each)
    mx = (w - 2.0 * fr) * 0.23
    for sx in (-1.0, 1.0):
        m.add(sw.GRANITE, *g.box(sx * mx - 0.065, -0.02, th, sx * mx + 0.065, d, door_top), piece="mullions")
    # Heavy red lacquer timber doors across all three bays with gilded boss stud grids & ring knockers
    bays = [(-hw + fr, -mx - 0.065), (-mx + 0.065, mx - 0.065), (mx + 0.065, hw - fr)]
    for xa, xb in bays:
        xm = 0.5 * (xa + xb)
        bw = xb - xa
        m.add(sw.LACQUER_RED, *g.box(xa + 0.01, d * 0.35, th, xb - 0.01, d * 0.58, door_top), piece="door leaves")
        # Centre meeting stile
        m.add(sw.BELIAN, *g.box(xm - 0.018, d * 0.32, th, xm + 0.018, d * 0.60, door_top), piece="stiles")
        # Grid of gilded door-stud bosses
        for row in range(4):
            sz = th + (door_top - th) * (0.20 + 0.20 * row)
            for col in (-0.32, -0.14, 0.14, 0.32):
                m.add(sw.GOLD, *g.cyl((xm + col * bw, d * 0.35, sz), (xm + col * bw, d * 0.28, sz),
                                      0.024, 0.016, n=8), piece="door studs")
        # Brass ring knockers on central door
        for sx in (-1.0, 1.0):
            m.add(sw.GOLD, *g.torus((xm + sx * bw * 0.18, d * 0.28, th + (door_top - th) * 0.45),
                                    (0.0, 1.0, 0.0), 0.06, 0.014, n1=12, n2=6), piece="ring knockers")
    # Gilded temple name plaque above central lintel
    m.add(sw.LACQUER_RED, *g.box(-mx * 1.1, -0.06, door_top + 0.14, mx * 1.1, d * 0.45, h - 0.16), piece="name board")
    m.add(sw.GOLD, *g.box(-mx * 0.92, -0.075, door_top + 0.20, mx * 0.92, -0.05, h - 0.22), piece="board border")


# =========================================================================== 55. Giant dragon joss sticks (pair)
def _giant_joss_sticks(m: ds._Mesh, v):
    h, diam, gap, turns = v["height"], v["diameter"], v["gap"], int(round(v["turns"]))
    r = diam / 2.0
    base_h = min(0.55, h * 0.14)
    for sx in (-1.0, 1.0):
        cx = sx * gap / 2.0
        # Granite & red-lacquer socket stand
        m.add(sw.GRANITE, *g.prism_n(cx, 0.0, 0.0, base_h * 0.6, r * 2.2, r * 1.9, n=8), piece="stands")
        m.add(sw.LACQUER_RED, *g.cyl((cx, 0.0, base_h * 0.6), (cx, 0.0, base_h), r * 1.45, r * 1.35, n=14),
              piece="sockets")
        # Tall incense pillar body + glowing tapered ash tip
        m.add(VERMILION, *g.cyl((cx, 0.0, base_h), (cx, 0.0, h * 0.92), r, r * 0.88, n=16), piece="joss pillars")
        m.add(sw.GOLD, *g.cyl((cx, 0.0, h * 0.92), (cx, 0.0, h), r * 0.86, r * 0.32, n=12), piece="incense tips")
        # Spiralling sculpted golden dragon coiling up the pillar
        npts = max(14, turns * 10)
        ts = np.linspace(0.0, 1.0, npts)
        pts = []
        rr = []
        for s in ts:
            ang = sx * 2.0 * math.pi * max(1, turns) * s
            rad = r * 1.12
            zz = base_h + 0.10 + (h * 0.78 - base_h) * s
            pts.append([cx + rad * math.cos(ang), rad * math.sin(ang), zz])
            rr.append(max(0.02, r * (0.28 + 0.14 * s)))
        m.add(sw.GOLD, *g.pipe(pts, rr, n=8), piece="coiling dragons")
        # Dragon head protruding near top
        top = np.array(pts[-1])
        m.add(sw.GLAZED_YELLOW, *g.cyl(top, top + (0.0, -r * 1.1, 0.04), r * 0.45, r * 0.28, n=8),
              piece="dragon heads")


# =========================================================================== 56. Guardian stone lions (pair)
def _guardian_lions(m: ds._Mesh, v):
    gap, h, plinth_h = v["gap"], v["height"], v["plinth_h"]
    plinth_h = min(plinth_h, h * 0.50)
    lion_h = h - plinth_h
    bw = max(0.38, lion_h * 0.58)
    bd = max(0.50, lion_h * 0.80)
    for idx, sx in enumerate((-1.0, 1.0)):
        cx = sx * (gap / 2.0 + bw * 0.5)
        # Stepped carved Sumeru granite pedestal with recessed panel & draped lotus cornice
        m.add(sw.GRANITE, *g.box(cx - bw * 0.66, -bd * 0.66, 0.0, cx + bw * 0.66, bd * 0.66, plinth_h * 0.28),
              piece="plinths")
        m.add(ds.STONE, *g.box(cx - bw * 0.52, -bd * 0.52, plinth_h * 0.28, cx + bw * 0.52, bd * 0.52, plinth_h * 0.82),
              piece="plinth waists")
        # Carved sunken gold-trimmed tablet panel on pedestal front
        m.add(sw.GOLD, *g.box(cx - bw * 0.36, -bd * 0.55, plinth_h * 0.38, cx + bw * 0.36, -bd * 0.48, plinth_h * 0.72),
              piece="plinth reliefs")
        m.add(sw.GRANITE, *g.box(cx - bw * 0.62, -bd * 0.62, plinth_h * 0.82, cx + bw * 0.62, bd * 0.62, plinth_h),
              piece="plinths")
        # Stylized seated guardian lion body (muscular haunches, upright chest, collar bell, forelegs, head, mane, tail)
        z0 = plinth_h
        m.add(ds.STONE, *g.cyl((cx, bd * 0.16, z0), (cx, bd * 0.04, z0 + lion_h * 0.48),
                               bw * 0.44, bw * 0.36, n=16), piece="lion bodies")
        m.add(ds.STONE, *g.cyl((cx, -bd * 0.04, z0 + lion_h * 0.32), (cx, -bd * 0.14, z0 + lion_h * 0.68),
                               bw * 0.40, bw * 0.32, n=16), piece="lion bodies")
        # Decorative gilded neck collar & hanging chest bell
        m.add(sw.GOLD, *g.torus((cx, -bd * 0.11, z0 + lion_h * 0.58), (0.0, -0.35, 0.94),
                                bw * 0.33, bw * 0.045, n1=16, n2=6), piece="collar bells")
        m.add(sw.GOLD, *g.prism_n(cx, -bd * 0.36, z0 + lion_h * 0.46, z0 + lion_h * 0.58,
                                  bw * 0.09, bw * 0.06, n=8), piece="collar bells")
        # Front legs & sculpted broad paws
        for lx in (-1.0, 1.0):
            px_l = cx + lx * bw * 0.24
            m.add(ds.STONE, *g.cyl((px_l, -bd * 0.26, z0 + bw * 0.06),
                                   (cx + lx * bw * 0.22, -bd * 0.16, z0 + lion_h * 0.52), bw * 0.135, bw * 0.115, n=10),
                  piece="lion legs")
            m.add(sw.GRANITE, *g.prism_n(px_l, -bd * 0.29, z0, z0 + bw * 0.12, bw * 0.16, bw * 0.12, n=8),
                  piece="lion paws")
        # Broad sculpted lion head + protruding snout + upper/lower jaws + upright ears + bulging eyes
        hz = z0 + lion_h * 0.78
        m.add(sw.GRANITE, *g.cyl((cx, -bd * 0.14, hz - lion_h * 0.14), (cx, -bd * 0.16, hz + lion_h * 0.16),
                                 bw * 0.34, bw * 0.29, n=16), piece="lion heads")
        m.add(ds.STONE, *g.box(cx - bw * 0.23, -bd * 0.45, hz - lion_h * 0.10,
                               cx + bw * 0.23, -bd * 0.16, hz + lion_h * 0.07), piece="snouts")
        # Upright rounded ears & golden bulging guardian eyes
        for lx in (-1.0, 1.0):
            m.add(sw.GRANITE, *g.prism_n(cx + lx * bw * 0.24, -bd * 0.12, hz + lion_h * 0.12, hz + lion_h * 0.25,
                                         bw * 0.09, bw * 0.04, n=6), piece="lion ears")
            m.add(sw.GOLD, *g.cyl((cx + lx * bw * 0.14, -bd * 0.38, hz + lion_h * 0.05),
                                  (cx + lx * bw * 0.14, -bd * 0.45, hz + lion_h * 0.05), bw * 0.055, bw * 0.04, n=8),
                  piece="lion eyes")
        # Layered spiral mane curls haloing head and shoulders
        for k in range(10):
            ang = math.pi * (0.08 + 0.84 * k / 9.0)
            mx = cx + bw * 0.36 * math.cos(ang)
            mz = hz + bw * 0.30 * math.sin(ang)
            m.add(sw.GRANITE, *g.cyl((mx, -bd * 0.00, mz), (mx, -bd * 0.20, mz), bw * 0.095, bw * 0.072, n=8),
                  piece="mane curls")
        # Sweeping lush S-curled plumed tail rising up back
        t_pts = [[cx, bd * 0.34, z0 + lion_h * 0.12], [cx, bd * 0.50, z0 + lion_h * 0.30],
                 [cx, bd * 0.44, z0 + lion_h * 0.50], [cx, bd * 0.26, z0 + lion_h * 0.64]]
        m.add(ds.STONE, *g.pipe(t_pts, [bw * 0.09, bw * 0.12, bw * 0.14, bw * 0.08], n=8), piece="tails")
        # Male lion (left) paw on pierced embroidered gilded ball; female lion (right) with sculpted playful cub
        if idx == 0:
            br = bw * 0.23
            ts = np.linspace(-math.pi / 2, math.pi / 2, 11)
            prof_b = [(0.0, -br)] + [(br * math.cos(a), br * math.sin(a)) for a in ts] + [(0.0, br)]
            m.add(sw.GOLD, *g.lathe(prof_b, n=14, cx=cx - bw * 0.18, cy=-bd * 0.34, cz=z0 + br), piece="brocade ball")
        else:
            cbx, cby = cx + bw * 0.18, -bd * 0.32
            m.add(sw.GRANITE, *g.cyl((cbx, cby, z0), (cbx, cby, z0 + lion_h * 0.24),
                                     bw * 0.16, bw * 0.13, n=10), piece="lion cub")
            m.add(ds.STONE, *g.cyl((cbx, cby - bw * 0.05, z0 + lion_h * 0.22),
                                   (cbx, cby - bw * 0.08, z0 + lion_h * 0.36), bw * 0.13, bw * 0.10, n=10),
                  piece="cub head")


# =========================================================================== 57. Upturned eave corner
def _upturned_eave_corner(m: ds._Mesh, v):
    span, lift, rafters = v["span"], v["lift"], int(round(v["rafters"]))
    # Corner column stub & bearing block
    col_h = 0.85
    m.add(sw.LACQUER_RED, *g.cyl((0.0, 0.0, 0.0), (0.0, 0.0, col_h), 0.14, 0.13, n=12), piece="corner column")
    m.add(sw.GOLD, *g.box(-0.22, -0.22, col_h, 0.22, 0.22, col_h + 0.18), piece="bracket cap")
    # Radiating fan rafters sweeping outward and upward toward corner (-x, -y)
    nr = max(5, rafters)
    z_base = col_h + 0.16
    for k in range(nr):
        ang = math.radians(180.0 + 90.0 * k / max(1, nr - 1))
        # Longest & highest at diagonal 225 deg
        diag_f = math.cos(ang - math.radians(225.0)) ** 2
        rlen = span * (0.68 + 0.32 * diag_f)
        tip_z = z_base + lift * (0.25 + 0.75 * diag_f)
        pts = [[0.0, 0.0, z_base],
               [rlen * 0.55 * math.cos(ang), rlen * 0.55 * math.sin(ang), z_base + (tip_z - z_base) * 0.28],
               [rlen * math.cos(ang), rlen * math.sin(ang), tip_z]]
        m.add(sw.LACQUER_RED, *g.pipe(pts, 0.036, n=8), piece="fan rafters")
    # Swept-up curved glazed-tile corner eave shell (lofted ribs across fan)
    rings = []
    for k in range(7):
        ang = math.radians(180.0 + 90.0 * k / 6.0)
        diag_f = math.cos(ang - math.radians(225.0)) ** 2
        rlen = span * (0.72 + 0.34 * diag_f)
        tip_z = z_base + 0.08 + lift * (0.25 + 0.75 * diag_f)
        top_p, bot_p = [], []
        for s in np.linspace(0.08, 1.0, 6):
            rr = rlen * s
            # Concave sweep down from ridge behind corner then turning up at tip
            zz = z_base + 0.45 * (1.0 - s) ** 1.4 + (tip_z - z_base) * (s ** 2.0)
            top_p.append([rr * math.cos(ang), rr * math.sin(ang), zz + 0.07])
            bot_p.append([rr * math.cos(ang), rr * math.sin(ang), zz])
        rings.append(np.array(top_p + list(reversed(bot_p)), float))
    m.add(sw.GLAZED_GREEN, *g.loft(rings, closed=False), piece="curved eave")
    # Diagonal hip ridge sweeping up to pointed upturned corner beam tip
    diag_ang = math.radians(225.0)
    h_pts = []
    h_r = []
    for s in np.linspace(0.0, 1.0, 10):
        rr = span * 1.18 * s
        zz = z_base + 0.52 * (1.0 - s) ** 1.3 + (lift + 0.25) * (s ** 2.1)
        h_pts.append([rr * math.cos(diag_ang), rr * math.sin(diag_ang), zz])
        h_r.append(0.075 * (1.0 - 0.55 * s))
    m.add(sw.GLAZED_YELLOW, *g.pipe(h_pts, h_r, n=8), piece="hip ridge")


DESIGNS = (
    ds.Design("cn_incense_urn", KIND, "Incense urn", "ground",
              "A three-legged bronze temple altar ding urn with loop handles, sand bed and bristling joss sticks.",
              (_P("width", "Urn width", 0.55, 0.22, 1.4, 0.05), _P("height", "Urn height", 0.65, 0.25, 1.5, 0.05),
               _P("sticks", "Joss sticks", 18, 0, 40, 2, "", 0))),
    ds.Design("cn_joss_paper_furnace", KIND, "Joss furnace", "ground",
              "An octagonal temple joss paper pagoda furnace with arched fire mouth, tiered curved eaves and spire.",
              (_P("width", "Base width", 1.2, 0.6, 2.2, 0.1), _P("height", "Total height", 2.8, 1.3, 5.0, 0.2),
               _P("tiers", "Eave tiers", 2, 1, 3, 1, "", 0))),
    ds.Design("cn_lotus_column_base", KIND, "Lotus base", "ground",
              "A carved granite temple column base with square footing, bulging drum and upturned lotus petals.",
              (_P("width", "Base width", 0.68, 0.4, 1.2, 0.04), _P("height", "Height", 0.45, 0.22, 0.9, 0.05),
               _P("petals", "Lotus petals", 14, 8, 24, 2, "", 0))),
    ds.Design("cn_gilded_beam_valance", KIND, "Beam valance", "facade",
              "A pierced gilded timber valance panel with scalloped cloud arches and red medallions hung under a beam.",
              (_P("width", "Width", 3.0, 1.0, 8.0, 0.2), _P("height", "Drop height", 0.55, 0.22, 1.0, 0.05),
               _P("depth", "Thickness", 0.10, 0.05, 0.20, 0.01), _P("bays", "Arch bays", 3, 2, 7, 1, "", 0))),
    ds.Design("cn_ridge_gourd_finial", KIND, "Ridge gourd", "ground",
              "A temple roof ridge-centre ornament on a lotus base, shaped as an auspicious double gourd or mini pagoda.",
              (_P("height", "Height", 1.1, 0.5, 2.0, 0.1), _P("diameter", "Base width", 0.46, 0.24, 0.85, 0.04),
               _P("style", "Style (0 gourd, 1 pagoda)", 0, 0, 1, 1, "", 0))),
    ds.Design("cn_caisson_ceiling", KIND, "Caisson dome", "ground",
              "A recessed spiral Chinese zao jing caisson ceiling dome of rotated octagonal bracket rings and crown boss.",
              (_P("width", "Width", 3.2, 1.5, 6.0, 0.2), _P("height", "Recess depth", 1.2, 0.5, 2.5, 0.1),
               _P("rings", "Spiral rings", 6, 3, 10, 1, "", 0))),
    ds.Design("cn_couplet_pillar", KIND, "Couplet pillar", "ground",
              "A chamfered octagonal granite temple pillar with lotus base, red-and-gold couplet panel and capital.",
              (_P("height", "Height", 3.8, 2.5, 5.5, 0.2), _P("width", "Shaft width", 0.42, 0.28, 0.65, 0.02),
               _P("base_h", "Base height", 0.48, 0.24, 0.8, 0.04))),
    ds.Design("cn_bell_drum_stands", KIND, "Bell & drum", "ground",
              "A paired temple ceremonial ensemble of a hanging bronze bell in a carved frame and a studded barrel drum.",
              (_P("height", "Bell frame height", 2.2, 1.2, 3.2, 0.1), _P("span", "Pair spacing", 2.8, 1.8, 5.0, 0.2),
               _P("bell_diam", "Bell diameter", 0.68, 0.38, 1.1, 0.04))),
    ds.Design("cn_tile_eave_edge", KIND, "Tile eave edge", "facade",
              "A Chinese roof eave row of glazed barrel tiles ending in circular wadang discs and triangular drip tiles.",
              (_P("width", "Width", 3.0, 0.8, 8.0, 0.2), _P("depth", "Overhang depth", 0.75, 0.3, 1.8, 0.05),
               _P("pitch", "Slope pitch", 24, 12, 38, 2, "°", 0), _P("tile_sp", "Tile spacing", 0.18, 0.12, 0.28, 0.02))),
    ds.Design("cn_ridge_dragons", KIND, "Ridge dragons", "ground",
              "A mirrored pair of sinuous S-curved glazed roof-ridge dragons facing a central gilded flaming pearl.",
              (_P("length", "Total length", 3.6, 1.6, 6.5, 0.2), _P("height", "Dragon height", 0.95, 0.4, 2.0, 0.05),
               _P("pearl_d", "Pearl diameter", 0.36, 0.2, 0.75, 0.04))),
    ds.Design("cn_jian_nian_band", KIND, "Mosaic ridge", "facade",
              "A raised jian nian porcelain mosaic ridge frieze band adorned with cut-porcelain peonies and cloud curls.",
              (_P("width", "Width", 3.0, 1.0, 8.0, 0.2), _P("height", "Band height", 0.55, 0.22, 1.0, 0.05),
               _P("depth", "Relief depth", 0.14, 0.08, 0.26, 0.02), _P("modules", "Floral modules", 4, 2, 10, 1, "", 0))),
    ds.Design("cn_gable_plaster_relief", KIND, "Gable relief", "facade",
              "A xuanyu gable-end plaster relief medallion with curved chevron border, cloud scrolls and pendant drop.",
              (_P("width", "Width", 1.6, 0.8, 3.0, 0.1), _P("height", "Height", 1.2, 0.6, 2.4, 0.1),
               _P("depth", "Relief depth", 0.10, 0.04, 0.20, 0.01))),
    ds.Design("cn_bamboo_bar_window", KIND, "Bamboo bar window", "wall",
              "A granite Chinese temple window set with vertical stone bars carved as jointed bamboo stalks.",
              (_P("width", "Width", 1.1, 0.6, 1.8, 0.1), _P("height", "Height", 1.1, 0.6, 1.8, 0.1),
               _P("depth", "Push in", 0.25, 0.14, 0.45, 0.02), _P("bars", "Bamboo bars", 5, 3, 11, 1, "", 0))),
    ds.Design("cn_ridge_carp", KIND, "Ridge carp", "ground",
              "A glazed leaping carp ridge ornament arching tail-up on a sculpted wave base with golden fins.",
              (_P("length", "Carp length", 0.95, 0.4, 1.6, 0.05), _P("height", "Arch height", 0.85, 0.35, 1.5, 0.05),
               _P("pair", "Mirrored pair (0/1)", 1, 0, 1, 1, "", 0))),
    ds.Design("cn_swallowtail_tip", KIND, "Hokkien ridge tip", "ground",
              "An upswept split Hokkien swallowtail main-ridge end forking into two slender upturned curling prongs.",
              (_P("length", "Length", 1.8, 0.8, 3.2, 0.1), _P("height", "Rise height", 1.1, 0.4, 2.0, 0.1),
               _P("double_layer", "Double layer (0/1)", 1, 0, 1, 1, "", 0))),
    ds.Design("cn_temple_triple_door", KIND, "Temple triple door", "wall",
              "A granite-framed temple triple doorway with high raised threshold, red studded doors and gilded name board.",
              (_P("width", "Width", 3.8, 2.6, 4.5, 0.1), _P("height", "Height", 3.0, 2.2, 4.2, 0.1),
               _P("depth", "Push in", 0.35, 0.2, 0.6, 0.05), _P("threshold", "Threshold height", 0.25, 0.1, 0.45, 0.05))),
    ds.Design("cn_giant_joss_sticks", KIND, "Dragon joss sticks", "ground",
              "A towering pair of courtyard dragon joss incense pillars wrapped with spiralling sculpted golden dragons.",
              (_P("height", "Height", 3.6, 1.5, 7.5, 0.2), _P("diameter", "Pillar diameter", 0.26, 0.15, 0.48, 0.02),
               _P("gap", "Pair spacing", 1.6, 0.7, 3.5, 0.1), _P("turns", "Dragon coils", 3, 1, 5, 1, "", 0))),
    ds.Design("cn_guardian_lions", KIND, "Guardian lions", "ground",
              "A pair of seated granite Chinese guardian lions on carved plinths with brocade ball and lion cub.",
              (_P("gap", "Entrance gap", 2.0, 1.0, 4.0, 0.2), _P("height", "Total height", 1.8, 0.8, 3.2, 0.1),
               _P("plinth_h", "Plinth height", 0.72, 0.25, 1.3, 0.05))),
    ds.Design("cn_upturned_eave_corner", KIND, "Eave corner", "ground",
              "A swept-up Chinese hip-roof corner assembly with radiating fan rafters, curved glazed tiles and hip ridge.",
              (_P("span", "Corner reach", 1.8, 1.0, 3.5, 0.1), _P("lift", "Upturn lift", 0.55, 0.2, 1.2, 0.05),
               _P("rafters", "Fan rafters", 9, 5, 15, 2, "", 0))),
)

BUILDERS = {
    "cn_incense_urn": _incense_urn,
    "cn_joss_paper_furnace": _joss_paper_furnace,
    "cn_lotus_column_base": _lotus_column_base,
    "cn_gilded_beam_valance": _gilded_beam_valance,
    "cn_ridge_gourd_finial": _ridge_gourd_finial,
    "cn_caisson_ceiling": _caisson_ceiling,
    "cn_couplet_pillar": _couplet_pillar,
    "cn_bell_drum_stands": _bell_drum_stands,
    "cn_tile_eave_edge": _tile_eave_edge,
    "cn_ridge_dragons": _ridge_dragons,
    "cn_jian_nian_band": _jian_nian_band,
    "cn_gable_plaster_relief": _gable_plaster_relief,
    "cn_bamboo_bar_window": _bamboo_bar_window,
    "cn_ridge_carp": _ridge_carp,
    "cn_swallowtail_tip": _swallowtail_tip,
    "cn_temple_triple_door": _temple_triple_door,
    "cn_giant_joss_sticks": _giant_joss_sticks,
    "cn_guardian_lions": _guardian_lions,
    "cn_upturned_eave_corner": _upturned_eave_corner,
}

sw.register(
    DESIGNS,
    BUILDERS,
    doorlike=("cn_temple_triple_door",),
    on_ridge=("cn_ridge_gourd_finial", "cn_ridge_dragons", "cn_ridge_carp", "cn_swallowtail_tip"),
    words=WORDS,
)
