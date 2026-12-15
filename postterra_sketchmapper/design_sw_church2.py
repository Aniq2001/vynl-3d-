"""Church pieces, part 2 (design_sarawak.py): sanctuary lamp, columbarium niche wall, altar candlesticks, high altar,
baptismal font, church chandelier, carved reredos, chancel arch, church bell, church pews, communion rail, drum pulpit,
stained-glass panel, eagle lectern, organ gallery, pipe organ, polygonal apse, Gothic ribbed vault, tracery window,
and pointed nave arcade.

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
EMERALD_GLASS = (36, 122, 74)
WAX = (248, 244, 228)
FLAME = (255, 196, 54)
WATER_BLUE = (132, 184, 212)
MARBLE = (238, 234, 224)
TIN_PIPE = (198, 204, 210)


def _clean(geom, tol: float = 4e-4):
    if geom is None or geom.is_empty:
        return geom
    return shapely.make_valid(geom.simplify(tol, preserve_topology=True)).buffer(0)


def _pointed_outline(w: float, h: float) -> np.ndarray:
    return g.arch_outline(w, h, kind="pointed", n=22)


# =========================================================================== #14: Sanctuary lamp (ground)
def _ch_sanctuary_lamp(m: ds._Mesh, v):
    D, chain, drop = v["diameter"], v["chain"], v["drop"]
    r = D * 0.5
    # Pendant acorn finial at bottom (z >= 0)
    z_bowl = max(0.08, r * 0.65)
    fin_prof = [(0.0, 0.0), (r * 0.14, z_bowl * 0.35), (r * 0.22, z_bowl * 0.72), (r * 0.10, z_bowl), (0.0, z_bowl)]
    m.add(sw.GOLD, *g.lathe(fin_prof, n=16), piece="pendant finial")
    # Pierced turned brass bowl
    bh = max(0.14, D * 0.45)
    bowl_prof = [
        (0.0, z_bowl), (r * 0.55, z_bowl + bh * 0.18), (r * 0.92, z_bowl + bh * 0.55),
        (r * 1.04, z_bowl + bh * 0.88), (r * 0.96, z_bowl + bh), (r * 0.76, z_bowl + bh),
        (r * 0.72, z_bowl + bh * 0.32), (0.0, z_bowl + bh * 0.25),
    ]
    m.add(ds.BRASS, *g.lathe(bowl_prof, n=22), piece="brass bowl")
    # Glowing crimson glass sanctuary vessel inside
    m.add(RUBY_GLASS, *g.cyl((0.0, 0.0, z_bowl + bh * 0.35), (0.0, 0.0, z_bowl + bh * 1.38),
                             r * 0.48, r * 0.60, n=16), piece="red glass")
    m.add(FLAME, *g.cyl((0.0, 0.0, z_bowl + bh * 1.05), (0.0, 0.0, z_bowl + bh * 1.48),
                        r * 0.16, 0.004, n=10), piece="lamp flame")
    # Three suspension chains up to crown canopy
    z_crown = z_bowl + bh + drop
    for k in range(3):
        ang = k * 2.0 * math.pi / 3.0
        p0 = (r * 0.95 * math.cos(ang), r * 0.95 * math.sin(ang), z_bowl + bh * 0.95)
        p1 = (r * 0.28 * math.cos(ang), r * 0.28 * math.sin(ang), z_crown)
        m.add(sw.GOLD, *g.cyl(p0, p1, max(0.008, D * 0.025), n=6), piece="side chains")
    # Crown & main vertical suspension chain to ceiling rose
    m.add(ds.BRASS, *g.cyl((0.0, 0.0, z_crown), (0.0, 0.0, z_crown + 0.07), r * 0.34, r * 0.16, n=14), piece="crown")
    z_top = z_crown + 0.07 + chain
    m.add(sw.GOLD, *g.cyl((0.0, 0.0, z_crown + 0.07), (0.0, 0.0, z_top), max(0.010, D * 0.032), n=8),
          piece="suspension chain")
    m.add(ds.BRASS, *g.cyl((0.0, 0.0, z_top - 0.05), (0.0, 0.0, z_top + 0.02), r * 0.14, r * 0.42, n=16),
          piece="ceiling rose")


# =========================================================================== #15: Columbarium niche wall (facade)
def _ch_columbarium(m: ds._Mesh, v):
    w, h, d, cols, rows = v["width"], v["height"], v["depth"], int(round(v["cols"])), int(round(v["rows"]))
    hw = w * 0.5
    pl_h = min(0.28, h * 0.12)
    corn_h = min(0.20, h * 0.10)
    # Granite base plinth & projecting top cornice (all y <= 0)
    m.add(sw.GRANITE, *g.box(-hw - 0.04, -d - 0.04, 0.0, hw + 0.04, 0.0, pl_h), piece="base plinth")
    m.add(sw.GRANITE, *g.box(-hw - 0.06, -d - 0.06, h - corn_h, hw + 0.06, 0.0, h), piece="cornice")
    # Backing wall slab
    m.add(ds.STONE, *g.box(-hw, -0.08, pl_h, hw, 0.0, h - corn_h), piece="backing wall")
    # Vertical piers & horizontal shelves creating recessed niche cells
    cell_w = w / cols
    cell_h = (h - pl_h - corn_h) / rows
    bar = max(0.032, min(0.06, min(cell_w, cell_h) * 0.14))
    for i in range(cols + 1):
        x = -hw + i * cell_w
        m.add(ds.STONE, *g.box(x - bar * 0.5, -d, pl_h, x + bar * 0.5, -0.06, h - corn_h), piece="niche piers")
    for j in range(rows + 1):
        z = pl_h + j * cell_h
        m.add(ds.STONE, *g.box(-hw, -d, z - bar * 0.5, hw, -0.06, z + bar * 0.5), piece="niche shelves")
    # Marble face plaques & brass nameplates recessed inside each niche
    for i in range(cols):
        cx = -hw + (i + 0.5) * cell_w
        for j in range(rows):
            cz = pl_h + (j + 0.5) * cell_h
            pw = cell_w - bar - 0.02
            ph = cell_h - bar - 0.02
            if pw > 0.04 and ph > 0.04:
                m.add(MARBLE, *g.box(cx - pw * 0.5, -d * 0.68, cz - ph * 0.5,
                                     cx + pw * 0.5, -0.08, cz + ph * 0.5), piece="niche plaques")
                m.add(ds.BRASS, *g.box(cx - pw * 0.30, -d * 0.74, cz - ph * 0.14,
                                       cx + pw * 0.30, -d * 0.66, cz + ph * 0.18), piece="name plates")
    # Central stone cross crest on cornice
    cr_h = min(0.55, h * 0.22)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.04, cr_h * 0.16), style="latin"), 0.0, h))
    g.add_poly_y(m, sw.GOLD, cr, -d * 0.62, -d * 0.38, piece="crest cross")


# =========================================================================== #16: Altar candlesticks & cross (ground)
def _ch_candlesticks(m: ds._Mesh, v):
    w, h, count = v["width"], v["height"], int(round(v["count"]))
    if count % 2 == 1:
        count += 1
    hw = w * 0.5
    # Central altar cross on stepped octagonal brass base
    cr_base_h = h * 0.24
    cr_r = max(0.07, h * 0.16)
    m.add(ds.BRASS, *g.prism_n(0.0, 0.0, 0.0, cr_base_h * 0.45, cr_r, cr_r * 0.80, n=6), piece="cross base")
    m.add(ds.BRASS, *g.cyl((0.0, 0.0, cr_base_h * 0.45), (0.0, 0.0, cr_base_h), cr_r * 0.32, cr_r * 0.22, n=12),
          piece="cross base")
    cr_h = h * 1.12
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.032, cr_h * 0.11), style="latin"), 0.0, cr_base_h))
    g.add_poly_y(m, sw.GOLD, cr, -0.02, 0.02, piece="altar cross")
    # Flanking lathe-turned brass candlesticks
    half_n = count // 2
    stem_h = h * 0.68
    r_foot = min(hw / max(2.2, count * 1.3), max(0.055, h * 0.13))
    prof = [
        (0.0, 0.0), (r_foot, 0.0), (r_foot * 0.85, stem_h * 0.14), (r_foot * 0.32, stem_h * 0.26),
        (r_foot * 0.24, stem_h * 0.45), (r_foot * 0.46, stem_h * 0.55), (r_foot * 0.22, stem_h * 0.66),
        (r_foot * 0.26, stem_h * 0.88), (r_foot * 0.82, stem_h * 0.94), (r_foot * 0.82, stem_h), (0.0, stem_h),
    ]
    for sx in (-1.0, 1.0):
        for k in range(half_n):
            frac = (k + 1) / (half_n + 0.35)
            cx = sx * (hw * (0.28 + 0.72 * frac))
            m.add(ds.BRASS, *g.lathe(prof, n=16, cx=cx, cy=0.0, cz=0.0), piece="candlesticks")
            cr_c = max(0.016, r_foot * 0.30)
            m.add(WAX, *g.cyl((cx, 0.0, stem_h), (cx, 0.0, h * 1.05), cr_c, n=10), piece="candles")
            m.add(FLAME, *g.cyl((cx, 0.0, h * 1.05), (cx, 0.0, h * 1.16), cr_c * 0.65, 0.002, n=8), piece="flames")


# =========================================================================== #17: High altar with steps (ground)
def _ch_altar_steps(m: ds._Mesh, v):
    w, d, steps, panels = v["width"], v["depth"], int(round(v["steps"])), int(round(v["panels"]))
    hw, hd = w * 0.5, d * 0.5
    z0 = 0.0
    sh = 0.15
    if steps > 0:
        for i in range(steps):
            rem = steps - i
            sw_x = hw + 0.32 * rem + 0.25
            sd_f = hd + 0.36 * rem + 0.35
            sd_b = hd + 0.22 * rem + 0.12
            m.add(sw.GRANITE, *g.box(-sw_x, -sd_f, z0, sw_x, sd_b, z0 + sh), piece="predella steps")
            # ceremonial crimson sanctuary carpet runner climbing central steps
            m.add(CRIMSON, *g.box(-hw * 0.72, -sd_f - 0.01, z0 + 0.01, hw * 0.72, sd_b - 0.05, z0 + sh + 0.012),
                  piece="frontal cloth")
            z0 += sh
    altar_h = 1.00
    # Carved stone altar body with moulded base plinth
    m.add(sw.GRANITE, *g.box(-hw * 0.98, -hd * 0.94, z0, hw * 0.98, hd * 0.94, z0 + 0.10), piece="predella steps")
    m.add(ds.STONE, *g.box(-hw * 0.94, -hd * 0.88, z0 + 0.10, hw * 0.94, hd * 0.88, z0 + altar_h - 0.09), piece="altar body")
    # Front crimson frontal & arcaded Gothic panel piers with pointed blind arches
    m.add(CRIMSON, *g.box(-hw * 0.88, -hd * 0.91, z0 + 0.10, hw * 0.88, -hd * 0.86, z0 + altar_h - 0.14),
          piece="frontal cloth")
    pw = (w * 0.88) / max(1, panels)
    for i in range(panels + 1):
        px = -hw * 0.88 + i * pw
        m.add(MARBLE, *g.cyl((px, -hd * 0.91, z0 + 0.10), (px, -hd * 0.91, z0 + altar_h - 0.12), 0.028, n=8),
              piece="front arcading")
    for i in range(panels):
        cx = -hw * 0.88 + (i + 0.5) * pw
        rect = sbox(cx - pw * 0.48, z0 + altar_h - 0.36, cx + pw * 0.48, z0 + altar_h - 0.12)
        arch = affinity.translate(g.arch_poly(pw * 0.84, 0.22, kind="pointed", n=10), cx, z0 + altar_h - 0.36)
        g.add_poly_y(m, MARBLE, _clean(rect.difference(arch)), -hd * 0.94, -hd * 0.88, piece="front arcading")
    # Central gold cross on frontal
    cr = _clean(affinity.translate(g.cross_poly(0.42, 0.045, style="latin"), 0.0, z0 + 0.24))
    g.add_poly_y(m, sw.GOLD, cr, -hd * 0.96, -hd * 0.90, piece="frontal cross")
    # Overhanging marble mensa top slab & white linen cloth
    m.add(MARBLE, *g.box(-hw, -hd, z0 + altar_h - 0.09, hw, hd, z0 + altar_h), piece="mensa slab")
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.03, -hd - 0.02, z0 + altar_h - 0.01, hw + 0.03, hd + 0.01, z0 + altar_h + 0.02),
          piece="altar cloth")
    # Rear gradine candle shelf with central brass altar cross & 4 lit candlesticks
    z_gr = z0 + altar_h + 0.20
    m.add(ds.STONE, *g.box(-hw * 0.92, hd * 0.35, z0 + altar_h + 0.02, hw * 0.92, hd * 0.92, z_gr),
          piece="gradine shelf")
    m.add(ds.BRASS, *g.prism_n(0.0, hd * 0.62, z_gr, z_gr + 0.14, 0.12, 0.05, n=6), piece="candlesticks")
    cr_top = _clean(affinity.translate(g.cross_poly(0.62, 0.055, style="latin"), 0.0, z_gr + 0.12))
    g.add_poly_y(m, sw.GOLD, cr_top, hd * 0.60, hd * 0.64, piece="frontal cross")
    for fx in (-0.72, -0.38, 0.38, 0.72):
        cx = fx * hw
        m.add(ds.BRASS, *g.cyl((cx, hd * 0.62, z_gr), (cx, hd * 0.62, z_gr + 0.28), 0.048, 0.022, n=10),
              piece="candlesticks")
        m.add(WAX, *g.cyl((cx, hd * 0.62, z_gr + 0.28), (cx, hd * 0.62, z_gr + 0.48), 0.022, n=8), piece="candles")
        m.add(FLAME, *g.cyl((cx, hd * 0.62, z_gr + 0.48), (cx, hd * 0.62, z_gr + 0.55), 0.014, 0.002, n=6),
              piece="flames")


# =========================================================================== #18: Baptismal font with cover (ground)
def _ch_baptismal_font(m: ds._Mesh, v):
    D, h, cov = v["diameter"], v["height"], v["cover"]
    r = D * 0.5
    # Two-step octagonal granite base
    s1 = min(0.14, h * 0.13)
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, s1, r * 1.48, r * 1.45, n=8), piece="stepped base")
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, s1, s1 * 2.0, r * 1.15, r * 1.10, n=8), piece="stepped base")
    z_base = s1 * 2.0
    bowl_h = max(0.28, h * 0.34)
    z_bowl = h - bowl_h
    # Clustered octagonal stone stem with base & neck collars
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, z_base, z_bowl + 0.04, r * 0.52, r * 0.46, n=8), piece="stem")
    m.add(MARBLE, *g.prism_n(0.0, 0.0, z_bowl - 0.08, z_bowl + 0.04, r * 0.55, r * 0.88, n=8), piece="bowl moulding")
    # Deep octagonal bowl + rim lip
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, z_bowl + 0.04, h - 0.05, r * 0.96, r * 1.02, n=8), piece="font bowl")
    m.add(MARBLE, *g.prism_n(0.0, 0.0, h - 0.05, h, r * 1.06, r * 1.04, n=8), piece="rim coping")
    # Quatrefoil / rosette carved medallions on all 8 octagonal faces
    for k in range(8):
        ang = (k + 0.5) * math.pi / 4.0
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = (r * 0.86 * ca, r * 0.86 * sa, z_bowl + bowl_h * 0.50)
        p1 = (r * 1.00 * ca, r * 1.00 * sa, z_bowl + bowl_h * 0.50)
        m.add(sw.GRANITE, *g.cyl(p0, p1, r * 0.24, n=8), piece="panel reliefs")
    # Baptismal water inside rim
    m.add(WATER_BLUE, *g.prism_n(0.0, 0.0, h - 0.02, h + 0.005, r * 0.78, r * 0.78, n=8), piece="font water")
    # Optional tall spired timber font cover
    if cov > 0.05:
        m.add(sw.BELIAN, *g.prism_n(0.0, 0.0, h, h + 0.07, r * 1.02, r * 0.96, n=8), piece="cover base")
        m.add(ds.WOOD_DARK, *g.prism_n(0.0, 0.0, h + 0.07, h + cov * 0.88, r * 0.86, 0.03, n=8), piece="spired cover")
        for k in range(8):
            ang = k * math.pi / 4.0
            p0 = (r * 0.86 * math.cos(ang), r * 0.86 * math.sin(ang), h + 0.07)
            p1 = (0.03 * math.cos(ang), 0.03 * math.sin(ang), h + cov * 0.88)
            m.add(sw.GOLD, *g.cyl(p0, p1, max(0.012, r * 0.04), n=6), piece="cover ribs")
        cr_h = max(0.16, min(0.35, cov * 0.18))
        cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.02, cr_h * 0.15), style="latin"),
                                       0.0, h + cov * 0.86))
        g.add_poly_y(m, sw.GOLD, cr, -0.018, 0.018, piece="cover cross")


# =========================================================================== #19: Church chandelier (ground)
def _ch_chandelier(m: ds._Mesh, v):
    D, tiers, arms, chain = v["diameter"], int(round(v["tiers"])), int(round(v["arms"])), v["chain"]
    R = D * 0.5
    body_h = max(0.55, 0.34 * tiers + 0.25)
    # Turned central brass baluster stem with lower pendant orb (z >= 0)
    orb_r = max(0.07, R * 0.18)
    stem_prof = [
        (0.0, 0.0), (orb_r * 0.35, orb_r * 0.25), (orb_r, orb_r * 0.95), (orb_r * 0.88, orb_r * 1.55),
        (orb_r * 0.34, orb_r * 1.95), (orb_r * 0.62, body_h * 0.50), (orb_r * 0.28, body_h * 0.72),
        (orb_r * 0.52, body_h * 0.90), (orb_r * 0.24, body_h), (0.0, body_h),
    ]
    m.add(ds.BRASS, *g.lathe(stem_prof, n=18), piece="central stem")
    # Suspension chain & ceiling canopy
    z_top = body_h + chain
    m.add(sw.GOLD, *g.cyl((0.0, 0.0, body_h), (0.0, 0.0, z_top), max(0.016, R * 0.032), n=8), piece="chain")
    m.add(ds.BRASS, *g.cyl((0.0, 0.0, z_top - 0.07), (0.0, 0.0, z_top), orb_r * 0.45, orb_r * 1.15, n=14),
          piece="ceiling canopy")
    # Concentric tiers of S-curved brass arms, drip pans & candles
    for t in range(tiers):
        frac = t / max(1, tiers - 1) if tiers > 1 else 0.0
        rt = R * (1.0 - 0.34 * frac)
        zt = orb_r * 1.8 + (body_h - orb_r * 2.1) * (0.12 + 0.68 * frac)
        nt = max(4, arms - 2 * t)
        # Hub collar ring for tier
        m.add(sw.GOLD, *g.torus((0.0, 0.0, zt), (0, 0, 1), orb_r * 0.68, orb_r * 0.16, n1=16, n2=6),
              piece="tier collars")
        for k in range(nt):
            ang = 2.0 * math.pi * (k + 0.5 * t) / nt
            ca, sa = math.cos(ang), math.sin(ang)
            pts = [
                (orb_r * 0.55 * ca, orb_r * 0.55 * sa, zt),
                (rt * 0.42 * ca, rt * 0.42 * sa, zt - 0.14 * R),
                (rt * 0.78 * ca, rt * 0.78 * sa, zt - 0.06 * R),
                (rt * ca, rt * sa, zt + 0.06 * R),
            ]
            m.add(ds.BRASS, *g.pipe(pts, max(0.012, R * 0.024), n=6), piece="scroll arms")
            ex, ey, ez = pts[-1]
            m.add(sw.GOLD, *g.cyl((ex, ey, ez - 0.015), (ex, ey, ez + 0.025),
                                  max(0.042, R * 0.08), max(0.055, R * 0.10), n=10), piece="drip pans")
            m.add(WAX, *g.cyl((ex, ey, ez + 0.025), (ex, ey, ez + 0.14), max(0.016, R * 0.028), n=8), piece="candles")
            m.add(FLAME, *g.cyl((ex, ey, ez + 0.14), (ex, ey, ez + 0.20), max(0.012, R * 0.022), 0.002, n=6),
                  piece="bulbs")


# =========================================================================== #20: Carved reredos (facade)
def _ch_reredos(m: ds._Mesh, v):
    w, h, niches, d = v["width"], v["height"], int(round(v["niches"])), v["depth"]
    if niches % 2 == 0:
        niches += 1
    hw = w * 0.5
    dado_h = min(1.05, h * 0.25)
    corn_h = min(0.32, h * 0.10)
    # Moulded stone & oak dado base (all y <= 0)
    m.add(sw.BELIAN, *g.box(-hw, -d * 0.75, 0.0, hw, 0.0, dado_h), piece="dado base")
    m.add(ds.STONE, *g.box(-hw - 0.04, -d * 0.85, dado_h - 0.06, hw + 0.04, 0.0, dado_h + 0.04), piece="dado rail")
    # Solid carved back panel
    m.add(ds.STONE, *g.box(-hw, -d * 0.22, dado_h, hw, 0.0, h - corn_h), piece="reredos backing")
    # Pointed niche bays separated by pinnacled buttresses
    bay_w = w / niches
    mid = niches // 2
    for i in range(niches):
        cx = -hw + (i + 0.5) * bay_w
        is_c = (i == mid)
        nh = (h - dado_h - corn_h) * (0.96 if is_c else 0.78)
        bw = bay_w * 0.80
        rect = sbox(cx - bay_w * 0.5, dado_h, cx + bay_w * 0.5, h - corn_h)
        arch = affinity.translate(g.arch_poly(bw, nh, kind="pointed", n=14), cx, dado_h + 0.08)
        g.add_poly_y(m, sw.BELIAN, _clean(rect.difference(arch)), -d * 0.80, -d * 0.18, piece="niche tracery")
        if is_c:
            # Tall central gilded cross panel & raised gable canopy
            cr_h = min(nh * 0.65, bw * 1.4)
            cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.035, cr_h * 0.13), style="latin"),
                                           cx, dado_h + nh * 0.20))
            g.add_poly_y(m, sw.GOLD, cr, -d * 0.36, -d * 0.20, piece="central cross")
            gab = Polygon([(cx - bay_w * 0.62, h - corn_h), (cx + bay_w * 0.62, h - corn_h),
                           (cx, h + min(0.85, h * 0.20))])
            g.add_poly_y(m, sw.BELIAN, gab, -d, 0.0, piece="central gable")
        else:
            # Empty carved statue corbel
            pr = min(bw * 0.22, d * 0.32)
            m.add(MARBLE, *g.prism_n(cx, -d * 0.48, dado_h + 0.08, dado_h + 0.26, pr * 0.7, pr, n=6),
                  piece="niche corbels")
    # Thin pinnacled buttresses between bays
    pin_r = min(0.065, bay_w * 0.12, d * 0.38)
    for i in range(niches + 1):
        px = -hw + i * bay_w
        m.add(ds.STONE, *g.box(px - pin_r, -d, dado_h, px + pin_r, 0.0, h - corn_h * 0.5), piece="buttresses")
        m.add(sw.GOLD, *g.prism_n(px, -d * 0.52, h - corn_h * 0.5, h + 0.36, pin_r * 1.05, 0.01, n=4),
              piece="pinnacles")
    # Crested top cornice
    m.add(sw.BELIAN, *g.box(-hw - 0.06, -d - 0.04, h - corn_h, hw + 0.06, 0.0, h), piece="cornice")


# =========================================================================== #21: Chancel arch (wall, doorlike)
def _ch_chancel_arch(m: ds._Mesh, v):
    w, h, d, orders = v["width"], v["height"], v["depth"], int(round(v["orders"]))
    outer = g.arch_poly(w, h, kind="pointed", n=22)
    step_w = min(w * 0.08, 0.16)
    step_d = max(0.04, d / (orders + 1.0))
    # Stepped moulded archivolts (recessed orders inside the cut opening)
    for k in range(orders):
        o_poly = _clean(outer.buffer(-k * step_w * 0.65, join_style=2))
        i_poly = _clean(outer.buffer(-(k + 1) * step_w * 0.65, join_style=2))
        ring = _clean(o_poly.difference(i_poly))
        if not ring.is_empty:
            y0 = max(0.0, k * step_d * 0.5)
            y1 = max(y0 + 0.06, d - k * step_d * 0.18)
            col = ds.STONE if k % 2 == 0 else MARBLE
            piece = "outer archivolt" if k % 2 == 0 else "inner archivolts"
            g.add_poly_y(m, col, ring, y0, y1, piece=piece)
    # Clustered half-column responds with bases & capitals at the springing line
    rise = min(w * 0.5 * 1.15, h * 0.45)
    sp = h - rise
    col_r = min(0.18, w * 0.05, d * 0.42)
    for sx in (-1.0, 1.0):
        cx = sx * (w * 0.5 - col_r * 0.75)
        cy = d * 0.5
        m.add(sw.GRANITE, *g.box(cx - col_r * 1.2, 0.0, 0.0, cx + col_r * 1.2, d, 0.34), piece="respond bases")
        m.add(ds.STONE, *g.cyl((cx, cy, 0.34), (cx, cy, sp - 0.22), col_r, col_r * 0.95, n=12), piece="responds")
        m.add(sw.GOLD, *g.cyl((cx, cy, sp - 0.22), (cx, cy, sp + 0.04), col_r * 0.95, col_r * 1.45, n=12),
              piece="capitals")
    # Front hood-mould arch ring projecting slightly proud of wall face (clipped at floor z >= 0)
    hood_o = _clean(outer.buffer(0.12, join_style=2))
    hood = _clean(hood_o.difference(outer).intersection(sbox(-w, 0.0, w, h + 0.5)))
    g.add_poly_y(m, sw.GRANITE, hood, -0.07, 0.03, piece="hood mould")


# =========================================================================== #22: Church bell with yoke & frame (ground)
def _ch_church_bell(m: ds._Mesh, v):
    D, fh, wheel_d = v["diameter"], v["frame_h"], v["wheel"]
    r = D * 0.5
    bh = D * 0.82
    z_pivot = max(bh + 0.32, fh * 0.78)
    z_lip = z_pivot - bh - 0.08
    # True flared bronze bell profile (lip, sound bow, waist, shoulder, crown)
    bell_prof = [
        (0.0, z_lip + bh * 0.14), (r * 0.80, z_lip + bh * 0.04), (r * 1.0, z_lip),
        (r * 0.96, z_lip + bh * 0.14), (r * 0.72, z_lip + bh * 0.32), (r * 0.58, z_lip + bh * 0.62),
        (r * 0.52, z_lip + bh * 0.86), (r * 0.26, z_lip + bh), (0.0, z_lip + bh),
    ]
    m.add(BRONZE, *g.lathe(bell_prof, n=24), piece="bronze bell")
    # Hanging iron clapper & ball inside bell
    m.add(sw.CAST_IRON, *g.cyl((0.0, 0.0, z_lip + bh * 0.86), (0.0, 0.0, z_lip - 0.04), r * 0.06, n=8),
          piece="clapper")
    m.add(sw.CAST_IRON, *g.cyl((0.0, 0.0, z_lip - 0.02), (0.0, 0.0, z_lip + 0.10), r * 0.13, r * 0.13, n=10),
          piece="clapper")
    # Heavy shaped belian headstock yoke & iron gudgeon axle
    span = max(D * 1.45, 0.85)
    hs = span * 0.5
    m.add(sw.BELIAN, *g.box(-hs * 0.82, -r * 0.32, z_pivot - 0.08, hs * 0.82, r * 0.32, z_pivot + 0.16),
          piece="headstock")
    m.add(sw.CAST_IRON, *g.cyl((-hs - 0.06, 0.0, z_pivot), (hs + 0.06, 0.0, z_pivot), 0.036, n=10), piece="gudgeons")
    # Spoked ringing wheel on the right side
    wr = min(wheel_d * 0.5, z_pivot - 0.08)
    wx = hs * 0.72
    m.add(ds.WOOD, *g.torus((wx, 0.0, z_pivot), (1, 0, 0), wr, 0.032, n1=20, n2=6), piece="ringing wheel")
    for k in range(6):
        ang = k * math.pi / 3.0
        m.add(ds.WOOD, *g.cyl((wx, 0.0, z_pivot),
                              (wx, wr * math.cos(ang), z_pivot + wr * math.sin(ang)), 0.02, n=6), piece="wheel spokes")
    # Two-post A-braced timber bell frame on sole sills
    fw = max(D * 1.1, 0.75)
    for sx in (-1.0, 1.0):
        px = sx * hs
        m.add(sw.BELIAN, *g.box(px - 0.08, -fw * 0.55, 0.0, px + 0.08, fw * 0.55, 0.14), piece="frame sills")
        m.add(ds.WOOD_DARK, *g.cyl((px, -fw * 0.45, 0.14), (px, -0.05, z_pivot + 0.06), 0.075, n=8), piece="frame legs")
        m.add(ds.WOOD_DARK, *g.cyl((px, fw * 0.45, 0.14), (px, 0.05, z_pivot + 0.06), 0.075, n=8), piece="frame legs")
        m.add(sw.BELIAN, *g.box(px - 0.08, -0.22, z_pivot - 0.06, px + 0.08, 0.22, z_pivot + 0.10), piece="frame caps")
    # Tie beams connecting the two A-frames
    for sy in (-fw * 0.45, fw * 0.45):
        m.add(sw.BELIAN, *g.box(-hs, sy - 0.06, 0.02, hs, sy + 0.06, 0.14), piece="tie beams")


# =========================================================================== #23: Church pews (rows) (ground)
def _ch_pews(m: ds._Mesh, v):
    L, rows, sp = v["length"], int(round(v["rows"])), v["spacing"]
    hl = L * 0.5
    tot_d = (rows - 1) * sp
    for r in range(rows):
        yc = -tot_d * 0.5 + r * sp
        # Seat plank
        m.add(ds.WOOD, *g.box(-hl, yc - 0.22, 0.42, hl, yc + 0.18, 0.47), piece="seats")
        # Angled panelled backrest & top rail
        m.add(sw.BELIAN, *g.box(-hl, yc + 0.15, 0.34, hl, yc + 0.21, 0.88), piece="backs")
        m.add(sw.TIMBER_LIGHT, *g.box(-hl - 0.02, yc + 0.14, 0.87, hl + 0.02, yc + 0.23, 0.92), piece="top rails")
        # Rear hymn-book shelf & fold-down padded kneeler
        m.add(sw.TIMBER_LIGHT, *g.box(-hl + 0.06, yc + 0.21, 0.62, hl - 0.06, yc + 0.33, 0.66), piece="book shelves")
        m.add(CRIMSON, *g.box(-hl + 0.12, yc + 0.26, 0.12, hl - 0.12, yc + 0.40, 0.18), piece="kneelers")
        # Carved poppy-head bench ends + intermediate leg supports
        for sx in (-1.0, 1.0):
            ex = sx * hl
            m.add(sw.BELIAN, *g.box(ex - 0.035, yc - 0.24, 0.0, ex + 0.035, yc + 0.24, 0.94), piece="bench ends")
            m.add(ds.WOOD_DARK, *g.prism_n(ex, yc + 0.18, 0.94, 1.12, 0.065, 0.014, n=6), piece="poppy heads")
        n_mid = max(0, int(L // 2.2) - 1)
        for k in range(n_mid):
            mx = -hl + L * (k + 1) / (n_mid + 1)
            m.add(sw.BELIAN, *g.box(mx - 0.03, yc - 0.18, 0.0, mx + 0.03, yc + 0.18, 0.42), piece="supports")


# =========================================================================== #24: Communion rail (ground)
def _ch_communion_rail(m: ds._Mesh, v):
    w, h, gate = v["width"], v["height"], v["gate"]
    gate = min(gate, w * 0.48)
    hw = w * 0.5
    hg = gate * 0.5
    # Kneeling step & crimson padded kneeler cushion across full width
    m.add(sw.TIMBER_LIGHT, *g.box(-hw, -0.44, 0.0, hw, 0.12, 0.13), piece="kneeling step")
    m.add(CRIMSON, *g.box(-hw + 0.06, -0.40, 0.13, hw - 0.06, -0.10, 0.19), piece="kneeler pad")
    # Left & right balustrade sections flanking central gate
    for sx in (-1.0, 1.0):
        xa = sx * hg
        xb = sx * hw
        x0, x1 = min(xa, xb), max(xa, xb)
        run = x1 - x0
        # Top armrest rail & lower plinth rail
        m.add(sw.BELIAN, *g.box(x0 - 0.04, -0.09, h - 0.06, x1 + 0.04, 0.09, h), piece="top rail")
        m.add(sw.BELIAN, *g.box(x0, -0.06, 0.13, x1, 0.06, 0.21), piece="bottom rail")
        # Gate & outer newel posts
        for px in (x0, x1):
            m.add(ds.WOOD_DARK, *g.box(px - 0.06, -0.065, 0.13, px + 0.06, 0.065, h + 0.04), piece="newel posts")
            m.add(ds.BRASS, *g.cyl((px, 0.0, h + 0.04), (px, 0.0, h + 0.10), 0.045, 0.015, n=10), piece="post finials")
        # Turned balusters
        nb = max(2, int(round(run / 0.22)))
        for k in range(1, nb):
            bx = x0 + run * k / nb
            m.add(ds.WOOD, *g.cyl((bx, 0.0, 0.21), (bx, 0.0, h - 0.06), 0.028, 0.022, n=8), piece="balusters")
            m.add(ds.BRASS, *g.torus((bx, 0.0, (0.21 + h - 0.06) * 0.5), (0, 0, 1), 0.032, 0.010, n1=10, n2=5),
                  piece="baluster rings")


# =========================================================================== #25: Drum pulpit with steps (ground)
def _ch_drum_pulpit(m: ds._Mesh, v):
    D, fh, steps = v["diameter"], v["floor_h"], int(round(v["steps"]))
    r = D * 0.5
    rim_h = 1.10
    # Stepped octagonal base & clustered pedestal stem
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, 0.14, r * 1.15, r * 1.10, n=8), piece="base")
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, 0.14, fh, r * 0.46, r * 0.42, n=8), piece="pedestal stem")
    # Corbelled underside cone supporting drum floor
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, max(0.14, fh - 0.32), fh, r * 0.46, r * 1.02, n=8), piece="drum corbel")
    # Octagonal panelled drum walls (leaving open entry gap at +x/+y)
    m.add(sw.BELIAN, *g.prism_n(0.0, 0.0, fh, fh + 0.08, r * 1.00, r * 1.00, n=8), piece="pulpit floor")
    for k in range(7):  # 7 of 8 panels closed; 8th open for stair entry
        a0 = math.pi * 0.25 + k * math.pi / 4.0
        a1 = a0 + math.pi / 4.0
        p0 = np.array([r * 0.94 * math.cos(a0), r * 0.94 * math.sin(a0), fh])
        p1 = np.array([r * 0.94 * math.cos(a1), r * 0.94 * math.sin(a1), fh])
        mid = 0.5 * (p0 + p1)
        u = (p1 - p0) * 0.5
        out = np.array([mid[0], mid[1], 0.0])
        out /= max(float(np.linalg.norm(out)), 1e-6)
        m.add(sw.BELIAN, *g.obox(mid + (0, 0, rim_h * 0.5), u, out * 0.055, (0, 0, rim_h * 0.5)), piece="drum panels")
        m.add(ds.WOOD, *g.obox(mid + out * 0.04 + (0, 0, rim_h * 0.52), u * 0.72, out * 0.025, (0, 0, rim_h * 0.34)),
              piece="panel mouldings")
        # Corner colonnette
        m.add(sw.TIMBER_LIGHT, *g.cyl(p0, p0 + (0, 0, rim_h), 0.036, n=8), piece="corner shafts")
    # Moulded cornice rim & brass reading desk at front (-y)
    m.add(ds.WOOD_DARK, *g.torus((0.0, 0.0, fh + rim_h), (0, 0, 1), r * 0.98, 0.06, n1=16, n2=6), piece="pulpit rim")
    m.add(ds.BRASS, *g.obox((0.0, -r * 0.95, fh + rim_h + 0.14), (0.26, 0, 0), (0, 0.16, 0.06), (0, -0.02, 0.03)),
          piece="book desk")
    # Curved entry staircase wrapping around the right/back side
    sh = fh / steps
    for i in range(steps):
        ang = -0.35 + (steps - 1 - i) * (1.25 / max(1, steps))
        ca, sa = math.cos(ang), math.sin(ang)
        z_t = (i + 1) * sh
        cx, cy = (r + 0.34) * ca, (r + 0.34) * sa
        m.add(sw.TIMBER_LIGHT, *g.obox((cx, cy, z_t * 0.5), (-sa * 0.18, ca * 0.18, 0),
                                       (ca * 0.32, sa * 0.32, 0), (0, 0, z_t * 0.5)), piece="stair steps")
        px, py = (r + 0.62) * ca, (r + 0.62) * sa
        m.add(sw.BELIAN, *g.cyl((px, py, z_t), (px, py, z_t + 0.92), 0.026, n=6), piece="stair balusters")
    # Swept stair handrail
    rail_pts = [((r + 0.62) * math.cos(-0.35 + (steps - 1 - i) * (1.25 / max(1, steps))),
                 (r + 0.62) * math.sin(-0.35 + (steps - 1 - i) * (1.25 / max(1, steps))),
                 (i + 1) * sh + 0.92) for i in range(steps)]
    if len(rail_pts) >= 2:
        m.add(ds.WOOD_DARK, *g.pipe(rail_pts, 0.034, n=8), piece="stair handrail")


# =========================================================================== #26: Leaded stained-glass panel (facade)
def _ch_stained_glass(m: ds._Mesh, v):
    w, h, cells = v["width"], v["height"], int(round(v["cells"]))
    hw = w * 0.5
    t = 0.036
    # Outer dark lead border frame (all y <= 0)
    bw = max(0.035, min(0.09, w * 0.07))
    m.add(ds.LEAD, *g.box(-hw, -t, 0.0, hw, 0.0, bw), piece="lead frame")
    m.add(ds.LEAD, *g.box(-hw, -t, h - bw, hw, 0.0, h), piece="lead frame")
    m.add(ds.LEAD, *g.box(-hw, -t, 0.0, -hw + bw, 0.0, h), piece="lead frame")
    m.add(ds.LEAD, *g.box(hw - bw, -t, 0.0, hw, 0.0, h), piece="lead frame")
    # Inner coloured border strip (ruby glass)
    ib = min(bw * 1.4, w * 0.12)
    m.add(RUBY_GLASS, *g.box(-hw + bw, -t * 0.55, bw, hw - bw, -t * 0.15, h - bw), piece="ruby border")
    # Inner field backing (cobalt stained glass)
    fx0, fx1 = -hw + bw + ib, hw - bw - ib
    fz0, fz1 = bw + ib, h - bw - ib
    if fx1 > fx0 + 0.04 and fz1 > fz0 + 0.04:
        m.add(ds.STAINED_GLASS, *g.box(fx0, -t * 0.68, fz0, fx1, -t * 0.25, fz1), piece="cobalt field")
        # Diamond lead came lattice across inner field
        nz = max(2, int(round(cells * (fz1 - fz0) / max(0.2, fx1 - fx0))))
        nz = min(14, nz)
        g.add_lattice(m, ds.LEAD, fx0, fx1, fz0, fz1, -t * 0.92, -t * 0.55,
                      nx=min(10, cells), nz=nz, bar=max(0.012, w * 0.012), style="diamond", piece="lead cames")
        # Central golden/emerald medallion & cross motif
        rm = min((fx1 - fx0) * 0.34, (fz1 - fz0) * 0.26)
        cz = 0.5 * (fz0 + fz1)
        g.add_poly_y(m, EMERALD_GLASS, ds.circle(0.0, cz, rm, 20), -t * 0.80, -t * 0.45, piece="emerald medallion")
        cr = _clean(affinity.translate(g.cross_poly(rm * 1.5, max(0.02, rm * 0.28), style="latin"),
                                       0.0, cz - rm * 0.75))
        g.add_poly_y(m, AMBER_GLASS, cr, -t * 0.96, -t * 0.72, piece="amber emblem")


# =========================================================================== #27: Eagle lectern (ground)
def _ch_lectern(m: ds._Mesh, v):
    h, desk, steps = v["height"], v["desk"], int(round(v["steps"]))
    z0 = 0.0
    if steps > 0:
        for i in range(steps):
            r_s = 0.46 - 0.09 * i
            m.add(sw.BELIAN, *g.prism_n(0.0, 0.0, z0, z0 + 0.08, r_s, r_s * 0.96, n=8), piece="stepped base")
            z0 += 0.08
    # Tripod claw feet & lathe-turned knopped brass column
    sh = max(0.55, h - z0 - 0.34)
    for k in range(3):
        ang = math.pi / 6.0 + k * 2.0 * math.pi / 3.0
        m.add(ds.BRASS, *g.cyl((0.0, 0.0, z0 + 0.14),
                               (0.24 * math.cos(ang), 0.24 * math.sin(ang), z0 + 0.03), 0.045, 0.032, n=8),
              piece="claw feet")
    prof = [
        (0.0, z0), (0.18, z0), (0.14, z0 + 0.08), (0.065, z0 + 0.16), (0.055, z0 + sh * 0.42),
        (0.095, z0 + sh * 0.50), (0.052, z0 + sh * 0.58), (0.058, z0 + sh * 0.88),
        (0.11, z0 + sh), (0.0, z0 + sh),
    ]
    m.add(ds.BRASS, *g.lathe(prof, n=18), piece="brass column")
    # Brass globe orb + stylised spread-wing eagle
    z_orb = z0 + sh + 0.08
    orb_prof = [(0.0, -0.09)] + [(0.09 * math.cos(a), 0.09 * math.sin(a))
                                 for a in np.linspace(-math.pi / 2, math.pi / 2, 10)] + [(0.0, 0.09)]
    m.add(sw.GOLD, *g.lathe(orb_prof, n=16, cz=z_orb), piece="orb")
    # Eagle torso, head & fanned tail
    m.add(sw.GOLD, *g.cyl((0.0, 0.04, z_orb + 0.06), (0.0, -0.06, z_orb + 0.24), 0.065, 0.048, n=10),
          piece="eagle body")
    m.add(sw.GOLD, *g.cyl((0.0, -0.06, z_orb + 0.24), (0.0, -0.14, z_orb + 0.28), 0.040, 0.015, n=8),
          piece="eagle head")
    # Outspread eagle wings forming the angled book rest
    hw = desk * 0.5
    for sx in (-1.0, 1.0):
        wing = Polygon([(0.0, 0.0), (sx * hw, 0.06), (sx * hw * 0.92, -0.22), (sx * hw * 0.25, -0.26)])
        V, F = ds.extrude(wing, (1.0, 0.0, 0.0), (0.0, 0.78, 0.625), -0.018, 0.018)
        m.add(sw.GOLD, V + np.array([0.0, 0.02, z_orb + 0.22]), F, piece="eagle wings")
    # Slanted book rest lip & open Bible volume
    m.add(ds.BRASS, *g.box(-hw * 0.85, -0.18, z_orb + 0.06, hw * 0.85, -0.11, z_orb + 0.11), piece="book ledge")
    m.add(CRIMSON, *g.obox((0.0, -0.02, z_orb + 0.21), (hw * 0.65, 0, 0), (0, 0.14, 0.11), (0, -0.02, 0.025)),
          piece="lectern bible")


# =========================================================================== #28: Organ / choir gallery (ground)
def _ch_organ_gallery(m: ds._Mesh, v):
    w, d, h, posts = v["width"], v["depth"], v["height"], int(round(v["posts"]))
    hw, hd = w * 0.5, d * 0.5
    # Belian support posts with plinths & curved knee braces
    for i in range(posts):
        px = -hw + 0.35 + (w - 0.70) * i / max(1, posts - 1)
        for sy in (-hd + 0.25, hd - 0.25):
            m.add(sw.GRANITE, *g.box(px - 0.16, sy - 0.16, 0.0, px + 0.16, sy + 0.16, 0.22), piece="post plinths")
            m.add(sw.BELIAN, *g.box(px - 0.11, sy - 0.11, 0.22, px + 0.11, sy + 0.11, h - 0.22), piece="gallery posts")
        # Knee braces along front line
        for dx in (-0.42, 0.42):
            if -hw < px + dx < hw:
                m.add(ds.WOOD_DARK, *g.cyl((px, -hd + 0.25, h - 0.72), (px + dx, -hd + 0.25, h - 0.22), 0.06, n=6),
                      piece="knee braces")
    # Main girder beams, joists & timber deck
    m.add(sw.BELIAN, *g.box(-hw, -hd, h - 0.24, hw, hd, h), piece="gallery deck")
    m.add(ds.WOOD, *g.box(-hw - 0.08, -hd - 0.08, h - 0.28, hw + 0.08, -hd + 0.12, h + 0.04), piece="front fascia")
    # Panelled balustrade parapet (1.1 m high) along front & sides
    ph = 1.08
    m.add(sw.BELIAN, *g.box(-hw, -hd, h, hw, -hd + 0.10, h + ph), piece="balustrade")
    m.add(ds.WOOD_DARK, *g.box(-hw - 0.05, -hd - 0.04, h + ph, hw + 0.05, -hd + 0.14, h + ph + 0.08), piece="handrail")
    # Recessed Gothic front panels on parapet
    np_bay = max(4, int(round(w / 0.85)))
    bw = w / np_bay
    for i in range(np_bay):
        cx = -hw + (i + 0.5) * bw
        m.add(sw.TIMBER_LIGHT, *g.box(cx - bw * 0.36, -hd - 0.02, h + 0.16, cx + bw * 0.36, -hd + 0.02, h + ph - 0.14),
              piece="front panels")
    # Straight timber access stair at right side (+x)
    st_w = min(1.05, w * 0.18)
    n_st = max(8, int(round(h / 0.22)))
    g.add_stairs(m, sw.TIMBER_LIGHT, hw - st_w, hw, -hd - d * 0.55, hd - 0.2, 0.0, h, n_st, piece="side stair")
    m.add(sw.BELIAN, *g.cyl((hw - st_w, -hd - d * 0.55, 0.90), (hw - st_w, hd - 0.2, h + 0.90), 0.04, n=8),
          piece="stair handrail")


# =========================================================================== #29: Pipe organ case (ground)
def _ch_pipe_organ(m: ds._Mesh, v):
    w, h, towers, pipes = v["width"], v["height"], int(round(v["towers"])), int(round(v["pipes"]))
    if towers % 2 == 0:
        towers += 1
    hw = w * 0.5
    case_d = max(1.1, min(2.2, w * 0.32))
    hd = case_d * 0.5
    lower_h = min(2.1, h * 0.34)
    # Lower panelled timber organ case, wainscotting & console desk with organ bench
    m.add(sw.BELIAN, *g.box(-hw * 0.92, -hd, 0.0, hw * 0.92, hd, lower_h), piece="lower case")
    n_lp = max(4, int(round(w / 0.85)))
    lpw = (w * 0.88) / n_lp
    for i in range(n_lp):
        lx = -hw * 0.88 + (i + 0.5) * lpw
        if abs(lx) > min(0.75, w * 0.22):
            m.add(sw.TIMBER_LIGHT, *g.box(lx - lpw * 0.36, -hd - 0.025, 0.18, lx + lpw * 0.36, -hd + 0.01, lower_h - 0.22),
                  piece="case panels")
    m.add(ds.WOOD_DARK, *g.box(-hw, -hd - 0.08, lower_h - 0.12, hw, hd + 0.04, lower_h + 0.10), piece="impost cornice")
    # Projecting organ console (3 manuals, drawstop jambs, music desk, pedalboard & organist bench) at front (-y)
    cw = min(1.40, w * 0.44)
    m.add(ds.WOOD, *g.box(-cw * 0.5, -hd - 0.55, 0.0, cw * 0.5, -hd, 1.24), piece="organ console")
    m.add(sw.LIME_WHITE, *g.box(-cw * 0.38, -hd - 0.52, 0.82, cw * 0.38, -hd - 0.26, 0.87), piece="manuals")
    m.add(sw.LIME_WHITE, *g.box(-cw * 0.38, -hd - 0.46, 0.91, cw * 0.38, -hd - 0.20, 0.96), piece="manuals")
    m.add(sw.LIME_WHITE, *g.box(-cw * 0.38, -hd - 0.40, 1.00, cw * 0.38, -hd - 0.14, 1.05), piece="manuals")
    # brass stop knobs flanking keyboards
    for sx in (-1.0, 1.0):
        for kz in (0.86, 0.96, 1.06):
            m.add(ds.BRASS, *g.cyl((sx * cw * 0.44, -hd - 0.44, kz), (sx * cw * 0.44, -hd - 0.50, kz), 0.018, n=6),
                  piece="stop knobs")
    m.add(sw.TIMBER_LIGHT, *g.box(-cw * 0.36, -hd - 0.76, 0.0, cw * 0.36, -hd - 0.45, 0.08), piece="pedalboard")
    # organist bench
    m.add(ds.WOOD, *g.box(-cw * 0.48, -hd - 1.18, 0.54, cw * 0.48, -hd - 0.84, 0.60), piece="organ console")
    for sx in (-1.0, 1.0):
        m.add(ds.WOOD, *g.box(sx * cw * 0.42 - 0.04, -hd - 1.16, 0.0, sx * cw * 0.42 + 0.04, -hd - 0.86, 0.54),
              piece="organ console")
    # Upper pipe chamber back box
    upper_z0 = lower_h + 0.10
    upper_h = h - upper_z0 - 0.38
    m.add(sw.BELIAN, *g.box(-hw, -hd * 0.65, upper_z0, hw, hd, h - 0.25), piece="pipe chamber")
    # Alternating semicircular pipe towers and recessed pipe flats with tapered conical feet & gold mouth collars
    n_slots = 2 * towers - 1 if towers > 1 else 3
    slot_w = w / n_slots
    for s in range(n_slots):
        cx = -hw + (s + 0.5) * slot_w
        is_tower = (s % 2 == 0) if towers > 1 else (s == 1)
        if is_tower:
            tr = slot_w * 0.46
            th = upper_h * (1.06 if s == n_slots // 2 else 0.96)
            m.add(ds.WOOD_DARK, *g.prism_n(cx, -hd * 0.65, upper_z0 - 0.28, upper_z0, tr * 0.52, tr * 1.08, n=12),
                  piece="tower corbels")
            m.add(ds.WOOD_DARK, *g.prism_n(cx, -hd * 0.65, upper_z0 + th, upper_z0 + th + 0.28,
                                           tr * 1.12, tr * 1.20, n=12), piece="tower crowns")
            m.add(sw.GOLD, *g.prism_n(cx, -hd * 0.65, upper_z0 + th + 0.28, upper_z0 + th + 0.68,
                                      tr * 0.38, 0.015, n=6), piece="tower finials")
            for k in range(5):
                ang = math.pi + 0.35 + (math.pi - 0.70) * k / 4.0
                px = cx + tr * 0.78 * math.cos(ang)
                py = -hd * 0.65 + tr * 0.78 * math.sin(ang)
                pr = min(0.088, tr * 0.22)
                ph = th * (0.94 - 0.10 * abs(k - 2) / 2.0)
                foot_h = ph * 0.20
                m.add(TIN_PIPE, *g.cyl((px, py, upper_z0), (px, py, upper_z0 + foot_h), pr * 0.28, pr, n=10),
                      piece="tower pipes")
                m.add(TIN_PIPE, *g.cyl((px, py, upper_z0 + foot_h), (px, py, upper_z0 + ph), pr, pr, n=10),
                      piece="tower pipes")
                m.add(sw.GOLD, *g.torus((px, py, upper_z0 + foot_h), (0, 0, 1), pr * 1.03, pr * 0.18, n1=10, n2=5),
                      piece="pipe shades")
        else:
            nf = max(3, min(11, pipes))
            for k in range(nf):
                u = (k + 0.5) / nf
                px = cx - slot_w * 0.44 + slot_w * 0.88 * u
                pr = min(0.048, slot_w * 0.38 / nf)
                ph = upper_h * (0.66 + 0.24 * (1.0 - abs(2.0 * u - 1.0)))
                foot_h = ph * 0.18
                m.add(TIN_PIPE, *g.cyl((px, -hd * 0.72, upper_z0), (px, -hd * 0.72, upper_z0 + foot_h),
                                       pr * 0.30, pr, n=8), piece="flat pipes")
                m.add(TIN_PIPE, *g.cyl((px, -hd * 0.72, upper_z0 + foot_h), (px, -hd * 0.72, upper_z0 + ph),
                                       pr, pr, n=8), piece="flat pipes")
            # Carved gilded arched pipe shade across top of flat
            rect = sbox(cx - slot_w * 0.48, upper_z0 + upper_h * 0.74, cx + slot_w * 0.48, upper_z0 + upper_h * 0.94)
            arch = affinity.translate(g.arch_poly(slot_w * 0.86, upper_h * 0.18, kind="pointed", n=10),
                                      cx, upper_z0 + upper_h * 0.74)
            g.add_poly_y(m, sw.GOLD, _clean(rect.difference(arch)), -hd * 0.82, -hd * 0.64, piece="pipe shades")
    # Upper main cornice with gilded Gothic cresting
    m.add(ds.WOOD_DARK, *g.box(-hw - 0.10, -hd * 0.84, h - 0.32, hw + 0.10, hd + 0.06, h - 0.14), piece="upper cornice")


# =========================================================================== #30: Polygonal apse with windows (ground)
def _ch_polygonal_apse(m: ds._Mesh, v):
    w, h, sides = v["width"], v["height"], int(round(v["sides"]))
    R = w * 0.5
    eave_h = h * 0.72
    roof_h = h - eave_h
    wall_t = max(0.32, w * 0.055)
    # Half-polygon vertices (from -x around +y back to +x)
    angs = np.linspace(math.pi, 0.0, sides + 1)
    outer_pts = [(R * math.cos(a), R * math.sin(a)) for a in angs]
    inner_pts = [((R - wall_t) * math.cos(a), (R - wall_t) * math.sin(a)) for a in reversed(angs)]
    ring_poly = _clean(Polygon(outer_pts + inner_pts))
    # Granite base plinth & main masonry wall shell
    pl_out = [((R + 0.14) * math.cos(a), (R + 0.14) * math.sin(a)) for a in angs]
    g.add_poly_z(m, sw.GRANITE, _clean(Polygon(pl_out + inner_pts)), 0.0, 0.65, piece="apse plinth")
    g.add_poly_z(m, ds.STONE, ring_poly, 0.65, eave_h, piece="apse walls")
    # Faceted floor slab inside apse
    g.add_poly_z(m, MARBLE, _clean(Polygon(outer_pts)), 0.0, 0.22, piece="chancel floor")
    # Stepped corner buttresses with Gothic spirelet pinnacles at each polygon vertex
    for i, a in enumerate(angs):
        bx, by = R * math.cos(a), R * math.sin(a)
        dir_v = np.array([math.cos(a), math.sin(a), 0.0])
        tan_v = np.array([-math.sin(a), math.cos(a), 0.0])
        m.add(sw.GRANITE, *g.obox((bx + dir_v[0] * 0.38, by + dir_v[1] * 0.38, eave_h * 0.34),
                                  tan_v * 0.26, dir_v * 0.40, (0, 0, eave_h * 0.34)), piece="corner buttresses")
        m.add(ds.STONE, *g.obox((bx + dir_v[0] * 0.24, by + dir_v[1] * 0.24, eave_h * 0.82),
                                tan_v * 0.20, dir_v * 0.26, (0, 0, eave_h * 0.18)), piece="buttress caps")
        m.add(MARBLE, *g.prism_n(bx + dir_v[0] * 0.20, by + dir_v[1] * 0.20, eave_h, eave_h + min(1.4, roof_h * 0.55),
                                 0.22, 0.02, n=4), piece="window surrounds")
    # Moulded eaves cornice ring
    e_out = [((R + 0.20) * math.cos(a), (R + 0.20) * math.sin(a)) for a in angs]
    g.add_poly_z(m, MARBLE, _clean(Polygon(e_out + inner_pts)), eave_h - 0.22, eave_h + 0.04, piece="eaves cornice")
    for i in range(sides):
        p0 = np.array(outer_pts[i])
        p1 = np.array(outer_pts[i + 1])
        mid = 0.5 * (p0 + p1)
        chord = float(np.linalg.norm(p1 - p0))
        tan_v = np.array([(p1[0] - p0[0]) / chord, (p1[1] - p0[1]) / chord, 0.0])
        out_v = np.array([tan_v[1], -tan_v[0], 0.0])
        if out_v[0] * mid[0] + out_v[1] * mid[1] < 0:
            out_v = -out_v
        win_w = chord * 0.48
        win_h = eave_h * 0.58
        wz0 = eave_h * 0.22
        # Pointed Gothic window surround, central mullion, amber oculus & stained glass on outer face
        arch_o = g.arch_poly(win_w + 0.22, win_h + 0.20, kind="pointed", n=14)
        arch_i = g.arch_poly(win_w, win_h, kind="pointed", n=14)
        # extrude along out_v in the facet plane
        V_s, F_s = ds.extrude(_clean(arch_o.difference(arch_i)), tan_v, (0.0, 0.0, 1.0), -0.04, 0.14)
        off_base = np.array([mid[0], mid[1], wz0])
        m.add(MARBLE, V_s + off_base, F_s, piece="window surrounds")
        V_g, F_g = ds.extrude(arch_i, tan_v, (0.0, 0.0, 1.0), -0.02, 0.08)
        m.add(ds.STAINED_GLASS, V_g + off_base, F_g, piece="lancet windows")
        # vertical stone mullion & transom bar inside lancet
        m.add(MARBLE, *g.obox(off_base + out_v * 0.09 + (0, 0, win_h * 0.36),
                              tan_v * 0.035, out_v * 0.04, (0, 0, win_h * 0.34)), piece="window surrounds")
        # amber trefoil rose oculus in pointed head
        m.add(AMBER_GLASS, *g.cyl(off_base + out_v * 0.04 + (0, 0, win_h * 0.72),
                                  off_base + out_v * 0.11 + (0, 0, win_h * 0.72), min(0.18, win_w * 0.22), n=12),
              piece="oculus glass")
    # Faceted half-conical roof rising to apex at (0, 0, h) + raised gilded hip ribs
    V_roof = [[(R + 0.28) * math.cos(a), (R + 0.28) * math.sin(a), eave_h] for a in angs]
    V_roof += [[0.0, 0.0, eave_h], [0.0, 0.0, h]]
    V_roof = np.array(V_roof, float)
    c_bot, c_top = sides + 1, sides + 2
    F_roof = []
    for i in range(sides):
        F_roof.append([i, i + 1, c_top])
        F_roof.append([c_bot, i + 1, i])
    F_roof.append([sides, 0, c_top])
    F_roof.append([c_bot, 0, sides])
    m.add(sw.TERRACOTTA, *g.orient_out(V_roof, np.array(F_roof, np.int64)), piece="apse roof")
    for a in angs:
        m.add(sw.GOLD, *g.cyl(((R + 0.26) * math.cos(a), (R + 0.26) * math.sin(a), eave_h + 0.04),
                              (0.0, 0.0, h + 0.04), 0.045, 0.025, n=6), piece="roof cross")
    # Apex finial cross
    cr = _clean(affinity.translate(g.cross_poly(max(0.7, roof_h * 0.38), 0.08, style="latin"), 0.0, h - 0.05))
    g.add_poly_y(m, sw.GOLD, cr, -0.04, 0.04, piece="roof cross")


# =========================================================================== #31: Gothic rib-vaulted ceiling (ground)
def _ch_rib_vault(m: ds._Mesh, v):
    w, bl, bays, h = v["width"], v["bay_len"], int(round(v["bays"])), v["height"]
    hw = w * 0.5
    tot_l = bays * bl
    sp = h * 0.58  # vault springing height
    rise = h - sp
    rib_r = max(0.08, min(0.18, w * 0.022))

    def _pointed_arc(p0, p1, apex_z, n_pts=11):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        mid = 0.5 * (p0 + p1)
        pts = []
        for k in range(n_pts):
            t = k / (n_pts - 1)
            xy = p0[:2] * (1.0 - t) + p1[:2] * t
            u = 1.0 - abs(2.0 * t - 1.0)
            z = sp + (apex_z - sp) * (math.sin(u * math.pi * 0.5) ** 0.82)
            pts.append((xy[0], xy[1], z))
        return pts

    # Wall respond shafts & capitals along left and right edges
    for i in range(bays + 1):
        yb = -tot_l * 0.5 + i * bl
        for sx in (-1.0, 1.0):
            m.add(sw.GRANITE, *g.box(sx * hw - 0.24, yb - 0.24, 0.0, sx * hw + 0.24, yb + 0.24, 0.36),
                  piece="shaft bases")
            m.add(ds.STONE, *g.cyl((sx * hw, yb, 0.36), (sx * hw, yb, sp - 0.16), 0.16, 0.15, n=10),
                  piece="wall shafts")
            m.add(sw.GOLD, *g.cyl((sx * hw, yb, sp - 0.16), (sx * hw, yb, sp + 0.04), 0.15, 0.26, n=10),
                  piece="capitals")
        # Transverse pointed rib across the bay
        tr_pts = _pointed_arc((-hw, yb, sp), (hw, yb, sp), h - 0.14)
        m.add(ds.STONE, *g.pipe(tr_pts, rib_r * 1.15, n=8), piece="transverse ribs")
    # Per-bay diagonal ribs, wall arches, ridge ribs, bosses & vault web severies
    for i in range(bays):
        y0 = -tot_l * 0.5 + i * bl
        y1 = y0 + bl
        ym = 0.5 * (y0 + y1)
        # Intersecting diagonal ribs
        d1 = _pointed_arc((-hw, y0, sp), (hw, y1, sp), h)
        d2 = _pointed_arc((hw, y0, sp), (-hw, y1, sp), h)
        m.add(MARBLE, *g.pipe(d1, rib_r, n=8), piece="diagonal ribs")
        m.add(MARBLE, *g.pipe(d2, rib_r, n=8), piece="diagonal ribs")
        # Longitudinal wall formeret arches
        for sx in (-1.0, 1.0):
            wf = _pointed_arc((sx * hw, y0, sp), (sx * hw, y1, sp), h - 0.20)
            m.add(ds.STONE, *g.pipe(wf, rib_r * 0.85, n=8), piece="wall arches")
        # Ridge rib & carved gilded central boss
        m.add(MARBLE, *g.cyl((0.0, y0, h - 0.08), (0.0, y1, h - 0.08), rib_r * 0.72, n=8), piece="ridge ribs")
        m.add(sw.GOLD, *g.cyl((0.0, ym, h - 0.18), (0.0, ym, h + 0.06), rib_r * 2.1, rib_r * 1.6, n=12),
              piece="vault bosses")
        # Vaulted stone web shell above each bay (pointed arch cross-section extruded along y)
        n_w = 13
        ts = np.linspace(0.0, 1.0, n_w)
        top_p, bot_p = [], []
        for t in ts:
            x = -hw + w * t
            u = 1.0 - abs(2.0 * t - 1.0)
            z = sp + rise * (math.sin(u * math.pi * 0.5) ** 0.82)
            top_p.append((x, z + 0.18))
            bot_p.append((x, z + 0.04))
        web_poly = _clean(Polygon(top_p + list(reversed(bot_p))))
        g.add_poly_y(m, sw.LIME_WHITE, web_poly, y0, y1, piece="vault webs")


# =========================================================================== #32: Multi-light tracery window (wall)
def _ch_tracery_window(m: ds._Mesh, v):
    w, h, d, lights = v["width"], v["height"], v["depth"], int(round(v["lights"]))
    outer = g.arch_poly(w, h, kind="pointed", n=22)
    f = max(0.08, min(0.18, w * 0.065))
    inner = _clean(outer.buffer(-f, join_style=2))
    # Stone outer jamb & arch surround + projecting sill
    g.add_poly_y(m, ds.STONE, _clean(outer.difference(inner)), 0.02, max(0.08, d - 0.01), piece="frame")
    m.add(sw.GRANITE, *g.box(-w * 0.5 - 0.08, -0.08, -0.06, w * 0.5 + 0.08, d * 0.6, 0.03), piece="sill")
    # Mullions & geometric tracery head
    rise = min(w * 0.5 * 1.15, h * 0.45)
    sp = h - rise
    iw = w - 2.0 * f
    lw = iw / lights
    mb = max(0.035, min(0.07, lw * 0.12))
    tracery_parts = []
    # Vertical mullions & pointed sub-arches for each light
    for i in range(1, lights):
        mx = -iw * 0.5 + i * lw
        tracery_parts.append(sbox(mx - mb * 0.5, f, mx + mb * 0.5, sp + mb))
    for i in range(lights):
        cx = -iw * 0.5 + (i + 0.5) * lw
        sub_o = affinity.translate(g.arch_poly(lw, sp * 0.96, kind="pointed", n=14), cx, 0.0)
        sub_i = _clean(sub_o.buffer(-mb * 0.75, join_style=2))
        tracery_parts.append(_clean(sub_o.difference(sub_i)))
    # Transom bar at springing + crowning rose/oculus circles in arch head
    tracery_parts.append(sbox(-w * 0.5, sp - mb * 0.5, w * 0.5, sp + mb * 0.5))
    cr = min(iw * 0.24, rise * 0.34)
    cz = sp + rise * 0.48
    if cr > mb * 1.2:
        tracery_parts.append(ds.circle(0.0, cz, cr + mb * 0.5, 28).difference(ds.circle(0.0, cz, cr - mb * 0.5, 28)))
        # Quatrefoil cusps inside crowning oculus
        for k in range(4):
            ang = k * math.pi / 2.0
            tracery_parts.append(ds.circle(cr * 0.48 * math.cos(ang), cz + cr * 0.48 * math.sin(ang),
                                           cr * 0.36, 16).difference(
                ds.circle(cr * 0.48 * math.cos(ang), cz + cr * 0.48 * math.sin(ang),
                          max(0.01, cr * 0.36 - mb * 0.5), 16)))
    tracery = _clean(unary_union(tracery_parts).intersection(inner))
    g.add_poly_y(m, MARBLE, tracery, 0.04, d * 0.52, piece="tracery")
    # Multi-tone stained glass backing
    g.add_poly_y(m, ds.STAINED_GLASS, inner, d * 0.52, d * 0.52 + 0.014, piece="stained glass")
    if cr > mb * 1.2:
        g.add_poly_y(m, AMBER_GLASS, ds.circle(0.0, cz, cr - mb * 0.4, 24), d * 0.50, d * 0.53, piece="oculus glass")


# =========================================================================== #33: Pointed nave arcade (ground)
def _ch_nave_arcade(m: ds._Mesh, v):
    span, bays, sp, h = v["span"], int(round(v["bays"])), v["spring"], v["height"]
    h = max(h, sp + span * 0.65 + 0.8)
    tot_w = bays * span
    hw = tot_w * 0.5
    wall_t = 0.68
    pier_r = min(0.42, span * 0.12)
    # Clustered piers along nave with octagonal bases & capitals
    for i in range(bays + 1):
        px = -hw + i * span
        m.add(sw.GRANITE, *g.prism_n(px, 0.0, 0.0, 0.48, pier_r * 1.42, pier_r * 1.28, n=8), piece="pier bases")
        m.add(ds.STONE, *g.cyl((px, 0.0, 0.48), (px, 0.0, sp - 0.30), pier_r, pier_r * 0.96, n=14), piece="nave piers")
        for k in range(4):
            ang = k * math.pi / 2.0
            m.add(MARBLE, *g.cyl((px + pier_r * 0.92 * math.cos(ang), pier_r * 0.92 * math.sin(ang), 0.48),
                                 (px + pier_r * 0.92 * math.cos(ang), pier_r * 0.92 * math.sin(ang), sp - 0.30),
                                 pier_r * 0.28, n=8), piece="attached shafts")
        m.add(sw.GOLD, *g.prism_n(px, 0.0, sp - 0.30, sp + 0.06, pier_r * 1.02, pier_r * 1.52, n=8), piece="capitals")
    # Spandrel masonry wall pierced by pointed arches + moulded archivolt rings
    wall_rect = sbox(-hw - pier_r, sp - 0.10, hw + pier_r, h - 0.24)
    arch_holes = []
    arch_rings = []
    for i in range(bays):
        cx = -hw + (i + 0.5) * span
        aw = span - 2.0 * pier_r * 0.88
        ah = sp + min(aw * 0.65, (h - sp) * 0.55)
        arch = affinity.translate(g.arch_poly(aw, ah, kind="pointed", n=18), cx, 0.0)
        arch_holes.append(arch)
        ring = _clean(arch.buffer(0.18, join_style=2).difference(arch))
        arch_rings.append(ring.intersection(sbox(-hw - pier_r, sp - 0.05, hw + pier_r, h)))
    spandrel = _clean(wall_rect.difference(unary_union(arch_holes)))
    g.add_poly_y(m, ds.STONE, spandrel, -wall_t * 0.5, wall_t * 0.5, piece="arcade wall")
    g.add_poly_y(m, MARBLE, _clean(unary_union(arch_rings)), -wall_t * 0.58, wall_t * 0.58, piece="archivolts")
    # String course & clerestory lancet windows above each bay
    cl_z = sp + min((span - 2.0 * pier_r) * 0.65, (h - sp) * 0.55) + 0.22
    if h - cl_z > 0.85:
        m.add(sw.GRANITE, *g.box(-hw - pier_r - 0.06, -wall_t * 0.62, cl_z - 0.14,
                                 hw + pier_r + 0.06, wall_t * 0.62, cl_z), piece="string course")
        win_h = (h - cl_z - 0.42) * 0.82
        win_w = min(span * 0.34, win_h * 0.60)
        for i in range(bays):
            cx = -hw + (i + 0.5) * span
            win = affinity.translate(g.arch_poly(win_w, win_h, kind="pointed", n=12), cx, cl_z + 0.14)
            g.add_poly_y(m, ds.STAINED_GLASS, win, -wall_t * 0.56, wall_t * 0.56, piece="clerestory glass")
    # Top cornice
    m.add(sw.GRANITE, *g.box(-hw - pier_r - 0.10, -wall_t * 0.68, h - 0.24,
                             hw + pier_r + 0.10, wall_t * 0.68, h), piece="cornice")


# =========================================================================== catalogue & registration
DESIGNS = (
    ds.Design("ch_sanctuary_lamp", KIND, "Sanctuary lamp", "ground",
              "Hanging pierced brass sanctuary lamp with glowing red glass vessel, three chains, crown and rose.",
              (_P("diameter", "Bowl width", 0.48, 0.2, 0.6, step=0.02),
               _P("chain", "Chain length", 0.5, 0.3, 6.0, step=0.1),
               _P("drop", "Bowl drop", 0.4, 0.3, 1.2, step=0.05))),
    ds.Design("ch_columbarium", KIND, "Columbarium niche wall", "facade",
              "Granite columbarium wall holding a recessed grid of marble memorial niches with brass name plates.",
              (_P("width", "Width", 4.0, 2.0, 12.0, step=0.5), _P("height", "Height", 2.6, 1.5, 4.0),
               _P("depth", "Depth", 0.42, 0.3, 0.6, step=0.02),
               _P("cols", "Columns", 8, 4, 18, step=1, unit="", decimals=0),
               _P("rows", "Rows", 5, 3, 8, step=1, unit="", decimals=0))),
    ds.Design("ch_candlesticks", KIND, "Altar candlesticks", "ground",
              "Central gilded altar cross flanked symmetrically by turned brass baluster candlesticks with wax candles.",
              (_P("width", "Set width", 1.8, 0.8, 3.6), _P("height", "Height", 0.75, 0.3, 1.6, step=0.05),
               _P("count", "Candlesticks", 6, 2, 6, step=2, unit="", decimals=0))),
    ds.Design("ch_altar_steps", KIND, "High altar", "ground",
              "Carved stone high altar with crimson frontal, arcaded front, marble mensa and stepped granite predella.",
              (_P("width", "Width", 2.6, 1.5, 4.0), _P("depth", "Depth", 1.0, 0.8, 1.3),
               _P("steps", "Predella steps", 3, 0, 5, step=1, unit="", decimals=0),
               _P("panels", "Front panels", 5, 3, 7, step=1, unit="", decimals=0))),
    ds.Design("ch_baptismal_font", KIND, "Baptismal font", "ground",
              "Octagonal stone baptismal font on a stepped base with relief panels and optional tall spired timber cover.",
              (_P("diameter", "Bowl width", 0.9, 0.5, 1.4, step=0.05),
               _P("height", "Font height", 1.1, 0.8, 1.3, step=0.05),
               _P("cover", "Cover height", 1.2, 0.0, 2.5, step=0.1))),
    ds.Design("ch_chandelier", KIND, "Church chandelier", "ground",
              "Multi-tier brass church chandelier with turned baluster stem, S-curved scroll arms, drip pans and candles.",
              (_P("diameter", "Width", 1.4, 0.6, 2.5),
               _P("tiers", "Tiers", 2, 1, 3, step=1, unit="", decimals=0),
               _P("arms", "Lower arms", 8, 4, 14, step=1, unit="", decimals=0),
               _P("chain", "Chain length", 0.6, 0.3, 5.0))),
    ds.Design("ch_reredos", KIND, "Carved reredos", "facade",
              "Tall carved oak and stone altar reredos with pointed statue niches, pinnacled buttresses and gilded cross.",
              (_P("width", "Width", 4.5, 2.0, 10.0, step=0.25), _P("height", "Height", 4.2, 2.0, 8.0, step=0.25),
               _P("niches", "Niches", 5, 1, 9, step=2, unit="", decimals=0),
               _P("depth", "Depth", 0.45, 0.25, 0.8, step=0.05))),
    ds.Design("ch_chancel_arch", KIND, "Chancel arch", "wall",
              "Pointed masonry chancel arch with stepped moulded archivolts, half-column responds and hood mould.",
              (_P("width", "Width", 4.8, 3.0, 12.0, step=0.2), _P("height", "Height", 5.2, 3.5, 14.0, step=0.2),
               _P("depth", "Wall depth", 0.55, 0.25, 1.2, step=0.05),
               _P("orders", "Arch orders", 3, 1, 4, step=1, unit="", decimals=0))),
    ds.Design("ch_church_bell", KIND, "Church bell", "ground",
              "Turned flared bronze church bell with clapper, belian headstock and spoked wheel in a timber frame.",
              (_P("diameter", "Mouth width", 0.9, 0.3, 1.6, step=0.05), _P("frame_h", "Frame height", 1.8, 0.9, 3.2),
               _P("wheel", "Wheel width", 1.1, 0.5, 2.0))),
    ds.Design("ch_pews", KIND, "Church pews", "ground",
              "Rows of belian timber church pews with poppy-head carved ends, book shelves and padded kneelers.",
              (_P("length", "Pew length", 3.6, 2.0, 8.0, step=0.2),
               _P("rows", "Rows", 4, 1, 12, step=1, unit="", decimals=0),
               _P("spacing", "Row spacing", 0.95, 0.8, 1.3, step=0.05))),
    ds.Design("ch_communion_rail", KIND, "Communion rail", "ground",
              "Timber communion balustrade with central open gate, turned balusters, newels and padded kneeling step.",
              (_P("width", "Total width", 4.4, 2.0, 16.0, step=0.2),
               _P("height", "Rail height", 0.78, 0.6, 1.0, step=0.02),
               _P("gate", "Gate width", 1.1, 0.6, 2.2))),
    ds.Design("ch_drum_pulpit", KIND, "Drum pulpit", "ground",
              "Octagonal panelled timber drum pulpit on a stone pedestal stem with brass book desk and curved stairs.",
              (_P("diameter", "Drum width", 1.5, 1.0, 2.0), _P("floor_h", "Floor height", 1.2, 0.5, 2.0),
               _P("steps", "Steps", 6, 4, 8, step=1, unit="", decimals=0))),
    ds.Design("ch_stained_glass", KIND, "Stained-glass panel", "facade",
              "Leaded stained-glass wall panel with ruby border, diamond lead came grid and central amber cross medallion.",
              (_P("width", "Width", 1.4, 0.4, 4.0), _P("height", "Height", 2.6, 0.6, 6.0),
               _P("cells", "Grid cells", 6, 3, 12, step=1, unit="", decimals=0))),
    ds.Design("ch_lectern", KIND, "Eagle lectern", "ground",
              "Turned brass lectern column on stepped base and claw feet crowned by a spread-wing eagle holding a bible.",
              (_P("height", "Height", 1.45, 1.0, 1.8, step=0.05), _P("desk", "Wing span", 0.62, 0.4, 0.9, step=0.02),
               _P("steps", "Base steps", 2, 0, 3, step=1, unit="", decimals=0))),
    ds.Design("ch_organ_gallery", KIND, "Organ gallery", "ground",
              "Raised west timber organ gallery on braced belian posts with panelled parapet front and side staircase.",
              (_P("width", "Width", 9.0, 5.0, 18.0, step=0.5), _P("depth", "Depth", 3.5, 2.0, 6.0),
               _P("height", "Floor height", 3.6, 2.5, 6.0),
               _P("posts", "Posts", 4, 2, 6, step=1, unit="", decimals=0))),
    ds.Design("ch_pipe_organ", KIND, "Pipe organ", "ground",
              "Architectural timber pipe organ case with console manuals, round pipe towers, flat bays and gilded shades.",
              (_P("width", "Width", 4.6, 2.0, 8.0), _P("height", "Height", 6.2, 3.0, 10.0),
               _P("towers", "Pipe towers", 3, 1, 5, step=2, unit="", decimals=0),
               _P("pipes", "Flat pipes", 9, 5, 15, step=1, unit="", decimals=0))),
    ds.Design("ch_polygonal_apse", KIND, "Polygonal apse", "ground",
              "Half-polygonal masonry chancel apse with corner buttresses, stained-glass lancets and faceted tiled roof.",
              (_P("width", "Width", 8.0, 5.0, 14.0, step=0.5), _P("height", "Height", 9.0, 5.0, 16.0, step=0.5),
               _P("sides", "Apse sides", 5, 3, 7, step=1, unit="", decimals=0))),
    ds.Design("ch_rib_vault", KIND, "Gothic ribbed vault", "ground",
              "Multi-bay Gothic quadripartite rib-vaulted ceiling with stone shafts, diagonal ribs, bosses and webs.",
              (_P("width", "Span width", 7.0, 4.0, 12.0, step=0.5), _P("bay_len", "Bay length", 5.0, 3.0, 8.0, step=0.5),
               _P("bays", "Bays", 2, 1, 4, step=1, unit="", decimals=0),
               _P("height", "Apex height", 7.5, 4.5, 12.0, step=0.5))),
    ds.Design("ch_tracery_window", KIND, "Tracery window", "wall",
              "Pointed Gothic multi-light window with stone mullions, quatrefoil oculus tracery head and stained glass.",
              (_P("width", "Width", 2.4, 1.4, 5.0), _P("height", "Height", 2.8, 2.0, 8.0),
               _P("depth", "Push in", 0.35, 0.12, 0.8, step=0.05),
               _P("lights", "Lights", 3, 2, 5, step=1, unit="", decimals=0))),
    ds.Design("ch_nave_arcade", KIND, "Pointed nave arcade", "ground",
              "Row of pointed Gothic nave arches on clustered stone piers with capitals, archivolts and clerestory.",
              (_P("span", "Bay span", 4.0, 2.5, 7.0),
               _P("bays", "Bays", 3, 2, 8, step=1, unit="", decimals=0),
               _P("spring", "Spring height", 4.5, 3.0, 8.0), _P("height", "Total height", 8.0, 5.0, 14.0))),
)

BUILDERS = {
    "ch_sanctuary_lamp": _ch_sanctuary_lamp,
    "ch_columbarium": _ch_columbarium,
    "ch_candlesticks": _ch_candlesticks,
    "ch_altar_steps": _ch_altar_steps,
    "ch_baptismal_font": _ch_baptismal_font,
    "ch_chandelier": _ch_chandelier,
    "ch_reredos": _ch_reredos,
    "ch_chancel_arch": _ch_chancel_arch,
    "ch_church_bell": _ch_church_bell,
    "ch_pews": _ch_pews,
    "ch_communion_rail": _ch_communion_rail,
    "ch_drum_pulpit": _ch_drum_pulpit,
    "ch_stained_glass": _ch_stained_glass,
    "ch_lectern": _ch_lectern,
    "ch_organ_gallery": _ch_organ_gallery,
    "ch_pipe_organ": _ch_pipe_organ,
    "ch_polygonal_apse": _ch_polygonal_apse,
    "ch_rib_vault": _ch_rib_vault,
    "ch_tracery_window": _ch_tracery_window,
    "ch_nave_arcade": _ch_nave_arcade,
}

sw.register(
    DESIGNS,
    BUILDERS,
    outlines={
        "ch_chancel_arch": _pointed_outline,
        "ch_tracery_window": _pointed_outline,
    },
    doorlike=("ch_chancel_arch",),
)
