"""Chinese architecture pieces, part 1 (items 1-19): Art Deco pilasters, parapets and sunshades, classical pediments,
cornices and pilasters, vase balustrades, riverside godowns, armchair tombs, ceramic baluster screens, multi-storey
pagodas, Tu Di Gong shrines, scholar rockeries, humpback and zigzag bridges, garden pavilions, covered corridors,
vase-shaped wall openings, and tiled garden walls."""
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
WATER_BLUE = (76, 134, 168)
BRONZE = (118, 94, 58)
VERMILION = (196, 48, 36)
WORDS = {
    CREAM_PLASTER: "cream plaster",
    ROOF_GREY: "grey tiles",
    WATER_BLUE: "water",
    BRONZE: "bronze",
    VERMILION: "vermilion",
}


def _vase_outline(w: float, h: float) -> np.ndarray:
    return g.arch_outline(w, h, "vase", n=28)


# =========================================================================== 1. Art Deco stepped pilaster
def _art_deco_pilaster(m: ds._Mesh, v):
    w, h, reeds, fin = v["width"], v["height"], int(round(v["reeds"])), v["finial"]
    d = max(0.08, min(0.24, w * 0.24))
    hw = w / 2.0
    # Stepped granite base plinth
    m.add(sw.GRANITE, *g.box(-hw * 1.12, -d * 1.25, 0.0, hw * 1.12, 0.0, 0.22), piece="plinth")
    m.add(sw.LIME_WHITE, *g.box(-hw * 1.06, -d * 1.12, 0.22, hw * 1.06, 0.0, 0.36), piece="base band")
    # Main flat pilaster shaft
    cap_z = h - 0.42
    m.add(CREAM_PLASTER, *g.box(-hw, -d, 0.36, hw, 0.0, cap_z), piece="shaft")
    # Vertical streamlined reeds
    if reeds > 0:
        span = w * 0.72
        rw = min(0.045, span / (reeds * 2.4))
        for i in range(reeds):
            rx = 0.0 if reeds == 1 else -span / 2.0 + span * i / (reeds - 1)
            m.add(sw.LIME_WHITE, *g.box(rx - rw, -d - 0.035, 0.42, rx + rw, -d + 0.005, cap_z - 0.04), piece="reeds")
    # Streamlined stepped Art Deco capital bands
    for k in range(3):
        f = 1.0 + 0.07 * (k + 1)
        z0 = cap_z + k * 0.14
        m.add(sw.LIME_WHITE, *g.box(-hw * f, -d * (1.0 + 0.12 * (k + 1)), z0, hw * f, 0.0, z0 + 0.12), piece="capital")
    # Stepped ziggurat finial above parapet
    if fin > 0.02:
        tiers = 3
        tz0 = h
        for k in range(tiers):
            sc = 1.0 - 0.26 * k
            th = fin / tiers
            m.add(CREAM_PLASTER, *g.box(-hw * sc, -d * (0.95 - 0.12 * k), tz0, hw * sc, 0.0, tz0 + th), piece="finial")
            m.add(sw.GOLD, *g.box(-hw * sc * 0.65, -d * (0.95 - 0.12 * k) - 0.02, tz0 + th * 0.35,
                                  hw * sc * 0.65, -d * (0.95 - 0.12 * k) + 0.01, tz0 + th * 0.65), piece="trim")
            tz0 += th


# =========================================================================== 2. Art Deco stepped parapet with date panel
def _art_deco_parapet(m: ds._Mesh, v):
    w, h, tiers, d = v["width"], v["height"], int(round(v["tiers"])), v["depth"]
    hw = w / 2.0
    # Lower cornice ledge
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.08, -d - 0.08, 0.0, hw + 0.08, 0.0, 0.14), piece="ledge")
    # Stepped ziggurat parapet tiers
    base_h = h * 0.42
    m.add(CREAM_PLASTER, *g.box(-hw, -d, 0.14, hw, 0.0, base_h), piece="parapet")
    step_h = (h - base_h) / max(1, tiers)
    for k in range(tiers):
        frac = 1.0 - 0.68 * ((k + 1) / (tiers + 0.5))
        tw = hw * frac
        z0 = base_h + k * step_h
        z1 = z0 + step_h
        m.add(CREAM_PLASTER, *g.box(-tw, -d, z0, tw, 0.0, z1), piece="parapet")
        m.add(sw.LIME_WHITE, *g.box(-tw - 0.03, -d - 0.04, z1 - 0.06, tw + 0.03, 0.0, z1 + 0.02), piece="coping")
    # Speed-line horizontal ribs on flanking wings
    for k in range(3):
        rz = 0.18 + (base_h - 0.24) * (k + 0.5) / 3.0
        m.add(sw.GLAZED_GREEN, *g.box(-hw * 0.94, -d - 0.035, rz - 0.02, -hw * 0.28, -d + 0.005, rz + 0.02),
              piece="speed lines")
        m.add(sw.GLAZED_GREEN, *g.box(hw * 0.28, -d - 0.035, rz - 0.02, hw * 0.94, -d + 0.005, rz + 0.02),
              piece="speed lines")
    # Centre date panel + sunburst motif
    pw, ph = min(w * 0.34, 1.3), min(h * 0.44, 0.65)
    pz0 = max(0.2, h * 0.36)
    m.add(sw.LIME_WHITE, *g.box(-pw / 2.0, -d - 0.06, pz0, pw / 2.0, -d + 0.01, pz0 + ph), piece="date frame")
    m.add(sw.TERRACOTTA, *g.box(-pw * 0.42, -d - 0.07, pz0 + 0.06, pw * 0.42, -d - 0.02, pz0 + ph - 0.06),
          piece="date panel")
    # Raised numerals bar & sunburst rays above
    for idx in range(4):
        nx = -pw * 0.30 + pw * 0.20 * idx
        m.add(sw.GOLD, *g.box(nx - 0.035, -d - 0.095, pz0 + 0.12, nx + 0.035, -d - 0.06, pz0 + ph - 0.12),
              piece="year relief")
    sun_z = pz0 + ph + 0.04
    ray_r = min(pw * 0.42, max(0.14, h - sun_z - 0.04))
    if ray_r > 0.08:
        for k in range(7):
            ang = math.radians(15 + 150 * k / 6.0)
            p0 = (0.0, -d - 0.04, sun_z)
            p1 = (ray_r * math.cos(ang), -d - 0.04, sun_z + ray_r * math.sin(ang))
            m.add(sw.GOLD, *g.cyl(p0, p1, 0.018, 0.010, n=6), piece="sunburst")


# =========================================================================== 3. Modernist sunshade hoods and fins
def _sunshade_hood(m: ds._Mesh, v):
    w, d, fh, fins, ang = v["width"], v["depth"], v["fin_h"], int(round(v["fins"])), math.radians(v["angle"])
    hw = w / 2.0
    thick = 0.11
    # Stepped Art Deco eyebrow horizontal hood slab with fluted front lip (all y <= 0)
    prof = Polygon([(0.0, 0.0), (-d, 0.0), (-d - 0.05, thick * 0.55), (-d * 0.90, thick), (0.0, thick)])
    g.add_poly_x(m, sw.LIME_WHITE, prof, -hw - 0.05, hw + 0.05, piece="hood")
    m.add(CREAM_PLASTER, *g.box(-hw - 0.08, -d * 0.85, thick, hw + 0.08, 0.0, thick + 0.055), piece="hood crown")
    # Underside return sill / lower shelf with moulded corbel brackets
    m.add(CREAM_PLASTER, *g.box(-hw - 0.04, -d * 0.78, -fh, hw + 0.04, 0.0, -fh + 0.08), piece="sill")
    for sx in (-1.0, 1.0):
        bx = sx * (hw - 0.06)
        m.add(sw.LIME_WHITE, *g.box(bx - 0.05, -d * 0.72, -fh - 0.14, bx + 0.05, 0.0, -fh), piece="sill brackets")
    # Vertical concrete sun-breaker fins (angled) + horizontal intermediate shading blades
    fin_t = 0.045
    fin_d = d * 0.86
    dx_ang = math.sin(ang) * fin_d * 0.4
    nf = max(2, fins)
    for i in range(nf):
        fx = -hw + 0.05 + (w - 0.10) * i / max(1, nf - 1)
        poly_xy = Polygon([
            (fx - fin_t, 0.0), (fx + fin_t, 0.0),
            (fx + dx_ang + fin_t * 0.8, -fin_d), (fx + dx_ang - fin_t * 0.8, -fin_d),
        ])
        g.add_poly_z(m, sw.LIME_WHITE, poly_xy, -fh + 0.08, 0.0, piece="fins")
    # Horizontal mid-level louver blade tying the sun-breaker fins together
    if fh > 0.35:
        m.add(CREAM_PLASTER, *g.box(-hw + 0.04, -fin_d * 0.82, -fh * 0.48 - 0.02,
                                    hw - 0.04, -fin_d * 0.20, -fh * 0.48 + 0.02), piece="mid louvre")
    # Painted Art Deco fascia accent strip & fluted speed-line ribs along hood front
    m.add(sw.GLAZED_GREEN, *g.box(-hw - 0.05, -d - 0.055, 0.02, hw + 0.05, -d - 0.01, thick - 0.02), piece="fascia")
    m.add(sw.GOLD, *g.box(-hw - 0.06, -d - 0.062, thick * 0.45, hw + 0.06, -d - 0.042, thick * 0.62), piece="deco trim")


# =========================================================================== 4. Pediment (triangular, segmental or broken)
def _pediment(m: ds._Mesh, v):
    w, h, d, style = v["width"], v["height"], v["depth"], int(round(v["style"]))
    hw = w / 2.0
    # Level bottom cornice + dentils
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.08, -d, 0.0, hw + 0.08, 0.0, 0.12), piece="cornice")
    nd = max(4, int(round(w / 0.16)))
    for i in range(nd):
        dx = -hw + 0.08 + (w - 0.16) * i / max(1, nd - 1)
        m.add(CREAM_PLASTER, *g.box(dx - 0.03, -d * 0.8, -0.07, dx + 0.03, -0.01, 0.0), piece="dentils")
    if style == 1:  # Segmental arch pediment
        ts = np.linspace(0.0, math.pi, 19)
        outer = [(hw * math.cos(a), 0.12 + h * math.sin(a)) for a in ts]
        tymp = Polygon([(-hw * 0.9, 0.12), (hw * 0.9, 0.12)] +
                       [(hw * 0.9 * math.cos(a), 0.12 + h * 0.82 * math.sin(a)) for a in ts])
        g.add_poly_y(m, CREAM_PLASTER, tymp, -d * 0.55, 0.0, piece="tympanum")
        ring_poly = Polygon([(-hw, 0.12), (hw, 0.12)] + outer).difference(tymp)
        g.add_poly_y(m, sw.LIME_WHITE, ring_poly, -d, 0.0, piece="raking cornice")
    elif style == 2:  # Broken pediment with central urn
        gap = hw * 0.28
        for sgn in (-1.0, 1.0):
            x_out = sgn * hw
            x_in = sgn * gap
            z_in = 0.12 + h * (1.0 - gap / hw)
            poly = Polygon([(x_out, 0.12), (x_in, 0.12), (x_in, z_in), (x_out, 0.12 + 0.14)])
            g.add_poly_y(m, CREAM_PLASTER, poly, -d * 0.55, 0.0, piece="tympanum")
            rake = Polygon([(x_out, 0.12), (x_in, z_in), (x_in, z_in + 0.13), (x_out, 0.25)])
            g.add_poly_y(m, sw.LIME_WHITE, rake, -d, 0.0, piece="raking cornice")
        # Central finial urn on plinth
        m.add(sw.LIME_WHITE, *g.box(-gap * 0.55, -d * 0.8, 0.12, gap * 0.55, 0.0, 0.12 + h * 0.38), piece="pedestal")
        ur = min(gap * 0.45, d * 0.36)
        uh = h * 0.62
        prof = [(0.0, 0.0), (ur * 0.6, 0.0), (ur * 0.4, uh * 0.22), (ur, uh * 0.55),
                (ur * 0.55, uh * 0.8), (ur * 0.7, uh * 0.9), (0.0, uh)]
        m.add(sw.GOLD, *g.lathe(prof, n=16, cx=0.0, cy=-d * 0.42, cz=0.12 + h * 0.38), piece="finial urn")
    else:  # Triangular pediment
        tymp = Polygon([(-hw * 0.88, 0.12), (hw * 0.88, 0.12), (0.0, 0.12 + h * 0.82)])
        g.add_poly_y(m, CREAM_PLASTER, tymp, -d * 0.55, 0.0, piece="tympanum")
        outer = Polygon([(-hw - 0.06, 0.12), (hw + 0.06, 0.12), (0.0, 0.12 + h + 0.12)])
        g.add_poly_y(m, sw.LIME_WHITE, outer.difference(tymp), -d, 0.0, piece="raking cornice")
        # Central rosette medallion in tympanum
        rad = min(h * 0.24, hw * 0.22)
        if rad > 0.05:
            m.add(sw.GOLD, *g.cyl((0.0, -d * 0.55, 0.12 + h * 0.35), (0.0, -d * 0.72, 0.12 + h * 0.35), rad, rad * 0.85, n=14),
                  piece="medallion")


# =========================================================================== 5. Classical cornice / entablature with dentils
def _classical_cornice(m: ds._Mesh, v):
    w, h, d, nd = v["width"], v["height"], v["depth"], int(round(v["dentils"]))
    hw = w / 2.0
    # Architrave (lower 25%)
    z1 = h * 0.24
    m.add(CREAM_PLASTER, *g.box(-hw, -d * 0.38, 0.0, hw, 0.0, z1 * 0.55), piece="architrave")
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.02, -d * 0.48, z1 * 0.55, hw + 0.02, 0.0, z1), piece="architrave cap")
    # Frieze (middle 40%)
    z2 = h * 0.64
    m.add(CREAM_PLASTER, *g.box(-hw, -d * 0.34, z1, hw, 0.0, z2), piece="frieze")
    # Dentil row under corona
    z3 = h * 0.78
    dw = (w - 0.08) / max(4, nd * 1.9)
    for i in range(max(4, nd)):
        dx = -hw + 0.06 + (w - 0.12) * i / max(1, nd - 1)
        m.add(sw.LIME_WHITE, *g.box(dx - dw * 0.5, -d * 0.72, z2, dx + dw * 0.5, -d * 0.25, z3), piece="dentils")
    # Projecting moulded cornice (bed, corona, cyma)
    prof = Polygon([
        (0.0, z2), (-d * 0.45, z2), (-d * 0.65, z3), (-d * 0.92, z3 + (h - z3) * 0.4),
        (-d, h - 0.03), (-d, h), (0.0, h),
    ])
    g.add_poly_x(m, sw.LIME_WHITE, prof, -hw - 0.06, hw + 0.06, piece="cornice")


# =========================================================================== 6. Pilaster (flat wall column)
def _wall_pilaster(m: ds._Mesh, v):
    w, h, d, flutes = v["width"], v["height"], v["depth"], int(round(v["flutes"]))
    hw = w / 2.0
    base_h = min(0.45, h * 0.14)
    cap_h = min(0.42, h * 0.13)
    # Moulded plinth + torus base
    m.add(sw.GRANITE, *g.box(-hw * 1.14, -d * 1.35, 0.0, hw * 1.14, 0.0, base_h * 0.55), piece="plinth")
    m.add(sw.LIME_WHITE, *g.box(-hw * 1.07, -d * 1.18, base_h * 0.55, hw * 1.07, 0.0, base_h), piece="base moulding")
    # Shaft + flutes (raised fillets between flutes)
    z0, z1 = base_h, h - cap_h
    m.add(CREAM_PLASTER, *g.box(-hw, -d * 0.85, z0, hw, 0.0, z1), piece="shaft")
    if flutes > 0:
        span = w * 0.82
        rib_w = span / (flutes * 2.5)
        for i in range(flutes + 1):
            rx = -span / 2.0 + span * i / flutes
            m.add(sw.LIME_WHITE, *g.box(rx - rib_w * 0.5, -d, z0 + 0.04, rx + rib_w * 0.5, -d * 0.82, z1 - 0.04),
                  piece="flute ribs")
    # Capital: necking astragal, echinus, Ionic corner volutes, abacus
    m.add(sw.LIME_WHITE, *g.box(-hw * 1.05, -d * 1.12, z1, hw * 1.05, 0.0, z1 + cap_h * 0.22), piece="necking")
    m.add(CREAM_PLASTER, *g.box(-hw * 1.08, -d * 1.20, z1 + cap_h * 0.22, hw * 1.08, 0.0, z1 + cap_h * 0.72), piece="capital")
    vr = min(cap_h * 0.26, w * 0.18)
    for sx in (-1.0, 1.0):
        m.add(sw.GOLD, *g.cyl((sx * hw * 0.96, -d * 1.28, z1 + cap_h * 0.50),
                              (sx * hw * 0.96, -d * 0.20, z1 + cap_h * 0.50), vr, vr, n=12), piece="volutes")
    m.add(sw.LIME_WHITE, *g.box(-hw * 1.18, -d * 1.38, z1 + cap_h * 0.72, hw * 1.18, 0.0, h), piece="abacus")


# =========================================================================== 7. Vase baluster balustrade
def _vase_balustrade(m: ds._Mesh, v):
    L, h, sp, piers = v["length"], v["height"], v["spacing"], int(round(v["piers"]))
    hl = L / 2.0
    plinth_h = 0.14
    rail_h = 0.10
    bh = max(0.24, h - plinth_h - rail_h)
    # Bottom plinth & moulded top handrail
    m.add(sw.GRANITE, *g.box(-hl, -0.11, 0.0, hl, 0.11, plinth_h), piece="plinth")
    m.add(sw.LIME_WHITE, *g.box(-hl - 0.04, -0.12, h - rail_h, hl + 0.04, 0.12, h - 0.02), piece="handrail")
    m.add(CREAM_PLASTER, *g.box(-hl - 0.06, -0.135, h - 0.035, hl + 0.06, 0.135, h), piece="handrail cap")
    # Piers along length
    pier_xs = [-hl + L * i / max(1, piers - 1) for i in range(max(2, piers))]
    pw = 0.22
    for px in pier_xs:
        m.add(CREAM_PLASTER, *g.box(px - pw / 2, -pw / 2, 0.0, px + pw / 2, pw / 2, h + 0.04), piece="piers")
        m.add(sw.LIME_WHITE, *g.box(px - pw * 0.62, -pw * 0.62, h + 0.04, px + pw * 0.62, pw * 0.62, h + 0.11),
              piece="pier caps")
    # Turned vase balusters in each bay
    br = min(0.072, sp * 0.34)
    prof = [(0.0, 0.0), (br * 0.82, 0.0), (br * 0.82, bh * 0.10), (br * 0.45, bh * 0.20),
            (br, bh * 0.40), (br * 0.72, bh * 0.62), (br * 0.42, bh * 0.78),
            (br * 0.78, bh * 0.90), (br * 0.78, bh), (0.0, bh)]
    for i in range(len(pier_xs) - 1):
        xa, xb = pier_xs[i] + pw * 0.6, pier_xs[i + 1] - pw * 0.6
        span = xb - xa
        if span < sp * 0.5:
            continue
        nb = max(1, int(round(span / sp)))
        for k in range(nb):
            bx = xa + span * (k + 0.5) / nb
            m.add(sw.LIME_WHITE, *g.lathe(prof, n=12, cx=bx, cy=0.0, cz=plinth_h), piece="balusters")


# =========================================================================== 8. Riverside godown (warehouse)
def _riverside_godown(m: ds._Mesh, v):
    L, d, eave, bays = v["length"], v["depth"], v["eave"], int(round(v["bays"]))
    hl, hd = L / 2.0, d / 2.0
    # Granite foundation plinth & walls
    m.add(sw.GRANITE, *g.box(-hl - 0.15, -hd - 0.15, 0.0, hl + 0.15, hd + 0.15, 0.45), piece="plinth")
    m.add(CREAM_PLASTER, *g.box(-hl, -hd, 0.45, hl, hd, eave), piece="walls")
    # Gable triangles at ends
    pitch = 22.0
    rise = (d / 2.0) * math.tan(math.radians(pitch))
    gable_poly = Polygon([(-hd, eave), (hd, eave), (0.0, eave + rise)])
    g.add_poly_x(m, CREAM_PLASTER, gable_poly, -hl, -hl + 0.35, piece="gable walls")
    g.add_poly_x(m, CREAM_PLASTER, gable_poly, hl - 0.35, hl, piece="gable walls")
    # Structural pilasters & high clerestory louvres per bay
    for i in range(bays + 1):
        px = -hl + L * i / bays
        for sy in (-1.0, 1.0):
            m.add(sw.LIME_WHITE, *g.box(px - 0.18, sy * (hd + 0.06), 0.45, px + 0.18, sy * (hd - 0.02), eave),
                  piece="pilasters")
    # Loading bay double doors & overhanging hood on front (-y)
    bay_w = L / bays
    for i in range(bays):
        cx = -hl + bay_w * (i + 0.5)
        dw = min(bay_w * 0.55, 2.2)
        dh = min(eave * 0.62, 2.9)
        m.add(sw.BELIAN, *g.box(cx - dw / 2, -hd - 0.06, 0.45, cx + dw / 2, -hd + 0.02, 0.45 + dh), piece="doors")
        m.add(sw.TIMBER_LIGHT, *g.box(cx - 0.03, -hd - 0.08, 0.45, cx + 0.03, -hd - 0.04, 0.45 + dh), piece="door stile")
        # Clerestory vent above door
        vw = dw * 0.72
        m.add(sw.CAST_IRON, *g.box(cx - vw / 2, -hd - 0.05, eave - 0.95, cx + vw / 2, -hd + 0.01, eave - 0.35),
              piece="clerestory vents")
    # Front loading canopy hood
    m.add(sw.TERRACOTTA, *g.obox((0.0, -hd - 0.65, min(eave - 0.75, 3.65)),
                                 (hl + 0.2, 0.0, 0.0), (0.0, 0.70, -0.18), (0.0, 0.02, 0.05)), piece="loading hood")
    # Main wide gable roof
    top_z = g.add_gable_roof(m, sw.TERRACOTTA, 0.0, 0.0, eave, L, d, pitch, thick=0.14, overhang=0.55,
                             ridge_along_x=True, piece="main roof")
    # Raised ventilation jack-roof along ridge
    jr_l = L * 0.72
    jr_w = min(2.4, d * 0.24)
    jr_z0 = top_z - 0.08
    jr_h = 0.62
    for i in range(max(3, bays + 1)):
        px = -jr_l / 2.0 + jr_l * i / max(2, bays)
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *g.box(px - 0.05, sy * jr_w * 0.42 - 0.05, jr_z0,
                                    px + 0.05, sy * jr_w * 0.42 + 0.05, jr_z0 + jr_h), piece="jack posts")
    g.add_gable_roof(m, ROOF_GREY, 0.0, 0.0, jr_z0 + jr_h, jr_l, jr_w, 24.0, thick=0.09, overhang=0.28,
                     ridge_along_x=True, piece="jack roof")


# =========================================================================== 9. Chinese armchair tomb (omega grave)
def _armchair_tomb(m: ds._Mesh, v):
    w, d, wh, tiers = v["width"], v["depth"], v["wall_h"], int(round(v["tiers"]))
    hw, hd = w / 2.0, d / 2.0
    # Stepped granite forecourt terrace
    m.add(sw.GRANITE, *g.box(-hw, -hd, 0.0, hw, hd * 0.85, 0.16), piece="terrace")
    # Curved horseshoe back wall (omega shape)
    r_out = hw * 0.88
    r_in = r_out - 0.28
    cy = hd * 0.18
    ang_s = np.linspace(-math.radians(20), math.pi + math.radians(20), 22)
    outer_pts = [(r_out * math.cos(a), cy + r_out * math.sin(a)) for a in ang_s]
    inner_pts = [(r_in * math.cos(a), cy + r_in * math.sin(a)) for a in reversed(ang_s)]
    wall_poly = orient(Polygon(outer_pts + inner_pts).buffer(0), 1.0)
    g.add_poly_z(m, sw.LIME_WHITE, wall_poly, 0.16, 0.16 + wh, piece="back wall")
    g.add_poly_z(m, sw.GRANITE, wall_poly.buffer(0.04), 0.16 + wh, 0.16 + wh + 0.10, piece="wall coping")
    # Stepping forward embracing arms (1-3 tiers)
    arm_len = (cy - (-hd + 0.25)) / max(1, tiers)
    for k in range(tiers):
        ah = max(0.32, wh * (1.0 - 0.25 * (k + 1)))
        ya = cy - k * arm_len
        yb = ya - arm_len
        ax_out = hw * (0.86 + 0.05 * k)
        for sx in (-1.0, 1.0):
            x0, x1 = sorted((sx * ax_out, sx * (ax_out - 0.24)))
            m.add(sw.LIME_WHITE, *g.box(x0, yb, 0.16, x1, ya, 0.16 + ah), piece="arm walls")
            m.add(sw.GRANITE, *g.box(x0 - 0.03, yb - 0.03, 0.16 + ah, x1 + 0.03, ya + 0.03, 0.16 + ah + 0.08),
                  piece="arm coping")
            # Pier post at each step
            m.add(sw.GRANITE, *g.box(x0 - 0.04, yb - 0.10, 0.16, x1 + 0.04, yb + 0.10, 0.16 + ah + 0.22),
                  piece="arm piers")
    # Turtle-back earth mound inside the horseshoe
    mr = r_in * 0.82
    mh = wh * 0.72
    prof = [(0.0, 0.0), (mr, 0.0)] + [(mr * math.cos(t), mh * math.sin(t)) for t in np.linspace(0.0, math.pi / 2, 10)]
    m.add(ds.LEAF_DARK, *g.lathe(prof, n=20, cx=0.0, cy=cy + mr * 0.18, cz=0.16), piece="mound")
    # Carved granite tombstone stele + shoulder crown
    sy = cy - mr * 0.42
    sw_w = min(1.0, w * 0.24)
    sh = wh * 0.92
    m.add(sw.GRANITE, *g.box(-sw_w / 2, sy - 0.12, 0.16, sw_w / 2, sy + 0.12, 0.16 + sh), piece="stele")
    m.add(sw.MOTIF_RED, *g.box(-sw_w * 0.34, sy - 0.135, 0.32, sw_w * 0.34, sy - 0.11, 0.16 + sh - 0.14),
          piece="inscription")
    # Curved stele shoulder cap
    cap_poly = Polygon([(-sw_w * 0.65, 0.16 + sh), (sw_w * 0.65, 0.16 + sh),
                        (sw_w * 0.45, 0.16 + sh + 0.18), (0.0, 0.16 + sh + 0.28), (-sw_w * 0.45, 0.16 + sh + 0.18)])
    g.add_poly_y(m, sw.GRANITE, cap_poly, sy - 0.16, sy + 0.16, piece="stele cap")
    # Offering altar slab in front of stele
    m.add(sw.GRANITE, *g.box(-sw_w * 0.65, sy - 0.68, 0.16, sw_w * 0.65, sy - 0.26, 0.56), piece="altar")


# =========================================================================== 10. Glazed ceramic baluster screen
def _ceramic_baluster_screen(m: ds._Mesh, v):
    w, h, d, nb = v["width"], v["height"], v["depth"], int(round(v["balusters"]))
    hw = w / 2.0
    plinth_h = min(0.16, h * 0.22)
    cap_h = min(0.11, h * 0.15)
    bh = max(0.18, h - plinth_h - cap_h)
    # Base plinth, top coping & end piers
    m.add(CREAM_PLASTER, *g.box(-hw, -d, 0.0, hw, 0.0, plinth_h), piece="plinth")
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.04, -d - 0.04, h - cap_h, hw + 0.04, 0.0, h), piece="coping")
    pw = min(0.18, w * 0.14)
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * hw, sx * (hw - pw)))
        m.add(CREAM_PLASTER, *g.box(x0, -d - 0.02, 0.0, x1, 0.0, h + 0.04), piece="end piers")
    # Green glazed ceramic bamboo/vase balusters with joint rings
    span = w - 2.0 * pw - 0.06
    br = min(0.055, d * 0.36, span / max(2, nb * 2.4))
    prof = [(0.0, 0.0), (br * 0.9, 0.0), (br * 0.72, bh * 0.15), (br * 1.05, bh * 0.30),
            (br * 0.68, bh * 0.46), (br * 1.08, bh * 0.50), (br * 0.68, bh * 0.54),
            (br * 1.05, bh * 0.72), (br * 0.72, bh * 0.88), (br * 0.9, bh), (0.0, bh)]
    for i in range(max(2, nb)):
        bx = -span / 2.0 + span * (i + 0.5) / max(2, nb)
        m.add(sw.GLAZED_GREEN, *g.lathe(prof, n=12, cx=bx, cy=-d * 0.5, cz=plinth_h), piece="ceramic balusters")


# =========================================================================== 11. Multi-storey Chinese pagoda
def _pagoda(m: ds._Mesh, v):
    w, h, storeys, sides = v["width"], v["height"], int(round(v["storeys"])), int(round(v["sides"]))
    sides = max(4, sides)
    base_r = w / 2.0
    plinth_h = min(1.4, h * 0.08)
    spire_h = min(2.8, h * 0.14)
    body_h = h - plinth_h - spire_h
    # Stepped granite terrace base with carved marble balustrade collar
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, plinth_h * 0.55, base_r * 1.28, base_r * 1.24, n=sides), piece="terrace")
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, plinth_h * 0.55, plinth_h, base_r * 1.12, base_r * 1.08, n=sides), piece="plinth")
    m.add(sw.LIME_WHITE, *g.prism_n(0.0, 0.0, plinth_h, plinth_h + 0.16, base_r * 1.10, base_r * 1.10, n=sides),
          piece="plinth coping")
    # Stacked tapering storeys
    z = plinth_h + 0.08
    total_wt = sum(0.92 ** k for k in range(storeys))
    for k in range(storeys):
        frac = k / max(1, storeys - 1)
        r = base_r * (1.0 - 0.38 * frac)
        sh = body_h * (0.92 ** k) / total_wt
        wall_h = sh * 0.66
        eave_h = sh * 0.34
        # White stucco storey core
        m.add(sw.LIME_WHITE, *g.prism_n(0.0, 0.0, z, z + wall_h, r * 0.84, r * 0.82, n=sides), piece="walls")
        # Red lacquer corner columns & perimeter balcony rails around each storey
        rail_h = min(0.55, wall_h * 0.36)
        c_pts = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides + math.pi / sides
            cx, cy = r * 0.94 * math.cos(ang), r * 0.94 * math.sin(ang)
            c_pts.append((cx, cy))
            m.add(sw.LACQUER_RED, *g.cyl((cx, cy, z), (cx, cy, z + wall_h), max(0.05, r * 0.048), n=8),
                  piece="columns")
        for s in range(sides):
            p0, p1 = c_pts[s], c_pts[(s + 1) % sides]
            m.add(sw.LACQUER_RED, *g.cyl((p0[0], p0[1], z + rail_h), (p1[0], p1[1], z + rail_h),
                                         max(0.032, r * 0.026), n=6), piece="balcony rails")
            m.add(sw.LACQUER_RED, *g.cyl((p0[0], p0[1], z + wall_h - 0.08), (p1[0], p1[1], z + wall_h - 0.08),
                                         max(0.04, r * 0.034), n=6), piece="eave beams")
        # Framed arched dark openings with gilded lintels on cardinal faces
        for ang_deg in (0.0, 90.0, 180.0, 270.0):
            ang = math.radians(ang_deg)
            ca, sa = math.cos(ang), math.sin(ang)
            wx, wy = r * 0.83 * ca, r * 0.83 * sa
            m.add(sw.BELIAN, *g.cyl((wx, wy, z + wall_h * 0.18), (wx, wy, z + wall_h * 0.72),
                                    max(0.09, r * 0.14), max(0.09, r * 0.14), n=8), piece="openings")
            m.add(sw.GOLD, *g.obox((r * 0.86 * ca, r * 0.86 * sa, z + wall_h * 0.76),
                                   (-sa * max(0.12, r * 0.18), ca * max(0.12, r * 0.18), 0),
                                   (ca * 0.05, sa * 0.05, 0), (0, 0, max(0.04, wall_h * 0.06))),
                  piece="window lintels")
        # Upturned curved polygonal eave roof
        roof_r = r * 1.28
        g.add_curved_pyramidal_roof(m, sw.GLAZED_GREEN, 0.0, 0.0, z + wall_h - 0.05,
                                    roof_r, eave_h + 0.18, sides=sides, curve=0.38, up=min(0.16, eave_h * 0.28),
                                    piece="eave roofs")
        # Raised yellow hip ridges, upturned corner eave tips & hanging golden wind-bells
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides + math.pi / sides
            ca, sa = math.cos(ang), math.sin(ang)
            p_in = (r * 0.84 * ca, r * 0.84 * sa, z + wall_h + eave_h + 0.04)
            p0 = (roof_r * 0.94 * ca, roof_r * 0.94 * sa, z + wall_h)
            p1 = (roof_r * 1.10 * ca, roof_r * 1.10 * sa, z + wall_h + min(0.28, eave_h * 0.48))
            m.add(sw.GLAZED_YELLOW, *g.cyl(p_in, p0, max(0.03, r * 0.025), max(0.035, r * 0.03), n=6),
                  piece="hip ridges")
            m.add(sw.GLAZED_YELLOW, *g.cyl(p0, p1, 0.042, 0.014, n=6), piece="eave tips")
            # Hanging brass wind-bell beneath each corner tip
            m.add(sw.GOLD, *g.prism_n(p1[0], p1[1], p1[2] - 0.22, p1[2] - 0.04,
                                      max(0.03, r * 0.03), max(0.014, r * 0.012), n=6), piece="wind bells")
        z += sh
    # Top spire finial (octagonal lotus base + stacked sacred rings + gourd pearl)
    r_top = base_r * 0.30
    m.add(sw.GLAZED_YELLOW, *g.prism_n(0.0, 0.0, z - 0.08, z + spire_h * 0.14, r_top * 0.95, r_top * 0.65, n=sides),
          piece="spire base")
    prof = [(0.0, 0.0), (r_top * 0.68, 0.0), (r_top * 0.42, spire_h * 0.16),
            (r_top * 0.54, spire_h * 0.28), (r_top * 0.22, spire_h * 0.42),
            (r_top * 0.36, spire_h * 0.58), (r_top * 0.14, spire_h * 0.74),
            (r_top * 0.24, spire_h * 0.84), (0.0, spire_h)]
    m.add(sw.GOLD, *g.lathe(prof, n=16, cx=0.0, cy=0.0, cz=z + spire_h * 0.08), piece="spire finial")


# =========================================================================== 12. Earth-god shrine (Tu Di Gong)
def _earth_god_shrine(m: ds._Mesh, v):
    w, h, d, pl = v["width"], v["height"], v["depth"], v["plinth"]
    hw, hd = w / 2.0, d / 2.0
    pl = min(pl, h * 0.52)
    # Granite pedestal plinth + offering shelf
    m.add(sw.GRANITE, *g.box(-hw * 1.06, -hd * 1.06, 0.0, hw * 1.06, hd * 1.06, pl), piece="plinth")
    m.add(sw.GRANITE, *g.box(-hw * 1.12, -hd * 1.25, pl - 0.08, hw * 1.12, hd * 1.10, pl), piece="offering shelf")
    # Red shrine house walls (back + two side walls, open front niche)
    sh_h = (h - pl) * 0.62
    wt = max(0.04, min(0.09, w * 0.10))
    m.add(sw.LACQUER_RED, *g.box(-hw, hd - wt, pl, hw, hd, pl + sh_h), piece="shrine walls")
    m.add(sw.LACQUER_RED, *g.box(-hw, -hd * 0.75, pl, -hw + wt, hd, pl + sh_h), piece="shrine walls")
    m.add(sw.LACQUER_RED, *g.box(hw - wt, -hd * 0.75, pl, hw, hd, pl + sh_h), piece="shrine walls")
    # Front miniature columns & top name lintel
    pr = max(0.025, w * 0.045)
    for sx in (-1.0, 1.0):
        m.add(VERMILION, *g.cyl((sx * (hw - pr), -hd * 0.85, pl), (sx * (hw - pr), -hd * 0.85, pl + sh_h), pr, n=10),
              piece="columns")
    m.add(sw.GOLD, *g.box(-hw * 0.72, -hd * 0.90, pl + sh_h - 0.14, hw * 0.72, -hd * 0.78, pl + sh_h),
          piece="name plaque")
    # Interior gilded deity tablet & mini bronze censer
    m.add(sw.GOLD, *g.box(-hw * 0.34, hd - wt - 0.06, pl + 0.05, hw * 0.34, hd - wt, pl + sh_h * 0.76),
          piece="deity tablet")
    cr = min(0.08, w * 0.11)
    m.add(BRONZE, *g.cyl((0.0, -hd * 0.35, pl), (0.0, -hd * 0.35, pl + cr * 1.5), cr * 0.8, cr, n=12),
          piece="censer")
    # Curved swallowtail tiled roof with ridge pearl
    rf_h = max(0.18, (h - pl) * 0.38)
    top_z = g.add_curved_roof(m, sw.GLAZED_YELLOW, 0.0, 0.0, pl + sh_h - 0.03,
                              w * 1.38, d * 1.38, rf_h * 0.72, curve=0.35, swallowtail=rf_h * 0.28,
                              thick=0.05, nx=8, ny=5, piece="roof")
    m.add(sw.GOLD, *g.cyl((0.0, 0.0, pl + sh_h + rf_h * 0.70), (0.0, 0.0, top_z + 0.08),
                          min(0.06, w * 0.06), min(0.04, w * 0.04), n=10), piece="ridge pearl")


# =========================================================================== 13. Chinese garden rockery (scholar rocks)
def _garden_rockery(m: ds._Mesh, v):
    w, h, d, nrocks = v["width"], v["height"], v["depth"], int(round(v["rocks"]))
    hw, hd = w / 2.0, d / 2.0
    # Shallow stone-rimmed garden pool base
    rim = Polygon([(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]).buffer(0.12)
    inner = sbox(-hw + 0.15, -hd + 0.15, hw - 0.15, hd - 0.15)
    g.add_poly_z(m, sw.GRANITE, rim.difference(inner), 0.0, 0.24, piece="basin rim")
    g.add_poly_z(m, WATER_BLUE, inner, 0.0, 0.16, piece="pond water")
    # Sculpted Taihu scholar rocks (organic twisting lofted peaks)
    rng = np.random.default_rng(88)
    for k in range(max(2, nrocks)):
        if k == 0:
            cx, cy = 0.0, 0.0
            rh = h
            rx, ry = w * 0.24, d * 0.22
        else:
            ang = 2.0 * math.pi * (k - 1) / max(1, nrocks - 1) + 0.35
            dist = 0.52 + 0.22 * rng.random()
            cx = hw * 0.62 * dist * math.cos(ang)
            cy = hd * 0.62 * dist * math.sin(ang)
            rh = h * (0.36 + 0.42 * rng.random())
            rx = w * (0.12 + 0.08 * rng.random())
            ry = d * (0.12 + 0.08 * rng.random())
        # Build an eroded Taihu rock by lofting irregular shifted rings
        rings = []
        n_ang = 10
        angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
        lobes = 0.72 + 0.32 * np.sin(3.0 * angs + k * 1.3) + 0.18 * np.cos(2.0 * angs - k)
        for s in range(7):
            t = s / 6.0
            # Narrower waist in middle, broader dramatic top overhang (classic Taihu silhouette)
            sc = 0.85 - 0.32 * math.sin(t * math.pi) + 0.28 * math.sin(t * math.pi * 1.4)
            if s == 6:
                sc = 0.25
            ox = cx + rx * 0.35 * math.sin(t * 2.6 + k)
            oy = cy + ry * 0.30 * math.cos(t * 2.1 + k)
            zz = 0.12 + (rh - 0.12) * t
            rr = lobes * sc
            rings.append(np.column_stack([ox + rx * rr * np.cos(angs), oy + ry * rr * np.sin(angs), np.full(n_ang, zz)]))
        col = sw.GRANITE if k % 2 == 0 else ds.STONE
        m.add(col, *g.loft(rings, closed=False), piece="scholar rocks" if k % 2 == 0 else "accent rocks")


# =========================================================================== 14. Chinese humpback stone bridge
def _humpback_bridge(m: ds._Mesh, v):
    span, w, rise, steps = v["span"], v["width"], v["rise"], int(round(v["steps"]))
    hs, hw = span / 2.0, w / 2.0
    arch_r = min(hs * 0.64, rise * 0.88)
    deck_thick = 0.26
    # Profile of bridge body in (x, z) with semicircular arch opening underneath
    ts_top = np.linspace(-hs, hs, 21)
    top_curve = [(x, 0.22 + rise * max(0.0, math.cos(math.pi * x / span)) ** 1.35) for x in ts_top]
    ts_arch = np.linspace(0.0, math.pi, 19)
    arch_pts = [(arch_r * math.cos(a), arch_r * math.sin(a)) for a in ts_arch]
    body_pts = [(-hs, 0.0), (-arch_r, 0.0)] + list(reversed(arch_pts)) + [(arch_r, 0.0), (hs, 0.0)] + list(reversed(top_curve))
    body_poly = orient(Polygon(body_pts).buffer(0), 1.0)
    g.add_poly_y(m, sw.GRANITE, body_poly, -hw, hw, piece="bridge arch")
    # Arch ring voussoir trim on front and back faces
    ring_out = [( (arch_r + 0.16) * math.cos(a), (arch_r + 0.16) * math.sin(a)) for a in ts_arch]
    ring_poly = orient(Polygon(ring_out + list(reversed(arch_pts))).buffer(0), 1.0)
    g.add_poly_y(m, sw.LIME_WHITE, ring_poly, -hw - 0.04, -hw + 0.02, piece="arch ring")
    g.add_poly_y(m, sw.LIME_WHITE, ring_poly, hw - 0.02, hw + 0.04, piece="arch ring")
    # Steps running up both sides of the hump
    half_steps = max(3, steps // 2)
    for side in (-1.0, 1.0):
        for i in range(half_steps):
            xa = side * hs * (1.0 - i / half_steps)
            xb = side * hs * (1.0 - (i + 1) / half_steps)
            xm = 0.5 * (xa + xb)
            zt = 0.22 + rise * max(0.0, math.cos(math.pi * xm / span)) ** 1.35
            m.add(ds.STONE, *g.box(min(xa, xb), -hw + 0.14, max(0.0, zt - 0.14),
                                   max(xa, xb), hw - 0.14, zt + 0.04), piece="steps")
    # Curved stone parapet walls + lotus-capped posts along both edges
    para_h = 0.78
    para_top = [(x, z + para_h) for x, z in top_curve]
    para_poly = orient(Polygon(top_curve + list(reversed(para_top))).buffer(0), 1.0)
    for sy in (-1.0, 1.0):
        y0, y1 = sorted((sy * hw, sy * (hw - 0.14)))
        g.add_poly_y(m, sw.LIME_WHITE, para_poly, y0, y1, piece="parapet")
        # Posts at ends, quarter points and crown
        for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
            px = frac * (hs - 0.10)
            pz = 0.22 + rise * max(0.0, math.cos(math.pi * px / span)) ** 1.35
            ym = sy * (hw - 0.07)
            m.add(sw.GRANITE, *g.box(px - 0.10, ym - 0.10, pz, px + 0.10, ym + 0.10, pz + para_h + 0.16),
                  piece="posts")
            m.add(sw.GOLD, *g.cyl((px, ym, pz + para_h + 0.16), (px, ym, pz + para_h + 0.28), 0.08, 0.02, n=8),
                  piece="post finials")


# =========================================================================== 15. Zigzag garden bridge
def _zigzag_bridge(m: ds._Mesh, v):
    segs, slen, w, h = int(round(v["segments"])), v["seg_len"], v["width"], v["height"]
    segs = max(3, segs)
    # Build zigzag centreline waypoints centred around origin
    pts = [np.array([0.0, 0.0])]
    for i in range(segs):
        ang = math.radians(32.0 if i % 2 == 0 else -32.0)
        pts.append(pts[-1] + np.array([slen * math.cos(ang), slen * math.sin(ang)]))
    pts = np.asarray(pts, float)
    pts -= pts.mean(axis=0)
    hw = w / 2.0
    deck_t = 0.14
    # Stone piers under every vertex (paired columns + cross cap)
    for pt in pts:
        m.add(sw.GRANITE, *g.cyl((pt[0], pt[1], 0.0), (pt[0], pt[1], h - deck_t), 0.18, 0.15, n=8), piece="piers")
        m.add(sw.GRANITE, *g.box(pt[0] - hw * 0.85, pt[1] - hw * 0.85, h - deck_t - 0.10,
                                 pt[0] + hw * 0.85, pt[1] + hw * 0.85, h - deck_t), piece="pier caps")
    # Straight deck slabs, kerbs and low posts with red rails per segment
    for i in range(segs):
        p0, p1 = pts[i], pts[i + 1]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        u = d / L
        n = np.array([-u[1], u[0]])
        c = 0.5 * (p0 + p1)
        m.add(ds.STONE, *g.obox((c[0], c[1], h - deck_t * 0.5),
                                (u[0] * (L * 0.5 + hw * 0.35), u[1] * (L * 0.5 + hw * 0.35), 0.0),
                                (n[0] * hw, n[1] * hw, 0.0), (0.0, 0.0, deck_t * 0.5)), piece="deck slabs")
        for sgn in (-1.0, 1.0):
            o = sgn * (hw - 0.07) * n
            # Low stone kerb
            m.add(sw.GRANITE, *g.obox((c[0] + o[0], c[1] + o[1], h + 0.06),
                                      (u[0] * L * 0.5, u[1] * L * 0.5, 0.0),
                                      (n[0] * 0.07, n[1] * 0.07, 0.0), (0.0, 0.0, 0.06)), piece="kerbs")
            # Red lacquer handrail along segment
            m.add(sw.LACQUER_RED, *g.cyl((p0[0] + o[0], p0[1] + o[1], h + 0.62),
                                         (p1[0] + o[0], p1[1] + o[1], h + 0.62), 0.032, n=8), piece="handrails")
            for k in (0.0, 0.5, 1.0):
                q = p0 + d * k + o
                m.add(sw.LACQUER_RED, *g.cyl((q[0], q[1], h), (q[0], q[1], h + 0.68), 0.04, n=8), piece="rail posts")


# =========================================================================== 16. Chinese pavilion (ting)
def _pavilion(m: ds._Mesh, v):
    diam, h, sides, tiers = v["diameter"], v["height"], int(round(v["sides"])), int(round(v["tiers"]))
    sides = max(4, sides)
    r = diam / 2.0
    plinth_h = 0.45
    col_h = h * 0.52
    # Two-step granite terrace base
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, plinth_h * 0.5, r * 1.18, r * 1.18, n=sides), piece="lower plinth")
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, plinth_h * 0.5, plinth_h, r * 1.04, r * 1.04, n=sides), piece="upper plinth")
    # Columns on granite drum bases + meirenkao perimeter bench rails (open on front side)
    col_r = r * 0.88
    pts = []
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides + math.pi / sides
        pts.append((col_r * math.cos(ang), col_r * math.sin(ang)))
    cr = max(0.07, r * 0.048)
    for x, y in pts:
        m.add(sw.GRANITE, *g.cyl((x, y, plinth_h), (x, y, plinth_h + 0.22), cr * 1.65, cr * 1.35, n=10),
              piece="column bases")
        m.add(sw.LACQUER_RED, *g.cyl((x, y, plinth_h + 0.22), (x, y, plinth_h + col_h), cr, cr * 0.94, n=12),
              piece="columns")
    # Perimeter tie beams & bench rails (skip front entry bay)
    for k in range(sides):
        p0, p1 = np.array([pts[k][0], pts[k][1], 0.0]), np.array([pts[(k + 1) % sides][0], pts[(k + 1) % sides][1], 0.0])
        m.add(sw.LACQUER_RED, *g.cyl(p0 + (0, 0, plinth_h + col_h - 0.10), p1 + (0, 0, plinth_h + col_h - 0.10),
                                     cr * 0.9, n=8), piece="tie beams")
        mid_y = 0.5 * (p0[1] + p1[1])
        if mid_y < -col_r * 0.65:  # leave front entrance open
            continue
        # Seat bench + angled backrest rail
        m.add(sw.TIMBER_LIGHT, *g.cyl(p0 + (0, 0, plinth_h + 0.44), p1 + (0, 0, plinth_h + 0.44), 0.09, n=6),
              piece="benches")
        m.add(sw.LACQUER_RED, *g.cyl(p0 + (0, 0, plinth_h + 0.82), p1 + (0, 0, plinth_h + 0.82), 0.04, n=6),
              piece="backrests")
    # 1 or 2 tier curved pyramidal glazed tile roof
    roof_z0 = plinth_h + col_h - 0.06
    roof_h = max(0.8, h - roof_z0 - 0.45)
    if tiers >= 2:
        g.add_curved_pyramidal_roof(m, sw.GLAZED_GREEN, 0.0, 0.0, roof_z0, r * 1.28, roof_h * 0.56,
                                    sides=sides, curve=0.36, up=min(0.14, roof_h * 0.12), piece="lower roof")
        # Upper clerestory drum
        z_mid = roof_z0 + roof_h * 0.38
        m.add(sw.LACQUER_RED, *g.prism_n(0.0, 0.0, z_mid, z_mid + roof_h * 0.24, r * 0.58, r * 0.56, n=sides),
              piece="upper drum")
        top_z = g.add_curved_pyramidal_roof(m, sw.GLAZED_GREEN, 0.0, 0.0, z_mid + roof_h * 0.20,
                                            r * 0.88, roof_h * 0.52, sides=sides, curve=0.40,
                                            up=min(0.12, roof_h * 0.10), piece="upper roof")
    else:
        top_z = g.add_curved_pyramidal_roof(m, sw.GLAZED_GREEN, 0.0, 0.0, roof_z0, r * 1.28, roof_h,
                                            sides=sides, curve=0.38, up=min(0.14, roof_h * 0.12), piece="roof")
    # Gilded gourd finial at peak
    fh = min(0.65, h * 0.14)
    prof = [(0.0, 0.0), (0.14, 0.0), (0.08, fh * 0.25), (0.13, fh * 0.5),
            (0.05, fh * 0.72), (0.08, fh * 0.85), (0.0, fh)]
    m.add(sw.GOLD, *g.lathe(prof, n=14, cx=0.0, cy=0.0, cz=top_z - 0.04), piece="finial")


# =========================================================================== 17. Covered garden corridor (lang)
def _garden_corridor(m: ds._Mesh, v):
    L, w, h, bays = v["length"], v["width"], v["height"], int(round(v["bays"]))
    hl, hw = L / 2.0, w / 2.0
    plinth_h = 0.24
    col_h = h * 0.66
    # Stone floor plinth
    m.add(sw.GRANITE, *g.box(-hl, -hw, 0.0, hl, hw, plinth_h), piece="floor plinth")
    # Columns, stone bases, tie beams & bench rails along both sides
    cr = 0.08
    for i in range(bays + 1):
        px = -hl + 0.18 + (L - 0.36) * i / max(1, bays)
        for sy in (-1.0, 1.0):
            py = sy * (hw - 0.14)
            m.add(sw.GRANITE, *g.cyl((px, py, plinth_h), (px, py, plinth_h + 0.18), cr * 1.5, cr * 1.25, n=10),
                  piece="column bases")
            m.add(sw.LACQUER_RED, *g.cyl((px, py, plinth_h + 0.18), (px, py, plinth_h + col_h), cr, cr * 0.95, n=10),
                  piece="columns")
        # Cross tie beam across walkway
        m.add(sw.LACQUER_RED, *g.box(px - 0.06, -hw + 0.10, plinth_h + col_h - 0.14,
                                     px + 0.06, hw - 0.10, plinth_h + col_h), piece="cross beams")
    # Longitudinal wall plates & meirenkao benches along both sides
    for sy in (-1.0, 1.0):
        py = sy * (hw - 0.14)
        m.add(sw.LACQUER_RED, *g.box(-hl, py - 0.06, plinth_h + col_h - 0.12, hl, py + 0.06, plinth_h + col_h),
              piece="eave beams")
        # Benches & handrails
        m.add(sw.TIMBER_LIGHT, *g.box(-hl + 0.22, py - 0.12, plinth_h + 0.42, hl - 0.22, py + 0.12, plinth_h + 0.49),
              piece="benches")
        m.add(sw.LACQUER_RED, *g.box(-hl + 0.22, py - 0.04, plinth_h + 0.80, hl - 0.22, py + 0.04, plinth_h + 0.86),
              piece="railings")
    # Curved glazed-tile roof with subtle upturned ends
    rf_h = max(0.45, h - plinth_h - col_h)
    g.add_curved_roof(m, sw.GLAZED_GREEN, 0.0, 0.0, plinth_h + col_h - 0.03,
                      L + 0.70, w + 0.85, rf_h * 0.82, curve=0.30, swallowtail=rf_h * 0.18,
                      thick=0.07, nx=max(6, bays + 2), ny=5, piece="roof")
    m.add(sw.LIME_WHITE, *g.box(-hl - 0.35, -0.05, plinth_h + col_h + rf_h * 0.80,
                                hl + 0.35, 0.05, plinth_h + col_h + rf_h * 0.92), piece="ridge")


# =========================================================================== 18. Vase / gourd / leaf-shaped opening
def _vase_opening(m: ds._Mesh, v):
    w, h, d, trim = v["width"], v["height"], v["depth"], v["trim"]
    inner = g.arch_poly(w, h, "vase", n=28)
    outer = inner.buffer(trim, join_style=2).intersection(sbox(-w / 2 - trim, 0.0, w / 2 + trim, h + trim))
    reveal_in = inner.buffer(-0.045, join_style=2)
    # Outer moulded plaster/granite border on front and back of wall
    ring = outer.difference(reveal_in)
    g.add_poly_y(m, sw.LIME_WHITE, ring, -0.045, 0.02, piece="front trim")
    g.add_poly_y(m, sw.LIME_WHITE, ring, d - 0.02, d + 0.03, piece="back trim")
    # Inner reveal lining inside wall thickness
    liner = inner.difference(reveal_in)
    g.add_poly_y(m, CREAM_PLASTER, liner, 0.0, d, piece="reveal lining")
    # Granite threshold step at bottom
    hw_bot = w * 0.36
    m.add(sw.GRANITE, *g.box(-hw_bot, -0.05, 0.0, hw_bot, d + 0.04, 0.08), piece="threshold")


# =========================================================================== 19. Chinese garden wall with tiled coping & leak windows
def _garden_wall(m: ds._Mesh, v):
    L, h, t, nwin = v["length"], v["height"], v["thick"], int(round(v["windows"]))
    hl, ht = L / 2.0, t / 2.0
    plinth_h = 0.32
    coping_z = h - 0.28
    # Granite base plinth
    m.add(sw.GRANITE, *g.box(-hl - 0.04, -ht - 0.04, 0.0, hl + 0.04, ht + 0.04, plinth_h), piece="plinth")
    # Wall elevation with pierced octagonal leak windows cut out
    wall_poly = sbox(-hl, plinth_h, hl, coping_z)
    win_r = min(0.42, (coping_z - plinth_h) * 0.28, (L / max(1, nwin)) * 0.26)
    win_z = plinth_h + (coping_z - plinth_h) * 0.54
    win_xs = [-hl + L * (i + 0.5) / max(1, nwin) for i in range(max(1, nwin))]
    holes = []
    for wx in win_xs:
        oct_pts = [(wx + win_r * math.cos(a), win_z + win_r * math.sin(a))
                   for a in np.linspace(math.pi / 8, 2 * math.pi + math.pi / 8, 8, endpoint=False)]
        holes.append(Polygon(oct_pts))
        # Framed octagonal surround + lattice bars inside leak window
        frame = Polygon(oct_pts).buffer(0.05).difference(Polygon(oct_pts).buffer(-0.02))
        g.add_poly_y(m, sw.GRANITE, frame, -ht - 0.025, ht + 0.025, piece="window frames")
        for ang_d in (0.0, 45.0, 90.0, 135.0):
            rad = math.radians(ang_d)
            p0 = (wx - win_r * 0.92 * math.cos(rad), 0.0, win_z - win_r * 0.92 * math.sin(rad))
            p1 = (wx + win_r * 0.92 * math.cos(rad), 0.0, win_z + win_r * 0.92 * math.sin(rad))
            m.add(sw.GLAZED_GREEN, *g.cyl(p0, p1, 0.018, n=6), piece="window lattice")
        m.add(sw.GLAZED_GREEN, *g.torus((wx, 0.0, win_z), (0.0, 1.0, 0.0), win_r * 0.45, 0.018, n1=14, n2=6),
              piece="window lattice")
    for hp in holes:
        wall_poly = wall_poly.difference(hp)
    g.add_poly_y(m, sw.LIME_WHITE, wall_poly, -ht, ht, piece="plaster wall")
    # Double-slope tiled coping & ridge cap
    g.add_gable_roof(m, ROOF_GREY, 0.0, 0.0, coping_z, L, t + 0.14, 28.0, thick=0.06, overhang=0.14,
                     ridge_along_x=True, piece="tiled coping")
    m.add(sw.LIME_WHITE, *g.box(-hl - 0.12, -0.05, h - 0.06, hl + 0.12, 0.05, h + 0.02), piece="ridge cap")


DESIGNS = (
    ds.Design("cn_art_deco_pilaster", KIND, "Art Deco pilaster", "facade",
              "A flat Art Deco shophouse pilaster with vertical reeds, stepped capital bands and a ziggurat finial.",
              (_P("width", "Width", 0.8, 0.3, 1.2, 0.05), _P("height", "Height", 4.0, 2.0, 8.0, 0.2),
               _P("reeds", "Vertical reeds", 3, 0, 6, 1, "", 0), _P("finial", "Finial height", 0.6, 0.0, 1.5, 0.1))),
    ds.Design("cn_art_deco_parapet", KIND, "Stepped Deco parapet", "facade",
              "A stepped Art Deco shophouse parapet with horizontal speed lines, a centre year panel and sunburst rays.",
              (_P("width", "Width", 4.8, 3.0, 8.0, 0.2), _P("height", "Height", 1.6, 0.8, 3.0, 0.1),
               _P("tiers", "Step tiers", 3, 1, 5, 1, "", 0), _P("depth", "Thickness", 0.28, 0.2, 0.45, 0.02))),
    ds.Design("cn_sunshade_hood", KIND, "Sunshade hood & fins", "facade",
              "A modernist concrete eyebrow sunshade hood with angled vertical fins over a row of shophouse windows.",
              (_P("width", "Width", 3.6, 1.2, 8.0, 0.2), _P("depth", "Hood reach", 0.6, 0.25, 1.0, 0.05),
               _P("fin_h", "Fin height", 1.4, 0.5, 3.0, 0.1), _P("fins", "Vertical fins", 5, 2, 12, 1, "", 0),
               _P("angle", "Fin angle", 15, -45, 45, 5, "°", 0))),
    ds.Design("cn_pediment", KIND, "Classical pediment", "facade",
              "A moulded shophouse gable pediment in triangular, segmental arch or broken style with dentils.",
              (_P("width", "Width", 3.2, 1.0, 10.0, 0.2), _P("height", "Rise", 0.9, 0.3, 2.5, 0.1),
               _P("depth", "Projection", 0.35, 0.15, 0.8, 0.05),
               _P("style", "Style (0 tri, 1 arch, 2 broken)", 0, 0, 2, 1, "", 0))),
    ds.Design("cn_classical_cornice", KIND, "Dentil cornice", "facade",
              "A projecting classical shophouse cornice and entablature with architrave, frieze and dentil row.",
              (_P("width", "Width", 4.0, 1.0, 12.0, 0.2), _P("height", "Height", 0.75, 0.3, 2.0, 0.05),
               _P("depth", "Projection", 0.4, 0.15, 1.0, 0.05), _P("dentils", "Dentils", 16, 4, 40, 1, "", 0))),
    ds.Design("cn_wall_pilaster", KIND, "Wall pilaster", "facade",
              "A flat classical shophouse wall pilaster with granite plinth, fluted shaft and volute capital.",
              (_P("width", "Width", 0.8, 0.3, 1.2, 0.05), _P("height", "Height", 3.6, 1.8, 8.0, 0.2),
               _P("depth", "Projection", 0.18, 0.08, 0.35, 0.02), _P("flutes", "Flutes", 5, 0, 9, 1, "", 0))),
    ds.Design("cn_vase_balustrade", KIND, "Vase baluster rail", "ground",
              "A Straits shophouse balustrade of turned vase balusters between stone piers, plinth and moulded handrail.",
              (_P("length", "Length", 3.0, 1.0, 10.0, 0.2), _P("height", "Height", 0.9, 0.5, 1.3, 0.05),
               _P("spacing", "Baluster spacing", 0.24, 0.14, 0.4, 0.02), _P("piers", "Piers", 2, 2, 6, 1, "", 0))),
    ds.Design("cn_riverside_godown", KIND, "River godown", "ground",
              "A traditional Kuching riverside warehouse with tiled gable roof, ventilation jack-roof and loading bays.",
              (_P("length", "Length", 16.0, 8.0, 36.0, 1.0), _P("depth", "Depth", 10.0, 6.0, 18.0, 0.5),
               _P("eave", "Eave height", 5.0, 3.5, 7.0, 0.2), _P("bays", "Loading bays", 4, 2, 8, 1, "", 0))),
    ds.Design("cn_armchair_tomb", KIND, "Armchair tomb", "ground",
              "A horseshoe-shaped Chinese omega grave with stepped embracing arms, turtle-back mound and granite stele.",
              (_P("width", "Width", 5.5, 3.0, 10.0, 0.5), _P("depth", "Depth", 6.5, 3.5, 12.0, 0.5),
               _P("wall_h", "Back wall height", 1.2, 0.6, 2.0, 0.1), _P("tiers", "Arm steps", 2, 1, 3, 1, "", 0))),
    ds.Design("cn_ceramic_baluster_screen", KIND, "Ceramic balusters", "facade",
              "A low facade parapet screen filled with green-glazed ceramic bamboo-and-vase balusters on a plinth.",
              (_P("width", "Width", 2.4, 0.8, 8.0, 0.2), _P("height", "Height", 0.85, 0.45, 1.2, 0.05),
               _P("depth", "Thickness", 0.22, 0.14, 0.35, 0.02), _P("balusters", "Balusters", 8, 3, 24, 1, "", 0))),
    ds.Design("cn_pagoda", KIND, "Chinese pagoda", "ground",
              "A multi-storey tapering Chinese pagoda with upturned glazed-tile eaves and a gilded spire finial.",
              (_P("width", "Base width", 6.0, 3.5, 12.0, 0.5), _P("height", "Height", 18.0, 8.0, 36.0, 1.0),
               _P("storeys", "Storeys", 5, 3, 9, 1, "", 0), _P("sides", "Sides", 8, 4, 8, 2, "", 0))),
    ds.Design("cn_earth_god_shrine", KIND, "Tu Di Gong shrine", "ground",
              "A miniature red Earth-God shrine house on a granite plinth with swallowtail roof, tablet and censer.",
              (_P("width", "Width", 1.0, 0.4, 2.0, 0.1), _P("height", "Height", 1.8, 0.6, 3.0, 0.1),
               _P("depth", "Depth", 0.8, 0.4, 1.6, 0.1), _P("plinth", "Plinth height", 0.6, 0.1, 1.2, 0.1))),
    ds.Design("cn_garden_rockery", KIND, "Garden rockery", "ground",
              "A cluster of sculpted Taihu scholar limestone rocks set inside a stone-rimmed Chinese garden basin.",
              (_P("width", "Width", 3.2, 1.2, 8.0, 0.2), _P("height", "Peak height", 2.4, 0.8, 5.0, 0.2),
               _P("depth", "Depth", 2.2, 1.0, 6.0, 0.2), _P("rocks", "Rock peaks", 5, 2, 9, 1, "", 0))),
    ds.Design("cn_humpback_bridge", KIND, "Stone arch bridge", "ground",
              "A steep single-arch Chinese humpback stone footbridge with stepped deck and lotus-capped parapet posts.",
              (_P("span", "Span", 6.5, 3.0, 14.0, 0.5), _P("width", "Deck width", 2.2, 1.4, 4.0, 0.2),
               _P("rise", "Arch rise", 2.2, 1.2, 4.5, 0.2), _P("steps", "Total steps", 12, 6, 24, 2, "", 0))),
    ds.Design("cn_zigzag_bridge", KIND, "Zigzag bridge", "ground",
              "A low multi-turn Chinese zigzag garden footbridge on stone piers with red lacquer posts and handrails.",
              (_P("segments", "Segments", 4, 3, 8, 1, "", 0), _P("seg_len", "Segment length", 2.8, 1.8, 5.0, 0.2),
               _P("width", "Deck width", 1.5, 1.0, 2.8, 0.1), _P("height", "Deck height", 0.7, 0.35, 1.2, 0.05))),
    ds.Design("cn_pavilion", KIND, "Garden ting pavilion", "ground",
              "An open polygonal Chinese garden pavilion on a stepped plinth with red columns, benches and curved eaves.",
              (_P("diameter", "Diameter", 4.6, 2.5, 9.0, 0.2), _P("height", "Height", 4.8, 3.0, 8.0, 0.2),
               _P("sides", "Sides", 6, 4, 8, 2, "", 0), _P("tiers", "Roof tiers", 2, 1, 2, 1, "", 0))),
    ds.Design("cn_garden_corridor", KIND, "Covered garden lang", "ground",
              "A roofed Chinese garden walkway with red columns, perimeter bench rails and curved glazed-tile roof.",
              (_P("length", "Length", 9.0, 3.0, 24.0, 0.5), _P("width", "Width", 2.2, 1.5, 3.2, 0.1),
               _P("height", "Height", 3.4, 2.6, 4.5, 0.1), _P("bays", "Column bays", 4, 2, 10, 1, "", 0))),
    ds.Design("cn_vase_opening", KIND, "Vase wall opening", "wall",
              "A vase-shaped Chinese garden wall doorway with moulded plaster surround, inner lining and granite step.",
              (_P("width", "Width", 1.4, 0.8, 2.2, 0.1), _P("height", "Height", 2.2, 1.4, 3.0, 0.1),
               _P("depth", "Push in", 0.3, 0.15, 0.6, 0.05), _P("trim", "Border width", 0.12, 0.06, 0.24, 0.02))),
    ds.Design("cn_garden_wall", KIND, "Chinese garden wall", "ground",
              "A white-plastered Chinese boundary wall with tiled double-slope coping and pierced octagonal leak windows.",
              (_P("length", "Length", 7.0, 3.0, 20.0, 0.5), _P("height", "Height", 2.5, 1.8, 3.8, 0.1),
               _P("thick", "Thickness", 0.32, 0.22, 0.45, 0.02), _P("windows", "Leak windows", 2, 1, 6, 1, "", 0))),
)

BUILDERS = {
    "cn_art_deco_pilaster": _art_deco_pilaster,
    "cn_art_deco_parapet": _art_deco_parapet,
    "cn_sunshade_hood": _sunshade_hood,
    "cn_pediment": _pediment,
    "cn_classical_cornice": _classical_cornice,
    "cn_wall_pilaster": _wall_pilaster,
    "cn_vase_balustrade": _vase_balustrade,
    "cn_riverside_godown": _riverside_godown,
    "cn_armchair_tomb": _armchair_tomb,
    "cn_ceramic_baluster_screen": _ceramic_baluster_screen,
    "cn_pagoda": _pagoda,
    "cn_earth_god_shrine": _earth_god_shrine,
    "cn_garden_rockery": _garden_rockery,
    "cn_humpback_bridge": _humpback_bridge,
    "cn_zigzag_bridge": _zigzag_bridge,
    "cn_pavilion": _pavilion,
    "cn_garden_corridor": _garden_corridor,
    "cn_vase_opening": _vase_opening,
    "cn_garden_wall": _garden_wall,
}

sw.register(
    DESIGNS,
    BUILDERS,
    outlines={"cn_vase_opening": _vase_outline},
    doorlike=("cn_vase_opening",),
    words=WORDS,
)
