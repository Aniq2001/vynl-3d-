"""Chinese architecture pieces, part 5 (items 77-91 plus the 5 planned Chinese pieces): steep shophouse timber stairs,
decorative iron window grilles, folding scissor iron gates, ventilation jack roofs, dragon-coiled pillars, pintu pagar
half swing doors, shophouse air wells, parapet crests with scrolls, plaster air-vent grilles, floral plaster relief
panels, raised majolica tile panels, tall shutter windows with fanlights, sunburst fanlights, plaster swags and
garlands, patterned five-foot-way floor tiles, plus Chinese temple roof (roof_temple), temple gateway paifang
(gate_temple), moon gate (moon_gate), lattice window (window_lattice), and shophouse front (shophouse_front)."""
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
PORCELAIN_BLUE = (46, 98, 152)
PASTEL_GREEN = (168, 198, 174)
PASTEL_BLUE = (156, 184, 206)
VERMILION = (196, 48, 36)
ROOF_GREY = (92, 96, 102)
WORDS = {
    CREAM_PLASTER: "cream plaster",
    PORCELAIN_BLUE: "porcelain blue",
    PASTEL_GREEN: "pastel stucco",
    PASTEL_BLUE: "pastel shutters",
    VERMILION: "vermilion",
    ROOF_GREY: "grey tiles",
}


def _fanlight_poly(w: float, h: float, n: int = 21) -> Polygon:
    hw = w / 2.0
    ts = np.linspace(0.0, math.pi, max(11, n))
    pts = [(hw * math.cos(a), h * math.sin(a)) for a in ts]
    return orient(Polygon(pts).buffer(0), 1.0)


def _fanlight_outline(w: float, h: float) -> np.ndarray:
    poly = _fanlight_poly(w, h, n=21).simplify(1e-3, preserve_topology=True)
    return np.asarray(poly.exterior.coords[:-1], float)


def _moon_outline(w: float, h: float) -> np.ndarray:
    return g.arch_outline(w, h, "moon", n=28)


# =========================================================================== 77. Steep shophouse timber stair
def _shophouse_stair(m: ds._Mesh, v):
    w, h, steps, slope_deg = v["width"], v["height"], int(round(v["steps"])), v["slope"]
    hw = w / 2.0
    n = max(6, steps)
    ang = math.radians(max(32.0, min(58.0, slope_deg)))
    run = h / math.tan(ang)
    going = run / n
    riser = h / n
    # Closed sloped timber stringers on both sides
    str_poly = Polygon([(0.0, 0.0), (run, h - 0.18), (run, h + 0.08), (0.0, 0.24)])
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * hw, sx * (hw + 0.06)))
        g.add_poly_x(m, sw.BELIAN, str_poly, x0, x1, piece="stringers")
    # Steep timber treads & risers
    for i in range(n):
        y0, y1 = i * going, (i + 1) * going
        z1 = (i + 1) * riser
        m.add(sw.TIMBER_LIGHT, *g.box(-hw, y0 - 0.02, z1 - 0.04, hw, y1, z1), piece="treads")
        m.add(sw.BELIAN, *g.box(-hw, y0, i * riser, hw, y0 + 0.03, z1 - 0.04), piece="risers")
    # Carved ball-topped newel posts, turned spindle balusters & sloped handrails on both sides
    rh = 0.88
    for sx in (-1.0, 1.0):
        rx = sx * (hw + 0.03)
        # Bottom and top newel posts with turned ball finials
        for py, pz in ((0.05, 0.0), (run - 0.05, h)):
            m.add(sw.BELIAN, *g.box(rx - 0.055, py - 0.055, pz, rx + 0.055, py + 0.055, pz + rh + 0.12),
                  piece="newel posts")
            ts = np.linspace(-math.pi / 2, math.pi / 2, 9)
            prof = [(0.0, -0.065)] + [(0.065 * math.cos(a), 0.065 * math.sin(a)) for a in ts] + [(0.0, 0.065)]
            m.add(sw.TIMBER_LIGHT, *g.lathe(prof, n=12, cx=rx, cy=py, cz=pz + rh + 0.18), piece="newel balls")
        # Sloped handrail
        m.add(sw.BELIAN, *g.cyl((rx, 0.05, rh + 0.05), (rx, run - 0.05, h + rh + 0.05), 0.036, n=10), piece="handrails")
        # Turned spindle balusters
        for i in range(1, n):
            py = (i + 0.5) * going
            pz = (i + 0.5) * riser
            m.add(sw.TIMBER_LIGHT, *g.cyl((rx, py, pz), (rx, py, pz + rh + 0.04), 0.018, 0.014, n=8),
                  piece="balusters")


# =========================================================================== 78. Decorative iron window grille
def _iron_window_grille(m: ds._Mesh, v):
    w, h, d, bars = v["width"], v["height"], v["depth"], int(round(v["bars"]))
    hw = w / 2.0
    ym = d * 0.45
    fr = 0.04
    # Outer wrought-iron surround frame
    outer = sbox(-hw, 0.0, hw, h)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.CAST_IRON, outer.difference(inner), ym - 0.025, ym + 0.025, piece="iron frame")
    # Vertical iron bars + horizontal tie rails
    nb = max(3, bars)
    for i in range(1, nb + 1):
        bx = -hw + fr + (w - 2.0 * fr) * i / (nb + 1)
        m.add(sw.CAST_IRON, *g.cyl((bx, ym, fr), (bx, ym, h - fr), 0.010, n=6), piece="bars")
    for frac in (0.22, 0.50, 0.78):
        m.add(sw.CAST_IRON, *g.cyl((-hw + fr, ym, h * frac), (hw - fr, ym, h * frac), 0.012, n=6), piece="bars")
    # Central Art Deco sunburst / diamond scroll filigree motif
    cr = min(w, h) * 0.24
    zm = h * 0.50
    m.add(sw.GOLD, *g.torus((0.0, ym, zm), (0.0, 1.0, 0.0), cr, 0.013, n1=16, n2=6), piece="scroll ring")
    for k in range(8):
        ang = k * math.pi / 4.0
        p0 = (cr * 0.35 * math.cos(ang), ym, zm + cr * 0.35 * math.sin(ang))
        p1 = (cr * 1.25 * math.cos(ang), ym, zm + cr * 1.25 * math.sin(ang))
        m.add(sw.GOLD, *g.cyl(p0, p1, 0.010, n=6), piece="sunrays")
    # Corner scroll rings
    sr = min(w, h) * 0.09
    for sx in (-1.0, 1.0):
        for cz in (fr + sr * 1.3, h - fr - sr * 1.3):
            m.add(sw.CAST_IRON, *g.torus((sx * (hw - fr - sr * 1.3), ym, cz), (0.0, 1.0, 0.0), sr, 0.010, n1=12, n2=6),
                  piece="corner scrolls")


# =========================================================================== 79. Folding scissor iron gate
def _scissor_gate(m: ds._Mesh, v):
    w, h, d, pickets = v["width"], v["height"], v["depth"], int(round(v["pickets"]))
    hw = w / 2.0
    ym = d * 0.48
    # Top & bottom steel track channels + side jamb channels
    m.add(sw.CAST_IRON, *g.box(-hw, ym - 0.04, 0.0, hw, ym + 0.04, 0.055), piece="tracks")
    m.add(sw.CAST_IRON, *g.box(-hw, ym - 0.04, h - 0.065, hw, ym + 0.04, h), piece="tracks")
    m.add(sw.CAST_IRON, *g.box(-hw, ym - 0.04, 0.0, -hw + 0.05, ym + 0.04, h), piece="jambs")
    m.add(sw.CAST_IRON, *g.box(hw - 0.05, ym - 0.04, 0.0, hw, ym + 0.04, h), piece="jambs")
    # Vertical steel channel pickets
    np_ct = max(5, pickets)
    xs = np.linspace(-hw + 0.06, hw - 0.06, np_ct)
    for x in xs:
        m.add(ds.STEEL, *g.box(x - 0.014, ym - 0.022, 0.055, x + 0.014, ym + 0.022, h - 0.065), piece="pickets")
    # Criss-cross diagonal flat scissor trellis links forming diamond rows
    nrows = 3
    for r in range(nrows):
        za = 0.25 + (h - 0.55) * r / nrows
        zb = za + (h - 0.55) / nrows
        for i in range(len(xs) - 1):
            m.add(sw.CAST_IRON, *g.cyl((xs[i], ym - 0.018, za), (xs[i + 1], ym - 0.018, zb), 0.011, n=6),
                  piece="scissor links")
            m.add(sw.CAST_IRON, *g.cyl((xs[i], ym + 0.018, zb), (xs[i + 1], ym + 0.018, za), 0.011, n=6),
                  piece="scissor links")
    # Central steel padlock plate
    m.add(sw.GOLD, *g.box(-0.07, ym - 0.036, h * 0.44, 0.07, ym + 0.036, h * 0.56), piece="lock plate")


# =========================================================================== 80. Jack roof (raised ridge ventilation roof)
def _jack_roof(m: ds._Mesh, v):
    L, w, lift, pitch = v["length"], v["width"], v["lift"], v["pitch"]
    hl, hw = L / 2.0, w / 2.0
    # Lower curb beams sitting on main roof ridge
    m.add(sw.BELIAN, *g.box(-hl, -hw * 0.65, 0.0, hl, -hw * 0.55, 0.14), piece="curb beams")
    m.add(sw.BELIAN, *g.box(-hl, hw * 0.55, 0.0, hl, hw * 0.65, 0.14), piece="curb beams")
    # Short vertical timber posts supporting jack roof
    nposts = max(3, int(round(L / 1.4)) + 1)
    for i in range(nposts):
        px = -hl + 0.12 + (L - 0.24) * i / max(1, nposts - 1)
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *g.box(px - 0.045, sy * hw * 0.60 - 0.045, 0.14,
                                    px + 0.045, sy * hw * 0.60 + 0.045, lift), piece="jack posts")
    # Louvred ventilation slats along both long sides
    nl = max(2, int(round((lift - 0.18) / 0.14)))
    for sy in (-1.0, 1.0):
        for k in range(nl):
            lz = 0.18 + (lift - 0.22) * (k + 0.5) / nl
            m.add(sw.TIMBER_LIGHT, *g.obox((0.0, sy * hw * 0.60, lz), (hl - 0.08, 0.0, 0.0),
                                           (0.0, 0.05, sy * 0.025), (0.0, -sy * 0.01, 0.015)), piece="louvres")
    # Overhanging pitched clay-tile jack gable roof + white ridge cap
    top_z = g.add_gable_roof(m, sw.TERRACOTTA, 0.0, 0.0, lift, L, w, pitch, thick=0.09, overhang=0.28,
                             ridge_along_x=True, piece="jack roof")
    m.add(sw.LIME_WHITE, *g.box(-hl - 0.25, -0.07, top_z - 0.04, hl + 0.25, 0.07, top_z + 0.06), piece="ridge cap")


# =========================================================================== 81. Dragon-coiled pillar
def _dragon_pillar(m: ds._Mesh, v):
    h, diam, turns = v["height"], v["diameter"], v["turns"]
    r = diam / 2.0
    base_h = min(0.68, h * 0.17)
    cap_h = min(0.45, h * 0.12)
    # Multi-tier carved octagonal granite lotus drum base with raised petal collar
    m.add(sw.GRANITE, *g.prism_n(0.0, 0.0, 0.0, base_h * 0.42, r * 1.54, r * 1.46, n=8, phase=math.pi / 8),
          piece="plinth")
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, base_h * 0.42, base_h * 0.84, r * 1.38, r * 1.14, n=8, phase=math.pi / 8),
          piece="lotus base")
    for k in range(8):
        ang = k * math.pi / 4.0 + math.pi / 8.0
        m.add(sw.GRANITE, *g.prism_n(r * 1.24 * math.cos(ang), r * 1.24 * math.sin(ang),
                                     base_h * 0.48, base_h * 0.88, r * 0.24, r * 0.08, n=6),
              piece="lotus petals")
    m.add(sw.GOLD, *g.torus((0.0, 0.0, base_h * 0.90), (0, 0, 1), r * 1.06, max(0.015, r * 0.09), n1=16, n2=6),
          piece="base collar")
    # Round granite column shaft
    z0, z1 = base_h, h - cap_h
    m.add(sw.GRANITE, *g.cyl((0.0, 0.0, z0), (0.0, 0.0, z1), r, r * 0.94, n=20), piece="column shaft")
    # Deep-relief coiling stone dragon spiralling up shaft with undulating body & dorsal spines
    npts = max(22, int(round(turns * 18)))
    ts = np.linspace(0.0, 1.0, npts)
    pts, rr = [], []
    for s in ts:
        ang = 2.0 * math.pi * turns * s - math.pi / 2.0
        wiggle = 0.08 * r * math.sin(6.0 * math.pi * s)
        rad = r * 1.18 + wiggle
        zz = z0 + 0.14 + (z1 - z0 - 0.36) * s
        pts.append([rad * math.cos(ang), rad * math.sin(ang), zz])
        rr.append(max(0.038, r * (0.24 + 0.20 * math.sin(math.pi * s))))
    m.add(ds.STONE, *g.pipe(pts, rr, n=12), piece="coiling dragon")
    # Raised golden dorsal fin ridges & swirling carved cloud bosses along dragon coil
    for idx in range(2, npts - 2, 2):
        p = np.array(pts[idx])
        out = np.array([p[0], p[1], 0.0])
        out = out / max(float(np.linalg.norm(out)), 1e-6)
        m.add(sw.GOLD, *g.cyl(p + out * (rr[idx] * 0.6), p + out * (rr[idx] * 1.45) + (0, 0, 0.04),
                              rr[idx] * 0.36, 0.012, n=6), piece="dorsal spines")
    for k in range(5):
        s_c = 0.14 + 0.72 * k / 4.0
        ang_c = 2.0 * math.pi * turns * s_c + math.pi * 0.5
        zc = z0 + 0.18 + (z1 - z0 - 0.36) * s_c
        m.add(ds.STONE, *g.torus((r * 1.04 * math.cos(ang_c), r * 1.04 * math.sin(ang_c), zc),
                                 (math.cos(ang_c), math.sin(ang_c), 0.0), r * 0.22, r * 0.075, n1=10, n2=6),
              piece="cloud scrolls")
    # Sculpted dragon head with snout, horns, mane & gilded flaming pearl near top
    head = np.array(pts[-1])
    h_dir = np.array([head[0], head[1], 0.0])
    h_dir = h_dir / max(float(np.linalg.norm(h_dir)), 1e-6)
    side = np.array([-h_dir[1], h_dir[0], 0.0])
    m.add(sw.GRANITE, *g.cyl(head, head + h_dir * (r * 1.05) + (0, 0, -0.04), r * 0.40, r * 0.22, n=12),
          piece="dragon head")
    # Twin upturned dragon horns
    for sgn in (-1.0, 1.0):
        base_h_pt = head + side * (sgn * r * 0.22) + (0, 0, r * 0.20)
        m.add(sw.GOLD, *g.cyl(base_h_pt, base_h_pt - h_dir * (r * 0.25) + side * (sgn * r * 0.20) + (0, 0, r * 0.52),
                              r * 0.08, r * 0.02, n=6), piece="dragon horns")
    # Turned spherical gilded flaming pearl
    pr = r * 0.24
    ts_p = np.linspace(-math.pi / 2, math.pi / 2, 9)
    prof_p = [(0.0, -pr)] + [(pr * math.cos(a), pr * math.sin(a)) for a in ts_p] + [(0.0, pr)]
    pc = head + h_dir * (r * 1.25) + (0, 0, r * 0.26)
    m.add(sw.GOLD, *g.lathe(prof_p, n=12, cx=pc[0], cy=pc[1], cz=pc[2]), piece="pearl")
    # Carved granite cushion capital, gilded neck collar & square stepped abacus
    m.add(sw.GOLD, *g.torus((0.0, 0.0, z1), (0, 0, 1), r * 0.98, max(0.015, r * 0.08), n1=16, n2=6),
          piece="neck collar")
    m.add(ds.STONE, *g.prism_n(0.0, 0.0, z1, z1 + cap_h * 0.58, r * 1.0, r * 1.42, n=8, phase=math.pi / 8),
          piece="capital")
    m.add(sw.GRANITE, *g.box(-r * 1.48, -r * 1.48, z1 + cap_h * 0.58, r * 1.48, r * 1.48, h), piece="abacus")


# =========================================================================== 82. Pintu pagar half swing doors
def _pintu_pagar(m: ds._Mesh, v):
    w, h, d, lift = v["width"], v["height"], v["depth"], v["lift"]
    hw = w / 2.0
    fr = 0.09
    leaf_top = min(h - 0.38, lift + 1.45)
    # Outer timber doorway frame jambs & carved lintel
    m.add(sw.BELIAN, *g.box(-hw, -0.02, 0.0, -hw + fr, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(hw - fr, -0.02, 0.0, hw, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-hw, -0.02, h - fr, hw, d, h), piece="frame")
    m.add(sw.GOLD, *g.box(-hw + fr, -0.01, h - fr - 0.18, hw - fr, 0.08, h - fr), piece="carved valance")
    # Pair of raised half-height Peranakan / Straits Chinese swing fence leaves (lifted by `lift`)
    iw = w - 2.0 * fr
    lw = iw / 2.0 - 0.015
    for sx in (-1.0, 1.0):
        xa, xb = sorted((sx * 0.01, sx * (iw / 2.0 - 0.005)))
        xm = 0.5 * (xa + xb)
        # Outer leaf stiles & rails
        m.add(sw.LACQUER_RED, *g.box(xa, 0.02, lift, xa + 0.06, 0.075, leaf_top), piece="leaf frames")
        m.add(sw.LACQUER_RED, *g.box(xb - 0.06, 0.02, lift, xb, 0.075, leaf_top), piece="leaf frames")
        m.add(sw.LACQUER_RED, *g.box(xa, 0.02, lift, xb, 0.075, lift + 0.07), piece="leaf frames")
        m.add(sw.LACQUER_RED, *g.box(xa, 0.02, leaf_top - 0.07, xb, 0.075, leaf_top), piece="leaf frames")
        mid_z = lift + (leaf_top - lift) * 0.48
        m.add(sw.LACQUER_RED, *g.box(xa, 0.02, mid_z - 0.035, xb, 0.075, mid_z + 0.035), piece="leaf frames")
        # Lower solid carved gilded floral panel
        m.add(sw.GOLD, *g.box(xa + 0.06, 0.032, lift + 0.07, xb - 0.06, 0.062, mid_z - 0.035), piece="carved panels")
        # Upper turned vertical fence spindles (pintu pagar bars)
        for k in range(4):
            sx_b = xa + 0.10 + (xb - xa - 0.20) * k / 3.0
            m.add(sw.TIMBER_LIGHT, *g.cyl((sx_b, 0.048, mid_z + 0.035), (sx_b, 0.048, leaf_top - 0.07), 0.013, n=8),
                  piece="spindles")
        # Brass latch handle
        m.add(sw.GOLD, *g.cyl((sx * 0.055, 0.01, mid_z), (sx * 0.055, -0.02, mid_z), 0.020, n=8), piece="handles")


# =========================================================================== 83. Air well with skylight and railing
def _air_well(m: ds._Mesh, v):
    w, d, h = v["width"], v["depth"], v["height"]
    hw, hd = w / 2.0, d / 2.0
    # Sunken granite-tiled courtyard floor with raised perimeter curb & central drain grate
    m.add(sw.GRANITE, *g.box(-hw, -hd, 0.0, hw, hd, 0.12), piece="court floor")
    m.add(sw.CAST_IRON, *g.box(-0.22, -0.22, 0.11, 0.22, 0.22, 0.135), piece="drain grate")
    outer_curb = sbox(-hw - 0.18, -hd - 0.18, hw + 0.18, hd + 0.18)
    inner_curb = sbox(-hw, -hd, hw, hd)
    g.add_poly_z(m, sw.TERRACOTTA, outer_curb.difference(inner_curb), 0.0, 0.24, piece="curb")
    # Four corner timber columns rising to upper gallery & skylight roof
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *g.box(sx * hw - 0.09, sy * hd - 0.09, 0.24, sx * hw + 0.09, sy * hd + 0.09, h),
                  piece="corner posts")
    # Upper-floor timber gallery deck border & balustrade railing around air well
    gal_z = h * 0.54
    gal_out = sbox(-hw - 0.55, -hd - 0.55, hw + 0.55, hd + 0.55)
    g.add_poly_z(m, sw.TIMBER_LIGHT, gal_out.difference(inner_curb), gal_z - 0.12, gal_z, piece="gallery floor")
    for p0, p1 in (((-hw, -hd, gal_z), (hw, -hd, gal_z)), ((hw, -hd, gal_z), (hw, hd, gal_z)),
                   ((hw, hd, gal_z), (-hw, hd, gal_z)), ((-hw, hd, gal_z), (-hw, -hd, gal_z))):
        g.add_balustrade(m, sw.BELIAN, p0, p1, h=0.86, spacing=0.22, post_r=0.032, piece="gallery rail")
    # Sloped terracotta eaves border around open skylight well at top
    eave_out = sbox(-hw - 0.72, -hd - 0.72, hw + 0.72, hd + 0.72)
    eave_in = sbox(-hw * 0.72, -hd * 0.72, hw * 0.72, hd * 0.72)
    g.add_poly_z(m, sw.TERRACOTTA, eave_out.difference(eave_in), h, h + 0.18, piece="skylight eaves")


# =========================================================================== 84. Parapet crest with scrolls and name plaque
def _parapet_crest(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    hw = w / 2.0
    # Lower cornice base ledge (y <= 0)
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.08, -d - 0.06, 0.0, hw + 0.08, 0.0, 0.14), piece="base cornice")
    # Sweeping Baroque/Straits eclectic flanking volute scroll wings
    pts = [(-hw, 0.14), (hw, 0.14), (hw * 0.84, 0.14 + h * 0.36), (hw * 0.48, 0.14 + h * 0.54),
           (hw * 0.28, 0.14 + h * 0.86), (0.0, h), (-hw * 0.28, 0.14 + h * 0.86),
           (-hw * 0.48, 0.14 + h * 0.54), (-hw * 0.84, 0.14 + h * 0.36)]
    g.add_poly_y(m, CREAM_PLASTER, orient(Polygon(pts).buffer(0), 1.0), -d * 0.82, 0.0, piece="crest wall")
    # Moulded plaster C/S volute scroll ribs along shoulders
    for sx in (-1.0, 1.0):
        s_pts = [[sx * hw * 0.94, -d * 0.88, 0.22],
                 [sx * hw * 0.68, -d * 0.92, 0.14 + h * 0.42],
                 [sx * hw * 0.42, -d * 0.92, 0.14 + h * 0.58],
                 [sx * hw * 0.24, -d * 0.90, 0.14 + h * 0.84]]
        m.add(sw.LIME_WHITE, *g.pipe(s_pts, max(0.04, d * 0.22), n=8), piece="volute scrolls")
        # End spiral boss medallion
        m.add(sw.LIME_WHITE, *g.cyl((sx * hw * 0.88, -d * 0.72, 0.28), (sx * hw * 0.88, -d * 1.05, 0.28),
                                    min(0.14, h * 0.12), min(0.11, h * 0.10), n=10), piece="volute bosses")
    # Central oval cartouche name/year plaque
    prx, prz = min(hw * 0.38, 0.72), min(h * 0.28, 0.42)
    cz = 0.14 + h * 0.46
    ts = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
    oval_out = Polygon([(prx * math.cos(a), cz + prz * math.sin(a)) for a in ts])
    oval_in = Polygon([(prx * 0.80 * math.cos(a), cz + prz * 0.78 * math.sin(a)) for a in ts])
    g.add_poly_y(m, sw.GOLD, oval_out.difference(oval_in), -d - 0.04, -d * 0.72, piece="cartouche frame")
    g.add_poly_y(m, sw.TERRACOTTA, oval_in, -d * 0.94, -d * 0.72, piece="name plaque")
    # Finial ball / urn on top peak
    fr = min(0.14, h * 0.10)
    m.add(sw.LIME_WHITE, *g.cyl((0.0, -d * 0.5, h), (0.0, -d * 0.5, h + fr * 1.8), fr * 0.85, fr * 0.35, n=12),
          piece="finial")


# =========================================================================== 85. Plaster air-vent grille
def _plaster_vent_grille(m: ds._Mesh, v):
    w, h, d, cells = v["width"], v["height"], v["depth"], int(round(v["cells"]))
    hw = w / 2.0
    fr = min(0.055, h * 0.16)
    ym = d * 0.45
    # Moulded outer plaster surround
    outer = sbox(-hw - 0.025, -0.025, hw + 0.025, h + 0.025)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.LIME_WHITE, outer.difference(inner), -0.02, d, piece="plaster frame")
    # Pierced coin & diamond plaster fretwork cells
    nc = max(2, cells)
    cw = (w - 2.0 * fr) / nc
    ch = h - 2.0 * fr
    zm = h * 0.50
    rad = min(cw, ch) * 0.36
    for i in range(nc):
        cx = -hw + fr + cw * (i + 0.5)
        m.add(CREAM_PLASTER, *g.torus((cx, ym, zm), (0.0, 1.0, 0.0), rad, max(0.012, rad * 0.18), n1=14, n2=6),
              piece="vent motif")
        # Inner square coin hole crossbars
        m.add(CREAM_PLASTER, *g.cyl((cx - cw * 0.48, ym, zm), (cx + cw * 0.48, ym, zm), max(0.010, rad * 0.14), n=6),
              piece="vent motif")
        m.add(CREAM_PLASTER, *g.cyl((cx, ym, fr), (cx, ym, h - fr), max(0.010, rad * 0.14), n=6),
              piece="vent motif")


# =========================================================================== 86. Plaster relief panel (flowers and birds)
def _plaster_relief_panel(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    hw = w / 2.0
    fr = min(0.09, min(w, h) * 0.14)
    # Moulded outer frame & pastel recessed field (y <= 0)
    outer = sbox(-hw, 0.0, hw, h)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.LIME_WHITE, outer.difference(inner), -d, 0.0, piece="panel frame")
    g.add_poly_y(m, PASTEL_GREEN, inner, -d * 0.55, 0.0, piece="recessed field")
    # Sculpted relief vase in bottom centre with branching peonies & bamboo
    iw, ih = w - 2.2 * fr, h - 2.2 * fr
    vr = min(iw * 0.16, ih * 0.24)
    vase_pts = [(-vr * 0.55, fr + ih * 0.04), (vr * 0.55, fr + ih * 0.04), (vr * 0.85, fr + ih * 0.26),
                (vr * 0.42, fr + ih * 0.44), (vr * 0.58, fr + ih * 0.52), (-vr * 0.58, fr + ih * 0.52),
                (-vr * 0.42, fr + ih * 0.44), (-vr * 0.85, fr + ih * 0.26)]
    g.add_poly_y(m, PORCELAIN_BLUE, orient(Polygon(vase_pts).buffer(0), 1.0), -d * 0.92, -d * 0.50, piece="vase relief")
    # Branching green stems + blooming pink/red peony flowers + perched golden bird
    for sx in (-1.0, 0.0, 1.0):
        bx = sx * iw * 0.28
        bz = fr + ih * (0.76 if sx == 0 else 0.68)
        m.add(sw.GLAZED_GREEN, *g.cyl((0.0, -d * 0.65, fr + ih * 0.48), (bx, -d * 0.72, bz), 0.016, n=6),
              piece="stems")
        fr_p = min(iw, ih) * (0.13 if sx == 0 else 0.10)
        m.add(VERMILION, *g.cyl((bx, -d * 0.55, bz), (bx, -d * 0.96, bz), fr_p, fr_p * 0.75, n=10), piece="peonies")
        m.add(sw.GOLD, *g.cyl((bx, -d * 0.92, bz), (bx, -d * 1.04, bz), fr_p * 0.40, fr_p * 0.25, n=8),
              piece="flower centres")


# =========================================================================== 87. Raised majolica tile panel
def _majolica_tile_panel(m: ds._Mesh, v):
    w, h, d, cols, rows = v["width"], v["height"], v["depth"], int(round(v["cols"])), int(round(v["rows"]))
    hw = w / 2.0
    # Outer cream plaster moulding border (y <= 0)
    fr = 0.06
    outer = sbox(-hw, 0.0, hw, h)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.LIME_WHITE, outer.difference(inner), -d, 0.0, piece="border frame")
    # Grid of glossy Peranakan majolica tiles with raised floral relief medallions
    nc, nr = max(2, cols), max(2, rows)
    tw = (w - 2.0 * fr) / nc
    th = (h - 2.0 * fr) / nr
    for c in range(nc):
        xa = -hw + fr + c * tw
        xm = xa + tw * 0.5
        for r in range(nr):
            za = fr + r * th
            zm = za + th * 0.5
            is_edge = c in (0, nc - 1) or r in (0, nr - 1)
            tcol = sw.GLAZED_GREEN if is_edge else PORCELAIN_BLUE
            m.add(tcol, *g.box(xa + 0.005, -d * 0.72, za + 0.005, xa + tw - 0.005, 0.0, za + th - 0.005),
                  piece="border tiles" if is_edge else "field tiles")
            rad = min(tw, th) * 0.30
            m.add(sw.GLAZED_YELLOW if is_edge else VERMILION,
                  *g.cyl((xm, -d * 0.70, zm), (xm, -d * 0.96, zm), rad, rad * 0.72, n=8),
                  piece="border relief" if is_edge else "floral relief")


# =========================================================================== 88. Tall shutter window with fanlight & bars
def _shutter_window(m: ds._Mesh, v):
    w, h, d, bars = v["width"], v["height"], v["depth"], int(round(v["bars"]))
    hw = w / 2.0
    fr = 0.08
    fan_h = min(0.42, h * 0.20)
    bal_h = min(0.55, h * 0.24)
    trans_z = h - fan_h
    # Outer timber window frame, sill & transom bar
    m.add(sw.BELIAN, *g.box(-hw, -0.02, 0.0, -hw + fr, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(hw - fr, -0.02, 0.0, hw, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-hw, -0.02, h - fr, hw, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-hw, -0.03, 0.0, hw, d + 0.02, fr), piece="sill")
    m.add(sw.BELIAN, *g.box(-hw + fr, -0.01, trans_z - 0.05, hw - fr, d, trans_z + 0.04), piece="transom")
    # Glazed fanlight transom at top
    m.add(ds.GLASS, *g.box(-hw + fr, d * 0.46, trans_z + 0.04, hw - fr, d * 0.52, h - fr), piece="fanlight glass")
    for k in range(3):
        fx = -hw + fr + (w - 2.0 * fr) * (k + 1) / 4.0
        m.add(sw.LIME_WHITE, *g.box(fx - 0.012, d * 0.42, trans_z + 0.04, fx + 0.012, d * 0.56, h - fr),
              piece="fanlight bars")
    # Low timber safety balustrade at bottom of tall opening
    m.add(sw.BELIAN, *g.box(-hw + fr, d * 0.20, bal_h - 0.05, hw - fr, d * 0.34, bal_h), piece="balustrade rail")
    for k in range(5):
        bx = -hw + fr + 0.08 + (w - 2.0 * fr - 0.16) * k / 4.0
        m.add(sw.TIMBER_LIGHT, *g.cyl((bx, d * 0.27, fr), (bx, d * 0.27, bal_h - 0.05), 0.018, n=8),
              piece="balusters")
    # Vertical iron security bars
    nb = max(0, bars)
    for k in range(nb):
        bx = -hw + fr + (w - 2.0 * fr) * (k + 1) / (nb + 1)
        m.add(sw.CAST_IRON, *g.cyl((bx, d * 0.42, bal_h), (bx, d * 0.42, trans_z - 0.05), 0.009, n=6),
              piece="iron bars")
    # Two tall pastel louvred shutter leaves (slightly angled/framed inside reveal)
    for sx in (-1.0, 1.0):
        xa, xb = sorted((sx * 0.015, sx * (hw - fr - 0.01)))
        g.add_lattice(m, PASTEL_BLUE, xa, xb, bal_h, trans_z - 0.05, d * 0.56, d * 0.72,
                      nx=1, nz=10, bar=0.045, style="louvre", piece="shutter leaves")


# =========================================================================== 89. Sunburst fanlight
def _sunburst_fanlight(m: ds._Mesh, v):
    w, h, d, rays = v["width"], v["height"], v["depth"], int(round(v["rays"]))
    hw = w / 2.0
    ym = d * 0.48
    # Half-oval/semicircular moulded timber/plaster arch frame
    outer = _fanlight_poly(w + 0.05, h + 0.03, n=21)
    inner = _fanlight_poly(max(0.2, w - 0.14), max(0.1, h - 0.09), n=21)
    g.add_poly_y(m, sw.LIME_WHITE, outer.difference(inner), -0.025, d, piece="arch frame")
    # Bottom sill bar
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.02, -0.025, 0.0, hw + 0.02, d, 0.065), piece="arch frame")
    # Recessed translucent glass pane filling the half-oval
    g.add_poly_y(m, ds.GLASS, inner, ym - 0.012, ym + 0.012, piece="glass")
    # Central decorative half-hub & radiating sunburst glazing bars
    hr = min(hw, h) * 0.24
    hub = _fanlight_poly(hr * 2.0, hr * (h / max(hw, 1e-4)), n=12)
    g.add_poly_y(m, sw.GOLD, hub, ym - 0.024, ym + 0.024, piece="sunburst hub")
    nr = max(5, rays)
    for k in range(1, nr + 1):
        ang = math.pi * k / (nr + 1)
        p0 = (0.0, ym, 0.04)
        p1 = ((hw - 0.06) * math.cos(ang), ym, (h - 0.05) * math.sin(ang))
        m.add(sw.GOLD, *g.cyl(p0, p1, 0.011, n=6), piece="glazing rays")
    # Intermediate concentric ring mullion
    ring_pts = [[(hw * 0.58) * math.cos(a), ym, (h * 0.58) * math.sin(a)] for a in np.linspace(0.08, math.pi - 0.08, 15)]
    m.add(sw.GOLD, *g.pipe(ring_pts, 0.012, n=6), piece="ring mullion")


# =========================================================================== 90. Plaster swag and garland
def _plaster_swag(m: ds._Mesh, v):
    w, drop, d, loops = v["width"], v["drop"], v["depth"], int(round(v["loops"]))
    hw = w / 2.0
    nl = max(1, min(3, loops))
    lw = w / nl
    # Rosette mounting medallions + trailing ribbon drops at every loop junction (y <= 0)
    rr = min(0.14, drop * 0.30, lw * 0.16)
    for i in range(nl + 1):
        rx = -hw + i * lw
        m.add(sw.LIME_WHITE, *g.cyl((rx, 0.0, drop), (rx, -d, drop), rr, rr * 0.80, n=12), piece="rosettes")
        m.add(sw.GOLD, *g.cyl((rx, -d * 0.9, drop), (rx, -d * 1.12, drop), rr * 0.42, rr * 0.28, n=10),
              piece="rosette bosses")
        # Hanging ribbon tail beneath rosette
        m.add(CREAM_PLASTER, *g.box(rx - rr * 0.35, -d * 0.72, drop * 0.35, rx + rr * 0.35, 0.0, drop - rr * 0.6),
              piece="ribbons")
    # Sculpted catenary garland swags hanging between rosettes
    for i in range(nl):
        xa = -hw + i * lw
        xb = xa + lw
        ts = np.linspace(0.0, 1.0, 13)
        pts = [[xa + lw * s, -d * (0.55 + 0.45 * math.sin(math.pi * s)),
                drop - drop * 0.85 * math.sin(math.pi * s)] for s in ts]
        rads = [min(d * 0.42, max(0.015, min(0.09, drop * 0.16) * (0.55 + 0.65 * math.sin(math.pi * s)))) for s in ts]
        m.add(sw.LIME_WHITE, *g.pipe(pts, rads, n=8), piece="garlands")
        # Central flower boss on bottom of each garland loop
        xm = 0.5 * (xa + xb)
        m.add(sw.GLAZED_GREEN, *g.cyl((xm, -d * 0.75, drop * 0.15), (xm, -d * 1.08, drop * 0.15),
                                      rr * 0.68, rr * 0.48, n=8), piece="garland foliage")


# =========================================================================== 91. Patterned five-foot-way floor tiles
def _five_foot_tiles(m: ds._Mesh, v):
    L, d, tile_s = v["length"], v["depth"], v["tile_size"]
    hl, hd = L / 2.0, d / 2.0
    # Concrete base slab + raised granite street kerb along front (-y)
    m.add(ds.CONCRETE, *g.box(-hl, -hd, 0.0, hl, hd, 0.10), piece="base slab")
    m.add(sw.GRANITE, *g.box(-hl, -hd - 0.16, 0.0, hl, -hd, 0.14), piece="street kerb")
    # Plain border band framing patterned encaustic cement tile grid
    border = 0.22
    outer = sbox(-hl, -hd, hl, hd)
    inner = sbox(-hl + border, -hd + border, hl - border, hd - border)
    g.add_poly_z(m, sw.TERRACOTTA, outer.difference(inner), 0.10, 0.125, piece="border band")
    # Checkerboard & diamond patterned encaustic cement tiles inside field
    nx = max(2, min(20, int(round((L - 2.0 * border) / max(0.18, tile_s)))))
    ny = max(2, min(10, int(round((d - 2.0 * border) / max(0.18, tile_s)))))
    tw = (L - 2.0 * border) / nx
    td = (d - 2.0 * border) / ny
    for ix in range(nx):
        xa = -hl + border + ix * tw
        for iy in range(ny):
            ya = -hd + border + iy * td
            even = (ix + iy) % 2 == 0
            col = CREAM_PLASTER if even else sw.GLAZED_GREEN
            m.add(col, *g.box(xa + 0.005, ya + 0.005, 0.10, xa + tw - 0.005, ya + td - 0.005, 0.128),
                  piece="cream tiles" if even else "green tiles")
            # Small central diamond star inset on cream tiles
            if even:
                xm, ym = xa + tw * 0.5, ya + td * 0.5
                dr = min(tw, td) * 0.22
                diam_p = Polygon([(xm, ym - dr), (xm + dr, ym), (xm, ym + dr), (xm - dr, ym)])
                g.add_poly_z(m, sw.TERRACOTTA, diam_p, 0.126, 0.132, piece="star insets")


# =========================================================================== 92. Planned: Chinese temple roof (roof_temple)
def _roof_temple(m: ds._Mesh, v):
    L, w, h, curve = v["length"], v["width"], v["height"], v["curve"]
    hl, hw = L / 2.0, w / 2.0
    swallow = h * (0.24 + 0.34 * curve)
    # Red eave purlin framing + rhythmic row of carved red & gold dougong eave brackets
    m.add(sw.LACQUER_RED, *g.box(-hl * 0.88, -hw * 0.78, 0.0, hl * 0.88, hw * 0.78, 0.24), piece="eave framing")
    n_br = max(4, min(14, int(round(L / 1.15))))
    for i in range(n_br):
        bx = -hl * 0.82 + (hl * 1.64) * i / max(1, n_br - 1)
        for sy in (-1.0, 1.0):
            m.add(sw.GOLD, *g.box(bx - 0.08, sy * (hw * 0.78), 0.08, bx + 0.08, sy * (hw * 0.94), 0.22),
                  piece="eave brackets")
    # Curved concave Chinese roof shell with upswept swallowtail ridge/eave corners
    g.add_curved_roof(m, sw.GLAZED_YELLOW, 0.0, 0.0, 0.18, L, w, h * 0.78,
                      curve=curve, swallowtail=swallow, thick=0.11, nx=14, ny=8, piece="roof tiles")
    # Raised glazed ceramic tile roll ribs cascading down front & back slopes
    n_ribs = max(7, min(20, int(round(L / 0.72))))
    ys_r = np.linspace(0.0, hw, 6)
    for i in range(n_ribs):
        rx = -hl * 0.95 + (L * 0.95) * i / max(1, n_ribs - 1)
        ux = abs(rx) / max(hl, 1e-6)
        lift = swallow * (ux ** 2.4)
        for sy in (-1.0, 1.0):
            rib_pts = []
            for yv in ys_r:
                uy = yv / max(hw, 1e-6)
                zz = 0.18 + h * 0.78 * ((1.0 - uy) ** (1.0 + 1.4 * curve)) + lift * (0.4 + 0.6 * (1.0 - uy)) + 0.12
                rib_pts.append([rx, sy * yv, zz])
            m.add(sw.GOLD, *g.pipe(rib_pts, 0.032, n=6), piece="tile ribs")
    # Raised green-glazed decorative main ridge beam sweeping up at both swallowtail ends
    xs = np.linspace(-hl, hl, 17)
    r_pts, r_rad = [], []
    for x in xs:
        ux = abs(x) / max(hl, 1e-6)
        zz = 0.18 + h * 0.78 + swallow * (ux ** 2.4) + 0.17
        r_pts.append([x, 0.0, zz])
        r_rad.append(0.12 * (1.0 - 0.32 * ux))
    m.add(sw.GLAZED_GREEN, *g.pipe(r_pts, r_rad, n=10), piece="main ridge")
    # Twin facing ceramic ridge dragons undulating toward the central flaming pearl
    for sx in (-1.0, 1.0):
        d_pts, d_r = [], []
        for k in range(8):
            s = k / 7.0
            dx = sx * (hl * (0.68 - 0.52 * s))
            ux = abs(dx) / max(hl, 1e-6)
            base_z = 0.18 + h * 0.78 + swallow * (ux ** 2.4) + 0.25
            dz = base_z + h * (0.14 * math.sin(s * math.pi * 2.0) + 0.14 * s)
            d_pts.append([dx, 0.0, dz])
            d_r.append(max(0.035, min(0.10, h * (0.025 + 0.015 * s))))
        m.add(VERMILION, *g.pipe(d_pts, d_r, n=8), piece="ridge dragons")
        # Split Hokkien swallowtail prongs at both ends of main ridge
        end = np.array(r_pts[-1] if sx > 0 else r_pts[0])
        for sy in (-1.0, 1.0):
            tip = end + (sx * 0.52, sy * 0.10, swallow * 0.52)
            m.add(sw.GOLD, *g.cyl(end, tip, 0.07, 0.016, n=8), piece="swallowtail tips")
    # Central gilded flaming pearl ornament on lotus base at ridge centre
    pr = min(0.30, h * 0.12)
    pz = 0.18 + h * 0.78 + 0.26 + pr * 1.45
    m.add(sw.GOLD, *g.prism_n(0.0, 0.0, 0.18 + h * 0.78 + 0.18, pz - pr * 0.65, pr * 0.72, pr * 0.34, n=8),
          piece="pearl base")
    ts_p = np.linspace(-math.pi / 2, math.pi / 2, 11)
    prof_p = [(0.0, -pr)] + [(pr * math.cos(a), pr * math.sin(a)) for a in ts_p] + [(0.0, pr)]
    m.add(sw.GOLD, *g.lathe(prof_p, n=16, cx=0.0, cy=0.0, cz=pz), piece="ridge pearl")
    # Gable verge infill triangles & gilded decorative verge boards at left & right ends
    for sx in (-1.0, 1.0):
        g_poly = Polygon([(-hw * 0.85, 0.18), (hw * 0.85, 0.18), (0.0, 0.18 + h * 0.76)])
        g.add_poly_x(m, sw.LACQUER_RED, g_poly, sx * (hl * 0.84) - 0.06, sx * (hl * 0.84) + 0.06, piece="gable ends")
        gx = sx * (hl * 0.86)
        m.add(sw.GOLD, *g.cyl((gx, -hw * 0.88, 0.18), (gx, 0.0, 0.18 + h * 0.80), 0.055, n=6), piece="gable trim")
        m.add(sw.GOLD, *g.cyl((gx, hw * 0.88, 0.18), (gx, 0.0, 0.18 + h * 0.80), 0.055, n=6), piece="gable trim")


# =========================================================================== 93. Planned: Temple gateway (gate_temple / paifang)
def _gate_temple(m: ds._Mesh, v):
    w, h, bays = v["width"], v["height"], int(round(v["bays"]))
    nb = max(1, min(3, bays))
    hw = w / 2.0
    if nb == 1:
        pxs = [-hw * 0.76, hw * 0.76]
    elif nb == 2:
        pxs = [-hw * 0.82, 0.0, hw * 0.82]
    else:
        pxs = [-hw * 0.86, -hw * 0.30, hw * 0.30, hw * 0.86]
    cr = max(0.14, min(0.28, w * 0.035))
    # Pillars on sculpted two-tier granite drum plinths with stabilizing buttress drums & gold collars
    for idx, px in enumerate(pxs):
        is_inner = (nb == 3 and idx in (1, 2)) or nb == 1
        ph = h * (0.72 if is_inner else 0.58)
        m.add(sw.GRANITE, *g.box(px - cr * 1.75, -cr * 2.5, 0.0, px + cr * 1.75, cr * 2.5, 0.30), piece="drum bases")
        m.add(ds.STONE, *g.box(px - cr * 1.42, -cr * 2.1, 0.30, px + cr * 1.42, cr * 2.1, 0.62), piece="base blocks")
        # Front & rear carved stone stabilizing drum medallions
        for sy in (-1.0, 1.0):
            m.add(sw.GRANITE, *g.cyl((px, sy * cr * 2.0, 0.42), (px, sy * cr * 2.4, 0.42), cr * 0.75, cr * 0.62, n=12),
                  piece="drum bases")
        m.add(sw.LACQUER_RED, *g.cyl((px, 0.0, 0.60), (px, 0.0, ph), cr, cr * 0.92, n=16), piece="pillars")
        m.add(sw.GOLD, *g.torus((px, 0.0, 0.68), (0, 0, 1), cr * 1.06, cr * 0.16, n1=14, n2=6), piece="pillar collars")
    # Stacked horizontal beams, openwork lattice friezes, dougong brackets, gilded signboard & curved glazed roofs
    for i in range(nb):
        xa, xb = pxs[i], pxs[i + 1]
        xm = 0.5 * (xa + xb)
        bw = xb - xa
        is_centre = (nb == 1) or (nb == 3 and i == 1)
        bz = h * (0.64 if is_centre else 0.50)
        # Double tie beams + carved openwork golden lattice frieze between them
        m.add(sw.LACQUER_RED, *g.box(xa - 0.10, -cr * 0.85, bz - 0.42, xb + 0.10, cr * 0.85, bz - 0.24),
              piece="lower beams")
        m.add(sw.LACQUER_RED, *g.box(xa - 0.12, -cr * 0.92, bz, xb + 0.12, cr * 0.92, bz + 0.20), piece="upper beams")
        g.add_lattice(m, sw.GOLD, xa + cr * 0.8, xb - cr * 0.8, bz - 0.24, bz, -cr * 0.48, cr * 0.48,
                      nx=max(3, int(round(bw / 0.42))), nz=1, bar=0.032, style="star", piece="beam carving")
        # Dougong bracket clusters along the upper beam supporting the curved roof eaves
        rz = bz + (0.48 if is_centre else 0.26)
        n_dg = max(3, int(round(bw / 0.75)))
        for k in range(n_dg):
            dx = xa + 0.20 + (bw - 0.40) * k / max(1, n_dg - 1)
            m.add(sw.GLAZED_GREEN, *g.box(dx - 0.09, -cr * 1.45, bz + 0.20, dx + 0.09, cr * 1.45, rz + 0.02),
                  piece="dougong brackets")
        # Central gilded paifang name plaque with raised calligraphy blocks
        if is_centre:
            pw = min(bw * 0.56, 1.65)
            m.add(sw.LACQUER_RED, *g.box(xm - pw / 2, -cr * 1.25, bz - 0.14, xm + pw / 2, cr * 1.25, bz + 0.44),
                  piece="name plaque")
            m.add(sw.GOLD, *g.box(xm - pw * 0.45, -cr * 1.32, bz - 0.08, xm + pw * 0.45, cr * 1.32, bz + 0.38),
                  piece="plaque border")
            m.add(VERMILION, *g.box(xm - pw * 0.39, -cr * 1.36, bz - 0.02, xm + pw * 0.39, cr * 1.36, bz + 0.32),
                  piece="plaque field")
            for ci in range(4):
                cx = xm - pw * 0.28 + pw * 0.56 * ci / 3.0
                m.add(sw.GOLD, *g.box(cx - 0.06, -cr * 1.42, bz + 0.05, cx + 0.06, cr * 1.42, bz + 0.25),
                      piece="plaque border")
        # Sweeping curved glazed roof crowning each bay with upturned swallowtail tips
        rh = max(0.68, h - rz - 0.12) if is_centre else max(0.54, h * 0.24)
        roof_w = bw + 1.05
        roof_d = max(1.5, cr * 7.8)
        g.add_curved_roof(m, sw.GLAZED_YELLOW if is_centre else sw.GLAZED_GREEN,
                          xm, 0.0, rz, roof_w, roof_d, rh * 0.72,
                          curve=0.40, swallowtail=rh * 0.34, thick=0.09, nx=10, ny=6,
                          piece="centre roof" if is_centre else "side roofs")
        # Sweeping ridge beam & swallowtail end tips + central pearl on centre roof
        r_xs = np.linspace(xm - roof_w * 0.48, xm + roof_w * 0.48, 9)
        r_pts = [[x, 0.0, rz + rh * 0.72 + rh * 0.34 * ((abs(x - xm) / (roof_w * 0.5)) ** 2.4) + 0.11] for x in r_xs]
        m.add(sw.GOLD, *g.pipe(r_pts, 0.065, n=8), piece="ridges")
        if is_centre:
            pr = min(0.20, rh * 0.18)
            ts_p = np.linspace(-math.pi / 2, math.pi / 2, 9)
            prof_p = [(0.0, -pr)] + [(pr * math.cos(a), pr * math.sin(a)) for a in ts_p] + [(0.0, pr)]
            m.add(sw.GOLD, *g.lathe(prof_p, n=12, cx=xm, cy=0.0, cz=rz + rh * 0.85 + pr * 1.1), piece="ridge pearl")


# =========================================================================== 94. Planned: Moon gate (moon_gate)
def _moon_gate(m: ds._Mesh, v):
    w, h, d, trim = v["width"], v["height"], v["depth"], v["trim"]
    inner = g.arch_poly(w, h, "moon", n=28)
    outer = inner.buffer(trim, join_style=2).intersection(sbox(-w / 2 - trim, 0.0, w / 2 + trim, h + trim))
    outer2 = inner.buffer(trim * 1.42, join_style=2).intersection(
        sbox(-w / 2 - trim * 1.42, 0.0, w / 2 + trim * 1.42, h + trim * 1.42))
    rev_in = inner.buffer(-0.045, join_style=2)
    # Stepped two-tier moulded stone/plaster front & back surround rings (distinct y depths & radii -> zero z-fighting)
    ring_in = outer.difference(rev_in)
    ring_out = outer2.difference(outer.buffer(-0.010, join_style=2))
    g.add_poly_y(m, sw.LIME_WHITE, ring_in, -0.065, 0.018, piece="front ring")
    g.add_poly_y(m, CREAM_PLASTER, ring_out, -0.042, 0.010, piece="outer moulding")
    g.add_poly_y(m, sw.LIME_WHITE, ring_in, d - 0.018, d + 0.045, piece="back ring")
    # Decorative gilded inner edge bead proudly offset in front of front ring
    bead = inner.buffer(0.028, join_style=2).difference(rev_in.buffer(-0.006, join_style=2))
    g.add_poly_y(m, sw.GOLD, bead, -0.084, -0.056, piece="inner bead")
    # Green glazed tile coping cap proudly wrapping across top rim with clean radial overlap
    cap_band = outer2.buffer(0.068, join_style=2).difference(outer2.buffer(-0.016, join_style=2)).intersection(
        sbox(-w / 2 - trim * 1.55, h * 0.62, w / 2 + trim * 1.55, h + trim * 1.60))
    g.add_poly_y(m, sw.GLAZED_GREEN, cap_band, -0.096, d + 0.064, piece="tile coping")
    # Inner reveal lining recessed cleanly inside wall thickness between front and back rings
    g.add_poly_y(m, CREAM_PLASTER, inner.difference(rev_in), 0.022, d - 0.022, piece="reveal lining")
    # Granite threshold stepping sill & flanking carved stone base stops
    minx, _miny, maxx, _maxy = inner.bounds
    tw = min(w * 0.72, (maxx - minx) * 0.92)
    m.add(sw.GRANITE, *g.box(-tw / 2, -0.08, 0.0, tw / 2, d + 0.07, 0.10), piece="threshold")
    for sx in (-1.0, 1.0):
        px = sx * (tw * 0.5 + 0.06)
        m.add(sw.GRANITE, *g.box(px - 0.09, -0.10, 0.0, px + 0.09, d + 0.08, 0.24), piece="base stops")


# =========================================================================== 95. Planned: Lattice window (window_lattice)
def _window_lattice(m: ds._Mesh, v):
    w, h, d, cells = v["width"], v["height"], v["depth"], int(round(v["cells"]))
    hw = w / 2.0
    fr = min(0.085, min(w, h) * 0.12)
    ym = d * 0.46
    # Moulded dark belian timber outer window frame, projecting sill & carved lintel
    outer = sbox(-hw - 0.025, 0.0, hw + 0.025, h + 0.025)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.BELIAN, outer.difference(inner), -0.03, d, piece="window frame")
    m.add(sw.BELIAN, *g.box(-hw - 0.06, -0.07, -0.05, hw + 0.06, d + 0.02, 0.03), piece="window sill")
    m.add(sw.BELIAN, *g.box(-hw - 0.05, -0.06, h, hw + 0.05, d + 0.02, h + 0.06), piece="window lintel")
    # Translucent glass pane behind timber lattice
    m.add(ds.GLASS, *g.box(-hw + fr, d * 0.58, fr, hw - fr, d * 0.62, h - fr), piece="glass")
    # Geometric Chinese timber lattice grid + corner fretwork squares
    nc = max(2, cells)
    g.add_lattice(m, sw.LACQUER_RED, -hw + fr, hw - fr, fr, h - fr, ym - 0.024, ym + 0.024,
                  nx=nc, nz=nc, bar=0.024, style="grid", piece="lattice bars")
    iw, ih = w - 2 * fr, h - 2 * fr
    cs = min(iw, ih) * 0.24
    for sx in (-1.0, 1.0):
        for cz in (fr + cs * 0.55, h - fr - cs * 0.55):
            cx = sx * (hw - fr - cs * 0.55)
            sq = sbox(cx - cs * 0.45, cz - cs * 0.45, cx + cs * 0.45, cz + cs * 0.45).difference(
                sbox(cx - cs * 0.26, cz - cs * 0.26, cx + cs * 0.26, cz + cs * 0.26))
            g.add_poly_y(m, sw.LACQUER_RED, sq, ym - 0.026, ym + 0.026, piece="corner frets")
    # Central gilded octagonal medallion with inner diamond coin & radial spokes
    cr = min(iw, ih) * 0.30
    zm = h * 0.50
    m.add(sw.GOLD, *g.torus((0.0, ym, zm), (0.0, 1.0, 0.0), cr, 0.020, n1=8, n2=6), piece="centre medallion")
    m.add(sw.GOLD, *g.torus((0.0, ym, zm), (0.0, 1.0, 0.0), cr * 0.52, 0.015, n1=8, n2=6), piece="centre medallion")
    for k in range(8):
        ang = k * math.pi / 4.0
        m.add(sw.GOLD, *g.cyl((cr * 0.52 * math.cos(ang), ym, zm + cr * 0.52 * math.sin(ang)),
                              (cr * math.cos(ang), ym, zm + cr * math.sin(ang)), 0.012, n=6), piece="medallion spokes")


# =========================================================================== 96. Planned: Shophouse front (shophouse_front)
def _shophouse_front(m: ds._Mesh, v):
    w, fh, floors = v["width"], v["floor_height"], int(round(v["floors"]))
    nf = max(2, floors)
    hw = w / 2.0
    d = 0.45
    kaki = 1.6
    # Five-foot-way tiled floor slab with granite kerb & terracotta border
    m.add(sw.GRANITE, *g.box(-hw, -kaki - 0.14, 0.0, hw, -kaki, 0.16), piece="street kerb")
    m.add(sw.GRANITE, *g.box(-hw, -kaki, 0.0, hw, d, 0.14), piece="five-foot-way")
    m.add(sw.TERRACOTTA, *g.box(-hw + 0.18, -kaki + 0.16, 0.14, hw - 0.18, -0.04, 0.165), piece="veranda tiles")
    # Ground-floor five-foot-way arch on masonry pilasters with moulded architrave & capitals
    arch_w = w - 0.96
    arch_h = fh - 0.45
    arch_open = g.arch_poly(arch_w, arch_h, "round", n=22)
    wall_g = sbox(-hw, 0.14, hw, fh).difference(arch_open)
    g.add_poly_y(m, CREAM_PLASTER, wall_g, -kaki, -kaki + 0.42, piece="arcade wall")
    # Moulded white architrave rim around five-foot-way arch + stepped keystone
    arch_rim = g.arch_poly(arch_w + 0.24, arch_h + 0.12, "round", n=22).difference(arch_open)
    g.add_poly_y(m, sw.LIME_WHITE, arch_rim, -kaki - 0.05, -kaki + 0.02, piece="arch moulding")
    m.add(sw.LIME_WHITE, *g.box(-0.16, -kaki - 0.09, arch_h - 0.10, 0.16, -kaki + 0.04, arch_h + 0.28), piece="keystone")
    for sx in (-1.0, 1.0):
        px = sx * (hw - 0.24)
        m.add(sw.GRANITE, *g.box(px - 0.30, -kaki - 0.06, 0.14, px + 0.30, -kaki + 0.46, 0.62), piece="pier bases")
        m.add(sw.LIME_WHITE, *g.box(px - 0.28, -kaki - 0.06, arch_h - arch_w * 0.48 - 0.08,
                                    px + 0.28, -kaki + 0.46, arch_h - arch_w * 0.48 + 0.08), piece="pier imposts")
    # Recessed ground shopfront wall with red paneled double shop doors, gilded signboard & flanking windows
    m.add(CREAM_PLASTER, *g.box(-hw, 0.0, 0.14, hw, d, fh), piece="shopfront wall")
    dw = min(1.55, w * 0.34)
    dh = min(2.45, fh * 0.74)
    m.add(sw.BELIAN, *g.box(-dw / 2 - 0.08, -0.06, 0.14, dw / 2 + 0.08, 0.02, 0.14 + dh + 0.08), piece="door frame")
    m.add(sw.LACQUER_RED, *g.box(-dw / 2, -0.08, 0.14, dw / 2, 0.02, 0.14 + dh), piece="shop door")
    # Gilded Chinese family/shop signboard (bian e) above ground shop door
    m.add(sw.GOLD, *g.box(-dw * 0.62, -0.10, 0.14 + dh + 0.12, dw * 0.62, 0.02, min(fh - 0.14, 0.14 + dh + 0.56)),
          piece="shop signboard")
    # Flanking barred ground-floor shopfront windows
    if w >= 4.2:
        for sx in (-1.0, 1.0):
            wx = sx * (w * 0.34)
            m.add(sw.BELIAN, *g.box(wx - 0.38, -0.05, 0.95, wx + 0.38, 0.02, 2.25), piece="shop windows")
            m.add(ds.GLASS, *g.box(wx - 0.31, -0.06, 1.02, wx + 0.31, -0.02, 2.18), piece="window glass")

    # Upper storeys (floors 2..nf): pastel stucco wall, fluted pilasters, louvred shutter windows, fanlights & majolica dados
    for fl in range(1, nf):
        z0 = fl * fh
        z1 = (fl + 1) * fh
        m.add(PASTEL_GREEN, *g.box(-hw, -kaki, z0, hw, d, z1), piece="upper facade")
        # Moulded stringcourse cornice at floor line
        m.add(sw.LIME_WHITE, *g.box(-hw - 0.06, -kaki - 0.16, z0 - 0.10, hw + 0.06, -kaki + 0.02, z0 + 0.10),
              piece="stringcourses")
        # Flanking classical pilasters with moulded bases & gilded capitals
        for sx in (-1.0, 1.0):
            px = sx * (hw - 0.22)
            m.add(sw.LIME_WHITE, *g.box(px - 0.22, -kaki - 0.10, z0 + 0.10, px + 0.22, -kaki + 0.02, z1 - 0.10),
                  piece="pilasters")
            m.add(sw.GOLD, *g.box(px - 0.26, -kaki - 0.14, z1 - 0.34, px + 0.26, -kaki + 0.02, z1 - 0.12),
                  piece="pilaster capitals")
        # Pair of tall Kuching timber louvred shutter windows with real louvres, sunburst fanlights & majolica dado tiles
        for sx in (-1.0, 1.0):
            wx = sx * (w * 0.23)
            ww = min(1.06, w * 0.30)
            wz0, wz1 = z0 + 0.66, z1 - 0.64
            # Recessed glass + paired louvred pastel-blue timber shutters
            m.add(ds.GLASS, *g.box(wx - ww * 0.46, -kaki - 0.03, wz0, wx + ww * 0.46, -kaki + 0.02, wz1),
                  piece="window glass")
            g.add_lattice(m, PASTEL_BLUE, wx - ww * 0.48, wx - 0.015, wz0, wz1, -kaki - 0.075, -kaki - 0.025,
                          nx=1, nz=7, bar=0.035, style="louvre", piece="shutter windows")
            g.add_lattice(m, PASTEL_BLUE, wx + 0.015, wx + ww * 0.48, wz0, wz1, -kaki - 0.075, -kaki - 0.025,
                          nx=1, nz=7, bar=0.035, style="louvre", piece="shutter windows")
            # Moulded sill with twin console brackets & projecting window hood
            m.add(sw.LIME_WHITE, *g.box(wx - ww * 0.56, -kaki - 0.14, wz0 - 0.10, wx + ww * 0.56, -kaki + 0.02, wz0),
                  piece="window sills")
            m.add(sw.LIME_WHITE, *g.box(wx - ww * 0.58, -kaki - 0.16, wz1, wx + ww * 0.58, -kaki + 0.02, wz1 + 0.12),
                  piece="window hoods")
            # Glazed semicircular sunburst fanlight above hood
            fh_fan = min(0.36, (z1 - wz1 - 0.18) * 0.72)
            if fh_fan > 0.12:
                fan_p = _fanlight_poly(ww * 0.92, fh_fan, n=13)
                from shapely import affinity
                g.add_poly_y(m, sw.GOLD, affinity.translate(fan_p, wx, wz1 + 0.12),
                             -kaki - 0.09, -kaki - 0.01, piece="sunburst fanlights")
            # Glossy blue Peranakan majolica tile dado panel below window sill
            m.add(PORCELAIN_BLUE, *g.box(wx - ww * 0.44, -kaki - 0.05, z0 + 0.18,
                                         wx + ww * 0.44, -kaki + 0.01, wz0 - 0.14), piece="majolica dados")

    # Dentilled top cornice, Straits Eclectic scrolled parapet crest & sloped terracotta clay roof behind
    top_z = nf * fh
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.10, -kaki - 0.24, top_z - 0.08, hw + 0.10, -kaki + 0.12, top_z + 0.14),
          piece="top cornice")
    n_den = max(8, min(20, int(round(w / 0.30))))
    for i in range(n_den):
        dx = -hw + 0.15 + (w - 0.30) * i / max(1, n_den - 1)
        m.add(CREAM_PLASTER, *g.box(dx - 0.05, -kaki - 0.18, top_z - 0.18, dx + 0.05, -kaki - 0.02, top_z - 0.08),
              piece="cornice dentils")
    para_pts = [(-hw, top_z + 0.14), (hw, top_z + 0.14), (hw, top_z + 0.72), (hw * 0.56, top_z + 0.80),
                (hw * 0.34, top_z + 1.18), (0.0, top_z + 1.48), (-hw * 0.34, top_z + 1.18),
                (-hw * 0.56, top_z + 0.80), (-hw, top_z + 0.72)]
    g.add_poly_y(m, CREAM_PLASTER, orient(Polygon(para_pts).buffer(0), 1.0), -kaki - 0.02, -kaki + 0.24, piece="parapet")
    # Flanking parapet end finials & gilded central cartouche plaque with scrollwork
    for sx in (-1.0, 1.0):
        m.add(sw.LIME_WHITE, *g.prism_n(sx * (hw - 0.14), -kaki + 0.10, top_z + 0.72, top_z + 1.16, 0.14, 0.06, n=8),
              piece="parapet finials")
    m.add(sw.GOLD, *g.cyl((0.0, -kaki - 0.02, top_z + 0.78), (0.0, -kaki - 0.10, top_z + 0.78), 0.28, 0.24, n=16),
          piece="crest plaque")
    # Sloped terracotta clay roof cap tucked behind the parapet wall
    roof_prof = Polygon([(-kaki + 0.24, top_z + 0.16), (d, top_z + 0.92),
                         (d, top_z + 1.04), (-kaki + 0.24, top_z + 0.28)])
    g.add_poly_x(m, sw.TERRACOTTA, roof_prof, -hw, hw, piece="clay roof")


DESIGNS = (
    ds.Design("cn_shophouse_stair", KIND, "Timber shop stair", "ground",
              "A steep Kuching shophouse timber staircase with closed stringers, ball-topped newels and turned spindles.",
              (_P("width", "Stair width", 0.95, 0.7, 1.4, 0.05), _P("height", "Climb height", 3.4, 2.4, 4.5, 0.1),
               _P("steps", "Steps", 16, 10, 24, 1, "", 0), _P("slope", "Steepness", 44, 36, 55, 1, "°", 0))),
    ds.Design("cn_iron_window_grille", KIND, "Iron grille", "wall",
              "A decorative wrought-iron shophouse window grille with flat bars, corner scrolls and a central sunburst.",
              (_P("width", "Width", 1.1, 0.5, 2.0, 0.1), _P("height", "Height", 1.4, 0.6, 2.5, 0.1),
               _P("depth", "Push in", 0.2, 0.1, 0.4, 0.02), _P("bars", "Vertical bars", 5, 3, 10, 1, "", 0))),
    ds.Design("cn_scissor_gate", KIND, "Scissor gate", "wall",
              "A collapsible steel folding scissor iron shophouse gate with diamond trellis links, tracks and lock plate.",
              (_P("width", "Width", 2.6, 1.0, 4.5, 0.2), _P("height", "Height", 2.4, 1.8, 3.5, 0.1),
               _P("depth", "Push in", 0.25, 0.14, 0.45, 0.02), _P("pickets", "Vertical bars", 11, 5, 21, 2, "", 0))),
    ds.Design("cn_jack_roof", KIND, "Jack roof", "ground",
              "A raised ridge ventilation jack roof on timber posts with angled side louvres and a clay-tile gable cap.",
              (_P("length", "Length", 5.0, 1.5, 16.0, 0.5), _P("width", "Width", 1.6, 0.8, 3.5, 0.1),
               _P("lift", "Vent height", 0.65, 0.3, 1.2, 0.05), _P("pitch", "Roof pitch", 24, 14, 38, 2, "°", 0))),
    ds.Design("cn_dragon_pillar", KIND, "Dragon pillar", "ground",
              "A carved granite Chinese temple pillar wrapped in deep relief by a coiling stone dragon and pearl.",
              (_P("height", "Height", 4.0, 2.5, 6.0, 0.2), _P("diameter", "Shaft diameter", 0.46, 0.3, 0.8, 0.02),
               _P("turns", "Dragon coils", 1.5, 0.5, 3.0, 0.25))),
    ds.Design("cn_pintu_pagar", KIND, "Pintu pagar", "wall",
              "A traditional pair of raised half-height Peranakan swing fence doors with carved gilded panels and spindles.",
              (_P("width", "Width", 1.4, 0.9, 2.2, 0.1), _P("height", "Doorway height", 2.2, 1.6, 2.8, 0.1),
               _P("depth", "Push in", 0.25, 0.15, 0.45, 0.02), _P("lift", "Floor clearance", 0.25, 0.1, 0.45, 0.05))),
    ds.Design("cn_air_well", KIND, "Shophouse air well", "ground",
              "An interior shophouse open light court with sunken drain floor, upper timber gallery rail and skylight eaves.",
              (_P("width", "Well width", 3.0, 1.5, 5.5, 0.2), _P("depth", "Well depth", 3.0, 1.5, 5.5, 0.2),
               _P("height", "Roof height", 6.2, 4.0, 9.0, 0.2))),
    ds.Design("cn_parapet_crest", KIND, "Parapet crest", "facade",
              "A Straits Eclectic shophouse parapet crest with oval name cartouche, flanking plaster volutes and finial.",
              (_P("width", "Width", 2.8, 1.2, 5.0, 0.2), _P("height", "Height", 1.4, 0.6, 2.5, 0.1),
               _P("depth", "Thickness", 0.26, 0.14, 0.45, 0.02))),
    ds.Design("cn_plaster_vent_grille", KIND, "Plaster vent", "wall",
              "A pierced Straits shophouse plaster air-vent grille patterned with see-through coin and fretwork rings.",
              (_P("width", "Width", 1.0, 0.4, 2.0, 0.1), _P("height", "Height", 0.45, 0.2, 0.9, 0.05),
               _P("depth", "Push in", 0.18, 0.1, 0.35, 0.02), _P("cells", "Motif cells", 4, 2, 10, 1, "", 0))),
    ds.Design("cn_plaster_relief_panel", KIND, "Floral relief", "facade",
              "A framed Straits shophouse plaster relief panel showing a porcelain vase of blooming peonies on pastel stucco.",
              (_P("width", "Width", 1.4, 0.8, 2.2, 0.1), _P("height", "Height", 0.85, 0.4, 1.4, 0.05),
               _P("depth", "Relief depth", 0.10, 0.05, 0.20, 0.01))),
    ds.Design("cn_majolica_tile_panel", KIND, "Majolica tiles", "facade",
              "A framed dado grid of glossy glazed Peranakan majolica tiles with raised floral peony medallions.",
              (_P("width", "Width", 1.6, 0.8, 3.6, 0.1), _P("height", "Height", 1.1, 0.4, 2.2, 0.1),
               _P("depth", "Thickness", 0.06, 0.03, 0.12, 0.01), _P("cols", "Columns", 6, 3, 12, 1, "", 0),
               _P("rows", "Rows", 4, 2, 8, 1, "", 0))),
    ds.Design("cn_shutter_window", KIND, "Shutter window", "wall",
              "A tall shophouse upper-floor window with louvred pastel shutters, iron security bars, balustrade and fanlight.",
              (_P("width", "Width", 1.2, 0.8, 1.8, 0.1), _P("height", "Height", 2.4, 1.8, 3.4, 0.1),
               _P("depth", "Push in", 0.25, 0.15, 0.45, 0.02), _P("bars", "Iron bars", 5, 0, 9, 1, "", 0))),
    ds.Design("cn_sunburst_fanlight", KIND, "Sunburst fanlight", "wall",
              "A half-round glazed shophouse sunburst fanlight with radiating golden glazing bars from a central half-hub.",
              (_P("width", "Width", 1.4, 0.6, 2.5, 0.1), _P("height", "Rise height", 0.7, 0.3, 1.25, 0.05),
               _P("depth", "Push in", 0.2, 0.12, 0.4, 0.02), _P("rays", "Glazing rays", 9, 5, 17, 2, "", 0))),
    ds.Design("cn_plaster_swag", KIND, "Plaster swag", "facade",
              "A Straits Eclectic plaster festoon of hanging garlands and foliage draped between moulded corner rosettes.",
              (_P("width", "Width", 1.8, 0.8, 3.6, 0.1), _P("drop", "Swag drop", 0.45, 0.18, 0.85, 0.05),
               _P("depth", "Relief depth", 0.10, 0.04, 0.20, 0.01), _P("loops", "Festoon loops", 2, 1, 3, 1, "", 0))),
    ds.Design("cn_five_foot_tiles", KIND, "Five-foot-way tiles", "ground",
              "A patterned Kuching five-foot-way encaustic cement tile pavement with terracotta border and granite kerb.",
              (_P("length", "Length", 5.0, 1.5, 16.0, 0.5), _P("depth", "Walkway depth", 2.0, 1.0, 3.5, 0.1),
               _P("tile_size", "Tile size", 0.30, 0.18, 0.45, 0.02))),
    # --- The 5 planned Chinese pieces from 2026-12-10-sarawak-pieces-design.md ---
    ds.Design("roof_temple", KIND, "Chinese temple roof", "ground",
              "A sweeping curved Chinese temple roof with upswept swallowtail ridge ends, glazed tiles and flaming pearl.",
              (_P("length", "Length", 9.0, 4.0, 20.0, 0.5), _P("width", "Width", 6.0, 3.0, 12.0, 0.5),
               _P("height", "Roof height", 2.8, 1.2, 5.5, 0.2), _P("curve", "Eave curve", 0.35, 0.1, 0.6, 0.05))),
    ds.Design("gate_temple", KIND, "Temple gateway", "ground",
              "A traditional Chinese paifang temple gateway with red pillars, carved beams, signboard and stacked curved roofs.",
              (_P("width", "Width", 7.0, 3.5, 14.0, 0.5), _P("height", "Height", 6.2, 3.8, 10.0, 0.2),
               _P("bays", "Gateway bays", 3, 1, 3, 1, "", 0))),
    ds.Design("moon_gate", KIND, "Moon gate", "wall",
              "A classic circular Chinese garden wall moon gate opening with a moulded surround ring and granite threshold.",
              (_P("width", "Diameter", 2.2, 1.4, 3.6, 0.1), _P("height", "Height", 2.2, 1.4, 3.6, 0.1),
               _P("depth", "Push in", 0.3, 0.15, 0.6, 0.05), _P("trim", "Ring width", 0.14, 0.06, 0.28, 0.02))),
    ds.Design("window_lattice", KIND, "Lattice window", "wall",
              "A Chinese timber lattice window set with geometric red grid bars, gilded central octagon and recessed glass.",
              (_P("width", "Width", 1.2, 0.6, 2.4, 0.1), _P("height", "Height", 1.2, 0.6, 2.4, 0.1),
               _P("depth", "Push in", 0.2, 0.1, 0.45, 0.02), _P("cells", "Lattice cells", 4, 2, 8, 1, "", 0))),
    ds.Design("shophouse_front", KIND, "Shophouse bay front", "ground",
              "One bay of a Kuching shophouse facade with a five-foot-way arch below, shuttered windows and parapet above.",
              (_P("width", "Bay width", 5.0, 3.5, 7.5, 0.2), _P("floor_height", "Floor height", 3.4, 2.8, 4.5, 0.1),
               _P("floors", "Floors", 2, 2, 4, 1, "", 0))),
)

BUILDERS = {
    "cn_shophouse_stair": _shophouse_stair,
    "cn_iron_window_grille": _iron_window_grille,
    "cn_scissor_gate": _scissor_gate,
    "cn_jack_roof": _jack_roof,
    "cn_dragon_pillar": _dragon_pillar,
    "cn_pintu_pagar": _pintu_pagar,
    "cn_air_well": _air_well,
    "cn_parapet_crest": _parapet_crest,
    "cn_plaster_vent_grille": _plaster_vent_grille,
    "cn_plaster_relief_panel": _plaster_relief_panel,
    "cn_majolica_tile_panel": _majolica_tile_panel,
    "cn_shutter_window": _shutter_window,
    "cn_sunburst_fanlight": _sunburst_fanlight,
    "cn_plaster_swag": _plaster_swag,
    "cn_five_foot_tiles": _five_foot_tiles,
    "roof_temple": _roof_temple,
    "gate_temple": _gate_temple,
    "moon_gate": _moon_gate,
    "window_lattice": _window_lattice,
    "shophouse_front": _shophouse_front,
}

sw.register(
    DESIGNS,
    BUILDERS,
    outlines={"cn_sunburst_fanlight": _fanlight_outline, "moon_gate": _moon_outline},
    doorlike=("cn_scissor_gate", "cn_pintu_pagar", "moon_gate"),
    on_ridge=("cn_jack_roof",),
    words=WORDS,
)
