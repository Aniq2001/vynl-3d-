"""Mosque & Malay pieces, part 4 (items 61-80 of the Mosque & Malay catalogue): cusped multifoil arch opening,
courtyard domed arcade (riwaq), domed ablution fountain (sadirvan), half dome (semi-dome), large round wall medallion,
crescent-on-stacked-balls finial (alem), big ring chandelier, Turkish pencil minaret, Turkish low dome with window
ring, Persian four-centred arch in frame (pishtaq), built-in verandah bench (bangku serambi), full-height window with
railing (tingkap labuh), gable end vent panel (tebar layar), gabled entrance porch (anjung), house stilt frame on stone
pads (tiang/rasuk/gelegar), kampung picket fence, Malay entrance stair with carved railing, Malay wakaf rest hut,
raised kitchen hearth with rack (dapur kayu) and Sarawak Malay stilt house (house_malay)."""
from __future__ import annotations

import math

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, box as sbox

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
KIND = "Mosque & Malay"

MARBLE = (232, 228, 218)
LEAD_GREY = (118, 124, 130)
GLASS_TEAL = (108, 168, 174)
GLASS_AMBER = (224, 178, 86)
WATER_BLUE = (110, 168, 198)
EARTH = (104, 80, 58)
ASH = (68, 64, 60)

WORDS = {
    MARBLE: "marble",
    LEAD_GREY: "lead grey",
    GLASS_TEAL: "teal glass",
    GLASS_AMBER: "lamp globe",
    WATER_BLUE: "water",
    EARTH: "clay hearth",
    ASH: "wood ash",
}


def _cutout_baluster(cx: float, z0: float, z1: float, bw: float) -> Polygon:
    h = z1 - z0
    pts_r = [
        (cx + bw * 0.44, z0), (cx + bw * 0.48, z0 + h * 0.18),
        (cx + bw * 0.22, z0 + h * 0.36), (cx + bw * 0.46, z0 + h * 0.50),
        (cx + bw * 0.22, z0 + h * 0.64), (cx + bw * 0.48, z0 + h * 0.82),
        (cx + bw * 0.44, z1),
    ]
    return Polygon(pts_r + [(2.0 * cx - x, z) for x, z in reversed(pts_r)])


# --------------------------------------------------------------------------- 61. Cusped multifoil arch opening
def _build_cusped_arch(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    fr = min(0.22, w * 0.16, h * 0.09)

    # Outer rectangular spandrel frame (y in [-0.07, 0.02])
    outer = sbox(-w / 2 - fr, 0.0, w / 2 + fr, h + fr * 1.1)
    hole = g.arch_poly(w, h, "cusped", lobes=7)
    g.add_poly_y(m, sw.LIME_WHITE, outer.difference(hole), -0.07, 0.02, piece="spandrel frame")

    # Raised scalloped cusped moulding rim
    rim = g.arch_poly(w + fr * 0.65, h + fr * 0.36, "cusped", lobes=7).difference(hole)
    g.add_poly_y(m, sw.GOLD, rim, -0.095, -0.04, piece="cusped rim")

    # Recessed opening soffit lining
    lin = g.arch_poly(w + 0.06, h + 0.03, "cusped", lobes=7).difference(g.arch_poly(w - 0.06, h - 0.03, "cusped", lobes=7))
    g.add_poly_y(m, MARBLE, lin, 0.0, d, piece="arch lining")

    # Spandrel rosette bosses & flanking pilasters
    for sx in (-w * 0.42, w * 0.42):
        m.add(sw.GOLD, *g.cyl((sx, -0.095, h - fr * 0.25), (sx, -0.06, h - fr * 0.25), min(0.11, fr * 0.45), n=10),
              piece="spandrel bosses")
    for sx in (-w / 2 - fr * 0.45, w / 2 + fr * 0.45):
        m.add(MARBLE, *g.box(sx - fr * 0.35, -0.09, 0.0, sx + fr * 0.35, 0.02, h + fr * 1.1), piece="pilasters")


# --------------------------------------------------------------------------- 62. Courtyard arcade with domed bays (riwaq)
def _build_domed_arcade(m: ds._Mesh, v: dict):
    bays = int(round(v["bays"]))
    span = float(v["bay_width"])
    h = float(v["height"])
    depth = min(span * 0.92, 3.6)
    total_w = bays * span
    wall_t = 0.38
    z_eave = h * 0.78

    # Raised continuous plinth base
    m.add(sw.GRANITE, *g.box(-total_w / 2 - 0.12, -depth / 2 - 0.12, 0.0, total_w / 2 + 0.12, depth / 2 + 0.12, 0.28),
          piece="plinth")

    # Front arcade wall pierced by pointed arches on slender columns
    front_wall = sbox(-total_w / 2, 0.28, total_w / 2, z_eave)
    arch_w = span - 0.56
    arch_h = (z_eave - 0.28) * 0.80
    for i in range(bays):
        cx = -total_w / 2 + (i + 0.5) * span
        hole = affinity.translate(g.arch_poly(max(0.5, arch_w), arch_h, "pointed"), cx, 0.28)
        front_wall = front_wall.difference(hole)
    g.add_poly_y(m, sw.LIME_WHITE, front_wall, -depth / 2, -depth / 2 + wall_t, piece="arcade wall")

    # Columns along front & rear piers supporting continuous cornice deck
    for i in range(bays + 1):
        px = -total_w / 2 + i * span
        m.add(MARBLE, *g.cyl((px, -depth / 2 + wall_t * 0.5, 0.28), (px, -depth / 2 + wall_t * 0.5, z_eave * 0.65), 0.18, n=10),
              piece="columns")
        m.add(sw.GOLD, *g.prism_n(px, -depth / 2 + wall_t * 0.5, z_eave * 0.65 - 0.16, z_eave * 0.65 + 0.06, 0.19, 0.28, n=8),
              piece="capitals")
        m.add(sw.LIME_WHITE, *g.box(px - 0.20, depth / 2 - wall_t, 0.28, px + 0.20, depth / 2, z_eave), piece="rear piers")

    # Cornice roof slab & a lead-capped dome over every bay
    m.add(MARBLE, *g.box(-total_w / 2 - 0.18, -depth / 2 - 0.18, z_eave, total_w / 2 + 0.18, depth / 2 + 0.18, z_eave + 0.26),
          piece="cornice deck")
    dome_r = min(span, depth) * 0.40
    dome_h = max(0.65, h - z_eave - 0.26)
    for i in range(bays):
        cx = -total_w / 2 + (i + 0.5) * span
        m.add(sw.LIME_WHITE, *g.prism_n(cx, 0.0, z_eave + 0.26, z_eave + 0.50, dome_r * 1.02, dome_r * 1.02, n=14),
              piece="bay drums")
        g.add_dome(m, LEAD_GREY, dome_r, dome_h * 0.78, z0=z_eave + 0.50, kind="low", n=16, cx=cx, cy=0.0, piece="bay domes")
        m.add(sw.GOLD, *g.cyl((cx, 0.0, z_eave + 0.50 + dome_h * 0.76), (cx, 0.0, z_eave + 0.50 + dome_h * 1.04),
                              0.045, 0.015, n=6), piece="bay finials")


# --------------------------------------------------------------------------- 63. Domed ablution fountain (sadirvan)
def _build_sadirvan_fountain(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    h = float(v["height"])
    sides = int(round(v["sides"]))
    phase = math.pi / sides

    # Octagonal paved step apron & central stone ablution water basin
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, 0.16, rad + 0.35, rad + 0.35, n=sides, phase=phase), piece="paving apron")
    basin_r = rad * 0.54
    basin_h = 0.85
    basin_ring = Point(0, 0).buffer(basin_r, resolution=sides).difference(Point(0, 0).buffer(max(0.25, basin_r - 0.16), resolution=sides))
    g.add_poly_z(m, MARBLE, basin_ring, 0.16, basin_h, piece="water basin")
    m.add(WATER_BLUE, *g.prism_n(0, 0, 0.16, basin_h - 0.12, max(0.24, basin_r - 0.17), max(0.24, basin_r - 0.17), n=sides, phase=phase),
          piece="water")
    # Central tiered stone fountain spout inside basin
    m.add(MARBLE, *g.cyl((0, 0, 0.16), (0, 0, basin_h + 0.75), 0.18, 0.10, n=10), piece="fountain spout")
    m.add(sw.GOLD, *g.prism_n(0, 0, basin_h + 0.36, basin_h + 0.48, 0.32, 0.40, n=12), piece="spout bowl")

    # Ring of brass taps, low stone ablution stools & perimeter pavilion columns
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False) + phase
    z_eave = h * 0.62
    for i, a in enumerate(ang):
        ca, sa = math.cos(a), math.sin(a)
        # Brass tap projecting from basin wall
        m.add(sw.GOLD, *g.cyl((basin_r * 0.96 * ca, basin_r * 0.96 * sa, 0.56),
                              ((basin_r + 0.18) * ca, (basin_r + 0.18) * sa, 0.56), 0.022, n=6), piece="water taps")
        # Ablution stool opposite each facet
        ma = a + math.pi / sides
        m.add(sw.GRANITE, *g.prism_n((rad * 0.86) * math.cos(ma), (rad * 0.86) * math.sin(ma), 0.16, 0.48, 0.18, 0.18, n=8),
              piece="ablution seats")
        # Pavilion corner columns & perimeter ring beam
        px, py = rad * 0.94 * ca, rad * 0.94 * sa
        m.add(MARBLE, *g.cyl((px, py, 0.16), (px, py, z_eave), max(0.08, rad * 0.05), n=8), piece="columns")
        na = ang[(i + 1) % sides]
        m.add(sw.LIME_WHITE, *g.cyl((px, py, z_eave), (rad * 0.94 * math.cos(na), rad * 0.94 * math.sin(na), z_eave),
                                    max(0.09, rad * 0.055), n=8), piece="eave beam")

    # Overhanging conical shade eave & lead-capped onion dome with finial
    m.add(sw.TIMBER_LIGHT, *g.prism_n(0, 0, z_eave - 0.10, z_eave + 0.24, rad * 1.28, rad * 0.84, n=sides, phase=phase),
          piece="eave roof")
    dome_h = max(0.8, h - z_eave - 0.24)
    g.add_dome(m, LEAD_GREY, rad * 0.82, dome_h * 0.72, z0=z_eave + 0.24, kind="onion", n=18, piece="pavilion dome")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_eave + 0.24 + dome_h * 0.70, max(0.42, dome_h * 0.40), star=False, balls=2, piece="finial")


# --------------------------------------------------------------------------- 64. Half dome (semi-dome)
def _build_half_dome(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    rise = float(v["rise"])
    windows = int(round(v["windows"]))
    drum_h = max(0.55, rise * 0.26)
    wall_t = max(0.24, rad * 0.09)

    # Semicircular windowed base drum (+y half behind front arch plane y=0)
    ang = np.linspace(0.0, math.pi, 17)
    outer_pts = [(rad * math.cos(a), rad * math.sin(a)) for a in ang]
    inner_pts = [((rad - wall_t) * math.cos(a), (rad - wall_t) * math.sin(a)) for a in reversed(ang)]
    g.add_poly_z(m, sw.LIME_WHITE, Polygon(outer_pts + inner_pts), 0.0, drum_h, piece="base drum")
    # Moulded plinth & cornice rings along semicircle
    outer_c = [((rad + 0.14) * math.cos(a), (rad + 0.14) * math.sin(a)) for a in ang]
    g.add_poly_z(m, MARBLE, Polygon(outer_c + inner_pts), drum_h - 0.14, drum_h + 0.06, piece="drum cornice")

    # Small arched window niches around semicircular drum
    for k in range(max(3, windows)):
        a = math.radians(14) + math.radians(152) * k / max(1, windows - 1)
        ca, sa = math.cos(a), math.sin(a)
        m.add(GLASS_TEAL, *g.obox(((rad + 0.02) * ca, (rad + 0.02) * sa, drum_h * 0.50),
                                  (-sa * rad * 0.10, ca * rad * 0.10, 0), (ca * 0.04, sa * 0.04, 0),
                                  (0, 0, drum_h * 0.30)), piece="drum windows")

    # Quarter-sphere vaulted half-dome shell (thickened loft)
    steps = 8
    rings = []
    for k in range(steps):
        t = k / (steps - 1)
        phi = t * math.pi * 0.49
        r_out = max(0.08, rad * math.cos(phi))
        r_in = max(0.03, (rad - wall_t * 0.75) * math.cos(phi))
        z_out = drum_h + rise * math.sin(phi)
        z_in = drum_h + max(0.0, (rise - wall_t * 0.65) * math.sin(phi))
        o_arc = [[r_out * math.cos(a), r_out * math.sin(a), z_out] for a in ang]
        i_arc = [[r_in * math.cos(a), r_in * math.sin(a), z_in] for a in reversed(ang)]
        rings.append(np.array(o_arc + i_arc, float))
    m.add(LEAD_GREY, *g.loft(rings, closed=False), piece="half dome")

    # Front spanning arch rib & radial dome ribs
    arch_pts = [[rad * math.cos(a), 0.0, drum_h + rise * math.sin(a)] for a in ang]
    m.add(sw.GOLD, *g.pipe(arch_pts, max(0.07, rad * 0.035), n=8), piece="front arch rib")
    for k in range(5):
        a = math.radians(20) + math.radians(140) * k / 4.0
        rib_pts = [[rad * math.cos(phi) * math.cos(a), rad * math.cos(phi) * math.sin(a), drum_h + rise * math.sin(phi)]
                   for phi in np.linspace(0.0, math.pi * 0.49, 7)]
        m.add(sw.GOLD, *g.pipe(rib_pts, max(0.04, rad * 0.018), n=6), piece="dome ribs")


# --------------------------------------------------------------------------- 65. Large round wall medallion
def _build_wall_medallion(m: ds._Mesh, v: dict):
    w = float(v["width"])
    rings_n = int(round(v["rings"]))
    rad = w / 2.0
    cz = rad
    thick = max(0.08, rad * 0.09)

    # Dark circular field disc (all y <= 0)
    disc = Point(0.0, cz).buffer(rad * 0.96, resolution=24)
    g.add_poly_y(m, sw.GLAZED_GREEN, disc, -thick * 0.55, 0.0, piece="medallion field")

    # 1 to 3 concentric stepped gilded border rings
    for k in range(max(1, rings_n)):
        r_out = rad * (1.0 - 0.07 * k)
        r_in = rad * (0.91 - 0.07 * k)
        ring = Point(0.0, cz).buffer(r_out, resolution=24).difference(Point(0.0, cz).buffer(max(0.1, r_in), resolution=24))
        g.add_poly_y(m, sw.GOLD, ring, -thick * (1.0 - 0.14 * k), -thick * 0.45, piece="gilded rings")

    # Raised central calligraphy-style 8-point geometric emblem
    pts = []
    sr = rad * 0.60
    for k in range(16):
        ang = k * math.pi / 8.0
        r = sr if k % 2 == 0 else sr * 0.54
        pts.append((r * math.cos(ang), cz + r * math.sin(ang)))
    g.add_poly_y(m, sw.GOLD, Polygon(pts), -thick * 0.88, -thick * 0.50, piece="central star")
    inner_disc = Point(0.0, cz).buffer(rad * 0.24, resolution=16)
    g.add_poly_y(m, sw.MOTIF_BLACK, inner_disc, -thick * 0.95, -thick * 0.82, piece="emblem boss")


# --------------------------------------------------------------------------- 66. Crescent on stacked balls finial (alem)
def _build_alem_finial(m: ds._Mesh, v: dict):
    h = float(v["height"])
    balls = int(round(v["balls"]))
    r_base = max(0.14, h * 0.14)

    # Substantial stepped collar plinth so alem sits firmly on a dome & reads cleanly on its tile
    m.add(sw.COPPER, *g.prism_n(0, 0, 0.0, h * 0.10, r_base * 1.35, r_base * 1.10, n=12), piece="collar plinth")
    m.add(sw.GOLD, *g.prism_n(0, 0, h * 0.10, h * 0.16, r_base * 1.15, r_base * 0.72, n=12), piece="collar neck")

    # Vertical turned spire mast with 1-5 shrinking gilded spheres/bulbs
    rod_h = h * 0.68
    m.add(sw.GOLD, *g.cyl((0, 0, h * 0.14), (0, 0, rod_h), r_base * 0.26, r_base * 0.12, n=12), piece="spire mast")
    for i in range(max(1, balls)):
        frac = (i + 0.55) / (max(1, balls) + 0.55)
        bz = h * 0.16 + (rod_h - h * 0.16) * frac
        br = r_base * (1.05 - 0.52 * frac)
        ts = np.linspace(-math.pi / 2, math.pi / 2, 10)
        prof = [(0.0, -br)] + [(br * math.cos(t), br * math.sin(t)) for t in ts] + [(0.0, br)]
        m.add(sw.GOLD, *g.lathe(prof, n=16, cz=bz), piece="stacked bulbs")

    # Thick upward-open gilded crescent & central star
    cr = h * 0.18
    cz = rod_h + cr * 0.78
    cres = Point(0, cz).buffer(cr, resolution=18).difference(Point(0, cz + cr * 0.34).buffer(cr * 0.78, resolution=18))
    g.add_poly_y(m, sw.GOLD, cres, -cr * 0.18, cr * 0.18, piece="crescent")
    sr = cr * 0.42
    pts = [(sr * (1.0 if k % 2 == 0 else 0.42) * math.cos(math.pi / 2 + k * math.pi / 5),
            cz + cr * 0.28 + sr * (1.0 if k % 2 == 0 else 0.42) * math.sin(math.pi / 2 + k * math.pi / 5))
           for k in range(10)]
    g.add_poly_y(m, sw.GOLD, Polygon(pts), -cr * 0.12, cr * 0.12, piece="crescent star")


# --------------------------------------------------------------------------- 67. Big ring chandelier
def _build_ring_chandelier(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    tiers = int(round(v["tiers"]))
    drop = float(v["drop"])

    # Central finial pendant at bottom (z >= 0) & upper ceiling canopy rose at z = drop
    z_top = drop
    z_low = max(0.35, drop * 0.22)
    m.add(sw.GOLD, *g.prism_n(0, 0, z_top - 0.16, z_top, rad * 0.22, rad * 0.32, n=12), piece="ceiling rose")
    m.add(sw.GOLD, *g.cyl((0, 0, 0.18), (0, 0, z_top - 0.16), max(0.04, rad * 0.03), max(0.03, rad * 0.025), n=10),
          piece="central stem")
    # Turned bottom finial bulb touching z = 0
    m.add(sw.GOLD, *g.prism_n(0, 0, 0.0, 0.22, rad * 0.05, rad * 0.14, n=10), piece="lower finial")

    # 1 to 3 concentric gilded tiers ringed with glowing glass globe lamps & suspension chains
    for t in range(max(1, tiers)):
        frac = t / max(1, tiers)
        tr = rad * (1.0 - 0.30 * frac)
        tz = z_low + (z_top - z_low) * 0.48 * frac
        tube_r = max(0.035, rad * 0.026)
        m.add(sw.GOLD, *g.torus((0, 0, tz), (0, 0, 1), tr, tube_r, n1=24, n2=8), piece="chandelier rings")
        # Radial spokes + angled suspension chains up to ceiling rose
        n_chains = 6
        for k in range(n_chains):
            a = 2.0 * math.pi * k / n_chains
            ca, sa = math.cos(a), math.sin(a)
            m.add(sw.COPPER, *g.cyl((tr * ca, tr * sa, tz), (0, 0, z_top - 0.12), max(0.014, rad * 0.008), n=6),
                  piece="suspension chains")
            m.add(sw.GOLD, *g.cyl((0, 0, tz), (tr * ca, tr * sa, tz), max(0.016, rad * 0.010), n=6), piece="ring spokes")
        # Glass globe lamps perched around ring
        n_lamps = max(8, min(20, int(round(tr * 6.5))))
        lamp_r = max(0.065, min(0.14, tr * 0.11))
        for k in range(n_lamps):
            a = 2.0 * math.pi * k / n_lamps
            lx, ly = tr * math.cos(a), tr * math.sin(a)
            m.add(GLASS_AMBER, *g.prism_n(lx, ly, tz + tube_r, tz + tube_r + lamp_r * 1.9, lamp_r * 0.65, lamp_r * 0.92, n=8),
                  piece="lamp globes")


# --------------------------------------------------------------------------- 68. Turkish pencil minaret
def _build_pencil_minaret(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    balconies = int(round(v["balconies"]))
    r = w / 2.0

    # Solid square plinth & chamfered Turkish triangle transition (anchors silhouette)
    base_h = h * 0.18
    m.add(sw.GRANITE, *g.box(-r * 1.38, -r * 1.38, 0.0, r * 1.38, r * 1.38, base_h * 0.25), piece="base plinth")
    m.add(sw.LIME_WHITE, *g.box(-r * 1.24, -r * 1.24, base_h * 0.25, r * 1.24, r * 1.24, base_h), piece="square base")
    m.add(MARBLE, *g.prism_n(0, 0, base_h, base_h + h * 0.06, r * 1.30, r * 0.96, n=12), piece="transition")

    # Slender fluted 16-sided cylindrical shaft
    z_sh0 = base_h + h * 0.06
    z_sh1 = h * 0.72
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_sh0, z_sh1, r * 0.94, r * 0.80, n=16), piece="fluted shaft")

    # 1 to 3 circular serefe balconies on stepped corbel rings
    for b in range(max(1, balconies)):
        frac = (b + 1) / (max(1, balconies) + 0.45)
        zb = z_sh0 + (z_sh1 - z_sh0) * frac
        rb = r * (0.94 - 0.12 * frac)
        br = rb * 1.62
        m.add(MARBLE, *g.prism_n(0, 0, zb - 0.55, zb, rb * 1.02, br, n=16), piece="serefe corbels")
        m.add(sw.GOLD, *g.prism_n(0, 0, zb, zb + 0.16, br * 1.04, br * 1.04, n=16), piece="balcony rims")
        par = Point(0, 0).buffer(br, resolution=16).difference(Point(0, 0).buffer(max(0.15, br - 0.14), resolution=16))
        g.add_poly_z(m, MARBLE, par, zb + 0.16, zb + 0.92, piece="serefe parapets")

    # Tall conical Turkish lead-clad pencil spire & gilded alem finial
    spire_h = h * 0.21
    m.add(LEAD_GREY, *g.cyl((0, 0, z_sh1), (0, 0, z_sh1 + spire_h), r * 0.84, 0.06, n=16), piece="pencil spire")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_sh1 + spire_h - 0.05, max(0.75, h * 0.09), star=False, balls=2, piece="alem finial")


# --------------------------------------------------------------------------- 69. Turkish low dome with window ring
def _build_turkish_dome(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    rise = float(v["rise"])
    windows = int(round(v["windows"]))
    drum_h = max(0.8, rise * 0.34)
    wall_t = max(0.28, rad * 0.08)

    # Round window-pierced drum base with cornice ring
    ring = Point(0, 0).buffer(rad, resolution=24).difference(Point(0, 0).buffer(max(0.3, rad - wall_t), resolution=24))
    g.add_poly_z(m, sw.LIME_WHITE, ring, 0.0, drum_h, piece="drum wall")
    m.add(MARBLE, *g.prism_n(0, 0, drum_h - 0.14, drum_h + 0.12, rad + 0.16, rad + 0.16, n=24), piece="drum cornice")

    # Small arched window ring separated by exterior curved buttress ribs
    n_w = max(8, windows)
    for k in range(n_w):
        ang = 2.0 * math.pi * k / n_w
        ca, sa = math.cos(ang), math.sin(ang)
        m.add(GLASS_TEAL, *g.obox(((rad + 0.02) * ca, (rad + 0.02) * sa, drum_h * 0.48),
                                  (-sa * (2 * math.pi * rad / n_w * 0.28), ca * (2 * math.pi * rad / n_w * 0.28), 0),
                                  (ca * 0.05, sa * 0.05, 0), (0, 0, drum_h * 0.32)), piece="window ring")
        ba = ang + math.pi / n_w
        bc, bs = math.cos(ba), math.sin(ba)
        m.add(MARBLE, *g.cyl(((rad + 0.24) * bc, (rad + 0.24) * bs, 0.0),
                             ((rad - 0.04) * bc, (rad - 0.04) * bs, drum_h + rise * 0.24), max(0.08, rad * 0.032),
                             max(0.05, rad * 0.020), n=6), piece="buttress ribs")

    # Shallow lead-grey Turkish dome with fine radial seams & gilded alem finial
    g.add_dome(m, LEAD_GREY, rad, rise, z0=drum_h + 0.08, kind="low", n=24, ribs=min(16, n_w), rib_col=sw.GRANITE, piece="lead dome")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, drum_h + rise + 0.04, max(0.75, rise * 0.36), star=False, balls=3, piece="finial")


# --------------------------------------------------------------------------- 70. Persian four-centred arch in frame (pishtaq)
def _build_pishtaq_arch(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    fr = min(0.32, w * 0.20, h * 0.12)
    top_h = h + fr * 1.48

    # Tall rectangular pishtaq surround framing the four-centred arch (y in [-0.09, 0.02])
    outer = sbox(-w / 2 - fr, 0.0, w / 2 + fr, top_h)
    hole = g.arch_poly(w, h, "four_center")
    g.add_poly_y(m, sw.LIME_WHITE, outer.difference(hole), -0.09, 0.02, piece="pishtaq frame")

    # Recessed opening soffit lining & projecting inner gold arch moulding rim
    lin = g.arch_poly(w + 0.08, h + 0.04, "four_center").difference(g.arch_poly(w - 0.06, h - 0.03, "four_center"))
    g.add_poly_y(m, MARBLE, lin, 0.0, d, piece="arch lining")
    rim = g.arch_poly(w + 0.16, h + 0.10, "four_center").difference(hole)
    g.add_poly_y(m, sw.GOLD, rim, -0.115, -0.05, piece="arch rim")

    # Spandrel 8-point rosette medallions & calligraphic tile frieze panel
    sp_r = min(fr * 0.44, w * 0.11)
    for sx in (-w * 0.36, w * 0.36):
        pts_s = [(sx + sp_r * (1.0 if k % 2 == 0 else 0.52) * math.cos(k * math.pi / 4.0),
                  h - sp_r * 0.90 + sp_r * (1.0 if k % 2 == 0 else 0.52) * math.sin(k * math.pi / 4.0))
                 for k in range(8)]
        g.add_poly_y(m, sw.GOLD, Polygon(pts_s), -0.115, -0.07, piece="spandrel rosettes")
    m.add(sw.GLAZED_GREEN, *g.box(-w / 2 - fr * 0.72, -0.105, h + fr * 0.36, w / 2 + fr * 0.72, -0.07, top_h - fr * 0.24),
          piece="frieze panel")
    # Stepped crown cornice, merlon cresting & flanking engaged colonnettes with capitals
    m.add(sw.GOLD, *g.box(-w / 2 - fr - 0.06, -0.14, top_h - 0.12, w / 2 + fr + 0.06, 0.02, top_h + 0.06),
          piece="crown cornice")
    n_mer = max(5, int(round((w + 2 * fr) / 0.38)))
    for k in range(n_mer):
        mx = -w / 2 - fr * 0.88 + (w + 1.76 * fr) * k / max(1, n_mer - 1)
        m.add(MARBLE, *g.prism_n(mx, -0.06, top_h + 0.06, top_h + 0.24, 0.065, 0.018, n=4, phase=math.pi / 4),
              piece="crown merlons")
    for sx in (-w / 2 - fr + 0.07, w / 2 + fr - 0.07):
        m.add(sw.GRANITE, *g.prism_n(sx, -0.09, 0.0, 0.22, 0.095, 0.08, n=8), piece="column bases")
        m.add(sw.GOLD, *g.cyl((sx, -0.09, 0.22), (sx, -0.09, top_h - 0.24), 0.058, n=10), piece="edge ropes")
        m.add(MARBLE, *g.prism_n(sx, -0.09, top_h - 0.24, top_h - 0.12, 0.062, 0.098, n=8), piece="column capitals")


# --------------------------------------------------------------------------- 71. Built-in verandah bench (bangku serambi)
def _build_bangku_serambi(m: ds._Mesh, v: dict):
    length = float(v["length"])
    depth = float(v["depth"])
    seat_h = float(v["seat_height"])
    back_h = seat_h + 0.56

    # End posts & angled support brackets
    n_legs = max(2, int(round(length / 1.2)) + 1)
    xs = np.linspace(-length / 2 + 0.08, length / 2 - 0.08, n_legs)
    for x in xs:
        m.add(sw.BELIAN, *g.box(x - 0.05, -depth / 2, 0.0, x + 0.05, -depth / 2 + 0.10, seat_h), piece="front legs")
        m.add(sw.BELIAN, *g.box(x - 0.05, depth / 2 - 0.10, 0.0, x + 0.05, depth / 2, back_h), piece="back posts")
        m.add(sw.BELIAN, *g.box(x - 0.04, -depth / 2 + 0.08, seat_h - 0.10, x + 0.04, depth / 2 - 0.08, seat_h), piece="seat bearers")
        m.add(sw.TIMBER_LIGHT, *g.cyl((x, depth / 2 - 0.05, seat_h * 0.35), (x, -depth / 2 + 0.08, seat_h - 0.06), 0.032, n=6),
              piece="angled struts")

    # Slatted timber seat planks & scalloped front apron skirt
    n_slats = 4
    sw_d = (depth - 0.08) / n_slats
    for k in range(n_slats):
        y0 = -depth / 2 + 0.02 + k * sw_d
        m.add(sw.TIMBER_LIGHT, *g.box(-length / 2, y0, seat_h, length / 2, y0 + sw_d - 0.015, seat_h + 0.045), piece="seat planks")
    m.add(sw.GOLD, *g.box(-length / 2, -depth / 2 - 0.02, seat_h - 0.12, length / 2, -depth / 2 + 0.02, seat_h), piece="apron trim")

    # Serambi backrest balustrade railing
    g.add_balustrade(m, sw.TIMBER_LIGHT, (-length / 2 + 0.08, depth / 2 - 0.05, seat_h + 0.04),
                     (length / 2 - 0.08, depth / 2 - 0.05, seat_h + 0.04), h=back_h - seat_h - 0.04,
                     spacing=0.18, post_r=0.032, piece="backrest railing")


# --------------------------------------------------------------------------- 72. Full-height window with railing (tingkap labuh)
def _build_tingkap_labuh(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    rail_h = min(float(v["rail_height"]), h * 0.40)
    fr = min(0.09, w * 0.09, h * 0.05)
    trans_h = min(0.36, h * 0.16)
    shutter_top = h - trans_h

    # Outer floor-to-head timber window frame & threshold
    m.add(sw.BELIAN, *g.box(-w / 2 - fr, -0.05, 0.0, w / 2 + fr, d, 0.07), piece="floor sill")
    m.add(sw.BELIAN, *g.box(-w / 2 - fr, -0.05, 0.07, -w / 2 + 0.04, d, h + fr), piece="window frame")
    m.add(sw.BELIAN, *g.box(w / 2 - 0.04, -0.05, 0.07, w / 2 + fr, d, h + fr), piece="window frame")
    m.add(sw.BELIAN, *g.box(-w / 2 - fr, -0.05, h - 0.02, w / 2 + fr, d, h + fr), piece="window frame")
    m.add(sw.BELIAN, *g.box(-w / 2 + 0.04, -0.02, shutter_top, w / 2 - 0.04, d, shutter_top + 0.06), piece="transom bar")

    # Carved kepala tingkap fretwork transom at head
    g.add_lattice(m, sw.GOLD, -w / 2 + 0.05, w / 2 - 0.05, shutter_top + 0.06, h - 0.02, 0.03, 0.09,
                  nx=4, nz=1, bar=0.02, style="star", piece="head fretwork")

    # Fixed exterior cut-out jerejak safety balustrade across lower opening
    m.add(sw.BELIAN, *g.box(-w / 2 + 0.04, -0.03, rail_h - 0.06, w / 2 - 0.04, 0.04, rail_h), piece="railing top")
    n_bal = max(4, int(round((w - 0.10) / 0.16)))
    bw = (w - 0.10) / n_bal
    for i in range(n_bal):
        cx = -(w - 0.10) / 2 + (i + 0.5) * bw
        g.add_poly_y(m, sw.TIMBER_LIGHT, _cutout_baluster(cx, 0.07, rail_h - 0.05, bw * 0.68), -0.02, 0.03, piece="jerejak balusters")

    # Twin tall timber louvre shutter leaves recessed behind railing
    y_sh = max(0.06, d * 0.52)
    lw = (w - 0.10) / 2.0
    for sgn in (-1, 1):
        x0 = 0.01 if sgn > 0 else -lw - 0.01
        x1 = lw + 0.01 if sgn > 0 else -0.01
        g.add_lattice(m, sw.TIMBER_LIGHT, x0, x1, 0.08, shutter_top, y_sh - 0.02, y_sh + 0.02,
                      nx=1, nz=10, bar=0.038, style="louvre", piece="tall shutters")


# --------------------------------------------------------------------------- 73. Gable end vent panel (tebar layar)
def _build_tebar_layar(m: ds._Mesh, v: dict):
    w = float(v["width"])
    pitch = float(v["pitch"])
    rays = int(round(v["rays"]))
    h = (w / 2.0) * math.tan(math.radians(pitch))
    thick = 0.085

    # Triangular gable backing panel, moulded base frieze & stepped bargeboards (all y <= 0)
    tri = Polygon([(-w / 2, 0.0), (w / 2, 0.0), (0.0, h)])
    g.add_poly_y(m, sw.BELIAN, tri, -0.026, 0.0, piece="gable backing")
    m.add(sw.BELIAN, *g.box(-w / 2 - 0.06, -0.11, 0.0, w / 2 + 0.06, 0.0, 0.11), piece="base rail")
    m.add(sw.GOLD, *g.box(-w / 2 - 0.04, -0.118, 0.025, w / 2 + 0.04, -0.075, 0.075), piece="base trim")
    # Sloped outer verge bargeboards with lower upturned scroll horns & apex finial (strictly y <= 0)
    for sgn in (-1, 1):
        m.add(sw.BELIAN, *g.cyl((sgn * w / 2, -0.058, 0.04), (0.0, -0.058, h + 0.04), 0.052, n=6),
              piece="verge trim")
        m.add(sw.GOLD, *g.cyl((sgn * w / 2, -0.066, 0.06), (sgn * (w / 2 + 0.16), -0.066, 0.24),
                              0.036, 0.015, n=6), piece="corner horns")
    m.add(sw.GOLD, *g.cyl((0.0, -0.052, h), (0.0, -0.052, h + max(0.32, h * 0.22)), 0.042, 0.014, n=8),
          piece="apex finial")

    # Central carved sunburst half-disc, concentric inner arc & radiating sunburst vent slats
    hr = min(w * 0.18, h * 0.32)
    half_disc = Point(0.0, 0.10).buffer(hr, quad_segs=14).intersection(sbox(-hr, 0.10, hr, 0.10 + hr))
    g.add_poly_y(m, sw.GOLD, half_disc, -thick * 0.96, -0.022, piece="sunburst boss")
    ring_r = hr * 1.45
    arc_pts = [[ring_r * math.cos(a), -thick * 0.72, 0.10 + ring_r * math.sin(a)]
               for a in np.linspace(math.radians(12), math.radians(168), 15)]
    m.add(sw.GOLD, *g.pipe(arc_pts, 0.018, n=6), piece="sunburst ring")

    n_r = max(5, rays)
    for k in range(n_r):
        ang = math.radians(14) + math.radians(152) * k / max(1, n_r - 1)
        ca, sa = math.cos(ang), math.sin(ang)
        denom = abs(ca) * math.tan(math.radians(pitch)) + sa
        t_max = max(hr + 0.06, (h - 0.16) / max(0.15, denom))
        x1, z1 = t_max * ca, 0.10 + t_max * sa
        m.add(sw.TIMBER_LIGHT, *g.cyl((hr * 0.85 * ca, -thick * 0.62, 0.10 + hr * 0.85 * sa),
                                      (x1, -thick * 0.62, z1), 0.026, n=6), piece="sunburst slats")


# --------------------------------------------------------------------------- 74. Gabled entrance porch (anjung)
def _build_anjung_porch(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    stilt_h = float(v["stilt_height"])
    pitch = float(v["pitch"])
    eave_z = stilt_h + 2.45

    # Corner stilt posts on granite pads & deck platform
    for sx in (-w / 2 + 0.12, w / 2 - 0.12):
        for sy in (-d / 2 + 0.12, d / 2 - 0.12):
            m.add(sw.GRANITE, *g.box(sx - 0.16, sy - 0.16, 0.0, sx + 0.16, sy + 0.16, 0.18), piece="stone pads")
            m.add(sw.BELIAN, *g.box(sx - 0.075, sy - 0.075, 0.18, sx + 0.075, sy + 0.075, eave_z), piece="porch posts")
    m.add(sw.BELIAN, *g.box(-w / 2, -d / 2, stilt_h - 0.16, w / 2, d / 2, stilt_h), piece="floor frame")
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, -d / 2, stilt_h, w / 2, d / 2, stilt_h + 0.06), piece="deck planks")

    # Front timber entry steps rising to porch deck
    step_w = min(1.3, w * 0.48)
    n_st = max(2, int(round(stilt_h / 0.22)))
    g.add_stairs(m, sw.TIMBER_LIGHT, -step_w / 2, step_w / 2, -d / 2 - n_st * 0.26, -d / 2, 0.0, stilt_h, n_st, piece="entry stair")

    # Cut-out balustrades along both sides & flanking front entry opening
    for sx in (-w / 2 + 0.12, w / 2 - 0.12):
        g.add_balustrade(m, sw.TIMBER_LIGHT, (sx, -d / 2 + 0.12, stilt_h + 0.06), (sx, d / 2 - 0.12, stilt_h + 0.06),
                         h=0.88, spacing=0.22, post_r=0.036, piece="balustrades")
    for x0, x1 in ((-w / 2 + 0.12, -step_w / 2), (step_w / 2, w / 2 - 0.12)):
        if x1 - x0 > 0.18:
            g.add_balustrade(m, sw.TIMBER_LIGHT, (x0, -d / 2 + 0.12, stilt_h + 0.06), (x1, -d / 2 + 0.12, stilt_h + 0.06),
                             h=0.88, spacing=0.20, post_r=0.036, piece="balustrades")

    # Steep forward-facing gable roof (ridge along y), pemeleh bargeboards & apex finial
    z_top = g.add_gable_roof(m, sw.BELIAN, 0.0, 0.0, eave_z - 0.04, w, d, pitch, thick=0.10, overhang=0.35,
                             ridge_along_x=False, piece="porch roof")
    # Carved pemeleh gable boards & front finial
    m.add(sw.GOLD, *g.cyl((-w / 2 - 0.35, -d / 2 - 0.36, eave_z), (0.0, -d / 2 - 0.36, z_top), 0.06, n=6), piece="pemeleh boards")
    m.add(sw.GOLD, *g.cyl((w / 2 + 0.35, -d / 2 - 0.36, eave_z), (0.0, -d / 2 - 0.36, z_top), 0.06, n=6), piece="pemeleh boards")
    m.add(sw.GOLD, *g.cyl((0.0, -d / 2 - 0.36, z_top - 0.04), (0.0, -d / 2 - 0.36, z_top + 0.62), 0.055, 0.016, n=8),
          piece="gable finial")


# --------------------------------------------------------------------------- 75. House stilt frame on stone pads
def _build_stilt_frame(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    stilt_h = float(v["stilt_height"])
    bays_x = int(round(v["bays_x"]))
    bays_y = int(round(v["bays_y"]))
    xs = np.linspace(-w / 2 + 0.15, w / 2 - 0.15, max(2, bays_x + 1))
    ys = np.linspace(-d / 2 + 0.15, d / 2 - 0.15, max(2, bays_y + 1))

    # Grid of belian posts (tiang) on bevelled granite pads (pelapik)
    for x in xs:
        for y in ys:
            m.add(sw.GRANITE, *g.prism_n(x, y, 0.0, 0.22, 0.24, 0.18, n=4, phase=math.pi / 4), piece="stone pads")
            m.add(sw.BELIAN, *g.box(x - 0.08, y - 0.08, 0.22, x + 0.08, y + 0.08, stilt_h), piece="stilt posts")

    # Main girders (rasuk) running along x at each y-row + wind braces
    for y in ys:
        m.add(sw.BELIAN, *g.box(-w / 2, y - 0.075, stilt_h - 0.20, w / 2, y + 0.075, stilt_h), piece="main beams")
    for x in (xs[0], xs[-1]):
        m.add(sw.TIMBER_LIGHT, *g.cyl((x, ys[0], stilt_h * 0.35), (x, ys[1], stilt_h - 0.12), 0.04, n=6), piece="wind braces")

    # Closely spaced floor joists (gelegar) spanning along y across the girders
    n_joists = max(5, min(20, int(round(w / 0.55))))
    for i in range(n_joists):
        jx = -w / 2 + 0.08 + (w - 0.16) * i / max(1, n_joists - 1)
        m.add(sw.TIMBER_LIGHT, *g.box(jx - 0.04, -d / 2, stilt_h, jx + 0.04, d / 2, stilt_h + 0.12), piece="floor joists")


# --------------------------------------------------------------------------- 76. Kampung picket fence with cut-out heads
def _build_kampung_fence(m: ds._Mesh, v: dict):
    length = float(v["length"])
    h = float(v["height"])
    bays = int(round(v["bays"]))

    # Fence posts on stone foot blocks with turned pyramid caps
    xs = np.linspace(-length / 2 + 0.06, length / 2 - 0.06, max(2, bays + 1))
    for x in xs:
        m.add(sw.GRANITE, *g.box(x - 0.09, -0.09, 0.0, x + 0.09, 0.09, 0.12), piece="post bases")
        m.add(sw.BELIAN, *g.box(x - 0.06, -0.06, 0.12, x + 0.06, 0.06, h + 0.06), piece="fence posts")
        m.add(sw.GOLD, *g.prism_n(x, 0.0, h + 0.06, h + 0.20, 0.085, 0.015, n=4, phase=math.pi / 4), piece="post caps")

    # Twin horizontal rails
    m.add(sw.BELIAN, *g.box(-length / 2 + 0.06, -0.03, h * 0.22, length / 2 - 0.06, 0.03, h * 0.22 + 0.06), piece="rails")
    m.add(sw.BELIAN, *g.box(-length / 2 + 0.06, -0.03, h * 0.72, length / 2 - 0.06, 0.03, h * 0.72 + 0.06), piece="rails")

    # Closely spaced flat timber pickets with onion-arch / spade cut-out heads
    n_p = max(6, min(36, int(round(length / 0.16))))
    pitch = (length - 0.16) / n_p
    pw = min(0.10, pitch * 0.66)
    for i in range(n_p):
        cx = -(length - 0.16) / 2 + (i + 0.5) * pitch
        picket = Polygon([
            (cx - pw * 0.45, 0.06), (cx + pw * 0.45, 0.06),
            (cx + pw * 0.45, h * 0.76), (cx + pw * 0.56, h * 0.85),
            (cx, h), (cx - pw * 0.56, h * 0.85), (cx - pw * 0.45, h * 0.76),
        ])
        g.add_poly_y(m, sw.TIMBER_LIGHT, picket, -0.045, -0.018, piece="pickets")


# --------------------------------------------------------------------------- 77. Malay entrance stair with carved railing
def _build_malay_stair(m: ds._Mesh, v: dict):
    w = float(v["width"])
    rise = float(v["height"])
    steps = int(round(v["steps"]))
    run = max(1.0, steps * 0.28)
    y0 = -run / 2.0

    # Tiled lower concrete landing apron (first 2 low concrete plinth steps)
    apron_d = 0.58
    m.add(sw.TERRACOTTA, *g.box(-w / 2 - 0.16, y0 - apron_d, 0.0, w / 2 + 0.16, y0 + 0.10, 0.16), piece="tiled landing")

    # Timber steps rising from y0 to y0 + run
    g.add_stairs(m, sw.TIMBER_LIGHT, -w / 2, w / 2, y0, y0 + run, 0.0, rise, steps, piece="stair treads")

    # Flared-foot timber side stringers & carved newel posts with turned finials
    str_poly = Polygon([
        (y0 - 0.18, 0.0), (y0 + 0.28, 0.0), (y0 + run, rise - 0.24),
        (y0 + run, rise + 0.06), (y0, 0.26),
    ])
    for sx0, sx1 in ((-w / 2 - 0.08, -w / 2), (w / 2, w / 2 + 0.08)):
        g.add_poly_x(m, sw.BELIAN, str_poly, sx0, sx1, piece="stringers")
        sx = 0.5 * (sx0 + sx1)
        # Bottom & top carved newel posts
        m.add(sw.BELIAN, *g.box(sx - 0.06, y0 - 0.08, 0.0, sx + 0.06, y0 + 0.08, 1.05), piece="newel posts")
        m.add(sw.GOLD, *g.prism_n(sx, y0, 1.05, 1.24, 0.075, 0.02, n=8), piece="newel finials")
        m.add(sw.BELIAN, *g.box(sx - 0.06, y0 + run - 0.08, rise - 0.10, sx + 0.06, y0 + run + 0.08, rise + 0.98),
              piece="newel posts")
        m.add(sw.GOLD, *g.prism_n(sx, y0 + run, rise + 0.98, rise + 1.16, 0.075, 0.02, n=8), piece="newel finials")
        # Ramped handrail & balusters along flight
        m.add(sw.BELIAN, *g.cyl((sx, y0, 0.98), (sx, y0 + run, rise + 0.92), 0.045, n=8), piece="handrails")
        for k in range(1, max(3, steps)):
            f = k / max(3, steps)
            by = y0 + run * f
            bz = rise * f
            m.add(sw.TIMBER_LIGHT, *g.box(sx - 0.022, by - 0.032, bz + 0.06, sx + 0.022, by + 0.032, bz + 0.94),
                  piece="balusters")


# --------------------------------------------------------------------------- 78. Malay wakaf rest hut
def _build_wakaf_hut(m: ds._Mesh, v: dict):
    w = float(v["width"])
    deck_h = float(v["deck_height"])
    roof_h = float(v["roof_height"])
    eave_z = deck_h + 2.25

    # 4 corner belian posts on stone stumps + raised timber bench deck
    for sx in (-w / 2 + 0.14, w / 2 - 0.14):
        for sy in (-w / 2 + 0.14, w / 2 - 0.14):
            m.add(sw.GRANITE, *g.box(sx - 0.16, sy - 0.16, 0.0, sx + 0.16, sy + 0.16, 0.18), piece="stone stumps")
            m.add(sw.BELIAN, *g.box(sx - 0.075, sy - 0.075, 0.18, sx + 0.075, sy + 0.075, eave_z), piece="corner posts")
    m.add(sw.BELIAN, *g.box(-w / 2, -w / 2, deck_h - 0.14, w / 2, w / 2, deck_h), piece="deck frame")
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2 - 0.06, -w / 2 - 0.06, deck_h, w / 2 + 0.06, w / 2 + 0.06, deck_h + 0.07),
          piece="bench deck")

    # Low leaning backrest rails on 3 sides (open front -y)
    for p0, p1 in (((-w / 2 + 0.14, w / 2 - 0.14), (w / 2 - 0.14, w / 2 - 0.14)),
                   ((-w / 2 + 0.14, -w / 2 + 0.14), (-w / 2 + 0.14, w / 2 - 0.14)),
                   ((w / 2 - 0.14, -w / 2 + 0.14), (w / 2 - 0.14, w / 2 - 0.14))):
        g.add_balustrade(m, sw.TIMBER_LIGHT, (*p0, deck_h + 0.07), (*p1, deck_h + 0.07), h=0.62, spacing=0.22,
                         post_r=0.034, piece="backrest rails")

    # Two-tier Malay hipped roof with vented clerestory gap & mustaka finial
    over = w + 0.90
    z1 = g.add_hip_roof(m, sw.BELIAN, 0.0, 0.0, eave_z - 0.06, over, over, roof_h * 0.48, piece="lower roof")
    # Short vented clerestory collar
    cw = w * 0.56
    m.add(sw.TIMBER_LIGHT, *g.box(-cw / 2, -cw / 2, z1 - 0.25, cw / 2, cw / 2, z1 + 0.22), piece="vent collar")
    z2 = g.add_hip_roof(m, sw.BELIAN, 0.0, 0.0, z1 + 0.18, cw + 0.55, cw + 0.55, roof_h * 0.58, piece="upper roof")
    m.add(sw.GOLD, *g.cyl((0, 0, z2 - 0.04), (0, 0, z2 + 0.52), 0.07, 0.018, n=8), piece="roof finial")


# --------------------------------------------------------------------------- 79. Raised kitchen hearth with rack (dapur kayu)
def _build_dapur_hearth(m: ds._Mesh, v: dict):
    length = float(v["length"])
    depth = float(v["depth"])
    hearth_h = float(v["height"])
    rack_z = hearth_h + 0.85

    # 4 corner timber legs rising from floor through box hearth up to overhead para drying rack
    for sx in (-length / 2 + 0.07, length / 2 - 0.07):
        for sy in (-depth / 2 + 0.07, depth / 2 - 0.07):
            m.add(sw.BELIAN, *g.box(sx - 0.055, sy - 0.055, 0.0, sx + 0.055, sy + 0.055, rack_z + 0.08), piece="corner posts")

    # Waist-high timber hearth box filled with beaten clay/ash bed + firewood shelf below
    m.add(sw.TIMBER_LIGHT, *g.box(-length / 2 + 0.06, -depth / 2 + 0.06, 0.24, length / 2 - 0.06, depth / 2 - 0.06, 0.30),
          piece="firewood shelf")
    m.add(sw.BELIAN, *g.box(-length / 2, -depth / 2, hearth_h - 0.22, length / 2, depth / 2, hearth_h), piece="hearth box")
    m.add(EARTH, *g.box(-length / 2 + 0.07, -depth / 2 + 0.07, hearth_h - 0.06, length / 2 - 0.07, depth / 2 - 0.07, hearth_h + 0.02),
          piece="clay bed")

    # Twin ceramic tungku pot-stand rings + dark iron cooking pot & glowing firewood sticks
    n_t = 2 if length >= 1.4 else 1
    xs = [0.0] if n_t == 1 else [-length * 0.22, length * 0.22]
    for tx in xs:
        m.add(sw.TERRACOTTA, *g.prism_n(tx, 0.0, hearth_h + 0.02, hearth_h + 0.16, 0.16, 0.14, n=10), piece="tungku stands")
        m.add(ASH, *g.cyl((tx - 0.18, -0.10, hearth_h + 0.05), (tx + 0.14, 0.08, hearth_h + 0.05), 0.024, n=6), piece="firewood")
    # Cooking pot resting on first tungku
    m.add(sw.CAST_IRON, *g.prism_n(xs[0], 0.0, hearth_h + 0.14, hearth_h + 0.32, 0.15, 0.18, n=12), piece="cooking pot")

    # Slatted bamboo/timber para drying rack overhead
    m.add(sw.BELIAN, *g.box(-length / 2, -depth / 2, rack_z - 0.05, length / 2, -depth / 2 + 0.06, rack_z + 0.04), piece="rack frame")
    m.add(sw.BELIAN, *g.box(-length / 2, depth / 2 - 0.06, rack_z - 0.05, length / 2, depth / 2, rack_z + 0.04), piece="rack frame")
    n_slats = max(5, min(16, int(round(length / 0.14))))
    for i in range(n_slats):
        rx = -length / 2 + 0.08 + (length - 0.16) * i / max(1, n_slats - 1)
        m.add(sw.BAMBOO, *g.cyl((rx, -depth / 2 + 0.04, rack_z), (rx, depth / 2 - 0.04, rack_z), 0.018, n=6), piece="para slats")


# --------------------------------------------------------------------------- 80. Sarawak Malay house (house_malay)
def _build_house_malay(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    stilt_h = float(v["stilt_height"])
    pitch = float(v["roof_pitch"])

    wall_h = 2.8
    eave_z = stilt_h + wall_h
    serambi_d = d * 0.28
    ibu_y0 = -d / 2 + serambi_d
    ibu_y1 = d / 2
    dapur_w = w * 0.56
    dapur_d = d * 0.34

    # 1. Belian stilt grid on stepped granite batu alas pads with horizontal tie beams
    xs = np.linspace(-w / 2 + 0.22, w / 2 - 0.22, 4)
    ys = np.linspace(-d / 2 + 0.22, d / 2 - 0.22, 4)
    for x in xs:
        for y in ys:
            m.add(sw.GRANITE, *g.prism_n(x, y, 0.0, 0.20, 0.22, 0.16, n=4, phase=math.pi / 4), piece="stone pads")
            m.add(sw.BELIAN, *g.box(x - 0.09, y - 0.09, 0.18, x + 0.09, y + 0.09, stilt_h), piece="stilt posts")
    # Perimeter underfloor cross tie-rails (rasuk) stiffening stilts
    if stilt_h > 0.7:
        zt = stilt_h * 0.45
        for sy in (ys[0], ys[-1]):
            m.add(sw.BELIAN, *g.box(xs[0], sy - 0.05, zt - 0.05, xs[-1], sy + 0.05, zt + 0.05), piece="stilt rails")
        for sx in (xs[0], xs[-1]):
            m.add(sw.BELIAN, *g.box(sx - 0.05, ys[0], zt - 0.05, sx + 0.05, ys[-1], zt + 0.05), piece="stilt rails")
    # Rear dapur kitchen wing stilts
    for x in (-dapur_w / 2 + 0.18, 0.0, dapur_w / 2 - 0.18):
        m.add(sw.GRANITE, *g.prism_n(x, d / 2 + dapur_d - 0.18, 0.0, 0.20, 0.20, 0.15, n=4, phase=math.pi / 4),
              piece="stone pads")
        m.add(sw.BELIAN, *g.box(x - 0.08, d / 2 + dapur_d - 0.26, 0.18, x + 0.08, d / 2 + dapur_d - 0.10, stilt_h),
              piece="stilt posts")

    # 2. Timber floor deck spanning serambi, rumah ibu & dapur with moulded perimeter band
    m.add(sw.BELIAN, *g.box(-w / 2, -d / 2, stilt_h - 0.16, w / 2, d / 2, stilt_h), piece="floor frame")
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2 - 0.06, -d / 2 - 0.06, stilt_h, w / 2 + 0.06, d / 2 + 0.06, stilt_h + 0.08),
          piece="house floor")
    m.add(sw.TIMBER_LIGHT, *g.box(-dapur_w / 2, d / 2, stilt_h - 0.10, dapur_w / 2, d / 2 + dapur_d, stilt_h + 0.06),
          piece="dapur floor")

    # 3. Main rumah ibu walls & rear dapur walls with corner posts, tall tingkap labuh windows & kepala pintu
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, ibu_y0, stilt_h + 0.08, w / 2, ibu_y1, eave_z), piece="main walls")
    m.add(sw.TIMBER_LIGHT, *g.box(-dapur_w / 2, d / 2, stilt_h + 0.06, dapur_w / 2, d / 2 + dapur_d, stilt_h + 2.35),
          piece="dapur walls")
    # Dark belian corner pilasters & horizontal dado band framing rumah ibu
    for sx in (-w / 2, w / 2):
        for sy in (ibu_y0, ibu_y1):
            m.add(sw.BELIAN, *g.box(sx - 0.09, sy - 0.09, stilt_h + 0.08, sx + 0.09, sy + 0.09, eave_z),
                  piece="wall posts")
    # Tall louvered windows with jerejak spindles & gilded transoms on front AND side walls of rumah ibu
    for wx in (-w * 0.28, w * 0.28):
        m.add(sw.BELIAN, *g.box(wx - 0.46, ibu_y0 - 0.06, stilt_h + 0.12, wx + 0.46, ibu_y0 + 0.04, stilt_h + 2.30),
              piece="window frames")
        m.add(GLASS_TEAL, *g.box(wx - 0.36, ibu_y0 - 0.08, stilt_h + 0.90, wx + 0.36, ibu_y0 - 0.04, stilt_h + 1.98),
              piece="window shutters")
        m.add(sw.GOLD, *g.box(wx - 0.38, ibu_y0 - 0.09, stilt_h + 2.02, wx + 0.38, ibu_y0 - 0.04, stilt_h + 2.24),
              piece="window transoms")
        for bi in range(5):
            bx = wx - 0.30 + 0.60 * bi / 4.0
            m.add(sw.GOLD, *g.cyl((bx, ibu_y0 - 0.075, stilt_h + 0.16), (bx, ibu_y0 - 0.075, stilt_h + 0.86),
                                  0.018, n=6), piece="window railings")
    # Side wall windows on both flanks of rumah ibu
    ibu_cy = 0.5 * (ibu_y0 + ibu_y1)
    for sgn in (-1, 1):
        wx_s = sgn * w / 2
        for wy in (ibu_cy - (ibu_y1 - ibu_y0) * 0.22, ibu_cy + (ibu_y1 - ibu_y0) * 0.22):
            m.add(sw.BELIAN, *g.box(wx_s - 0.04, wy - 0.42, stilt_h + 0.14, wx_s + 0.04, wy + 0.42, stilt_h + 2.20),
                  piece="window frames")
            m.add(GLASS_TEAL, *g.box(wx_s + sgn * 0.02, wy - 0.34, stilt_h + 0.88,
                                     wx_s + sgn * 0.06, wy + 0.34, stilt_h + 1.96), piece="window shutters")
            m.add(sw.GOLD, *g.box(wx_s + sgn * 0.02, wy - 0.35, stilt_h + 2.00,
                                  wx_s + sgn * 0.06, wy + 0.35, stilt_h + 2.16), piece="window transoms")
    # Central front entry doorway with gilded kepala pintu transom crest
    m.add(sw.BELIAN, *g.box(-0.56, ibu_y0 - 0.07, stilt_h + 0.08, 0.56, ibu_y0 + 0.04, stilt_h + 2.34),
          piece="front doorway")
    m.add(sw.GOLD, *g.box(-0.48, ibu_y0 - 0.09, stilt_h + 2.00, 0.48, ibu_y0 - 0.04, stilt_h + 2.28),
          piece="door transom")

    # 4. Serambi front verandah posts, corner sesiku brackets, balustrade, scalloped valance & stair with handrails
    ser_eave = stilt_h + 2.35
    for x in xs:
        m.add(sw.BELIAN, *g.box(x - 0.075, -d / 2 + 0.08, stilt_h + 0.08, x + 0.075, -d / 2 + 0.22, ser_eave),
              piece="verandah posts")
    # Corner diagonal sesiku keluang brackets under verandah eave beam
    for i in range(len(xs) - 1):
        m.add(sw.GOLD, *g.cyl((xs[i], -d / 2 + 0.15, ser_eave - 0.44),
                              (xs[i] + 0.38, -d / 2 + 0.15, ser_eave - 0.04), 0.026, n=6), piece="eave brackets")
        m.add(sw.GOLD, *g.cyl((xs[i + 1], -d / 2 + 0.15, ser_eave - 0.44),
                              (xs[i + 1] - 0.38, -d / 2 + 0.15, ser_eave - 0.04), 0.026, n=6), piece="eave brackets")
    step_w = min(1.5, w * 0.28)
    g.add_balustrade(m, sw.TIMBER_LIGHT, (-w / 2 + 0.14, -d / 2 + 0.15, stilt_h + 0.08),
                     (-step_w / 2, -d / 2 + 0.15, stilt_h + 0.08), h=0.88, spacing=0.22, post_r=0.036,
                     piece="verandah rails")
    g.add_balustrade(m, sw.TIMBER_LIGHT, (step_w / 2, -d / 2 + 0.15, stilt_h + 0.08),
                     (w / 2 - 0.14, -d / 2 + 0.15, stilt_h + 0.08), h=0.88, spacing=0.22, post_r=0.036,
                     piece="verandah rails")
    for sx in (-w / 2 + 0.14, w / 2 - 0.14):
        g.add_balustrade(m, sw.TIMBER_LIGHT, (sx, -d / 2 + 0.15, stilt_h + 0.08),
                         (sx, ibu_y0 - 0.06, stilt_h + 0.08), h=0.88, spacing=0.24, post_r=0.036,
                         piece="verandah rails")
    n_st = max(3, int(round(stilt_h / 0.22)))
    st_y0 = -d / 2 - n_st * 0.26
    g.add_stairs(m, sw.TIMBER_LIGHT, -step_w / 2, step_w / 2, st_y0, -d / 2, 0.0, stilt_h, n_st,
                 piece="front steps")
    # Stair stringer handrails & bottom newel posts with golden finial caps
    for sx in (-step_w / 2 - 0.03, step_w / 2 + 0.03):
        m.add(sw.BELIAN, *g.box(sx - 0.05, st_y0 - 0.05, 0.0, sx + 0.05, st_y0 + 0.05, 0.92), piece="stair newels")
        m.add(sw.GOLD, *g.prism_n(sx, st_y0, 0.92, 1.08, 0.06, 0.02, n=8), piece="newel caps")
        m.add(sw.BELIAN, *g.cyl((sx, st_y0, 0.88), (sx, -d / 2 + 0.15, stilt_h + 0.94), 0.038, n=8),
              piece="stair handrails")
    # Scalloped carved golden valance drops under verandah eaves
    m.add(sw.GOLD, *g.box(-w / 2 - 0.30, -d / 2 - 0.24, ser_eave - 0.10, w / 2 + 0.30, -d / 2 - 0.18, ser_eave),
          piece="eave valance")
    n_dr = max(10, min(26, int(round((w + 0.6) / 0.38))))
    dw = (w + 0.56) / n_dr
    for i in range(n_dr):
        cx = -(w + 0.56) / 2 + (i + 0.5) * dw
        drop = Polygon([(cx - dw * 0.42, ser_eave - 0.09), (cx + dw * 0.42, ser_eave - 0.09), (cx, ser_eave - 0.32)])
        g.add_poly_y(m, sw.GOLD, drop, -d / 2 - 0.23, -d / 2 - 0.19, piece="eave valance")

    # 5. Stepped roofs: tall steep main rumah ibu gable with tebar layar, pemeleh, ridge crest & lower verandah skirt
    ibu_d = ibu_y1 - ibu_y0
    over_m = 0.48
    z_top = g.add_gable_roof(m, sw.BELIAN, 0.0, ibu_cy, eave_z - 0.04, w, ibu_d, pitch, thick=0.11, overhang=over_m,
                             ridge_along_x=True, piece="main roof")
    # Gable tebar layar infills & golden pemeleh bargeboards at left/right main gables
    span_y = ibu_d / 2 + over_m
    rise_m = span_y * math.tan(math.radians(pitch))
    tri = Polygon([(ibu_cy - span_y, eave_z - 0.04), (ibu_cy + span_y, eave_z - 0.04),
                   (ibu_cy, eave_z - 0.04 + rise_m)])
    for sgn in (-1, 1):
        gx = sgn * (w / 2 + over_m * 0.72)
        g.add_poly_x(m, sw.TIMBER_LIGHT, tri, gx - 0.04, gx + 0.04, piece="gable infills")
        bx = sgn * (w / 2 + over_m + 0.02)
        m.add(sw.GOLD, *g.cyl((bx, ibu_cy - span_y, eave_z - 0.04), (bx, ibu_cy, z_top), 0.065, n=6),
              piece="bargeboards")
        m.add(sw.GOLD, *g.cyl((bx, ibu_cy + span_y, eave_z - 0.04), (bx, ibu_cy, z_top), 0.065, n=6),
              piece="bargeboards")
    # Copper ridge cap & turned golden tunjuk langit finials at main ridge ends
    m.add(sw.COPPER, *g.cyl((-w / 2 - over_m, ibu_cy, z_top), (w / 2 + over_m, ibu_cy, z_top), 0.085, n=8),
          piece="ridge cap")
    for sx in (-w / 2 - over_m, w / 2 + over_m):
        prof_f = [(0, 0), (0.08, 0), (0.10, 0.18), (0.05, 0.36), (0.08, 0.56), (0.02, 0.80), (0, 0.88)]
        m.add(sw.GOLD, *g.lathe(prof_f, n=12, cx=sx, cy=ibu_cy, cz=z_top - 0.04), piece="gable finials")
    # Lower verandah lean-to roof skirt
    ver_prof = Polygon([
        (-d / 2 - 0.35, ser_eave - 0.06), (ibu_y0 + 0.15, eave_z + 0.10),
        (ibu_y0 + 0.15, eave_z + 0.20), (-d / 2 - 0.35, ser_eave + 0.04),
    ])
    g.add_poly_x(m, sw.BELIAN, ver_prof, -w / 2 - 0.38, w / 2 + 0.38, piece="verandah roof")
    # Rear dapur gable roof with ridge finial
    z_dap = g.add_gable_roof(m, sw.ATAP, 0.0, d / 2 + dapur_d / 2, stilt_h + 2.30, dapur_w, dapur_d, 34.0,
                             thick=0.09, overhang=0.35, ridge_along_x=False, piece="dapur roof")
    m.add(sw.GOLD, *g.cyl((0.0, d / 2 + dapur_d + 0.34, z_dap - 0.04),
                          (0.0, d / 2 + dapur_d + 0.34, z_dap + 0.46), 0.05, 0.016, n=8), piece="dapur finial")


DESIGNS = (
    ds.Design("ml_cusped_arch", KIND, "Cusped arch", "wall",
              "Multifoil scalloped cusped archway with gilded inner rim, flanking pilasters and rosette spandrels.",
              (_P("width", "Width", 1.8, 0.9, 3.8, 0.1), _P("height", "Height", 3.0, 1.8, 4.5, 0.1),
               _P("depth", "Push in", 0.35, 0.15, 0.8, 0.05))),
    ds.Design("ml_domed_arcade", KIND, "Domed arcade", "ground",
              "Courtyard riwaq arcade of pointed arches on marble columns crowned with a lead dome over each bay.",
              (_P("bays", "Arcade bays", 3, 2, 7, 1, "", 0), _P("bay_width", "Bay width", 3.2, 2.2, 5.0, 0.2),
               _P("height", "Height", 5.2, 3.8, 7.0, 0.2))),
    ds.Design("ml_sadirvan_fountain", KIND, "Ablution fountain", "ground",
              "Octagonal sadirvan mosque ablution basin with brass taps, stone seats and a domed column pavilion.",
              (_P("diameter", "Diameter", 4.6, 3.0, 9.0, 0.2), _P("height", "Height", 5.2, 3.2, 8.5, 0.2),
               _P("sides", "Sides", 8, 6, 10, 2, "", 0))),
    ds.Design("ml_half_dome", KIND, "Half dome", "ground",
              "Quarter-sphere lead semi-dome over a windowed semicircular drum with front spanning arch and ribs.",
              (_P("diameter", "Diameter", 6.0, 3.0, 16.0, 0.5), _P("rise", "Dome rise", 3.2, 1.5, 8.0, 0.2),
               _P("windows", "Drum windows", 7, 3, 11, 2, "", 0))),
    ds.Design("ml_wall_medallion", KIND, "Wall medallion", "facade",
              "Large circular mosque calligraphy medallion framed in stepped gilded rings with a central star motif.",
              (_P("width", "Diameter", 2.0, 0.9, 5.0, 0.1), _P("rings", "Border rings", 2, 1, 3, 1, "", 0))),
    ds.Design("ml_alem_finial", KIND, "Alem crescent finial", "ground",
              "Turned gilded mosque dome alem spire with stacked shrinking spheres and an upward-open crescent moon.",
              (_P("height", "Height", 2.0, 0.8, 5.0, 0.2), _P("balls", "Stacked balls", 3, 1, 5, 1, "", 0))),
    ds.Design("ml_ring_chandelier", KIND, "Mosque ring chandelier", "ground",
              "Multi-tier circular gilded mosque chandelier hung by chains with glowing amber glass globe lamps.",
              (_P("diameter", "Diameter", 3.4, 1.6, 9.0, 0.2), _P("tiers", "Ring tiers", 2, 1, 3, 1, "", 0),
               _P("drop", "Hang height", 3.6, 2.0, 6.0, 0.2))),
    ds.Design("ml_pencil_minaret", KIND, "Pencil minaret", "ground",
              "Slender fluted Turkish minaret on a square plinth with corbelled serefe balconies and conical spire.",
              (_P("width", "Shaft width", 2.4, 1.4, 4.2, 0.2), _P("height", "Height", 16.0, 10.0, 36.0, 1.0),
               _P("balconies", "Balconies", 2, 1, 3, 1, "", 0))),
    ds.Design("ml_turkish_dome", KIND, "Turkish windowed dome", "ground",
              "Shallow lead-grey mosque dome resting on a window-pierced circular drum reinforced by buttress ribs.",
              (_P("diameter", "Diameter", 8.0, 4.0, 20.0, 0.5), _P("rise", "Dome rise", 3.4, 1.6, 8.0, 0.2),
               _P("windows", "Drum windows", 16, 8, 24, 2, "", 0))),
    ds.Design("ml_pishtaq_arch", KIND, "Pishtaq arch", "wall",
              "Persian four-centred pointed arch inside a tall rectangular pishtaq frame with frieze and cornice.",
              (_P("width", "Width", 2.2, 1.0, 4.0, 0.1), _P("height", "Height", 3.2, 2.0, 4.5, 0.1),
               _P("depth", "Push in", 0.40, 0.2, 0.9, 0.05))),
    ds.Design("ml_bangku_serambi", KIND, "Verandah bench", "ground",
              "Built-in Malay bangku serambi timber verandah bench with slatted seat, angled struts and backrest rail.",
              (_P("length", "Length", 2.4, 1.0, 5.0, 0.2), _P("depth", "Seat depth", 0.48, 0.32, 0.65, 0.02),
               _P("seat_height", "Seat height", 0.45, 0.35, 0.55, 0.02))),
    ds.Design("ml_tingkap_labuh", KIND, "Tall Malay window", "wall",
              "Floor-to-head tingkap labuh window with cut-out jerejak safety railing, tall louvres and carved head.",
              (_P("width", "Width", 1.1, 0.7, 1.6, 0.1), _P("height", "Height", 2.3, 1.6, 2.8, 0.1),
               _P("depth", "Push in", 0.22, 0.12, 0.45, 0.05), _P("rail_height", "Railing", 0.75, 0.45, 1.0, 0.05))),
    ds.Design("ml_tebar_layar", KIND, "Tebar layar gable", "facade",
              "Triangular Malay gable vent panel filled with radiating sunburst timber slats around a carved half-disc.",
              (_P("width", "Gable span", 4.2, 1.6, 9.0, 0.2), _P("pitch", "Roof pitch", 44, 30, 60, 1, "°", 0),
               _P("rays", "Sunburst slats", 9, 5, 15, 2, "", 0))),
    ds.Design("ml_anjung_porch", KIND, "Gabled Malay porch", "ground",
              "Raised stilt anjung entrance porch with front steps, cut-out balustrades and a steep gable roof.",
              (_P("width", "Width", 2.8, 1.8, 4.2, 0.2), _P("depth", "Depth", 2.0, 1.2, 3.0, 0.2),
               _P("stilt_height", "Stilt height", 1.2, 0.5, 2.2, 0.1), _P("pitch", "Roof pitch", 46, 32, 60, 1, "°", 0))),
    ds.Design("ml_stilt_frame", KIND, "House stilt frame", "ground",
              "Malay house timber underframe of belian posts on stone pads carrying main girders and floor joists.",
              (_P("width", "Width", 6.0, 3.0, 12.0, 0.5), _P("depth", "Depth", 4.8, 2.4, 9.0, 0.4),
               _P("stilt_height", "Stilt height", 1.6, 0.7, 2.8, 0.1),
               _P("bays_x", "Bays across", 3, 1, 5, 1, "", 0), _P("bays_y", "Bays deep", 2, 1, 4, 1, "", 0))),
    ds.Design("ml_kampung_fence", KIND, "Kampung fence", "ground",
              "Village timber picket fence with spade-headed pickets, horizontal rails and capped posts on stone pads.",
              (_P("length", "Length", 4.0, 1.5, 10.0, 0.5), _P("height", "Height", 1.1, 0.6, 1.6, 0.1),
               _P("bays", "Post bays", 2, 1, 5, 1, "", 0))),
    ds.Design("ml_malay_stair", KIND, "Malay entry stair", "ground",
              "Straight timber entrance stair on a tiled landing apron with flared stringers, newel finials and rails.",
              (_P("width", "Width", 1.3, 0.8, 2.0, 0.1), _P("height", "Climb", 1.6, 0.8, 3.2, 0.1),
               _P("steps", "Steps", 7, 4, 14, 1, "", 0))),
    ds.Design("ml_wakaf_hut", KIND, "Malay wakaf shelter", "ground",
              "Open kampung rest hut on four belian posts with raised bench deck, backrests and two-tier hip roof.",
              (_P("width", "Width", 3.2, 2.0, 5.5, 0.2), _P("deck_height", "Deck height", 0.55, 0.25, 1.0, 0.05),
               _P("roof_height", "Roof rise", 2.2, 1.2, 3.6, 0.2))),
    ds.Design("ml_dapur_hearth", KIND, "Kitchen hearth", "ground",
              "Waist-high Malay timber kitchen hearth filled with clay, tungku pot stands, pot and slatted para rack.",
              (_P("length", "Length", 1.8, 1.0, 3.0, 0.1), _P("depth", "Depth", 0.85, 0.6, 1.2, 0.05),
               _P("height", "Hearth height", 0.78, 0.55, 0.95, 0.05))),
    ds.Design("house_malay", KIND, "Malay stilt house", "ground",
              "Complete Sarawak Malay stilt house with serambi verandah, tall windows, rear dapur and steep gable roof.",
              (_P("width", "Width", 7.6, 5.0, 12.0, 0.4), _P("depth", "Depth", 6.4, 4.4, 10.0, 0.4),
               _P("stilt_height", "Stilt height", 1.6, 0.8, 2.6, 0.1),
               _P("roof_pitch", "Roof pitch", 48, 35, 60, 1, "°", 0))),
)

BUILDERS = {
    "ml_cusped_arch": _build_cusped_arch,
    "ml_domed_arcade": _build_domed_arcade,
    "ml_sadirvan_fountain": _build_sadirvan_fountain,
    "ml_half_dome": _build_half_dome,
    "ml_wall_medallion": _build_wall_medallion,
    "ml_alem_finial": _build_alem_finial,
    "ml_ring_chandelier": _build_ring_chandelier,
    "ml_pencil_minaret": _build_pencil_minaret,
    "ml_turkish_dome": _build_turkish_dome,
    "ml_pishtaq_arch": _build_pishtaq_arch,
    "ml_bangku_serambi": _build_bangku_serambi,
    "ml_tingkap_labuh": _build_tingkap_labuh,
    "ml_tebar_layar": _build_tebar_layar,
    "ml_anjung_porch": _build_anjung_porch,
    "ml_stilt_frame": _build_stilt_frame,
    "ml_kampung_fence": _build_kampung_fence,
    "ml_malay_stair": _build_malay_stair,
    "ml_wakaf_hut": _build_wakaf_hut,
    "ml_dapur_hearth": _build_dapur_hearth,
    "house_malay": _build_house_malay,
}

OUTLINES = {
    "ml_cusped_arch": lambda w, h: g.arch_outline(w, h, "cusped", lobes=7),
    "ml_pishtaq_arch": lambda w, h: g.arch_outline(w, h, "four_center"),
}

sw.register(
    DESIGNS,
    BUILDERS,
    outlines=OUTLINES,
    doorlike=("ml_cusped_arch", "ml_pishtaq_arch", "ml_tingkap_labuh"),
    on_ridge=("ml_alem_finial",),
    words=WORDS,
)
