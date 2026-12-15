"""Mosque & Malay pieces, part 3 (items 41-60 of the Mosque & Malay catalogue): limas hip roof with ridge gablets,
carved door head panel (kepala pintu), carved window head panel (kepala tingkap), folding X-shaped book stand (rehal),
mosque beduk drum on stand, fixed louvre window (window_louvre_shutter / tingkap ram), Malay grave headstone pair
(batu nisan), ceremonial main post (tiang seri), speaker's dais with canopy, folded-plate pyramid roof crown, deep
precast sunscreen facade grid, ablution tap row with seats (tempat wuduk), mosque gateway arch, prayer hall partition
screen (tabir), heroes memorial pillar (tugu), tidal fish fence trap, roof with many small domes, horseshoe arch
opening, small domed kiosk (chhatri) and geometric star jali screen."""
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
HIDE = (212, 194, 154)
TILE_BLUE = (44, 96, 136)
CARPET_RED = (146, 36, 40)

WORDS = {
    MARBLE: "marble",
    LEAD_GREY: "lead grey",
    GLASS_TEAL: "teal glass",
    HIDE: "drum hide",
    TILE_BLUE: "blue tile",
    CARPET_RED: "crimson drape",
}


def _star8_poly(cx: float, cz: float, r_out: float, r_in: float) -> Polygon:
    pts = []
    for k in range(16):
        ang = k * math.pi / 8.0
        r = r_out if k % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cz + r * math.sin(ang)))
    return Polygon(pts)


# --------------------------------------------------------------------------- 41. Limas hip roof with ridge gablets
def _build_limas_roof(m: ds._Mesh, v: dict):
    w, d = float(v["width"]), float(v["depth"])
    pitch = float(v["pitch"])
    overhang = float(v["overhang"])

    # Lower wall-plate beam, exposed eave rafter tails & wide overhanging eave skirt
    skirt_w = w + 2.0 * overhang
    skirt_d = d + 2.0 * overhang
    skirt_h = overhang * 0.42
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, -d / 2, 0.0, w / 2, d / 2, 0.20), piece="wall plate")
    z_eave = 0.14
    z_break = z_eave + max(0.20, skirt_h)
    # Exposed perimeter rafter tails supporting overhanging eave skirt
    nx_r = max(4, min(12, int(round(w / 1.2))))
    for i in range(nx_r):
        rx = -w / 2 + w * (i + 0.5) / nx_r
        m.add(sw.TIMBER_LIGHT, *g.box(rx - 0.04, -skirt_d / 2 + 0.08, z_eave - 0.05,
                                      rx + 0.04, skirt_d / 2 - 0.08, z_eave + 0.04), piece="eave rafters")
    ny_r = max(4, min(12, int(round(d / 1.2))))
    for j in range(ny_r):
        ry = -d / 2 + d * (j + 0.5) / ny_r
        m.add(sw.TIMBER_LIGHT, *g.box(-skirt_w / 2 + 0.08, ry - 0.04, z_eave - 0.05,
                                      skirt_w / 2 - 0.08, ry + 0.04, z_eave + 0.04), piece="eave rafters")

    r_bot = np.array([
        [-skirt_w / 2, -skirt_d / 2, z_eave], [skirt_w / 2, -skirt_d / 2, z_eave],
        [skirt_w / 2, skirt_d / 2, z_eave], [-skirt_w / 2, skirt_d / 2, z_eave],
    ])
    r_top = np.array([
        [-w / 2, -d / 2, z_break], [w / 2, -d / 2, z_break],
        [w / 2, d / 2, z_break], [-w / 2, d / 2, z_break],
    ])
    m.add(sw.TERRACOTTA, *g.loft([r_bot, r_top], closed=False), piece="eave skirt")

    # Carved golden fascia band framing the lower eave perimeter
    for sgn in (-1, 1):
        m.add(sw.GOLD, *g.box(-skirt_w / 2, sgn * skirt_d / 2 - 0.05, z_eave - 0.10,
                              skirt_w / 2, sgn * skirt_d / 2 + 0.05, z_eave + 0.02), piece="eave fascia")
        m.add(sw.GOLD, *g.box(sgn * skirt_w / 2 - 0.05, -skirt_d / 2, z_eave - 0.10,
                              sgn * skirt_w / 2 + 0.05, skirt_d / 2, z_eave + 0.02), piece="eave fascia")

    # Steep five-ridge limas hip core
    upper_h = max(0.8, (min(w, d) / 2.0) * math.tan(math.radians(pitch)))
    z_top = g.add_hip_roof(m, sw.TERRACOTTA, 0.0, 0.0, z_break - 0.04, w + 0.12, d + 0.12, upper_h, piece="limas hip")

    # Small vented gablets, copper hip ridge caps, ridge cresting & turned finials
    gab_h = min(0.85, upper_h * 0.34)
    gab_w = min(1.3, min(w, d) * 0.34)
    if w >= d:
        rx = max(0.30, (w - d) / 2.0)
        for sgn in (-1, 1):
            gx = sgn * (rx + 0.18)
            tri = Polygon([(-gab_w / 2, z_top - gab_h), (gab_w / 2, z_top - gab_h), (0.0, z_top + 0.04)])
            g.add_poly_x(m, sw.BELIAN, tri, gx - 0.14, gx + 0.14, piece="ridge gablets")
            # Slatted timber vent infill on gablet face
            for lv in range(3):
                lz = z_top - gab_h * (0.28 + 0.22 * lv)
                lw_l = gab_w * (0.28 + 0.18 * lv)
                m.add(sw.TIMBER_LIGHT, *g.box(gx + sgn * 0.12, -lw_l / 2, lz,
                                              gx + sgn * 0.18, lw_l / 2, lz + 0.05), piece="gablet louvers")
            prof_f = [(0, 0), (0.075, 0), (0.085, 0.16), (0.04, 0.32), (0.06, 0.44), (0.015, 0.62), (0, 0.68)]
            m.add(sw.GOLD, *g.lathe(prof_f, n=10, cx=gx, cy=0.0, cz=z_top - 0.02), piece="ridge finials")
        m.add(sw.BELIAN, *g.cyl((-rx - 0.22, 0.0, z_top + 0.02), (rx + 0.22, 0.0, z_top + 0.02), 0.09, n=8),
              piece="ridge cap")
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.add(sw.COPPER, *g.cyl((sx * skirt_w / 2, sy * skirt_d / 2, z_eave + 0.02),
                                        (sx * w / 2, sy * d / 2, z_break + 0.02), 0.06, 0.055, n=6), piece="hip ridges")
                m.add(sw.COPPER, *g.cyl((sx * w / 2, sy * d / 2, z_break + 0.02),
                                        (sx * rx, 0.0, z_top + 0.02), 0.06, 0.05, n=6), piece="hip ridges")
    else:
        ry = max(0.30, (d - w) / 2.0)
        for sgn in (-1, 1):
            gy = sgn * (ry + 0.18)
            tri = Polygon([(-gab_w / 2, z_top - gab_h), (gab_w / 2, z_top - gab_h), (0.0, z_top + 0.04)])
            g.add_poly_y(m, sw.BELIAN, tri, gy - 0.14, gy + 0.14, piece="ridge gablets")
            for lv in range(3):
                lz = z_top - gab_h * (0.28 + 0.22 * lv)
                lw_l = gab_w * (0.28 + 0.18 * lv)
                m.add(sw.TIMBER_LIGHT, *g.box(-lw_l / 2, gy + sgn * 0.12, lz,
                                              lw_l / 2, gy + sgn * 0.18, lz + 0.05), piece="gablet louvers")
            prof_f = [(0, 0), (0.075, 0), (0.085, 0.16), (0.04, 0.32), (0.06, 0.44), (0.015, 0.62), (0, 0.68)]
            m.add(sw.GOLD, *g.lathe(prof_f, n=10, cx=0.0, cy=gy, cz=z_top - 0.02), piece="ridge finials")
        m.add(sw.BELIAN, *g.cyl((0.0, -ry - 0.22, z_top + 0.02), (0.0, ry + 0.22, z_top + 0.02), 0.09, n=8),
              piece="ridge cap")
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.add(sw.COPPER, *g.cyl((sx * skirt_w / 2, sy * skirt_d / 2, z_eave + 0.02),
                                        (sx * w / 2, sy * d / 2, z_break + 0.02), 0.06, 0.055, n=6), piece="hip ridges")
                m.add(sw.COPPER, *g.cyl((sx * w / 2, sy * d / 2, z_break + 0.02),
                                        (0.0, sy * ry, z_top + 0.02), 0.06, 0.05, n=6), piece="hip ridges")

    # Upturned corner horns at the four hip corners
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * skirt_w / 2, sy * skirt_d / 2
            m.add(sw.GOLD, *g.cyl((cx, cy, z_eave), (cx + sx * 0.32, cy + sy * 0.32, z_eave + 0.40), 0.06, 0.022, n=6),
                  piece="corner horns")


# --------------------------------------------------------------------------- 42. Carved door head panel (kepala pintu)
def _build_kepala_pintu(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    thick = 0.055
    fr = min(0.06, w * 0.06, h * 0.14)

    # Outer moulded frame with arched onion-crested top (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, fr), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, -w / 2 + fr, 0.0, h * 0.78), piece="frame")
    m.add(sw.BELIAN, *g.box(w / 2 - fr, -thick, 0.0, w / 2, 0.0, h * 0.78), piece="frame")
    crest = g.arch_poly(w, h, "ogee").difference(g.arch_poly(w - 2 * fr, h - fr, "ogee"))
    g.add_poly_y(m, sw.BELIAN, crest, -thick, 0.0, piece="ogee crest")

    # Radial fanlight bars & pierced floral scroll medallion inside kepala pintu
    n_rays = 7
    for k in range(n_rays):
        ang = math.radians(15) + math.radians(150) * k / (n_rays - 1)
        m.add(sw.TIMBER_LIGHT, *g.cyl((0.0, -thick * 0.52, fr),
                                      ((w * 0.44) * math.cos(ang), -thick * 0.52, fr + (h * 0.74) * math.sin(ang)),
                                      0.016, n=6), piece="fanlight rays")
    # Central pierced floral boss & flanking scroll rings (kept strictly within y <= 0)
    br = min(w * 0.16, h * 0.32)
    tr1 = min(thick * 0.36, max(0.012, br * 0.20))
    tr2 = min(thick * 0.32, max(0.010, br * 0.16))
    m.add(sw.GOLD, *g.torus((0.0, -thick * 0.55, fr + h * 0.34), (0, 1, 0), br, tr1, n1=16, n2=6),
          piece="carved scrolls")
    for sx in (-w * 0.26, w * 0.26):
        m.add(sw.GOLD, *g.torus((sx, -thick * 0.55, fr + h * 0.26), (0, 1, 0), br * 0.65, tr2, n1=12, n2=6),
              piece="carved scrolls")


# --------------------------------------------------------------------------- 43. Carved window head panel (kepala tingkap)
def _build_kepala_tingkap(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    stars = int(round(v["stars"]))
    thick = 0.05
    fr = min(0.055, w * 0.06, h * 0.15)

    # Outer timber transom frame with beaded cornice (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, fr), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, h - fr, w / 2, 0.0, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, fr, -w / 2 + fr, 0.0, h - fr), piece="frame")
    m.add(sw.BELIAN, *g.box(w / 2 - fr, -thick, fr, w / 2, 0.0, h - fr), piece="frame")
    m.add(sw.GOLD, *g.box(-w / 2 - 0.02, -thick - 0.02, h - 0.03, w / 2 + 0.02, 0.0, h + 0.02), piece="cornice bead")

    # Pierced awan larat / geometric star bosses linked by horizontal & diagonal laths
    iw, ih = w - 2 * fr, h - 2 * fr
    g.add_lattice(m, sw.TIMBER_LIGHT, -w / 2 + fr, w / 2 - fr, fr, h - fr, -thick * 0.80, -thick * 0.20,
                  nx=max(2, stars), nz=1, bar=0.018, style="diamond", piece="transom lattice")
    cell_w = iw / max(1, stars)
    sr = min(cell_w * 0.34, ih * 0.40)
    for i in range(max(1, stars)):
        cx = -w / 2 + fr + (i + 0.5) * cell_w
        st = _star8_poly(cx, h * 0.5, sr, sr * 0.50)
        g.add_poly_y(m, sw.GOLD, st, -thick * 0.92, -thick * 0.14, piece="carved stars")


# --------------------------------------------------------------------------- 44. Folding X-shaped book stand (rehal)
def _build_rehal_stand(m: ds._Mesh, v: dict):
    length = float(v["length"])
    w = float(v["width"])
    angle_deg = float(v["angle"])
    thick = max(0.018, length * 0.05)

    # Two interlocking carved boards crossing in an X to form an open V cradle on top
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    cz = length * 0.44 * sa
    for sgn in (-1, 1):
        u = np.array([sgn * ca, 0.0, sa])
        n = np.array([-sgn * sa, 0.0, ca])
        # Main inclined carved board plank + inset gilded border trim along edges
        m.add(sw.BELIAN, *g.obox((0.0, 0.0, cz), u * (length * 0.50), (0, w * 0.50, 0), n * (thick * 0.5)),
              piece="carved boards")
        for sy in (-w * 0.42, w * 0.42):
            m.add(sw.GOLD, *g.obox((0.0, sy, cz), u * (length * 0.44), (0, w * 0.045, 0), n * (thick * 0.62)),
                  piece="inlay strips")
        # Raised lip catch & ornamental scalloped crest along outer edge of cradle
        top_c = np.array([0.0, 0.0, cz]) + u * (length * 0.45) + n * (thick * 0.85)
        m.add(sw.GOLD, *g.obox(top_c, u * (thick * 0.6), (0, w * 0.48, 0), n * (thick * 0.5)), piece="cradle ribs")
        # Stepped carved foot pads touching ground at z=0
        foot_x = -sgn * length * 0.44 * ca
        m.add(sw.TIMBER_LIGHT, *g.box(foot_x - 0.038, -w * 0.50, 0.0, foot_x + 0.038, w * 0.50, 0.05),
              piece="carved feet")
        # Resting open scripture book wing on upper cradle (green cover + cream pages)
        bk_c = np.array([0.0, 0.0, cz]) + u * (length * 0.22) + n * (thick * 0.90)
        m.add(sw.GLAZED_GREEN, *g.obox(bk_c, u * (length * 0.21), (0, w * 0.36, 0), n * (thick * 0.22)),
              piece="book cover")
        pg_c = bk_c + n * (thick * 0.36)
        m.add(sw.LIME_WHITE, *g.obox(pg_c, u * (length * 0.195), (0, w * 0.33, 0), n * (thick * 0.20)),
              piece="book pages")

    # Central brass hinge barrel with turned end finials & carved floral bosses on lower legs
    m.add(sw.GOLD, *g.cyl((0.0, -w * 0.55, cz), (0.0, w * 0.55, cz), thick * 0.72, n=12), piece="hinge bar")
    for sy in (-w * 0.56, w * 0.56):
        m.add(sw.GOLD, *g.cyl((0.0, sy, cz), (0.0, sy + (0.03 if sy > 0 else -0.03), cz),
                              thick * 0.92, thick * 0.42, n=10), piece="hinge finials")
    for sgn in (-1, 1):
        m.add(sw.GOLD, *g.prism_n(-sgn * length * 0.24 * ca, 0.0, cz - length * 0.20 * sa,
                                  cz - length * 0.20 * sa + 0.035, w * 0.22, w * 0.14, n=8), piece="floral bosses")


# --------------------------------------------------------------------------- 45. Mosque drum on stand (beduk)
def _build_beduk_drum(m: ds._Mesh, v: dict):
    length = float(v["length"])
    diam = float(v["diameter"])
    stand_h = float(v["stand_height"])
    rad = diam / 2.0

    # Carved timber cradle stand with stepped feet, crossed A-legs, golden bosses & crossbeams
    z_drum = stand_h + rad * 0.74
    sx_pos = length * 0.30
    for sx in (-sx_pos, sx_pos):
        m.add(sw.BELIAN, *g.box(sx - 0.075, -rad * 1.18, 0.0, sx + 0.075, rad * 1.18, 0.11), piece="stand runners")
        m.add(sw.TIMBER_LIGHT, *g.box(sx - 0.055, -rad * 1.06, 0.11, sx + 0.055, rad * 1.06, 0.18), piece="runner trim")
        m.add(sw.BELIAN, *g.cyl((sx, -rad * 0.92, 0.12), (sx, rad * 0.62, z_drum - rad * 0.20), 0.062, n=8),
              piece="cradle legs")
        m.add(sw.BELIAN, *g.cyl((sx, rad * 0.92, 0.12), (sx, -rad * 0.62, z_drum - rad * 0.20), 0.062, n=8),
              piece="cradle legs")
        # Turned golden finial tips on upper A-frame horn ends
        for sy in (-1, 1):
            m.add(sw.GOLD, *g.prism_n(sx, sy * rad * 0.64, z_drum - rad * 0.22, z_drum - rad * 0.06,
                                      0.055, 0.02, n=8), piece="cradle finials")
    m.add(sw.BELIAN, *g.box(-sx_pos - 0.16, -rad * 0.22, stand_h * 0.42, sx_pos + 0.16, rad * 0.22, stand_h * 0.56),
          piece="tie bar")
    m.add(sw.GOLD, *g.box(-sx_pos - 0.18, -rad * 0.14, stand_h * 0.46, sx_pos + 0.18, rad * 0.14, stand_h * 0.52),
          piece="tie trim")

    # Tapered hollowed timber barrel drum oriented along x with smooth swelling profile
    prof = [
        (0.0, -length / 2), (rad * 0.86, -length / 2), (rad * 0.96, -length * 0.34),
        (rad * 1.02, -length * 0.10), (rad * 0.99, length * 0.18),
        (rad * 0.88, length * 0.38), (rad * 0.78, length / 2), (0.0, length / 2),
    ]
    V, F = sw.lathe(prof, n=24)
    V2 = np.column_stack([V[:, 2], V[:, 0], V[:, 1] + z_drum])
    m.add(sw.TIMBER_LIGHT, *g.orient_out(V2, F), piece="drum barrel")

    # Rawhide drumhead, braided rim ring, brass tack studs & tension tuning pegs on (-x) face
    m.add(HIDE, *g.cyl((-length / 2 - 0.032, 0, z_drum), (-length / 2 + 0.02, 0, z_drum), rad * 0.87, n=22),
          piece="drumhead")
    m.add(sw.BELIAN, *g.cyl((length / 2 - 0.02, 0, z_drum), (length / 2 + 0.02, 0, z_drum), rad * 0.78, n=20),
          piece="tail cap")
    n_pegs = 16
    for k in range(n_pegs):
        a = 2.0 * math.pi * k / n_pegs
        ca, sa = math.cos(a), math.sin(a)
        py, pz = rad * 0.90 * ca, z_drum + rad * 0.90 * sa
        m.add(sw.BELIAN, *g.cyl((-length / 2 + 0.06, py, pz),
                                (-length / 2 + 0.06, py * 1.15, z_drum + (pz - z_drum) * 1.15), 0.022, 0.014, n=6),
              piece="tuning pegs")
        # Brass tension stud heads ringing the hide collar
        m.add(sw.GOLD, *g.cyl((-length / 2 + 0.01, rad * 0.85 * ca, z_drum + rad * 0.85 * sa),
                              (-length / 2 + 0.01, rad * 0.93 * ca, z_drum + rad * 0.93 * sa), 0.018, n=6),
              piece="brass studs")

    # Braided rattan binding hoops, gilded belly collar & striker mallet
    for hx, hr in ((-length * 0.36, rad * 0.96), (-length * 0.08, rad * 1.02),
                   (length * 0.16, rad * 0.99), (length * 0.36, rad * 0.89)):
        m.add(sw.RATTAN, *g.torus((hx, 0.0, z_drum), (1, 0, 0), hr, 0.026, n1=24, n2=6), piece="rattan hoops")
    m.add(sw.GOLD, *g.torus((-length * 0.22, 0.0, z_drum), (1, 0, 0), rad * 1.00, 0.022, n1=24, n2=6),
          piece="belly collar")
    m.add(sw.BELIAN, *g.cyl((-length * 0.42, -rad * 1.18, 0.18), (length * 0.25, -rad * 1.18, 0.18), 0.026, n=8),
          piece="mallet handle")
    m.add(sw.GOLD, *g.cyl((-length * 0.48, -rad * 1.18, 0.18), (-length * 0.34, -rad * 1.18, 0.18), 0.068, n=12),
          piece="mallet head")


# --------------------------------------------------------------------------- 46. Fixed louvre window (window_louvre_shutter)
def _build_window_louvre_shutter(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    slats = int(round(v["slats"]))
    fr = min(0.085, w * 0.09, h * 0.07)
    trans_h = min(0.26, h * 0.18)
    sh_top = h - trans_h

    # Outer timber window frame, projecting moulded sill with corbel brackets & carved transom bar
    m.add(sw.BELIAN, *g.box(-w / 2 - fr - 0.06, -0.10, -0.02, w / 2 + fr + 0.06, d, 0.04), piece="sill")
    for sx in (-w / 2 + 0.05, w / 2 - 0.05):
        m.add(sw.BELIAN, *g.box(sx - 0.045, -0.09, -0.055, sx + 0.045, 0.02, -0.02), piece="sill brackets")
    m.add(sw.BELIAN, *g.box(-w / 2 - fr, -0.05, 0.02, -w / 2 + 0.04, d, h + fr), piece="window frame")
    m.add(sw.BELIAN, *g.box(w / 2 - 0.04, -0.05, 0.02, w / 2 + fr, d, h + fr), piece="window frame")
    m.add(sw.BELIAN, *g.box(-w / 2 - fr - 0.04, -0.08, h - 0.02, w / 2 + fr + 0.04, d, h + fr + 0.03),
          piece="window hood")
    m.add(sw.BELIAN, *g.box(-w / 2 + 0.04, -0.03, sh_top - 0.02, w / 2 - 0.04, d, sh_top + 0.035),
          piece="transom bar")

    # Carved golden kepala tingkap fretwork transom at head
    n_st = max(2, int(round(w / 0.34)))
    g.add_lattice(m, sw.GOLD, -w / 2 + 0.05, w / 2 - 0.05, sh_top + 0.035, h - 0.02,
                  0.01, max(0.05, d * 0.30), nx=n_st, nz=1, bar=0.018, style="star", piece="head transom")

    # Recessed dark interior glass backing
    m.add(GLASS_TEAL, *g.box(-w / 2 + 0.04, d - 0.04, 0.02, w / 2 - 0.04, d - 0.015, h - 0.02), piece="window glass")

    # Twin timber shutter leaves with angled fixed louvre blades (tingkap ram) & lower jerejak spindles
    y_sh = max(0.03, d * 0.38)
    lw = (w - 0.10) / 2.0
    for sgn in (-1, 1):
        x0 = 0.01 if sgn > 0 else -lw - 0.01
        x1 = lw + 0.01 if sgn > 0 else -0.01
        g.add_lattice(m, sw.TIMBER_LIGHT, x0, x1, 0.04, sh_top - 0.03, y_sh - 0.025, y_sh + 0.025,
                      nx=1, nz=max(5, slats), bar=0.04, style="louvre", piece="louvre shutters")
    # Decorative lower jerejak safety bar rail across bottom of window
    jr_h = min(0.28, sh_top * 0.25)
    m.add(sw.BELIAN, *g.box(-w / 2 + 0.04, -0.02, jr_h - 0.03, w / 2 - 0.04, 0.03, jr_h), piece="safety rail")
    n_sp = max(4, int(round(w / 0.14)))
    for i in range(1, n_sp):
        sx = -w / 2 + 0.04 + (w - 0.08) * i / n_sp
        m.add(sw.TIMBER_LIGHT, *g.cyl((sx, 0.005, 0.02), (sx, 0.005, jr_h - 0.02), 0.014, n=6),
              piece="safety spindles")
    # Central meeting mullion & brass latch
    m.add(sw.BELIAN, *g.box(-0.025, y_sh - 0.03, 0.02, 0.025, y_sh + 0.03, sh_top - 0.02), piece="mullion")
    m.add(sw.GOLD, *g.box(-0.04, y_sh - 0.042, sh_top * 0.48, 0.04, y_sh - 0.022, sh_top * 0.56), piece="brass latch")


# --------------------------------------------------------------------------- 47. Malay grave headstone pair (batu nisan)
def _build_batu_nisan(m: ds._Mesh, v: dict):
    h = float(v["height"])
    spacing = float(v["spacing"])
    plinth_w = max(0.80, h * 0.76)

    # Two-tier stepped rectangular stone grave kerb with corner lotus bollards
    m.add(sw.GRANITE, *g.box(-plinth_w / 2, -spacing / 2 - 0.38, 0.0, plinth_w / 2, spacing / 2 + 0.38, 0.16),
          piece="grave kerb")
    m.add(MARBLE, *g.box(-plinth_w * 0.42, -spacing / 2 - 0.28, 0.16, plinth_w * 0.42, spacing / 2 + 0.28, 0.25),
          piece="grave deck")
    m.add(sw.LIME_WHITE, *g.box(-plinth_w * 0.34, -spacing / 2 - 0.20, 0.25, plinth_w * 0.34, spacing / 2 + 0.20, 0.29),
          piece="gravel bed")
    for sx in (-plinth_w / 2 + 0.08, plinth_w / 2 - 0.08):
        for sy in (-spacing / 2 - 0.30, spacing / 2 + 0.30):
            m.add(sw.GRANITE, *g.prism_n(sx, sy, 0.16, 0.30, 0.065, 0.055, n=8), piece="corner bollards")
            m.add(sw.GOLD, *g.prism_n(sx, sy, 0.30, 0.37, 0.055, 0.016, n=8), piece="bollard tips")

    # Pair of carved winged Aceh/Malay batu nisan headstone markers (head and foot)
    w_stone = min(0.36, h * 0.38)
    thick = max(0.07, w_stone * 0.30)
    for sy in (-spacing / 2, spacing / 2):
        # Stepped two-tier lotus base pedestal
        m.add(sw.GRANITE, *g.box(-w_stone * 0.78, sy - thick * 1.18, 0.25, w_stone * 0.78, sy + thick * 1.18, 0.25 + h * 0.09),
              piece="marker bases")
        m.add(MARBLE, *g.box(-w_stone * 0.60, sy - thick * 0.90, 0.25 + h * 0.09,
                             w_stone * 0.60, sy + thick * 0.90, 0.25 + h * 0.16), piece="marker plinths")
        # Winged carved stone silhouette (lotus waist, flared scroll shoulders, stepped crown)
        z0 = 0.25 + h * 0.16
        sh = h * 0.78
        pts_r = [
            (w_stone * 0.42, z0),
            (w_stone * 0.32, z0 + sh * 0.22),
            (w_stone * 0.56, z0 + sh * 0.44),
            (w_stone * 0.68, z0 + sh * 0.62),
            (w_stone * 0.54, z0 + sh * 0.72),
            (w_stone * 0.30, z0 + sh * 0.78),
            (w_stone * 0.22, z0 + sh * 0.90),
            (0.0, z0 + sh),
        ]
        pts_l = [(-x, z) for x, z in reversed(pts_r[:-1])]
        g.add_poly_y(m, MARBLE, Polygon(pts_r + pts_l), sy - thick / 2, sy + thick / 2, piece="headstones")
        # Gilded lotus collar band, shoulder star medallion & turned lotus-bud finial tip
        m.add(sw.GOLD, *g.box(-w_stone * 0.46, sy - thick * 0.64, z0 + sh * 0.38,
                              w_stone * 0.46, sy + thick * 0.64, z0 + sh * 0.46), piece="lotus collars")
        st = _star8_poly(0.0, z0 + sh * 0.58, w_stone * 0.22, w_stone * 0.12)
        g.add_poly_y(m, sw.GOLD, st, sy - thick * 0.62, sy + thick * 0.62, piece="carved medallions")
        fh = max(0.08, h * 0.12)
        prof_tip = [(0, 0), (w_stone * 0.18, 0), (w_stone * 0.22, fh * 0.35), (w_stone * 0.08, fh * 0.75), (0, fh)]
        m.add(sw.GOLD, *g.lathe(prof_tip, n=12, cx=0.0, cy=sy, cz=z0 + sh - 0.01), piece="crown finials")


# --------------------------------------------------------------------------- 48. Main post with carved head (tiang seri)
def _build_tiang_seri(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    bands = int(round(v["bands"]))
    r = w / 2.0

    # Carved granite plinth stump (pelapik) & stepped timber foot
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, 0.32, r * 1.65, r * 1.40, n=8, phase=math.pi / 8), piece="granite base")
    m.add(sw.BELIAN, *g.prism_n(0, 0, 0.32, 0.54, r * 1.28, r * 1.05, n=8, phase=math.pi / 8), piece="base moulding")

    # Chamfered octagonal belian shaft rising to carved capital
    cap_z = h - max(0.45, w * 1.3)
    m.add(sw.BELIAN, *g.prism_n(0, 0, 0.54, cap_z, r, r * 0.92, n=8, phase=math.pi / 8), piece="post shaft")

    # Carved gilded collar bands along shaft
    for k in range(max(1, bands)):
        bz = 0.65 + (cap_z - 0.85) * (k + 0.5) / max(1, bands)
        m.add(sw.GOLD, *g.prism_n(0, 0, bz - 0.06, bz + 0.06, r * 1.14, r * 1.14, n=8, phase=math.pi / 8), piece="collar bands")

    # Flared carved lotus capital & cross-beam bracket arms at top
    m.add(sw.TIMBER_LIGHT, *g.prism_n(0, 0, cap_z, h - 0.16, r * 0.94, r * 1.68, n=8, phase=math.pi / 8), piece="carved capital")
    m.add(sw.GOLD, *g.box(-r * 2.4, -r * 0.65, h - 0.18, r * 2.4, r * 0.65, h), piece="head brackets")
    m.add(sw.GOLD, *g.box(-r * 0.65, -r * 2.4, h - 0.18, r * 0.65, r * 2.4, h), piece="head brackets")


# --------------------------------------------------------------------------- 49. Speaker's dais with canopy
def _build_speakers_dais(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    plat_h = float(v["platform_height"])
    canopy_h = float(v["canopy_height"])

    # Raised carpeted dais platform & front steps
    m.add(sw.BELIAN, *g.box(-w / 2, -d / 2, 0.0, w / 2, d / 2, plat_h), piece="dais platform")
    m.add(CARPET_RED, *g.box(-w / 2 + 0.06, -d / 2 + 0.06, plat_h, w / 2 - 0.06, d / 2 - 0.06, plat_h + 0.04), piece="dais carpet")
    n_st = max(2, int(round(plat_h / 0.18)))
    g.add_stairs(m, sw.TIMBER_LIGHT, -w * 0.36, w * 0.36, -d / 2 - n_st * 0.28, -d / 2, 0.0, plat_h, n_st, piece="dais steps")

    # Four canopy posts, carved backdrop panel & scalloped pelmet canopy
    z_top = plat_h + canopy_h
    for px in (-w / 2 + 0.14, w / 2 - 0.14):
        for py in (-d / 2 + 0.14, d / 2 - 0.14):
            m.add(sw.BELIAN, *g.cyl((px, py, plat_h), (px, py, z_top), 0.065, n=8), piece="canopy posts")

    # Tall carved backdrop screen at rear
    m.add(sw.BELIAN, *g.box(-w / 2 + 0.14, d / 2 - 0.20, plat_h, w / 2 - 0.14, d / 2 - 0.10, z_top), piece="backdrop")
    arch_crest = g.arch_poly(w * 0.72, canopy_h * 0.32, "ogee")
    g.add_poly_y(m, sw.GOLD, affinity.translate(arch_crest, 0.0, z_top - canopy_h * 0.12), d / 2 - 0.24, d / 2 - 0.16,
                 piece="backdrop crest")

    # High-backed ceremonial speaker's chair & front lectern
    m.add(sw.TIMBER_LIGHT, *g.box(-0.34, 0.0, plat_h + 0.04, 0.34, 0.52, plat_h + 0.48), piece="chair")
    m.add(CARPET_RED, *g.box(-0.32, 0.42, plat_h + 0.48, 0.32, 0.52, plat_h + 1.38), piece="chair back")
    m.add(sw.BELIAN, *g.box(-0.26, -d * 0.28, plat_h + 0.04, 0.26, -d * 0.10, plat_h + 1.05), piece="lectern")

    # Scalloped pelmet valence & tiered pyramidal canopy roof
    m.add(CARPET_RED, *g.box(-w / 2 - 0.08, -d / 2 - 0.08, z_top - 0.28, w / 2 + 0.08, d / 2 + 0.08, z_top), piece="pelmet valance")
    g.add_hip_roof(m, sw.GOLD, 0.0, 0.0, z_top, w + 0.24, d + 0.24, max(0.55, canopy_h * 0.28), piece="canopy roof")


# --------------------------------------------------------------------------- 50. Folded-plate pyramid roof crown
def _build_folded_plate_roof(m: ds._Mesh, v: dict):
    span = float(v["width"])
    h = float(v["height"])
    folds = int(round(v["folds"]))
    fold_d = float(v["fold_depth"])
    rad = span / 2.0

    # Supporting circular ring beam & cornice base
    ring_h = max(0.45, h * 0.10)
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, 0.0, ring_h, rad * 0.86, rad * 0.86, n=max(12, folds * 2)), piece="ring beam")

    # Star-shaped zigzag folded-plate pyramidal roof (alternating outer ridges and recessed valleys)
    n_pts = max(6, folds) * 2
    r_outer = rad
    r_inner = max(rad * 0.45, rad - fold_d)
    z0 = ring_h - 0.05
    z_apex = ring_h + h

    # Loft from thickened bottom zigzag ring up to a small star apex ring
    rings = []
    for k in range(5):
        t = k / 4.0
        sc = max(0.04, 1.0 - t)
        zz = z0 + h * t
        ring = []
        for i in range(n_pts):
            ang = 2.0 * math.pi * i / n_pts
            rr = (r_outer if i % 2 == 0 else r_inner) * sc
            dz = (0.28 * fold_d if i % 2 == 0 else 0.0) * sc
            ring.append([rr * math.cos(ang), rr * math.sin(ang), zz + dz])
        rings.append(np.array(ring, float))
    m.add(TILE_BLUE, *g.loft(rings, closed=False), piece="folded roof")

    # Highlighted golden ridge ribs on every outer fold crease
    for i in range(0, n_pts, 2):
        ang = 2.0 * math.pi * i / n_pts
        p0 = (r_outer * math.cos(ang), r_outer * math.sin(ang), z0 + 0.28 * fold_d)
        p1 = (0.0, 0.0, z_apex + 0.04)
        m.add(sw.GOLD, *g.cyl(p0, p1, max(0.05, span * 0.008), max(0.025, span * 0.004), n=6), piece="fold ridges")

    # Apex spire crown
    g.add_crescent_finial(m, sw.GOLD, 0.0, 0.0, z_apex, max(0.75, h * 0.26), star=True, balls=2, piece="spire finial")


# --------------------------------------------------------------------------- 51. Deep precast sunscreen facade grid
def _build_precast_sunscreen(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    proj = float(v["depth"])
    cols = int(round(v["columns"]))
    rows = int(round(v["rows"]))
    fin_t = max(0.07, min(0.14, min(w / max(1, cols), h / max(1, rows)) * 0.14))

    # Deep vertical and horizontal egg-crate fins (all y in [-proj, 0])
    cw = w / max(1, cols)
    rh = h / max(1, rows)
    for i in range(cols + 1):
        x = -w / 2 + i * cw
        x0 = max(-w / 2, x - fin_t / 2)
        x1 = min(w / 2, x + fin_t / 2)
        m.add(sw.LIME_WHITE, *g.box(x0, -proj, 0.0, x1, 0.0, h), piece="vertical fins")
    for j in range(rows + 1):
        z = j * rh
        z0 = max(0.0, z - fin_t / 2)
        z1 = min(h, z + fin_t / 2)
        m.add(sw.LIME_WHITE, *g.box(-w / 2, -proj, z0, w / 2, 0.0, z1), piece="horizontal fins")

    # Recessed pointed-arch precast cut-out insert inside every grid cell
    for i in range(cols):
        cx = -w / 2 + (i + 0.5) * cw
        for j in range(rows):
            z0 = j * rh + fin_t * 0.5
            z1 = (j + 1) * rh - fin_t * 0.5
            cell_w = cw - fin_t
            cell_h = z1 - z0
            if cell_w > 0.12 and cell_h > 0.12:
                outer = sbox(cx - cell_w / 2, z0, cx + cell_w / 2, z1)
                hole = affinity.translate(g.arch_poly(cell_w * 0.72, cell_h * 0.78, "pointed"), cx, z0 + cell_h * 0.08)
                g.add_poly_y(m, MARBLE, outer.difference(hole), -proj * 0.52, -proj * 0.34, piece="arch inserts")


# --------------------------------------------------------------------------- 52. Ablution tap row with seats (tempat wuduk)
def _build_ablution_row(m: ds._Mesh, v: dict):
    length = float(v["length"])
    taps = int(round(v["taps"]))
    wall_h = float(v["wall_height"])
    d = 1.45

    # Tiled concrete slab with recessed foot-washing drain trough along front of wall
    m.add(sw.GRANITE, *g.box(-length / 2, -d / 2, 0.0, length / 2, d / 2, 0.12), piece="floor slab")
    # Slatted drain grate strip in front of tap wall
    m.add(sw.CAST_IRON, *g.box(-length / 2 + 0.08, -0.05, 0.11, length / 2 - 0.08, 0.34, 0.14), piece="drain grate")

    # Low tiled backing wall with coping cap
    m.add(TILE_BLUE, *g.box(-length / 2, 0.36, 0.12, length / 2, 0.62, wall_h), piece="tiled wall")
    m.add(MARBLE, *g.box(-length / 2 - 0.04, 0.32, wall_h, length / 2 + 0.04, 0.66, wall_h + 0.09), piece="wall coping")

    # Matching row of brass water taps & round tiled ablution stools
    pitch = length / max(1, taps)
    for i in range(max(1, taps)):
        tx = -length / 2 + (i + 0.5) * pitch
        # Brass wall spout pipe + turned tap handle
        m.add(sw.GOLD, *g.cyl((tx, 0.36, 0.66), (tx, 0.16, 0.66), 0.022, n=8), piece="water taps")
        m.add(sw.GOLD, *g.cyl((tx, 0.16, 0.66), (tx, 0.16, 0.58), 0.018, n=8), piece="water taps")
        m.add(sw.GOLD, *g.box(tx - 0.045, 0.22, 0.70, tx + 0.045, 0.26, 0.72), piece="water taps")
        # Round tiled ablution seat opposite each tap
        m.add(MARBLE, *g.prism_n(tx, -0.38, 0.12, 0.44, 0.19, 0.19, n=12), piece="ablution stools")
        m.add(TILE_BLUE, *g.prism_n(tx, -0.38, 0.44, 0.49, 0.21, 0.21, n=12), piece="stool tops")


# --------------------------------------------------------------------------- 53. Mosque gateway arch
def _build_mosque_gateway(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    pylon_h = float(v["pylon_height"])
    pylon_w = min(2.0, w * 0.18)
    span = w - 2.0 * pylon_w
    depth = max(1.1, pylon_w * 0.85)

    # Central monumental ogee gateway arch between the pylons
    arch_h = h * 0.78
    gate_box = sbox(-span / 2, 0.0, span / 2, h)
    hole = g.arch_poly(span * 0.80, arch_h, "ogee")
    g.add_poly_y(m, sw.LIME_WHITE, gate_box.difference(hole), -depth * 0.40, depth * 0.40, piece="gateway arch")
    # Moulded cornice & pierced gold parapet above arch
    m.add(MARBLE, *g.box(-span / 2 - 0.12, -depth * 0.48, h, span / 2 + 0.12, depth * 0.48, h + 0.24), piece="arch cornice")
    m.add(sw.GOLD, *g.box(-span * 0.38, -depth * 0.44, arch_h + 0.22, span * 0.38, -depth * 0.38, h - 0.16), piece="inscription panel")

    # Twin flanking octagonal minaret-pylons with onion domes & finials
    pr = pylon_w * 0.55
    for sgn in (-1, 1):
        px = sgn * (span / 2 + pylon_w * 0.52)
        m.add(sw.GRANITE, *g.box(px - pr * 1.15, -pr * 1.15, 0.0, px + pr * 1.15, pr * 1.15, 0.85), piece="pylon bases")
        m.add(sw.LIME_WHITE, *g.prism_n(px, 0.0, 0.85, pylon_h * 0.72, pr, pr * 0.92, n=8, phase=math.pi / 8), piece="pylon shafts")
        # Balcony collar band
        z_bal = pylon_h * 0.72
        m.add(MARBLE, *g.prism_n(px, 0.0, z_bal - 0.25, z_bal + 0.14, pr * 0.96, pr * 1.28, n=8, phase=math.pi / 8), piece="pylon galleries")
        # Upper lantern & onion dome
        lan_h = pylon_h * 0.12
        m.add(sw.LIME_WHITE, *g.prism_n(px, 0.0, z_bal + 0.14, z_bal + 0.14 + lan_h, pr * 0.82, pr * 0.82, n=8, phase=math.pi / 8),
              piece="pylon lanterns")
        z_d = z_bal + 0.14 + lan_h
        dh = max(0.85, pylon_h - z_d)
        g.add_dome(m, sw.GOLD, pr * 0.90, dh * 0.72, z0=z_d, kind="onion", n=16, cx=px, cy=0.0, piece="pylon domes")
        g.add_crescent_finial(m, sw.GOLD, px, 0.0, z_d + dh * 0.70, dh * 0.38, star=True, balls=2, piece="finials")


# --------------------------------------------------------------------------- 54. Prayer hall partition screen (tabir)
def _build_tabir_screen(m: ds._Mesh, v: dict):
    panels = int(round(v["panels"]))
    pw = float(v["panel_width"])
    h = float(v["height"])
    total_w = panels * pw
    dado_h = h * 0.42
    thick = 0.065

    # Joined row of prayer-hall divider panels on timber stability feet
    for i in range(panels):
        x0 = -total_w / 2 + i * pw
        x1 = x0 + pw
        xm = 0.5 * (x0 + x1)
        # Stability foot under panel joint
        m.add(sw.BELIAN, *g.box(x0 - 0.04, -0.22, 0.0, x0 + 0.04, 0.22, 0.07), piece="screen feet")
        # Outer frame stiles & rails
        m.add(sw.BELIAN, *g.box(x0, -thick / 2, 0.05, x0 + 0.06, thick / 2, h), piece="panel frames")
        m.add(sw.BELIAN, *g.box(x1 - 0.06, -thick / 2, 0.05, x1, thick / 2, h), piece="panel frames")
        m.add(sw.BELIAN, *g.box(x0, -thick / 2, 0.05, x1, thick / 2, 0.12), piece="panel frames")
        m.add(sw.BELIAN, *g.box(x0, -thick / 2, dado_h - 0.05, x1, thick / 2, dado_h), piece="panel frames")
        m.add(sw.BELIAN, *g.box(x0, -thick / 2, h - 0.07, x1, thick / 2, h), piece="panel frames")
        # Solid lower modesty panel
        m.add(sw.TIMBER_LIGHT, *g.box(x0 + 0.06, -0.02, 0.12, x1 - 0.06, 0.02, dado_h - 0.05), piece="modesty panels")
        # Upper star/diamond lattice panel
        g.add_lattice(m, sw.GOLD, x0 + 0.06, x1 - 0.06, dado_h, h - 0.07, -0.02, 0.02,
                      nx=3, nz=3, bar=0.02, style="diamond", piece="screen lattices")
        # Arched crest finial above each panel
        crest = affinity.translate(g.arch_poly(pw * 0.55, 0.18, "ogee"), xm, h)
        g.add_poly_y(m, sw.GOLD, crest, -0.022, 0.022, piece="panel crests")
    m.add(sw.BELIAN, *g.box(total_w / 2 - 0.04, -0.22, 0.0, total_w / 2 + 0.04, 0.22, 0.07), piece="screen feet")


# --------------------------------------------------------------------------- 55. Heroes memorial pillar (tugu)
def _build_tugu_memorial(m: ds._Mesh, v: dict):
    h = float(v["height"])
    base_d = float(v["base_width"])
    steps = int(round(v["steps"]))
    sides = 8
    phase = math.pi / sides

    # Stepped octagonal granite plinth base
    step_h = min(0.32, (h * 0.18) / max(1, steps))
    r_base = base_d / 2.0
    for s in range(max(1, steps)):
        z0 = s * step_h
        z1 = z0 + step_h
        rr = r_base * (1.0 - 0.11 * s)
        m.add(sw.GRANITE, *g.prism_n(0, 0, z0, z1, rr, rr, n=sides, phase=phase), piece="stepped plinth")

    # Pedestal die with gilded inscription plaques
    z_ped = steps * step_h
    ped_h = h * 0.16
    r_ped = r_base * 0.56
    m.add(MARBLE, *g.prism_n(0, 0, z_ped, z_ped + ped_h, r_ped, r_ped * 0.94, n=sides, phase=phase), piece="pedestal")
    for k in range(4):
        ang = k * math.pi / 2.0
        m.add(sw.GOLD, *g.obox((r_ped * 0.94 * math.cos(ang), r_ped * 0.94 * math.sin(ang), z_ped + ped_h * 0.50),
                               (-math.sin(ang) * r_ped * 0.28, math.cos(ang) * r_ped * 0.28, 0),
                               (math.cos(ang) * 0.05, math.sin(ang) * 0.05, 0),
                               (0, 0, ped_h * 0.30)), piece="plaques")

    # Tapering white-and-gold octagonal shaft with relief ribs & lotus crown
    z_sh0 = z_ped + ped_h
    z_sh1 = h * 0.84
    r_sh0 = r_ped * 0.62
    r_sh1 = r_sh0 * 0.56
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_sh0, z_sh1, r_sh0, r_sh1, n=sides, phase=phase), piece="memorial shaft")
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides + phase
        m.add(sw.GOLD, *g.cyl((r_sh0 * 0.98 * math.cos(ang), r_sh0 * 0.98 * math.sin(ang), z_sh0),
                              (r_sh1 * 0.98 * math.cos(ang), r_sh1 * 0.98 * math.sin(ang), z_sh1),
                              max(0.04, r_sh0 * 0.08), max(0.03, r_sh1 * 0.08), n=6), piece="shaft flutes")

    # Lotus collar, mini dome & gilded crescent finial crown
    m.add(sw.GOLD, *g.prism_n(0, 0, z_sh1, z_sh1 + h * 0.05, r_sh1 * 1.05, r_sh1 * 1.45, n=sides, phase=phase), piece="lotus capital")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_sh1 + h * 0.05, max(0.65, h - z_sh1 - h * 0.05), star=True, balls=2, piece="crown finial")


# --------------------------------------------------------------------------- 56. Tidal fish fence trap
def _build_fish_fence_trap(m: ds._Mesh, v: dict):
    wing_l = float(v["wing_length"])
    pen_d = float(v["pen_diameter"])
    h = float(v["height"])
    pen_r = pen_d / 2.0

    # Round/heart-shaped catching pen at +y end of stakes + woven split-bamboo fence screens
    pen_cy = wing_l * 0.35
    n_pen = 14
    ang = np.linspace(-math.pi * 0.36, math.pi * 1.36, n_pen)
    pen_pts = [(pen_r * math.cos(a), pen_cy + pen_r * math.sin(a)) for a in ang]
    for i, (px, py) in enumerate(pen_pts):
        m.add(sw.BELIAN, *g.cyl((px, py, 0.0), (px, py, h * 1.08), 0.045, 0.035, n=6), piece="pen stakes")
        if i + 1 < len(pen_pts):
            nx, ny = pen_pts[i + 1]
            # Woven bamboo screen panel between adjacent stakes
            mx, my = 0.5 * (px + nx), 0.5 * (py + ny)
            dx, dy = nx - px, ny - py
            seg_l = math.hypot(dx, dy)
            if seg_l > 0.05:
                ux, uy = dx / seg_l, dy / seg_l
                m.add(sw.BAMBOO, *g.obox((mx, my, h * 0.48), (ux * seg_l * 0.48, uy * seg_l * 0.48, 0),
                                         (-uy * 0.025, ux * 0.025, 0), (0, 0, h * 0.44)), piece="bamboo screens")

    # Diverging V-shaped guiding wings leading toward mouth of pen
    n_wing = max(4, min(10, int(round(wing_l / 1.1))))
    for sgn in (-1, 1):
        p_start = (sgn * pen_r * 0.42, pen_cy - pen_r * 0.90)
        p_end = (sgn * (pen_r + wing_l * 0.48), pen_cy - pen_r - wing_l * 0.85)
        wpts = [(p_start[0] + (p_end[0] - p_start[0]) * k / n_wing,
                 p_start[1] + (p_end[1] - p_start[1]) * k / n_wing) for k in range(n_wing + 1)]
        for i, (px, py) in enumerate(wpts):
            m.add(sw.BELIAN, *g.cyl((px, py, 0.0), (px, py, h), 0.042, 0.032, n=6), piece="wing stakes")
            if i + 1 < len(wpts):
                nx, ny = wpts[i + 1]
                mx, my = 0.5 * (px + nx), 0.5 * (py + ny)
                dx, dy = nx - px, ny - py
                seg_l = math.hypot(dx, dy)
                ux, uy = dx / seg_l, dy / seg_l
                m.add(sw.RATTAN, *g.obox((mx, my, h * 0.44), (ux * seg_l * 0.48, uy * seg_l * 0.48, 0),
                                         (-uy * 0.022, ux * 0.022, 0), (0, 0, h * 0.40)), piece="wing screens")

    # Small fisherman's raised timber platform beside catching pen
    m.add(sw.TIMBER_LIGHT, *g.box(-pen_r * 0.65, pen_cy + pen_r * 0.65, h * 0.72,
                                  pen_r * 0.65, pen_cy + pen_r * 1.25, h * 0.80), piece="work platform")


# --------------------------------------------------------------------------- 57. Roof with many small domes
def _build_multidome_roof(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    grid_n = int(round(v["dome_grid"]))
    dome_h = float(v["dome_height"])

    # Roof deck slab with moulded cornice & corner turrets
    deck_h = 0.55
    m.add(sw.LIME_WHITE, *g.box(-w / 2, -d / 2, 0.0, w / 2, d / 2, deck_h), piece="roof deck")
    m.add(MARBLE, *g.box(-w / 2 - 0.16, -d / 2 - 0.16, deck_h, w / 2 + 0.16, d / 2 + 0.16, deck_h + 0.22), piece="deck cornice")
    for sx in (-w / 2, w / 2):
        for sy in (-d / 2, d / 2):
            m.add(sw.GOLD, *g.prism_n(sx, sy, deck_h + 0.22, deck_h + 1.15, 0.32, 0.26, n=8), piece="corner turrets")

    # Large central ribbed gold dome on drum
    z_top = deck_h + 0.22
    main_r = min(w, d) * 0.24
    m.add(MARBLE, *g.prism_n(0, 0, z_top, z_top + dome_h * 0.30, main_r * 1.04, main_r * 1.04, n=18), piece="main drum")
    g.add_dome(m, sw.GOLD, main_r, dome_h * 0.85, z0=z_top + dome_h * 0.30, kind="onion", n=20, ribs=12, rib_col=sw.COPPER, piece="central dome")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_top + dome_h * 1.12, max(0.55, dome_h * 0.34), star=True, balls=2, piece="main finial")

    # Surrounding ring/grid of smaller lead-capped bay domes on low drums
    gn = max(3, grid_n)
    dx, dy = w / gn, d / gn
    sub_r = min(dx, dy) * 0.38
    for i in range(gn):
        for j in range(gn):
            cx = -w / 2 + (i + 0.5) * dx
            cy = -d / 2 + (j + 0.5) * dy
            if math.hypot(cx, cy) < main_r * 1.18:
                continue
            m.add(sw.LIME_WHITE, *g.prism_n(cx, cy, z_top, z_top + dome_h * 0.14, sub_r * 1.02, sub_r * 1.02, n=12),
                  piece="bay drums")
            g.add_dome(m, LEAD_GREY, sub_r, dome_h * 0.42, z0=z_top + dome_h * 0.14, kind="low", n=14, cx=cx, cy=cy,
                       piece="bay domes")
            m.add(sw.GOLD, *g.cyl((cx, cy, z_top + dome_h * 0.54), (cx, cy, z_top + dome_h * 0.72), 0.045, 0.015, n=6),
                  piece="bay finials")


# --------------------------------------------------------------------------- 58. Horseshoe arch opening
def _build_horseshoe_arch(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    fr = min(0.22, w * 0.16, h * 0.09)

    # Rectangular moulded alfiz frame around horseshoe arch (y in [-0.07, 0.02])
    alfiz = sbox(-w / 2 - fr, 0.0, w / 2 + fr, h + fr * 1.15)
    hole = g.arch_poly(w, h, "horseshoe")
    g.add_poly_y(m, sw.LIME_WHITE, alfiz.difference(hole), -0.07, 0.02, piece="alfiz frame")
    m.add(sw.GOLD, *g.box(-w / 2 - fr - 0.04, -0.10, h + fr * 1.02, w / 2 + fr + 0.04, 0.02, h + fr * 1.24), piece="alfiz cornice")

    # Alternating contrasting red & cream horseshoe voussoirs around the arch ring
    inner = g.arch_poly(w, h, "horseshoe")
    outer = g.arch_poly(w + fr * 0.9, h + fr * 0.48, "horseshoe")
    ring = outer.difference(inner)
    g.add_poly_y(m, sw.TERRACOTTA, ring, -0.09, -0.04, piece="voussoir band")

    # Recessed wall lining inside depth d
    lin = g.arch_poly(w + 0.08, h + 0.04, "horseshoe").difference(g.arch_poly(w - 0.06, h - 0.03, "horseshoe"))
    g.add_poly_y(m, MARBLE, lin, 0.0, d, piece="arch lining")

    # Slender engaged jamb columns beneath the narrowed horseshoe springing
    sp = max(h * 0.52, h - w * 0.52)
    x_in = w * 0.45
    for sx in (-x_in, x_in):
        m.add(sw.GRANITE, *g.prism_n(sx, -0.06, 0.0, 0.20, 0.095, 0.08, n=8), piece="column bases")
        m.add(MARBLE, *g.cyl((sx, -0.06, 0.20), (sx, -0.06, sp - 0.14), 0.068, n=10), piece="jamb columns")
        m.add(sw.GOLD, *g.prism_n(sx, -0.06, sp - 0.14, sp + 0.04, 0.07, 0.11, n=8), piece="capitals")


# --------------------------------------------------------------------------- 59. Small domed kiosk (chhatri)
def _build_chhatri_kiosk(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    h = float(v["height"])
    sides = int(round(v["sides"]))
    phase = math.pi / sides

    # Raised octagonal plinth
    plinth_h = max(0.32, h * 0.11)
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, plinth_h, rad + 0.15, rad + 0.10, n=sides, phase=phase), piece="plinth")

    # Slender columns with cusped arch brackets & projecting chhajja eave
    z_col1 = h * 0.58
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False) + phase
    col_r = rad * 0.86
    pts = [(col_r * math.cos(a), col_r * math.sin(a)) for a in ang]
    for i, (px, py) in enumerate(pts):
        m.add(MARBLE, *g.cyl((px, py, plinth_h), (px, py, z_col1), max(0.055, rad * 0.065), n=8), piece="columns")
        m.add(sw.GOLD, *g.prism_n(px, py, z_col1 - 0.16, z_col1, max(0.06, rad * 0.07), max(0.11, rad * 0.12), n=8), piece="capitals")
        nx, ny = pts[(i + 1) % sides]
        m.add(sw.LIME_WHITE, *g.cyl((px, py, z_col1), (nx, ny, z_col1), max(0.07, rad * 0.08), n=8), piece="arch beams")

    # Sloping overhanging chhajja shade eave slab
    eave_r = rad * 1.38
    m.add(sw.TERRACOTTA, *g.prism_n(0, 0, z_col1 - 0.10, z_col1 + 0.16, eave_r, rad * 0.96, n=sides, phase=phase), piece="chhajja eave")
    m.add(MARBLE, *g.prism_n(0, 0, z_col1 + 0.16, z_col1 + 0.42, rad * 0.88, rad * 0.88, n=sides, phase=phase), piece="dome drum")

    # Bulbous onion dome on lotus neck & gilded finial
    z_d = z_col1 + 0.42
    dh = max(0.65, h - z_d)
    g.add_dome(m, sw.LIME_WHITE, rad * 0.86, dh * 0.72, z0=z_d, kind="onion", n=18, ribs=sides, rib_col=sw.GOLD, piece="kiosk dome")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_d + dh * 0.70, max(0.35, dh * 0.42), star=False, balls=2, piece="finial")


# --------------------------------------------------------------------------- 60. Geometric star jali screen
def _build_star_jali_screen(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    cols = int(round(v["columns"]))
    rows = int(round(v["rows"]))
    thick = 0.075
    fr = min(0.10, w * 0.09, h * 0.09)

    # Moulded stone/GRC outer border frame (all y <= 0)
    m.add(MARBLE, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, fr), piece="stone frame")
    m.add(MARBLE, *g.box(-w / 2, -thick, h - fr, w / 2, 0.0, h), piece="stone frame")
    m.add(MARBLE, *g.box(-w / 2, -thick, fr, -w / 2 + fr, 0.0, h - fr), piece="stone frame")
    m.add(MARBLE, *g.box(w / 2 - fr, -thick, fr, w / 2, 0.0, h - fr), piece="stone frame")

    # Pierced girih geometric star-and-polygon cut-out grid
    iw, ih = w - 2 * fr, h - 2 * fr
    dx, dz = iw / max(1, cols), ih / max(1, rows)
    for i in range(max(1, cols)):
        for j in range(max(1, rows)):
            cx = -w / 2 + fr + (i + 0.5) * dx
            cz = fr + (j + 0.5) * dz
            cell = sbox(cx - dx / 2, cz - dz / 2, cx + dx / 2, cz + dz / 2)
            sr = min(dx, dz) * 0.42
            star_hole = _star8_poly(cx, cz, sr, sr * 0.52)
            g.add_poly_y(m, sw.LIME_WHITE, cell.difference(star_hole), -thick * 0.82, -thick * 0.14, piece="jali lattice")
            # Inner gold ring framing each star aperture
            ring = _star8_poly(cx, cz, sr * 1.04, sr * 0.58).difference(_star8_poly(cx, cz, sr * 0.86, sr * 0.46))
            g.add_poly_y(m, sw.GOLD, ring, -thick * 0.94, -thick * 0.10, piece="star rims")


DESIGNS = (
    ds.Design("ml_limas_roof", KIND, "Limas hip roof", "ground",
              "Steep Malay five-ridge limas hip roof with vented ridge gablets, flared shade skirt and upturned horns.",
              (_P("width", "Width", 8.0, 4.0, 16.0, 0.5), _P("depth", "Depth", 6.0, 3.5, 14.0, 0.5),
               _P("pitch", "Roof pitch", 46, 35, 60, 1, "°", 0), _P("overhang", "Eave overhang", 1.1, 0.5, 2.0, 0.1))),
    ds.Design("ml_kepala_pintu", KIND, "Kepala pintu", "facade",
              "Pierced ogee-crested Malay door head panel with radial fanlight bars and carved scroll medallions.",
              (_P("width", "Width", 1.4, 0.8, 2.4, 0.1), _P("height", "Height", 0.55, 0.25, 0.9, 0.05))),
    ds.Design("ml_kepala_tingkap", KIND, "Window head panel", "facade",
              "Framed Malay kepala tingkap ventilation transom pierced with geometric stars and diamond fretwork.",
              (_P("width", "Width", 1.4, 0.8, 2.4, 0.1), _P("height", "Height", 0.48, 0.22, 0.8, 0.04),
               _P("stars", "Star panels", 3, 2, 6, 1, "", 0))),
    ds.Design("ml_rehal_stand", KIND, "Folding book stand", "ground",
              "Interlocking carved timber rehal X-frame book stand with notched feet and V-cradle for sacred texts.",
              (_P("length", "Board length", 0.48, 0.25, 0.7, 0.02), _P("width", "Board width", 0.24, 0.12, 0.35, 0.02),
               _P("angle", "Open angle", 45, 30, 60, 1, "°", 0))),
    ds.Design("ml_beduk_drum", KIND, "Mosque beduk drum", "ground",
              "Hollowed timber mosque beduk barrel drum with pegged rawhide head, rattan hoops, cradle and mallet.",
              (_P("length", "Drum length", 1.6, 0.8, 2.4, 0.1), _P("diameter", "Drum width", 0.95, 0.5, 1.5, 0.05),
               _P("stand_height", "Stand height", 0.65, 0.4, 1.0, 0.05))),
    ds.Design("window_louvre_shutter", KIND, "Louvre window", "wall",
              "Traditional Malay tingkap ram window with projecting sill and twin shutters of fixed timber louvres.",
              (_P("width", "Width", 1.2, 0.7, 2.2, 0.1), _P("height", "Height", 1.6, 0.9, 2.6, 0.1),
               _P("depth", "Push in", 0.25, 0.12, 0.5, 0.05), _P("slats", "Louvre slats", 10, 5, 18, 1, "", 0))),
    ds.Design("ml_batu_nisan", KIND, "Malay grave markers", "ground",
              "Matched pair of carved winged batu nisan headstones with lotus collars standing on a stepped stone kerb.",
              (_P("height", "Marker height", 0.80, 0.35, 1.2, 0.05), _P("spacing", "Pair spacing", 1.3, 0.6, 2.2, 0.1))),
    ds.Design("ml_tiang_seri", KIND, "Ceremonial main post", "ground",
              "Octagonal chamfered belian tiang seri main post on a granite pad with gilded collar bands and brackets.",
              (_P("width", "Post width", 0.32, 0.16, 0.5, 0.02), _P("height", "Height", 3.8, 2.2, 8.0, 0.2),
               _P("bands", "Collar bands", 3, 1, 5, 1, "", 0))),
    ds.Design("ml_speakers_dais", KIND, "Speaker's dais", "ground",
              "Stepped carpeted platform with high-backed seat, lectern, carved backdrop and scalloped canopy roof.",
              (_P("width", "Width", 3.2, 2.0, 6.0, 0.2), _P("depth", "Depth", 2.4, 1.6, 4.0, 0.2),
               _P("platform_height", "Platform", 0.55, 0.3, 0.85, 0.05), _P("canopy_height", "Canopy", 2.8, 2.2, 4.0, 0.2))),
    ds.Design("ml_folded_plate_roof", KIND, "Folded-plate roof", "ground",
              "Radial pleated folded-plate pyramidal mosque roof with sawtooth eaves, golden fold ridges and spire.",
              (_P("width", "Diameter", 12.0, 6.0, 28.0, 1.0), _P("height", "Roof rise", 5.5, 2.5, 14.0, 0.5),
               _P("folds", "Fold facets", 12, 6, 18, 2, "", 0), _P("fold_depth", "Pleat depth", 1.2, 0.4, 2.6, 0.1))),
    ds.Design("ml_precast_sunscreen", KIND, "Precast sunscreen", "facade",
              "Deep precast concrete egg-crate brise-soleil facade grid filled with pointed-arch cut-out cell inserts.",
              (_P("width", "Width", 4.0, 1.4, 10.0, 0.2), _P("height", "Height", 3.6, 1.4, 9.0, 0.2),
               _P("depth", "Fin depth", 0.55, 0.25, 1.2, 0.05), _P("columns", "Columns", 4, 2, 8, 1, "", 0),
               _P("rows", "Rows", 3, 2, 6, 1, "", 0))),
    ds.Design("ml_ablution_row", KIND, "Ablution tap station", "ground",
              "Tiled tempat wuduk ablution wall with brass taps, grated foot-washing trough and matching row of stools.",
              (_P("length", "Length", 4.5, 2.0, 12.0, 0.5), _P("taps", "Taps", 5, 2, 12, 1, "", 0),
               _P("wall_height", "Wall height", 1.15, 0.85, 1.5, 0.05))),
    ds.Design("ml_mosque_gateway", KIND, "Mosque gateway arch", "ground",
              "Monumental freestanding mosque entrance arch flanked by twin domed octagonal minaret pylons.",
              (_P("width", "Total width", 10.0, 6.0, 15.0, 0.5), _P("height", "Arch height", 5.8, 3.8, 9.0, 0.2),
               _P("pylon_height", "Pylon height", 8.5, 5.5, 14.0, 0.5))),
    ds.Design("ml_tabir_screen", KIND, "Prayer hall screen", "ground",
              "Row of timber tabir prayer-hall partition screens with lower modesty panels, lattices and arched crests.",
              (_P("panels", "Panels", 3, 1, 6, 1, "", 0), _P("panel_width", "Panel width", 1.2, 0.8, 1.8, 0.1),
               _P("height", "Height", 2.0, 1.5, 2.6, 0.1))),
    ds.Design("ml_tugu_memorial", KIND, "Tugu memorial pillar", "ground",
              "Tapering white-and-gold octagonal heroes memorial pillar on a stepped granite plinth with plaques.",
              (_P("height", "Total height", 9.0, 5.0, 20.0, 0.5), _P("base_width", "Plinth width", 4.4, 2.6, 9.0, 0.2),
               _P("steps", "Plinth steps", 3, 1, 6, 1, "", 0))),
    ds.Design("ml_fish_fence_trap", KIND, "Tidal fish fence trap", "ground",
              "Diverging V-wings of bamboo stakes and woven rattan screens guiding fish into a round catching pen.",
              (_P("wing_length", "Wing length", 6.5, 3.0, 14.0, 0.5), _P("pen_diameter", "Pen width", 3.2, 1.6, 5.5, 0.2),
               _P("height", "Stake height", 2.0, 1.2, 3.2, 0.2))),
    ds.Design("ml_multidome_roof", KIND, "Multi-dome roof deck", "ground",
              "Square roof deck crowned with a large central ribbed gold dome encircled by smaller lead bay domes.",
              (_P("width", "Width", 14.0, 8.0, 30.0, 1.0), _P("depth", "Depth", 14.0, 8.0, 30.0, 1.0),
               _P("dome_grid", "Bay grid", 3, 3, 5, 1, "", 0), _P("dome_height", "Main rise", 3.6, 2.0, 7.0, 0.2))),
    ds.Design("ml_horseshoe_arch", KIND, "Horseshoe arch", "wall",
              "Inward-curving horseshoe archway framed with contrasting voussoirs, jamb columns and a moulded alfiz.",
              (_P("width", "Width", 1.8, 0.9, 3.6, 0.1), _P("height", "Height", 3.0, 1.8, 4.5, 0.1),
               _P("depth", "Push in", 0.35, 0.15, 0.8, 0.05))),
    ds.Design("ml_chhatri_kiosk", KIND, "Chhatri domed kiosk", "ground",
              "Open polygonal roof pavilion with slender columns, sloping chhajja shade eave and ribbed onion dome.",
              (_P("diameter", "Diameter", 2.6, 1.4, 4.2, 0.2), _P("height", "Height", 4.2, 2.4, 6.2, 0.2),
               _P("sides", "Sides", 8, 4, 10, 2, "", 0))),
    ds.Design("ml_star_jali_screen", KIND, "Geometric jali screen", "facade",
              "Pierced stone jali ventilation screen cut with repeating eight-point stars and gilded inner star rims.",
              (_P("width", "Width", 2.2, 0.8, 4.0, 0.2), _P("height", "Height", 2.4, 0.8, 4.5, 0.2),
               _P("columns", "Columns", 3, 2, 5, 1, "", 0), _P("rows", "Rows", 3, 2, 5, 1, "", 0))),
)

BUILDERS = {
    "ml_limas_roof": _build_limas_roof,
    "ml_kepala_pintu": _build_kepala_pintu,
    "ml_kepala_tingkap": _build_kepala_tingkap,
    "ml_rehal_stand": _build_rehal_stand,
    "ml_beduk_drum": _build_beduk_drum,
    "window_louvre_shutter": _build_window_louvre_shutter,
    "ml_batu_nisan": _build_batu_nisan,
    "ml_tiang_seri": _build_tiang_seri,
    "ml_speakers_dais": _build_speakers_dais,
    "ml_folded_plate_roof": _build_folded_plate_roof,
    "ml_precast_sunscreen": _build_precast_sunscreen,
    "ml_ablution_row": _build_ablution_row,
    "ml_mosque_gateway": _build_mosque_gateway,
    "ml_tabir_screen": _build_tabir_screen,
    "ml_tugu_memorial": _build_tugu_memorial,
    "ml_fish_fence_trap": _build_fish_fence_trap,
    "ml_multidome_roof": _build_multidome_roof,
    "ml_horseshoe_arch": _build_horseshoe_arch,
    "ml_chhatri_kiosk": _build_chhatri_kiosk,
    "ml_star_jali_screen": _build_star_jali_screen,
}

OUTLINES = {
    "ml_horseshoe_arch": lambda w, h: g.arch_outline(w, h, "horseshoe"),
}

sw.register(
    DESIGNS,
    BUILDERS,
    outlines=OUTLINES,
    doorlike=("ml_horseshoe_arch",),
    words=WORDS,
)
