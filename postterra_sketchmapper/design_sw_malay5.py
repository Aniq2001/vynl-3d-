"""Mosque & Malay pieces, part 5 (items 81-94 of the Mosque & Malay catalogue plus the four planned mosque pieces
dome_onion, minaret, roof_tiered and finial_crescent): Sarawak tall long roof (bumbung panjang), stepped roof chain,
wedding dais (pelamin), continuous eave vent frieze band, carved gable boards (pemeleh), bamboo/rattan roll-up blind
(bidai), verandah cut-out balustrade (jejala), water-village plank boardwalk (titian), ribbed gold onion dome, small
drying balcony (jemuran), selambau lift-net frame, mosque river platform on piles, Malay roof crown finial (mustaka),
carved Malay timber pulpit, onion dome, minaret, tiered mosque roof and crescent spire finial."""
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
CARPET_RED = (146, 36, 40)
CLOTH_CREAM = (242, 232, 206)
NET_CORD = (160, 146, 114)
GLASS_TEAL = (108, 168, 174)
LEAD_GREY = (118, 124, 130)

WORDS = {
    MARBLE: "marble",
    CARPET_RED: "crimson velvet",
    CLOTH_CREAM: "drapery",
    NET_CORD: "netting",
    GLASS_TEAL: "teal glass",
    LEAD_GREY: "lead grey",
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


# --------------------------------------------------------------------------- 81. Sarawak tall long roof (bumbung panjang)
def _build_bumbung_panjang(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    pitch = float(v["pitch"])
    over = float(v["overhang"])

    # Timber wall-plate ring frame & exposed eave rafter tails
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, -d / 2, 0.0, w / 2, d / 2, 0.22), piece="wall plate")
    z_eave = 0.20
    n_raf = max(5, min(14, int(round(w / 1.1)) + 1))
    for i in range(n_raf):
        rx = -w / 2 + w * i / max(1, n_raf - 1)
        m.add(sw.TIMBER_LIGHT, *g.box(rx - 0.045, -d / 2 - over * 0.85, z_eave - 0.06,
                                      rx + 0.045, d / 2 + over * 0.85, z_eave + 0.05), piece="eave rafters")

    # Steep main gable slopes (ridge along x)
    z_top = g.add_gable_roof(m, sw.BELIAN, 0.0, 0.0, z_eave, w, d, pitch, thick=0.11, overhang=over,
                             ridge_along_x=True, piece="main slopes")

    # Flared gentler lower eave kick-up skirts & scalloped golden eave fascia trim on both sides
    kick_d = over * 0.72
    n_sc = max(8, min(28, int(round((w + 2 * over) / 0.55))))
    sw_sc = (w + 2.0 * over) / n_sc
    for sgn in (-1, 1):
        y_in = sgn * (d / 2 + over * 0.75)
        y_out = sgn * (d / 2 + over + kick_d)
        prof = Polygon([
            (y_in, z_eave + 0.16), (y_out, z_eave - 0.08),
            (y_out, z_eave), (y_in, z_eave + 0.25),
        ])
        g.add_poly_x(m, sw.BELIAN, prof, -w / 2 - over, w / 2 + over, piece="eave skirts")
        # Carved golden eave fascia strip & hanging scallops
        m.add(sw.GOLD, *g.box(-w / 2 - over, y_out - sgn * 0.04, z_eave - 0.14,
                              w / 2 + over, y_out + sgn * 0.01, z_eave - 0.02), piece="eave fascia")
        for i in range(n_sc):
            cx = -w / 2 - over + (i + 0.5) * sw_sc
            drop = Polygon([(cx - sw_sc * 0.42, z_eave - 0.13), (cx + sw_sc * 0.42, z_eave - 0.13),
                            (cx, z_eave - 0.25)])
            g.add_poly_y(m, sw.TIMBER_LIGHT, drop, min(y_out, y_out - sgn * 0.03),
                         max(y_out, y_out - sgn * 0.03), piece="fascia scallops")

    # Triangular tebar layar gable infills with radiating sunburst slats, sculpted pemeleh & tunjuk langit
    span_y = d / 2 + over
    rise = span_y * math.tan(math.radians(pitch))
    tri = Polygon([(-span_y, z_eave), (span_y, z_eave), (0.0, z_eave + rise)])
    for sgn in (-1, 1):
        gx = sgn * (w / 2 + over * 0.75)
        g.add_poly_x(m, sw.TIMBER_LIGHT, tri, gx - 0.04, gx + 0.04, piece="gable infills")
        # Sunburst half-disc & radial vent ribs on gable face
        fx = gx + sgn * 0.045
        hr = min(span_y * 0.24, rise * 0.28)
        hdisc = Point(0.0, z_eave + 0.08).buffer(hr, quad_segs=10).intersection(
            sbox(-hr, z_eave + 0.08, hr, z_eave + 0.08 + hr))
        g.add_poly_x(m, sw.GOLD, hdisc, min(fx, fx + sgn * 0.035), max(fx, fx + sgn * 0.035), piece="gable sunburst")
        for k in range(7):
            ang = math.radians(16) + math.radians(148) * k / 6.0
            ca, sa = math.cos(ang), math.sin(ang)
            denom = abs(ca) * math.tan(math.radians(pitch)) + sa
            tmax = max(hr + 0.08, (rise - 0.18) / max(0.2, denom))
            m.add(sw.BELIAN, *g.cyl((fx, hr * 0.85 * ca, z_eave + 0.08 + hr * 0.85 * sa),
                                    (fx, tmax * ca, z_eave + 0.08 + tmax * sa), 0.026, n=6), piece="gable slats")
        # Sculpted golden pemeleh bargeboards with upturned corner horns
        bx = sgn * (w / 2 + over + 0.03)
        for sy in (-1, 1):
            m.add(sw.GOLD, *g.cyl((bx, sy * span_y, z_eave), (bx, 0.0, z_top + 0.02), 0.085, 0.068, n=8),
                  piece="pemeleh boards")
            # Upturned sulur bayung corner scroll horn
            m.add(sw.GOLD, *g.cyl((bx, sy * span_y, z_eave),
                                  (bx, sy * (span_y + 0.34), z_eave + 0.36), 0.06, 0.022, n=6),
                  piece="pemeleh boards")
        # Turned tunjuk langit apex finial with collar rings
        fin_h = max(0.85, rise * 0.22)
        prof = [
            (0.0, 0.0), (0.09, 0.0), (0.12, fin_h * 0.16), (0.065, fin_h * 0.28),
            (0.11, fin_h * 0.52), (0.05, fin_h * 0.72), (0.02, fin_h * 0.92), (0.0, fin_h),
        ]
        m.add(sw.GOLD, *g.lathe(prof, n=12, cx=bx, cy=0.0, cz=z_top - 0.04), piece="gable finials")

    # Copper ridge cap & repeating carved perabung cresting along full ridge length
    m.add(sw.COPPER, *g.cyl((-w / 2 - over, 0.0, z_top), (w / 2 + over, 0.0, z_top), 0.095, n=8), piece="ridge cap")
    n_cr = max(6, min(22, int(round((w + 2 * over) / 0.65))))
    cr_step = (w + 2 * over - 0.4) / n_cr
    for i in range(n_cr):
        cx = -(w + 2 * over - 0.4) / 2 + (i + 0.5) * cr_step
        leaf = Polygon([(cx - cr_step * 0.38, z_top + 0.06), (cx + cr_step * 0.38, z_top + 0.06),
                        (cx + cr_step * 0.18, z_top + 0.24), (cx, z_top + 0.34),
                        (cx - cr_step * 0.18, z_top + 0.24)])
        g.add_poly_y(m, sw.GOLD, leaf, -0.025, 0.025, piece="ridge crest")


# --------------------------------------------------------------------------- 82. Stepped roof chain (rumah ibu/serambi/selang/dapur)
def _build_stepped_roof_chain(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    sections = int(round(v["sections"]))
    pitch = float(v["pitch"])

    # Chain of 2 to 4 descending Malay gable roofs linked by box gutters (talang) along y
    sec_d = d / max(2, sections)
    for k in range(max(2, sections)):
        cy = -d / 2 + (k + 0.5) * sec_d
        scale_w = 1.0 if k == 0 else max(0.68, 1.0 - 0.10 * k)
        sw_k = w * scale_w
        z_plate = max(0.24, 1.28 - 0.34 * k)
        sec_pitch = max(24.0, pitch - 6.0 * k)
        # Perimeter wall-plate ring frame with recessed corner timber posts & fascia frieze
        m.add(sw.TIMBER_LIGHT, *g.box(-sw_k / 2, cy - sec_d * 0.44, 0.0, sw_k / 2, cy + sec_d * 0.44, z_plate),
              piece="tier frames")
        for sx in (-sw_k / 2 + 0.08, sw_k / 2 - 0.08):
            for sy in (cy - sec_d * 0.42, cy + sec_d * 0.42):
                m.add(sw.BELIAN, *g.box(sx - 0.09, sy - 0.09, 0.0, sx + 0.09, sy + 0.09, z_plate + 0.04),
                      piece="corner posts")
        # Steep gable roof for this section
        col = sw.BELIAN if k < 2 else sw.ATAP
        pc = "main roofs" if k < 2 else "rear roofs"
        over_k = 0.30
        z_top = g.add_gable_roof(m, col, 0.0, cy, z_plate - 0.04, sw_k, sec_d * 0.88, sec_pitch,
                                 thick=0.09, overhang=over_k, ridge_along_x=True, piece=pc)
        # Gable tebar layar infill, golden bargeboards & apex tunjuk langit finials at both ends
        span_y = sec_d * 0.44 + over_k
        rise_k = span_y * math.tan(math.radians(sec_pitch))
        tri = Polygon([(cy - span_y, z_plate - 0.04), (cy + span_y, z_plate - 0.04), (cy, z_plate - 0.04 + rise_k)])
        for sgn in (-1, 1):
            gx = sgn * (sw_k / 2 + over_k * 0.72)
            g.add_poly_x(m, sw.TIMBER_LIGHT, tri, gx - 0.035, gx + 0.035, piece="gable infills")
            bx = sgn * (sw_k / 2 + over_k + 0.02)
            m.add(sw.GOLD, *g.cyl((bx, cy - span_y, z_plate - 0.04), (bx, cy, z_top), 0.055, n=6),
                  piece="bargeboards")
            m.add(sw.GOLD, *g.cyl((bx, cy + span_y, z_plate - 0.04), (bx, cy, z_top), 0.055, n=6),
                  piece="bargeboards")
            m.add(sw.GOLD, *g.cyl((bx, cy, z_top - 0.04), (bx, cy, z_top + 0.52 - 0.06 * k), 0.055, 0.015, n=8),
                  piece="ridge finials")
        # Copper ridge cap & scalloped cresting
        m.add(sw.COPPER, *g.cyl((-sw_k / 2 - over_k, cy, z_top), (sw_k / 2 + over_k, cy, z_top), 0.072, n=8),
              piece="ridge caps")
        # Box gutter (talang) joining adjacent roof tiers with side rainwater spouts
        if k > 0:
            gy = -d / 2 + k * sec_d
            m.add(LEAD_GREY, *g.box(-sw_k / 2 - 0.28, gy - 0.14, z_plate - 0.08,
                                    sw_k / 2 + 0.28, gy + 0.14, z_plate + 0.06), piece="box gutters")
            for sgn in (-1, 1):
                m.add(LEAD_GREY, *g.cyl((sgn * (sw_k / 2 + 0.22), gy, z_plate - 0.02),
                                        (sgn * (sw_k / 2 + 0.52), gy, z_plate - 0.14), 0.055, 0.045, n=8),
                      piece="box gutters")


# --------------------------------------------------------------------------- 83. Wedding dais (pelamin)
def _build_pelamin_dais(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    plat_h = float(v["platform_height"])
    back_h = float(v["backdrop_height"])

    # Raised carpeted ceremonial platform & front entry step
    m.add(sw.BELIAN, *g.box(-w / 2, -d / 2, 0.0, w / 2, d / 2, plat_h), piece="dais base")
    m.add(CARPET_RED, *g.box(-w / 2 + 0.05, -d / 2 + 0.05, plat_h, w / 2 - 0.05, d / 2 - 0.05, plat_h + 0.04),
          piece="dais carpet")
    m.add(CARPET_RED, *g.box(-w * 0.38, -d / 2 - 0.36, 0.0, w * 0.38, -d / 2, plat_h * 0.52), piece="front step")

    # Ornate pointed-arch backdrop screen with draped side curtains & golden crest
    z_top = plat_h + back_h
    m.add(CLOTH_CREAM, *g.box(-w / 2 + 0.06, d / 2 - 0.14, plat_h, w / 2 - 0.06, d / 2 - 0.04, z_top), piece="backdrop drape")
    # Carved golden ogee arch frame against backdrop
    arch = g.arch_poly(w * 0.72, back_h * 0.86, "ogee").difference(g.arch_poly(w * 0.56, back_h * 0.72, "ogee"))
    g.add_poly_y(m, sw.GOLD, affinity.translate(arch, 0.0, plat_h + 0.04), d / 2 - 0.22, d / 2 - 0.12, piece="carved arch")
    # Draped crimson side curtains & scalloped pelmet valance across top
    for sx in (-w / 2 + 0.20, w / 2 - 0.20):
        m.add(CARPET_RED, *g.cyl((sx, d / 2 - 0.22, plat_h + 0.04), (sx, d / 2 - 0.22, z_top), 0.14, 0.18, n=10),
              piece="side drapes")
    m.add(sw.GOLD, *g.box(-w / 2 - 0.04, d / 2 - 0.36, z_top - 0.24, w / 2 + 0.04, d / 2, z_top + 0.06), piece="canopy pelmet")

    # Twin bridal throne chairs & flanking floral urn pedestals
    for sx in (-w * 0.16, w * 0.16):
        m.add(sw.GOLD, *g.box(sx - 0.28, -0.05, plat_h + 0.04, sx + 0.28, 0.44, plat_h + 0.48), piece="bridal chairs")
        m.add(CLOTH_CREAM, *g.box(sx - 0.24, 0.34, plat_h + 0.48, sx + 0.24, 0.44, plat_h + 1.32), piece="chair backs")
    for sx in (-w / 2 + 0.32, w / 2 - 0.32):
        m.add(MARBLE, *g.prism_n(sx, -d * 0.24, plat_h + 0.04, plat_h + 0.68, 0.16, 0.14, n=8), piece="urn pedestals")
        m.add(sw.GOLD, *g.prism_n(sx, -d * 0.24, plat_h + 0.68, plat_h + 0.96, 0.12, 0.22, n=10), piece="floral urns")


# --------------------------------------------------------------------------- 84. Continuous vent frieze band under eaves
def _build_vent_frieze(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    tiles = int(round(v["tiles"]))
    thick = 0.055
    rail = max(0.04, h * 0.15)

    # Top and bottom moulded frieze rails (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, rail), piece="frieze rails")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, h - rail, w / 2, 0.0, h), piece="frieze rails")

    # Repeating pierced floral/star ventilation tiles separated by mullions
    n = max(3, tiles)
    tw = w / n
    ih = h - 2.0 * rail
    for i in range(n):
        x0 = -w / 2 + i * tw
        x1 = x0 + tw
        xm = 0.5 * (x0 + x1)
        m.add(sw.BELIAN, *g.box(x0 - 0.018, -thick, rail, x0 + 0.018, 0.0, h - rail), piece="mullions")
        # Pierced diamond lattice & central star boss inside each tile
        g.add_lattice(m, sw.TIMBER_LIGHT, x0 + 0.018, x1 - 0.018, rail, h - rail, -thick * 0.80, -thick * 0.18,
                      nx=2, nz=1, bar=0.018, style="diamond", piece="vent tiles")
        sr = min(tw * 0.28, ih * 0.36)
        pts = [(xm + (sr if k % 2 == 0 else sr * 0.5) * math.cos(k * math.pi / 4),
                h * 0.5 + (sr if k % 2 == 0 else sr * 0.5) * math.sin(k * math.pi / 4)) for k in range(8)]
        g.add_poly_y(m, sw.GOLD, Polygon(pts), -thick * 0.92, -thick * 0.14, piece="floral bosses")
    m.add(sw.BELIAN, *g.box(w / 2 - 0.036, -thick, rail, w / 2, 0.0, h - rail), piece="mullions")


# --------------------------------------------------------------------------- 85. Carved gable boards (pemeleh)
def _build_pemeleh_boards(m: ds._Mesh, v: dict):
    w = float(v["width"])
    pitch = float(v["pitch"])
    board_d = float(v["board_depth"])
    thick = 0.075
    rise = (w / 2.0) * math.tan(math.radians(pitch))

    # Pair of sculpted pitched carved pemeleh bargeboards meeting at gable apex (all y <= 0)
    for sgn in (-1, 1):
        # Main carved belian bargeboard with sweeping upturned sulur bayung lower scroll wing
        pts = [
            (0.0, rise + board_d * 0.62),
            (sgn * (w / 2.0), board_d * 0.50),
            (sgn * (w / 2.0 + board_d * 0.62), board_d * 1.05),
            (sgn * (w / 2.0 + board_d * 0.72), board_d * 0.68),
            (sgn * (w / 2.0 + board_d * 0.42), 0.0),
            (sgn * (w / 2.0 - board_d * 0.35), 0.0),
            (0.0, rise - board_d * 0.48),
        ]
        g.add_poly_y(m, sw.BELIAN, Polygon(pts).buffer(0), -thick * 0.78, 0.0, piece="gable boards")
        # Inner bevelled timber moulding strip stepped forward
        pts_in = [
            (0.0, rise + board_d * 0.34),
            (sgn * (w / 2.0 + board_d * 0.08), board_d * 0.28),
            (sgn * (w / 2.0 - board_d * 0.14), board_d * 0.10),
            (0.0, rise - board_d * 0.24),
        ]
        g.add_poly_y(m, sw.TIMBER_LIGHT, Polygon(pts_in).buffer(0), -thick * 0.94, -thick * 0.20, piece="inner mouldings")
        # Raised golden scroll edge bead along board spine & curled lower horn volute
        m.add(sw.GOLD, *g.cyl((sgn * w / 2.0, -thick * 0.68, board_d * 0.34),
                              (0.0, -thick * 0.68, rise + board_d * 0.30), 0.024, n=8), piece="scroll trim")
        m.add(sw.GOLD, *g.cyl((sgn * (w / 2.0 + board_d * 0.16), -thick * 0.68, board_d * 0.38),
                              (sgn * (w / 2.0 + board_d * 0.58), -thick * 0.68, board_d * 0.92), 0.022, 0.012, n=6),
              piece="scroll trim")
        # Repeating carved diamond floral bosses along each slope
        n_b = max(3, min(8, int(round(w / 0.75))))
        br = min(board_d * 0.22, 0.07)
        for k in range(1, n_b):
            f = k / n_b
            bx = sgn * (w / 2.0) * f
            bz = (rise + board_d * 0.06) * (1.0 - f) + board_d * 0.22 * f
            diam = Polygon([(bx, bz - br), (bx + br * 0.75, bz), (bx, bz + br), (bx - br * 0.75, bz)])
            g.add_poly_y(m, sw.GOLD, diam, -thick, -thick * 0.45, piece="floral bosses")

    # Turned tunjuk langit apex finial with bulbous collar rings (strictly y <= 0)
    fin_h = max(0.45, board_d * 2.15)
    r_f = min(0.045, thick * 0.42)
    cy = -(r_f + 0.008)
    prof = [
        (0.0, 0.0), (r_f * 0.95, 0.0), (r_f * 1.0, fin_h * 0.16), (r_f * 0.55, fin_h * 0.26),
        (r_f * 0.92, fin_h * 0.48), (r_f * 0.42, fin_h * 0.68), (r_f * 0.22, fin_h * 0.90), (0.0, fin_h),
    ]
    m.add(sw.GOLD, *g.lathe(prof, n=12, cx=0.0, cy=cy, cz=rise + board_d * 0.12), piece="apex finial")


# --------------------------------------------------------------------------- 86. Bamboo / rattan roll-up blind (bidai)
def _build_bidai_blind(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    roll = float(v["roll_up"]) / 100.0
    thick = 0.09

    # Top timber head-rail & mounting brackets (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2 - 0.04, -thick, h - 0.08, w / 2 + 0.04, 0.0, h), piece="head rail")

    # Hanging slats from z_roll up to h - 0.08
    drop_h = max(0.18, (h - 0.14) * (1.0 - 0.72 * roll))
    z_bot = h - 0.08 - drop_h
    n_slats = max(6, min(28, int(round(drop_h / 0.075))))
    dz = drop_h / n_slats
    for j in range(n_slats):
        z = z_bot + (j + 0.5) * dz
        m.add(sw.BAMBOO, *g.box(-w / 2, -0.042, z - dz * 0.36, w / 2, -0.018, z + dz * 0.36), piece="bamboo slats")

    # Vertical woven rattan binding cords across slats
    n_cords = max(3, min(8, int(round(w / 0.45)) + 1))
    for i in range(n_cords):
        cx = -w / 2 + 0.12 + (w - 0.24) * i / max(1, n_cords - 1)
        m.add(sw.RATTAN, *g.cyl((cx, -0.046, z_bot), (cx, -0.046, h - 0.08), 0.010, n=6), piece="binding cords")

    # Rolled bamboo cylinder along bottom edge (grows thicker as roll-up increases, kept at y <= 0!)
    roll_r = 0.032 + 0.055 * roll
    cy = -(roll_r + 0.008)
    m.add(sw.RATTAN, *g.cyl((-w / 2, cy, z_bot), (w / 2, cy, z_bot), roll_r, n=12), piece="rolled cylinder")


# --------------------------------------------------------------------------- 87. Verandah balustrade with cut-out balusters (jejala)
def _build_jejala_balustrade(m: ds._Mesh, v: dict):
    length = float(v["length"])
    h = float(v["height"])
    bays = int(round(v["bays"]))

    # Moulded verandah posts on base plinths with pyramid caps
    xs = np.linspace(-length / 2 + 0.08, length / 2 - 0.08, max(2, bays + 1))
    for x in xs:
        m.add(sw.BELIAN, *g.box(x - 0.09, -0.09, 0.0, x + 0.09, 0.09, 0.10), piece="post bases")
        m.add(sw.BELIAN, *g.box(x - 0.065, -0.065, 0.10, x + 0.065, 0.065, h + 0.04), piece="posts")
        m.add(sw.GOLD, *g.prism_n(x, 0.0, h + 0.04, h + 0.18, 0.085, 0.018, n=4, phase=math.pi / 4), piece="post caps")

    # Continuous top handrail and bottom sill rail
    m.add(sw.BELIAN, *g.box(-length / 2, -0.06, 0.08, length / 2, 0.06, 0.14), piece="rails")
    m.add(sw.BELIAN, *g.box(-length / 2 - 0.04, -0.07, h - 0.07, length / 2 + 0.04, 0.07, h), piece="rails")

    # Closely spaced flat symmetrical cut-out jejala balusters between posts
    for i in range(len(xs) - 1):
        xa, xb = xs[i] + 0.07, xs[i + 1] - 0.07
        bw_span = xb - xa
        n_b = max(3, min(14, int(round(bw_span / 0.16))))
        pitch = bw_span / n_b
        for k in range(n_b):
            cx = xa + (k + 0.5) * pitch
            g.add_poly_y(m, sw.TIMBER_LIGHT, _cutout_baluster(cx, 0.13, h - 0.06, min(0.11, pitch * 0.68)),
                         -0.022, 0.022, piece="cutout balusters")


# --------------------------------------------------------------------------- 88. Water village plank boardwalk (titian)
def _build_titian_boardwalk(m: ds._Mesh, v: dict):
    w = float(v["width"])
    length = float(v["length"])
    pile_h = float(v["pile_height"])
    bays = int(round(v["bays"]))

    # Twin rows of thin belian piles with diagonal cross-bracing & cross-head bearers
    xs = np.linspace(-length / 2 + 0.25, length / 2 - 0.25, max(2, bays + 1))
    for i, x in enumerate(xs):
        for sy in (-w / 2 + 0.10, w / 2 - 0.10):
            m.add(sw.BELIAN, *g.cyl((x, sy, 0.0), (x, sy, pile_h), 0.065, 0.055, n=8), piece="timber piles")
        # Cross-bearer beam & X-bracing
        m.add(sw.BELIAN, *g.box(x - 0.05, -w / 2, pile_h - 0.14, x + 0.05, w / 2, pile_h), piece="cross bearers")
        if pile_h > 0.65:
            m.add(sw.BARK, *g.cyl((x, -w / 2 + 0.10, 0.22), (x, w / 2 - 0.10, pile_h - 0.14), 0.032, n=6),
                  piece="cross braces")
            m.add(sw.BARK, *g.cyl((x, w / 2 - 0.10, 0.22), (x, -w / 2 + 0.10, pile_h - 0.14), 0.032, n=6),
                  piece="cross braces")

    # Longitudinal stringers & spaced transverse deck planks
    for sy in (-w / 2 + 0.16, w / 2 - 0.16):
        m.add(sw.BELIAN, *g.box(-length / 2, sy - 0.045, pile_h - 0.08, length / 2, sy + 0.045, pile_h + 0.02), piece="stringers")
    n_planks = max(8, min(32, int(round(length / 0.22))))
    pw = length / n_planks
    for k in range(n_planks):
        x0 = -length / 2 + k * pw + 0.016
        x1 = -length / 2 + (k + 1) * pw - 0.016
        m.add(sw.TIMBER_LIGHT, *g.box(x0, -w / 2, pile_h + 0.02, x1, w / 2, pile_h + 0.07), piece="deck planks")

    # Short side spur branch to a stilt house + one-sided safety rail
    spur_l = min(1.8, w * 1.1)
    m.add(sw.TIMBER_LIGHT, *g.box(-0.65, w / 2, pile_h + 0.02, 0.65, w / 2 + spur_l, pile_h + 0.07), piece="side spur")
    for sx in (-0.52, 0.52):
        m.add(sw.BELIAN, *g.cyl((sx, w / 2 + spur_l - 0.14, 0.0), (sx, w / 2 + spur_l - 0.14, pile_h), 0.055, n=8),
              piece="timber piles")
    g.add_balustrade(m, sw.BELIAN, (-length / 2 + 0.25, -w / 2 + 0.08, pile_h + 0.07),
                     (length / 2 - 0.25, -w / 2 + 0.08, pile_h + 0.07), h=0.90, spacing=0.55,
                     post_r=0.036, piece="handrail")


# --------------------------------------------------------------------------- 89. Ribbed gold onion dome
def _build_ribbed_gold_dome(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    dome_h = float(v["dome_height"])
    drum_h = float(v["drum_height"])
    ribs = int(round(v["ribs"]))

    # Panelled circular base drum with moulded plinth & cornice
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, drum_h * 0.22, rad * 1.08, rad * 1.04, n=20), piece="drum plinth")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, drum_h * 0.22, drum_h * 0.86, rad * 1.00, rad * 1.00, n=20), piece="drum wall")
    m.add(MARBLE, *g.prism_n(0, 0, drum_h * 0.86, drum_h, rad * 1.08, rad * 1.08, n=20), piece="drum cornice")

    # Lotus-petal collar ring around dome base
    n_pet = max(8, ribs)
    for k in range(n_pet):
        a = 2.0 * math.pi * k / n_pet
        m.add(sw.COPPER, *g.prism_n(rad * 0.96 * math.cos(a), rad * 0.96 * math.sin(a),
                                    drum_h - 0.04, drum_h + dome_h * 0.16, rad * 0.16, rad * 0.06, n=6),
              piece="lotus collar")

    # Bulbous gilded onion dome with prominent vertical raised ribs & crescent finial
    g.add_dome(m, sw.GOLD, rad, dome_h, z0=drum_h, kind="onion", n=24, ribs=ribs, rib_col=sw.COPPER, piece="gold onion dome")
    g.add_crescent_finial(m, sw.GOLD, 0.0, 0.0, drum_h + dome_h - 0.06, max(0.65, dome_h * 0.36), star=True, balls=3,
                          piece="crescent finial")


# --------------------------------------------------------------------------- 90. Small drying balcony (balkoni kecik / jemuran)
def _build_drying_balcony(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    rail_h = float(v["rail_height"])

    # Angled wall support struts & cantilevered joists (all y <= 0, z >= 0)
    z_deck = max(0.55, d * 0.68)
    n_j = max(2, min(6, int(round(w / 0.75)) + 1))
    xs = np.linspace(-w / 2 + 0.12, w / 2 - 0.12, n_j)
    for x in xs:
        m.add(sw.BELIAN, *g.box(x - 0.045, -d, z_deck - 0.10, x + 0.045, 0.0, z_deck), piece="cantilever joists")
        m.add(sw.BELIAN, *g.cyl((x, -0.04, 0.04), (x, -d + 0.12, z_deck - 0.06), 0.042, n=6), piece="wall struts")
    # Wall ledger plate
    m.add(sw.BELIAN, *g.box(-w / 2, -0.07, z_deck - 0.14, w / 2, 0.0, z_deck + 0.02), piece="wall ledger")

    # Open slatted timber floor planks
    n_sl = max(4, min(12, int(round(d / 0.13))))
    dy = (d - 0.06) / n_sl
    for k in range(n_sl):
        y0 = -d + 0.02 + k * dy
        m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, y0, z_deck, w / 2, y0 + dy - 0.018, z_deck + 0.045), piece="slatted deck")

    # Low front & side timber picket railing + raised horizontal clothes-drying pole
    g.add_balustrade(m, sw.TIMBER_LIGHT, (-w / 2 + 0.08, -d + 0.06, z_deck + 0.045),
                     (w / 2 - 0.08, -d + 0.06, z_deck + 0.045), h=rail_h, spacing=0.20,
                     post_r=0.032, piece="railing")
    for sx in (-w / 2 + 0.08, w / 2 - 0.08):
        g.add_balustrade(m, sw.TIMBER_LIGHT, (sx, -d + 0.06, z_deck + 0.045), (sx, -0.04, z_deck + 0.045),
                         h=rail_h, spacing=0.22, post_r=0.032, piece="railing")
        # Upright bracket posts carrying clothes-drying bamboo pole above railing
        m.add(sw.BELIAN, *g.cyl((sx, -d + 0.06, z_deck + rail_h), (sx, -d + 0.06, z_deck + rail_h + 0.55), 0.028, n=6),
              piece="pole posts")
    m.add(sw.BAMBOO, *g.cyl((-w / 2 - 0.10, -d + 0.06, z_deck + rail_h + 0.52),
                            (w / 2 + 0.10, -d + 0.06, z_deck + rail_h + 0.52), 0.024, n=8), piece="drying pole")


# --------------------------------------------------------------------------- 91. Selambau lift-net frame
def _build_selambau_net(m: ds._Mesh, v: dict):
    net_w = float(v["net_size"])
    boom_l = float(v["boom_length"])
    h = float(v["height"])

    # Riverbank stilt shelter platform on 4 timber piles at +y side
    hut_w, hut_d = 2.2, 1.8
    hut_cy = boom_l * 0.34
    deck_z = 1.2
    for sx in (-hut_w / 2 + 0.12, hut_w / 2 - 0.12):
        for sy in (hut_cy - hut_d / 2 + 0.12, hut_cy + hut_d / 2 - 0.12):
            m.add(sw.BELIAN, *g.cyl((sx, sy, 0.0), (sx, sy, deck_z + 1.8), 0.07, n=8), piece="platform piles")
    m.add(sw.TIMBER_LIGHT, *g.box(-hut_w / 2, hut_cy - hut_d / 2, deck_z, hut_w / 2, hut_cy + hut_d / 2, deck_z + 0.08),
          piece="operator deck")
    g.add_gable_roof(m, sw.ATAP, 0.0, hut_cy, deck_z + 1.75, hut_w, hut_d, 26.0, thick=0.08, overhang=0.25,
                     ridge_along_x=True, piece="shelter roof")

    # Tall pivot A-frame & long counterweighted lifting boom reaching over water (-y)
    piv_y = hut_cy - hut_d * 0.42
    piv_z = deck_z + h * 0.52
    for sx in (-0.42, 0.42):
        m.add(sw.BELIAN, *g.cyl((sx, piv_y, deck_z), (0.0, piv_y, piv_z), 0.065, n=8), piece="pivot frame")
    boom_tail = (0.0, hut_cy + hut_d * 0.40, deck_z + 0.55)
    boom_tip = (0.0, piv_y - boom_l * 0.72, deck_z + h)
    m.add(sw.BAMBOO, *g.cyl(boom_tail, boom_tip, 0.07, 0.045, n=8), piece="lifting boom")
    # Counterweight stone slung at tail end of boom
    m.add(sw.GRANITE, *g.prism_n(boom_tail[0], boom_tail[1], deck_z + 0.12, deck_z + 0.52, 0.24, 0.22, n=8),
          piece="counterweight")

    # Drop cord, crossed curved bamboo spreader arms & square suspended lift-net mesh
    net_cy = boom_tip[1]
    apex_z = boom_tip[2] - 0.65
    net_z = max(0.35, deck_z * 0.55)
    m.add(sw.RATTAN, *g.cyl(boom_tip, (0.0, net_cy, apex_z), 0.022, n=6), piece="hoist rope")
    hw = net_w / 2.0
    corners = [(-hw, net_cy - hw), (hw, net_cy - hw), (hw, net_cy + hw), (-hw, net_cy + hw)]
    for cx, cy in corners:
        pts = [[0.0, net_cy, apex_z], [cx * 0.55, net_cy + (cy - net_cy) * 0.55, apex_z * 0.75 + net_z * 0.25], [cx, cy, net_z]]
        m.add(sw.BAMBOO, *g.pipe(pts, 0.036, n=6), piece="spreader arms")
    # Square lift-net perimeter cords & cross-grid webbing
    for i in range(4):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        m.add(NET_CORD, *g.cyl((*p0, net_z), (*p1, net_z), 0.024, n=6), piece="net rim")
    n_mesh = 4
    for k in range(1, n_mesh):
        f = k / n_mesh
        m.add(NET_CORD, *g.cyl((-hw, net_cy - hw + f * net_w, net_z), (hw, net_cy - hw + f * net_w, net_z), 0.015, n=6),
              piece="net mesh")
        m.add(NET_CORD, *g.cyl((-hw + f * net_w, net_cy - hw, net_z), (-hw + f * net_w, net_cy + hw, net_z), 0.015, n=6),
              piece="net mesh")


# --------------------------------------------------------------------------- 92. Mosque river platform on piles
def _build_river_platform(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    deck_h = float(v["deck_height"])
    nx = int(round(v["piles_x"]))
    ny = int(round(v["piles_y"]))

    # Regular grid of cylindrical concrete piles with caps supporting edge beams & deck slab
    xs = np.linspace(-w / 2 + 0.55, w / 2 - 0.55, max(2, nx))
    ys = np.linspace(-d / 2 + 0.55, d / 2 - 0.55, max(2, ny))
    for x in xs:
        for y in ys:
            m.add(sw.GRANITE, *g.cyl((x, y, 0.0), (x, y, deck_h - 0.35), 0.26, 0.24, n=10), piece="concrete piles")
            m.add(MARBLE, *g.box(x - 0.36, y - 0.36, deck_h - 0.38, x + 0.36, y + 0.36, deck_h - 0.16), piece="pile caps")
    # Edge beams & thick mosque deck slab
    m.add(sw.GRANITE, *g.box(-w / 2, -d / 2, deck_h - 0.24, w / 2, d / 2, deck_h), piece="deck slab")
    m.add(MARBLE, *g.box(-w / 2 - 0.12, -d / 2 - 0.12, deck_h, w / 2 + 0.12, d / 2 + 0.12, deck_h + 0.14), piece="deck paving")

    # Perimeter balustrade railings with opening for front river steps
    step_w = min(2.4, w * 0.26)
    z_r = deck_h + 0.14
    for p0, p1 in (((-w / 2 + 0.14, -d / 2 + 0.14), (-step_w / 2, -d / 2 + 0.14)),
                   ((step_w / 2, -d / 2 + 0.14), (w / 2 - 0.14, -d / 2 + 0.14)),
                   ((-w / 2 + 0.14, d / 2 - 0.14), (w / 2 - 0.14, d / 2 - 0.14)),
                   ((-w / 2 + 0.14, -d / 2 + 0.14), (-w / 2 + 0.14, d / 2 - 0.14)),
                   ((w / 2 - 0.14, -d / 2 + 0.14), (w / 2 - 0.14, d / 2 - 0.14))):
        g.add_balustrade(m, sw.LIME_WHITE, (*p0, z_r), (*p1, z_r), h=1.0, spacing=0.50,
                         post_r=0.06, piece="perimeter railing")

    # Concrete steps descending to water level at front (-y)
    n_st = max(3, int(round(deck_h / 0.25)))
    g.add_stairs(m, sw.GRANITE, -step_w / 2, step_w / 2, -d / 2 - n_st * 0.32, -d / 2, 0.0, deck_h + 0.10, n_st,
                 piece="river steps")


# --------------------------------------------------------------------------- 93. Malay roof crown finial (mustaka)
def _build_mustaka_finial(m: ds._Mesh, v: dict):
    h = float(v["height"])
    base_w = float(v["base_width"])
    tiers = int(round(v["tiers"]))
    r = base_w / 2.0

    # Stepped octagonal base plinth & carved lotus-petal collar
    m.add(sw.BELIAN, *g.prism_n(0, 0, 0.0, h * 0.16, r * 1.08, r * 0.92, n=8, phase=math.pi / 8), piece="octagonal base")
    m.add(sw.COPPER, *g.prism_n(0, 0, h * 0.16, h * 0.26, r * 0.94, r * 1.12, n=8, phase=math.pi / 8), piece="lotus collar")
    for k in range(8):
        a = k * math.pi / 4.0 + math.pi / 8
        m.add(sw.GOLD, *g.prism_n(r * 0.92 * math.cos(a), r * 0.92 * math.sin(a),
                                  h * 0.20, h * 0.36, r * 0.22, r * 0.06, n=6), piece="lotus petals")

    # 1 to 4 stacked bulbous tiered lotus-bud crown rings + pointed spire tip
    z0 = h * 0.26
    body_h = h * 0.56
    th = body_h / max(1, tiers)
    for t in range(max(1, tiers)):
        sc = 1.0 - 0.22 * t
        br = r * 0.88 * sc
        zb = z0 + t * th
        prof = [
            (0.0, 0.0), (br * 0.55, 0.0), (br, th * 0.38),
            (br * 0.92, th * 0.65), (br * 0.42, th), (0.0, th),
        ]
        m.add(sw.GOLD, *g.lathe(prof, n=16, cz=zb), piece="crown bulbs")

    # Upper tapered mustaka crown spire
    m.add(sw.GOLD, *g.cyl((0, 0, z0 + body_h - 0.04), (0, 0, h), r * 0.28, 0.012, n=12), piece="crown spire")


# --------------------------------------------------------------------------- 94. Carved Malay timber pulpit
def _build_malay_pulpit(m: ds._Mesh, v: dict):
    w = float(v["width"])
    steps = int(round(v["steps"]))
    h = float(v["height"])
    step_d = 0.28
    box_d = 1.15
    plat_h = min(h * 0.44, steps * 0.24)
    total_d = steps * step_d + box_d
    y0 = -total_d / 2.0

    # Front timber entry steps with moulded treads, scrolled side boards, newels & turned balusters
    g.add_stairs(m, sw.TIMBER_LIGHT, -w / 2, w / 2, y0, y0 + steps * step_d, 0.0, plat_h, steps, piece="entry steps")
    side = Polygon([
        (y0, 0.0), (y0 + total_d, 0.0), (y0 + total_d, plat_h + 0.88),
        (y0 + steps * step_d, plat_h + 0.88), (y0, 0.72),
    ])
    for sgn in (-1, 1):
        sx0, sx1 = sorted((sgn * w / 2, sgn * (w / 2 + 0.07)))
        cx = 0.5 * (sx0 + sx1)
        g.add_poly_x(m, sw.BELIAN, side, sx0, sx1, piece="carved sides")
        # Raised recessed golden panel trim along outer flank
        m.add(sw.GOLD, *g.box(cx + sgn * 0.02, y0 + steps * step_d + 0.10, plat_h + 0.10,
                              cx + sgn * 0.055, y0 + total_d - 0.10, plat_h + 0.74), piece="panel trim")
        # Turned entry newel posts with lotus finials & sloped golden handrails
        m.add(sw.BELIAN, *g.box(cx - 0.055, y0 - 0.055, 0.0, cx + 0.055, y0 + 0.055, 0.96), piece="newel posts")
        m.add(sw.GOLD, *g.prism_n(cx, y0, 0.96, 1.14, 0.065, 0.025, n=8), piece="newel finials")
        m.add(sw.GOLD, *g.cyl((cx, y0, 0.90), (cx, y0 + steps * step_d, plat_h + 0.92), 0.038, n=8), piece="handrails")
        for s_i in range(1, max(2, steps)):
            sy = y0 + s_i * step_d
            sz = plat_h * s_i / max(1, steps)
            m.add(sw.TIMBER_LIGHT, *g.cyl((cx, sy, sz + 0.15), (cx, sy, sz + 0.88), 0.018, 0.015, n=6),
                  piece="stair balusters")

    # Raised panelled speaker box with four carved posts, crimson cushion & pierced kerawang back
    y_b0 = y0 + steps * step_d
    y_b1 = y0 + total_d
    m.add(sw.BELIAN, *g.box(-w / 2, y_b0, 0.0, w / 2, y_b1, plat_h), piece="seat box")
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2 + 0.08, y_b1 - 0.44, plat_h, w / 2 - 0.08, y_b1 - 0.08, plat_h + 0.40),
          piece="preacher seat")
    m.add(CARPET_RED, *g.box(-w / 2 + 0.11, y_b1 - 0.42, plat_h + 0.40, w / 2 - 0.11, y_b1 - 0.10, plat_h + 0.48),
          piece="seat cushion")
    z_eave = h * 0.72
    for px in (-w / 2 + 0.04, w / 2 - 0.04):
        for py in (y_b0 + 0.04, y_b1 - 0.04):
            m.add(sw.BELIAN, *g.box(px - 0.055, py - 0.055, plat_h, px + 0.055, py + 0.055, z_eave), piece="canopy posts")
            m.add(sw.GOLD, *g.box(px - 0.072, py - 0.072, z_eave - 0.12, px + 0.072, py + 0.072, z_eave),
                  piece="post capitals")
    # Carved back panel with pierced kerawang lattice crest & front ogee crest arch
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2 + 0.06, y_b1 - 0.08, plat_h, w / 2 - 0.06, y_b1, plat_h + 0.92),
          piece="back panel")
    g.add_lattice(m, sw.TIMBER_LIGHT, -w / 2 + 0.08, w / 2 - 0.08, plat_h + 0.92, z_eave - 0.06,
                  y_b1 - 0.07, y_b1 - 0.01, nx=3, nz=2, bar=0.022, style="diamond", piece="back fretwork")
    crest = sbox(-w / 2, z_eave - 0.46, w / 2, z_eave).difference(
        affinity.translate(g.arch_poly(w - 0.18, 0.42, "ogee"), 0.0, z_eave - 0.46))
    g.add_poly_y(m, sw.GOLD, crest, y_b0 - 0.03, y_b0 + 0.06, piece="ogee crest")

    # Two-tier steep Malay hip canopy roof with upturned golden corner horns & turned mustaka finial
    cy = 0.5 * (y_b0 + y_b1)
    roof_h = max(0.60, h - z_eave)
    rw, rd = w + 0.52, box_d + 0.52
    r_bot = np.array([[-rw / 2, cy - rd / 2, z_eave - 0.04], [rw / 2, cy - rd / 2, z_eave - 0.04],
                      [rw / 2, cy + rd / 2, z_eave - 0.04], [-rw / 2, cy + rd / 2, z_eave - 0.04]])
    r_mid = np.array([[-rw * 0.34, cy - rd * 0.34, z_eave + roof_h * 0.34],
                      [rw * 0.34, cy - rd * 0.34, z_eave + roof_h * 0.34],
                      [rw * 0.34, cy + rd * 0.34, z_eave + roof_h * 0.34],
                      [-rw * 0.34, cy + rd * 0.34, z_eave + roof_h * 0.34]])
    m.add(sw.BELIAN, *g.loft([r_bot, r_mid], closed=False), piece="lower canopy")
    m.add(sw.TIMBER_LIGHT, *g.box(-rw * 0.30, cy - rd * 0.30, z_eave + roof_h * 0.32,
                                  rw * 0.30, cy + rd * 0.30, z_eave + roof_h * 0.46), piece="canopy lantern")
    z_top = g.add_hip_roof(m, sw.BELIAN, 0.0, cy, z_eave + roof_h * 0.44, rw * 0.72, rd * 0.72, roof_h * 0.34,
                           piece="pulpit roof")
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.add(sw.GOLD, *g.cyl((sx * rw / 2, cy + sy * rd / 2, z_eave - 0.04),
                                  (sx * (rw / 2 + 0.14), cy + sy * (rd / 2 + 0.14), z_eave + 0.14),
                                  0.032, 0.012, n=6), piece="corner horns")
    fh = max(0.28, roof_h * 0.32)
    prof_f = [(0.0, 0.0), (0.08, 0.0), (0.095, fh * 0.25), (0.05, fh * 0.48),
              (0.068, fh * 0.65), (0.02, fh * 0.90), (0.0, fh)]
    m.add(sw.GOLD, *g.lathe(prof_f, n=12, cx=0.0, cy=cy, cz=z_top - 0.03), piece="finial")


# --------------------------------------------------------------------------- 95. Planned: Onion dome (dome_onion)
def _build_dome_onion(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    dome_h = float(v["dome_height"])
    drum_h = float(v["drum_height"])

    # Stepped granite plinth, cylindrical white drum with 12 colonnetted arched windows & marble cornice
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, drum_h * 0.16, rad * 1.12, rad * 1.07, n=24), piece="drum plinth")
    m.add(MARBLE, *g.prism_n(0, 0, drum_h * 0.16, drum_h * 0.24, rad * 1.07, rad * 1.02, n=24), piece="plinth moulding")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, drum_h * 0.24, drum_h * 0.84, rad * 1.00, rad * 1.00, n=24), piece="dome drum")
    m.add(MARBLE, *g.prism_n(0, 0, drum_h * 0.84, drum_h * 0.96, rad * 1.04, rad * 1.11, n=24), piece="drum cornice")
    m.add(sw.COPPER, *g.prism_n(0, 0, drum_h * 0.96, drum_h + 0.06, rad * 1.06, rad * 0.98, n=24), piece="drum collar")

    # 12 recessed teal arched windows framed by slender colonnettes & golden arch mouldings around drum
    n_win = 12
    for k in range(n_win):
        a = 2.0 * math.pi * k / n_win
        ca, sa = math.cos(a), math.sin(a)
        tx, ty = -sa, ca
        win_w = rad * 0.15
        m.add(GLASS_TEAL, *g.obox(((rad + 0.01) * ca, (rad + 0.01) * sa, drum_h * 0.52),
                                  (tx * win_w, ty * win_w, 0),
                                  (ca * 0.035, sa * 0.035, 0),
                                  (0, 0, drum_h * 0.23)), piece="drum windows")
        # Gold arch hood above each drum window
        m.add(sw.GOLD, *g.obox(((rad + 0.03) * ca, (rad + 0.03) * sa, drum_h * 0.76),
                               (tx * (win_w * 1.25), ty * (win_w * 1.25), 0),
                               (ca * 0.045, sa * 0.045, 0),
                               (0, 0, drum_h * 0.045)), piece="window hoods")
        # Engaged marble colonnette between adjacent drum windows
        ap = a + math.pi / n_win
        m.add(MARBLE, *g.cyl(((rad + 0.03) * math.cos(ap), (rad + 0.03) * math.sin(ap), drum_h * 0.24),
                             ((rad + 0.03) * math.cos(ap), (rad + 0.03) * math.sin(ap), drum_h * 0.84),
                             max(0.035, rad * 0.035), n=8), piece="drum colonnettes")

    # Carved lotus-petal collar ring hugging the base of the gilded onion dome
    n_pet = 16
    for k in range(n_pet):
        a = 2.0 * math.pi * k / n_pet
        m.add(sw.COPPER, *g.prism_n(rad * 0.96 * math.cos(a), rad * 0.96 * math.sin(a),
                                    drum_h, drum_h + dome_h * 0.16, rad * 0.18, rad * 0.05, n=6),
              piece="lotus petals")

    # Classic gilded bulbous onion dome with decorative copper belt & crescent-and-star finial
    g.add_dome(m, sw.GOLD, rad, dome_h, z0=drum_h, kind="onion", n=28, piece="onion dome")
    m.add(sw.COPPER, *g.torus((0.0, 0.0, drum_h + dome_h * 0.14), (0, 0, 1), rad * 1.03,
                              max(0.035, rad * 0.025), n1=28, n2=6), piece="dome belt")
    g.add_crescent_finial(m, sw.GOLD, 0.0, 0.0, drum_h + dome_h - 0.06, max(0.75, dome_h * 0.38), star=True, balls=3,
                          piece="crescent finial")


# --------------------------------------------------------------------------- 96. Planned: Minaret (minaret)
def _build_minaret(m: ds._Mesh, v: dict):
    h = float(v["height"])
    w = float(v["width"])
    balconies = int(round(v["balconies"]))
    r = w / 2.0
    sides = 8
    phase = math.pi / sides

    # Substantial stepped octagonal base with pointed-arch entry niche & moulded transition
    base_h = h * 0.19
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, base_h * 0.28, r * 1.44, r * 1.34, n=sides, phase=phase), piece="base plinth")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, base_h * 0.28, base_h, r * 1.26, r * 1.12, n=sides, phase=phase), piece="lower base")
    m.add(MARBLE, *g.prism_n(0, 0, base_h, base_h + h * 0.04, r * 1.18, r * 0.98, n=sides, phase=phase), piece="base collar")
    # Recessed teal pointed-arch blind panels around the base faces
    for k in range(sides):
        a = 2.0 * math.pi * k / sides
        ca, sa = math.cos(a), math.sin(a)
        m.add(GLASS_TEAL, *g.obox((r * 1.14 * ca, r * 1.14 * sa, base_h * 0.62),
                                  (-sa * r * 0.24, ca * r * 0.24, 0), (ca * 0.04, sa * 0.04, 0),
                                  (0, 0, base_h * 0.24)), piece="base panels")

    # Tapering eight-sided minaret shaft with engaged corner ribs & decorative gold banding rings
    z_sh0 = base_h + h * 0.04
    z_sh1 = h * 0.74
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_sh0, z_sh1, r * 0.96, r * 0.80, n=sides, phase=phase), piece="octagonal shaft")
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False) + phase
    for a in ang:
        ca, sa = math.cos(a), math.sin(a)
        m.add(MARBLE, *g.cyl((r * 0.97 * ca, r * 0.97 * sa, z_sh0),
                             (r * 0.81 * ca, r * 0.81 * sa, z_sh1), max(0.04, r * 0.055), n=6),
              piece="shaft ribs")

    # 1-3 multi-tier muqarnas-corbelled octagonal balconies with pierced railings
    for b in range(max(1, balconies)):
        frac = (b + 1) / (max(1, balconies) + 0.35)
        zb = z_sh0 + (z_sh1 - z_sh0) * frac
        rb = r * (0.96 - 0.16 * frac)
        br = rb * 1.62
        # 3-tier stepped corbel flare with hanging faceted muqarnas niches
        m.add(sw.GOLD, *g.prism_n(0, 0, zb - 0.66, zb - 0.56, rb * 1.06, rb * 1.06, n=sides, phase=phase),
              piece="shaft rings")
        m.add(MARBLE, *g.prism_n(0, 0, zb - 0.56, zb - 0.28, rb * 1.04, rb * 1.34, n=sides, phase=phase),
              piece="balcony brackets")
        m.add(MARBLE, *g.prism_n(0, 0, zb - 0.28, zb, rb * 1.34, br, n=sides, phase=phase), piece="balcony brackets")
        for k in range(sides * 2):
            ak = 2.0 * math.pi * k / (sides * 2)
            m.add(sw.LIME_WHITE, *g.prism_n(rb * 1.24 * math.cos(ak), rb * 1.24 * math.sin(ak),
                                            zb - 0.36, zb - 0.04, rb * 0.12, rb * 0.18, n=6), piece="muqarnas cells")
        m.add(sw.GOLD, *g.prism_n(0, 0, zb, zb + 0.16, br * 1.04, br * 1.04, n=sides, phase=phase), piece="balcony decks")
        bpts = [(br * 0.93 * math.cos(a), br * 0.93 * math.sin(a)) for a in ang]
        for i in range(sides):
            p0, p1 = bpts[i], bpts[(i + 1) % sides]
            g.add_balustrade(m, MARBLE, (*p0, zb + 0.16), (*p1, zb + 0.16), h=0.82, spacing=0.28,
                             post_r=0.055, piece="balcony railings")

    # Arched top gallery lantern with glowing teal core, ribbed onion dome & crescent finial
    lan_h = h * 0.095
    r_top = r * 0.80
    m.add(GLASS_TEAL, *g.prism_n(0, 0, z_sh1, z_sh1 + lan_h, r_top * 0.56, r_top * 0.56, n=sides, phase=phase),
          piece="lantern core")
    for a in ang:
        ca, sa = math.cos(a), math.sin(a)
        m.add(MARBLE, *g.cyl((r_top * 0.86 * ca, r_top * 0.86 * sa, z_sh1),
                             (r_top * 0.86 * ca, r_top * 0.86 * sa, z_sh1 + lan_h), 0.085, n=8),
              piece="lantern piers")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_sh1 + lan_h, z_sh1 + lan_h + 0.20, r_top * 1.14, r_top * 1.14,
                                    n=sides, phase=phase), piece="lantern cornice")
    z_d = z_sh1 + lan_h + 0.20
    dh = max(1.0, h - z_d)
    g.add_dome(m, sw.GOLD, r_top * 1.04, dh * 0.64, z0=z_d, kind="onion", n=20,
               ribs=8, rib_col=sw.COPPER, piece="onion dome")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_d + dh * 0.62, dh * 0.42, star=True, balls=2, piece="crescent finial")


# --------------------------------------------------------------------------- 97. Planned: Tiered mosque roof (roof_tiered)
def _build_roof_tiered(m: ds._Mesh, v: dict):
    w = float(v["width"])
    tiers = int(round(v["tiers"]))
    h = float(v["height"])

    # Traditional Nusantara/Malay stacked pyramidal meru mosque roof with framed clerestories & hip ribs
    n_t = max(2, tiers)
    tier_h = h / n_t
    z_cur = 0.0
    for t in range(n_t):
        sc = 1.0 - 0.26 * t
        tw = w * sc
        col_h = tier_h * (0.22 if t == 0 else 0.34)
        cw = tw * 0.78
        m.add(sw.TIMBER_LIGHT, *g.box(-cw / 2, -cw / 2, z_cur, cw / 2, cw / 2, z_cur + col_h), piece="clerestory walls")
        # Corner timber posts & framed dark louver windows around each clerestory wall
        for sx in (-cw / 2, cw / 2):
            for sy in (-cw / 2, cw / 2):
                m.add(sw.BELIAN, *g.box(sx - 0.09, sy - 0.09, z_cur, sx + 0.09, sy + 0.09, z_cur + col_h),
                      piece="clerestory posts")
        if t > 0:
            # Recessed dark louver window panels with vertical timber mullions on all 4 faces
            m.add(sw.BELIAN, *g.box(-cw / 2 - 0.03, -cw / 2 - 0.03, z_cur + col_h * 0.20,
                                    cw / 2 + 0.03, cw / 2 + 0.03, z_cur + col_h * 0.82), piece="vent louvres")
            n_m = max(3, int(round(cw / 0.85)))
            for i in range(1, n_m):
                off = -cw / 2 + cw * i / n_m
                for sgn in (-1, 1):
                    m.add(sw.GOLD, *g.box(off - 0.035, sgn * cw / 2 - 0.045, z_cur + col_h * 0.16,
                                          off + 0.035, sgn * cw / 2 + 0.045, z_cur + col_h * 0.86),
                          piece="clerestory mullions")
                    m.add(sw.GOLD, *g.box(sgn * cw / 2 - 0.045, off - 0.035, z_cur + col_h * 0.16,
                                          sgn * cw / 2 + 0.045, off + 0.035, z_cur + col_h * 0.86),
                          piece="clerestory mullions")
        # Steep pyramidal hip roof skirt for this tier + carved eave fascia trim
        z_roof0 = z_cur + col_h - 0.04
        roof_rise = tier_h * (0.85 if t < n_t - 1 else 1.05)
        # Carved golden eave fascia frame around all 4 edges of each roof tier
        ft = 0.07
        for sgn in (-1, 1):
            m.add(sw.GOLD, *g.box(-tw / 2, sgn * tw / 2 - ft, z_roof0 - 0.10,
                                  tw / 2, sgn * tw / 2 + ft, z_roof0 + 0.02), piece="eave fascia")
            m.add(sw.GOLD, *g.box(sgn * tw / 2 - ft, -tw / 2, z_roof0 - 0.10,
                                  sgn * tw / 2 + ft, tw / 2, z_roof0 + 0.02), piece="eave fascia")
        if t < n_t - 1:
            next_w = w * (1.0 - 0.26 * (t + 1)) * 0.74
            r_bot = np.array([
                [-tw / 2, -tw / 2, z_roof0], [tw / 2, -tw / 2, z_roof0],
                [tw / 2, tw / 2, z_roof0], [-tw / 2, tw / 2, z_roof0],
            ])
            r_top = np.array([
                [-next_w / 2, -next_w / 2, z_roof0 + roof_rise], [next_w / 2, -next_w / 2, z_roof0 + roof_rise],
                [next_w / 2, next_w / 2, z_roof0 + roof_rise], [-next_w / 2, next_w / 2, z_roof0 + roof_rise],
            ])
            m.add(sw.BELIAN, *g.loft([r_bot, r_top], closed=False), piece="lower roof tiers")
            # Raised copper hip ridge caps along all 4 sloped hip edges
            for sx in (-1, 1):
                for sy in (-1, 1):
                    m.add(sw.COPPER, *g.cyl((sx * tw / 2, sy * tw / 2, z_roof0 + 0.02),
                                            (sx * next_w / 2, sy * next_w / 2, z_roof0 + roof_rise + 0.02),
                                            0.065, 0.055, n=6), piece="hip ridges")
            z_cur = z_roof0 + roof_rise
        else:
            z_apex = g.add_hip_roof(m, sw.BELIAN, 0.0, 0.0, z_roof0, tw, tw, roof_rise, piece="crown roof tier")
            for sx in (-1, 1):
                for sy in (-1, 1):
                    m.add(sw.COPPER, *g.cyl((sx * tw / 2, sy * tw / 2, z_roof0 + 0.02),
                                            (0.0, 0.0, z_apex + 0.02), 0.06, 0.045, n=6), piece="hip ridges")
            z_cur = z_apex
        # Upturned golden sulur bayung corner horns at each tier's four eave corners
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * tw / 2, sy * tw / 2
                m.add(sw.GOLD, *g.cyl((cx, cy, z_roof0), (cx + sx * 0.34, cy + sy * 0.34, z_roof0 + 0.42),
                                      0.068, 0.022, n=6), piece="corner horns")

    # Stepped octagonal lotus mustaka base & gilded crescent finial crowning the top tier
    mr = max(0.24, w * 0.065)
    m.add(sw.COPPER, *g.prism_n(0, 0, z_cur - 0.08, z_cur + 0.20, mr * 1.25, mr * 0.95, n=8, phase=math.pi / 8),
          piece="mustaka plinth")
    m.add(sw.GOLD, *g.prism_n(0, 0, z_cur + 0.20, z_cur + 0.40, mr * 0.95, mr * 0.48, n=8, phase=math.pi / 8),
          piece="mustaka base")
    g.add_crescent_finial(m, sw.GOLD, 0.0, 0.0, z_cur + 0.36, max(0.85, h * 0.24), star=True, balls=3, piece="roof finial")


# --------------------------------------------------------------------------- 98. Planned: Crescent and star finial (finial_crescent)
def _build_finial_crescent(m: ds._Mesh, v: dict):
    h = float(v["height"])
    balls = int(round(v["balls"]))
    r_base = max(0.16, h * 0.18)

    # Substantial stepped octagonal pedestal & lotus collar (reads clearly on tile with alpha > 0.08!)
    m.add(sw.COPPER, *g.prism_n(0, 0, 0.0, h * 0.12, r_base * 1.38, r_base * 1.12, n=8, phase=math.pi / 8),
          piece="plinth base")
    m.add(sw.GOLD, *g.prism_n(0, 0, h * 0.12, h * 0.20, r_base * 1.15, r_base * 0.72, n=8, phase=math.pi / 8),
          piece="lotus collar")

    # Vertical turned spire mast with stacked gilded spheres/bulbs
    rod_top = h * 0.66
    m.add(sw.GOLD, *g.cyl((0, 0, h * 0.18), (0, 0, rod_top), r_base * 0.26, r_base * 0.13, n=12), piece="spire mast")
    for i in range(max(1, balls)):
        frac = (i + 0.5) / (max(1, balls) + 0.5)
        bz = h * 0.20 + (rod_top - h * 0.20) * frac
        br = r_base * (1.02 - 0.45 * frac)
        ts = np.linspace(-math.pi / 2, math.pi / 2, 10)
        prof = [(0.0, -br)] + [(br * math.cos(t), br * math.sin(t)) for t in ts] + [(0.0, br)]
        m.add(sw.GOLD, *g.lathe(prof, n=16, cz=bz), piece="spire bulbs")

    # Bold 3D crescent moon & 5-point star at apex
    cr = h * 0.20
    cz = rod_top + cr * 0.76
    cres = Point(0, cz).buffer(cr, resolution=18).difference(Point(0, cz + cr * 0.34).buffer(cr * 0.76, resolution=18))
    g.add_poly_y(m, sw.GOLD, cres, -cr * 0.20, cr * 0.20, piece="crescent moon")
    sr = cr * 0.44
    pts = [(sr * (1.0 if k % 2 == 0 else 0.42) * math.cos(math.pi / 2 + k * math.pi / 5),
            cz + cr * 0.28 + sr * (1.0 if k % 2 == 0 else 0.42) * math.sin(math.pi / 2 + k * math.pi / 5))
           for k in range(10)]
    g.add_poly_y(m, sw.GOLD, Polygon(pts), -cr * 0.14, cr * 0.14, piece="apex star")


DESIGNS = (
    ds.Design("ml_bumbung_panjang", KIND, "Bumbung panjang roof", "ground",
              "Very steep Sarawak bumbung panjang gable roof with flared eave skirts, pemeleh boards and finials.",
              (_P("width", "Length", 10.0, 5.0, 20.0, 0.5), _P("depth", "Span", 6.0, 3.5, 11.0, 0.5),
               _P("pitch", "Roof pitch", 52, 40, 64, 1, "°", 0), _P("overhang", "Gable overhang", 0.85, 0.3, 1.5, 0.05))),
    ds.Design("ml_stepped_roof_chain", KIND, "Stepped roof chain", "ground",
              "Linked chain of descending Malay house gable roofs joined by box gutters from rumah ibu to dapur.",
              (_P("width", "Width", 7.6, 4.5, 14.0, 0.4), _P("depth", "Total length", 11.0, 6.0, 20.0, 0.5),
               _P("sections", "Roof tiers", 3, 2, 4, 1, "", 0), _P("pitch", "Main pitch", 46, 32, 58, 1, "°", 0))),
    ds.Design("ml_pelamin_dais", KIND, "Wedding dais", "ground",
              "Malay pelamin ceremonial dais with carpeted step, ogee backdrop arch, velvet drapes and twin chairs.",
              (_P("width", "Width", 3.4, 2.0, 5.0, 0.2), _P("depth", "Depth", 2.0, 1.2, 3.0, 0.2),
               _P("platform_height", "Platform", 0.45, 0.2, 0.8, 0.05),
               _P("backdrop_height", "Backdrop", 2.6, 1.8, 3.5, 0.1))),
    ds.Design("ml_vent_frieze", KIND, "Eave vent frieze band", "facade",
              "Continuous wall-top frieze band of repeating pierced Malay floral-star ventilation tiles between rails.",
              (_P("width", "Length", 3.6, 1.0, 10.0, 0.2), _P("height", "Band height", 0.38, 0.18, 0.6, 0.02),
               _P("tiles", "Vent tiles", 6, 3, 14, 1, "", 0))),
    ds.Design("ml_pemeleh_boards", KIND, "Carved gable boards", "facade",
              "Pair of pitched carved pemeleh gable bargeboards with upturned lower scroll horns and apex finial.",
              (_P("width", "Gable span", 4.6, 2.0, 8.0, 0.2), _P("pitch", "Roof pitch", 48, 35, 62, 1, "°", 0),
               _P("board_depth", "Board width", 0.28, 0.15, 0.48, 0.02))),
    ds.Design("ml_bidai_blind", KIND, "Bamboo roll blind", "facade",
              "Hanging split-bamboo bidai sun blind with woven rattan cords and an adjustable rolled bottom cylinder.",
              (_P("width", "Width", 1.8, 0.8, 4.0, 0.1), _P("height", "Drop height", 2.0, 1.0, 3.0, 0.1),
               _P("roll_up", "Rolled up", 25, 0, 100, 5, "%", 0))),
    ds.Design("ml_jejala_balustrade", KIND, "Cut-out balustrade", "ground",
              "Serambi verandah jejala balustrade with capped posts, moulded rails and flat cut-out vase balusters.",
              (_P("length", "Length", 3.6, 1.5, 9.0, 0.3), _P("height", "Height", 0.92, 0.6, 1.2, 0.04),
               _P("bays", "Post bays", 2, 1, 5, 1, "", 0))),
    ds.Design("ml_titian_boardwalk", KIND, "Village boardwalk", "ground",
              "Water-village titian plank walkway on cross-braced belian piles with deck planks, handrail and spur.",
              (_P("width", "Walk width", 1.4, 0.8, 2.2, 0.1), _P("length", "Length", 6.0, 3.0, 14.0, 0.5),
               _P("pile_height", "Pile height", 1.4, 0.6, 2.6, 0.1), _P("bays", "Pile bays", 3, 2, 6, 1, "", 0))),
    ds.Design("ml_ribbed_gold_dome", KIND, "Ribbed gold onion dome", "ground",
              "Bulbous gilded onion dome divided by raised vertical ribs above a lotus-petal collar and drum.",
              (_P("diameter", "Diameter", 5.2, 2.0, 14.0, 0.4), _P("dome_height", "Dome height", 4.2, 1.8, 10.0, 0.2),
               _P("drum_height", "Drum height", 1.4, 0.6, 3.5, 0.2), _P("ribs", "Raised ribs", 16, 8, 24, 2, "", 0))),
    ds.Design("ml_drying_balcony", KIND, "Drying balcony", "facade",
              "Projecting timber jemuran drying balcony on wall struts with slatted deck, picket rail and clothes pole.",
              (_P("width", "Width", 2.0, 1.0, 3.4, 0.1), _P("depth", "Projection", 0.95, 0.5, 1.5, 0.05),
               _P("rail_height", "Railing", 0.78, 0.5, 1.0, 0.04))),
    ds.Design("ml_selambau_net", KIND, "Selambau lift net", "ground",
              "Riverbank selambau fishing platform with a counterweighted lifting boom, spreader arms and square net.",
              (_P("net_size", "Net width", 5.2, 3.0, 9.0, 0.4), _P("boom_length", "Boom length", 6.5, 4.0, 11.0, 0.5),
               _P("height", "Lift height", 3.6, 2.4, 5.5, 0.2))),
    ds.Design("ml_river_platform", KIND, "Mosque river deck", "ground",
              "Concrete mosque riverside deck carried on cylindrical piles with perimeter railings and water steps.",
              (_P("width", "Width", 12.0, 6.0, 24.0, 1.0), _P("depth", "Depth", 8.0, 5.0, 16.0, 1.0),
               _P("deck_height", "Deck height", 1.8, 0.7, 3.6, 0.2),
               _P("piles_x", "Pile columns", 4, 2, 6, 1, "", 0), _P("piles_y", "Pile rows", 3, 2, 5, 1, "", 0))),
    ds.Design("ml_mustaka_finial", KIND, "Mustaka roof crown", "ground",
              "Carved Malay mustaka finial crown with octagonal base, lotus petals, stacked bulbs and pointed spire.",
              (_P("height", "Height", 1.6, 0.6, 3.0, 0.1), _P("base_width", "Base width", 0.75, 0.3, 1.4, 0.05),
               _P("tiers", "Bulb tiers", 3, 1, 4, 1, "", 0))),
    ds.Design("ml_malay_pulpit", KIND, "Malay timber pulpit", "ground",
              "Compact carved belian pulpit with scrolled entry steps, arched speaker box and hipped timber canopy.",
              (_P("width", "Width", 1.2, 0.9, 1.6, 0.1), _P("steps", "Steps", 5, 3, 7, 1, "", 0),
               _P("height", "Total height", 3.6, 2.5, 5.0, 0.2))),
    ds.Design("dome_onion", KIND, "Onion dome", "ground",
              "Gilded bulbous mosque onion dome resting on a windowed circular drum and topped by a crescent finial.",
              (_P("diameter", "Diameter", 4.8, 1.8, 14.0, 0.2), _P("dome_height", "Dome height", 3.8, 1.4, 10.0, 0.2),
               _P("drum_height", "Drum height", 1.4, 0.5, 4.0, 0.1))),
    ds.Design("minaret", KIND, "Minaret", "ground",
              "Eight-sided mosque minaret with corbelled railed balconies, arched lantern gallery and gilded onion dome.",
              (_P("height", "Height", 14.0, 8.0, 32.0, 1.0), _P("width", "Shaft width", 2.6, 1.6, 4.8, 0.2),
               _P("balconies", "Balconies", 2, 1, 3, 1, "", 0))),
    ds.Design("roof_tiered", KIND, "Tiered mosque roof", "ground",
              "Traditional Malay stacked pyramidal mosque roof with vented clerestory gaps, corner horns and finial.",
              (_P("width", "Base width", 10.0, 5.0, 22.0, 0.5), _P("tiers", "Roof tiers", 3, 2, 4, 1, "", 0),
               _P("height", "Total rise", 6.5, 3.5, 13.0, 0.5))),
    ds.Design("finial_crescent", KIND, "Crescent spire", "ground",
              "Gilded mosque crescent-and-star spire finial rising from stacked bulbs on an octagonal lotus collar.",
              (_P("height", "Height", 1.8, 0.6, 4.5, 0.1), _P("balls", "Stacked bulbs", 3, 1, 4, 1, "", 0))),
)

BUILDERS = {
    "ml_bumbung_panjang": _build_bumbung_panjang,
    "ml_stepped_roof_chain": _build_stepped_roof_chain,
    "ml_pelamin_dais": _build_pelamin_dais,
    "ml_vent_frieze": _build_vent_frieze,
    "ml_pemeleh_boards": _build_pemeleh_boards,
    "ml_bidai_blind": _build_bidai_blind,
    "ml_jejala_balustrade": _build_jejala_balustrade,
    "ml_titian_boardwalk": _build_titian_boardwalk,
    "ml_ribbed_gold_dome": _build_ribbed_gold_dome,
    "ml_drying_balcony": _build_drying_balcony,
    "ml_selambau_net": _build_selambau_net,
    "ml_river_platform": _build_river_platform,
    "ml_mustaka_finial": _build_mustaka_finial,
    "ml_malay_pulpit": _build_malay_pulpit,
    "dome_onion": _build_dome_onion,
    "minaret": _build_minaret,
    "roof_tiered": _build_roof_tiered,
    "finial_crescent": _build_finial_crescent,
}

sw.register(
    DESIGNS,
    BUILDERS,
    on_ridge=("ml_mustaka_finial", "finial_crescent"),
    words=WORDS,
)
