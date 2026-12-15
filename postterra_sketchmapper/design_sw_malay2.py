"""Mosque & Malay pieces, part 2 (items 21-40 of the Mosque & Malay catalogue): painted interior dome lining,
prayer hall saf carpet, penambang river taxi, carved compound gateway (pintu gerbang), carved double door,
carved hanging eave board (fascia_carved / lebah bergantung), carved room divider with archway, covered link walkway
(selang), tempayan foot-washing water jar, hanging post pendant (tiang gantung), kampung roofed well (perigi),
kerawang fretwork panel (panel_kerawang), kekisi lattice screen, patterned board wall (susun sirih), pierced corner
spandrel (sesiku keluang), carved ridge crest (perabung), verandah with fretwork valance (verandah_valance),
window railing panel (jerejak), gable tip finial (tunjuk langit) and upturned roof-corner horn (sulur bayung)."""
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

CARPET_GREEN = (32, 108, 72)
CARPET_RED = (146, 36, 40)
STONEWARE = (96, 68, 44)
WATER_BLUE = (110, 168, 198)
MARBLE = (232, 228, 218)
TILE_BLUE = (44, 96, 136)

WORDS = {
    CARPET_GREEN: "prayer carpet",
    CARPET_RED: "carpet border",
    STONEWARE: "stoneware",
    WATER_BLUE: "water",
    MARBLE: "marble",
    TILE_BLUE: "blue tile",
}


def _cutout_baluster_poly(cx: float, z0: float, z1: float, bw: float) -> Polygon:
    """Flat symmetrical Malay vase/hourglass cut-out baluster profile in (x, z)."""
    h = z1 - z0
    pts_r = [
        (cx + bw * 0.44, z0),
        (cx + bw * 0.48, z0 + h * 0.16),
        (cx + bw * 0.22, z0 + h * 0.34),
        (cx + bw * 0.46, z0 + h * 0.50),
        (cx + bw * 0.22, z0 + h * 0.66),
        (cx + bw * 0.48, z0 + h * 0.84),
        (cx + bw * 0.44, z1),
    ]
    pts_l = [(2.0 * cx - x, z) for x, z in reversed(pts_r)]
    return Polygon(pts_r + pts_l)


# --------------------------------------------------------------------------- 21. Painted interior dome lining
def _build_painted_dome_lining(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    rise = float(v["rise"])
    ribs = int(round(v["ribs"]))
    drum_h = max(0.55, rise * 0.24)
    wall_t = max(0.18, rad * 0.06)

    # Lower cutaway half-drum ring (open on the -y front side so the painted dome interior is visible!)
    ang = np.linspace(-math.radians(20), math.pi + math.radians(20), 19)
    outer_pts = [(rad * math.cos(a), rad * math.sin(a)) for a in ang]
    inner_pts = [((rad - wall_t) * math.cos(a), (rad - wall_t) * math.sin(a)) for a in reversed(ang)]
    drum_poly = Polygon(outer_pts + inner_pts)
    g.add_poly_z(m, MARBLE, drum_poly, 0.0, drum_h, piece="drum ring")

    # Cutaway dome shell (thickened vaulted shell showing painted inner face)
    steps = 7
    rings = []
    for k in range(steps):
        t = k / (steps - 1)
        phi = t * math.pi * 0.48
        r_out = max(0.12, rad * math.cos(phi))
        r_in = max(0.05, (rad - wall_t) * math.cos(phi))
        z_out = drum_h + rise * math.sin(phi)
        z_in = drum_h + max(0.0, (rise - wall_t * 0.8) * math.sin(phi))
        o_arc = [[r_out * math.cos(a), r_out * math.sin(a), z_out] for a in ang]
        i_arc = [[r_in * math.cos(a), r_in * math.sin(a), z_in] for a in reversed(ang)]
        rings.append(np.array(o_arc + i_arc, float))
    m.add(TILE_BLUE, *g.loft(rings, closed=False), piece="dome shell")

    # Raised painted golden radiating ribs along the inner vault
    n_ribs = max(6, ribs)
    for k in range(n_ribs):
        a = -math.radians(15) + (math.pi + math.radians(30)) * k / max(1, n_ribs - 1)
        pts = []
        for s in range(7):
            phi = (s / 6.0) * math.pi * 0.46
            rr = (rad - wall_t * 1.05) * math.cos(phi)
            zz = drum_h + (rise - wall_t * 0.85) * math.sin(phi)
            pts.append([rr * math.cos(a), rr * math.sin(a), zz])
        m.add(sw.GOLD, *g.pipe(pts, max(0.035, rad * 0.018), n=6), piece="radiating ribs")

    # Central sculpted rosette medallion at apex
    ros_r = max(0.45, rad * 0.24)
    m.add(sw.GOLD, *g.prism_n(0.0, 0.0, drum_h + rise - wall_t - 0.14, drum_h + rise + 0.06, ros_r, ros_r * 0.72, n=12),
          piece="apex medallion")
    m.add(sw.GLAZED_GREEN, *g.prism_n(0.0, 0.0, drum_h + rise - wall_t - 0.18, drum_h + rise - wall_t - 0.10, ros_r * 0.55, ros_r * 0.45, n=8),
          piece="rosette core")


# --------------------------------------------------------------------------- 22. Prayer hall carpet (saf pattern)
def _build_prayer_carpet(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    rows = int(round(v["rows"]))
    bays = int(round(v["bays"]))
    thick = 0.045

    # Outer crimson-bordered carpet base slab
    m.add(CARPET_RED, *g.box(-w / 2, -d / 2, 0.0, w / 2, d / 2, thick * 0.65), piece="carpet border")
    pad = min(0.18, w * 0.05, d * 0.05)
    m.add(CARPET_GREEN, *g.box(-w / 2 + pad, -d / 2 + pad, thick * 0.60, w / 2 - pad, d / 2 - pad, thick), piece="carpet field")

    # Repeating rows (saf) of arched prayer niche outlines in woven gold
    iw, id_ = w - 2.0 * pad, d - 2.0 * pad
    bw = iw / max(1, bays)
    rd = id_ / max(1, rows)
    line_t = max(0.025, min(bw, rd) * 0.055)
    for r in range(max(1, rows)):
        y0 = -d / 2 + pad + r * rd
        y1 = y0 + rd
        # Row divider line parallel to qibla
        m.add(sw.GOLD, *g.box(-w / 2 + pad, y1 - line_t, thick * 0.92, w / 2 - pad, y1, thick + 0.012), piece="saf lines")
        for b in range(max(1, bays)):
            cx = -w / 2 + pad + (b + 0.5) * bw
            # Pointed prayer niche outline inside each bay
            nw = bw * 0.80
            nd = rd * 0.78
            outer = g.arch_poly(nw, nd, "pointed")
            inner = g.arch_poly(nw * 0.82, nd * 0.84, "pointed")
            ring = affinity.translate(outer.difference(affinity.translate(inner, 0.0, nd * 0.08)), cx, y0 + rd * 0.10)
            g.add_poly_z(m, sw.GOLD, ring, thick * 0.92, thick + 0.012, piece="prayer niches")
            # Small hanging lamp motif in niche centre
            m.add(CARPET_RED, *g.prism_n(cx, y0 + rd * 0.54, thick * 0.92, thick + 0.014,
                                         min(nw, nd) * 0.10, min(nw, nd) * 0.06, n=6), piece="niche motifs")


# --------------------------------------------------------------------------- 23. Penambang river taxi (perahu tambang)
def _build_perahu_tambang(m: ds._Mesh, v: dict):
    length = float(v["length"])
    beam = float(v["beam"])
    canopy_h = float(v["canopy_height"])
    posts = int(round(v["posts"]))

    # Lofted curved wooden hull with upswept pointed bow (-x) and stern (+x)
    n_st = 11
    xs = np.linspace(-length / 2.0, length / 2.0, n_st)
    hull_rings = []
    for x in xs:
        u = abs(x) / (length / 2.0)  # 0 at midship, 1 at bow/stern
        w_sec = max(0.04, (beam / 2.0) * (1.0 - u ** 1.85))
        sheer = 0.34 * (u ** 2.2)
        keel_z = 0.02 + 0.28 * (u ** 2.4)
        gun_z = 0.44 + sheer
        # U-shaped closed cross-section (bottom, chines, gunwales, inner gunwales, bilge)
        t = 0.055
        pts = [
            [x, 0.0, keel_z],
            [x, w_sec * 0.76, keel_z + (gun_z - keel_z) * 0.32],
            [x, w_sec, gun_z],
            [x, max(0.01, w_sec - t), gun_z],
            [x, max(0.005, w_sec * 0.65 - t), keel_z + 0.09],
            [x, 0.0, keel_z + 0.07],
            [x, -max(0.005, w_sec * 0.65 - t), keel_z + 0.09],
            [x, -max(0.01, w_sec - t), gun_z],
            [x, -w_sec, gun_z],
            [x, -w_sec * 0.76, keel_z + (gun_z - keel_z) * 0.32],
        ]
        hull_rings.append(np.array(pts, float))
    m.add(sw.BELIAN, *g.loft(hull_rings, closed=False), piece="hull")

    # Floorboards and thwart passenger benches
    deck_l = length * 0.64
    m.add(sw.TIMBER_LIGHT, *g.box(-deck_l / 2, -beam * 0.30, 0.10, deck_l / 2, beam * 0.30, 0.14), piece="floorboards")
    n_benches = max(3, posts)
    for i in range(n_benches):
        bx = -deck_l * 0.44 + deck_l * 0.88 * i / max(1, n_benches - 1)
        u = abs(bx) / (length / 2.0)
        bw = (beam / 2.0) * (1.0 - u ** 1.85) * 0.90
        m.add(sw.TIMBER_LIGHT, *g.box(bx - 0.14, -bw, 0.34, bx + 0.14, bw, 0.39), piece="thwart benches")

    # Canopy posts along gunwales
    can_l = length * 0.58
    z_can = 0.44 + canopy_h
    n_pairs = max(2, posts // 2)
    for i in range(n_pairs):
        px = -can_l / 2 + can_l * i / max(1, n_pairs - 1)
        u = abs(px) / (length / 2.0)
        py = (beam / 2.0) * (1.0 - u ** 1.85) * 0.92
        for sy in (-py, py):
            m.add(sw.BAMBOO, *g.cyl((px, sy, 0.42), (px, sy, z_can), 0.032, n=6), piece="canopy posts")

    # Curved barrel roof canopy (lofted arch along x) with exposed bamboo ribs & scalloped gold fringe
    n_arc = 11
    ang = np.linspace(-math.pi * 0.38, math.pi * 0.38, n_arc)
    can_w = beam * 0.56
    arch_r = can_w / math.sin(math.pi * 0.38)
    z_c = z_can - arch_r * math.cos(math.pi * 0.38)
    can_rings = []
    for cx in (-can_l / 2 - 0.18, 0.0, can_l / 2 + 0.18):
        top = [[cx, arch_r * math.sin(a), z_c + arch_r * math.cos(a) + 0.05] for a in ang]
        bot = [[cx, (arch_r - 0.05) * math.sin(a), z_c + (arch_r - 0.05) * math.cos(a)] for a in reversed(ang)]
        can_rings.append(np.array(top + bot, float))
    m.add(sw.GLAZED_GREEN, *g.loft(can_rings, closed=False), piece="barrel canopy")

    # Arched bamboo roof ribs underneath canopy & painted red sheer-strake trim along hull gunwales
    for i in range(n_pairs):
        px = -can_l / 2 + can_l * i / max(1, n_pairs - 1)
        rib_pts = [[px, (arch_r - 0.06) * math.sin(a), z_c + (arch_r - 0.06) * math.cos(a)] for a in ang]
        m.add(sw.BAMBOO, *g.pipe(rib_pts, 0.022, n=6), piece="canopy ribs")
    for sy_s in (-1, 1):
        sheer_pts = []
        for x in xs:
            u = abs(x) / (length / 2.0)
            w_sec = max(0.04, (beam / 2.0) * (1.0 - u ** 1.85))
            gun_z = 0.44 + 0.34 * (u ** 2.2)
            sheer_pts.append([x, sy_s * (w_sec + 0.012), gun_z - 0.04])
        m.add(sw.LACQUER_RED, *g.pipe(sheer_pts, 0.026, n=6), piece="gunwale stripe")

    # Scalloped gold valance trim along canopy eaves, sculpted bow/stern finials & wooden paddle
    n_sc = max(8, min(20, int(round(can_l / 0.28))))
    sc_step = (can_l + 0.36) / n_sc
    for sy in (-can_w, can_w):
        m.add(sw.GOLD, *g.box(-can_l / 2 - 0.18, sy - 0.025, z_can - 0.06, can_l / 2 + 0.18, sy + 0.025, z_can + 0.02),
              piece="canopy trim")
        for i in range(n_sc):
            cx = -can_l / 2 - 0.18 + (i + 0.5) * sc_step
            drop = Polygon([(cx - sc_step * 0.42, z_can - 0.05), (cx + sc_step * 0.42, z_can - 0.05),
                            (cx, z_can - 0.16)])
            g.add_poly_y(m, sw.GOLD, drop, sy - 0.018, sy + 0.018, piece="canopy trim")
    for sx in (-length / 2 + 0.08, length / 2 - 0.08):
        m.add(sw.LACQUER_RED, *g.cyl((sx, 0, 0.72), (sx, 0, 1.06), 0.048, 0.020, n=8), piece="stem posts")
        m.add(sw.GOLD, *g.prism_n(sx, 0, 1.02, 1.18, 0.052, 0.014, n=8), piece="prow finials")
    # Wooden steering paddle resting across stern gunwale
    m.add(sw.TIMBER_LIGHT, *g.cyl((length * 0.22, -beam * 0.18, 0.42), (length * 0.50, -beam * 0.46, 0.26), 0.022, n=6),
          piece="steering oar")
    m.add(sw.TIMBER_LIGHT, *g.obox((length * 0.48, -beam * 0.44, 0.27), (0.16, -0.14, -0.05),
                                   (0.03, 0.04, 0.07), (0.01, -0.01, 0.012)), piece="steering oar")


# --------------------------------------------------------------------------- 24. Carved compound gateway (pintu gerbang)
def _build_pintu_gerbang(m: ds._Mesh, v: dict):
    span = float(v["width"])
    post_h = float(v["height"])
    roof_h = float(v["roof_height"])
    pw = 0.24

    # Twin carved belian posts on stone bases
    for sx in (-span / 2 - pw / 2, span / 2 + pw / 2):
        m.add(sw.GRANITE, *g.box(sx - pw * 0.72, -pw * 0.72, 0.0, sx + pw * 0.72, pw * 0.72, 0.32), piece="post bases")
        m.add(sw.BELIAN, *g.box(sx - pw / 2, -pw / 2, 0.32, sx + pw / 2, pw / 2, post_h), piece="gate posts")
        # Angled knee braces supporting tie beam
        sgn = -1.0 if sx < 0 else 1.0
        m.add(sw.TIMBER_LIGHT, *g.cyl((sx - sgn * 0.08, 0.0, post_h - 0.72), (sx - sgn * 0.56, 0.0, post_h - 0.16), 0.05, n=6),
              piece="braces")

    # Tie beam & pierced carved head transom panel
    m.add(sw.BELIAN, *g.box(-span / 2 - pw - 0.25, -pw * 0.55, post_h - 0.22, span / 2 + pw + 0.25, pw * 0.55, post_h), piece="tie beam")
    g.add_lattice(m, sw.GOLD, -span / 2, span / 2, post_h - 0.68, post_h - 0.22, -0.04, 0.04, nx=5, nz=2, bar=0.03,
                  style="diamond", piece="head fretwork")

    # Half-open carved double gate leaves
    leaf_w = span * 0.46
    leaf_h = post_h * 0.62
    for sx in (-1, 1):
        hx = sx * (span / 2.0 - 0.02)
        ang = sx * math.radians(24)
        ux, uy = -sx * math.cos(ang), math.sin(abs(ang))
        cx = hx + ux * leaf_w * 0.5
        cy = uy * leaf_w * 0.5
        m.add(sw.TIMBER_LIGHT, *g.obox((cx, cy, 0.10 + leaf_h * 0.5),
                                       (ux * leaf_w * 0.48, uy * leaf_w * 0.48, 0),
                                       (-uy * 0.035, ux * 0.035, 0),
                                       (0, 0, leaf_h * 0.48)), piece="gate leaves")

    # Steep Malay gable roof over gateway with pemeleh bargeboards & ridge finial
    roof_d = max(1.3, span * 0.55)
    pitch = math.degrees(math.atan2(roof_h, roof_d / 2.0 + 0.35))
    z_top = g.add_gable_roof(m, sw.BELIAN, 0.0, 0.0, post_h - 0.04, span + 2 * pw + 0.6, roof_d, pitch,
                             thick=0.10, overhang=0.32, ridge_along_x=True, piece="gateway roof")
    # Carved golden ridge crest & finials
    half_r = (span + 2 * pw + 1.1) / 2.0
    m.add(sw.GOLD, *g.box(-half_r, -0.05, z_top - 0.04, half_r, 0.05, z_top + 0.16), piece="ridge crest")
    for sx in (-half_r + 0.1, 0.0, half_r - 0.1):
        m.add(sw.GOLD, *g.cyl((sx, 0, z_top + 0.12), (sx, 0, z_top + 0.55), 0.055, 0.015, n=8), piece="finials")


# --------------------------------------------------------------------------- 25. Carved double door with transom and sill
def _build_carved_double_door(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    fr = min(0.11, w * 0.08, h * 0.05)
    trans_h = min(0.45, h * 0.19)
    door_h = h - trans_h - fr

    # Heavy belian outer architrave frame & threshold sill
    m.add(sw.BELIAN, *g.box(-w / 2 - fr, -0.06, 0.0, w / 2 + fr, d, 0.08), piece="threshold sill")
    m.add(sw.BELIAN, *g.box(-w / 2 - fr, -0.06, 0.08, -w / 2 + 0.05, d, h + fr), piece="door frame")
    m.add(sw.BELIAN, *g.box(w / 2 - 0.05, -0.06, 0.08, w / 2 + fr, d, h + fr), piece="door frame")
    m.add(sw.BELIAN, *g.box(-w / 2 - fr, -0.06, h - 0.02, w / 2 + fr, d, h + fr), piece="door frame")
    m.add(sw.BELIAN, *g.box(-w / 2 + 0.04, -0.02, door_h, w / 2 - 0.04, d, door_h + 0.08), piece="transom rail")

    # Carved kepala pintu transom panel above doors
    g.add_lattice(m, sw.GOLD, -w / 2 + 0.06, w / 2 - 0.06, door_h + 0.08, h - 0.02, 0.04, 0.10, nx=5, nz=2, bar=0.025,
                  style="star", piece="carved transom")

    # Twin carved timber leaves with raised lower panels & upper pierced grilles
    y_leaf = max(0.05, d * 0.45)
    lw = (w - 0.12) / 2.0
    for sgn in (-1, 1):
        x0 = 0.01 if sgn > 0 else -lw - 0.01
        x1 = lw + 0.01 if sgn > 0 else -0.01
        m.add(sw.TIMBER_LIGHT, *g.box(x0, y_leaf, 0.08, x1, y_leaf + 0.05, door_h), piece="door leaves")
        # Raised lower carved panel
        m.add(sw.BELIAN, *g.box(x0 + 0.07, y_leaf - 0.018, 0.18, x1 - 0.07, y_leaf + 0.055, door_h * 0.52), piece="raised panels")
        # Upper pierced diamond panel
        g.add_lattice(m, sw.GOLD, x0 + 0.07, x1 - 0.07, door_h * 0.58, door_h - 0.10, y_leaf - 0.02, y_leaf + 0.055,
                      nx=2, nz=3, bar=0.022, style="diamond", piece="upper grilles")
        # Brass pull ring near meeting stile
        hx = sgn * 0.08
        m.add(sw.GOLD, *g.torus((hx, y_leaf - 0.03, door_h * 0.48), (0, 1, 0), 0.045, 0.010, n1=12, n2=6), piece="door handles")


# --------------------------------------------------------------------------- 26. Carved hanging eave board (fascia_carved)
def _build_fascia_carved(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    drops_m = float(v["drops_per_m"])
    thick = 0.045

    # Upper solid fascia board & moulded top bead (all y <= 0)
    band_h = h * 0.44
    drop_h = h - band_h
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, drop_h, w / 2, 0.0, h), piece="fascia board")
    m.add(sw.GOLD, *g.box(-w / 2, -thick - 0.025, h - 0.05, w / 2, 0.0, h + 0.01), piece="top moulding")

    # Repeating scalloped 'lebah bergantung' (hanging bee) pointed drops along lower edge
    n = max(3, min(36, int(round(w * drops_m))))
    dw = w / n
    for i in range(n):
        cx = -w / 2 + (i + 0.5) * dw
        hw = dw * 0.47
        poly = Polygon([
            (cx - hw, drop_h), (cx + hw, drop_h),
            (cx + hw * 0.88, drop_h * 0.58),
            (cx + hw * 0.42, drop_h * 0.34),
            (cx + hw * 0.58, drop_h * 0.18),
            (cx, 0.0),
            (cx - hw * 0.58, drop_h * 0.18),
            (cx - hw * 0.42, drop_h * 0.34),
            (cx - hw * 0.88, drop_h * 0.58),
        ])
        g.add_poly_y(m, sw.TIMBER_LIGHT, poly, -thick, 0.0, piece="carved drops")
        # Small pierced accent boss on each drop
        m.add(sw.GOLD, *g.prism_n(cx, -thick * 0.72, drop_h * 0.48, drop_h * 0.76, min(hw * 0.24, thick * 0.55),
                                  min(hw * 0.24, thick * 0.55), n=6), piece="drop bosses")


# --------------------------------------------------------------------------- 27. Carved room divider with archway
def _build_room_divider(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    open_w = min(float(v["opening"]), w * 0.62)
    frieze_h = min(0.55, h * 0.20)
    thick = 0.12
    arch_h = h - frieze_h - 0.12

    # Base plinth skirt on both sides of doorway
    side_w = (w - open_w) / 2.0
    for sx0, sx1 in ((-w / 2, -open_w / 2), (open_w / 2, w / 2)):
        m.add(sw.BELIAN, *g.box(sx0, -thick * 0.7, 0.0, sx1, thick * 0.7, 0.14), piece="base skirt")
        # Lower solid timber wainscot dado
        m.add(sw.TIMBER_LIGHT, *g.box(sx0, -thick * 0.5, 0.14, sx1, thick * 0.5, h * 0.38), piece="wainscot")
        # Upper pierced lattice panel
        g.add_lattice(m, sw.BELIAN, sx0 + 0.06, sx1 - 0.06, h * 0.38, arch_h, -0.035, 0.035,
                      nx=max(2, int(round(side_w * 2.5))), nz=3, bar=0.025, style="diamond", piece="side lattices")

    # Central pointed-arch spandrel frame
    arch_box = sbox(-open_w / 2 - 0.10, 0.0, open_w / 2 + 0.10, arch_h + 0.12)
    hole = g.arch_poly(open_w, arch_h, "ogee")
    g.add_poly_y(m, sw.BELIAN, arch_box.difference(hole), -thick * 0.55, thick * 0.55, piece="archway frame")

    # Full-width top frieze beam & pierced carved ventilation band
    m.add(sw.BELIAN, *g.box(-w / 2, -thick * 0.6, arch_h + 0.08, w / 2, thick * 0.6, arch_h + 0.16), piece="frieze rails")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick * 0.65, h - 0.08, w / 2, thick * 0.65, h), piece="frieze rails")
    g.add_lattice(m, sw.GOLD, -w / 2 + 0.06, w / 2 - 0.06, arch_h + 0.16, h - 0.08, -0.03, 0.03,
                  nx=max(4, int(round(w * 2.0))), nz=1, bar=0.024, style="star", piece="top frieze")


# --------------------------------------------------------------------------- 28. Covered link walkway (selang)
def _build_selang_walkway(m: ds._Mesh, v: dict):
    w = float(v["width"])
    length = float(v["length"])
    stilt_h = float(v["stilt_height"])
    eave_h = stilt_h + 2.35

    # Pairs of stilt posts on stone pads along length
    n_bays = max(2, min(6, int(round(length / 1.8))))
    xs = np.linspace(-length / 2 + 0.18, length / 2 - 0.18, n_bays + 1)
    for x in xs:
        for sy in (-w / 2 + 0.10, w / 2 - 0.10):
            m.add(sw.GRANITE, *g.box(x - 0.16, sy - 0.16, 0.0, x + 0.16, sy + 0.16, 0.18), piece="stone pads")
            m.add(sw.BELIAN, *g.box(x - 0.07, sy - 0.07, 0.18, x + 0.07, sy + 0.07, eave_h), piece="stilt posts")
        # Cross-bearer under deck
        m.add(sw.BELIAN, *g.box(x - 0.06, -w / 2, stilt_h - 0.16, x + 0.06, w / 2, stilt_h), piece="floor beams")

    # Longitudinal bearers & spaced slatted deck planks
    for sy in (-w / 2 + 0.10, w / 2 - 0.10):
        m.add(sw.BELIAN, *g.box(-length / 2, sy - 0.06, stilt_h - 0.14, length / 2, sy + 0.06, stilt_h), piece="stringers")
        m.add(sw.BELIAN, *g.box(-length / 2, sy - 0.06, eave_h - 0.14, length / 2, sy + 0.06, eave_h), piece="eave beams")
    n_planks = max(6, min(28, int(round(length / 0.22))))
    pw = length / n_planks
    for i in range(n_planks):
        px0 = -length / 2 + i * pw + 0.015
        px1 = -length / 2 + (i + 1) * pw - 0.015
        m.add(sw.TIMBER_LIGHT, *g.box(px0, -w / 2, stilt_h, px1, w / 2, stilt_h + 0.05), piece="deck planks")

    # Side timber balustrades along both edges
    for sy in (-w / 2 + 0.09, w / 2 - 0.09):
        g.add_balustrade(m, sw.TIMBER_LIGHT, (-length / 2 + 0.18, sy, stilt_h + 0.05),
                         (length / 2 - 0.18, sy, stilt_h + 0.05), h=0.88, spacing=0.26,
                         post_r=0.035, piece="railings")

    # Entry steps at each end
    for sx0, sx1 in ((-length / 2 - 0.40, -length / 2), (length / 2, length / 2 + 0.40)):
        m.add(sw.TIMBER_LIGHT, *g.box(sx0, -w * 0.38, max(0.0, stilt_h - 0.35), sx1, w * 0.38, stilt_h - 0.12), piece="end steps")

    # Gable roof over link walkway
    g.add_gable_roof(m, sw.ATAP, 0.0, 0.0, eave_h - 0.04, length, w, 32.0, thick=0.09, overhang=0.35,
                     ridge_along_x=True, piece="walkway roof")


# --------------------------------------------------------------------------- 29. Foot-washing water jar (tempayan)
def _build_tempayan_jar(m: ds._Mesh, v: dict):
    h = float(v["height"])
    rad = float(v["diameter"]) / 2.0
    plinth_h = float(v["plinth_height"])

    # Low stone/concrete plinth block at stair foot
    pw = rad * 1.45
    m.add(sw.GRANITE, *g.box(-pw, -pw, 0.0, pw, pw, plinth_h), piece="stone plinth")

    # Turned glazed stoneware tempayan jar with wide shoulder, narrow neck & rolled lip
    prof = [
        (0.0, 0.0),
        (rad * 0.56, 0.0),
        (rad * 0.72, h * 0.18),
        (rad * 0.96, h * 0.48),
        (rad * 1.00, h * 0.66),
        (rad * 0.84, h * 0.80),
        (rad * 0.52, h * 0.90),
        (rad * 0.62, h * 0.97),
        (rad * 0.56, h),
        (rad * 0.44, h),
        (rad * 0.42, h * 0.86),
        (0.0, h * 0.86),
    ]
    m.add(STONEWARE, *g.lathe(prof, n=20, cz=plinth_h), piece="stoneware jar")

    # Raised decorative shoulder relief rings & water surface inside mouth
    m.add(sw.GOLD, *g.torus((0, 0, plinth_h + h * 0.68), (0, 0, 1), rad * 0.97, max(0.012, rad * 0.05), n1=20, n2=6), piece="relief band")
    m.add(sw.GOLD, *g.torus((0, 0, plinth_h + h * 0.80), (0, 0, 1), rad * 0.82, max(0.010, rad * 0.04), n1=20, n2=6), piece="relief band")
    m.add(WATER_BLUE, *g.prism_n(0, 0, plinth_h + h * 0.85, plinth_h + h * 0.90, rad * 0.41, rad * 0.41, n=16), piece="water")

    # Coconut-shell / wooden water dipper resting across lip
    m.add(sw.BAMBOO, *g.cyl((-rad * 0.25, -rad * 0.10, plinth_h + h + 0.03),
                            (rad * 0.95, rad * 0.30, plinth_h + h + 0.08), 0.016, n=6), piece="dipper handle")
    m.add(sw.BELIAN, *g.prism_n(-rad * 0.22, -rad * 0.08, plinth_h + h - 0.05, plinth_h + h + 0.05,
                                rad * 0.20, rad * 0.26, n=10), piece="dipper cup")


# --------------------------------------------------------------------------- 30. Hanging post pendant (tiang gantung)
def _build_tiang_gantung(m: ds._Mesh, v: dict):
    drop_h = float(v["drop_height"])
    shaft = float(v["shaft_size"])
    count = int(round(v["count"]))
    span = max(0.70, count * max(0.45, shaft * 3.8))
    z_beam = drop_h + 0.24

    # Carrying eave tie-beam supported on end framing brackets (so piece sits cleanly on z=0)
    m.add(sw.BELIAN, *g.box(-span / 2, -shaft * 0.75, z_beam, span / 2, shaft * 0.75, z_beam + 0.18), piece="eave beam")
    for sx in (-span / 2 + 0.08, span / 2 - 0.08):
        m.add(sw.BELIAN, *g.box(sx - 0.06, -0.06, 0.0, sx + 0.06, 0.06, z_beam), piece="support posts")
        m.add(sw.GRANITE, *g.box(sx - 0.12, -0.12, 0.0, sx + 0.12, 0.12, 0.08), piece="post pads")

    # Hanging carved square shafts ending in turned lotus/onion drop finials
    xs = [0.0] if count == 1 else np.linspace(-span * 0.32, span * 0.32, count)
    for px in xs:
        m.add(sw.TIMBER_LIGHT, *g.box(px - shaft / 2, -shaft / 2, z_beam - drop_h * 0.55,
                                      px + shaft / 2, shaft / 2, z_beam), piece="pendant shafts")
        # Turned lotus/onion pendant drop at bottom of each shaft
        br = shaft * 0.85
        dh = drop_h * 0.45
        z0 = z_beam - drop_h
        prof = [
            (0.0, 0.0), (br * 0.20, dh * 0.12), (br * 0.92, dh * 0.42),
            (br * 0.98, dh * 0.60), (br * 0.48, dh * 0.82), (br * 0.72, dh * 0.94),
            (br * 0.55, dh), (0.0, dh),
        ]
        m.add(sw.GOLD, *g.lathe(prof, n=14, cx=px, cy=0.0, cz=z0), piece="turned drops")


# --------------------------------------------------------------------------- 31. Kampung well with roof (perigi)
def _build_kampung_well(m: ds._Mesh, v: dict):
    diam = float(v["diameter"])
    kerb_h = float(v["kerb_height"])
    roof_h = float(v["roof_height"])
    rad = diam / 2.0

    # Stone paving apron & circular concrete/brick well kerb ring
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, 0.10, rad + 0.45, rad + 0.45, n=16), piece="paving apron")
    ring = Point(0, 0).buffer(rad, resolution=16).difference(Point(0, 0).buffer(max(0.18, rad - 0.16), resolution=16))
    g.add_poly_z(m, sw.TERRACOTTA, ring, 0.10, kerb_h, piece="well kerb")
    lip = Point(0, 0).buffer(rad + 0.06, resolution=16).difference(Point(0, 0).buffer(max(0.18, rad - 0.16), resolution=16))
    g.add_poly_z(m, MARBLE, lip, kerb_h, kerb_h + 0.08, piece="kerb coping")
    m.add(WATER_BLUE, *g.prism_n(0, 0, 0.10, kerb_h * 0.62, max(0.16, rad - 0.17), max(0.16, rad - 0.17), n=16), piece="water")

    # Twin timber roof posts, windlass roller, crank & hanging bucket
    eave_z = kerb_h + 1.35
    px = rad + 0.12
    for sx in (-px, px):
        m.add(sw.BELIAN, *g.box(sx - 0.06, -0.06, 0.10, sx + 0.06, 0.06, eave_z), piece="roof posts")
    z_roll = kerb_h + 0.85
    m.add(sw.TIMBER_LIGHT, *g.cyl((-px, 0.0, z_roll), (px, 0.0, z_roll), 0.075, n=10), piece="windlass roller")
    m.add(sw.CAST_IRON, *g.cyl((px, 0.0, z_roll), (px + 0.24, 0.0, z_roll), 0.02, n=6), piece="crank")
    m.add(sw.CAST_IRON, *g.cyl((px + 0.24, 0.0, z_roll), (px + 0.24, 0.0, z_roll + 0.22), 0.02, n=6), piece="crank")
    m.add(sw.RATTAN, *g.cyl((0.0, 0.0, z_roll), (0.0, 0.0, kerb_h + 0.30), 0.015, n=6), piece="rope")
    m.add(sw.BELIAN, *g.prism_n(0.0, 0.0, kerb_h + 0.04, kerb_h + 0.32, 0.12, 0.16, n=10), piece="bucket")

    # Small steep gable atap roof sheltering the well
    pitch = math.degrees(math.atan2(roof_h, rad + 0.55))
    g.add_gable_roof(m, sw.ATAP, 0.0, 0.0, eave_z - 0.04, diam + 0.6, diam + 0.4, pitch,
                     thick=0.09, overhang=0.35, ridge_along_x=True, piece="well roof")


# --------------------------------------------------------------------------- 32. Kerawang fretwork panel (panel_kerawang)
def _build_panel_kerawang(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    thick = 0.065
    fr = min(0.075, w * 0.09, h * 0.14)

    # Stepped outer moulded belian timber frame & inner golden bead fillet (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, fr), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, h - fr, w / 2, 0.0, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, fr, -w / 2 + fr, 0.0, h - fr), piece="frame")
    m.add(sw.BELIAN, *g.box(w / 2 - fr, -thick, fr, w / 2, 0.0, h - fr), piece="frame")
    # Inner recessed bead border
    bf = fr * 0.28
    inner_ring = sbox(-w / 2 + fr, fr, w / 2 - fr, h - fr).difference(
        sbox(-w / 2 + fr + bf, fr + bf, w / 2 - fr - bf, h - fr - bf))
    g.add_poly_y(m, sw.GOLD, inner_ring, -thick * 0.90, -thick * 0.22, piece="inner bead")

    # Pierced diamond & star kerawang lattice inside frame
    iw, ih = w - 2 * (fr + bf), h - 2 * (fr + bf)
    nx = max(2, min(8, int(round(iw / 0.22))))
    nz = max(1, min(4, int(round(ih / 0.22))))
    g.add_lattice(m, sw.TIMBER_LIGHT, -w / 2 + fr + bf, w / 2 - fr - bf, fr + bf, h - fr - bf,
                  -thick * 0.80, -thick * 0.20, nx=nx, nz=nz, bar=0.022, style="star", piece="fretwork")

    # Layered carved floral lotus medallion & flanking awan larat corner scroll rings (y <= 0)
    mr = min(iw * 0.26, ih * 0.42)
    pts_out = [(mr * (1.0 if k % 2 == 0 else 0.56) * math.cos(k * math.pi / 8.0),
                h * 0.5 + mr * (1.0 if k % 2 == 0 else 0.56) * math.sin(k * math.pi / 8.0)) for k in range(16)]
    g.add_poly_y(m, sw.GOLD, Polygon(pts_out), -thick * 0.94, -thick * 0.18, piece="floral medallion")
    pts_in = [(mr * 0.48 * (1.0 if k % 2 == 0 else 0.62) * math.cos(k * math.pi / 4.0),
               h * 0.5 + mr * 0.48 * (1.0 if k % 2 == 0 else 0.62) * math.sin(k * math.pi / 4.0)) for k in range(8)]
    g.add_poly_y(m, sw.BELIAN, Polygon(pts_in), -thick, -thick * 0.82, piece="medallion centre")
    if iw > mr * 3.2:
        sr = mr * 0.52
        for sx in (-iw * 0.34, iw * 0.34):
            tr = min(thick * 0.28, sr * 0.22)
            m.add(sw.GOLD, *g.torus((sx, -thick * 0.52, h * 0.5), (0, 1, 0), sr, tr, n1=12, n2=6),
                  piece="scroll rings")


# --------------------------------------------------------------------------- 33. Lattice screen (kekisi)
def _build_kekisi_screen(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    cell = float(v["cell_size"])
    thick = 0.075
    dado_h = h * 0.28

    # Freestanding stability feet & outer stiles/rails
    for sx in (-w / 2 + 0.14, w / 2 - 0.14):
        m.add(sw.BELIAN, *g.box(sx - 0.07, -0.26, 0.0, sx + 0.07, 0.26, 0.08), piece="screen feet")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick / 2, 0.06, -w / 2 + 0.07, thick / 2, h), piece="frame")
    m.add(sw.BELIAN, *g.box(w / 2 - 0.07, -thick / 2, 0.06, w / 2, thick / 2, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick / 2, h - 0.08, w / 2, thick / 2, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick / 2, dado_h - 0.06, w / 2, thick / 2, dado_h), piece="frame")

    # Solid lower dado wainscot panel
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2 + 0.07, -0.025, 0.08, w / 2 - 0.07, 0.025, dado_h - 0.06), piece="lower dado")

    # Crossing diamond/star kekisi lath grid above dado
    nx = max(3, min(14, int(round((w - 0.14) / max(0.10, cell)))))
    nz = max(3, min(14, int(round((h - dado_h - 0.08) / max(0.10, cell)))))
    g.add_lattice(m, sw.TIMBER_LIGHT, -w / 2 + 0.07, w / 2 - 0.07, dado_h, h - 0.08, -0.024, 0.024,
                  nx=nx, nz=nz, bar=0.020, style="diamond", piece="kekisi lattice")


# --------------------------------------------------------------------------- 34. Patterned board wall (susun sirih)
def _build_patterned_board_wall(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    bays = int(round(v["bays"]))
    thick = 0.09
    st = 0.08

    # Stud-and-rail outer timber frame (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, st), piece="stud frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, h - st, w / 2, 0.0, h), piece="stud frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, h * 0.48 - st * 0.4, w / 2, 0.0, h * 0.48 + st * 0.4), piece="stud frame")
    bw = w / max(1, bays)
    for i in range(bays + 1):
        sx = -w / 2 + i * bw
        m.add(sw.BELIAN, *g.box(sx - st * 0.5, -thick, 0.0, sx + st * 0.5, 0.0, h), piece="stud frame")

    # Solid recessed backing board
    m.add(sw.BARK, *g.box(-w / 2 + st * 0.5, -0.025, st, w / 2 - st * 0.5, 0.0, h - st), piece="wall backing")

    # Diagonal chevron/herringbone infill boards inside each bay
    for i in range(bays):
        x0 = -w / 2 + i * bw + st * 0.5
        x1 = -w / 2 + (i + 1) * bw - st * 0.5
        xm = 0.5 * (x0 + x1)
        for z_lo, z_hi in ((st, h * 0.48 - st * 0.4), (h * 0.48 + st * 0.4, h - st)):
            n_ch = 5
            dz = (z_hi - z_lo) / n_ch
            for k in range(n_ch):
                za = z_lo + k * dz
                zb = za + dz * 0.86
                col = sw.TIMBER_LIGHT if k % 2 == 0 else sw.BAMBOO
                pc = "chevron boards" if k % 2 == 0 else "contrast boards"
                m.add(col, *g.cyl((x0 + 0.02, -0.055, za), (xm, -0.055, zb), min(0.032, dz * 0.34), n=6), piece=pc)
                m.add(col, *g.cyl((xm, -0.055, zb), (x1 - 0.02, -0.055, za), min(0.032, dz * 0.34), n=6), piece=pc)


# --------------------------------------------------------------------------- 35. Pierced corner spandrel (sesiku keluang)
def _build_sesiku_keluang(m: ds._Mesh, v: dict):
    w = float(v["width"])
    drop = float(v["drop"])
    thick = 0.055
    leg = min(drop, w * 0.44)

    # Top verandah beam & pair of short framing post stubs (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -0.12, drop, w / 2, 0.0, drop + 0.14), piece="eave beam")
    for sx0, sx1 in ((-w / 2, -w / 2 + 0.10), (w / 2 - 0.10, w / 2)):
        m.add(sw.BELIAN, *g.box(sx0, -0.12, 0.0, sx1, 0.0, drop), piece="verandah posts")

    # Symmetrical pair of pierced triangular/concave 'bat's elbow' spandrels
    for sgn in (-1, 1):
        px = sgn * (w / 2 - 0.10)
        # Concave quarter-arc outer edge
        arc_pts = [(px, drop)]
        for k in range(7):
            a = k * (math.pi / 2.0) / 6.0
            arc_pts.append((px - sgn * leg * (1.0 - math.sin(a)), drop - leg * (1.0 - math.cos(a))))
        # Build fan rays & curved scroll rib inside spandrel corner
        m.add(sw.TIMBER_LIGHT, *g.cyl((px, -0.06, drop - leg), (px - sgn * leg, -0.06, drop), thick * 0.48, n=8),
              piece="spandrel ribs")
        for f in (0.25, 0.50, 0.75):
            ax = px - sgn * leg * f
            az = drop - leg * (1.0 - f)
            m.add(sw.GOLD, *g.cyl((px, -0.06, drop), (ax, -0.06, az), thick * 0.34, n=6), piece="fan rays")
        # Carved scroll boss at centre of each spandrel (extruded in y <= 0)
        boss_r = min(leg * 0.16, 0.12)
        boss = Point(px - sgn * leg * 0.32, drop - leg * 0.30).buffer(boss_r, quad_segs=6)
        g.add_poly_y(m, sw.GOLD, boss, -0.095, -0.025, piece="scroll bosses")


# --------------------------------------------------------------------------- 36. Ridge cap with carved crest (perabung)
def _build_perabung_ridge(m: ds._Mesh, v: dict):
    length = float(v["length"])
    crest_h = float(v["crest_height"])
    span = 0.36

    # Inverted-V ridge capping saddle along x
    prof = Polygon([
        (-span / 2, 0.0), (0.0, 0.18), (span / 2, 0.0),
        (span / 2, 0.07), (0.0, 0.25), (-span / 2, 0.07),
    ])
    g.add_poly_x(m, sw.BELIAN, prof, -length / 2, length / 2, piece="ridge saddle")

    # Pierced carved cresting board of repeating leaf-and-scroll scallops along top
    n_sc = max(4, min(28, int(round(length / 0.32))))
    sw_step = length / n_sc
    z0 = 0.23
    m.add(sw.TIMBER_LIGHT, *g.box(-length / 2, -0.025, z0, length / 2, 0.025, z0 + crest_h * 0.32), piece="crest rail")
    for i in range(n_sc):
        cx = -length / 2 + (i + 0.5) * sw_step
        leaf = Polygon([
            (cx - sw_step * 0.42, z0 + crest_h * 0.30),
            (cx + sw_step * 0.42, z0 + crest_h * 0.30),
            (cx + sw_step * 0.24, z0 + crest_h * 0.72),
            (cx, z0 + crest_h),
            (cx - sw_step * 0.24, z0 + crest_h * 0.72),
        ])
        g.add_poly_y(m, sw.GOLD, leaf, -0.022, 0.022, piece="carved cresting")

    # End ridge finials (tunjuk langit stubs)
    for sx in (-length / 2 + 0.06, length / 2 - 0.06):
        m.add(sw.GOLD, *g.cyl((sx, 0, z0), (sx, 0, z0 + crest_h * 1.55), 0.048, 0.015, n=8), piece="end finials")


# --------------------------------------------------------------------------- 37. Verandah with fretwork valance (verandah_valance)
def _build_verandah_valance(m: ds._Mesh, v: dict):
    w = float(v["width"])
    d = float(v["depth"])
    post_h = float(v["height"])
    bays = int(round(v["bays"]))
    deck_h = 0.48
    eave_z = deck_h + post_h

    # Raised timber verandah deck on short stilt piers
    m.add(sw.BELIAN, *g.box(-w / 2, -d / 2, deck_h - 0.14, w / 2, d / 2, deck_h), piece="deck frame")
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, -d / 2, deck_h, w / 2, d / 2, deck_h + 0.06), piece="deck floor")

    # Posts, corner spandrels & cut-out balustrade along front and sides
    xs = np.linspace(-w / 2 + 0.10, w / 2 - 0.10, max(2, bays + 1))
    for x in xs:
        m.add(sw.GRANITE, *g.box(x - 0.15, -d / 2 - 0.02, 0.0, x + 0.15, -d / 2 + 0.28, 0.16), piece="stone pads")
        m.add(sw.BELIAN, *g.box(x - 0.07, -d / 2 + 0.06, 0.16, x + 0.07, -d / 2 + 0.20, eave_z), piece="verandah posts")
        m.add(sw.BELIAN, *g.box(x - 0.07, d / 2 - 0.20, 0.0, x + 0.07, d / 2 - 0.06, deck_h), piece="rear stumps")
    # Front balustrade leaving centre bay open as entrance if bays >= 3
    for i in range(len(xs) - 1):
        if bays >= 3 and i == bays // 2:
            continue
        g.add_balustrade(m, sw.TIMBER_LIGHT, (xs[i], -d / 2 + 0.13, deck_h + 0.06),
                         (xs[i + 1], -d / 2 + 0.13, deck_h + 0.06), h=0.86, spacing=0.22,
                         post_r=0.035, piece="balustrade")
        # Corner sesiku keluang braces under beam
        m.add(sw.GOLD, *g.cyl((xs[i], -d / 2 + 0.13, eave_z - 0.42), (xs[i] + 0.36, -d / 2 + 0.13, eave_z - 0.06), 0.026, n=6),
              piece="spandrels")
        m.add(sw.GOLD, *g.cyl((xs[i + 1], -d / 2 + 0.13, eave_z - 0.42), (xs[i + 1] - 0.36, -d / 2 + 0.13, eave_z - 0.06), 0.026, n=6),
              piece="spandrels")
    # Side balustrades
    for sx in (xs[0], xs[-1]):
        g.add_balustrade(m, sw.TIMBER_LIGHT, (sx, -d / 2 + 0.13, deck_h + 0.06), (sx, d / 2 - 0.08, deck_h + 0.06),
                         h=0.86, spacing=0.24, post_r=0.035, piece="balustrade")

    # Eave beam, pierced fretwork valance drops & sloping verandah roof
    m.add(sw.BELIAN, *g.box(-w / 2 - 0.18, -d / 2 + 0.04, eave_z - 0.12, w / 2 + 0.18, -d / 2 + 0.22, eave_z + 0.02), piece="eave beam")
    n_drops = max(8, min(28, int(round(w * 3.5))))
    dw = (w + 0.32) / n_drops
    for i in range(n_drops):
        cx = -(w + 0.32) / 2 + (i + 0.5) * dw
        drop = Polygon([(cx - dw * 0.44, eave_z - 0.08), (cx + dw * 0.44, eave_z - 0.08), (cx, eave_z - 0.38)])
        g.add_poly_y(m, sw.GOLD, drop, -d / 2 - 0.16, -d / 2 - 0.11, piece="fretwork valance")

    # Sloping verandah roof (higher at back wall +y, lower at front -y)
    roof_prof = Polygon([
        (-d / 2 - 0.30, eave_z - 0.06), (d / 2 + 0.08, eave_z + d * 0.36),
        (d / 2 + 0.08, eave_z + d * 0.36 + 0.10), (-d / 2 - 0.30, eave_z + 0.04),
    ])
    g.add_poly_x(m, sw.BELIAN, roof_prof, -w / 2 - 0.28, w / 2 + 0.28, piece="verandah roof")


# --------------------------------------------------------------------------- 38. Window railing panel (jerejak)
def _build_jerejak_railing(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    count = int(round(v["balusters"]))
    thick = 0.065

    # Moulded top handrail, bottom rail & end stiles (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, 0.07), piece="rails")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick - 0.02, h - 0.08, w / 2, 0.0, h), piece="rails")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, -w / 2 + 0.07, 0.0, h), piece="end stiles")
    m.add(sw.BELIAN, *g.box(w / 2 - 0.07, -thick, 0.0, w / 2, 0.0, h), piece="end stiles")

    # Flat cut-out vase/hourglass jerejak balusters
    iw = w - 0.14
    n = max(3, count)
    pitch = iw / n
    bw = min(0.11, pitch * 0.68)
    for i in range(n):
        cx = -iw / 2 + (i + 0.5) * pitch
        poly = _cutout_baluster_poly(cx, 0.06, h - 0.07, bw)
        g.add_poly_y(m, sw.TIMBER_LIGHT, poly, -thick * 0.78, -thick * 0.22, piece="cutout balusters")


# --------------------------------------------------------------------------- 39. Gable tip finial (tunjuk langit)
def _build_tunjuk_langit(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    thick = float(v["shaft_size"])

    # V-shaped gable bargeboard apex crown spanning `width` (all y <= 0)
    apex_z = max(0.32, w * 0.42)
    b_w = min(0.16, w * 0.14)
    left_board = Polygon([
        (-w / 2, 0.0), (0.0, apex_z), (0.0, apex_z + b_w), (-w / 2, b_w),
    ])
    right_board = Polygon([
        (0.0, apex_z), (w / 2, 0.0), (w / 2, b_w), (0.0, apex_z + b_w),
    ])
    g.add_poly_y(m, sw.BELIAN, left_board, -0.07, 0.0, piece="gable crown")
    g.add_poly_y(m, sw.BELIAN, right_board, -0.07, 0.0, piece="gable crown")

    # Lathe-turned upright tunjuk langit finial shaft rising from gable apex (shifted to cy = -r_max <= 0)
    r = thick / 2.0
    r_max = r * 1.65
    cy = -max(0.08, r_max + 0.01)
    z0 = apex_z * 0.80
    prof = [
        (0.0, 0.0), (r * 1.15, 0.0), (r * 1.05, h * 0.12),
        (r * 1.48, h * 0.18), (r * 0.80, h * 0.26),
        (r * 0.88, h * 0.48), (r_max, h * 0.62), (r * 1.35, h * 0.74),
        (r * 0.55, h * 0.84), (r * 0.30, h * 0.94), (0.0, h),
    ]
    m.add(sw.TIMBER_LIGHT, *g.lathe(prof, n=16, cx=0.0, cy=cy, cz=z0), piece="turned finial")
    # Decorative gilded collar ring
    m.add(sw.GOLD, *g.torus((0.0, cy, z0 + h * 0.48), (0, 0, 1), r * 1.12, r * 0.26, n1=16, n2=6), piece="collar rings")
    m.add(sw.GOLD, *g.torus((0.0, cy, z0 + h * 0.18), (0, 0, 1), r * 1.25, r * 0.24, n1=16, n2=6), piece="collar rings")


# --------------------------------------------------------------------------- 40. Upturned roof-corner horn (sulur bayung)
def _build_sulur_bayung(m: ds._Mesh, v: dict):
    length = float(v["length"])
    h = float(v["height"])
    thick = float(v["thickness"])

    # Stepped carved hip-corner mounting saddle & collar block
    m.add(sw.BELIAN, *g.box(-length * 0.28, -0.15, 0.0, length * 0.20, 0.15, 0.16), piece="eave bracket")
    m.add(sw.BELIAN, *g.box(-length * 0.20, -0.11, 0.16, length * 0.16, 0.11, 0.24), piece="eave bracket")
    m.add(sw.GOLD, *g.box(-length * 0.29, -0.16, 0.06, length * 0.21, 0.16, 0.10), piece="bracket collar")

    # Sweeping multi-lobed S-curved carved fern-frond horn curling up and out along +x
    pts_top = [
        (-length * 0.14, 0.22),
        (length * 0.14, 0.24),
        (length * 0.34, 0.26 + h * 0.14),
        (length * 0.26, 0.28 + h * 0.28),
        (length * 0.48, 0.28 + h * 0.34),
        (length * 0.44, 0.28 + h * 0.52),
        (length * 0.68, 0.26 + h * 0.66),
        (length * 0.78, 0.18 + h),
        (length * 0.56, 0.18 + h * 0.88),
        (length * 0.44, 0.14 + h * 0.50),
        (length * 0.22, 0.10 + h * 0.14),
        (-length * 0.14, 0.06),
    ]
    g.add_poly_y(m, sw.TIMBER_LIGHT, Polygon(pts_top).buffer(0), -thick / 2, thick / 2, piece="carved horn")

    # Tapered raised golden fern-frond scroll spine curling into a tight spiral volute at the tip
    ts = np.linspace(0.0, 1.0, 12)
    spine = []
    rads = []
    for s in ts:
        px = -length * 0.06 + length * 0.74 * (s ** 0.90) + length * 0.08 * math.sin(s * math.pi)
        pz = 0.15 + h * (s ** 1.45) * 0.86
        spine.append([px, 0.0, pz])
        rads.append(max(0.014, thick * (0.56 - 0.34 * s)))
    m.add(sw.GOLD, *g.pipe(spine, rads, n=8), piece="scroll spine")

    # Curled tip spiral ring + branching decorative foliate volutes along the horn back
    tip_r = max(0.035, min(length, h) * 0.11)
    m.add(sw.GOLD, *g.torus((length * 0.68, 0.0, 0.16 + h * 0.84), (0, 1, 0), tip_r,
                            max(0.014, thick * 0.30), n1=14, n2=6), piece="horn curl")
    for frac, dx, dz in ((0.35, -0.08, 0.14), (0.62, -0.07, 0.16)):
        bx = length * 0.62 * frac
        bz = 0.18 + h * (frac ** 1.35) * 0.80
        m.add(sw.GOLD, *g.torus((bx + dx * length, 0.0, bz + dz * h), (0, 1, 0),
                                tip_r * 0.68, max(0.012, thick * 0.24), n1=10, n2=6), piece="foliate curls")


DESIGNS = (
    ds.Design("ml_painted_dome_lining", KIND, "Painted dome lining", "ground",
              "Cutaway interior mosque dome vault with central rosette medallion, golden radiating ribs and drum.",
              (_P("diameter", "Diameter", 6.0, 3.0, 14.0, 0.5), _P("rise", "Dome rise", 3.0, 1.5, 7.0, 0.5),
               _P("ribs", "Rib bands", 12, 8, 20, 2, "", 0))),
    ds.Design("ml_prayer_carpet", KIND, "Prayer hall carpet", "ground",
              "Woven mosque carpet patterned with rows of arched prayer niches aligned parallel to the qibla wall.",
              (_P("width", "Width", 4.8, 2.0, 12.0, 0.4), _P("depth", "Depth", 3.6, 1.4, 9.0, 0.4),
               _P("rows", "Saf rows", 3, 1, 6, 1, "", 0), _P("bays", "Spaces per row", 5, 2, 10, 1, "", 0))),
    ds.Design("ml_perahu_tambang", KIND, "Penambang river taxi", "ground",
              "Kuching wooden river ferry with upswept bow and stern, thwart benches and curved barrel canopy.",
              (_P("length", "Length", 7.2, 4.0, 11.0, 0.4), _P("beam", "Beam", 1.8, 1.0, 2.5, 0.1),
               _P("canopy_height", "Canopy height", 1.25, 0.9, 1.6, 0.05), _P("posts", "Canopy posts", 6, 4, 8, 2, "", 0))),
    ds.Design("ml_pintu_gerbang", KIND, "Carved Malay gateway", "ground",
              "Twin belian posts carrying a pierced transom, half-open gate leaves and steep Malay gable roof.",
              (_P("width", "Gate span", 2.4, 1.2, 4.0, 0.2), _P("height", "Post height", 2.6, 2.0, 3.5, 0.1),
               _P("roof_height", "Roof rise", 1.3, 0.7, 2.2, 0.1))),
    ds.Design("ml_carved_double_door", KIND, "Carved double door", "wall",
              "Twin carved timber door leaves with raised panels, upper grilles and a pierced kepala pintu transom.",
              (_P("width", "Width", 1.5, 0.9, 2.2, 0.1), _P("height", "Height", 2.4, 1.8, 3.0, 0.1),
               _P("depth", "Push in", 0.25, 0.12, 0.5, 0.05))),
    ds.Design("fascia_carved", KIND, "Carved eave board", "facade",
              "Scalloped lebah bergantung roof-edge fascia board lined with repeating carved hanging-bee drops.",
              (_P("width", "Length", 3.2, 0.9, 10.0, 0.2), _P("height", "Board depth", 0.35, 0.18, 0.55, 0.02),
               _P("drops_per_m", "Drops per m", 4.0, 2.0, 7.0, 0.5))),
    ds.Design("ml_room_divider", KIND, "Carved room divider", "ground",
              "Full-height Malay timber room screen with central ogee archway, lattice wings and carved top frieze.",
              (_P("width", "Width", 4.0, 2.0, 7.0, 0.2), _P("height", "Height", 2.8, 2.2, 3.5, 0.1),
               _P("opening", "Arch span", 1.3, 0.8, 2.0, 0.1))),
    ds.Design("ml_selang_walkway", KIND, "Covered link walkway", "ground",
              "Elevated timber selang bridge on stilts with slatted deck planks, balustrades, steps and gable roof.",
              (_P("width", "Width", 1.8, 1.0, 3.0, 0.2), _P("length", "Length", 4.2, 1.8, 8.0, 0.4),
               _P("stilt_height", "Stilt height", 1.2, 0.5, 2.4, 0.1))),
    ds.Design("ml_tempayan_jar", KIND, "Tempayan water jar", "ground",
              "Glazed stoneware foot-washing jar with relief bands and wooden dipper resting on a stone stair block.",
              (_P("height", "Jar height", 0.72, 0.4, 1.0, 0.04), _P("diameter", "Diameter", 0.56, 0.3, 0.8, 0.04),
               _P("plinth_height", "Plinth height", 0.18, 0.08, 0.35, 0.02))),
    ds.Design("ml_tiang_gantung", KIND, "Hanging eave pendant", "ground",
              "Carved hanging tiang gantung post pendants ending in lathe-turned lotus drops under an eave beam.",
              (_P("drop_height", "Drop length", 0.65, 0.3, 1.0, 0.05), _P("shaft_size", "Shaft size", 0.11, 0.06, 0.18, 0.01),
               _P("count", "Pendants", 3, 1, 5, 1, "", 0))),
    ds.Design("ml_kampung_well", KIND, "Kampung roofed well", "ground",
              "Circular village perigi well kerb with timber windlass roller, hanging bucket and steep atap gable roof.",
              (_P("diameter", "Kerb diameter", 1.2, 0.7, 1.6, 0.1), _P("kerb_height", "Kerb height", 0.75, 0.4, 1.0, 0.05),
               _P("roof_height", "Roof rise", 1.0, 0.5, 1.6, 0.1))),
    ds.Design("panel_kerawang", KIND, "Kerawang fretwork", "facade",
              "Framed Malay kerawang pierced ventilation panel with geometric fretwork and central floral medallion.",
              (_P("width", "Width", 1.2, 0.6, 2.0, 0.1), _P("height", "Height", 0.55, 0.3, 1.0, 0.05))),
    ds.Design("ml_kekisi_screen", KIND, "Kekisi lattice screen", "ground",
              "Freestanding interior timber screen with solid lower wainscot and upper diagonal kekisi lath lattice.",
              (_P("width", "Width", 2.0, 0.8, 4.0, 0.2), _P("height", "Height", 2.4, 1.8, 3.0, 0.1),
               _P("cell_size", "Cell size", 0.18, 0.10, 0.30, 0.02))),
    ds.Design("ml_patterned_board_wall", KIND, "Patterned board wall", "facade",
              "Stud-and-rail Malay wall panel filled with herringbone susun sirih diagonal timber boarding.",
              (_P("width", "Width", 2.8, 1.0, 6.0, 0.2), _P("height", "Height", 2.4, 1.2, 3.5, 0.1),
               _P("bays", "Panel bays", 3, 1, 6, 1, "", 0))),
    ds.Design("ml_sesiku_keluang", KIND, "Pierced corner bracket", "facade",
              "Symmetrical pair of pierced sesiku keluang bat-elbow corner spandrels framed between verandah posts.",
              (_P("width", "Bay width", 1.8, 0.8, 3.6, 0.1), _P("drop", "Spandrel leg", 0.65, 0.3, 1.0, 0.05))),
    ds.Design("ml_perabung_ridge", KIND, "Carved ridge crest", "ground",
              "Inverted-V roof ridge saddle crowned with a pierced leaf-and-scroll perabung cresting board and finials.",
              (_P("length", "Ridge length", 4.0, 1.6, 12.0, 0.4), _P("crest_height", "Crest height", 0.38, 0.15, 0.6, 0.05))),
    ds.Design("verandah_valance", KIND, "Fretwork verandah", "ground",
              "Raised Malay timber verandah with stilt piers, cut-out balustrade, corner spandrels and pierced valance.",
              (_P("width", "Width", 5.2, 2.4, 10.0, 0.4), _P("depth", "Depth", 2.2, 1.2, 3.6, 0.2),
               _P("height", "Post height", 2.6, 2.0, 3.6, 0.1), _P("bays", "Bays", 3, 2, 6, 1, "", 0))),
    ds.Design("ml_jerejak_railing", KIND, "Window railing panel", "facade",
              "Low Malay window railing panel of flat cut-out vase balusters framed between moulded top and bottom rails.",
              (_P("width", "Width", 1.4, 0.8, 3.0, 0.1), _P("height", "Height", 0.75, 0.4, 1.0, 0.05),
               _P("balusters", "Balusters", 7, 3, 14, 1, "", 0))),
    ds.Design("ml_tunjuk_langit", KIND, "Tunjuk langit finial", "facade",
              "Lathe-turned upright tunjuk langit gable finial with collar rings and bulb rising above a V-crown.",
              (_P("width", "Gable span", 1.2, 0.8, 2.4, 0.1), _P("height", "Finial height", 1.1, 0.5, 2.0, 0.1),
               _P("shaft_size", "Shaft width", 0.14, 0.07, 0.24, 0.01))),
    ds.Design("ml_sulur_bayung", KIND, "Sulur bayung horn", "ground",
              "Carved upturned sulur bayung roof-corner horn curling upward in an S-scroll from an eave bracket.",
              (_P("length", "Horn length", 0.85, 0.35, 1.3, 0.05), _P("height", "Curl rise", 0.45, 0.18, 0.7, 0.04),
               _P("thickness", "Thickness", 0.07, 0.035, 0.12, 0.005, "m", 3))),
)

BUILDERS = {
    "ml_painted_dome_lining": _build_painted_dome_lining,
    "ml_prayer_carpet": _build_prayer_carpet,
    "ml_perahu_tambang": _build_perahu_tambang,
    "ml_pintu_gerbang": _build_pintu_gerbang,
    "ml_carved_double_door": _build_carved_double_door,
    "fascia_carved": _build_fascia_carved,
    "ml_room_divider": _build_room_divider,
    "ml_selang_walkway": _build_selang_walkway,
    "ml_tempayan_jar": _build_tempayan_jar,
    "ml_tiang_gantung": _build_tiang_gantung,
    "ml_kampung_well": _build_kampung_well,
    "panel_kerawang": _build_panel_kerawang,
    "ml_kekisi_screen": _build_kekisi_screen,
    "ml_patterned_board_wall": _build_patterned_board_wall,
    "ml_sesiku_keluang": _build_sesiku_keluang,
    "ml_perabung_ridge": _build_perabung_ridge,
    "verandah_valance": _build_verandah_valance,
    "ml_jerejak_railing": _build_jerejak_railing,
    "ml_tunjuk_langit": _build_tunjuk_langit,
    "ml_sulur_bayung": _build_sulur_bayung,
}

sw.register(
    DESIGNS,
    BUILDERS,
    doorlike=("ml_carved_double_door",),
    on_ridge=("ml_perabung_ridge", "ml_sulur_bayung"),
    words=WORDS,
)
