"""Chinese architecture pieces, part 4 (items 58-76): round red lanterns, carved ancestral altar tables, temple and shop
signboards, vertical couplet boards, temple opera stages, carved sparrow braces, dougong bracket sets, stacked-beam
roof trusses, cast-iron rainwater downpipes, pre-concrete timber shophouse rows, shophouse main doors with carved
transoms, five-element party-wall gable ends, heirloom tajau dragon jars, eared window surrounds with keystones, kelong
stilt fishing platforms, river sampans, pengkalan river landing jetties, Sarawak pepper gardens, and rubber sheet
smokehouses."""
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
STONEWARE = (104, 68, 38)
RUBBER_AMBER = (212, 168, 86)
ZINC_GREY = (156, 164, 172)
PASTEL_BLUE = (156, 184, 206)
WORDS = {
    CREAM_PLASTER: "cream plaster",
    BRONZE: "bronze",
    VERMILION: "vermilion",
    STONEWARE: "stoneware",
    RUBBER_AMBER: "rubber sheets",
    ZINC_GREY: "zinc",
    PASTEL_BLUE: "pastel shutters",
}


# =========================================================================== 58. Round red lantern (with optional bracket)
def _red_lantern(m: ds._Mesh, v):
    diam, ribs, bracket = v["diameter"], int(round(v["ribs"])), int(round(v["bracket"]))
    r = diam / 2.0
    lh = diam * 0.88
    tassel_h = diam * 0.45
    cz = tassel_h + lh * 0.52
    # Bottom hanging red silk tassel & gold collar
    m.add(VERMILION, *g.cyl((0.0, 0.0, 0.0), (0.0, 0.0, tassel_h), r * 0.16, r * 0.07, n=10), piece="tassel")
    m.add(sw.GOLD, *g.cyl((0.0, 0.0, tassel_h), (0.0, 0.0, tassel_h + lh * 0.10), r * 0.42, r * 0.48, n=16),
          piece="bottom cap")
    # Turned ribbed oval red silk lantern globe
    ts = np.linspace(-math.pi / 2, math.pi / 2, 15)
    prof = [(0.0, -lh * 0.48)] + [(r * (0.45 + 0.55 * math.cos(a)), lh * 0.48 * math.sin(a)) for a in ts] + [(0.0, lh * 0.48)]
    m.add(VERMILION, *g.lathe(prof, n=max(12, min(24, ribs)), cx=0.0, cy=0.0, cz=cz), piece="lantern globe")
    # Raised bamboo meridian ribs
    nr = max(6, min(16, ribs))
    for k in range(nr):
        ang = 2.0 * math.pi * k / nr
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [[(r * (0.46 + 0.56 * math.cos(a))) * ca, (r * (0.46 + 0.56 * math.cos(a))) * sa,
                cz + lh * 0.48 * math.sin(a)] for a in np.linspace(-math.pi * 0.44, math.pi * 0.44, 9)]
        m.add(sw.LACQUER_RED, *g.pipe(pts, max(0.008, r * 0.032), n=5), piece="ribs")
    # Gold top collar cap & hanging ring
    z_top = cz + lh * 0.48
    m.add(sw.GOLD, *g.cyl((0.0, 0.0, z_top - lh * 0.08), (0.0, 0.0, z_top + lh * 0.04), r * 0.48, r * 0.42, n=16),
          piece="top cap")
    m.add(sw.GOLD, *g.torus((0.0, 0.0, z_top + r * 0.18), (0.0, 1.0, 0.0), r * 0.14, max(0.012, r * 0.045),
                            n1=12, n2=6), piece="hook")
    # Optional wrought-iron scrolled mounting bracket behind lantern (+y)
    if bracket:
        reach = r * 1.45
        bz = z_top + r * 0.28
        m.add(sw.CAST_IRON, *g.box(-0.05, reach - 0.04, bz - diam * 0.55, 0.05, reach, bz + 0.16), piece="wall plate")
        m.add(sw.CAST_IRON, *g.cyl((0.0, 0.0, bz), (0.0, reach, bz), 0.018, n=8), piece="bracket arm")
        s_pts = [[0.0, 0.08, bz], [0.0, reach * 0.45, bz - r * 0.35], [0.0, reach * 0.96, bz - r * 0.95]]
        m.add(sw.CAST_IRON, *g.pipe(s_pts, 0.015, n=6), piece="scroll brace")


# =========================================================================== 59. Carved altar table (shen tai / ancestral altar)
def _altar_table(m: ds._Mesh, v):
    w, h, d, lower = v["width"], v["height"], v["depth"], int(round(v["lower_table"]))
    hw, hd = w / 2.0, d / 2.0
    # Four sturdy red-lacquer carved legs with stepped horse-hoof feet & double stretcher rails
    lt = 0.088
    for sx in (-1.0, 1.0):
        lx = sx * (hw - 0.18)
        for sy in (-1.0, 1.0):
            ly = sy * (hd - 0.10)
            m.add(sw.LACQUER_RED, *g.box(lx - lt / 2, ly - lt / 2, 0.05, lx + lt / 2, ly + lt / 2, h - 0.08), piece="legs")
            m.add(sw.BELIAN, *g.box(lx - lt * 0.68, ly - lt * 0.68, 0.0, lx + lt * 0.68, ly + lt * 0.68, 0.07),
                  piece="hoof feet")
        # Double side stretcher rails & vertical pierced strut between legs
        m.add(sw.LACQUER_RED, *g.box(lx - 0.032, -hd + 0.10, 0.18, lx + 0.032, hd - 0.10, 0.25), piece="stretchers")
        m.add(sw.LACQUER_RED, *g.box(lx - 0.028, -hd + 0.10, h - 0.34, lx + 0.028, hd - 0.10, h - 0.28),
              piece="stretchers")
        m.add(sw.GOLD, *g.box(lx - 0.02, -0.04, 0.25, lx + 0.02, 0.04, h - 0.34), piece="side struts")
    # Main altar tabletop with upturned everted scroll ends (qiaotou) & gilded edge fillet
    m.add(sw.LACQUER_RED, *g.box(-hw, -hd, h - 0.085, hw, hd, h), piece="tabletop")
    for sx in (-1.0, 1.0):
        ex = sx * hw
        pts = Polygon([(ex, h - 0.085), (ex + sx * 0.18, h - 0.05), (ex + sx * 0.22, h + 0.16),
                       (ex + sx * 0.13, h + 0.16), (ex + sx * 0.08, h), (ex, h)])
        g.add_poly_y(m, sw.LACQUER_RED, orient(pts.buffer(0), 1.0), -hd, hd, piece="scroll ends")
        m.add(sw.GOLD, *g.cyl((ex + sx * 0.175, -hd - 0.01, h + 0.14), (ex + sx * 0.175, hd + 0.01, h + 0.14),
                              0.025, n=8), piece="scroll trims")
    # Carved gilded openwork front apron with diamond fretwork & dragon-scroll spandrel medallions
    g.add_lattice(m, sw.GOLD, -hw + 0.18, hw - 0.18, h - 0.32, h - 0.085, -hd + 0.01, -hd + 0.08,
                  nx=max(4, int(round(w / 0.38))), nz=1, bar=0.024, style="star", piece="gilded apron")
    m.add(sw.BELIAN, *g.box(-hw + 0.22, -hd + 0.08, h - 0.30, hw - 0.22, -hd + 0.11, h - 0.09), piece="apron recess")
    # Ceremonial garniture on tabletop: turned bronze censer with twin handles & flanking candlesticks
    prof_c = [(0, 0), (0.08, 0), (0.14, 0.08), (0.13, 0.14), (0.10, 0.18), (0.125, 0.21), (0, 0.21)]
    m.add(BRONZE, *g.lathe(prof_c, n=16, cx=0.0, cy=0.0, cz=h), piece="altar censer")
    for sx in (-1.0, 1.0):
        m.add(BRONZE, *g.torus((sx * 0.135, 0.0, h + 0.15), (0, 1, 0), 0.035, 0.012, n1=10, n2=6),
              piece="censer handles")
        cx = sx * min(hw * 0.52, 0.62)
        # Turned brass candlestick & red ceremonial candle
        m.add(sw.GOLD, *g.cyl((cx, 0.0, h), (cx, 0.0, h + 0.05), 0.075, 0.045, n=10), piece="candlesticks")
        m.add(sw.GOLD, *g.cyl((cx, 0.0, h + 0.05), (cx, 0.0, h + 0.18), 0.024, 0.020, n=8), piece="candlesticks")
        m.add(sw.GOLD, *g.cyl((cx, 0.0, h + 0.18), (cx, 0.0, h + 0.21), 0.055, 0.048, n=10), piece="candlesticks")
        m.add(VERMILION, *g.cyl((cx, 0.0, h + 0.21), (cx, 0.0, h + 0.36), 0.026, 0.022, n=8), piece="altar candles")
    # Optional lower square offering table nested in front (-y)
    if lower:
        lw, lh, ld = w * 0.62, h * 0.72, d * 0.75
        y0, y1 = -hd - ld - 0.06, -hd - 0.06
        m.add(sw.BELIAN, *g.box(-lw / 2, y0, lh - 0.06, lw / 2, y1, lh), piece="lower tabletop")
        for sx in (-1.0, 1.0):
            for sy in (y0 + 0.06, y1 - 0.06):
                m.add(sw.BELIAN, *g.box(sx * (lw / 2 - 0.06) - 0.035, sy - 0.035, 0.0,
                                        sx * (lw / 2 - 0.06) + 0.035, sy + 0.035, lh - 0.06), piece="lower legs")
        g.add_lattice(m, sw.GOLD, -lw / 2 + 0.08, lw / 2 - 0.08, lh - 0.20, lh - 0.06, y0 + 0.02, y0 + 0.07,
                      nx=3, nz=1, bar=0.02, style="diamond", piece="lower apron")


# =========================================================================== 60. Temple name board / shop signboard (bian e)
def _signboard(m: ds._Mesh, v):
    w, h, d, chars = v["width"], v["height"], v["depth"], int(round(v["chars"]))
    hw = w / 2.0
    # Moulded outer gilded carved border frame (y <= 0)
    outer = sbox(-hw, 0.0, hw, h)
    fr = min(0.11, h * 0.16, w * 0.08)
    inner = sbox(-hw + fr, fr, hw - fr, h - fr)
    g.add_poly_y(m, sw.GOLD, outer.difference(inner), -d, 0.0, piece="carved border")
    # Recessed vermilion / black-lacquer plaque field
    g.add_poly_y(m, sw.LACQUER_RED, inner, -d * 0.65, 0.0, piece="board field")
    # Corner cloud / bat ornament medallions
    cr = fr * 0.75
    for sx in (-1.0, 1.0):
        for cz in (fr * 0.55, h - fr * 0.55):
            m.add(sw.GLAZED_YELLOW, *g.cyl((sx * (hw - fr * 0.55), -d * 0.85, cz),
                                           (sx * (hw - fr * 0.55), -d - 0.025, cz), cr * 0.6, cr * 0.45, n=8),
                  piece="corner ornaments")
    # Stylized gilded raised calligraphy character blocks across the centre
    nc = max(2, min(6, chars))
    span = w - 2.6 * fr
    cw = span / nc
    ch = (h - 2.4 * fr) * 0.76
    zm = h * 0.5
    for i in range(nc):
        cx = -span / 2.0 + cw * (i + 0.5)
        bw = min(cw * 0.62, ch * 0.85)
        # Stylized character strokes (outer box + cross bar + inner stroke)
        m.add(sw.GOLD, *g.box(cx - bw * 0.45, -d * 0.92, zm + ch * 0.25, cx + bw * 0.45, -d * 0.62, zm + ch * 0.42),
              piece="calligraphy")
        m.add(sw.GOLD, *g.box(cx - bw * 0.10, -d * 0.92, zm - ch * 0.42, cx + bw * 0.10, -d * 0.62, zm + ch * 0.42),
              piece="calligraphy")
        m.add(sw.GOLD, *g.box(cx - bw * 0.38, -d * 0.92, zm - ch * 0.08, cx + bw * 0.38, -d * 0.62, zm + ch * 0.08),
              piece="calligraphy")
        m.add(sw.GOLD, *g.box(cx - bw * 0.42, -d * 0.92, zm - ch * 0.42, cx + bw * 0.42, -d * 0.62, zm - ch * 0.28),
              piece="calligraphy")


# =========================================================================== 61. Vertical couplet boards (dui lian)
def _couplet_boards(m: ds._Mesh, v):
    w, h, bw, d = v["width"], v["height"], v["board_w"], v["depth"]
    bw = min(bw, w * 0.40)
    hw = w / 2.0
    # Pair of tall narrow vertical boards flanking a doorway across total width `w` (y <= 0)
    for sx in (-1.0, 1.0):
        cx = sx * (hw - bw / 2.0)
        # Moulded gilded outer border + recessed vermilion board
        outer = sbox(cx - bw / 2, 0.0, cx + bw / 2, h)
        fr = min(0.055, bw * 0.16)
        inner = sbox(cx - bw / 2 + fr, fr, cx + bw / 2 - fr, h - fr)
        g.add_poly_y(m, sw.GOLD, outer.difference(inner), -d, 0.0, piece="frames")
        g.add_poly_y(m, sw.LACQUER_RED, inner, -d * 0.65, 0.0, piece="boards")
        # Rounded cloud-scroll cap at top of each board (kept strictly y <= 0)
        ts = np.linspace(0.0, math.pi, 13)
        cap_poly = Polygon([(cx - bw * 0.48, h), (cx + bw * 0.48, h)] +
                           [(cx + bw * 0.48 * math.cos(a), h + bw * 0.26 * math.sin(a)) for a in ts])
        g.add_poly_y(m, sw.GOLD, orient(cap_poly.buffer(0), 1.0), -d, 0.0, piece="board caps")
        # Vertical column of gilded calligraphy characters (7 per board)
        nchar = 7
        ch = (h - 2.4 * fr) / nchar
        for k in range(nchar):
            cz = fr * 1.2 + ch * (k + 0.5)
            cw = (bw - 2.2 * fr) * 0.68
            m.add(sw.GOLD, *g.box(cx - cw * 0.45, -d * 0.95, cz - ch * 0.28, cx + cw * 0.45, -d * 0.62, cz + ch * 0.28),
                  piece="calligraphy")


# =========================================================================== 62. Temple opera stage (xi tai)
def _opera_stage(m: ds._Mesh, v):
    w, d, stage_h, roof_h = v["width"], v["depth"], v["stage_h"], v["roof_h"]
    hw, hd = w / 2.0, d / 2.0
    col_h = max(2.4, roof_h * 0.58)
    # Raised granite & brick opera stage platform with front apron relief & entrance steps
    m.add(sw.GRANITE, *g.box(-hw, -hd, 0.0, hw, hd, stage_h), piece="platform")
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.08, -hd - 0.08, stage_h - 0.12, hw + 0.08, hd + 0.08, stage_h),
          piece="platform coping")
    step_hw = w * 0.18
    g.add_stairs(m, sw.GRANITE, -step_hw, step_hw, -hd - stage_h * 1.2, -hd, 0.0, stage_h,
                 steps=max(3, int(round(stage_h / 0.20))), piece="front steps")
    # Perimeter red lacquered balustrade along left, right & front apron flanks
    g.add_balustrade(m, sw.LACQUER_RED, (-hw + 0.25, -hd + 0.22, stage_h), (-step_hw - 0.06, -hd + 0.22, stage_h),
                     h=0.72, spacing=0.28, rail_col=sw.GOLD, post_r=0.04, piece="stage railing")
    g.add_balustrade(m, sw.LACQUER_RED, (step_hw + 0.06, -hd + 0.22, stage_h), (hw - 0.25, -hd + 0.22, stage_h),
                     h=0.72, spacing=0.28, rail_col=sw.GOLD, post_r=0.04, piece="stage railing")
    for sx in (-1.0, 1.0):
        g.add_balustrade(m, sw.LACQUER_RED, (sx * (hw - 0.25), -hd + 0.22, stage_h),
                         (sx * (hw - 0.25), hd * 0.36, stage_h), h=0.72, spacing=0.32,
                         rail_col=sw.GOLD, post_r=0.04, piece="stage railing")
    # Perimeter columns (4 across front & back) on stone drum bases with dougong eave brackets
    cr = max(0.11, w * 0.018)
    xs = [-hw + 0.25, -hw * 0.34, hw * 0.34, hw - 0.25]
    for px in xs:
        for sy in (-1.0, 1.0):
            py = sy * (hd - 0.25)
            m.add(sw.GRANITE, *g.cyl((px, py, stage_h), (px, py, stage_h + 0.28), cr * 1.65, cr * 1.32, n=12),
                  piece="column bases")
            m.add(sw.LACQUER_RED, *g.cyl((px, py, stage_h + 0.28), (px, py, stage_h + col_h), cr, cr * 0.95, n=12),
                  piece="columns")
            m.add(sw.GLAZED_GREEN, *g.box(px - cr * 1.5, py - cr * 1.5, stage_h + col_h - 0.24,
                                          px + cr * 1.5, py + cr * 1.5, stage_h + col_h), piece="eave brackets")
    # Twin hanging red festive palace lanterns under front eave corners
    for sx in (-1.0, 1.0):
        lx, ly, lz = sx * (hw * 0.64), -hd + 0.14, stage_h + col_h - 0.72
        m.add(sw.GOLD, *g.cyl((lx, ly, lz + 0.22), (lx, ly, stage_h + col_h - 0.12), 0.016, n=6), piece="lantern cords")
        m.add(VERMILION, *g.prism_n(lx, ly, lz - 0.22, lz + 0.22, 0.20, 0.22, n=10), piece="stage lanterns")
        m.add(sw.GOLD, *g.cyl((lx, ly, lz - 0.44), (lx, ly, lz - 0.22), 0.045, 0.025, n=8), piece="lantern tassels")
    # Carved backstage timber backdrop screen wall with gilded left/right actor doorways ("Enter"/"Exit")
    by = hd * 0.38
    back = sbox(-hw + 0.30, stage_h, hw - 0.30, stage_h + col_h * 0.88)
    for sx in (-1.0, 1.0):
        back = back.difference(sbox(sx * hw * 0.58 - 0.48, stage_h, sx * hw * 0.58 + 0.48, stage_h + 2.05))
        # Gilded header plaque above Enter / Exit actor doorway
        m.add(sw.GOLD, *g.box(sx * hw * 0.58 - 0.52, by - 0.10, stage_h + 2.05,
                              sx * hw * 0.58 + 0.52, by - 0.04, stage_h + 2.34), piece="doorway plaques")
    g.add_poly_y(m, sw.LACQUER_RED, back, by - 0.06, by + 0.06, piece="backdrop screen")
    g.add_lattice(m, sw.GOLD, -hw * 0.34, hw * 0.34, stage_h + 0.60, stage_h + col_h * 0.76,
                  by - 0.10, by - 0.05, nx=4, nz=3, bar=0.03, style="star", piece="backdrop carving")
    # Openwork gilded proscenium beam valance along front eave
    g.add_lattice(m, sw.GOLD, -hw + 0.28, hw - 0.28, stage_h + col_h - 0.48, stage_h + col_h - 0.04,
                  -hd + 0.18, -hd + 0.28, nx=max(6, int(round(w / 0.85))), nz=1, bar=0.032, style="diamond",
                  piece="proscenium valance")
    # Sweeping curved swallowtail temple roof over stage with green ridge, swallowtail prongs & flaming pearl
    rh = max(1.2, roof_h - col_h)
    roof_w = w + 1.5
    top_z = g.add_curved_roof(m, sw.GLAZED_YELLOW, 0.0, 0.0, stage_h + col_h - 0.06,
                              roof_w, d + 1.5, rh * 0.75, curve=0.40, swallowtail=rh * 0.38,
                              thick=0.10, nx=12, ny=6, piece="stage roof")
    r_xs = np.linspace(-roof_w * 0.48, roof_w * 0.48, 13)
    r_pts = [[x, 0.0, stage_h + col_h - 0.06 + rh * 0.75 + rh * 0.38 * ((abs(x) / (roof_w * 0.5)) ** 2.4) + 0.14]
             for x in r_xs]
    m.add(sw.GLAZED_GREEN, *g.pipe(r_pts, 0.10, n=8), piece="ridge")
    for sx in (-1.0, 1.0):
        end = np.array(r_pts[-1] if sx > 0 else r_pts[0])
        m.add(sw.GOLD, *g.cyl(end, end + (sx * 0.38, 0.0, rh * 0.26), 0.065, 0.016, n=8), piece="swallowtail tips")
    pr = min(0.24, rh * 0.14)
    ts_p = np.linspace(-math.pi / 2, math.pi / 2, 9)
    prof_p = [(0.0, -pr)] + [(pr * math.cos(a), pr * math.sin(a)) for a in ts_p] + [(0.0, pr)]
    m.add(sw.GOLD, *g.lathe(prof_p, n=14, cx=0.0, cy=0.0, cz=stage_h + col_h + rh * 0.88 + pr * 1.1), piece="ridge pearl")


# =========================================================================== 63. Carved sparrow brace (queti)
def _sparrow_brace(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    hw = w / 2.0
    # Top horizontal red lacquer beam stub spanning width (y <= 0)
    m.add(sw.LACQUER_RED, *g.box(-hw, -d, h - 0.14, hw, 0.0, h), piece="beam")
    # Pair of mirrored tapering gilded openwork sparrow braces (queti) tucked under left and right beam corners
    bw = min(w * 0.42, 0.85)
    bh = h - 0.14
    for sx in (-1.0, 1.0):
        x_end = sx * hw
        x_in = sx * (hw - bw)
        # Concave tapering bracket triangle silhouette
        pts = [(x_end, h - 0.14), (x_in, h - 0.14), (x_end - sx * bw * 0.35, h - 0.14 - bh * 0.45),
               (x_end - sx * bw * 0.14, 0.0), (x_end, 0.0)]
        poly = orient(Polygon(pts).buffer(0), 1.0)
        # Pierce a stylized openwork scroll cutout inside
        hole = Point(x_end - sx * bw * 0.28, h - 0.14 - bh * 0.26).buffer(min(bw, bh) * 0.14, quad_segs=10)
        g.add_poly_y(m, sw.GOLD, poly.difference(hole), -d * 0.85, -d * 0.15, piece="sparrow braces")
        # Raised carved floral/dragon scroll spine along lower curve
        s_pts = [[x_end - sx * 0.06, -d * 0.55, 0.06],
                 [x_end - sx * bw * 0.32, -d * 0.55, bh * 0.52],
                 [x_in + sx * 0.05, -d * 0.55, h - 0.18]]
        m.add(VERMILION, *g.pipe(s_pts, max(0.018, d * 0.18), n=8), piece="scroll ribs")


# =========================================================================== 64. Dougong bracket set
def _dougong_bracket(m: ds._Mesh, v):
    w, h, tiers = v["width"], v["height"], int(round(v["tiers"]))
    nt = max(1, min(5, tiers))
    col_h = h * 0.22
    # Red column head stub with gilded neck collar & stepped main cap-block (ludou)
    cr = min(0.24, w * 0.16)
    m.add(sw.LACQUER_RED, *g.cyl((0.0, 0.0, 0.0), (0.0, 0.0, col_h), cr, cr, n=16), piece="column stub")
    m.add(sw.GOLD, *g.torus((0.0, 0.0, col_h - 0.02), (0, 0, 1), cr * 1.04, max(0.016, cr * 0.12), n1=16, n2=6),
          piece="neck collar")
    ludou_h = h * 0.16
    m.add(sw.GOLD, *g.prism_n(0.0, 0.0, col_h, col_h + ludou_h * 0.55, cr * 1.12, cr * 1.52, n=4, phase=math.pi / 4),
          piece="bearing block")
    m.add(sw.GOLD, *g.box(-cr * 1.15, -cr * 1.15, col_h + ludou_h * 0.55,
                          cr * 1.15, cr * 1.15, col_h + ludou_h), piece="bearing block")
    # Stacked interlocking tiers of curved arms (gong), tapered bearing blocks (dou) & protruding diagonal ang lever
    z = col_h + ludou_h
    tier_h = (h - z - 0.15) / nt
    for k in range(nt):
        frac = (k + 1) / nt
        arm_x = w * (0.44 + 0.56 * frac) * 0.5
        arm_y = w * (0.32 + 0.48 * frac) * 0.5
        ah = tier_h * 0.58
        # Carved bow-shaped transverse bracket arm along x with stepped scroll tips
        prof_x = Polygon([(-arm_x, z + ah * 0.42), (-arm_x * 0.84, z + ah * 0.10), (-arm_x * 0.62, z),
                          (arm_x * 0.62, z), (arm_x * 0.84, z + ah * 0.10), (arm_x, z + ah * 0.42),
                          (arm_x, z + ah), (-arm_x, z + ah)])
        g.add_poly_y(m, sw.LACQUER_RED, prof_x, -0.06, 0.06, piece="cross arms")
        # Longitudinal cantilever bracket arm along y
        prof_y = Polygon([(-arm_y, z + ah * 0.42), (-arm_y * 0.82, z + ah * 0.10), (-arm_y * 0.60, z),
                          (arm_y * 0.60, z), (arm_y * 0.82, z + ah * 0.10), (arm_y, z + ah * 0.42),
                          (arm_y, z + ah), (-arm_y, z + ah)])
        g.add_poly_x(m, sw.GLAZED_GREEN, prof_y, -0.06, 0.06, piece="cantilever arms")
        # Stepped flared bearing blocks (dou) at arm ends and centre
        bh = tier_h * 0.46
        for dx in (-arm_x * 0.84, 0.0, arm_x * 0.84):
            m.add(sw.GOLD, *g.prism_n(dx, 0.0, z + ah, z + ah + bh, 0.08, 0.105, n=4, phase=math.pi / 4),
                  piece="small blocks")
        for dy in (-arm_y * 0.82, arm_y * 0.82):
            m.add(sw.GOLD, *g.prism_n(0.0, dy, z + ah, z + ah + bh, 0.08, 0.105, n=4, phase=math.pi / 4),
                  piece="small blocks")
        z += tier_h
    # Protruding angled cantilever lever arm (ang) jutting forward (-y) with gilded nose tip
    m.add(VERMILION, *g.cyl((0.0, w * 0.25, z - tier_h * 0.2), (0.0, -w * 0.56, col_h + ludou_h + tier_h * 0.35),
                            0.055, 0.032, n=8), piece="ang lever")
    m.add(sw.GOLD, *g.prism_n(0.0, -w * 0.57, col_h + ludou_h + tier_h * 0.28, col_h + ludou_h + tier_h * 0.42,
                              0.048, 0.016, n=6), piece="lever tip")
    # Top purlin / architrave beam with gilded bottom frieze strip
    m.add(sw.LACQUER_RED, *g.box(-w * 0.56, -0.15, z, w * 0.56, 0.15, h), piece="top beam")
    m.add(sw.GOLD, *g.box(-w * 0.54, -0.16, z + 0.01, w * 0.54, -0.13, z + 0.05), piece="beam trim")


# =========================================================================== 65. Stacked-beam roof truss with hanging posts
def _stacked_beam_truss(m: ds._Mesh, v):
    span, h, tiers = v["span"], v["height"], int(round(v["tiers"]))
    hs = span / 2.0
    nt = max(2, min(5, tiers))
    col_h = h * 0.56
    # Outer red lacquer hall columns on stone bases
    cr = max(0.12, span * 0.025)
    for sx in (-1.0, 1.0):
        px = sx * hs
        m.add(sw.GRANITE, *g.cyl((px, 0.0, 0.0), (px, 0.0, 0.30), cr * 1.5, cr * 1.25, n=10), piece="column bases")
        m.add(sw.LACQUER_RED, *g.cyl((px, 0.0, 0.30), (px, 0.0, col_h), cr, cr * 0.94, n=12), piece="columns")
    # Stacked horizontal stepped timber beams (tai liang) on melon-shaped struts (gua tong)
    z = col_h
    rise = h - col_h
    dz = rise / (nt + 0.5)
    for k in range(nt):
        frac = k / nt
        bw = hs * (1.0 - 0.68 * frac)
        bt = max(0.12, cr * (1.25 - 0.15 * k))
        # Main horizontal tie beam of this tier
        m.add(sw.BELIAN, *g.box(-bw - 0.16, -bt * 0.55, z - bt * 0.5, bw + 0.16, bt * 0.55, z + bt * 0.5),
              piece="stacked beams")
        # Longitudinal round purlins sitting at beam ends
        for sx in (-1.0, 1.0):
            m.add(sw.TIMBER_LIGHT, *g.cyl((sx * bw, -0.65, z + bt * 0.62), (sx * bw, 0.65, z + bt * 0.62),
                                          cr * 0.68, n=10), piece="purlins")
        # Pair of turned melon-shaped struts (gua tong) carrying the next beam up
        if k < nt - 1:
            next_bw = hs * (1.0 - 0.68 * ((k + 1) / nt))
            sh = dz - bt * 0.4
            for sx in (-1.0, 1.0):
                sr = max(0.08, cr * 0.72)
                prof = [(0.0, 0.0), (sr * 0.8, 0.0), (sr * 1.15, sh * 0.48), (sr * 0.85, sh), (0.0, sh)]
                m.add(sw.GOLD, *g.lathe(prof, n=12, cx=sx * next_bw * 0.92, cy=0.0, cz=z + bt * 0.45),
                      piece="melon struts")
        # Hanging carved lotus drop posts (chuihua) under the lowest main beam
        if k == 0:
            for sx in (-1.0, 1.0):
                hx = sx * hs * 0.55
                m.add(sw.GOLD, *g.cyl((hx, 0.0, z - bt * 0.5 - 0.48), (hx, 0.0, z - bt * 0.5),
                                      cr * 0.55, cr * 0.35, n=10), piece="hanging posts")
        z += dz
    # Central king post & ridge purlin at peak
    m.add(sw.GOLD, *g.cyl((0.0, 0.0, z - dz + 0.10), (0.0, 0.0, h), cr * 0.62, cr * 0.48, n=10), piece="king post")
    m.add(sw.TIMBER_LIGHT, *g.cyl((0.0, -0.70, h), (0.0, 0.70, h), cr * 0.72, n=10), piece="ridge purlin")


# =========================================================================== 66. Cast-iron rainwater head and downpipe
def _rainwater_downpipe(m: ds._Mesh, v):
    w, h, pipe_d = v["width"], v["height"], v["pipe_d"]
    hw = w / 2.0
    r = pipe_d / 2.0
    # Moulded cornice header strip spanning width at top of downpipe (y <= 0)
    m.add(sw.LIME_WHITE, *g.box(-hw, -0.14, h - 0.18, hw, 0.0, h), piece="cornice header")
    # Ornamental flared cast-iron rainwater hopper box near top
    hop_w = min(w * 0.65, max(0.32, pipe_d * 3.2))
    hop_h = min(0.45, h * 0.16)
    hop_d = min(0.28, max(0.16, pipe_d * 1.8))
    hz1 = h - 0.18
    hz0 = hz1 - hop_h
    rings = [
        np.array([[-hop_w * 0.28, -hop_d * 0.65, hz0], [hop_w * 0.28, -hop_d * 0.65, hz0],
                  [hop_w * 0.28, 0.0, hz0], [-hop_w * 0.28, 0.0, hz0]]),
        np.array([[-hop_w * 0.42, -hop_d * 0.88, hz0 + hop_h * 0.6], [hop_w * 0.42, -hop_d * 0.88, hz0 + hop_h * 0.6],
                  [hop_w * 0.42, 0.0, hz0 + hop_h * 0.6], [-hop_w * 0.42, 0.0, hz0 + hop_h * 0.6]]),
        np.array([[-hop_w * 0.52, -hop_d, hz1], [hop_w * 0.52, -hop_d, hz1],
                  [hop_w * 0.52, 0.0, hz1], [-hop_w * 0.52, 0.0, hz1]]),
    ]
    m.add(sw.CAST_IRON, *g.loft(rings, closed=False), piece="hopper")
    # Raised crest medallion on front of hopper
    m.add(sw.GOLD, *g.cyl((0.0, -hop_d * 0.84, hz0 + hop_h * 0.52), (0.0, -hop_d * 0.96, hz0 + hop_h * 0.52),
                          hop_w * 0.14, hop_w * 0.12, n=10), piece="crest")
    # Vertical round cast-iron downpipe + collar brackets every ~1.2m + angled discharge shoe
    py = -r * 1.50 - 0.02
    m.add(sw.CAST_IRON, *g.cyl((0.0, py, 0.22), (0.0, py, hz0 + 0.05), r, r, n=12), piece="downpipe")
    # Angled discharge shoe at bottom (pointing toward -y)
    m.add(sw.CAST_IRON, *g.cyl((0.0, py, 0.25), (0.0, py - 0.22, 0.06), r * 1.05, r * 1.05, n=12), piece="discharge shoe")
    # Wall collar brackets with eared lugs
    n_col = max(2, int(round((hz0 - 0.4) / 1.2)) + 1)
    for k in range(n_col):
        cz = 0.45 + (hz0 - 0.65) * k / max(1, n_col - 1)
        m.add(sw.CAST_IRON, *g.torus((0.0, py, cz), (0.0, 0.0, 1.0), r * 1.15, max(0.015, r * 0.28), n1=12, n2=6),
              piece="collars")
        m.add(sw.CAST_IRON, *g.box(-r * 2.2, py - 0.015, cz - 0.025, r * 2.2, 0.0, cz + 0.025), piece="wall lugs")


# =========================================================================== 67. Timber shophouse row (pre-concrete)
def _timber_shophouse_row(m: ds._Mesh, v):
    units, uw, depth, fh = int(round(v["units"])), v["unit_w"], v["depth"], v["floor_h"]
    units = max(1, units)
    tot_w = units * uw
    hw, hd = tot_w / 2.0, depth / 2.0
    kaki = min(2.2, depth * 0.22)  # five-foot-way depth at front (-y)
    # Stone five-foot-way pavement & ground-floor shop block recessed behind kaki lima
    m.add(sw.GRANITE, *g.box(-hw, -hd, 0.0, hw, hd, 0.18), piece="pavement")
    m.add(sw.TIMBER_LIGHT, *g.box(-hw, -hd + kaki, 0.18, hw, hd, fh), piece="ground walls")
    # Upper floor timber-plank overhang supported on belian arcade posts
    m.add(sw.BELIAN, *g.box(-hw, -hd, fh, hw, hd, 2.0 * fh), piece="upper walls")
    # Arcade posts along five-foot-way & angled timber knee braces
    for i in range(units + 1):
        px = -hw + i * uw
        m.add(sw.BELIAN, *g.box(px - 0.11, -hd + 0.08, 0.18, px + 0.11, -hd + 0.30, fh), piece="arcade posts")
        m.add(sw.GRANITE, *g.box(px - 0.15, -hd + 0.04, 0.18, px + 0.15, -hd + 0.34, 0.42), piece="post bases")
        # Party wall pilasters dividing units
        m.add(sw.TIMBER_LIGHT, *g.box(px - 0.08, -hd - 0.04, fh, px + 0.08, -hd + 0.02, 2.0 * fh), piece="dividers")
    # Per-unit ground shopfront doors & upper shuttered windows
    for i in range(units):
        cx = -hw + uw * (i + 0.5)
        # Ground-floor plank shopfront
        m.add(sw.LACQUER_RED, *g.box(cx - uw * 0.34, -hd + kaki - 0.05, 0.18, cx + uw * 0.34, -hd + kaki + 0.02,
                                     fh * 0.78), piece="shop doors")
        # Pair of upper-floor pastel louvred shutter windows
        for sx in (-1.0, 1.0):
            wx = cx + sx * uw * 0.24
            m.add(PASTEL_BLUE, *g.box(wx - 0.42, -hd - 0.06, fh + 0.55, wx + 0.42, -hd + 0.02, 2.0 * fh - 0.55),
                  piece="shutters")
            m.add(sw.TIMBER_LIGHT, *g.box(wx - 0.46, -hd - 0.08, fh + 0.45, wx + 0.46, -hd + 0.02, fh + 0.55),
                  piece="window sills")
    # Continuous terracotta pitched gable roof overhanging front and back
    g.add_gable_roof(m, sw.TERRACOTTA, 0.0, 0.0, 2.0 * fh, tot_w, depth, 26.0, thick=0.14, overhang=0.65,
                     ridge_along_x=True, piece="roof")


# =========================================================================== 68. Chinese shophouse main door with carved transom
def _shophouse_door(m: ds._Mesh, v):
    w, h, d, th = v["width"], v["height"], v["depth"], v["threshold"]
    hw = w / 2.0
    fr = 0.11
    trans_h = min(0.55, h * 0.22)
    door_top = h - trans_h - 0.06
    # Heavy granite/belian outer surround & raised threshold
    m.add(sw.GRANITE, *g.box(-hw, -0.03, 0.0, -hw + fr, d, h), piece="frame")
    m.add(sw.GRANITE, *g.box(hw - fr, -0.03, 0.0, hw, d, h), piece="frame")
    m.add(sw.GRANITE, *g.box(-hw, -0.03, h - fr, hw, d, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-hw + fr, -0.02, door_top, hw - fr, d, door_top + 0.09), piece="transom rail")
    m.add(sw.GRANITE, *g.box(-hw, -0.04, 0.0, hw, d + 0.03, th), piece="threshold")
    # Pair of heavy red-lacquer double timber leaves with raised panels, studs & knockers
    iw = w - 2.0 * fr
    for sx in (-1.0, 1.0):
        xa, xb = sorted((0.008 * sx, sx * (iw / 2.0 - 0.01)))
        xm = 0.5 * (xa + xb)
        m.add(sw.LACQUER_RED, *g.box(xa, d * 0.36, th, xb, d * 0.58, door_top), piece="door leaves")
        m.add(sw.BELIAN, *g.box(xa + 0.06, d * 0.33, th + 0.14, xb - 0.06, d * 0.38, door_top - 0.14),
              piece="panel mouldings")
        # Brass ring knockers & door studs
        m.add(sw.GOLD, *g.torus((xm - sx * 0.06, d * 0.30, th + (door_top - th) * 0.48),
                                (0.0, 1.0, 0.0), 0.055, 0.012, n1=12, n2=6), piece="ring knockers")
        for rz in (th + 0.24, door_top - 0.24):
            for rx in (-0.12, 0.12):
                m.add(sw.GOLD, *g.cyl((xm + rx, d * 0.34, rz), (xm + rx, d * 0.29, rz), 0.020, 0.014, n=8),
                      piece="door studs")
    # Carved gilded openwork transom above door
    g.add_lattice(m, sw.GOLD, -hw + fr, hw - fr, door_top + 0.09, h - fr, d * 0.36, d * 0.52,
                  nx=6, nz=2, bar=0.024, style="star", piece="carved transom")


# =========================================================================== 69. Chinese party-wall gable end (five elements)
def _party_wall_gable(m: ds._Mesh, v):
    w, h, d, elem = v["width"], v["height"], v["depth"], int(round(v["element"]))
    hw = w / 2.0
    # Build the 2D silhouette of the five-element gable top (0=Gold, 1=Wood, 2=Water, 3=Fire, 4=Earth)
    if elem == 0:  # Gold: smooth rounded horseshoe/arch top
        ts = np.linspace(0.0, math.pi, 21)
        top = [(hw * math.cos(a), h * (0.28 + 0.72 * math.sin(a))) for a in ts]
    elif elem == 1:  # Wood: tall narrow parabolic arch with stepped shoulders
        ts = np.linspace(0.0, math.pi, 17)
        top = [(hw, h * 0.32), (hw * 0.58, h * 0.48)] + [
            (hw * 0.58 * math.cos(a), h * (0.48 + 0.52 * math.sin(a))) for a in ts
        ] + [(-hw * 0.58, h * 0.48), (-hw, h * 0.32)]
    elif elem == 2:  # Water: undulating three-wave cloud curve
        xs = np.linspace(hw, -hw, 29)
        top = [(x, h * (0.35 + 0.48 * math.cos(math.pi * x / w) + 0.18 * math.cos(3.0 * math.pi * x / w))) for x in xs]
    elif elem == 3:  # Fire: sharp stepped pointed flame crown
        top = [(hw, h * 0.22), (hw * 0.62, h * 0.56), (hw * 0.44, h * 0.44),
               (0.0, h), (-hw * 0.44, h * 0.44), (-hw * 0.62, h * 0.56), (-hw, h * 0.22)]
    else:  # Earth: monumental flat-topped stepped plateau (horse-head wall)
        top = [(hw, h * 0.36), (hw * 0.64, h * 0.36), (hw * 0.64, h * 0.68), (hw * 0.34, h * 0.68),
               (hw * 0.34, h), (-hw * 0.34, h), (-hw * 0.34, h * 0.68), (-hw * 0.64, h * 0.68),
               (-hw * 0.64, h * 0.36), (-hw, h * 0.36)]
    poly = orient(Polygon([(-hw, 0.0), (hw, 0.0)] + top).buffer(0), 1.0)
    g.add_poly_y(m, sw.LIME_WHITE, poly, -d, 0.0, piece="gable wall")
    # Moulded green glazed tile coping & recessed inner cream stucco border echoing the five-element contour
    coping = poly.buffer(0.09, join_style=2).difference(poly.buffer(-0.07, join_style=2)).intersection(
        sbox(-hw - 0.11, 0.14, hw + 0.11, h + 0.13))
    g.add_poly_y(m, sw.GLAZED_GREEN, coping, -d - 0.05, 0.0, piece="tiled coping")
    inner_band = poly.buffer(-0.18, join_style=2).difference(poly.buffer(-0.28, join_style=2)).intersection(
        sbox(-hw, 0.18, hw, h))
    if not inner_band.is_empty:
        g.add_poly_y(m, CREAM_PLASTER, inner_band, -d - 0.028, -d + 0.01, piece="border relief")
    # Base stringcourse ledge along bottom of gable
    m.add(CREAM_PLASTER, *g.box(-hw - 0.06, -d - 0.06, 0.0, hw + 0.06, 0.0, 0.14), piece="base moulding")
    # Decorative auspicious coin medallion & flanking plaster scroll wings in gable centre
    mr = min(hw * 0.24, h * 0.20)
    if mr > 0.08:
        m.add(sw.TERRACOTTA, *g.cyl((0.0, -d, h * 0.44), (0.0, -d - 0.05, h * 0.44), mr, mr * 0.88, n=16),
              piece="gable medallion")
        m.add(sw.GOLD, *g.torus((0.0, -d - 0.048, h * 0.44), (0, 1, 0), mr * 0.72, max(0.015, mr * 0.14), n1=14, n2=6),
              piece="medallion ring")
        for sx in (-1.0, 1.0):
            m.add(sw.GOLD, *g.cyl((sx * mr * 1.15, -d - 0.02, h * 0.44),
                                  (sx * min(hw * 0.62, mr * 2.4), -d - 0.02, h * 0.40),
                                  max(0.022, mr * 0.18), max(0.012, mr * 0.08), n=8), piece="scroll wings")


# =========================================================================== 70. Tajau dragon jar (heirloom)
def _tajau_jar(m: ds._Mesh, v):
    h, diam, lugs = v["height"], v["diameter"], int(round(v["lugs"]))
    r = diam / 2.0
    # Turned egg-shaped glazed brown stoneware jar with short neck & rolled lip
    prof = [(0.0, 0.0), (r * 0.56, 0.0), (r * 0.82, h * 0.22), (r * 1.0, h * 0.52),
            (r * 0.94, h * 0.72), (r * 0.54, h * 0.86), (r * 0.48, h * 0.92),
            (r * 0.60, h * 0.97), (r * 0.52, h), (0.0, h)]
    m.add(STONEWARE, *g.lathe(prof, n=24, cx=0.0, cy=0.0, cz=0.0), piece="jar body")
    # Shoulder loop lugs (4-6) around upper shoulder
    nl = max(4, min(6, lugs))
    for k in range(nl):
        ang = 2.0 * math.pi * k / nl
        ca, sa = math.cos(ang), math.sin(ang)
        m.add(STONEWARE, *g.torus((r * 0.80 * ca, r * 0.80 * sa, h * 0.78),
                                  (-sa, ca, 0.0), r * 0.10, max(0.012, r * 0.04), n1=10, n2=6), piece="shoulder lugs")
    # Raised coiling ochre/gold relief dragon wrapping around the jar belly
    ts = np.linspace(0.0, 1.0, 22)
    pts, rr = [], []
    for s in ts:
        ang = 1.8 * math.pi * s
        zz = h * (0.42 + 0.24 * math.sin(2.0 * math.pi * s) * 0.45 + 0.12 * s)
        # Approximate jar radius at this height
        jr = r * (0.94 + 0.07 * math.sin(math.pi * s))
        pts.append([jr * math.cos(ang), jr * math.sin(ang), zz])
        rr.append(max(0.012, r * (0.045 + 0.03 * math.sin(math.pi * s))))
    m.add(sw.GOLD, *g.pipe(pts, rr, n=8), piece="dragon relief")


# =========================================================================== 71. Eared window surround with keystone
def _eared_window_surround(m: ds._Mesh, v):
    w, h, d, jb = v["width"], v["height"], v["depth"], v["jamb_w"]
    hw = w / 2.0
    # Main moulded architrave frame with projecting top "ears" (y <= 0)
    outer = sbox(-hw, 0.0, hw, h)
    inner = sbox(-hw + jb, jb, hw - jb, h - jb)
    ears = sbox(-hw - jb * 0.55, h - jb * 1.45, hw + jb * 0.55, h)
    frame = outer.union(ears).difference(inner)
    g.add_poly_y(m, sw.LIME_WHITE, frame, -d * 0.72, 0.0, piece="architrave")
    # Raised stepped crown keystone at top centre
    kw = max(0.16, jb * 1.15)
    ks = Polygon([(-kw * 0.42, h - jb * 1.12), (kw * 0.42, h - jb * 1.12),
                  (kw * 0.62, h + jb * 0.45), (-kw * 0.62, h + jb * 0.45)])
    g.add_poly_y(m, CREAM_PLASTER, ks, -d, 0.0, piece="keystone")
    # Projecting moulded window sill + twin corbel console brackets below
    m.add(sw.LIME_WHITE, *g.box(-hw - jb * 0.4, -d, -0.06, hw + jb * 0.4, 0.0, jb * 0.65), piece="sill")
    for sx in (-1.0, 1.0):
        cx = sx * (hw - jb * 0.55)
        m.add(CREAM_PLASTER, *g.box(cx - jb * 0.45, -d * 0.85, -jb * 1.35, cx + jb * 0.45, 0.0, -0.06),
              piece="sill corbels")


# =========================================================================== 72. Kelong stilt fishing platform
def _kelong_platform(m: ds._Mesh, v):
    w, h, wing_l = v["width"], v["height"], v["wing_len"]
    hw = w / 2.0
    # Grid of tall driven timber stilt poles standing out of water with X-bracing
    nx = max(3, int(round(w / 2.0)) + 1)
    xs = np.linspace(-hw, hw, nx)
    ys = np.linspace(-hw, hw, nx)
    for x in xs:
        for y in ys:
            m.add(sw.BELIAN, *g.cyl((x, y, 0.0), (x, y, h + 0.10), 0.075, 0.065, n=8), piece="stilt piles")
    # Diagonal X-bracing along outer faces
    for sy in (-1.0, 1.0):
        m.add(sw.BELIAN, *g.cyl((-hw, sy * hw, 0.4), (hw, sy * hw, h - 0.15), 0.045, n=6), piece="bracing")
        m.add(sw.BELIAN, *g.cyl((hw, sy * hw, 0.4), (-hw, sy * hw, h - 0.15), 0.045, n=6), piece="bracing")
    # Slatted timber platform deck
    m.add(sw.TIMBER_LIGHT, *g.box(-hw - 0.2, -hw - 0.2, h, hw + 0.2, hw + 0.2, h + 0.12), piece="deck")
    # Small timber/atap fisherman's hut on back half of deck
    hut_w, hut_d, hut_h = w * 0.55, w * 0.44, 2.2
    hy0 = hw * 0.05
    m.add(sw.BARK, *g.box(-hut_w / 2, hy0, h + 0.12, hut_w / 2, hy0 + hut_d, h + 0.12 + hut_h), piece="hut walls")
    g.add_gable_roof(m, sw.ATAP, 0.0, hy0 + hut_d * 0.5, h + 0.12 + hut_h, hut_w, hut_d, 28.0,
                     thick=0.09, overhang=0.35, ridge_along_x=True, piece="hut roof")
    # Extending V-shaped fish-trap leader stake wings out into the water (-y)
    n_st = max(4, int(round(wing_l / 1.4)))
    for sx in (-1.0, 1.0):
        for k in range(1, n_st + 1):
            frac = k / n_st
            px = sx * (hw * 0.5 + wing_l * 0.45 * frac)
            py = -hw - wing_l * frac
            m.add(sw.BAMBOO, *g.cyl((px, py, 0.0), (px, py, h * 0.85), 0.055, 0.045, n=6), piece="leader stakes")
        # Horizontal tie rails along V-wings
        p0 = (sx * hw * 0.5, -hw, h * 0.65)
        p1 = (sx * (hw * 0.5 + wing_l * 0.45), -hw - wing_l, h * 0.65)
        m.add(sw.BAMBOO, *g.cyl(p0, p1, 0.04, n=6), piece="wing rails")


# =========================================================================== 73. Sampan
def _sampan(m: ds._Mesh, v):
    L, w, canopy = v["length"], v["width"], int(round(v["canopy"]))
    hl, hw = L / 2.0, w / 2.0
    h = min(0.68, w * 0.48)
    # Lofted flat-bottomed flared plank hull tapering to pointed upturned bow & stern
    xs = np.linspace(-hl, hl, 15)
    rings = []
    for x in xs:
        u = abs(x) / hl
        bf = max(0.06, (1.0 - u ** 2.2))
        sheer = h * (0.32 * (u ** 2.4))
        w_bot = hw * 0.62 * bf
        w_top = hw * bf
        z_bot = sheer * 0.85
        z_top = h + sheer
        rings.append(np.array([
            [x, -w_bot, z_bot], [x, w_bot, z_bot],
            [x, w_top, z_top], [x, w_top * 0.84, z_top],
            [x, w_bot * 0.86, z_bot + 0.07], [x, -w_bot * 0.86, z_bot + 0.07],
            [x, -w_top * 0.84, z_top], [x, -w_top, z_top],
        ], float))
    m.add(sw.TIMBER_LIGHT, *g.loft(rings, closed=False), piece="hull")
    # Painted red gunwale rubbing strakes & auspicious painted prow eye medallions
    for sy in (-1.0, 1.0):
        g_pts = []
        for x in xs:
            u = abs(x) / hl
            w_top = hw * max(0.06, (1.0 - u ** 2.2))
            z_top = h + h * (0.32 * (u ** 2.4))
            g_pts.append([x, sy * (w_top + 0.015), z_top - 0.03])
        m.add(sw.LACQUER_RED, *g.pipe(g_pts, 0.025, n=6), piece="gunwale strakes")
        # Auspicious boat eyes painted on bow flanks (+x)
        ex = hl * 0.72
        eu = abs(ex) / hl
        ey = sy * hw * max(0.06, (1.0 - eu ** 2.2)) * 0.94
        ez = h * 0.76 + h * 0.32 * (eu ** 2.4)
        m.add(sw.LIME_WHITE, *g.cyl((ex, ey, ez), (ex, ey + sy * 0.03, ez), 0.065, 0.055, n=10), piece="bow eyes")
        m.add(sw.GOLD, *g.cyl((ex, ey + sy * 0.025, ez), (ex, ey + sy * 0.042, ez), 0.032, 0.025, n=8),
              piece="eye pupils")
    # Internal wooden deck floorboards, transverse hull ribs & 3 thwart bench seats
    m.add(sw.BELIAN, *g.box(-hl * 0.62, -hw * 0.44, 0.09, hl * 0.62, hw * 0.44, 0.13), piece="floorboards")
    for frac in (-0.42, -0.18, 0.06, 0.30, 0.48):
        rx = frac * hl * 1.4
        ru = min(0.92, abs(rx) / hl)
        rw = hw * (1.0 - ru ** 2.2) * 0.80
        m.add(sw.BELIAN, *g.box(rx - 0.025, -rw * 0.65, 0.11, rx + 0.025, rw * 0.65, 0.18), piece="hull ribs")
    for frac in (-0.36, 0.0, 0.36):
        tx = frac * L
        tw = hw * (1.0 - abs(frac * 2.0) ** 2.2) * 0.88
        m.add(sw.BELIAN, *g.box(tx - 0.14, -tw, h * 0.72, tx + 0.14, tw, h * 0.79), piece="thwarts")
    # Sculpted upturned bow & stern stemposts
    for sx in (-1.0, 1.0):
        m.add(sw.LACQUER_RED, *g.cyl((sx * hl * 0.96, 0.0, h * 1.24), (sx * hl * 1.02, 0.0, h * 1.56),
                                     0.04, 0.018, n=8), piece="stem posts")
    # Wooden steering oar with paddle blade resting across stern
    m.add(sw.BELIAN, *g.cyl((-hl * 0.92, -hw * 0.30, h * 1.15), (hl * 0.25, hw * 0.30, h * 0.82), 0.025, 0.02, n=8),
          piece="oar")
    m.add(sw.BELIAN, *g.obox((-hl * 0.88, -hw * 0.28, h * 1.13), (0.20, 0.08, -0.05),
                             (0.02, 0.075, 0.02), (0.01, -0.01, 0.012)), piece="oar")
    # Optional curved woven bamboo/atap arched sun canopy (kajang) with arched bamboo ribs over midships
    if canopy:
        cx0, cx1 = -hl * 0.34, hl * 0.28
        ang_s = np.linspace(0.0, math.pi, 15)
        outer_arc = [(hw * 0.96 * math.cos(a), h * 0.96 + hw * 0.74 * math.sin(a)) for a in ang_s]
        inner_arc = [(hw * 0.88 * math.cos(a), h * 0.96 + hw * 0.66 * math.sin(a)) for a in reversed(ang_s)]
        g.add_poly_x(m, sw.ATAP, orient(Polygon(outer_arc + inner_arc).buffer(0), 1.0), cx0, cx1, piece="sun canopy")
        for rx in np.linspace(cx0 + 0.04, cx1 - 0.04, 4):
            h_pts = [[rx, hw * 0.97 * math.cos(a), h * 0.96 + hw * 0.75 * math.sin(a)] for a in ang_s]
            m.add(sw.BAMBOO, *g.pipe(h_pts, 0.022, n=6), piece="canopy hoops")


# =========================================================================== 74. River landing jetty on piles (pengkalan)
def _river_jetty(m: ds._Mesh, v):
    L, w, h, bays = v["length"], v["width"], v["height"], int(round(v["bays"]))
    hl, hw = L / 2.0, w / 2.0
    nb = max(2, bays)
    # Driven belian piles, cross-bracing & bearers along length
    for i in range(nb + 1):
        py = -hl + L * i / nb
        for sx in (-1.0, 1.0):
            px = sx * (hw - 0.12)
            m.add(sw.BELIAN, *g.cyl((px, py, 0.0), (px, py, h - 0.06), 0.10, 0.09, n=8), piece="piles")
        # Cross bearer beam under deck
        m.add(sw.BELIAN, *g.box(-hw - 0.08, py - 0.07, h - 0.22, hw + 0.08, py + 0.07, h - 0.06), piece="bearers")
        # Diagonal X-brace on each bent
        m.add(sw.BELIAN, *g.cyl((-hw + 0.12, py, 0.35), (hw - 0.12, py, h - 0.25), 0.045, n=6), piece="bracing")
        m.add(sw.BELIAN, *g.cyl((hw - 0.12, py, 0.35), (-hw + 0.12, py, h - 0.25), 0.045, n=6), piece="bracing")
    # Plank walkway deck + widened end landing platform
    m.add(sw.TIMBER_LIGHT, *g.box(-hw, -hl, h - 0.06, hw, hl, h), piece="deck planks")
    m.add(sw.TIMBER_LIGHT, *g.box(-hw * 1.45, hl - 1.2, h - 0.06, hw * 1.45, hl + 0.8, h), piece="landing head")
    # Extra corner piles & mooring bollards on landing head
    for sx in (-1.0, 1.0):
        bx = sx * (hw * 1.32)
        m.add(sw.BELIAN, *g.cyl((bx, hl + 0.65, 0.0), (bx, hl + 0.65, h + 0.45), 0.11, 0.10, n=10), piece="bollards")
        # Low timber handrail along one/both edges of walkway
        m.add(sw.BELIAN, *g.cyl((sx * (hw - 0.06), -hl, h + 0.88), (sx * (hw - 0.06), hl - 1.2, h + 0.88),
                                0.035, n=8), piece="handrails")
        for i in range(nb):
            py = -hl + (L - 1.2) * i / max(1, nb - 1)
            m.add(sw.BELIAN, *g.cyl((sx * (hw - 0.06), py, h), (sx * (hw - 0.06), py, h + 0.90), 0.04, n=8),
                  piece="rail posts")


# =========================================================================== 75. Pepper garden with belian poles
def _pepper_garden(m: ds._Mesh, v):
    cols, rows, sp, pole_h = int(round(v["cols"])), int(round(v["rows"])), v["spacing"], v["pole_h"]
    nc, nr = max(2, cols), max(2, rows)
    tot_x = (nc - 1) * sp + 1.6
    tot_y = (nr - 1) * sp + 1.6
    # Raised terraced soil plot base
    m.add(ds.SOIL, *g.box(-tot_x / 2, -tot_y / 2, 0.0, tot_x / 2, tot_y / 2, 0.18), piece="earth bed")
    # Grid of tapered belian poles each wrapped by a dense climbing Sarawak pepper vine
    for c in range(nc):
        px = -((nc - 1) * sp) / 2.0 + c * sp
        for r in range(nr):
            py = -((nr - 1) * sp) / 2.0 + r * sp
            # Small soil mound around base of vine
            m.add(ds.SOIL, *g.cyl((px, py, 0.18), (px, py, 0.34), 0.38, 0.18, n=8), piece="mounds")
            # Tapered belian support pole
            m.add(sw.BELIAN, *g.cyl((px, py, 0.18), (px, py, 0.18 + pole_h), 0.055, 0.040, n=8), piece="belian poles")
            # Dense layered climbing pepper vine foliage wrapping the pole
            vh = pole_h * 0.86
            prof = [(0.0, 0.0), (0.28, 0.0), (0.38, vh * 0.25), (0.34, vh * 0.55),
                    (0.36, vh * 0.80), (0.22, vh * 0.96), (0.0, vh)]
            m.add(ds.LEAF_DARK if (c + r) % 2 == 0 else ds.LEAF,
                  *g.lathe(prof, n=10, cx=px, cy=py, cz=0.30),
                  piece="pepper vines" if (c + r) % 2 == 0 else "light vines")


# =========================================================================== 76. Rubber sheet smokehouse (rumah salai)
def _rubber_smokehouse(m: ds._Mesh, v):
    w, d, h, levels = v["width"], v["depth"], v["height"], int(round(v["levels"]))
    hw, hd = w / 2.0, d / 2.0
    # Brick/granite firebox base with stoking door & side smoke chimney
    fb_h = 0.85
    m.add(sw.TERRACOTTA, *g.box(-hw, -hd, 0.0, hw, hd, fb_h), piece="firebox base")
    m.add(sw.CAST_IRON, *g.box(-0.34, -hd - 0.04, 0.08, 0.34, -hd + 0.02, 0.65), piece="firebox door")
    # Upper timber/zinc drying chamber walls (open front shutter bay showing hanging sheets)
    wt = 0.10
    m.add(sw.BELIAN, *g.box(-hw, hd - wt, fb_h, hw, hd, h), piece="chamber walls")
    m.add(sw.BELIAN, *g.box(-hw, -hd, fb_h, -hw + wt, hd, h), piece="chamber walls")
    m.add(sw.BELIAN, *g.box(hw - wt, -hd, fb_h, hw, hd, h), piece="chamber walls")
    # Front wall flanking an inspection opening so the hanging rubber sheets read clearly
    m.add(sw.BELIAN, *g.box(-hw, -hd, fb_h, -hw * 0.55, -hd + wt, h), piece="front piers")
    m.add(sw.BELIAN, *g.box(hw * 0.55, -hd, fb_h, hw, -hd + wt, h), piece="front piers")
    m.add(sw.BELIAN, *g.box(-hw * 0.55, -hd, h - 0.35, hw * 0.55, -hd + wt, h), piece="front lintel")
    # Interior horizontal timber drying poles carrying rows of hanging amber rubber sheets
    nl = max(2, min(5, levels))
    dz = (h - fb_h - 0.55) / nl
    for k in range(nl):
        pz = fb_h + 0.42 + k * dz
        for py in (-hd * 0.45, 0.0, hd * 0.45):
            m.add(sw.BAMBOO, *g.cyl((-hw + wt, py, pz), (hw - wt, py, pz), 0.025, n=6), piece="drying poles")
            # Hanging smoked amber rubber sheets draped over each pole
            for s_idx in range(3):
                sx = -hw * 0.52 + hw * 0.52 * s_idx
                m.add(RUBBER_AMBER, *g.box(sx - 0.18, py - 0.03, pz - dz * 0.68, sx + 0.18, py + 0.03, pz),
                      piece="rubber sheets")
    # Corrugated zinc gable roof + raised ridge smoke vent cap
    top_z = g.add_gable_roof(m, ZINC_GREY, 0.0, 0.0, h, w, d, 30.0, thick=0.09, overhang=0.35,
                             ridge_along_x=True, piece="zinc roof")
    m.add(ZINC_GREY, *g.box(-hw * 0.55, -0.22, top_z - 0.04, hw * 0.55, 0.22, top_z + 0.32), piece="smoke vent")


DESIGNS = (
    ds.Design("cn_red_lantern", KIND, "Red lantern", "ground",
              "A ribbed oval red silk Chinese lantern with gold caps, tassel and optional scrolled iron bracket.",
              (_P("diameter", "Diameter", 0.52, 0.25, 1.4, 0.05), _P("ribs", "Lantern ribs", 12, 6, 20, 2, "", 0),
               _P("bracket", "Iron bracket (0/1)", 1, 0, 1, 1, "", 0))),
    ds.Design("cn_altar_table", KIND, "Altar table", "ground",
              "A carved red-lacquer Chinese ancestral altar table with upturned scroll ends, gilded apron and offering table.",
              (_P("width", "Width", 2.4, 1.2, 5.0, 0.2), _P("height", "Height", 1.15, 0.9, 1.45, 0.05),
               _P("depth", "Depth", 0.72, 0.45, 1.3, 0.05), _P("lower_table", "Lower table (0/1)", 1, 0, 1, 1, "", 0))),
    ds.Design("cn_signboard", KIND, "Name signboard", "facade",
              "A horizontal gilded Chinese temple name board or shop signboard with carved border and raised characters.",
              (_P("width", "Width", 2.4, 1.0, 5.0, 0.2), _P("height", "Height", 0.78, 0.35, 1.5, 0.05),
               _P("depth", "Thickness", 0.09, 0.05, 0.16, 0.01), _P("chars", "Characters", 4, 2, 6, 1, "", 0))),
    ds.Design("cn_couplet_boards", KIND, "Couplet boards", "facade",
              "A pair of tall vertical red-and-gold Chinese doorway couplet boards with gilded calligraphy columns.",
              (_P("width", "Total span", 1.8, 1.0, 4.0, 0.1), _P("height", "Board height", 2.4, 1.2, 4.2, 0.1),
               _P("board_w", "Board width", 0.30, 0.18, 0.55, 0.02), _P("depth", "Thickness", 0.07, 0.04, 0.14, 0.01))),
    ds.Design("cn_opera_stage", KIND, "Opera stage", "ground",
              "A raised open-sided Chinese temple opera stage with red columns, carved backdrop screen and swallowtail roof.",
              (_P("width", "Width", 8.0, 4.5, 15.0, 0.5), _P("depth", "Depth", 5.5, 3.5, 9.5, 0.5),
               _P("stage_h", "Stage height", 1.2, 0.6, 2.2, 0.1), _P("roof_h", "Roof height", 5.2, 3.6, 8.5, 0.2))),
    ds.Design("cn_sparrow_brace", KIND, "Sparrow brace", "facade",
              "A pair of gilded openwork Chinese sparrow braces tucked under a red timber beam at column junctions.",
              (_P("width", "Total span", 1.4, 0.8, 3.0, 0.1), _P("height", "Brace height", 0.72, 0.35, 1.4, 0.05),
               _P("depth", "Thickness", 0.14, 0.08, 0.25, 0.02))),
    ds.Design("cn_dougong_bracket", KIND, "Dougong set", "ground",
              "An interlocking multi-tier Chinese dougong bracket cluster of curved arms and bearing blocks on a column head.",
              (_P("width", "Span width", 1.4, 0.8, 2.8, 0.1), _P("height", "Height", 1.05, 0.6, 1.6, 0.05),
               _P("tiers", "Bracket tiers", 3, 1, 5, 1, "", 0))),
    ds.Design("cn_stacked_beam_truss", KIND, "Stacked beam truss", "ground",
              "An exposed Chinese tai liang timber hall truss with stacked beams, melon struts, purlins and drop posts.",
              (_P("span", "Hall span", 7.0, 4.0, 14.0, 0.5), _P("height", "Total height", 5.2, 3.5, 8.5, 0.2),
               _P("tiers", "Beam tiers", 3, 2, 5, 1, "", 0))),
    ds.Design("cn_rainwater_downpipe", KIND, "Cast-iron downpipe", "facade",
              "An ornamental shophouse cast-iron rainwater hopper head with crest plaque, round pipe, collars and shoe.",
              (_P("width", "Header width", 0.8, 0.4, 1.4, 0.05), _P("height", "Pipe height", 3.6, 1.8, 8.0, 0.2),
               _P("pipe_d", "Pipe diameter", 0.12, 0.075, 0.20, 0.01))),
    ds.Design("cn_timber_shophouse_row", KIND, "Timber shophouses", "ground",
              "A row of pre-concrete two-storey Sarawak timber shophouses with five-foot-way posts, shutters and tile roof.",
              (_P("units", "Shop units", 3, 1, 6, 1, "", 0), _P("unit_w", "Bay width", 4.8, 3.5, 6.5, 0.2),
               _P("depth", "Depth", 10.0, 7.0, 18.0, 0.5), _P("floor_h", "Floor height", 3.2, 2.6, 4.2, 0.1))),
    ds.Design("cn_shophouse_door", KIND, "Shophouse door", "wall",
              "A traditional Chinese shophouse double main door with raised stone threshold, studded leaves and carved transom.",
              (_P("width", "Width", 1.6, 1.1, 2.4, 0.1), _P("height", "Height", 2.6, 2.0, 3.4, 0.1),
               _P("depth", "Push in", 0.3, 0.18, 0.5, 0.02), _P("threshold", "Threshold", 0.18, 0.05, 0.35, 0.02))),
    ds.Design("cn_party_wall_gable", KIND, "Five-element gable", "facade",
              "A Chinese party-wall gable crown shaped in one of the five traditional element silhouettes with tiled coping.",
              (_P("width", "Wall span", 5.0, 2.4, 12.0, 0.2), _P("height", "Crown rise", 2.0, 0.8, 4.0, 0.1),
               _P("depth", "Thickness", 0.34, 0.2, 0.6, 0.02),
               _P("element", "Element (0-4)", 4, 0, 4, 1, "", 0))),
    ds.Design("cn_tajau_jar", KIND, "Tajau jar", "ground",
              "An heirloom glazed stoneware Chinese tajau dragon jar with rolled lip, shoulder lugs and coiling dragon.",
              (_P("height", "Height", 0.82, 0.3, 1.3, 0.05), _P("diameter", "Diameter", 0.52, 0.24, 0.85, 0.04),
               _P("lugs", "Shoulder lugs", 6, 4, 6, 2, "", 0))),
    ds.Design("cn_eared_window_surround", KIND, "Eared surround", "facade",
              "A Straits shophouse moulded plaster window surround with projecting eared corners, keystone and sill corbels.",
              (_P("width", "Width", 1.4, 0.8, 2.4, 0.1), _P("height", "Height", 2.0, 1.0, 3.2, 0.1),
               _P("depth", "Projection", 0.14, 0.06, 0.26, 0.02), _P("jamb_w", "Jamb width", 0.18, 0.1, 0.32, 0.02))),
    ds.Design("cn_kelong_platform", KIND, "Kelong fishery", "ground",
              "An offshore Chinese kelong stilt fishing platform with cross-braced piles, atap hut and V-shaped stake wings.",
              (_P("width", "Platform width", 6.5, 4.0, 12.0, 0.5), _P("height", "Deck height", 3.5, 2.0, 6.5, 0.2),
               _P("wing_len", "Leader wing", 7.0, 3.0, 18.0, 1.0))),
    ds.Design("cn_sampan", KIND, "Chinese sampan", "ground",
              "A flat-bottomed Sarawak Chinese river sampan with upturned pointed ends, thwarts, oar and arched atap canopy.",
              (_P("length", "Length", 4.8, 3.0, 8.0, 0.2), _P("width", "Beam width", 1.2, 0.8, 1.7, 0.1),
               _P("canopy", "Sun canopy (0/1)", 1, 0, 1, 1, "", 0))),
    ds.Design("cn_river_jetty", KIND, "River jetty", "ground",
              "A Sarawak pengkalan timber landing jetty on driven belian piles with X-bracing, mooring bollards and rail.",
              (_P("length", "Length", 10.0, 4.0, 28.0, 1.0), _P("width", "Deck width", 2.0, 1.2, 4.0, 0.2),
               _P("height", "Deck height", 2.2, 1.0, 4.0, 0.2), _P("bays", "Pile bents", 4, 2, 10, 1, "", 0))),
    ds.Design("cn_pepper_garden", KIND, "Pepper garden", "ground",
              "A Sarawak Chinese pepper farm terrace with a grid of tapered belian poles wrapped in climbing pepper vines.",
              (_P("cols", "Columns", 3, 2, 6, 1, "", 0), _P("rows", "Rows", 3, 2, 6, 1, "", 0),
               _P("spacing", "Pole spacing", 2.0, 1.6, 2.6, 0.1), _P("pole_h", "Pole height", 3.0, 2.2, 4.0, 0.2))),
    ds.Design("cn_rubber_smokehouse", KIND, "Rubber smokehouse", "ground",
              "A Sarawak Chinese rumah salai rubber smokehouse with brick firebox, zinc gable roof and hanging rubber sheets.",
              (_P("width", "Width", 3.0, 2.0, 4.5, 0.2), _P("depth", "Depth", 3.0, 2.0, 4.5, 0.2),
               _P("height", "Eave height", 3.4, 2.6, 4.8, 0.2), _P("levels", "Drying racks", 3, 2, 5, 1, "", 0))),
)

BUILDERS = {
    "cn_red_lantern": _red_lantern,
    "cn_altar_table": _altar_table,
    "cn_signboard": _signboard,
    "cn_couplet_boards": _couplet_boards,
    "cn_opera_stage": _opera_stage,
    "cn_sparrow_brace": _sparrow_brace,
    "cn_dougong_bracket": _dougong_bracket,
    "cn_stacked_beam_truss": _stacked_beam_truss,
    "cn_rainwater_downpipe": _rainwater_downpipe,
    "cn_timber_shophouse_row": _timber_shophouse_row,
    "cn_shophouse_door": _shophouse_door,
    "cn_party_wall_gable": _party_wall_gable,
    "cn_tajau_jar": _tajau_jar,
    "cn_eared_window_surround": _eared_window_surround,
    "cn_kelong_platform": _kelong_platform,
    "cn_sampan": _sampan,
    "cn_river_jetty": _river_jetty,
    "cn_pepper_garden": _pepper_garden,
    "cn_rubber_smokehouse": _rubber_smokehouse,
}

sw.register(
    DESIGNS,
    BUILDERS,
    doorlike=("cn_shophouse_door",),
    words=WORDS,
)
