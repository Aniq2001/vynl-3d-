"""Colonial pieces, part 1 of the Sarawak design library (items 1-20 of the Colonial catalogue):
corner quoins, ornamental spear-top iron gate, coffered ceiling, roof cupola, voussoir arched window,
cast-iron verandah column with lace brackets, post office counter with brass grilles, wall clock face,
courtroom bench and dock, Corinthian column, grand portico, urn/ball finial, rooftop belvedere,
colonial flagstaff with yardarm, lighthouse with lantern room, Brooke fort keep, Brooke timber
blockhouse, memorial obelisk, corner bartizan turret, and colonial baroque clock tower.

Built like the rest of designs.py: closed, outward-facing meshes gathered by colour and descriptive
piece name; x across, y away from the front (y <= 0 for facade pieces, y >= 0 into the wall for
wall pieces), z up from the bottom middle."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon, box as sbox
from shapely.geometry.polygon import orient

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
KIND = "Colonial"

LIME = sw.LIME_WHITE
GRANITE = sw.GRANITE
STONE = ds.STONE
PLASTER = ds.PLASTER
IRON = sw.CAST_IRON
BELIAN = sw.BELIAN
TIMBER = sw.TIMBER_LIGHT
WOOD = ds.WOOD
COPPER = sw.COPPER
GOLD = sw.GOLD
BRASS = ds.BRASS
TILE = sw.TERRACOTTA
GLASS = ds.GLASS
LIGHT = ds.LIGHT
DARK = ds.DARK
RED = sw.LACQUER_RED
YELLOW = sw.MOTIF_YELLOW
BLACK = sw.MOTIF_BLACK
GREEN = sw.GLAZED_GREEN


# =========================================================================== shared helpers
def _add_ogee_dome(m: ds._Mesh, col, r: float, h: float, z0: float, n: int = 20,
                   ribs: int = 0, rib_col=None, piece: str = "dome"):
    """Closed colonial baroque ogee dome with strictly positive interior radii (zero degenerate poles)."""
    ts = np.linspace(0.0, 1.0, 15)
    prof = [(0.0, 0.0)]
    for t in ts[:-1]:
        # smooth S-curve: swells slightly near bottom, inflects inward gracefully to apex
        u = 1.0 - t
        rad = r * (0.62 * (u ** 0.72) + 0.38 * (u ** 2.2) + 0.14 * math.sin(math.pi * t) * u)
        prof.append((max(0.02 * r, rad), h * t))
    prof.append((0.0, h))
    m.add(col, *g.lathe(prof, n=n, cz=z0), piece=piece)
    if ribs > 0:
        rc = rib_col or col
        rib_r = max(0.015, r * 0.032)
        p_arr = np.asarray(prof[1:-1], float)
        for k in range(int(ribs)):
            ang = 2.0 * math.pi * k / int(ribs)
            ca, sa = math.cos(ang), math.sin(ang)
            pts = np.column_stack([p_arr[:, 0] * ca, p_arr[:, 0] * sa, z0 + p_arr[:, 1]])
            m.add(rc, *g.pipe(pts, rib_r, n=6), piece=piece + " ribs")


def _chamfer_box(x0, y0, z0, x1, y1, z1, bevel=0.02):
    """Closed box with a chamfered front face (y = y0) protruding forward from back (y = y1)."""
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    z0, z1 = sorted((float(z0), float(z1)))
    b = min(float(bevel), (x1 - x0) * 0.25, (z1 - z0) * 0.25, (y1 - y0) * 0.45)
    if b < 1e-4:
        return g.box(x0, y0, z0, x1, y1, z1)
    r_back = np.array([
        [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1],
    ], float)
    r_mid = np.array([
        [x0, y0 + b, z0], [x1, y0 + b, z0], [x1, y0 + b, z1], [x0, y0 + b, z1],
    ], float)
    r_front = np.array([
        [x0 + b, y0, z0 + b], [x1 - b, y0, z0 + b], [x1 - b, y0, z1 - b], [x0 + b, y0, z1 - b],
    ], float)
    return g.loft([r_back, r_mid, r_front], closed=False)


def _add_clock_dial(m: ds._Mesh, cx: float, cy: float, cz: float, r: float,
                    facing: str, hour: int = 10, minute: int = 10,
                    bezel_piece="clock bezel", dial_piece="clock dial",
                    marks_piece="hour marks", hands_piece="clock hands"):
    """Add a 3D clock dial on one of four cardinal faces: '-y', '+y', '-x', '+x'."""
    t_bezel = max(0.03, r * 0.14)
    t_face = max(0.015, r * 0.06)
    axis_map = {
        "-y": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),
        "+y": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
        "-x": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])),
        "+x": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
    }
    ex, ez, en = axis_map[facing]
    c = np.array([cx, cy, cz], float)

    # backing dial disc
    m.add(PLASTER, *g.cyl(c, c + en * t_face, r * 0.94, n=20), piece=dial_piece)
    # outer torus bezel ring
    m.add(IRON, *g.torus(c + en * (t_bezel * 0.5), en, r * 0.96, t_bezel * 0.5, n1=24, n2=8),
          piece=bezel_piece)
    # 12 hour markers
    for k in range(12):
        ang = math.pi / 2.0 - k * (2.0 * math.pi / 12.0)
        ux, uz = math.cos(ang), math.sin(ang)
        major = (k % 3 == 0)
        mlen = r * (0.19 if major else 0.13)
        mw = max(0.008, r * (0.042 if major else 0.024))
        rad_dir = ux * ex + uz * ez
        tan_dir = -uz * ex + ux * ez
        mc = c + en * (t_face + 0.01) + rad_dir * (r * 0.74)
        m.add(BLACK, *g.obox(mc, rad_dir * (mlen * 0.5), tan_dir * (mw * 0.5), en * 0.012),
              piece=marks_piece)
    # hands
    m_ang = math.pi / 2.0 - (minute / 60.0) * 2.0 * math.pi
    h_ang = math.pi / 2.0 - ((hour % 12 + minute / 60.0) / 12.0) * 2.0 * math.pi
    for ang, frac, hw, off in ((h_ang, 0.50, 0.045, 0.022), (m_ang, 0.74, 0.030, 0.036)):
        hdir = math.cos(ang) * ex + math.sin(ang) * ez
        tdir = -math.sin(ang) * ex + math.cos(ang) * ez
        hc = c + en * (t_face + off) + hdir * (r * frac * 0.42)
        m.add(BRASS, *g.obox(hc, hdir * (r * frac * 0.52), tdir * max(0.008, r * hw), en * 0.009),
              piece=hands_piece)
    m.add(BRASS, *g.cyl(c + en * t_face, c + en * (t_face + 0.055), max(0.02, r * 0.075), n=10),
          piece=hands_piece)


def _add_scroll_bracket(m: ds._Mesh, col, x: float, y: float, z_top: float,
                        dx: float, dy: float, drop: float, r: float = 0.018,
                        piece: str = "brackets"):
    """Pierced Victorian cast-iron scroll bracket in plane spanned by (dx, dy) and -z."""
    dir_xy = np.array([dx, dy, 0.0], float)
    L = float(np.linalg.norm(dir_xy))
    if L < 0.05 or drop < 0.05:
        return
    u = dir_xy / L
    p0 = np.array([x, y, z_top], float)
    # top and side frame bars
    m.add(col, *g.cyl(p0, p0 + u * L, r, n=8), piece=piece)
    m.add(col, *g.cyl(p0, p0 - np.array([0, 0, drop]), r, n=8), piece=piece)
    # concave main diagonal arch curve
    ts = np.linspace(0.0, 1.0, 9)
    arc = [p0 + u * (L * (1.0 - math.cos(t * math.pi / 2.0))) - np.array([0, 0, drop * (1.0 - math.sin(t * math.pi / 2.0))])
           for t in ts]
    m.add(col, *g.pipe(arc, r * 0.9, n=8), piece=piece)
    # central decorative ring + two inner scroll curls
    c_mid = p0 + u * (L * 0.34) - np.array([0, 0, drop * 0.34])
    normal = np.cross(u, np.array([0.0, 0.0, 1.0]))
    rr = min(L, drop) * 0.16
    if rr > 0.025:
        m.add(col, *g.torus(c_mid, normal, rr, r * 0.7, n1=14, n2=6), piece=piece)
        m.add(col, *g.torus(p0 + u * (L * 0.68) - np.array([0, 0, drop * 0.16]), normal, rr * 0.55, r * 0.65,
                            n1=10, n2=6), piece=piece)
        m.add(col, *g.torus(p0 + u * (L * 0.16) - np.array([0, 0, drop * 0.68]), normal, rr * 0.55, r * 0.65,
                            n1=10, n2=6), piece=piece)


# =========================================================================== 1. Corner quoins & banded rustication
def _corner_quoins(m: ds._Mesh, v):
    w, h, ch, rel = v["width"], v["height"], v["course"], v["relief"]
    hw = w / 2.0
    back_t = max(0.02, rel * 0.35)
    # backing mortar plaster face flush at y = 0
    m.add(LIME, *g.box(-hw, -back_t, 0.0, hw, 0.0, h), piece="backing")
    # moulded base plinth & top cornice (all y <= 0)
    plinth_h = min(0.32, h * 0.12)
    m.add(GRANITE, *g.box(-hw, -(back_t + rel * 1.15), 0.0, hw, 0.0, plinth_h), piece="plinth")
    corn_h = min(0.22, h * 0.08)
    m.add(STONE, *g.box(-hw, -(back_t + rel * 1.25), h - corn_h, hw, 0.0, h), piece="cornice")
    # banded rustication lower courses + alternating long/short quoins above
    z0, z1 = plinth_h + 0.02, h - corn_h - 0.02
    n_courses = max(3, int(round((z1 - z0) / ch)))
    step_z = (z1 - z0) / n_courses
    gap = min(0.03, step_z * 0.12)
    band_courses = max(1, n_courses // 3)
    for i in range(n_courses):
        za = z0 + i * step_z + gap * 0.5
        zb = z0 + (i + 1) * step_z - gap * 0.5
        if i < band_courses:
            # continuous horizontal rusticated ashlar band broken into 2-3 blocks
            n_blk = 2 if (i % 2 == 0) else 3
            bw = w / n_blk
            for b in range(n_blk):
                xa = -hw + b * bw + (gap * 0.5 if b > 0 else 0.0)
                xb = -hw + (b + 1) * bw - (gap * 0.5 if b < n_blk - 1 else 0.0)
                m.add(GRANITE, *_chamfer_box(xa, -(back_t + rel), za, xb, -back_t, zb, bevel=min(0.025, rel * 0.35)),
                      piece="rustication")
        else:
            # alternating long & short corner quoins on left and right edges
            is_long = ((i - band_courses) % 2 == 0)
            qlen = w * (0.42 if is_long else 0.28)
            m.add(STONE, *_chamfer_box(-hw, -(back_t + rel), za, -hw + qlen, -back_t, zb, bevel=min(0.025, rel * 0.35)),
                  piece="quoins")
            m.add(STONE, *_chamfer_box(hw - qlen, -(back_t + rel), za, hw, -back_t, zb, bevel=min(0.025, rel * 0.35)),
                  piece="quoins")
    # string course separating banded rustication from quoins
    z_str = z0 + band_courses * step_z
    m.add(STONE, *g.box(-hw, -(back_t + rel * 1.1), z_str - 0.035, hw, -back_t, z_str + 0.035),
          piece="string course")


# =========================================================================== 2. Ornamental iron gate with spear tops & piers
def _iron_gate(m: ds._Mesh, v):
    w, h, sp, pw = v["width"], v["height"], v["spacing"], v["pier"]
    pier_h = h + 0.45
    hw = w / 2.0
    # two masonry piers with moulded plinth, recessed panel trim, cornice cap & urn ball finial
    for sx in (-1.0, 1.0):
        px = sx * (hw + pw * 0.5)
        hp = pw * 0.5
        m.add(GRANITE, *g.box(px - hp * 1.15, -hp * 1.15, 0.0, px + hp * 1.15, hp * 1.15, 0.32), piece="pier bases")
        m.add(LIME, *g.box(px - hp, -hp, 0.32, px + hp, hp, pier_h - 0.24), piece="piers")
        # corner quoin bands on piers
        for zq in np.linspace(0.50, pier_h - 0.50, 4):
            m.add(STONE, *g.box(px - hp * 1.04, -hp * 1.04, zq - 0.06, px + hp * 1.04, hp * 1.04, zq + 0.06),
                  piece="pier trim")
        m.add(GRANITE, *g.box(px - hp * 1.18, -hp * 1.18, pier_h - 0.24, px + hp * 1.18, hp * 1.18, pier_h),
              piece="pier caps")
        # stone ball finial on pier cap
        br = pw * 0.26
        ts = np.linspace(-math.pi / 2.0, math.pi / 2.0, 10)
        prof = ([(0.0, 0.0), (br * 0.85, 0.0), (br * 0.55, br * 0.4)]
                + [(br * math.cos(t), br * 1.35 + br * math.sin(t)) for t in ts[1:-1]]
                + [(0.0, br * 2.35)])
        m.add(STONE, *g.lathe(prof, n=14, cx=px, cy=0.0, cz=pier_h), piece="pier finials")

    # two-leaf wrought-iron gate
    gap_c = 0.03
    leaf_w = hw - gap_c - 0.04
    arch_rise = min(0.55, h * 0.22)
    z_bot = 0.08
    z_dog = z_bot + h * 0.26
    z_mid = z_bot + h * 0.52
    bar_r = 0.015
    frame_r = 0.026

    for sx in (-1.0, 1.0):
        x_hinge = sx * (hw - 0.04)
        x_meet = sx * gap_c
        xa, xb = min(x_hinge, x_meet), max(x_hinge, x_meet)
        # vertical hinge & meeting stiles
        h_hinge = h - arch_rise * 0.65
        h_meet = h + arch_rise * 0.35
        m.add(IRON, *g.box(x_hinge - frame_r, -frame_r, z_bot, x_hinge + frame_r, frame_r, h_hinge), piece="gate frames")
        m.add(IRON, *g.box(x_meet - frame_r, -frame_r, z_bot, x_meet + frame_r, frame_r, h_meet), piece="gate frames")
        # horizontal rails (bottom, dog-bar top, mid lock rail)
        for zr in (z_bot + 0.02, z_dog, z_mid):
            m.add(IRON, *g.box(xa, -0.02, zr - 0.022, xb, 0.02, zr + 0.022), piece="gate rails")
        # curved top arch rail rising toward center
        ts = np.linspace(0.0, 1.0, 10)
        top_pts = []
        for t in ts:
            x = x_hinge + (x_meet - x_hinge) * t
            z = h_hinge + (h_meet - h_hinge) * math.sin(t * math.pi / 2.0)
            top_pts.append([x, 0.0, z])
        m.add(IRON, *g.pipe(top_pts, 0.024, n=8), piece="gate rails")
        # vertical spear pickets & shorter dog-bars
        n_bars = max(4, int(round(leaf_w / sp)))
        for i in range(1, n_bars):
            t = i / n_bars
            x = x_hinge + (x_meet - x_hinge) * t
            z_top = h_hinge + (h_meet - h_hinge) * math.sin(t * math.pi / 2.0)
            m.add(IRON, *g.cyl((x, 0.0, z_bot), (x, 0.0, z_top + 0.04), bar_r, n=8), piece="pickets")
            # spearhead finial
            m.add(GOLD, *g.cyl((x, 0.0, z_top + 0.04), (x, 0.0, z_top + 0.22), bar_r * 2.1, 0.0, n=6),
                  piece="spear tips")
            # short dog-bar in between
            if i < n_bars:
                xm = x + (x_meet - x_hinge) * (0.5 / n_bars)
                m.add(IRON, *g.cyl((xm, 0.0, z_bot), (xm, 0.0, z_dog + 0.08), bar_r * 0.8, n=6), piece="pickets")
                m.add(GOLD, *g.cyl((xm, 0.0, z_dog + 0.08), (xm, 0.0, z_dog + 0.17), bar_r * 1.4, 0.0, n=6),
                      piece="spear tips")
        # scroll rings in upper frieze band
        n_ring = max(3, int(round(leaf_w / 0.24)))
        for i in range(n_ring):
            t = (i + 0.5) / n_ring
            x = x_hinge + (x_meet - x_hinge) * t
            z_top = h_hinge + (h_meet - h_hinge) * math.sin(t * math.pi / 2.0)
            m.add(IRON, *g.torus((x, 0.0, z_top - 0.14), (0, 1, 0), 0.08, 0.014, n1=12, n2=6), piece="scrollwork")
        # hinge straps
        for zh in (z_bot + 0.25, h_hinge - 0.25):
            m.add(IRON, *g.box(min(x_hinge, sx * hw), -0.03, zh - 0.03, max(x_hinge, sx * hw), 0.03, zh + 0.03),
                  piece="hinges")
    # central lockbox and decorative crest ring
    m.add(BRASS, *g.box(-0.09, -0.04, z_mid - 0.11, 0.09, 0.04, z_mid + 0.11), piece="lockbox")
    crest_z = h + arch_rise * 0.35 + 0.18
    m.add(IRON, *g.torus((0.0, 0.0, crest_z), (0, 1, 0), 0.16, 0.02, n1=16, n2=6), piece="scrollwork")
    m.add(GOLD, *g.cyl((0.0, 0.0, crest_z + 0.14), (0.0, 0.0, crest_z + 0.42), 0.04, 0.0, n=8), piece="spear tips")


# =========================================================================== 3. Panelled (coffered) ceiling
def _coffered_ceiling(m: ds._Mesh, v):
    w, d, cols, rows, cd = v["width"], v["depth"], int(v["cols"]), int(v["rows"]), v["coffer"]
    hw, hd = w / 2.0, d / 2.0
    slab_t = 0.08
    z_panel_lo = cd
    z_panel_hi = cd + slab_t
    # outer perimeter cornice frame (stepped mouldings visible from both above & below)
    rim = min(0.28, min(w / cols, d / rows) * 0.22)
    outer = sbox(-hw, -hd, hw, hd)
    inner = sbox(-hw + rim, -hd + rim, hw - rim, hd - rim)
    g.add_poly_z(m, LIME, outer.difference(inner), 0.0, z_panel_hi + cd * 0.65, piece="cornice")
    # stepped cornice lip
    g.add_poly_z(m, STONE, sbox(-hw - 0.08, -hd - 0.08, hw + 0.08, hd + 0.08).difference(outer),
                 z_panel_hi + cd * 0.35, z_panel_hi + cd * 0.65, piece="cornice lip")
    # backing ceiling slab at mid height (creates recessed coffers both top and underside!)
    m.add(PLASTER, *g.box(-hw + rim, -hd + rim, z_panel_lo, hw - rim, hd - rim, z_panel_hi), piece="coffer panels")
    # grid of moulded primary & secondary beams
    bw = min(0.22, min(w / cols, d / rows) * 0.18)
    bay_x = (w - 2 * rim) / cols
    bay_y = (d - 2 * rim) / rows
    for i in range(1, cols):
        x = -hw + rim + i * bay_x
        m.add(WOOD, *g.box(x - bw * 0.5, -hd + rim, 0.0, x + bw * 0.5, hd - rim, z_panel_hi + cd * 0.55),
              piece="main beams")
        m.add(LIME, *g.box(x - bw * 0.72, -hd + rim, z_panel_lo - 0.05, x + bw * 0.72, hd - rim, z_panel_hi + 0.06),
              piece="beam mouldings")
    for j in range(1, rows):
        y = -hd + rim + j * bay_y
        m.add(WOOD, *g.box(-hw + rim, y - bw * 0.5, 0.0, hw - rim, y + bw * 0.5, z_panel_hi + cd * 0.55),
              piece="cross beams")
        m.add(LIME, *g.box(-hw + rim, y - bw * 0.72, z_panel_lo - 0.05, hw - rim, y + bw * 0.72, z_panel_hi + 0.06),
              piece="beam mouldings")
    # stepped inner trim & gilded rosette in every coffer bay
    for i in range(cols):
        cx = -hw + rim + (i + 0.5) * bay_x
        for j in range(rows):
            cy = -hd + rim + (j + 0.5) * bay_y
            rx = max(0.06, bay_x * 0.5 - bw * 0.75)
            ry = max(0.06, bay_y * 0.5 - bw * 0.75)
            trim_out = sbox(cx - rx, cy - ry, cx + rx, cy + ry)
            trim_in = sbox(cx - rx * 0.78, cy - ry * 0.78, cx + rx * 0.78, cy + ry * 0.78)
            g.add_poly_z(m, STONE, trim_out.difference(trim_in), z_panel_hi, z_panel_hi + cd * 0.25,
                         piece="coffer mouldings")
            g.add_poly_z(m, STONE, trim_out.difference(trim_in), z_panel_lo - cd * 0.25, z_panel_lo,
                         piece="coffer mouldings")
            rr = min(rx, ry) * 0.34
            m.add(GOLD, *g.prism_n(cx, cy, z_panel_lo - 0.07, z_panel_hi + 0.08, rr, rr * 0.85, n=8),
                  piece="rosettes")


# =========================================================================== 4. Roof cupola (lantern)
def _roof_cupola(m: ds._Mesh, v):
    w, h, sides, rh = v["width"], v["height"], int(v["sides"]), v["roof"]
    r = w * 0.5
    base_h = min(0.65, h * 0.22)
    drum_h = max(0.8, h - base_h - rh)
    z_drum = base_h
    z_eave = base_h + drum_h
    ph = math.pi / sides
    # square roof-saddle base plinth
    m.add(LIME, *g.box(-r * 1.05, -r * 1.05, 0.0, r * 1.05, r * 1.05, base_h * 0.72), piece="base skirt")
    m.add(STONE, *g.prism_n(0, 0, base_h * 0.72, base_h, r * 1.08, r * 1.02, n=sides, phase=ph), piece="plinth")
    # polygonal glazed/louvred lantern drum with corner pilasters
    m.add(GLASS, *g.prism_n(0, 0, z_drum + 0.08, z_eave - 0.12, r * 0.80, r * 0.80, n=sides, phase=ph),
          piece="glazing")
    post_r = max(0.05, w * 0.055)
    for k in range(sides):
        ang = ph + k * 2.0 * math.pi / sides
        px, py = r * 0.90 * math.cos(ang), r * 0.90 * math.sin(ang)
        m.add(LIME, *g.cyl((px, py, z_drum), (px, py, z_eave), post_r, n=10), piece="corner posts")
        # window sill and arched lintel rail per side
        ang2 = ph + (k + 1) * 2.0 * math.pi / sides
        qx, qy = r * 0.90 * math.cos(ang2), r * 0.90 * math.sin(ang2)
        m.add(LIME, *g.cyl((px, py, z_drum + 0.14), (qx, qy, z_drum + 0.14), post_r * 0.85, n=8), piece="window rails")
        m.add(LIME, *g.cyl((px, py, z_eave - 0.14), (qx, qy, z_eave - 0.14), post_r * 0.85, n=8), piece="window rails")
        # mid-bay vertical glazing mullion
        mx, my = 0.5 * (px + qx), 0.5 * (py + qy)
        m.add(TIMBER, *g.cyl((mx, my, z_drum + 0.14), (mx, my, z_eave - 0.14), post_r * 0.45, n=8), piece="mullions")
    # projecting cornice & entablature ring
    m.add(STONE, *g.prism_n(0, 0, z_eave - 0.12, z_eave + 0.08, r * 1.12, r * 1.18, n=sides, phase=ph),
          piece="cornice")
    # copper ogee dome cap with ribs & finial spire
    _add_ogee_dome(m, COPPER, r * 1.04, rh * 0.78, z0=z_eave + 0.08, n=max(14, sides * 2),
                   ribs=sides, rib_col=GOLD, piece="dome")
    z_tip = z_eave + 0.08 + rh * 0.78
    fin_h = max(0.35, rh * 0.45)
    m.add(GOLD, *g.cyl((0, 0, z_tip - 0.04), (0, 0, z_tip + fin_h), 0.045, 0.012, n=10), piece="finial")
    br = max(0.06, w * 0.065)
    ts = np.linspace(-math.pi / 2.0, math.pi / 2.0, 8)
    ball_p = [(0.0, -br)] + [(br * math.cos(t), br * math.sin(t)) for t in ts[1:-1]] + [(0.0, br)]
    m.add(GOLD, *g.lathe(ball_p, n=12, cx=0.0, cy=0.0, cz=z_tip + fin_h * 0.42), piece="finial")


# =========================================================================== 5. Arched window with voussoirs, keystone & hood
def _arched_window(m: ds._Mesh, v):
    w, h, d, nv = v["width"], v["height"], v["depth"], int(v["voussoirs"])
    hw = w / 2.0
    r = min(hw, h * 0.48)
    sp = h - r
    fw = min(0.08, w * 0.08)
    # recessed outer window frame matching arch_poly
    outer = g.arch_poly(w, h, "round", n=24)
    inner = outer.buffer(-fw, join_style=2)
    g.add_poly_y(m, LIME, outer.difference(inner), 0.02, max(0.08, d - 0.02), piece="frame")
    # glass pane inside recess
    ym = max(0.06, d * 0.55)
    g.add_poly_y(m, GLASS, inner.buffer(0.01), ym - 0.01, ym + 0.01, piece="glass")
    # transom at springing, vertical mullions & sunburst fanlight bars
    m.add(LIME, *g.box(-hw + fw, ym - 0.025, sp - 0.025, hw - fw, ym + 0.025, sp + 0.025), piece="mullions")
    m.add(LIME, *g.box(-0.02, ym - 0.02, fw, 0.02, ym + 0.02, sp), piece="mullions")
    for zbar in np.linspace(fw + (sp - fw) * 0.33, fw + (sp - fw) * 0.67, 2):
        m.add(LIME, *g.box(-hw + fw, ym - 0.015, zbar - 0.015, hw - fw, ym + 0.015, zbar + 0.015), piece="mullions")
    for k in range(1, 5):
        ang = k * math.pi / 5.0
        m.add(LIME, *g.cyl((0.0, ym, sp), ((r - fw) * math.cos(ang), ym, sp + (r - fw) * math.sin(ang)), 0.014, n=6),
              piece="mullions")
    # projecting stone sill on two corbel brackets (z >= -0.05)
    sill_y = -0.14
    m.add(GRANITE, *g.box(-hw - 0.14, sill_y, -0.05, hw + 0.14, 0.04, 0.03), piece="sill")
    for sx in (-1.0, 1.0):
        m.add(STONE, *g.box(sx * (hw - 0.02) - 0.06, sill_y + 0.02, -0.05, sx * (hw - 0.02) + 0.06, 0.0, 0.0),
              piece="sill")
    # projecting jamb quoins
    n_jamb = max(2, int(round(sp / 0.32)))
    jz = sp / n_jamb
    for i in range(n_jamb):
        wblk = 0.16 if (i % 2 == 0) else 0.11
        za, zb = i * jz + 0.01, (i + 1) * jz - 0.01
        m.add(STONE, *g.box(-hw - wblk, -0.07, za, -hw + 0.01, 0.02, zb), piece="jamb blocks")
        m.add(STONE, *g.box(hw - 0.01, -0.07, za, hw + wblk, 0.02, zb), piece="jamb blocks")
    # ring of alternating stone voussoirs + proud keystone
    nv = max(5, nv | 1)  # odd so center block is the keystone
    da = math.pi / nv
    mid = nv // 2
    for i in range(nv):
        a0, a1 = i * da + 0.012, (i + 1) * da - 0.012
        is_key = (i == mid)
        r_in = r * 0.99
        r_out = r + (0.28 if is_key else (0.21 if i % 2 == 0 else 0.16))
        y_pro = -0.12 if is_key else (-0.08 if i % 2 == 0 else -0.06)
        pts = [
            (r_in * math.cos(a0), sp + r_in * math.sin(a0)),
            (r_out * math.cos(a0), sp + r_out * math.sin(a0)),
            (r_out * math.cos(a1), sp + r_out * math.sin(a1)),
            (r_in * math.cos(a1), sp + r_in * math.sin(a1)),
        ]
        g.add_poly_y(m, GRANITE if is_key else STONE, Polygon(pts), y_pro, 0.02,
                     piece="keystone" if is_key else "voussoirs")
    # moulded arched hood above voussoirs
    hood_ts = np.linspace(-0.06, math.pi + 0.06, 20)
    r_h0, r_h1 = r + 0.22, r + 0.29
    hood_pts = ([(r_h0 * math.cos(a), sp + r_h0 * math.sin(a)) for a in hood_ts]
                + [(r_h1 * math.cos(a), sp + r_h1 * math.sin(a)) for a in reversed(hood_ts)])
    g.add_poly_y(m, LIME, Polygon(hood_pts), -0.11, 0.01, piece="arch hood")


# =========================================================================== 6. Cast-iron verandah column with lace brackets
def _verandah_column(m: ds._Mesh, v):
    h, diam, nb, reach = v["height"], v["diameter"], int(v["brackets"]), v["reach"]
    r = diam * 0.5
    base_h = min(0.55, h * 0.16)
    cap_h = min(0.32, h * 0.10)
    # octagonal moulded base pedestal
    m.add(GRANITE, *g.box(-r * 2.6, -r * 2.6, 0.0, r * 2.6, r * 2.6, 0.14), piece="base plinth")
    m.add(IRON, *g.box(-r * 2.1, -r * 2.1, 0.14, r * 2.1, r * 2.1, 0.22), piece="base plate")
    m.add(IRON, *g.prism_n(0, 0, 0.22, base_h * 0.72, r * 1.85, r * 1.55, n=8, phase=math.pi / 8), piece="pedestal")
    m.add(IRON, *g.lathe([
        (0.0, 0.0), (r * 1.65, 0.0), (r * 1.65, 0.06), (r * 1.22, 0.14), (r * 1.08, base_h * 0.28), (0.0, base_h * 0.28),
    ], n=14, cz=base_h * 0.72), piece="base moulding")
    # slim cast-iron shaft with decorative collar rings & vertical flutes
    z_sh0, z_sh1 = base_h, h - cap_h
    m.add(IRON, *g.cyl((0, 0, z_sh0), (0, 0, z_sh1), r, r * 0.90, n=16), piece="shaft")
    for k in range(8):
        ang = k * 2.0 * math.pi / 8.0
        m.add(DARK, *g.cyl((r * 0.94 * math.cos(ang), r * 0.94 * math.sin(ang), z_sh0 + 0.05),
                           (r * 0.86 * math.cos(ang), r * 0.86 * math.sin(ang), z_sh1 - 0.05),
                           max(0.008, r * 0.12), n=6), piece="flutes")
    for zc in (z_sh0 + 0.08, 0.5 * (z_sh0 + z_sh1), z_sh1 - 0.06):
        m.add(IRON, *g.torus((0, 0, zc), (0, 0, 1), r * 1.04, r * 0.22, n1=16, n2=6), piece="collar rings")
    # bell capital & square abacus beam-seat
    m.add(IRON, *g.lathe([
        (0.0, 0.0), (r * 0.95, 0.0), (r * 1.12, cap_h * 0.35), (r * 1.65, cap_h * 0.78),
        (r * 1.75, cap_h), (0.0, cap_h),
    ], n=16, cz=z_sh1), piece="capital")
    m.add(IRON, *g.box(-r * 2.0, -r * 2.0, h - 0.06, r * 2.0, r * 2.0, h), piece="abacus")
    # pierced scroll lace brackets radiating from column head
    br_drop = min(0.82, h * 0.26)
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)][:max(0, min(4, nb))]
    for dx, dy in dirs:
        _add_scroll_bracket(m, IRON, dx * r * 0.85, dy * r * 0.85, h - 0.06,
                            dx * reach, dy * reach, br_drop, r=max(0.020, r * 0.26), piece="lace brackets")
    # short verandah beam header above when brackets > 0 so bracket tops rest cleanly against beam
    if nb >= 1:
        bx = reach + r * 1.4 if nb >= 2 else reach * 0.65 + r * 1.4
        by = reach + r * 1.4 if nb >= 3 else r * 2.2
        m.add(BELIAN, *g.box(-bx, -r * 2.0, h, bx, r * 2.0, h + 0.24), piece="verandah beam")
        if nb >= 3:
            m.add(BELIAN, *g.box(-r * 2.0, -by, h, r * 2.0, by, h + 0.24), piece="verandah beam")


# =========================================================================== 7. Post office counter with brass grilles
def _post_counter(m: ds._Mesh, v):
    L, ch, sh, nw = v["length"], v["height"], v["screen_h"], int(v["windows"])
    d = 0.72
    hl = L * 0.5
    hd = d * 0.5
    # kick plinth & main panelled timber carcass
    m.add(BELIAN, *g.box(-hl, -hd + 0.06, 0.0, hl, hd, 0.12), piece="plinth")
    m.add(WOOD, *g.box(-hl, -hd + 0.02, 0.12, hl, hd, ch - 0.06), piece="counter body")
    # polished overhanging countertop with moulded nosing
    m.add(BELIAN, *g.box(-hl - 0.06, -hd - 0.08, ch - 0.06, hl + 0.06, hd + 0.04, ch), piece="countertop")
    # fielded front panels & pilasters per bay
    bay = L / max(1, nw)
    for i in range(nw + 1):
        px = -hl + i * bay
        m.add(BELIAN, *g.box(px - 0.06, -hd - 0.02, 0.12, px + 0.06, -hd + 0.03, ch - 0.06), piece="pilasters")
        # tall brass screen stanchion above each pilaster
        m.add(BRASS, *g.cyl((px, -hd + 0.14, ch), (px, -hd + 0.14, ch + sh), 0.028, n=10), piece="brass posts")
        m.add(GOLD, *g.lathe([(0, 0), (0.045, 0), (0.045, 0.04), (0.03, 0.09), (0, 0.13)], n=10,
                             cx=px, cy=-hd + 0.14, cz=ch + sh), piece="finials")
    # top & bottom horizontal screen rails
    ys = -hd + 0.14
    m.add(BRASS, *g.box(-hl, ys - 0.025, ch + sh - 0.05, hl, ys + 0.025, ch + sh), piece="grille rails")
    m.add(BRASS, *g.box(-hl, ys - 0.02, ch + 0.01, hl, ys + 0.02, ch + 0.05), piece="grille rails")
    # front wainscot panels + brass grille bars + arched service wicket per bay
    for i in range(nw):
        xa = -hl + i * bay
        xb = xa + bay
        xm = 0.5 * (xa + xb)
        # raised bevelled front panel
        m.add(TIMBER, *_chamfer_box(xa + 0.10, -hd - 0.015, 0.22, xb - 0.10, -hd + 0.02, ch - 0.14, bevel=0.025),
              piece="front panels")
        # brass coin dish at wicket
        m.add(BRASS, *g.box(xm - 0.22, -hd - 0.04, ch, xm + 0.22, ys + 0.12, ch + 0.02), piece="coin trays")
        # arched service opening (wicket)
        ww = min(0.56, bay * 0.52)
        wh = min(0.42, sh * 0.48)
        arch_ts = np.linspace(0.0, math.pi, 11)
        arch_pts = [[xm + ww * 0.5 * math.cos(a), ys, ch + wh * 0.55 + (ww * 0.42) * math.sin(a)] for a in arch_ts]
        m.add(BRASS, *g.pipe(arch_pts, 0.016, n=8), piece="service arches")
        # vertical brass bars across bay, stopping above the wicket opening
        n_bar = max(4, int(round((bay - 0.12) / 0.09)))
        for b in range(1, n_bar):
            bx = xa + 0.06 + (bay - 0.12) * b / n_bar
            dx = abs(bx - xm)
            if dx < ww * 0.48:
                z_start = ch + wh * 0.55 + (ww * 0.42) * math.sqrt(max(0.0, 1.0 - (dx / (ww * 0.5)) ** 2))
            else:
                z_start = ch + 0.04
            if z_start < ch + sh - 0.06:
                m.add(BRASS, *g.cyl((bx, ys, z_start), (bx, ys, ch + sh - 0.04), 0.010, n=6), piece="brass bars")
        # small horizontal transom bar above wicket
        m.add(BRASS, *g.box(xa + 0.04, ys - 0.014, ch + sh - 0.22, xb - 0.04, ys + 0.014, ch + sh - 0.19),
              piece="grille rails")
    # rear under-counter drawer cabinets
    m.add(TIMBER, *g.box(-hl + 0.08, 0.02, 0.12, hl - 0.08, hd - 0.04, ch - 0.10), piece="drawers")


# =========================================================================== 8. Wall clock face
def _wall_clock(m: ds._Mesh, v):
    w, d, hr, mn = v["width"], v["depth"], int(v["hour"]), int(v["minute"])
    hw = w * 0.5
    cz = hw
    # square moulded stone surround plate flush at y = 0 (all y <= 0!)
    m.add(STONE, *g.box(-hw, -d * 0.45, 0.0, hw, 0.0, w), piece="surround")
    # moulded top cornice pediment & bottom apron
    m.add(GRANITE, *g.box(-hw * 1.06, -d * 0.72, w - w * 0.09, hw * 1.06, 0.0, w + w * 0.04), piece="cornice")
    m.add(GRANITE, *g.box(-hw * 1.04, -d * 0.62, 0.0, hw * 1.04, 0.0, w * 0.08), piece="apron")
    # corner decorative rosettes
    for sx in (-1.0, 1.0):
        for sz in (0.16, 0.84):
            m.add(GOLD, *g.cyl((sx * hw * 0.78, -d * 0.45, w * sz), (sx * hw * 0.78, -d * 0.65, w * sz),
                               w * 0.065, n=10), piece="rosettes")
    # circular clock drum & dial protruding toward -y (strictly y <= 0)
    r = hw * 0.78
    y_dial = -d * 0.75
    m.add(IRON, *g.cyl((0.0, 0.0, cz), (0.0, y_dial, cz), r * 1.05, r * 1.00, n=24), piece="clock drum")
    _add_clock_dial(m, 0.0, y_dial, cz, r, "-y", hour=hr, minute=mn,
                    bezel_piece="bezel", dial_piece="dial", marks_piece="numerals", hands_piece="hands")


# =========================================================================== 9. Courtroom bench and dock
def _courtroom_bench(m: ds._Mesh, v):
    w, ph, bh, dep = v["width"], v["platform"], v["back_h"], v["depth"]
    hw = w * 0.5
    # stepped timber platform (dais)
    m.add(BELIAN, *g.box(-hw, -dep * 0.10, 0.0, hw, dep * 0.50, ph), piece="dais")
    # side steps up to the platform
    n_st = max(2, int(round(ph / 0.18)))
    st_w = 0.65
    for sx in (-1.0, 1.0):
        xa, xb = (hw, hw + st_w) if sx > 0 else (-hw - st_w, -hw)
        for i in range(n_st):
            dz = ph * (i + 1) / n_st
            ya = -dep * 0.10 + (dep * 0.45) * i / n_st
            m.add(TIMBER, *g.box(xa, ya, 0.0, xb, dep * 0.45, dz), piece="dais steps")
    # judge's elevated desk on dais
    desk_h = 0.92
    y_front = -dep * 0.08
    y_desk = y_front + 0.68
    m.add(WOOD, *g.box(-hw + 0.12, y_front, ph, hw - 0.12, y_desk, ph + desk_h), piece="judge desk")
    m.add(BELIAN, *g.box(-hw + 0.04, y_front - 0.08, ph + desk_h, hw - 0.04, y_desk + 0.04, ph + desk_h + 0.07),
          piece="desk top")
    # fielded panels along front of judge's desk
    n_pan = max(3, int(round(w / 0.95)))
    pw = (w - 0.36) / n_pan
    for i in range(n_pan):
        xa = -hw + 0.18 + i * pw
        m.add(TIMBER, *_chamfer_box(xa + 0.06, y_front - 0.03, ph + 0.14, xa + pw - 0.06, y_front + 0.01,
                                    ph + desk_h - 0.12, bevel=0.025), piece="desk panels")
    # judge's tall high-backed armchair behind desk
    m.add(BELIAN, *g.box(-0.34, y_desk + 0.15, ph, 0.34, y_desk + 0.65, ph + 0.48), piece="judge chair")
    m.add(RED, *g.box(-0.30, y_desk + 0.56, ph + 0.48, 0.30, y_desk + 0.66, ph + 1.38), piece="chair back")
    # tall carved backboard with pilasters, moulded canopy & gilt crest
    y_back = dep * 0.44
    m.add(WOOD, *g.box(-hw + 0.08, y_back, ph, hw - 0.08, y_back + 0.12, ph + bh), piece="backboard")
    for i in range(n_pan + 1):
        px = -hw + 0.14 + i * (w - 0.28) / n_pan
        m.add(BELIAN, *g.box(px - 0.07, y_back - 0.06, ph, px + 0.07, y_back + 0.02, ph + bh), piece="pilasters")
    # projecting canopy cornice
    m.add(BELIAN, *g.box(-hw - 0.08, y_back - 0.65, ph + bh, hw + 0.08, y_back + 0.16, ph + bh + 0.18),
          piece="canopy")
    # gilded Brooke / royal arms shield on backboard
    m.add(GOLD, *g.prism_n(0.0, y_back - 0.04, ph + bh * 0.58, ph + bh * 0.88, 0.28, 0.22, n=6), piece="arms crest")
    # clerk's lower desk and dock railing in front of dais
    y_dock = -dep * 0.50
    m.add(WOOD, *g.box(-hw * 0.62, y_dock, 0.0, hw * 0.62, y_dock + 0.52, 0.84), piece="clerk desk")
    m.add(BELIAN, *g.box(-hw * 0.65, y_dock - 0.04, 0.84, hw * 0.65, y_dock + 0.55, 0.89), piece="clerk top")
    # low balustrade rail framing courtroom well
    g.add_balustrade(m, TIMBER, (-hw, y_dock, 0.0), (-hw, y_front, 0.0), h=0.95, spacing=0.18,
                     rail_col=BELIAN, post_r=0.04, piece="dock railing")
    g.add_balustrade(m, TIMBER, (hw, y_dock, 0.0), (hw, y_front, 0.0), h=0.95, spacing=0.18,
                     rail_col=BELIAN, post_r=0.04, piece="dock railing")


# =========================================================================== 10. Corinthian column with leafy capital
def _corinthian_col(m: ds._Mesh, v):
    h, diam, nf, ped_h = v["height"], v["diameter"], int(v["flutes"]), v["pedestal"]
    r = diam * 0.5
    z = 0.0
    if ped_h > 0.05:
        pw = diam * 1.48
        m.add(GRANITE, *g.box(-pw * 0.58, -pw * 0.58, 0.0, pw * 0.58, pw * 0.58, ped_h * 0.16), piece="pedestal base")
        m.add(GRANITE, *g.box(-pw * 0.52, -pw * 0.52, ped_h * 0.16, pw * 0.52, pw * 0.52, ped_h * 0.24),
              piece="pedestal base")
        m.add(LIME, *g.box(-pw * 0.45, -pw * 0.45, ped_h * 0.24, pw * 0.45, pw * 0.45, ped_h * 0.80), piece="pedestal")
        # recessed relief panel frames on all 4 pedestal faces
        if ped_h >= 0.35:
            fp_w = pw * 0.30
            m.add(STONE, *g.box(-fp_w, -pw * 0.47, ped_h * 0.34, fp_w, pw * 0.47, ped_h * 0.70), piece="pedestal panels")
            m.add(STONE, *g.box(-pw * 0.47, -fp_w, ped_h * 0.34, pw * 0.47, fp_w, ped_h * 0.70), piece="pedestal panels")
            m.add(GOLD, *g.cyl((0, -pw * 0.47, ped_h * 0.52), (0, -pw * 0.49, ped_h * 0.52),
                               min(fp_w * 0.35, ped_h * 0.10), n=10), piece="pedestal boss")
        m.add(STONE, *g.box(-pw * 0.54, -pw * 0.54, ped_h * 0.80, pw * 0.54, pw * 0.54, ped_h * 0.90),
              piece="pedestal cap")
        m.add(STONE, *g.box(-pw * 0.58, -pw * 0.58, ped_h * 0.90, pw * 0.58, pw * 0.58, ped_h), piece="pedestal cap")
        z = ped_h
    rem = max(1.2, h - z)
    base_h = min(diam * 0.55, rem * 0.14)
    cap_h = min(diam * 1.18, rem * 0.25)
    sh_h = max(0.5, rem - base_h - cap_h)
    # Attic base (square plinth + lower torus + scotia + upper torus)
    pl_w = diam * 1.38
    m.add(STONE, *g.box(-pl_w * 0.5, -pl_w * 0.5, z, pl_w * 0.5, pl_w * 0.5, z + base_h * 0.34), piece="plinth")
    m.add(LIME, *g.lathe([
        (0.0, 0.0), (r * 1.34, 0.0), (r * 1.36, base_h * 0.16), (r * 1.12, base_h * 0.30),
        (r * 1.04, base_h * 0.44), (r * 1.24, base_h * 0.56), (r * 1.06, base_h * 0.66), (0.0, base_h * 0.66),
    ], n=22, cz=z + base_h * 0.34), piece="attic base")
    m.add(GOLD, *g.torus((0, 0, z + base_h * 0.96), (0, 0, 1), r * 1.05, r * 0.075, n1=20, n2=6), piece="base ring")
    # shaft with subtle entasis bulge
    z_sh = z + base_h
    ts = np.linspace(0.0, 1.0, 10)
    sh_prof = [(0.0, 0.0)]
    for t in ts:
        ent = 1.0 + 0.04 * math.sin(t * math.pi) - 0.12 * (t ** 1.4)
        sh_prof.append((r * ent, sh_h * t))
    sh_prof.append((0.0, sh_h))
    m.add(LIME, *g.lathe(sh_prof, n=24, cz=z_sh), piece="shaft")
    if nf >= 6:
        for k in range(nf):
            ang = k * 2.0 * math.pi / nf
            ca, sa = math.cos(ang), math.sin(ang)
            m.add(STONE, *g.cyl((r * 0.99 * ca, r * 0.99 * sa, z_sh + 0.04),
                                (r * 0.88 * ca, r * 0.88 * sa, z_sh + sh_h - 0.04),
                                max(0.008, r * 0.075), n=6), piece="flutes")
    # double astragal necking collar
    z_cap = z_sh + sh_h
    m.add(GOLD, *g.torus((0, 0, z_cap), (0, 0, 1), r * 0.94, r * 0.10, n1=20, n2=6), piece="astragal")
    m.add(STONE, *g.torus((0, 0, z_cap - r * 0.16), (0, 0, 1), r * 0.92, r * 0.06, n1=20, n2=6), piece="neck fillet")
    # Corinthian bell capital
    m.add(LIME, *g.lathe([
        (0.0, 0.0), (r * 0.88, 0.0), (r * 0.98, cap_h * 0.42), (r * 1.34, cap_h * 0.82),
        (r * 1.40, cap_h * 0.86), (0.0, cap_h * 0.86),
    ], n=22, cz=z_cap), piece="capital bell")
    # two staggered tiers of 8 sculpted curled acanthus leaves + outward curling leaf tips
    for tier, (zf, lr, lh, ph) in enumerate(((0.18, r * 0.98, cap_h * 0.38, 0.0),
                                             (0.48, r * 1.14, cap_h * 0.44, math.pi / 8.0))):
        for k in range(8):
            ang = ph + k * math.pi / 4.0
            rad_d = np.array([math.cos(ang), math.sin(ang), 0.0])
            tan_d = np.array([-math.sin(ang), math.cos(ang), 0.0])
            up_d = np.array([0.22 * math.cos(ang), 0.22 * math.sin(ang), 1.0])
            up_d /= np.linalg.norm(up_d)
            c_leaf = np.array([0.0, 0.0, z_cap + cap_h * zf]) + rad_d * lr
            m.add(STONE, *g.obox(c_leaf, rad_d * (r * 0.15), tan_d * (r * 0.25), up_d * (lh * 0.5)),
                  piece="acanthus leaves")
            tip_c = c_leaf + up_d * (lh * 0.48) + rad_d * (r * 0.16)
            m.add(PLASTER, *g.cyl(tip_c - tan_d * (r * 0.14), tip_c + tan_d * (r * 0.14), r * 0.095, n=8),
                  piece="leaf curls")
    # four diagonal corner volutes + central abacus fleuron flowers on all 4 sides
    for k in range(4):
        ang = math.pi / 4.0 + k * math.pi / 2.0
        vc = np.array([math.cos(ang) * r * 1.36, math.sin(ang) * r * 1.36, z_cap + cap_h * 0.78])
        m.add(GOLD, *g.torus(vc, (-math.sin(ang), math.cos(ang), 0.0), r * 0.22, r * 0.068, n1=14, n2=6),
              piece="volutes")
        # diagonal volute stem stalk
        m.add(GOLD, *g.cyl((math.cos(ang) * r * 0.95, math.sin(ang) * r * 0.95, z_cap + cap_h * 0.58),
                           vc, r * 0.065, n=6), piece="volutes")
        # abacus fleuron rosette centered on each cardinal face
        fang = k * math.pi / 2.0
        fx, fy = math.cos(fang) * r * 1.42, math.sin(fang) * r * 1.42
        m.add(GOLD, *g.cyl((fx * 0.95, fy * 0.95, z_cap + cap_h * 0.91),
                           (fx * 1.08, fy * 1.08, z_cap + cap_h * 0.91), r * 0.16, n=10), piece="volutes")
    # stepped classical abacus slab
    ab_w = diam * 1.46
    m.add(STONE, *g.box(-ab_w * 0.47, -ab_w * 0.47, z_cap + cap_h * 0.84, ab_w * 0.47, ab_w * 0.47, z_cap + cap_h * 0.92),
          piece="abacus")
    m.add(STONE, *g.box(-ab_w * 0.52, -ab_w * 0.52, z_cap + cap_h * 0.92, ab_w * 0.52, ab_w * 0.52, z_cap + cap_h),
          piece="abacus")


# =========================================================================== 11. Grand column front (portico)
def _grand_portico(m: ds._Mesh, v):
    w, d, h, nc, nst = v["width"], v["depth"], v["height"], int(v["columns"]), int(v["steps"])
    hw, hd = w * 0.5, d * 0.5
    podium_h = nst * 0.18
    ent_h = min(0.95, h * 0.18)
    ped_h = min(2.2, w * 0.18)
    col_h = max(2.2, h - podium_h - ent_h)
    # podium deck & front granite steps
    m.add(GRANITE, *g.box(-hw, -hd, 0.0, hw, hd, podium_h), piece="podium")
    step_run = nst * 0.32
    g.add_stairs(m, STONE, -hw * 0.82, hw * 0.82, -hd - step_run, -hd, 0.0, podium_h, nst, piece="steps")
    # flanking cheek walls beside stairs topped with classical stone urns
    for sx in (-1.0, 1.0):
        xa, xb = (hw * 0.82, hw) if sx > 0 else (-hw, -hw * 0.82)
        m.add(GRANITE, *g.box(xa, -hd - step_run, 0.0, xb, -hd, podium_h + 0.18), piece="cheek walls")
        m.add(STONE, *g.box(xa - 0.04, -hd - step_run - 0.04, podium_h + 0.18, xb + 0.04, -hd + 0.04, podium_h + 0.28),
              piece="cheek caps")
        ux = 0.5 * (xa + xb)
        uy = -hd - step_run + min(0.32, step_run * 0.45)
        ur = min(0.22, (xb - xa) * 0.36)
        m.add(LIME, *g.lathe([
            (0.0, 0.0), (ur * 0.85, 0.0), (ur * 0.45, ur * 0.45), (ur * 1.0, ur * 1.1),
            (ur * 0.65, ur * 1.55), (ur * 0.90, ur * 1.85), (0.0, ur * 2.15),
        ], n=12, cx=ux, cy=uy, cz=podium_h + 0.28), piece="cheek urns")
    # giant-order columns across front + return side columns with Attic torus bases, flutes & necking rings
    col_r = min(0.32, max(0.16, w / (nc * 5.0)))
    xs = np.linspace(-hw + col_r * 2.2, hw - col_r * 2.2, nc)
    col_pts = [(x, -hd + col_r * 2.2) for x in xs]
    if d > 2.2:
        col_pts += [(xs[0], 0.0), (xs[-1], 0.0), (xs[0], hd - col_r * 2.2), (xs[-1], hd - col_r * 2.2)]
    for cx, cy in col_pts:
        m.add(STONE, *g.box(cx - col_r * 1.45, cy - col_r * 1.45, podium_h, cx + col_r * 1.45, cy + col_r * 1.45,
                            podium_h + 0.16), piece="column bases")
        m.add(STONE, *g.torus((cx, cy, podium_h + 0.21), (0, 0, 1), col_r * 1.15, col_r * 0.22, n1=14, n2=6),
              piece="column bases")
        m.add(LIME, *g.cyl((cx, cy, podium_h + 0.24), (cx, cy, podium_h + col_h - 0.38), col_r, col_r * 0.86, n=16),
              piece="columns")
        m.add(GOLD, *g.torus((cx, cy, podium_h + col_h - 0.38), (0, 0, 1), col_r * 0.92, col_r * 0.12, n1=14, n2=6),
              piece="neck rings")
        m.add(STONE, *g.cyl((cx, cy, podium_h + col_h - 0.36), (cx, cy, podium_h + col_h - 0.10),
                            col_r * 0.90, col_r * 1.38, n=14), piece="capitals")
        m.add(STONE, *g.box(cx - col_r * 1.50, cy - col_r * 1.50, podium_h + col_h - 0.10,
                            cx + col_r * 1.50, cy + col_r * 1.50, podium_h + col_h), piece="capitals")
    # full classical entablature (architrave step, frieze band, dentils, cornice)
    z_ent = podium_h + col_h
    m.add(STONE, *g.box(-hw - 0.06, -hd - 0.06, z_ent, hw + 0.06, hd + 0.06, z_ent + ent_h * 0.24), piece="architrave")
    m.add(LIME, *g.box(-hw, -hd, z_ent + ent_h * 0.24, hw, hd, z_ent + ent_h * 0.68), piece="entablature")
    m.add(STONE, *g.box(-hw - 0.20, -hd - 0.22, z_ent + ent_h * 0.68, hw + 0.20, hd + 0.14, z_ent + ent_h),
          piece="cornice")
    # dentil blocks under cornice across front & sides
    n_dent = max(10, int(round(w / 0.26)))
    for i in range(n_dent):
        dx = -hw + 0.15 + (w - 0.30) * i / max(1, n_dent - 1)
        m.add(STONE, *g.box(dx - 0.05, -hd - 0.12, z_ent + ent_h * 0.54, dx + 0.05, -hd, z_ent + ent_h * 0.68),
              piece="dentils")
    # triangular tympanum pediment + raking cornice + sculpted sunburst/wreath crest & acroteria finials
    z_ped = z_ent + ent_h
    tymp = Polygon([(-hw, z_ped), (hw, z_ped), (0.0, z_ped + ped_h)])
    g.add_poly_y(m, PLASTER, tymp, -hd + 0.06, hd, piece="pediment")
    outer_t = Polygon([(-hw - 0.22, z_ped), (hw + 0.22, z_ped), (0.0, z_ped + ped_h + 0.24)])
    inner_t = Polygon([(-hw + 0.26, z_ped + 0.12), (hw - 0.26, z_ped + 0.12), (0.0, z_ped + ped_h - 0.16)])
    g.add_poly_y(m, STONE, outer_t.difference(inner_t), -hd - 0.16, -hd + 0.08, piece="raking cornice")
    # gilded medallion wreath + radiating sunburst swags in tympanum
    mr = min(0.48, ped_h * 0.26)
    mz = z_ped + ped_h * 0.39
    m.add(GOLD, *g.torus((0.0, -hd + 0.01, mz), (0, 1, 0), mr, mr * 0.18, n1=18, n2=6), piece="tympanum crest")
    m.add(GOLD, *g.cyl((0.0, -hd + 0.05, mz), (0.0, -hd - 0.05, mz), mr * 0.65, n=14), piece="tympanum crest")
    for sx in (-1.0, 1.0):
        swag_pts = [
            [sx * mr * 1.05, -hd, mz],
            [sx * (mr * 1.9 + hw * 0.14), -hd - 0.02, mz - ped_h * 0.14],
            [sx * min(hw * 0.62, mr * 3.0), -hd, mz - ped_h * 0.04],
        ]
        m.add(GOLD, *g.pipe(swag_pts, max(0.03, mr * 0.14), n=8), piece="tympanum crest")
    # tiled gable roof slopes behind pediment + ridge cresting + apex & eave acroteria finials
    pitch = math.degrees(math.atan2(ped_h, hw))
    z_rf_top = g.add_gable_roof(m, TILE, 0.0, 0.0, z_ped, w, d, pitch, thick=0.10, overhang=0.22,
                                ridge_along_x=False, piece="roof")
    m.add(GOLD, *g.cyl((0.0, -hd - 0.12, z_ped + ped_h + 0.20), (0.0, -hd - 0.12, z_ped + ped_h + 0.72),
                       0.09, 0.02, n=10), piece="acroteria")
    for sx in (-1.0, 1.0):
        m.add(GOLD, *g.cyl((sx * (hw + 0.12), -hd - 0.10, z_ped + 0.02),
                           (sx * (hw + 0.12), -hd - 0.10, z_ped + 0.42), 0.075, 0.02, n=8), piece="acroteria")
    m.add(COPPER, *g.cyl((0.0, -hd - 0.20, z_rf_top - 0.02), (0.0, hd + 0.20, z_rf_top - 0.02), 0.065, n=8),
          piece="ridge cap")


# =========================================================================== 12. Urn or ball finial
def _urn_finial(m: ds._Mesh, v):
    h, w, ribs, style = v["height"], v["width"], int(v["ribs"]), int(v["style"])
    r = w * 0.5
    ped_h = h * 0.28
    # moulded square pedestal base
    m.add(GRANITE, *g.box(-r * 1.05, -r * 1.05, 0.0, r * 1.05, r * 1.05, ped_h * 0.32), piece="base")
    m.add(STONE, *g.box(-r * 0.84, -r * 0.84, ped_h * 0.32, r * 0.84, r * 0.84, ped_h * 0.82), piece="pedestal")
    m.add(GRANITE, *g.box(-r * 0.96, -r * 0.96, ped_h * 0.82, r * 0.96, r * 0.96, ped_h), piece="pedestal cap")
    uh = h - ped_h
    if style == 1:
        # classical ball finial on collared stem
        br = min(r * 0.88, uh * 0.36)
        stem_h = uh - 2.0 * br
        ts = np.linspace(-math.pi / 2.0, math.pi / 2.0, 14)
        prof = [(0.0, 0.0), (r * 0.68, 0.0), (r * 0.42, stem_h * 0.55), (r * 0.56, stem_h)]
        for t in ts[1:-1]:
            prof.append((max(0.01, br * math.cos(t)), stem_h + br + br * math.sin(t)))
        prof.append((0.0, stem_h + 2.0 * br))
        m.add(LIME, *g.lathe(prof, n=20, cz=ped_h), piece="ball body")
        m.add(GOLD, *g.torus((0, 0, ped_h + stem_h * 0.72), (0, 0, 1), r * 0.52, r * 0.08, n1=16, n2=6),
              piece="collar")
    else:
        # classical gadrooned urn with handles & flame finial
        prof = [
            (0.0, 0.0), (r * 0.72, 0.0), (r * 0.42, uh * 0.14), (r * 0.36, uh * 0.22),
            (r * 0.82, uh * 0.38), (r * 0.96, uh * 0.54), (r * 0.74, uh * 0.68),
            (r * 0.52, uh * 0.74), (r * 0.78, uh * 0.82), (r * 0.45, uh * 0.88),
            (r * 0.16, uh * 0.94), (0.0, uh),
        ]
        m.add(LIME, *g.lathe(prof, n=22, cz=ped_h), piece="urn body")
        if ribs >= 4:
            for k in range(ribs):
                ang = k * 2.0 * math.pi / ribs
                ca, sa = math.cos(ang), math.sin(ang)
                pts = [
                    [r * 0.45 * ca, r * 0.45 * sa, ped_h + uh * 0.24],
                    [r * 0.86 * ca, r * 0.86 * sa, ped_h + uh * 0.40],
                    [r * 0.98 * ca, r * 0.98 * sa, ped_h + uh * 0.54],
                    [r * 0.74 * ca, r * 0.74 * sa, ped_h + uh * 0.67],
                ]
                m.add(STONE, *g.pipe(pts, max(0.012, r * 0.075), n=6), piece="gadroon ribs")
        # twin scrolled urn handles
        for sx in (-1.0, 1.0):
            hpts = [
                [sx * r * 0.70, 0.0, ped_h + uh * 0.38],
                [sx * r * 1.16, 0.0, ped_h + uh * 0.48],
                [sx * r * 1.12, 0.0, ped_h + uh * 0.68],
                [sx * r * 0.68, 0.0, ped_h + uh * 0.74],
            ]
            m.add(GOLD, *g.pipe(hpts, max(0.014, r * 0.075), n=8), piece="handles")


# =========================================================================== 13. Rooftop lookout pavilion (belvedere)
def _belvedere(m: ds._Mesh, v):
    w, h, ncs, pitch = v["width"], v["height"], int(v["cols_side"]), v["pitch"]
    hw = w * 0.5
    deck_h = 0.26
    ent_h = 0.36
    roof_h = max(0.45, (hw + 0.35) * math.tan(math.radians(pitch)))
    col_h = max(1.6, h - deck_h - ent_h - roof_h * 0.45)
    # rooftop podium deck with moulded edge
    m.add(GRANITE, *g.box(-hw - 0.14, -hw - 0.14, 0.0, hw + 0.14, hw + 0.14, deck_h * 0.55), piece="base skirt")
    m.add(STONE, *g.box(-hw, -hw, deck_h * 0.55, hw, hw, deck_h), piece="deck")
    # perimeter slim columns
    xs = np.linspace(-hw + 0.20, hw - 0.20, ncs)
    pts = []
    for x in xs:
        pts.append((x, -hw + 0.20))
        pts.append((x, hw - 0.20))
    for y in xs[1:-1]:
        pts.append((-hw + 0.20, y))
        pts.append((hw - 0.20, y))
    cr = max(0.07, min(0.14, w * 0.032))
    for cx, cy in pts:
        m.add(STONE, *g.box(cx - cr * 1.35, cy - cr * 1.35, deck_h, cx + cr * 1.35, cy + cr * 1.35, deck_h + 0.12),
              piece="column bases")
        m.add(LIME, *g.cyl((cx, cy, deck_h + 0.12), (cx, cy, deck_h + col_h - 0.16), cr, cr * 0.90, n=12),
              piece="columns")
        m.add(STONE, *g.box(cx - cr * 1.4, cy - cr * 1.4, deck_h + col_h - 0.16, cx + cr * 1.4, cy + cr * 1.4,
                            deck_h + col_h), piece="capitals")
    # perimeter classical balustrade (leaving central front bay open)
    r_lo = hw - 0.20
    g.add_balustrade(m, LIME, (-r_lo, r_lo, deck_h), (r_lo, r_lo, deck_h), h=0.88, spacing=0.22,
                     rail_col=STONE, post_r=0.04, piece="balustrade")
    g.add_balustrade(m, LIME, (-r_lo, -r_lo, deck_h), (-r_lo, r_lo, deck_h), h=0.88, spacing=0.22,
                     rail_col=STONE, post_r=0.04, piece="balustrade")
    g.add_balustrade(m, LIME, (r_lo, -r_lo, deck_h), (r_lo, r_lo, deck_h), h=0.88, spacing=0.22,
                     rail_col=STONE, post_r=0.04, piece="balustrade")
    if ncs >= 3:
        g.add_balustrade(m, LIME, (xs[0], -r_lo, deck_h), (xs[1], -r_lo, deck_h), h=0.88, spacing=0.22,
                         rail_col=STONE, post_r=0.04, piece="balustrade")
        g.add_balustrade(m, LIME, (xs[-2], -r_lo, deck_h), (xs[-1], -r_lo, deck_h), h=0.88, spacing=0.22,
                         rail_col=STONE, post_r=0.04, piece="balustrade")
    # entablature & overhanging pyramid roof + copper finial
    z_ent = deck_h + col_h
    outer = sbox(-hw, -hw, hw, hw)
    inner = sbox(-hw + 0.34, -hw + 0.34, hw - 0.34, hw - 0.34)
    g.add_poly_z(m, LIME, outer.difference(inner), z_ent, z_ent + ent_h * 0.72, piece="entablature")
    m.add(STONE, *g.box(-hw - 0.14, -hw - 0.14, z_ent + ent_h * 0.72, hw + 0.14, hw + 0.14, z_ent + ent_h),
          piece="cornice")
    z_top = g.add_hip_roof(m, TILE, 0.0, 0.0, z_ent + ent_h, w + 0.65, w + 0.65, roof_h, piece="roof")
    m.add(GOLD, *g.cyl((0, 0, z_top - 0.05), (0, 0, z_top + 0.55), 0.055, 0.012, n=10), piece="finial")


# =========================================================================== 14. Colonial flagstaff with yardarm
def _flagstaff(m: ds._Mesh, v):
    h, ya, nst, fl = v["height"], v["yardarm"], int(v["steps"]), v["flag"]
    # stepped octagonal stone base & mooring cleats (gives strong grounding and clear silhouette)
    base_h = nst * 0.24
    r_base = max(0.85, h * 0.12)
    for i in range(nst):
        ri = r_base * (1.0 - 0.14 * i)
        m.add(GRANITE, *g.prism_n(0, 0, i * 0.24, (i + 1) * 0.24, ri, ri * 0.96, n=8, phase=math.pi / 8),
              piece="base steps")
    # iron tabernacle collar + 4 diagonal timber stay struts
    mr0 = max(0.10, h * 0.016)
    mr1 = mr0 * 0.42
    m.add(IRON, *g.cyl((0, 0, base_h), (0, 0, base_h + 0.9), mr0 * 1.45, mr0 * 1.15, n=12), piece="mast collar")
    for k in range(4):
        ang = math.pi / 4.0 + k * math.pi / 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        m.add(IRON, *g.cyl((r_base * 0.55 * ca, r_base * 0.55 * sa, base_h),
                           (mr0 * 0.9 * ca, mr0 * 0.9 * sa, base_h + 1.1), 0.035, n=8), piece="stays")
    # tapered white-painted timber mast
    m.add(LIME, *g.cyl((0, 0, base_h), (0, 0, h), mr0, mr1, n=14), piece="mast")
    # crosstrees platform & horizontal yardarm at 2/3 height
    z_ya = base_h + (h - base_h) * 0.64
    m.add(BELIAN, *g.box(-0.36, -0.36, z_ya - 0.06, 0.36, 0.36, z_ya + 0.06), piece="crosstrees")
    m.add(LIME, *g.cyl((-ya * 0.5, 0.0, z_ya), (ya * 0.5, 0.0, z_ya), mr0 * 0.58, mr0 * 0.58, n=10),
          piece="yardarm")
    for sx in (-1.0, 1.0):
        m.add(GOLD, *g.cyl((sx * ya * 0.5, 0.0, z_ya), (sx * (ya * 0.5 + 0.14), 0.0, z_ya),
                           mr0 * 0.55, 0.0, n=8), piece="yardarm tips")
    # slanted gaff spar rising off the mast
    gaff_len = max(1.4, ya * 0.58)
    gaff_end = np.array([gaff_len * 0.72, 0.0, z_ya + gaff_len * 0.62])
    m.add(LIME, *g.cyl((0.0, 0.0, z_ya + 0.10), gaff_end, mr0 * 0.50, mr0 * 0.28, n=10), piece="gaff")
    # gilded ball truck at top
    br = max(0.11, mr0 * 1.45)
    ts = np.linspace(-math.pi / 2.0, math.pi / 2.0, 10)
    prof = [(0.0, -br)] + [(br * math.cos(t), br * math.sin(t)) for t in ts[1:-1]] + [(0.0, br)]
    m.add(GOLD, *g.lathe(prof, n=12, cz=h + br * 0.85), piece="truck ball")
    # rigging halyards from yardarm & top to base cleats
    m.add(DARK, *g.cyl((-ya * 0.45, 0.0, z_ya), (-r_base * 0.45, 0.0, base_h + 0.2), 0.014, n=6), piece="rigging")
    m.add(DARK, *g.cyl((ya * 0.45, 0.0, z_ya), (r_base * 0.45, 0.0, base_h + 0.2), 0.014, n=6), piece="rigging")
    m.add(DARK, *g.cyl((0.0, 0.0, h - 0.15), gaff_end, 0.014, n=6), piece="rigging")
    # waving colonial flag hanging from top mast & gaff (bright yellow/red Brooke colours, ensures rich tile fill)
    fw = fl
    fh = fl * 0.62
    xs_f = np.linspace(0.0, fw, 9)
    rings = []
    for x in xs_f:
        wave = 0.08 * fl * math.sin(x / max(fw, 0.1) * math.pi * 2.2)
        z_hi = h - 0.18 - 0.08 * x
        z_lo = z_hi - fh
        rings.append(np.array([
            [mr1 + x, wave - 0.018, z_lo], [mr1 + x, wave + 0.018, z_lo],
            [mr1 + x, wave + 0.018, z_hi], [mr1 + x, wave - 0.018, z_hi],
        ], float))
    m.add(YELLOW, *g.loft(rings, closed=False), piece="flag field")
    # red cross stripe across flag
    rings_r = []
    for x in xs_f:
        wave = 0.08 * fl * math.sin(x / max(fw, 0.1) * math.pi * 2.2)
        zm = h - 0.18 - 0.08 * x - fh * 0.5
        rings_r.append(np.array([
            [mr1 + x, wave - 0.024, zm - fh * 0.14], [mr1 + x, wave + 0.024, zm - fh * 0.14],
            [mr1 + x, wave + 0.024, zm + fh * 0.14], [mr1 + x, wave - 0.024, zm + fh * 0.14],
        ], float))
    m.add(RED, *g.loft(rings_r, closed=False), piece="flag cross")


# =========================================================================== 15. Lighthouse with lantern room
def _lighthouse(m: ds._Mesh, v):
    h, bd, sides, gal = v["height"], v["base_d"], int(v["sides"]), v["gallery"]
    r0 = bd * 0.5
    r1 = r0 * 0.56
    plinth_h = min(1.2, h * 0.10)
    lan_h = min(2.6, max(1.5, h * 0.16))
    dome_h = min(1.6, r1 * 1.15)
    shaft_h = max(3.5, h - plinth_h - lan_h - dome_h)
    z_gal = plinth_h + shaft_h
    # stepped granite plinth base + moulded collar
    m.add(GRANITE, *g.prism_n(0, 0, 0.0, plinth_h * 0.55, r0 * 1.18, r0 * 1.12, n=sides), piece="plinth")
    m.add(GRANITE, *g.prism_n(0, 0, plinth_h * 0.55, plinth_h, r0 * 1.10, r0 * 1.03, n=sides), piece="plinth")
    # alternating white and red coastal warning bands + stone band rings up the tapered tower
    n_bands = 5
    for i in range(n_bands):
        t0, t1 = i / n_bands, (i + 1) / n_bands
        za, zb = plinth_h + t0 * shaft_h, plinth_h + t1 * shaft_h
        ra = r0 + (r1 - r0) * t0
        rb = r0 + (r1 - r0) * t1
        col = RED if (i % 2 == 1) else LIME
        piece = "red bands" if (i % 2 == 1) else "tower shaft"
        m.add(col, *g.prism_n(0, 0, za, zb, ra, rb, n=sides), piece=piece)
        if i > 0:
            m.add(STONE, *g.torus((0, 0, za), (0, 0, 1), ra + 0.03, 0.045, n1=sides, n2=6), piece="band rings")
    # arched entrance doorway with pediment hood & granite entry steps at base (-y side)
    m.add(GRANITE, *g.box(-0.92, -r0 * 1.42, 0.0, 0.92, -r0 * 1.05, plinth_h * 0.25), piece="entry steps")
    m.add(GRANITE, *g.box(-0.80, -r0 * 1.28, plinth_h * 0.25, 0.80, -r0 * 1.02, plinth_h * 0.45), piece="entry steps")
    m.add(STONE, *g.box(-0.76, -r0 * 1.18, plinth_h * 0.25, 0.76, -r0 * 0.80, plinth_h + 1.92), piece="entry surround")
    m.add(STONE, *g.box(-0.92, -r0 * 1.28, plinth_h + 1.92, 0.92, -r0 * 0.84, plinth_h + 2.12), piece="entry surround")
    m.add(BELIAN, *g.box(-0.52, -r0 * 1.20, plinth_h * 0.40, 0.52, -r0 * 0.95, plinth_h + 1.72), piece="entry door")
    # spiralling small recessed tower windows with stone surrounds
    n_win = max(3, int(round(shaft_h / 2.4)))
    for i in range(n_win):
        t = (i + 0.5) / n_win
        zw = plinth_h + t * shaft_h
        rw = r0 + (r1 - r0) * t
        ang = -math.pi / 2.0 + i * 0.95
        ca, sa = math.cos(ang), math.sin(ang)
        u = np.array([ca, sa, 0.0])
        tan = np.array([-sa, ca, 0.0])
        wc = u * (rw - 0.01) + np.array([0, 0, zw])
        m.add(STONE, *g.obox(wc + u * 0.03, u * 0.08, tan * 0.28, np.array([0, 0, 0.42])), piece="window frames")
        m.add(DARK, *g.obox(wc + u * 0.06, u * 0.08, tan * 0.20, np.array([0, 0, 0.32])), piece="windows")
    # corbelled gallery deck with supporting cast-iron brackets + stanchion safety rail
    r_gal = r1 + gal
    m.add(GRANITE, *g.prism_n(0, 0, z_gal - 0.48, z_gal, r1 * 1.02, r_gal * 0.98, n=sides), piece="gallery corbel")
    m.add(STONE, *g.prism_n(0, 0, z_gal, z_gal + 0.18, r_gal, r_gal, n=sides), piece="gallery deck")
    for k in range(sides):
        ang = k * 2.0 * math.pi / sides
        ca, sa = math.cos(ang), math.sin(ang)
        m.add(IRON, *g.cyl((r1 * 0.98 * ca, r1 * 0.98 * sa, z_gal - 0.65),
                           ((r_gal - 0.06) * ca, (r_gal - 0.06) * sa, z_gal), 0.035, n=6), piece="gallery brackets")
    m.add(IRON, *g.torus((0, 0, z_gal + 1.05), (0, 0, 1), r_gal - 0.08, 0.034, n1=sides, n2=6), piece="gallery rail")
    m.add(IRON, *g.torus((0, 0, z_gal + 0.58), (0, 0, 1), r_gal - 0.08, 0.022, n1=sides, n2=6), piece="gallery rail")
    for k in range(sides):
        ang = k * 2.0 * math.pi / sides
        px, py = (r_gal - 0.08) * math.cos(ang), (r_gal - 0.08) * math.sin(ang)
        m.add(IRON, *g.cyl((px, py, z_gal + 0.18), (px, py, z_gal + 1.05), 0.028, n=6), piece="gallery rail")
    # glazed lantern room + multi-ring Fresnel optic + diagonal diamond astragal mullions
    z_lan = z_gal + 0.18
    r_lan = r1 * 0.84
    m.add(IRON, *g.cyl((0, 0, z_lan), (0, 0, z_lan + lan_h * 0.30), r_lan, r_lan, n=18), piece="lantern wall")
    m.add(GLASS, *g.cyl((0, 0, z_lan + lan_h * 0.30), (0, 0, z_lan + lan_h), r_lan * 0.96, r_lan * 0.96, n=18),
          piece="lantern glass")
    # stepped Fresnel lens bullseyes inside lantern room
    m.add(LIGHT, *g.lathe([
        (0.0, 0.0), (r_lan * 0.46, 0.0), (r_lan * 0.58, lan_h * 0.18), (r_lan * 0.64, lan_h * 0.28),
        (r_lan * 0.58, lan_h * 0.38), (r_lan * 0.46, lan_h * 0.52), (0.0, lan_h * 0.52),
    ], n=14, cz=z_lan + lan_h * 0.36), piece="fresnel lens")
    m.add(GOLD, *g.torus((0, 0, z_lan + lan_h * 0.64), (0, 0, 1), r_lan * 0.65, 0.035, n1=16, n2=6),
          piece="optic ring")
    for k in range(12):
        ang = k * 2.0 * math.pi / 12.0
        ang2 = (k + 1) * 2.0 * math.pi / 12.0
        px, py = r_lan * 0.98 * math.cos(ang), r_lan * 0.98 * math.sin(ang)
        qx, qy = r_lan * 0.98 * math.cos(ang2), r_lan * 0.98 * math.sin(ang2)
        m.add(IRON, *g.cyl((px, py, z_lan + lan_h * 0.28), (px, py, z_lan + lan_h), 0.025, n=6), piece="astragals")
        m.add(IRON, *g.cyl((px, py, z_lan + lan_h * 0.30), (qx, qy, z_lan + lan_h), 0.018, n=6), piece="astragals")
    # ribbed copper cupola dome, cornice ring, ventilator ball & lightning rod
    m.add(IRON, *g.torus((0, 0, z_lan + lan_h), (0, 0, 1), r_lan * 1.06, 0.055, n1=18, n2=6), piece="lantern cornice")
    g.add_dome(m, COPPER, r_lan * 1.14, dome_h, z0=z_lan + lan_h, kind="hemisphere", n=20,
               ribs=10, rib_col=GOLD, piece="lantern dome")
    z_top = z_lan + lan_h + dome_h
    m.add(COPPER, *g.cyl((0, 0, z_top - 0.04), (0, 0, z_top + 0.38), 0.26, 0.16, n=12), piece="ventilator")
    m.add(GOLD, *g.lathe([(0, -0.16), (0.16, 0.0), (0, 0.16)], n=12, cz=z_top + 0.50), piece="lightning rod")
    m.add(GOLD, *g.cyl((0, 0, z_top + 0.34), (0, 0, z_top + 1.15), 0.042, 0.01, n=8), piece="lightning rod")


# =========================================================================== 16. Brooke fort keep / square tower (Fort Margherita)
def _brookes_fort(m: ds._Mesh, v):
    w, nst, sh, has_turret = v["width"], int(v["storeys"]), v["storey_h"], int(v["turret"])
    hw = w * 0.5
    tot_h = nst * sh
    # battered stone plinth base + moulded cap band
    pl_h = min(1.2, sh * 0.36)
    m.add(GRANITE, *g.prism_n(0, 0, 0.0, pl_h, hw * 1.50, hw * 1.42, n=4, phase=math.pi / 4.0), piece="base plinth")
    # main lime-white square masonry keep body
    m.add(LIME, *g.box(-hw, -hw, pl_h, hw, hw, tot_h), piece="keep walls")
    # alternating stone corner quoins up all 4 corners
    n_q = max(4, int(round((tot_h - pl_h) / 0.65)))
    qh = (tot_h - pl_h - 0.3) / n_q
    for qi in range(n_q):
        za = pl_h + qi * qh + 0.02
        zb = za + qh - 0.04
        qx = 0.42 if qi % 2 == 0 else 0.26
        qy = 0.26 if qi % 2 == 0 else 0.42
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                x0 = sx * hw - (qx if sx > 0 else 0.06)
                x1 = sx * hw + (0.06 if sx > 0 else qx)
                y0 = sy * hw - (qy if sy > 0 else 0.06)
                y1 = sy * hw + (0.06 if sy > 0 else qy)
                m.add(STONE, *g.box(x0, y0, za, x1, y1, zb), piece="corner quoins")
    # string courses & shuttered colonial windows on all 4 faces per storey
    for s in range(nst):
        zs = s * sh
        if s > 0:
            m.add(STONE, *g.box(-hw - 0.10, -hw - 0.10, zs - 0.09, hw + 0.10, hw + 0.10, zs + 0.09),
                  piece="string courses")
        win_w = max(0.45, min(0.95, w * 0.14) * (1.0 - 0.10 * s))
        win_h = min(1.45, sh * 0.46)
        zw = zs + sh * 0.52
        n_w = 2 if w >= 6.0 else 1
        offs = (-w * 0.23, w * 0.23) if n_w == 2 else (0.0,)
        sh_w = win_w * 0.34
        for ox in offs:
            for side in range(4):
                if s == 0 and side == 0 and n_w == 1:
                    continue
                if side == 0:
                    m.add(DARK, *g.box(ox - win_w * 0.5, -hw - 0.04, zw - win_h * 0.5,
                                       ox + win_w * 0.5, -hw + 0.05, zw + win_h * 0.5), piece="windows")
                    m.add(STONE, *g.box(ox - win_w * 0.64, -hw - 0.10, zw - win_h * 0.5 - 0.09,
                                        ox + win_w * 0.64, -hw, zw - win_h * 0.5), piece="window sills")
                    m.add(STONE, *g.box(ox - win_w * 0.62, -hw - 0.10, zw + win_h * 0.5,
                                        ox + win_w * 0.62, -hw, zw + win_h * 0.5 + 0.12), piece="window sills")
                    for sgn in (-1.0, 1.0):
                        m.add(GREEN, *g.box(ox + sgn * (win_w * 0.5 + sh_w * 0.5) - sh_w * 0.48, -hw - 0.07,
                                            zw - win_h * 0.48,
                                            ox + sgn * (win_w * 0.5 + sh_w * 0.5) + sh_w * 0.48, -hw - 0.01,
                                            zw + win_h * 0.48), piece="shutters")
                elif side == 1:
                    m.add(DARK, *g.box(ox - win_w * 0.5, hw - 0.05, zw - win_h * 0.5,
                                       ox + win_w * 0.5, hw + 0.04, zw + win_h * 0.5), piece="windows")
                    m.add(STONE, *g.box(ox - win_w * 0.62, hw, zw - win_h * 0.5 - 0.09,
                                        ox + win_w * 0.62, hw + 0.09, zw - win_h * 0.5), piece="window sills")
                    for sgn in (-1.0, 1.0):
                        m.add(GREEN, *g.box(ox + sgn * (win_w * 0.5 + sh_w * 0.5) - sh_w * 0.48, hw + 0.01,
                                            zw - win_h * 0.48,
                                            ox + sgn * (win_w * 0.5 + sh_w * 0.5) + sh_w * 0.48, hw + 0.07,
                                            zw + win_h * 0.48), piece="shutters")
                elif side == 2:
                    m.add(DARK, *g.box(-hw - 0.04, ox - win_w * 0.5, zw - win_h * 0.5,
                                       -hw + 0.05, ox + win_w * 0.5, zw + win_h * 0.5), piece="windows")
                    m.add(STONE, *g.box(-hw - 0.09, ox - win_w * 0.62, zw - win_h * 0.5 - 0.09,
                                        -hw, ox + win_w * 0.62, zw - win_h * 0.5), piece="window sills")
                    for sgn in (-1.0, 1.0):
                        m.add(GREEN, *g.box(-hw - 0.07, ox + sgn * (win_w * 0.5 + sh_w * 0.5) - sh_w * 0.48,
                                            zw - win_h * 0.48, -hw - 0.01,
                                            ox + sgn * (win_w * 0.5 + sh_w * 0.5) + sh_w * 0.48,
                                            zw + win_h * 0.48), piece="shutters")
                else:
                    m.add(DARK, *g.box(hw - 0.05, ox - win_w * 0.5, zw - win_h * 0.5,
                                       hw + 0.04, ox + win_w * 0.5, zw + win_h * 0.5), piece="windows")
                    m.add(STONE, *g.box(hw, ox - win_w * 0.62, zw - win_h * 0.5 - 0.09,
                                        hw + 0.09, ox + win_w * 0.62, zw - win_h * 0.5), piece="window sills")
                    for sgn in (-1.0, 1.0):
                        m.add(GREEN, *g.box(hw + 0.01, ox + sgn * (win_w * 0.5 + sh_w * 0.5) - sh_w * 0.48,
                                            zw - win_h * 0.48, hw + 0.07,
                                            ox + sgn * (win_w * 0.5 + sh_w * 0.5) + sh_w * 0.48,
                                            zw + win_h * 0.48), piece="shutters")
    # arched fort entrance gateway with keystone, cornice, iron-strapped timber gate & entry steps
    dw, dh = min(1.6, w * 0.28), min(2.4, sh * 0.75)
    g.add_poly_y(m, STONE, g.arch_poly(dw * 1.28, dh + 0.24, "round", n=16), -hw - 0.14, -hw + 0.02,
                 piece="entry surround")
    m.add(STONE, *g.box(-dw * 0.72, -hw - 0.18, dh + 0.24, dw * 0.72, -hw, dh + 0.42), piece="entry surround")
    g.add_poly_y(m, BELIAN, g.arch_poly(dw, dh, "round", n=16), -hw - 0.16, -hw - 0.04, piece="fort gate")
    m.add(IRON, *g.box(-dw * 0.48, -hw - 0.18, dh * 0.28, dw * 0.48, -hw - 0.14, dh * 0.34), piece="gate straps")
    m.add(IRON, *g.box(-dw * 0.48, -hw - 0.18, dh * 0.56, dw * 0.48, -hw - 0.14, dh * 0.62), piece="gate straps")
    m.add(GRANITE, *g.box(-dw * 0.76, -hw - 0.62, 0.0, dw * 0.76, -hw - 0.12, 0.24), piece="entry steps")
    # projecting corbelled machicolation band & crenellated parapet wall
    par_over = 0.26
    par_h = 1.15
    m.add(STONE, *g.box(-hw - par_over, -hw - par_over, tot_h - 0.22, hw + par_over, hw + par_over, tot_h),
          piece="parapet cornice")
    n_corb = max(5, int(round(w / 0.70)))
    for i in range(n_corb):
        cpos = -hw + 0.35 + (w - 0.70) * i / max(1, n_corb - 1)
        m.add(GRANITE, *g.box(cpos - 0.12, -hw - par_over, tot_h - 0.56, cpos + 0.12, -hw, tot_h - 0.22),
              piece="corbels")
        m.add(GRANITE, *g.box(cpos - 0.12, hw, tot_h - 0.56, cpos + 0.12, hw + par_over, tot_h - 0.22),
              piece="corbels")
        m.add(GRANITE, *g.box(-hw - par_over, cpos - 0.12, tot_h - 0.56, -hw, cpos + 0.12, tot_h - 0.22),
              piece="corbels")
        m.add(GRANITE, *g.box(hw, cpos - 0.12, tot_h - 0.56, hw + par_over, cpos + 0.12, tot_h - 0.22),
              piece="corbels")
    # lower parapet breastwork + alternating crenellation merlons with coping caps
    pw = hw + par_over
    outer = sbox(-pw, -pw, pw, pw)
    inner = sbox(-pw + 0.38, -pw + 0.38, pw - 0.38, pw - 0.38)
    g.add_poly_z(m, LIME, outer.difference(inner), tot_h, tot_h + par_h * 0.45, piece="parapet wall")
    n_mer = max(3, int(round((2 * pw) / 1.15)))
    mw = (2 * pw) / (2 * n_mer - 1)
    for i in range(n_mer):
        xa = -pw + 2 * i * mw
        xb = min(pw, xa + mw)
        m.add(LIME, *g.box(xa, -pw, tot_h + par_h * 0.45, xb, -pw + 0.38, tot_h + par_h - 0.08), piece="merlons")
        m.add(LIME, *g.box(xa, pw - 0.38, tot_h + par_h * 0.45, xb, pw, tot_h + par_h - 0.08), piece="merlons")
        m.add(LIME, *g.box(-pw, xa, tot_h + par_h * 0.45, -pw + 0.38, xb, tot_h + par_h - 0.08), piece="merlons")
        m.add(LIME, *g.box(pw - 0.38, xa, tot_h + par_h * 0.45, pw, xb, tot_h + par_h - 0.08), piece="merlons")
        m.add(STONE, *g.box(xa - 0.03, -pw - 0.03, tot_h + par_h - 0.08, xb + 0.03, -pw + 0.41, tot_h + par_h),
              piece="merlon caps")
        m.add(STONE, *g.box(xa - 0.03, pw - 0.41, tot_h + par_h - 0.08, xb + 0.03, pw + 0.03, tot_h + par_h),
              piece="merlon caps")
        m.add(STONE, *g.box(-pw - 0.03, xa - 0.03, tot_h + par_h - 0.08, -pw + 0.41, xb + 0.03, tot_h + par_h),
              piece="merlon caps")
        m.add(STONE, *g.box(pw - 0.41, xa - 0.03, tot_h + par_h - 0.08, pw + 0.03, xb + 0.03, tot_h + par_h),
              piece="merlon caps")
    # roof terrace deck + central pitched stair monitor + colonial flagstaff with Brooke pennant
    m.add(TILE, *g.box(-pw + 0.38, -pw + 0.38, tot_h - 0.05, pw - 0.38, pw - 0.38, tot_h + 0.15), piece="roof deck")
    mon_w = min(2.4, w * 0.34)
    m.add(LIME, *g.box(-mon_w * 0.5, -mon_w * 0.5, tot_h + 0.15, mon_w * 0.5, mon_w * 0.5, tot_h + 1.45),
          piece="roof penthouse")
    z_mon = g.add_hip_roof(m, TILE, 0.0, 0.0, tot_h + 1.45, mon_w * 1.22, mon_w * 1.22, 0.85, piece="penthouse roof")
    m.add(GOLD, *g.cyl((0.0, 0.0, z_mon - 0.04), (0.0, 0.0, z_mon + 2.1), 0.045, 0.02, n=8), piece="flagstaff")
    m.add(YELLOW, *g.box(0.03, -0.02, z_mon + 1.35, 1.15, 0.02, z_mon + 1.98), piece="banner")
    m.add(RED, *g.box(0.03, -0.028, z_mon + 1.60, 1.15, 0.028, z_mon + 1.74), piece="banner stripe")
    if has_turret:
        tr = min(1.15, w * 0.19)
        tx, ty = hw - 0.10, -hw + 0.10
        m.add(GRANITE, *g.cyl((tx, ty, tot_h - 1.5), (tx, ty, tot_h - 0.2), tr * 0.30, tr, n=14),
              piece="turret corbel")
        m.add(LIME, *g.cyl((tx, ty, tot_h - 0.2), (tx, ty, tot_h + 1.75), tr, tr, n=14), piece="watch turret")
        m.add(STONE, *g.torus((tx, ty, tot_h + 1.70), (0, 0, 1), tr * 1.06, 0.07, n1=14, n2=6), piece="turret cornice")
        for k in range(4):
            ang = -math.pi * 0.85 + k * math.pi * 0.45
            u = np.array([math.cos(ang), math.sin(ang), 0.0])
            tan = np.array([-math.sin(ang), math.cos(ang), 0.0])
            m.add(DARK, *g.obox(np.array([tx, ty, tot_h + 0.85]) + u * tr, u * 0.06, tan * 0.08, np.array([0, 0, 0.34])),
                  piece="windows")
        m.add(TILE, *g.cyl((tx, ty, tot_h + 1.75), (tx, ty, tot_h + 3.05), tr * 1.18, 0.0, n=14),
              piece="turret roof")
        m.add(GOLD, *g.cyl((tx, ty, tot_h + 3.00), (tx, ty, tot_h + 3.55), 0.045, 0.008, n=8), piece="flagstaff")


# =========================================================================== 17. Brooke timber fort (belian blockhouse)
def _timber_fort(m: ds._Mesh, v):
    w, d, h, ov = v["width"], v["depth"], v["height"], v["overhang"]
    hw, hd = w * 0.5, d * 0.5
    f1 = h * 0.44
    f2 = h * 0.42
    rh = max(1.2, min(w, d) * 0.20)
    wall_t = 0.32
    # stone footings
    m.add(GRANITE, *g.box(-hw - 0.12, -hd - 0.12, 0.0, hw + 0.12, hd + 0.12, 0.35), piece="footings")
    # ground-floor hollow belian timber fortification around central courtyard
    ct_w, ct_d = max(1.8, w * 0.34), max(1.8, d * 0.34)
    g_out = sbox(-hw, -hd, hw, hd)
    g_in = sbox(-ct_w * 0.5, -ct_d * 0.5, ct_w * 0.5, ct_d * 0.5)
    g.add_poly_z(m, BELIAN, g_out.difference(g_in), 0.35, f1, piece="lower walls")
    # heavy corner & wall belian posts + front arched entry gate with portico hood & steps
    for px in np.linspace(-hw, hw, max(3, int(round(w / 2.8)) + 1)):
        for py in (-hd, hd):
            m.add(DARK, *g.box(px - 0.15, py - 0.15, 0.35, px + 0.15, py + 0.15, f1), piece="timber posts")
    for py in np.linspace(-hd, hd, max(3, int(round(d / 2.8)) + 1))[1:-1]:
        for px in (-hw, hw):
            m.add(DARK, *g.box(px - 0.15, py - 0.15, 0.35, px + 0.15, py + 0.15, f1), piece="timber posts")
    gate_h = min(f1 - 0.2, 2.35)
    m.add(TIMBER, *g.box(-1.15, -hd - 0.08, 0.35, 1.15, -hd + 0.12, gate_h), piece="fort gate")
    m.add(IRON, *g.box(-1.10, -hd - 0.11, 0.90, 1.10, -hd - 0.06, 1.00), piece="gate straps")
    m.add(IRON, *g.box(-1.10, -hd - 0.11, gate_h - 0.55, 1.10, -hd - 0.06, gate_h - 0.45), piece="gate straps")
    g.add_stairs(m, GRANITE, -1.35, 1.35, -hd - 0.95, -hd - 0.10, 0.0, 0.35, 2, piece="entry steps")
    # cantilevered corbel brackets supporting overhanging upper storey on ALL 4 sides
    n_cb_x = max(4, int(round(w / 1.6)))
    for bx in np.linspace(-hw + 0.6, hw - 0.6, n_cb_x):
        for sy in (-1.0, 1.0):
            m.add(BELIAN, *g.obox((bx, sy * (hd + ov * 0.42), f1 - 0.24),
                                  (0.11, 0, 0), (0, ov * 0.58, 0.12), (0, 0, 0.18)), piece="corbel brackets")
    n_cb_y = max(4, int(round(d / 1.6)))
    for by in np.linspace(-hd + 0.6, hd - 0.6, n_cb_y):
        for sx in (-1.0, 1.0):
            m.add(BELIAN, *g.obox((sx * (hw + ov * 0.42), by, f1 - 0.24),
                                  (ov * 0.58, 0, 0.12), (0, 0.11, 0), (0, 0, 0.18)), piece="corbel brackets")
    # overhanging upper floor gallery with moulded window sill band & continuous shuttered windows
    uhw, uhd = hw + ov, hd + ov
    u_out = sbox(-uhw, -uhd, uhw, uhd)
    u_in = sbox(-ct_w * 0.5, -ct_d * 0.5, ct_w * 0.5, ct_d * 0.5)
    g.add_poly_z(m, TIMBER, u_out.difference(u_in), f1, f1 + f2 * 0.38, piece="upper dado")
    m.add(LIME, *g.box(-uhw - 0.06, -uhd - 0.06, f1 + f2 * 0.35, uhw + 0.06, uhd + 0.06, f1 + f2 * 0.41),
          piece="window sill band")
    g.add_poly_z(m, TIMBER, u_out.difference(u_in), f1 + f2 * 0.82, f1 + f2, piece="upper frieze")
    u_win = sbox(-uhw + 0.12, -uhd + 0.12, uhw - 0.12, uhd - 0.12)
    g.add_poly_z(m, GREEN, u_win.difference(u_in), f1 + f2 * 0.41, f1 + f2 * 0.82, piece="shutters")
    for wx in np.linspace(-uhw + 0.18, uhw - 0.18, max(5, int(round(w / 1.3)))):
        m.add(BELIAN, *g.box(wx - 0.07, -uhd, f1 + f2 * 0.38, wx + 0.07, -uhd + 0.18, f1 + f2 * 0.85),
              piece="window posts")
        m.add(BELIAN, *g.box(wx - 0.07, uhd - 0.18, f1 + f2 * 0.38, wx + 0.07, uhd, f1 + f2 * 0.85),
              piece="window posts")
    for wy in np.linspace(-uhd + 0.18, uhd - 0.18, max(5, int(round(d / 1.3)))):
        m.add(BELIAN, *g.box(-uhw, wy - 0.07, f1 + f2 * 0.38, -uhw + 0.18, wy + 0.07, f1 + f2 * 0.85),
              piece="window posts")
        m.add(BELIAN, *g.box(uhw - 0.18, wy - 0.07, f1 + f2 * 0.38, uhw, wy + 0.07, f1 + f2 * 0.85),
              piece="window posts")
    # pitched belian shingle roof with wide eaves + decorative roof monitor cupola + gilded finial
    z_eave = f1 + f2
    z_top = g.add_hip_roof(m, TILE, 0.0, 0.0, z_eave, (uhw + 0.60) * 2.0, (uhd + 0.60) * 2.0, rh, piece="shingle roof")
    mw, md = ct_w * 0.36, ct_d * 0.36
    m.add(LIME, *g.box(-mw, -md, z_top - 0.25, mw, md, z_top + 0.82), piece="ridge monitor")
    m.add(GREEN, *g.box(-mw - 0.04, -md * 0.72, z_top + 0.10, mw + 0.04, md * 0.72, z_top + 0.66),
          piece="shutters")
    m.add(GREEN, *g.box(-mw * 0.72, -md - 0.04, z_top + 0.10, mw * 0.72, md + 0.04, z_top + 0.66),
          piece="shutters")
    z_mtop = g.add_hip_roof(m, BELIAN, 0.0, 0.0, z_top + 0.82, mw * 2.55, md * 2.55, 0.78, piece="monitor roof")
    m.add(GOLD, *g.cyl((0.0, 0.0, z_mtop - 0.04), (0.0, 0.0, z_mtop + 0.72), 0.05, 0.01, n=8), piece="ridge finial")


# =========================================================================== 18. Memorial obelisk on stepped pedestal
def _obelisk(m: ds._Mesh, v):
    h, bw, nst, ph = v["height"], v["base_w"], int(v["steps"]), v["pedestal_h"]
    # stepped granite base + 4 corner ceremonial bollards with draped iron chains
    sh = min(0.24, max(0.14, h * 0.032))
    step_tot = nst * sh
    for i in range(nst):
        wi = bw * (1.0 - 0.10 * i)
        m.add(GRANITE, *g.box(-wi * 0.5, -wi * 0.5, i * sh, wi * 0.5, wi * 0.5, (i + 1) * sh), piece="base steps")
    b_off = bw * 0.44
    b_h = min(0.75, max(0.32, bw * 0.24))
    b_r = max(0.055, bw * 0.038)
    corners = [(-b_off, -b_off), (b_off, -b_off), (b_off, b_off), (-b_off, b_off)]
    for cx, cy in corners:
        m.add(IRON, *g.cyl((cx, cy, sh), (cx, cy, sh + b_h), b_r, b_r * 0.72, n=10), piece="corner bollards")
        m.add(GOLD, *g.lathe([(0, -b_r), (b_r, 0), (0, b_r)], n=10, cx=cx, cy=cy, cz=sh + b_h + b_r * 0.6),
              piece="bollard caps")
    # draped catenary iron chains connecting bollards around perimeter
    for k in range(4):
        p0 = np.array([corners[k][0], corners[k][1], sh + b_h * 0.82])
        p1 = np.array([corners[(k + 1) % 4][0], corners[(k + 1) % 4][1], sh + b_h * 0.82])
        pts = [p0 * (1.0 - t) + p1 * t - np.array([0, 0, b_h * 0.26 * math.sin(math.pi * t)])
               for t in np.linspace(0.0, 1.0, 9)]
        m.add(IRON, *g.pipe(pts, max(0.014, b_r * 0.26), n=6), piece="corner bollards")
    # multi-stage moulded pedestal with cornice, bronze plaques & wreath medallions
    pw = bw * (1.0 - 0.10 * nst) * 0.92
    z_p0 = step_tot
    m.add(STONE, *g.box(-pw * 0.56, -pw * 0.56, z_p0, pw * 0.56, pw * 0.56, z_p0 + ph * 0.16), piece="pedestal base")
    m.add(STONE, *g.box(-pw * 0.50, -pw * 0.50, z_p0 + ph * 0.16, pw * 0.50, pw * 0.50, z_p0 + ph * 0.24),
          piece="pedestal base")
    m.add(LIME, *g.box(-pw * 0.44, -pw * 0.44, z_p0 + ph * 0.24, pw * 0.44, pw * 0.44, z_p0 + ph * 0.80),
          piece="pedestal dado")
    m.add(STONE, *g.box(-pw * 0.52, -pw * 0.52, z_p0 + ph * 0.80, pw * 0.52, pw * 0.52, z_p0 + ph * 0.90),
          piece="pedestal cornice")
    m.add(STONE, *g.box(-pw * 0.58, -pw * 0.58, z_p0 + ph * 0.90, pw * 0.58, pw * 0.58, z_p0 + ph),
          piece="pedestal cornice")
    # bronze inscription plaques + relief medallion wreaths on 4 sides of pedestal dado
    pl_w = pw * 0.58
    pl_z0, pl_z1 = z_p0 + ph * 0.30, z_p0 + ph * 0.72
    pl_zm = 0.5 * (pl_z0 + pl_z1)
    m.add(BRASS, *g.box(-pl_w * 0.5, -pw * 0.46, pl_z0, pl_w * 0.5, pw * 0.46, pl_z1), piece="plaques")
    m.add(BRASS, *g.box(-pw * 0.46, -pl_w * 0.5, pl_z0, pw * 0.46, pl_w * 0.5, pl_z1), piece="plaques")
    wr = min(pl_w * 0.24, (pl_z1 - pl_z0) * 0.32)
    for ax, pos in (((0, 1, 0), (0, -pw * 0.47, pl_zm)), ((0, 1, 0), (0, pw * 0.47, pl_zm)),
                    ((1, 0, 0), (-pw * 0.47, 0, pl_zm)), ((1, 0, 0), (pw * 0.47, 0, pl_zm))):
        m.add(GOLD, *g.torus(pos, ax, wr, max(0.015, wr * 0.22), n1=14, n2=6), piece="wreaths")
    # moulded shaft collar + tapering granite obelisk shaft + gilded pyramidion tip
    z_sh = z_p0 + ph
    rem = max(1.2, h - z_sh)
    pyr_h = min(rem * 0.17, pw * 0.58)
    sh_h = rem - pyr_h
    r0 = pw * 0.36 * math.sqrt(2.0)
    r1 = r0 * 0.58
    m.add(GRANITE, *g.prism_n(0, 0, z_sh, z_sh + min(0.24, sh_h * 0.08), r0 * 1.12, r0 * 1.04, n=4, phase=math.pi / 4.0),
          piece="obelisk shaft")
    m.add(GRANITE, *g.prism_n(0, 0, z_sh, z_sh + sh_h, r0, r1, n=4, phase=math.pi / 4.0), piece="obelisk shaft")
    m.add(GOLD, *g.prism_n(0, 0, z_sh + sh_h - 0.04, z_sh + sh_h + 0.04, r1 * 1.06, r1 * 1.06, n=4, phase=math.pi / 4.0),
          piece="pyramidion")
    m.add(GOLD, *g.prism_n(0, 0, z_sh + sh_h, z_sh + sh_h + pyr_h, r1, 0.0, n=4, phase=math.pi / 4.0),
          piece="pyramidion")


# =========================================================================== 19. Corner watch turret (bartizan)
def _bartizan(m: ds._Mesh, v):
    w, h, nc, rh = v["width"], v["height"], int(v["corbels"]), v["roof_h"]
    r = w * 0.5
    corb_h = min(h * 0.34, 0.95)
    body_h = max(0.8, h - corb_h)
    # All vertices MUST have y <= 0! Center turret cylinder at cy = -r * 0.45 clipped or recessed so max_y <= 0
    # Use a semicircular / 5-sided projecting bay whose flat back is at y = 0!
    def _semi_poly(rad, sides=10):
        a = np.linspace(math.pi, 2.0 * math.pi, sides + 1)
        pts = [(rad * math.cos(t), rad * math.sin(t)) for t in a]
        return orient(Polygon(pts), 1.0)

    # stepped conical corbel tiers hanging down from z = 0 to z = corb_h
    for i in range(nc):
        t = (i + 1) / nc
        ri = r * (0.28 + 0.72 * t)
        za = corb_h * i / nc
        zb = corb_h * (i + 1) / nc
        g.add_poly_z(m, GRANITE if i % 2 == 0 else STONE, _semi_poly(ri, 10), za, zb,
                     piece="corbel tiers" if i % 2 == 0 else "corbel bands")
    # turret drum body
    g.add_poly_z(m, LIME, _semi_poly(r, 12), corb_h, corb_h + body_h, piece="turret wall")
    # narrow vertical rifle slits around projecting face (strictly y <= 0)
    for k in range(3):
        ang = -math.pi * (0.22 + 0.28 * k)
        ca, sa = math.cos(ang), math.sin(ang)
        u = np.array([ca, sa, 0.0])
        tan = np.array([-sa, ca, 0.0])
        sc = u * (r * 0.97) + np.array([0, 0, corb_h + body_h * 0.52])
        m.add(DARK, *g.obox(sc, u * 0.05, tan * 0.055, np.array([0, 0, body_h * 0.26])), piece="rifle slits")
    # projecting battlement cornice ring
    g.add_poly_z(m, STONE, _semi_poly(r * 1.12, 12), corb_h + body_h - 0.14, corb_h + body_h + 0.06,
                 piece="cornice")
    # half-conical tiled spire roof (loft of shrinking half-polygons with back edge at y = 0!)
    z_rf = corb_h + body_h + 0.06
    a = np.linspace(math.pi, 2.0 * math.pi, 13)
    rings = []
    for k in range(6):
        t = k / 5.0
        rk = max(0.03, r * 1.18 * (1.0 - t))
        zk = z_rf + rh * t
        ring = np.column_stack([rk * np.cos(a), rk * np.sin(a), np.full(len(a), zk)])
        rings.append(ring)
    m.add(TILE, *g.loft(rings, closed=False), piece="turret spire")
    # gilded finial at spire apex (cy = -0.04 so y <= 0!)
    m.add(GOLD, *g.cyl((0.0, -0.04, z_rf + rh - 0.05), (0.0, -0.04, z_rf + rh + 0.42), 0.035, 0.008, n=8),
          piece="finial")


# =========================================================================== 20. Courthouse clock tower (colonial baroque)
def _baroque_tower(m: ds._Mesh, v):
    w, h, stages, dh = v["width"], v["height"], int(v["stages"]), v["dome_h"]
    hw = w * 0.5
    lan_h = max(1.1, dh * 0.65)
    body_h = max(4.0, h - dh - lan_h)
    base_h = min(3.2, body_h * 0.32)
    clk_h = min(2.8, body_h * 0.26)
    mid_h = max(1.2, body_h - base_h - clk_h)

    # stage 1: rusticated open arched porch base (4 piers + arches!)
    pier = w * 0.26
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px, py = sx * (hw - pier * 0.5), sy * (hw - pier * 0.5)
            m.add(GRANITE, *g.box(px - pier * 0.56, py - pier * 0.56, 0.0, px + pier * 0.56, py + pier * 0.56, 0.36),
                  piece="base plinth")
            m.add(LIME, *g.box(px - pier * 0.5, py - pier * 0.5, 0.36, px + pier * 0.5, py + pier * 0.5, base_h),
                  piece="porch piers")
    # spandrel arch headers bridging the 4 corner piers
    arch_h = base_h * 0.34
    m.add(LIME, *g.box(-hw, -hw, base_h - arch_h, hw, hw, base_h), piece="porch arches")
    m.add(STONE, *g.box(-hw - 0.14, -hw - 0.14, base_h - 0.18, hw + 0.14, hw + 0.14, base_h + 0.08),
          piece="string courses")

    # middle shaft stages with corner pilasters & recessed louvered windows
    n_mid = max(1, stages - 2)
    sh_m = mid_h / n_mid
    sw_w = w * 0.88
    shw = sw_w * 0.5
    for s in range(n_mid):
        za = base_h + 0.08 + s * sh_m
        zb = za + sh_m
        m.add(LIME, *g.box(-shw, -shw, za, shw, shw, zb), piece="tower shaft")
        # corner pilasters
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                m.add(STONE, *g.box(sx * shw - 0.16, sy * shw - 0.16, za, sx * shw + 0.16, sy * shw + 0.16, zb),
                      piece="pilasters")
        # arched window recess on all 4 faces
        zm = 0.5 * (za + zb)
        ww, wh = sw_w * 0.28, sh_m * 0.48
        m.add(DARK, *g.box(-ww * 0.5, -shw - 0.04, zm - wh * 0.5, ww * 0.5, shw + 0.04, zm + wh * 0.5),
              piece="windows")
        m.add(DARK, *g.box(-shw - 0.04, -ww * 0.5, zm - wh * 0.5, shw + 0.04, ww * 0.5, zm + wh * 0.5),
              piece="windows")
        m.add(STONE, *g.box(-shw - 0.14, -shw - 0.14, zb - 0.12, shw + 0.14, shw + 0.14, zb + 0.06),
              piece="string courses")

    # clock stage with 4 round clock faces under baroque triangular pediments
    z_clk = base_h + 0.08 + mid_h
    cw = sw_w * 0.96
    chw = cw * 0.5
    m.add(LIME, *g.box(-chw, -chw, z_clk, chw, chw, z_clk + clk_h), piece="clock stage")
    m.add(STONE, *g.box(-chw - 0.18, -chw - 0.18, z_clk + clk_h - 0.16, chw + 0.18, chw + 0.18, z_clk + clk_h + 0.08),
          piece="clock cornice")
    dr = min(chw * 0.66, clk_h * 0.36)
    cz = z_clk + clk_h * 0.50
    for face, (cx, cy) in (("-y", (0.0, -chw)), ("+y", (0.0, chw)), ("-x", (-chw, 0.0)), ("+x", (chw, 0.0))):
        _add_clock_dial(m, cx, cy, cz, dr, face, hour=10, minute=10)
    # 4 corner urn finials on clock cornice
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(STONE, *g.cyl((sx * chw, sy * chw, z_clk + clk_h + 0.08),
                                (sx * chw, sy * chw, z_clk + clk_h + 0.55), 0.14, 0.06, n=10), piece="corner finials")

    # open octagonal bell lantern cupola + copper ogee dome + gilt finial
    z_lan = z_clk + clk_h + 0.08
    lr = chw * 0.72
    m.add(STONE, *g.prism_n(0, 0, z_lan, z_lan + 0.24, lr * 1.12, lr * 1.04, n=8, phase=math.pi / 8),
          piece="lantern base")
    for k in range(8):
        ang = math.pi / 8.0 + k * math.pi / 4.0
        px, py = lr * 0.90 * math.cos(ang), lr * 0.90 * math.sin(ang)
        m.add(LIME, *g.cyl((px, py, z_lan + 0.24), (px, py, z_lan + lan_h), 0.09, n=8), piece="lantern posts")
    # hanging bronze bell inside lantern
    m.add(BRASS, *g.lathe([(0, 0), (lr * 0.36, 0), (lr * 0.24, 0.28), (lr * 0.20, 0.52), (0, 0.58)],
                          n=12, cz=z_lan + 0.38), piece="bell")
    m.add(STONE, *g.prism_n(0, 0, z_lan + lan_h, z_lan + lan_h + 0.18, lr * 1.15, lr * 1.18, n=8, phase=math.pi / 8),
          piece="lantern cornice")
    _add_ogee_dome(m, COPPER, lr * 1.06, dh, z0=z_lan + lan_h + 0.18, n=18, ribs=8, rib_col=GOLD,
                   piece="baroque dome")
    z_top = z_lan + lan_h + 0.18 + dh
    m.add(GOLD, *g.cyl((0, 0, z_top - 0.05), (0, 0, z_top + 0.85), 0.05, 0.01, n=8), piece="spire finial")


# =========================================================================== design table & registration
DESIGNS = (
    ds.Design("co_corner_quoins", KIND, "Corner quoins", "facade",
              "Alternating raised stone corner quoins above banded rustication with moulded plinth and cornice.",
              (_P("width", "Width", 1.2, 0.8, 3.0, 0.1), _P("height", "Height", 3.6, 1.5, 8.0, 0.2),
               _P("course", "Block height", 0.35, 0.2, 0.6, 0.05), _P("relief", "Projection", 0.08, 0.03, 0.2, 0.01))),
    ds.Design("co_iron_gate", KIND, "Spear-top gate", "ground",
              "Two-leaf colonial iron gate with spear tips, scrollwork and ball-topped masonry piers.",
              (_P("width", "Gate width", 3.6, 2.0, 8.0, 0.2), _P("height", "Gate height", 2.4, 1.5, 4.0, 0.1),
               _P("spacing", "Bar spacing", 0.14, 0.08, 0.22, 0.02), _P("pier", "Pier size", 0.55, 0.35, 0.9, 0.05))),
    ds.Design("co_coffered_ceiling", KIND, "Coffer ceiling", "ground",
              "Colonial panelled ceiling grid of moulded timber beams, sunken coffers and gilded centre rosettes.",
              (_P("width", "Width", 5.0, 3.0, 12.0, 0.5), _P("depth", "Depth", 4.0, 3.0, 10.0, 0.5),
               _P("cols", "Bays across", 4, 2, 8, 1, "", 0), _P("rows", "Bays deep", 3, 2, 6, 1, "", 0),
               _P("coffer", "Coffer depth", 0.25, 0.08, 0.45, 0.05))),
    ds.Design("co_roof_cupola", KIND, "Roof cupola", "ground",
              "Polygonal colonial roof cupola lantern with glazed bays, corner posts, copper ogee dome and finial.",
              (_P("width", "Width", 2.2, 1.0, 4.0, 0.2), _P("height", "Height", 3.8, 2.0, 6.0, 0.2),
               _P("sides", "Sides", 8, 4, 8, 1, "", 0), _P("roof", "Dome height", 1.2, 0.6, 2.5, 0.1))),
    ds.Design("co_arched_window", KIND, "Hooded window", "wall",
              "Round-arched colonial window framed by radiating stone voussoirs, proud keystone, hood and sill.",
              (_P("width", "Width", 1.2, 0.6, 2.2, 0.1), _P("height", "Height", 2.2, 1.2, 4.0, 0.1),
               _P("depth", "Push in", 0.35, 0.15, 0.6, 0.05), _P("voussoirs", "Voussoirs", 11, 5, 19, 1, "", 0))),
    ds.Design("co_verandah_column", KIND, "Verandah post", "ground",
              "Slender fluted cast-iron verandah column with moulded base, leafy capital and scroll lace brackets.",
              (_P("height", "Height", 3.2, 2.5, 5.0, 0.1), _P("diameter", "Diameter", 0.20, 0.10, 0.26, 0.02),
               _P("brackets", "Brackets", 2, 0, 4, 1, "", 0), _P("reach", "Bracket reach", 0.68, 0.3, 1.0, 0.05))),
    ds.Design("co_post_counter", KIND, "Post counter", "ground",
              "Panelled colonial post office counter topped with brass stanchions, bars and arched service wickets.",
              (_P("length", "Length", 4.5, 2.0, 12.0, 0.5), _P("height", "Counter height", 1.05, 0.9, 1.25, 0.05),
               _P("screen_h", "Grille height", 1.1, 0.6, 1.8, 0.1), _P("windows", "Wickets", 3, 1, 8, 1, "", 0))),
    ds.Design("co_wall_clock", KIND, "Wall clock", "facade",
              "Moulded colonial wall clock dial with raised hour markers, brass hands and framed stone surround.",
              (_P("width", "Width", 1.2, 0.8, 2.5, 0.1), _P("depth", "Projection", 0.18, 0.08, 0.35, 0.02),
               _P("hour", "Hour", 10, 1, 12, 1, "", 0), _P("minute", "Minute", 10, 0, 55, 5, "", 0))),
    ds.Design("co_courtroom_bench", KIND, "Courtroom dock", "ground",
              "Raised magistrate bench on a stepped dais with carved canopied backboard, clerk desk and dock rail.",
              (_P("width", "Width", 4.2, 2.0, 8.0, 0.2), _P("platform", "Dais height", 0.6, 0.3, 1.2, 0.1),
               _P("back_h", "Back height", 2.6, 1.5, 4.0, 0.2), _P("depth", "Depth", 2.4, 1.5, 3.5, 0.1))),
    ds.Design("co_corinthian_col", KIND, "Corinthian column", "ground",
              "Fluted classical Corinthian column with Attic base, double-tier acanthus capital and corner volutes.",
              (_P("height", "Height", 5.4, 3.0, 12.0, 0.2), _P("diameter", "Diameter", 0.55, 0.3, 1.2, 0.05),
               _P("flutes", "Flutes", 16, 0, 24, 1, "", 0), _P("pedestal", "Pedestal", 0.8, 0.0, 1.6, 0.1))),
    ds.Design("co_grand_portico", KIND, "Grand portico", "ground",
              "Classical colonial temple portico of giant-order columns on a stepped podium beneath a pediment.",
              (_P("width", "Width", 9.0, 5.0, 18.0, 0.5), _P("depth", "Depth", 3.2, 2.0, 5.5, 0.2),
               _P("height", "Height", 5.2, 3.5, 9.0, 0.2), _P("columns", "Columns", 6, 4, 10, 1, "", 0),
               _P("steps", "Steps", 4, 1, 6, 1, "", 0))),
    ds.Design("co_urn_finial", KIND, "Urn finial", "ground",
              "Turned classical stone urn or ball finial on a moulded square pedestal for piers and parapets.",
              (_P("height", "Height", 1.1, 0.4, 1.8, 0.1), _P("width", "Width", 0.52, 0.25, 0.9, 0.05),
               _P("ribs", "Gadroon ribs", 12, 0, 24, 1, "", 0), _P("style", "Ball style", 0, 0, 1, 1, "", 0))),
    ds.Design("co_belvedere", KIND, "Roof belvedere", "ground",
              "Open square colonial rooftop lookout pavilion with columns, balustrade, cornice and hipped roof.",
              (_P("width", "Width", 4.0, 2.0, 8.0, 0.2), _P("height", "Height", 3.4, 2.5, 5.0, 0.2),
               _P("cols_side", "Posts per side", 3, 2, 4, 1, "", 0),
               _P("pitch", "Roof pitch", 24, 10, 40, 2, "°", 0))),
    ds.Design("co_flagstaff", KIND, "Colonial mast", "ground",
              "Tapered colonial flagstaff on a stepped stone base with yardarm, gaff, rigging and flying banner.",
              (_P("height", "Mast height", 10.0, 6.0, 20.0, 0.5), _P("yardarm", "Yardarm", 3.8, 2.0, 7.0, 0.2),
               _P("steps", "Base steps", 3, 1, 4, 1, "", 0), _P("flag", "Flag length", 2.2, 0.8, 3.0, 0.2))),
    ds.Design("co_lighthouse", KIND, "Lighthouse", "ground",
              "Tapered coastal lighthouse tower with red warning bands, gallery rail, lantern room and copper dome.",
              (_P("height", "Height", 14.0, 8.0, 30.0, 1.0), _P("base_d", "Base width", 4.4, 3.0, 8.0, 0.2),
               _P("sides", "Sides", 16, 8, 24, 1, "", 0), _P("gallery", "Gallery width", 0.7, 0.4, 1.2, 0.1))),
    ds.Design("co_brookes_fort", KIND, "Brooke keep", "ground",
              "Square whitewashed Brooke fort keep with battered plinth, machicolated battlements and watch turret.",
              (_P("width", "Width", 7.0, 4.0, 12.0, 0.5), _P("storeys", "Storeys", 3, 1, 4, 1, "", 0),
               _P("storey_h", "Storey height", 3.0, 2.5, 4.5, 0.1), _P("turret", "Watch turret", 1, 0, 1, 1, "", 0))),
    ds.Design("co_timber_fort", KIND, "Timber blockhouse", "ground",
              "Two-storey Sarawak belian blockhouse around a courtyard with overhanging shuttered upper gallery.",
              (_P("width", "Width", 12.0, 8.0, 24.0, 0.5), _P("depth", "Depth", 10.0, 8.0, 20.0, 0.5),
               _P("height", "Wall height", 6.4, 4.5, 9.0, 0.2), _P("overhang", "Overhang", 0.6, 0.3, 1.0, 0.1))),
    ds.Design("co_obelisk", KIND, "Stone obelisk", "ground",
              "Tapering granite memorial obelisk with pyramidion tip on a stepped base and bronze-plaqued pedestal.",
              (_P("height", "Height", 7.0, 3.0, 18.0, 0.5), _P("base_w", "Base width", 2.8, 1.2, 6.0, 0.2),
               _P("steps", "Base steps", 3, 1, 5, 1, "", 0), _P("pedestal_h", "Pedestal", 2.0, 0.8, 4.0, 0.2))),
    ds.Design("co_bartizan", KIND, "Watch bartizan", "facade",
              "Projecting fort corner watch turret supported on stepped stone corbels with rifle slits and spire.",
              (_P("width", "Width", 1.6, 1.0, 3.0, 0.1), _P("height", "Body height", 3.0, 1.5, 4.5, 0.2),
               _P("corbels", "Corbel steps", 4, 2, 6, 1, "", 0), _P("roof_h", "Spire height", 1.1, 0.5, 2.0, 0.1))),
    ds.Design("co_baroque_tower", KIND, "Baroque tower", "ground",
              "Colonial baroque courthouse clock tower with arched porch, four clock dials, bell cupola and dome.",
              (_P("width", "Width", 4.2, 2.5, 6.0, 0.2), _P("height", "Height", 14.0, 8.0, 24.0, 0.5),
               _P("stages", "Stages", 3, 2, 5, 1, "", 0), _P("dome_h", "Dome height", 2.4, 1.2, 4.0, 0.2))),
)

BUILDERS = {
    "co_corner_quoins": _corner_quoins,
    "co_iron_gate": _iron_gate,
    "co_coffered_ceiling": _coffered_ceiling,
    "co_roof_cupola": _roof_cupola,
    "co_arched_window": _arched_window,
    "co_verandah_column": _verandah_column,
    "co_post_counter": _post_counter,
    "co_wall_clock": _wall_clock,
    "co_courtroom_bench": _courtroom_bench,
    "co_corinthian_col": _corinthian_col,
    "co_grand_portico": _grand_portico,
    "co_urn_finial": _urn_finial,
    "co_belvedere": _belvedere,
    "co_flagstaff": _flagstaff,
    "co_lighthouse": _lighthouse,
    "co_brookes_fort": _brookes_fort,
    "co_timber_fort": _timber_fort,
    "co_obelisk": _obelisk,
    "co_bartizan": _bartizan,
    "co_baroque_tower": _baroque_tower,
}

OUTLINES = {
    "co_arched_window": lambda w, h: g.arch_outline(w, h, "round", n=24),
}

sw.register(DESIGNS, BUILDERS, outlines=OUTLINES)
