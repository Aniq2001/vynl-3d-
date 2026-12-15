"""Modern Sarawak civic, riverine, Sikh and Hindu architectural pieces, part 2 (items 17-32):
musical fountain basin, stepped open-air amphitheatre, floating rumah rakit raft house, Miri
Grand Old Lady timber oil derrick, suspension bridge portal towers and cables, Rajang express
boat, floating pontoon with hinged gangway, Tamu market stall row, Sibu swan sculpture and lamp
posts, Gurdwara lotus dome with kalash, Sikh Nishan Sahib flagpole, Hindu sanctum doorway with
makara arch, Dravidian vimana shrine tower, temple dhwajasthambam flagstaff, raja gopuram
gateway tower, and carved Hindu mandapam hall pillar.

Every solid is closed and faces outwards (using design_sw_geo helpers). Coordinates match
designs.py: x across, y away from front (into wall for wall pieces), z up from bottom-middle."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon, box as sbox

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
CAT = "Modern"

# Dedicated palette colours for Sikh, Hindu & riverine structures
SAFFRON = (240, 140, 26)
WATER_BLUE = (76, 152, 198)
WATER_JET = (176, 224, 246)
CHARCOAL = (52, 56, 64)
CREAM_STONE = (232, 224, 206)
TEMPLE_OCHRE = (224, 168, 86)
TEMPLE_BLUE = (62, 114, 174)
EXTRA_WORDS = {
    SAFFRON: "saffron cloth",
    WATER_BLUE: "water",
    WATER_JET: "water jets",
    CHARCOAL: "dark steel",
    CREAM_STONE: "cream stone",
    TEMPLE_OCHRE: "temple ochre",
    TEMPLE_BLUE: "temple blue",
}


def _add_kalasam(m: ds._Mesh, col, cx: float, cy: float, z0: float, h: float, piece: str):
    """Turned Hindu/Sikh kalash/kalasam sacred pot spire finial."""
    r = max(0.06, h * 0.28)
    prof = [
        (0.0, 0.0), (r * 0.65, 0.0), (r * 0.48, h * 0.14),
        (r * 1.02, h * 0.36), (r * 0.92, h * 0.54),
        (r * 0.36, h * 0.68), (r * 0.52, h * 0.76),
        (r * 0.16, h * 0.88), (0.0, h),
    ]
    m.add(col, *g.lathe(prof, n=12, cx=cx, cy=cy, cz=z0), piece=piece)


# =========================================================================== 17. Musical fountain basin
def _musical_fountain(m: ds._Mesh, v):
    dia, rim_h = v["diameter"], v["rim_h"]
    rings = int(round(v["rings"]))
    jet_h = v["jet_h"]
    R = dia / 2.0

    # Stepped circular granite basin outer wall + projecting coping rim
    wall_t = max(0.28, min(0.65, R * 0.09))
    base_h = max(0.14, rim_h * 0.30)
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, base_h, R + 0.25, R + 0.22, n=28), piece="basin floor")
    ring_poly = Point(0, 0).buffer(R, quad_segs=24).difference(Point(0, 0).buffer(max(0.5, R - wall_t), quad_segs=24))
    g.add_poly_z(m, sw.GRANITE, ring_poly, base_h, rim_h, piece="basin wall")
    cop_poly = Point(0, 0).buffer(R + 0.08, quad_segs=24).difference(
        Point(0, 0).buffer(max(0.4, R - wall_t - 0.06), quad_segs=24))
    g.add_poly_z(m, CREAM_STONE, cop_poly, rim_h, rim_h + 0.10, piece="coping rim")

    # Water surface disc inside basin
    wz = max(base_h + 0.05, rim_h - 0.08)
    m.add(WATER_BLUE, *g.prism_n(0, 0, base_h, wz, max(0.5, R - wall_t + 0.02),
                                 max(0.5, R - wall_t + 0.02), n=28), piece="water surface")

    # Central bronze multi-tier nozzle pedestal + vertical central water plume
    m.add(ds.BRASS, *g.cyl((0, 0, base_h), (0, 0, wz + 0.45), max(0.28, R * 0.08), max(0.14, R * 0.045), n=14),
          piece="centre nozzle")
    m.add(WATER_JET, *g.cyl((0, 0, wz + 0.42), (0, 0, wz + jet_h),
                            max(0.08, R * 0.032), max(0.22, R * 0.065), n=12), piece="water jets")

    # Concentric nozzle rings with brass jets and parabolic arching water streams
    for rk in range(1, rings + 1):
        rr = (R - wall_t) * (0.28 + 0.56 * rk / float(rings))
        m.add(ds.BRASS, *g.torus((0, 0, wz + 0.06), (0, 0, 1), rr, 0.045, n1=24, n2=6), piece="nozzle rings")
        n_jets = max(6, min(14, 4 + rk * 4))
        jh = jet_h * (0.82 - 0.10 * rk)
        r_target = rr * 0.30
        for j in range(n_jets):
            a = 2.0 * math.pi * j / n_jets + rk * 0.35
            ca, sa = math.cos(a), math.sin(a)
            m.add(ds.BRASS, *g.cyl((rr * ca, rr * sa, wz), (rr * ca, rr * sa, wz + 0.22), 0.045, 0.028, n=6),
                  piece="nozzle rings")
            pts = []
            for s in np.linspace(0.0, 1.0, 7):
                rc = rr * (1.0 - s) + r_target * s
                zc = wz + 0.18 + jh * 4.0 * s * (1.0 - s) * 0.85
                pts.append((rc * ca, rc * sa, max(wz + 0.04, zc)))
            m.add(WATER_JET, *g.pipe(pts, np.linspace(0.035, 0.065, 7), n=6), piece="water jets")


# =========================================================================== 18. Stepped open-air amphitheatre
def _amphitheatre(m: ds._Mesh, v):
    sr = v["stage_r"]
    rows = int(round(v["rows"]))
    arc_deg = v["arc_deg"]
    aisles = int(round(v["aisles"]))
    step_h = 0.40
    tread = 0.80

    # Round raised performance stage deck + low stone proscenium curb
    stage_h = 0.45
    m.add(CREAM_STONE, *g.prism_n(0, 0, 0.0, stage_h, sr, sr, n=28), piece="stage deck")
    curb_a = np.linspace(-math.pi * 0.85, -math.pi * 0.15, 13)
    c_out = [(sr * math.cos(a), sr * math.sin(a)) for a in curb_a]
    c_in = [((sr - 0.35) * math.cos(a), (sr - 0.35) * math.sin(a)) for a in reversed(curb_a)]
    g.add_poly_z(m, sw.GRANITE, Polygon(c_out + c_in).buffer(0), stage_h, stage_h + 0.55, piece="stage curb")

    # Concentric fan seating tiers wrapping around +y facing the stage
    arc_rad = math.radians(arc_deg)
    a0 = math.pi / 2.0 - arc_rad / 2.0
    a1 = math.pi / 2.0 + arc_rad / 2.0
    n_seg = max(14, int(round(arc_deg / 10.0)))
    angs = np.linspace(a0, a1, n_seg + 1)

    for row in range(rows):
        ra = sr + 0.65 + row * tread
        rb = ra + tread
        zt = stage_h + (row + 1) * step_h
        out_p = [(rb * math.cos(a), rb * math.sin(a)) for a in angs]
        in_p = [(ra * math.cos(a), ra * math.sin(a)) for a in reversed(angs)]
        g.add_poly_z(m, ds.CONCRETE, Polygon(out_p + in_p).buffer(0), 0.0, zt - 0.06, piece="seat tiers")
        # Terracotta/timber bench seat cap
        cap_o = [((ra + tread * 0.68) * math.cos(a), (ra + tread * 0.68) * math.sin(a)) for a in angs]
        g.add_poly_z(m, sw.TERRACOTTA, Polygon(cap_o + in_p).buffer(0), zt - 0.06, zt, piece="seat caps")

    # Outer curved perimeter stone retaining parapet
    r_outer = sr + 0.65 + rows * tread
    z_top = stage_h + rows * step_h
    wo = [((r_outer + 0.42) * math.cos(a), (r_outer + 0.42) * math.sin(a)) for a in angs]
    wi = [(r_outer * math.cos(a), r_outer * math.sin(a)) for a in reversed(angs)]
    g.add_poly_z(m, sw.GRANITE, Polygon(wo + wi).buffer(0), 0.0, z_top + 0.85, piece="back wall")

    # Radial aisle flights of half-height intermediate steps
    if aisles > 0:
        a_list = [0.5 * (a0 + a1)] if aisles == 1 else list(np.linspace(a0 + 0.18, a1 - 0.18, aisles))
        aw = 0.55
        for ang in a_list:
            ca, sa = math.cos(ang), math.sin(ang)
            rad_v = np.array([ca, sa, 0.0])
            tan_v = np.array([-sa, ca, 0.0])
            for row in range(rows):
                for half in (0, 1):
                    rc = sr + 0.65 + row * tread + (half + 0.5) * (tread * 0.5)
                    zh = stage_h + row * step_h + (half + 1) * (step_h * 0.5)
                    c = rad_v * rc + np.array([0.0, 0.0, zh * 0.5])
                    m.add(CREAM_STONE, *g.obox(c, rad_v * (tread * 0.26), tan_v * aw, (0, 0, zh * 0.5)),
                          piece="aisle steps")


# =========================================================================== 19. Floating raft house (rumah rakit)
def _rumah_rakit(m: ds._Mesh, v):
    L, W, wh, pitch = v["length"], v["width"], v["wall_h"], v["pitch"]
    hl, hw = L / 2.0, W / 2.0
    apron_d = max(1.1, min(2.0, W * 0.32))
    raft_l = L + 1.1
    raft_w = W + apron_d + 0.8
    log_r = 0.24

    # Parallel bundle of heavy buoyant timber logs along X
    n_logs = max(4, int(round(raft_w / (log_r * 2.25))))
    ys_log = np.linspace(-raft_w / 2.0 + log_r, raft_w / 2.0 - log_r, n_logs)
    for y in ys_log:
        m.add(sw.BELIAN, *g.cyl((-raft_l / 2.0, y, log_r), (raft_l / 2.0, y, log_r), log_r, n=10), piece="log floats")

    # Cross-bearers binding the raft logs together
    deck_z0 = log_r * 2.0
    n_cb = max(4, int(round(raft_l / 1.4)))
    for x in np.linspace(-raft_l * 0.45, raft_l * 0.45, n_cb):
        m.add(sw.BELIAN, *g.box(x - 0.07, -raft_w / 2.0, deck_z0, x + 0.07, raft_w / 2.0, deck_z0 + 0.12),
              piece="cross bearers")

    # Planked raft deck apron extending forward (-y) as a riverside washing verandah
    deck_z = deck_z0 + 0.18
    m.add(sw.TIMBER_LIGHT, *g.box(-raft_l * 0.48, -raft_w * 0.48, deck_z0 + 0.12,
                                  raft_l * 0.48, raft_w * 0.48, deck_z), piece="deck apron")

    # Cabin set slightly back (+y) leaving open front apron
    cy = apron_d * 0.36
    y0, y1 = cy - hw, cy + hw
    m.add(sw.TIMBER_LIGHT, *g.box(-hl, y0, deck_z, hl, y1, deck_z + wh), piece="plank walls")
    # Vertical corner studs & battens
    for sx in (-1.0, 1.0):
        for sy_p in (y0, y1):
            m.add(sw.BELIAN, *g.box(sx * hl - 0.07, sy_p - 0.07, deck_z, sx * hl + 0.07, sy_p + 0.07, deck_z + wh),
                  piece="wall framing")
    # Front doorway + timber shuttered windows
    dw, dh = min(0.95, L * 0.25), min(1.85, wh * 0.80)
    m.add(sw.BELIAN, *g.box(-dw / 2, y0 - 0.06, deck_z, dw / 2, y0 + 0.02, deck_z + dh), piece="door and windows")
    if L >= 4.2:
        for sx in (-1.0, 1.0):
            wx = sx * (hl * 0.56)
            m.add(sw.BELIAN, *g.box(wx - 0.42, y0 - 0.06, deck_z + wh * 0.42,
                                    wx + 0.42, y0 + 0.02, deck_z + wh * 0.80), piece="door and windows")

    # Gable walls & overhanging atap palm thatch gable roof
    eave_z = deck_z + wh
    roof_top = g.add_gable_roof(m, sw.ATAP, 0.0, cy, eave_z - 0.08, L, W, pitch,
                                thick=0.12, overhang=0.55, ridge_along_x=True, piece="gable roof")
    # Gable end triangles closing the attic under the roof
    rise = (W / 2.0) * math.tan(math.radians(pitch))
    gable_tri = Polygon([(y0, eave_z), (y1, eave_z), (cy, eave_z + rise)])
    g.add_poly_x(m, sw.TIMBER_LIGHT, gable_tri, -hl, -hl + 0.12, piece="plank walls")
    g.add_poly_x(m, sw.TIMBER_LIGHT, gable_tri, hl - 0.12, hl, piece="plank walls")
    m.add(sw.BELIAN, *g.box(-hl - 0.60, cy - 0.07, roof_top - 0.05, hl + 0.60, cy + 0.07, roof_top + 0.07),
          piece="ridge cap")

    # Corner mooring guide posts with coiled rattan mooring collars
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px, py = sx * (raft_l * 0.44), sy * (raft_w * 0.44)
            m.add(sw.BELIAN, *g.cyl((px, py, 0.0), (px, py, deck_z + 1.45), 0.09, 0.08, n=8), piece="mooring posts")
            m.add(sw.RATTAN, *g.torus((px, py, deck_z + 0.45), (0, 0, 1), 0.13, 0.035, n1=12, n2=6),
                  piece="mooring ropes")


# =========================================================================== 20. Timber oil derrick (Grand Old Lady)
def _oil_derrick(m: ds._Mesh, v):
    H, base_w, top_w = v["height"], v["base"], v["top"]
    tiers = int(round(v["tiers"]))
    hb, ht = base_w / 2.0, top_w / 2.0
    floor_h = 0.75

    # Concrete foundation plinth + heavy timber derrick floor deck + access steps
    m.add(ds.CONCRETE, *g.box(-hb - 0.45, -hb - 0.45, 0.0, hb + 0.45, hb + 0.45, floor_h * 0.55),
          piece="footings")
    m.add(sw.TIMBER_LIGHT, *g.box(-hb - 0.20, -hb - 0.20, floor_h * 0.55, hb + 0.20, hb + 0.20, floor_h),
          piece="derrick floor")
    g.add_stairs(m, sw.BELIAN, -0.75, 0.75, -hb - 1.15, -hb - 0.18, 0.0, floor_h, steps=4, piece="access steps")
    # Timber perimeter safety railings on back and left edges of derrick floor
    g.add_balustrade(m, sw.BELIAN, (-hb - 0.12, -hb - 0.12, floor_h), (-hb - 0.12, hb + 0.12, floor_h),
                     h=0.95, spacing=1.5, post_r=0.05, piece="access steps")
    g.add_balustrade(m, sw.BELIAN, (-hb - 0.12, hb + 0.12, floor_h), (hb + 0.12, hb + 0.12, floor_h),
                     h=0.95, spacing=1.5, post_r=0.05, piece="access steps")

    # Four tapered corner belian legs rising from base_w square to top_w square
    crown_z = H - 1.2
    leg_r0 = max(0.14, base_w * 0.028)
    leg_r1 = max(0.10, top_w * 0.075)
    corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]

    def corner_pt(c_idx, z):
        u = (z - floor_h) / max(crown_z - floor_h, 1e-6)
        hw = hb * (1.0 - u) + ht * u
        sx, sy = corners[c_idx]
        return np.array([sx * hw, sy * hw, z], float)

    for c_idx in range(4):
        m.add(sw.BELIAN, *g.cyl(corner_pt(c_idx, floor_h), corner_pt(c_idx, crown_z), leg_r0, leg_r1, n=8),
              piece="corner legs")

    # Horizontal perimeter girts + diagonal X-bracing on all four faces for every tier
    zs = np.linspace(floor_h, crown_z, tiers + 1)
    girt_r = max(0.085, leg_r0 * 0.62)
    brace_r = max(0.065, leg_r0 * 0.46)
    for k in range(tiers):
        za, zb = zs[k], zs[k + 1]
        for f in range(4):
            c0, c1 = f, (f + 1) % 4
            p00, p10 = corner_pt(c0, za), corner_pt(c1, za)
            p01, p11 = corner_pt(c0, zb), corner_pt(c1, zb)
            # Top girt of tier
            m.add(sw.BELIAN, *g.cyl(p01, p11, girt_r, n=6), piece="horizontal girts")
            # X-bracing diagonals
            m.add(sw.TIMBER_LIGHT, *g.cyl(p00, p11, brace_r, n=6), piece="x bracing")
            m.add(sw.TIMBER_LIGHT, *g.cyl(p10, p01, brace_r, n=6), piece="x bracing")

    # Mid-height monkey-board working balcony with timber safety railing
    mb_z = zs[max(1, tiers // 2)]
    mb_hw = abs(corner_pt(0, mb_z)[0])
    m.add(sw.TIMBER_LIGHT, *g.box(-mb_hw - 0.55, -mb_hw - 0.55, mb_z - 0.08, mb_hw + 0.55, -mb_hw + 0.15, mb_z + 0.06),
          piece="derrick floor")
    g.add_balustrade(m, sw.BELIAN, (-mb_hw - 0.50, -mb_hw - 0.50, mb_z + 0.06),
                     (mb_hw + 0.50, -mb_hw - 0.50, mb_z + 0.06), h=0.95, spacing=1.2, post_r=0.04,
                     piece="access steps")

    # Crown block timber deck + safety railing + gin-pole A-frame + twin cast-iron pulley sheaves
    m.add(sw.BELIAN, *g.box(-ht - 0.42, -ht - 0.42, crown_z, ht + 0.42, ht + 0.42, crown_z + 0.24),
          piece="crown block")
    for sy in (-1.0, 1.0):
        g.add_balustrade(m, sw.BELIAN, (-ht - 0.36, sy * (ht + 0.36), crown_z + 0.24),
                         (ht + 0.36, sy * (ht + 0.36), crown_z + 0.24), h=0.85, spacing=1.0, post_r=0.04,
                         piece="crown block")
    # Overhead steel gin-pole hoist arch above crown block
    for sx in (-1.0, 1.0):
        m.add(CHARCOAL, *g.cyl((sx * ht * 0.85, 0.0, crown_z + 0.24), (sx * ht * 0.35, 0.0, crown_z + 1.55),
                               0.075, 0.06, n=8), piece="gin pole")
    m.add(CHARCOAL, *g.cyl((-ht * 0.42, 0.0, crown_z + 1.55), (ht * 0.42, 0.0, crown_z + 1.55), 0.085, n=8),
          piece="gin pole")
    for sy in (-0.28, 0.28):
        m.add(sw.CAST_IRON, *g.cyl((-ht * 0.55, sy, crown_z + 0.72), (ht * 0.55, sy, crown_z + 0.72), 0.08, n=8),
              piece="pulley sheaves")
        m.add(sw.CAST_IRON, *g.torus((0.0, sy, crown_z + 0.72), (0, 1, 0), 0.42, 0.08, n1=16, n2=6),
              piece="pulley sheaves")

    # Sampson post with A-frame brace, rocking walking beam with horsehead nose, pitman arm & bull-wheel
    s_x = hb + 1.35
    s_h = min(4.8, H * 0.22)
    m.add(sw.BELIAN, *g.box(s_x - 0.22, -0.22, floor_h * 0.55, s_x + 0.22, 0.22, floor_h + s_h), piece="drilling rig")
    for sy in (-1.0, 1.0):
        m.add(sw.BELIAN, *g.cyl((s_x, sy * 0.95, floor_h * 0.55), (s_x, sy * 0.14, floor_h + s_h * 0.88),
                                0.12, 0.10, n=6), piece="drilling rig")
    # Diagonal angled rocking walking beam + curved cast-iron horsehead at wellhead end
    p_well = (0.0, 0.0, floor_h + s_h + 0.45)
    p_tail = (s_x * 1.92, 0.0, floor_h + s_h - 0.35)
    m.add(sw.TIMBER_LIGHT, *g.cyl(p_well, p_tail, 0.18, 0.16, n=8), piece="walking beam")
    hh_pts = [(-0.22, floor_h + s_h + 0.95), (0.35, floor_h + s_h + 0.55),
              (0.28, floor_h + s_h - 0.15), (-0.18, floor_h + s_h - 0.25)]
    g.add_poly_y(m, sw.CAST_IRON, Polygon(hh_pts).buffer(0), -0.22, 0.22, piece="pumpjack iron")
    # Pitman rod connecting tail of walking beam down to crank wheel
    m.add(sw.CAST_IRON, *g.cyl(p_tail, (s_x * 1.92, 0.0, floor_h + 0.95), 0.085, n=8), piece="pumpjack iron")
    m.add(sw.CAST_IRON, *g.cyl((s_x * 1.92, -0.35, floor_h + 0.95), (s_x * 1.92, 0.35, floor_h + 0.95),
                               0.82, 0.82, n=14), piece="pumpjack iron")
    # Vertical cable drill line down the centre of the derrick
    m.add(sw.CAST_IRON, *g.cyl((0.0, 0.0, floor_h), (0.0, 0.0, crown_z + 0.72), 0.06, n=6), piece="pulley sheaves")
    # Bull-wheel drum beside floor
    m.add(sw.CAST_IRON, *g.cyl((-hb * 0.62, -0.65, floor_h + 0.95), (-hb * 0.62, 0.65, floor_h + 0.95),
                               0.72, 0.72, n=14), piece="pumpjack iron")


# =========================================================================== 21. Suspension bridge portal towers & cables
def _suspension_bridge(m: ds._Mesh, v):
    span, th, W, sag = v["span"], v["tower_h"], v["width"], v["sag"]
    half_s = span / 2.0
    hw = W / 2.0
    deck_z = max(2.2, min(th * 0.34, 6.5))
    sag = min(sag, max(1.2, th - deck_z - 1.2))
    side_span = max(8.0, span * 0.24)
    col_r = max(0.32, min(1.05, th * 0.036))

    # Twin portal towers at x = -half_s and +half_s
    for sx in (-1.0, 1.0):
        tx = sx * half_s
        # Concrete pier pedestal below deck
        m.add(ds.CONCRETE, *g.box(tx - col_r * 2.2, -hw - col_r * 2.0, 0.0,
                                  tx + col_r * 2.2, hw + col_r * 2.0, deck_z - 0.2), piece="pier footings")
        # Twin vertical steel portal legs
        for sy in (-1.0, 1.0):
            ty = sy * (hw + col_r * 0.95)
            m.add(sw.LACQUER_RED, *g.cyl((tx, ty, deck_z - 0.2), (tx, ty, th), col_r, col_r * 0.80, n=10),
                  piece="tower legs")
            # Golden cable saddle cap
            m.add(sw.GOLD, *g.box(tx - col_r * 1.15, ty - col_r * 1.0, th,
                                  tx + col_r * 1.15, ty + col_r * 1.0, th + col_r * 0.75), piece="cable saddles")
        # Two arched cross-beams bracing the portal legs
        for frac in (0.66, 0.92):
            bz = deck_z + (th - deck_z) * frac
            bh = max(0.55, col_r * 1.5)
            m.add(sw.LACQUER_RED, *g.box(tx - col_r * 0.75, -hw - col_r * 0.8, bz - bh * 0.5,
                                         tx + col_r * 0.75, hw + col_r * 0.8, bz + bh * 0.5), piece="cross beams")
        # Ground cable anchor block beyond side span
        ax = sx * (half_s + side_span)
        m.add(ds.CONCRETE, *g.box(ax - 1.4, -hw - 1.4, 0.0, ax + 1.4, hw + 1.4, deck_z * 0.85),
              piece="anchor blocks")

    # Main twin parabolic/catenary cables & vertical suspender hangers
    n_c = 19
    xs_m = np.linspace(-half_s, half_s, n_c)
    c_r = max(0.08, col_r * 0.28)
    for sy in (-1.0, 1.0):
        cy = sy * (hw + col_r * 0.95)
        main_pts = [(x, cy, th - sag * (1.0 - (x / half_s) ** 2)) for x in xs_m]
        m.add(CHARCOAL, *g.pipe(main_pts, c_r, n=8), piece="main cables")
        # Backstay side cables down to ground anchor blocks
        for sx in (-1.0, 1.0):
            xs_s = np.linspace(sx * half_s, sx * (half_s + side_span), 7)
            s_pts = []
            for k, x in enumerate(xs_s):
                u = k / 6.0
                z = th * (1.0 - u) + (deck_z * 0.65) * u - sag * 0.14 * u * (1.0 - u)
                s_pts.append((x, cy, z))
            m.add(CHARCOAL, *g.pipe(s_pts, c_r, n=8), piece="main cables")
        # Vertical suspender hangers from main cable to deck
        n_hang = max(6, min(20, int(round(span / 4.5))))
        for x in np.linspace(-half_s * 0.88, half_s * 0.88, n_hang):
            cz = th - sag * (1.0 - (x / half_s) ** 2)
            m.add(ds.STEEL, *g.cyl((x, cy, deck_z + 0.35), (x, cy, cz), max(0.035, c_r * 0.38), n=6), piece="hangers")

    # Stiffened bridge deck slab + side trusses & guardrails spanning between anchor blocks
    m.add(ds.CONCRETE, *g.box(-half_s - side_span, -hw, deck_z - 0.35, half_s + side_span, hw, deck_z + 0.35),
          piece="bridge deck")
    for sy in (-1.0, 1.0):
        ry = sy * (hw - 0.12)
        m.add(ds.STEEL, *g.box(-half_s - side_span, ry - 0.08, deck_z + 0.35,
                               half_s + side_span, ry + 0.08, deck_z + 1.35), piece="guardrails")


# =========================================================================== 22. Rajang express boat
def _express_boat(m: ds._Mesh, v):
    L, W, H = v["length"], v["width"], v["height"]
    n_win = int(round(v["windows"]))
    hl, hw = L / 2.0, W / 2.0
    hull_h = H * 0.42
    cab_h = H * 0.44

    # Sleek tapered boat hull lofted along X: pointed upswept bow at +hl, flat transom stern at -hl
    n_s = 15
    xs = np.linspace(-hl, hl, n_s)
    hull_rings = []
    for x in xs:
        u = (x + hl) / L  # 0 stern, 1 bow
        if u < 0.72:
            beam = hw * (0.86 + 0.14 * math.sin(u / 0.72 * math.pi))
        else:
            tb = (u - 0.72) / 0.28
            beam = max(0.06, hw * 0.86 * ((1.0 - tb) ** 1.15))
        sheer = 0.45 * max(0.0, (u - 0.65) / 0.35) ** 1.6
        keel_z = 0.02 + 0.38 * max(0.0, (u - 0.72) / 0.28) ** 1.5
        chine_b = beam * 0.76
        ring = np.array([
            [x, 0.0, keel_z],
            [x, chine_b, keel_z + hull_h * 0.34],
            [x, beam, hull_h + sheer],
            [x, -beam, hull_h + sheer],
            [x, -chine_b, keel_z + hull_h * 0.34],
        ], float)
        hull_rings.append(ring)
    m.add(sw.LIME_WHITE, *g.loft(hull_rings, closed=False), piece="boat hull")

    # Bold red waterline rubbing stripe along both flanks
    stripe_l, stripe_r = [], []
    for x in xs[1:-1]:
        u = (x + hl) / L
        beam = hw * (0.86 + 0.14 * math.sin(u / 0.72 * math.pi)) if u < 0.72 else max(
            0.08, hw * 0.86 * ((1.0 - (u - 0.72) / 0.28) ** 1.15))
        sheer = 0.45 * max(0.0, (u - 0.65) / 0.35) ** 1.6
        z_s = hull_h * 0.72 + sheer * 0.75
        stripe_r.append(np.array([
            [x, beam * 0.94, z_s - 0.11], [x, beam * 1.03, z_s - 0.11],
            [x, beam * 1.03, z_s + 0.11], [x, beam * 0.94, z_s + 0.11],
        ], float))
        stripe_l.append(np.array([
            [x, -beam * 1.03, z_s - 0.11], [x, -beam * 0.94, z_s - 0.11],
            [x, -beam * 0.94, z_s + 0.11], [x, -beam * 1.03, z_s + 0.11],
        ], float))
    m.add(sw.LACQUER_RED, *g.loft(stripe_r, closed=False), piece="hull stripe")
    m.add(sw.LACQUER_RED, *g.loft(stripe_l, closed=False), piece="hull stripe")

    # Torpedo-like enclosed passenger cabin superstructure
    cab_x0, cab_x1 = -hl * 0.84, hl * 0.62
    xs_c = np.linspace(cab_x0, cab_x1, 11)
    cab_rings = []
    for x in xs_c:
        u = (x - cab_x0) / (cab_x1 - cab_x0)
        bw = hw * 0.84 * (1.0 - 0.36 * max(0.0, (u - 0.78) / 0.22) ** 1.4)
        tw = bw * 0.76
        z0 = hull_h - 0.04
        z1 = hull_h + cab_h * (1.0 - 0.18 * max(0.0, (u - 0.82) / 0.18))
        cab_rings.append(np.array([
            [x, -bw, z0], [x, bw, z0], [x, tw, z1], [x, -tw, z1],
        ], float))
    m.add(CREAM_STONE, *g.loft(cab_rings, closed=False), piece="cabin shell")

    # Raised aerodynamic forward wheelhouse cockpit + tinted wrap windshield
    wx0, wx1 = hl * 0.24, hl * 0.56
    wz0 = hull_h + cab_h - 0.05
    wz1 = H
    m.add(sw.LIME_WHITE, *g.box(wx0, -hw * 0.52, wz0, wx1, hw * 0.52, wz1), piece="wheelhouse")
    m.add(ds.GLASS, *g.box(wx1 - 0.04, -hw * 0.48, wz0 + 0.12, wx1 + 0.06, hw * 0.48, wz1 - 0.10), piece="windshield")

    # Rows of dark-glazed passenger windows along both cabin flanks
    win_span = (cab_x1 - 0.8) - (cab_x0 + 0.8)
    step = win_span / max(2, n_win)
    ww = step * 0.68
    wz_a, wz_b = hull_h + cab_h * 0.26, hull_h + cab_h * 0.76
    for k in range(n_win):
        wx = cab_x0 + 0.8 + (k + 0.5) * step
        for sy in (-1.0, 1.0):
            wy = sy * (hw * 0.81)
            m.add(ds.GLASS, *g.box(wx - ww / 2, wy - 0.06, wz_a, wx + ww / 2, wy + 0.06, wz_b),
                  piece="cabin windows")

    # Flat luggage roof rails aft of wheelhouse + stern propulsion pods
    rz = hull_h + cab_h
    for sy in (-1.0, 1.0):
        ry = sy * (hw * 0.60)
        g.add_balustrade(m, ds.STEEL, (cab_x0 + 0.3, ry, rz), (wx0 - 0.2, ry, rz),
                         h=0.35, spacing=1.8, post_r=0.03, piece="roof rail")
    for sy in (-0.36, 0.36):
        m.add(CHARCOAL, *g.box(-hl - 0.48, sy * hw - 0.22, 0.25, -hl + 0.10, sy * hw + 0.22, hull_h * 0.95),
              piece="stern drive")


# =========================================================================== 23. Floating pontoon with hinged gangway
def _floating_pontoon(m: ds._Mesh, v):
    L, W, gw = v["length"], v["width"], v["gangway"]
    has_shelter = int(round(v["shelter"])) > 0
    hl, hw = L / 2.0, W / 2.0
    drum_r = 0.32
    deck_z0 = drum_r * 2.0
    deck_z1 = deck_z0 + 0.20

    # Cylindrical buoyancy pontoon floats underneath
    n_floats = max(2, int(round(W / 1.4)))
    for y in np.linspace(-hw + drum_r * 1.1, hw - drum_r * 1.1, n_floats):
        m.add(CHARCOAL, *g.cyl((-hl + 0.15, y, drum_r), (hl - 0.15, y, drum_r), drum_r, n=12), piece="float drums")

    # Timber-planked pontoon deck + black rubber rubbing fenders + bollards
    m.add(sw.TIMBER_LIGHT, *g.box(-hl, -hw, deck_z0, hl, hw, deck_z1), piece="pontoon deck")
    m.add(CHARCOAL, *g.box(-hl - 0.09, -hw - 0.09, deck_z0 - 0.04, hl + 0.09, -hw, deck_z1 + 0.04), piece="fenders")
    m.add(CHARCOAL, *g.box(-hl - 0.09, hw, deck_z0 - 0.04, hl + 0.09, hw + 0.09, deck_z1 + 0.04), piece="fenders")
    for sx in (-0.82, 0.0, 0.82):
        m.add(sw.CAST_IRON, *g.cyl((sx * hl, -hw + 0.22, deck_z1), (sx * hl, -hw + 0.22, deck_z1 + 0.38),
                                   0.09, 0.08, n=10), piece="bollards")

    # Vertical steel guide piles at corners holding pontoon against tidal rise/fall
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px, py = sx * (hl - 0.35), sy * (hw - 0.35)
            m.add(sw.BELIAN, *g.cyl((px, py, 0.0), (px, py, deck_z1 + 2.8), 0.14, 0.13, n=10), piece="guide piles")
            m.add(ds.STEEL, *g.torus((px, py, deck_z1 + 0.08), (0, 0, 1), 0.20, 0.05, n1=12, n2=6),
                  piece="guide collars")

    # Optional pitched passenger waiting shelter canopy on pontoon
    if has_shelter:
        sl = min(L * 0.56, 6.0)
        sw_d = min(W * 0.62, 2.8)
        sh = 2.45
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                m.add(ds.STEEL, *g.cyl((sx * sl * 0.44, sy * sw_d * 0.44, deck_z1),
                                       (sx * sl * 0.44, sy * sw_d * 0.44, deck_z1 + sh), 0.06, n=8),
                      piece="shelter posts")
        g.add_gable_roof(m, sw.GLAZED_GREEN, 0.0, 0.0, deck_z1 + sh, sl, sw_d, 22.0,
                         thick=0.08, overhang=0.35, ridge_along_x=True, piece="shelter roof")

    # Hinged sloped steel gangway ramp extending from +y edge to elevated shore abutment
    gw_w = min(1.8, L * 0.35)
    shore_z = deck_z1 + max(0.85, gw * 0.22)
    y_a, y_b = hw - 0.10, hw + gw
    ramp_poly = Polygon([(y_a, deck_z1), (y_b, shore_z), (y_b, shore_z + 0.16), (y_a, deck_z1 + 0.16)])
    g.add_poly_x(m, ds.STEEL, ramp_poly, -gw_w / 2.0, gw_w / 2.0, piece="gangway ramp")
    for sx in (-1.0, 1.0):
        rx = sx * (gw_w / 2.0 - 0.06)
        g.add_balustrade(m, ds.STEEL, (rx, y_a, deck_z1 + 0.16), (rx, y_b, shore_z + 0.16),
                         h=0.95, spacing=1.2, post_r=0.035, piece="gangway rails")
    # Shore concrete landing block
    m.add(ds.CONCRETE, *g.box(-gw_w * 0.85, y_b - 0.10, 0.0, gw_w * 0.85, y_b + 1.35, shore_z + 0.16),
          piece="shore landing")


# =========================================================================== 24. Tamu market stall row
def _tamu_stall(m: ds._Mesh, v):
    bays = int(round(v["bays"]))
    bw, D, ch = v["bay_w"], v["depth"], v["counter_h"]
    total_l = bays * bw
    hl, hd = total_l / 2.0, D / 2.0
    slab_h = 0.16
    eave_z = 2.65

    # Raised concrete market floor slab
    m.add(ds.CONCRETE, *g.box(-hl - 0.25, -hd - 0.20, 0.0, hl + 0.25, hd + 0.20, slab_h), piece="floor slab")

    # Per-bay concrete counters, sloping front produce display shelves & lower rear seller bench
    for i in range(bays):
        x0 = -hl + i * bw + 0.08
        x1 = -hl + (i + 1) * bw - 0.08
        # Raised selling counter platform
        m.add(CREAM_STONE, *g.box(x0, -hd * 0.55, slab_h, x1, hd * 0.12, slab_h + ch), piece="counters")
        # Sloping timber display shelf facing shoppers (-y)
        shelf = Polygon([
            (-hd * 0.82, slab_h + ch * 0.72), (-hd * 0.10, slab_h + ch + 0.12),
            (-hd * 0.10, slab_h + ch + 0.18), (-hd * 0.82, slab_h + ch * 0.72 + 0.06),
        ])
        g.add_poly_x(m, sw.TIMBER_LIGHT, shelf, x0 + 0.04, x1 - 0.04, piece="display shelves")
        # Lower seller step/bench at rear (+y)
        m.add(sw.TIMBER_LIGHT, *g.box(x0 + 0.10, hd * 0.34, slab_h, x1 - 0.10, hd * 0.78, slab_h + ch * 0.55),
              piece="seller step")

    # Open-sided structural steel/timber posts & longitudinal roof purlins
    for i in range(bays + 1):
        px = -hl + i * bw
        for sy in (-1.0, 1.0):
            py = sy * (hd * 0.86)
            m.add(CHARCOAL, *g.cyl((px, py, slab_h), (px, py, eave_z), 0.075, 0.070, n=8), piece="posts")
        # Cross tie beam
        m.add(CHARCOAL, *g.box(px - 0.05, -hd * 0.90, eave_z - 0.12, px + 0.05, hd * 0.90, eave_z), piece="roof frame")
    for sy in (-1.0, 1.0):
        py = sy * (hd * 0.86)
        m.add(CHARCOAL, *g.box(-hl, py - 0.05, eave_z - 0.12, hl, py + 0.05, eave_z), piece="roof frame")

    # Long overhanging pitched market shed roof + decorative fascia boards
    g.add_gable_roof(m, sw.TERRACOTTA, 0.0, 0.0, eave_z, total_l, D, 22.0,
                     thick=0.09, overhang=0.55, ridge_along_x=True, piece="market roof")
    for sy in (-1.0, 1.0):
        fy = sy * (hd + 0.55)
        m.add(sw.LACQUER_RED, *g.box(-hl - 0.55, fy - 0.03, eave_z - 0.16, hl + 0.55, fy + 0.03, eave_z + 0.06),
              piece="fascia")


# =========================================================================== 25. Swan sculpture and swan lamp post
def _sibu_swan(m: ds._Mesh, v):
    sh, pdia, wlift = v["height"], v["plinth_dia"], v["wing_lift"]
    n_lamps = int(round(v["lamps"]))
    pr = pdia / 2.0
    plinth_h = max(0.55, min(1.3, sh * 0.24))

    # Stepped circular granite fountain plinth + water pool + central sculpted pedestal + fountain jets
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, plinth_h * 0.45, pr, pr * 0.97, n=28), piece="plinth basin")
    rim = Point(0, 0).buffer(pr * 0.92, quad_segs=24).difference(Point(0, 0).buffer(pr * 0.78, quad_segs=24))
    g.add_poly_z(m, CREAM_STONE, rim, plinth_h * 0.45, plinth_h, piece="plinth rim")
    m.add(WATER_BLUE, *g.prism_n(0, 0, plinth_h * 0.45, plinth_h * 0.86, pr * 0.79, pr * 0.79, n=24),
          piece="water pool")
    m.add(sw.GRANITE, *g.prism_n(0, 0, plinth_h * 0.45, plinth_h + 0.25, pr * 0.42, pr * 0.34, n=16),
          piece="pedestal")
    m.add(sw.GOLD, *g.torus((0, 0, plinth_h + 0.20), (0, 0, 1), pr * 0.35, max(0.03, pr * 0.025), n1=18, n2=6),
          piece="pedestal rings")
    # 8 graceful arching water fountain jets spraying inward from basin perimeter
    wz = plinth_h * 0.86
    jet_peak = min(plinth_h + sh * 0.35, wz + max(0.45, pr * 0.45))
    for k in range(8):
        a = 2.0 * math.pi * k / 8.0
        ca, sa = math.cos(a), math.sin(a)
        jpts = []
        for s in np.linspace(0.0, 1.0, 7):
            rr = pr * (0.72 * (1.0 - s) + 0.36 * s)
            zz = wz + (jet_peak - wz) * 4.0 * s * (1.0 - s)
            jpts.append((rr * ca, rr * sa, max(wz + 0.02, zz)))
        m.add(WATER_JET, *g.pipe(jpts, np.linspace(0.024, 0.042, 7), n=6), piece="fountain jets")

    # Sculpted stylised white swan body sitting atop pedestal (facing -y)
    z0 = plinth_h + 0.22
    blen = sh * 0.68
    bw = sh * 0.26
    bh = sh * 0.24
    # Smooth elliptical boat-like swan body lofted along Y (+y tail, -y breast)
    ys_b = np.linspace(-blen * 0.52, blen * 0.60, 13)
    body_rings = []
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    for y in ys_b:
        u = (y + blen * 0.52) / (blen * 1.12)  # 0 breast, 1 tail tip
        sc = max(0.06, math.sin(u * math.pi) ** 0.72)
        rx = bw * sc
        rz = bh * sc * (1.0 - 0.25 * u)
        cz = z0 + bh * 0.82 + sh * 0.16 * (u ** 2.2)  # upturned tail
        body_rings.append(np.column_stack([rx * np.cos(ang), np.full(len(ang), y), cz + rz * np.sin(ang)]))
    m.add(sw.LIME_WHITE, *g.loft(body_rings, closed=False), piece="swan body")

    # Smooth 9-point graceful S-curved swan neck rising from breast (-y) to proud poised head
    neck_pts = [
        (0.0, -blen * 0.38, z0 + bh * 0.85),
        (0.0, -blen * 0.54, z0 + sh * 0.28),
        (0.0, -blen * 0.56, z0 + sh * 0.44),
        (0.0, -blen * 0.40, z0 + sh * 0.62),
        (0.0, -blen * 0.26, z0 + sh * 0.78),
        (0.0, -blen * 0.28, z0 + sh * 0.90),
        (0.0, -blen * 0.42, z0 + sh * 0.97),
        (0.0, -blen * 0.54, z0 + sh * 0.94),
        (0.0, -blen * 0.60, z0 + sh * 0.90),
    ]
    neck_r = [sh * 0.098, sh * 0.080, sh * 0.064, sh * 0.056, sh * 0.052,
              sh * 0.054, sh * 0.066, sh * 0.074, sh * 0.066]
    m.add(sw.LIME_WHITE, *g.pipe(neck_pts, neck_r, n=14), piece="swan neck")

    # Black eye mask & eyes + sculpted orange-gold beak pointing forward and slightly down
    p_head = neck_pts[-1]
    for sx in (-1.0, 1.0):
        m.add(CHARCOAL, *g.cyl((sx * sh * 0.045, p_head[1] - sh * 0.02, p_head[2] + sh * 0.01),
                               (sx * sh * 0.068, p_head[1] - sh * 0.04, p_head[2] + sh * 0.01),
                               sh * 0.020, sh * 0.014, n=8), piece="swan eyes")
    m.add(SAFFRON, *g.cyl(p_head, (0.0, p_head[1] - sh * 0.19, p_head[2] - sh * 0.065),
                          sh * 0.048, sh * 0.010, n=10), piece="beak")

    # Layered fanned sculpted feather wings on both flanks (5 stepped swept pinions per side)
    wing_tilt = 0.25 + 0.75 * wlift
    for sx in (-1.0, 1.0):
        for layer in range(5):
            frac = layer / 4.0
            c = np.array([
                sx * (bw * (0.82 + 0.56 * wing_tilt * (0.35 + 0.65 * frac))),
                blen * (-0.14 + 0.34 * frac),
                z0 + bh * (0.96 + 1.15 * wing_tilt * (0.28 + 0.72 * frac)),
            ])
            u_ax = np.array([sx * (0.28 + 0.22 * frac) * wing_tilt, 0.80, (0.35 + 0.28 * frac) * wing_tilt])
            u_ax /= np.linalg.norm(u_ax)
            v_ax = np.array([sx * 0.85, -0.24, 0.42])
            v_ax -= (v_ax @ u_ax) * u_ax
            v_ax /= np.linalg.norm(v_ax)
            w_ax = np.cross(u_ax, v_ax)
            m.add(sw.LIME_WHITE, *g.obox(c, u_ax * (blen * (0.38 - 0.05 * frac)),
                                         v_ax * (sh * (0.105 - 0.018 * frac)), w_ax * (sh * 0.028)),
                  piece="swan wings")

    # Ornamental swan-neck civic lamp posts around plinth edge with golden finial caps
    if n_lamps > 0:
        lp_h = max(2.2, plinth_h + sh * 0.78)
        for k in range(n_lamps):
            a = 2.0 * math.pi * k / n_lamps + math.pi / 4.0
            ca, sa = math.cos(a), math.sin(a)
            lx, ly = (pr * 0.86) * ca, (pr * 0.86) * sa
            post_pts = [
                (lx, ly, plinth_h * 0.45),
                (lx, ly, lp_h * 0.78),
                (lx + ca * 0.32, ly + sa * 0.32, lp_h),
                (lx + ca * 0.62, ly + sa * 0.62, lp_h - 0.22),
            ]
            m.add(sw.CAST_IRON, *g.pipe(post_pts, [0.07, 0.055, 0.045, 0.035], n=8), piece="lamp posts")
            gx, gy, gz = post_pts[-1]
            m.add(ds.LIGHT, *g.cyl((gx, gy, gz - 0.26), (gx, gy, gz + 0.02), 0.14, 0.09, n=10), piece="lamp globes")
            m.add(sw.GOLD, *g.cyl((gx, gy, gz + 0.01), (gx, gy, gz + 0.14), 0.12, 0.0, n=10), piece="pedestal rings")


# =========================================================================== 26. Gurdwara lotus dome with kalash
def _gurdwara_dome(m: ds._Mesh, v):
    dia, H = v["diameter"], v["height"]
    n_petals = int(round(v["petals"]))
    n_flutes = int(round(v["flutes"]))
    R = dia / 2.0
    drum_h = max(0.55, H * 0.19)
    kalash_h = max(0.65, H * 0.24)
    dome_h = max(0.8, H - drum_h - kalash_h)

    # Square marble Gurdwara roof terrace parapet + 4 corner arched chhatri mini-cupolas
    ter_hw = R * 1.12
    ter_h = max(0.24, drum_h * 0.42)
    m.add(CREAM_STONE, *g.box(-ter_hw, -ter_hw, 0.0, ter_hw, ter_hw, ter_h), piece="parapet base")
    ch_r = max(0.22, R * 0.19)
    ch_h = max(0.50, drum_h * 0.85)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cx, cy = sx * (ter_hw - ch_r * 1.05), sy * (ter_hw - ch_r * 1.05)
            # 4 slender colonnettes supporting each corner chhatri dome
            for dx in (-1.0, 1.0):
                for dy in (-1.0, 1.0):
                    m.add(CREAM_STONE, *g.cyl((cx + dx * ch_r * 0.62, cy + dy * ch_r * 0.62, ter_h),
                                              (cx + dx * ch_r * 0.62, cy + dy * ch_r * 0.62, ter_h + ch_h),
                                              max(0.03, ch_r * 0.13), n=6), piece="parapet base")
            m.add(sw.GOLD, *g.prism_n(cx, cy, ter_h + ch_h, ter_h + ch_h + 0.08, ch_r * 1.05, ch_r * 1.05, n=8),
                  piece="drum cornice")
            g.add_dome(m, sw.LIME_WHITE, ch_r * 0.96, ch_r * 1.15, z0=ter_h + ch_h + 0.08, kind="lotus",
                       n=12, cx=cx, cy=cy, piece="lotus dome")
            _add_kalasam(m, sw.GOLD, cx, cy, ter_h + ch_h + 0.06 + ch_r * 1.15, max(0.22, ch_r * 0.82),
                         piece="kalash finial")

    # Moulded polygonal drum base with recessed golden arch frames & cornice ring
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, ter_h, drum_h * 0.84, R * 0.94, R * 0.92, n=16), piece="dome drum")
    for k in range(8):
        a = 2.0 * math.pi * k / 8.0
        ca, sa = math.cos(a), math.sin(a)
        ax, ay = ca * R * 0.94, sa * R * 0.94
        m.add(sw.GOLD, *g.cyl((ax, ay, ter_h + 0.04), (ax, ay, drum_h * 0.80), max(0.035, R * 0.025), n=6),
              piece="drum cornice")
    m.add(sw.GOLD, *g.prism_n(0, 0, drum_h * 0.82, drum_h, R * 1.04, R * 0.98, n=16), piece="drum cornice")

    # Ring of down-turned sculpted lotus petals hugging the lower dome
    petal_h = dome_h * 0.32
    petal_w = max(0.14, (2.0 * math.pi * R) / max(8, n_petals) * 0.46)
    for k in range(n_petals):
        a = 2.0 * math.pi * k / n_petals
        ca, sa = math.cos(a), math.sin(a)
        rad_v = np.array([ca, sa, 0.0])
        tan_v = np.array([-sa, ca, 0.0])
        p0 = np.array([ca * R * 0.96, sa * R * 0.96, drum_h + petal_h * 0.52])
        u_ax = np.array([ca * 0.26, sa * 0.26, 0.96])
        m.add(sw.GOLD, *g.obox(p0, u_ax * (petal_h * 0.52), tan_v * petal_w, rad_v * max(0.05, R * 0.05)),
              piece="lotus petals")

    # Ribbed lotus-bud main dome + vertical flutes
    g.add_dome(m, sw.LIME_WHITE, R, dome_h, z0=drum_h, kind="lotus", n=28,
               ribs=n_flutes, rib_col=sw.GOLD, piece="lotus dome")

    # Inverted crown lotus cap with radial petals + tall golden kalash spire finial
    crown_z = drum_h + dome_h - 0.06
    m.add(sw.GOLD, *g.cyl((0, 0, crown_z - 0.10), (0, 0, crown_z + kalash_h * 0.16), R * 0.36, R * 0.18, n=16),
          piece="crown petals")
    _add_kalasam(m, sw.GOLD, 0.0, 0.0, crown_z + kalash_h * 0.12, kalash_h * 0.92, piece="kalash finial")


# =========================================================================== 27. Sikh flagpole (Nishan Sahib)
def _nishan_sahib(m: ds._Mesh, v):
    H, bw, flen, kh = v["height"], v["base_w"], v["flag_len"], v["khanda_h"]
    hb = bw / 2.0
    plinth_h = max(0.85, min(1.8, H * 0.13))

    # Substantial 3-tier marble & granite thara platform so the flagpole has proper ceremonial base
    m.add(sw.GRANITE, *g.box(-hb * 1.25, -hb * 1.25, 0.0, hb * 1.25, hb * 1.25, plinth_h * 0.34),
          piece="stone plinth")
    m.add(sw.LIME_WHITE, *g.box(-hb * 1.0, -hb * 1.0, plinth_h * 0.34, hb * 1.0, hb * 1.0, plinth_h * 0.72),
          piece="marble base")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, plinth_h * 0.72, plinth_h, hb * 0.78, hb * 0.64, n=8, phase=math.pi / 8),
          piece="marble base")

    # Corner brass railing posts around thara terrace
    rail_z0 = plinth_h * 0.72
    rh = 0.65
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px, py = sx * hb * 0.90, sy * hb * 0.90
            m.add(ds.BRASS, *g.cyl((px, py, rail_z0), (px, py, rail_z0 + rh), 0.055, n=8), piece="plinth rails")
    for sy in (-1.0, 1.0):
        m.add(ds.BRASS, *g.cyl((-hb * 0.90, sy * hb * 0.90, rail_z0 + rh * 0.82),
                               (hb * 0.90, sy * hb * 0.90, rail_z0 + rh * 0.82), 0.035, n=6), piece="plinth rails")
    for sx in (-1.0, 1.0):
        m.add(ds.BRASS, *g.cyl((sx * hb * 0.90, -hb * 0.90, rail_z0 + rh * 0.82),
                               (sx * hb * 0.90, hb * 0.90, rail_z0 + rh * 0.82), 0.035, n=6), piece="plinth rails")

    # Tall tapered saffron-cloth (chola) wrapped flagpole with brass collar rings
    pole_top = H - kh * 0.92
    r0 = max(0.16, min(0.32, H * 0.018))
    r1 = max(0.09, r0 * 0.56)
    m.add(SAFFRON, *g.cyl((0, 0, plinth_h), (0, 0, pole_top), r0, r1, n=14), piece="saffron pole")
    for frac in (0.04, 0.35, 0.68, 0.96):
        z = plinth_h + (pole_top - plinth_h) * frac
        rf = r0 * (1.0 - frac) + r1 * frac
        m.add(sw.GOLD, *g.torus((0, 0, z), (0, 0, 1), rf * 1.12, 0.035, n1=14, n2=6), piece="brass collars")

    # Flowing waved triangular saffron Nishan pennant flying to +x
    flag_h = min(pole_top - plinth_h - 0.8, max(1.6, flen * 0.72))
    fz1 = pole_top - 0.15
    fz0 = fz1 - flag_h
    n_fx = 10
    f_rings = []
    f_thick = 0.045
    for k in range(n_fx):
        u = k / (n_fx - 1)
        fx = r1 + flen * u
        fy = 0.22 * math.sin(u * math.pi * 2.0) * (0.2 + 0.8 * u)
        # Triangular taper from full height at hoist to sharp pennant tip at fly
        za = fz0 + flag_h * 0.58 * u
        zb = max(za + 0.10, fz1 - flag_h * 0.36 * u)
        f_rings.append(np.array([
            [fx, fy - f_thick, za], [fx, fy + f_thick, za],
            [fx, fy + f_thick, zb], [fx, fy - f_thick, zb],
        ], float))
    m.add(SAFFRON, *g.loft(f_rings, closed=False), piece="saffron flag")
    # Blue/gold khanda emblem printed/embossed on centre of pennant
    ex, ey, ez = r1 + flen * 0.30, 0.22 * math.sin(0.30 * math.pi * 2.0) * 0.44, 0.5 * (fz0 + fz1) + flag_h * 0.08
    m.add(TEMPLE_BLUE, *g.torus((ex, ey, ez), (0, 1, 0), flag_h * 0.16, 0.055, n1=16, n2=6), piece="flag emblem")
    m.add(TEMPLE_BLUE, *g.box(ex - 0.05, ey - 0.075, ez - flag_h * 0.24,
                              ex + 0.05, ey + 0.075, ez + flag_h * 0.24), piece="flag emblem")

    # Top golden double-edged Khanda finial (vertical blade, chakkar ring, twin curved kirpans)
    kz0 = pole_top
    kzm = kz0 + kh * 0.46
    # Central double-edged khanda sword
    m.add(sw.GOLD, *g.box(-kh * 0.07, -0.045, kz0, kh * 0.07, 0.045, kz0 + kh * 0.82), piece="khanda emblem")
    m.add(sw.GOLD, *g.cyl((0, 0, kz0 + kh * 0.80), (0, 0, kz0 + kh), kh * 0.09, 0.0, n=6), piece="khanda emblem")
    # Circular chakkar disc ring
    m.add(sw.GOLD, *g.torus((0, 0, kzm), (0, 1, 0), kh * 0.25, max(0.03, kh * 0.045), n1=18, n2=6),
          piece="khanda emblem")
    # Twin curved outer kirpans flanking the chakkar
    for sx in (-1.0, 1.0):
        kpts = []
        for s in np.linspace(-0.75, 0.90, 7):
            kx = sx * (kh * 0.42 * math.cos(s * 1.1))
            kz = kzm + kh * 0.40 * math.sin(s * 1.1)
            kpts.append((kx, 0.0, kz))
        m.add(sw.GOLD, *g.pipe(kpts, max(0.025, kh * 0.036), n=6), piece="khanda emblem")


# =========================================================================== 28. Sanctum doorway with makara arch
def _makara_doorway(m: ds._Mesh, v):
    W, H, D = v["width"], v["height"], v["depth"]
    n_steps = int(round(v["steps"]))
    hw = W / 2.0

    # Raised granite threshold sill at base of doorway
    th_h = 0.10
    m.add(sw.GRANITE, *g.box(-hw, -0.06, 0.0, hw, D, th_h), piece="threshold")

    # Stepped concentric recessed moulded stone jambs (2-5 steps)
    max_frame_w = min(W * 0.24, 0.36)
    max_frame_h = min(H * 0.16, 0.36)
    for k in range(n_steps):
        u0 = k / float(n_steps)
        u1 = (k + 1) / float(n_steps)
        x_out = hw - u0 * max_frame_w
        x_in = hw - u1 * max_frame_w
        z_out = H - u0 * max_frame_h
        z_in = H - u1 * max_frame_h
        ya = -0.05 + u0 * (D * 0.55)
        yb = D
        # Left & right jamb steps + top lintel step
        m.add(CREAM_STONE, *g.box(-x_out, ya, th_h, -x_in, yb, z_out), piece="stepped jambs")
        m.add(CREAM_STONE, *g.box(x_in, ya, th_h, x_out, yb, z_out), piece="stepped jambs")
        m.add(CREAM_STONE, *g.box(-x_in, ya, z_in, x_in, yb, z_out), piece="stepped jambs")

    # Brass-clad double door leaves recessed inside inner opening
    in_hw = hw - max_frame_w
    in_h = H - max_frame_h
    dy0 = D * 0.62
    dy1 = D * 0.88
    gap = 0.015
    for sx in (-1.0, 1.0):
        xa, xb = (gap, in_hw) if sx > 0 else (-in_hw, -gap)
        m.add(ds.BRASS, *g.box(xa, dy0, th_h, xb, dy1, in_h), piece="door leaves")
        # Grid of raised dome bosses on each brass leaf
        for ix in (0.28, 0.72):
            bx = xa + (xb - xa) * ix
            for iz in range(5):
                bz = th_h + (in_h - th_h) * (iz + 0.5) / 5.0
                m.add(sw.GOLD, *g.cyl((bx, dy0 - 0.035, bz), (bx, dy0 + 0.01, bz), 0.042, 0.025, n=8),
                      piece="door bosses")
        # Ornate ring knocker pull
        kx = sx * (in_hw * 0.24)
        kz = th_h + (in_h - th_h) * 0.48
        m.add(sw.COPPER, *g.torus((kx, dy0 - 0.045, kz), (0, 1, 0), 0.075, 0.018, n1=12, n2=6), piece="ring pulls")

    # Sculpted golden makara-torana arched crown projecting slightly in front of lintel (y < 0)
    arch_r = hw * 0.92
    arch_pts = []
    for a in np.linspace(0.0, math.pi, 13):
        ax = arch_r * math.cos(a)
        az = H - 0.08 + arch_r * 0.46 * math.sin(a)
        arch_pts.append((ax, -0.09, az))
    m.add(sw.GOLD, *g.pipe(arch_pts, 0.085, n=8), piece="makara arch")
    # Central kirtimukha lion-mask boss at apex of arch
    apex_z = H - 0.08 + arch_r * 0.46
    m.add(sw.COPPER, *g.cyl((0.0, -0.18, apex_z), (0.0, -0.02, apex_z), 0.16, 0.14, n=10), piece="kirtimukha")
    # Twin curled makara mythical-beast heads at left and right springing
    for sx in (-1.0, 1.0):
        mx = sx * (arch_r + 0.06)
        m.add(sw.COPPER, *g.cyl((mx, -0.16, H - 0.12), (mx + sx * 0.16, -0.06, H + 0.04), 0.11, 0.06, n=8),
              piece="makara heads")


# =========================================================================== 29. Shrine tower over sanctum (vimana)
def _hindu_vimana(m: ds._Mesh, v):
    W = v["width"]
    tiers = int(round(v["tiers"]))
    base_h, tier_h = v["base_h"], v["tier_h"]
    hw = W / 2.0

    # Molded stepped granite adhishthana plinth
    pl_h = max(0.55, base_h * 0.24)
    m.add(sw.GRANITE, *g.box(-hw * 1.12, -hw * 1.12, 0.0, hw * 1.12, hw * 1.12, pl_h * 0.55), piece="stone plinth")
    m.add(sw.GRANITE, *g.box(-hw * 1.04, -hw * 1.04, pl_h * 0.55, hw * 1.04, hw * 1.04, pl_h), piece="stone plinth")

    # Square garbhagriha sanctum body with wall pilasters & front doorway niche
    m.add(CREAM_STONE, *g.box(-hw, -hw, pl_h, hw, hw, base_h), piece="sanctum walls")
    for s in (-0.96, -0.45, 0.45, 0.96):
        for side in (-1.0, 1.0):
            m.add(TEMPLE_OCHRE, *g.box(s * hw - 0.12, side * hw - 0.10, pl_h,
                                       s * hw + 0.12, side * hw + 0.10, base_h), piece="pilasters")
            m.add(TEMPLE_OCHRE, *g.box(side * hw - 0.10, s * hw - 0.12, pl_h,
                                       side * hw + 0.10, s * hw + 0.12, base_h), piece="pilasters")
    # Recessed sanctum doorway frame on front (-y) with granite steps & arched makara hood
    dw = min(W * 0.34, 1.8)
    g.add_stairs(m, sw.GRANITE, -dw * 0.68, dw * 0.68, -hw - 0.85, -hw - 0.02, 0.0, pl_h, steps=3, piece="stone plinth")
    m.add(sw.GOLD, *g.box(-dw / 2 - 0.12, -hw - 0.14, pl_h, dw / 2 + 0.12, -hw + 0.02, pl_h + (base_h - pl_h) * 0.78),
          piece="shrine niche")
    m.add(CHARCOAL, *g.box(-dw / 2, -hw - 0.16, pl_h, dw / 2, -hw - 0.06, pl_h + (base_h - pl_h) * 0.70),
          piece="niche recess")
    arc_z0 = pl_h + (base_h - pl_h) * 0.76
    arc_pts = [(dw * 0.62 * math.cos(a), -hw - 0.16, arc_z0 + dw * 0.28 * math.sin(a))
               for a in np.linspace(0.0, math.pi, 9)]
    m.add(sw.GOLD, *g.pipe(arc_pts, 0.07, n=6), piece="shrine niche")

    # Pyramid of shrinking tala storeys, each ringed with miniature kuta & shala parapet pavilions
    z = base_h
    cur_hw = hw
    for t in range(tiers):
        # Projecting cornice eave
        m.add(TEMPLE_OCHRE, *g.box(-cur_hw * 1.08, -cur_hw * 1.08, z, cur_hw * 1.08, cur_hw * 1.08, z + 0.22),
              piece="tier cornices")
        # Miniature corner kuta pavilions & mid-wall shala shrines around parapet
        par_z0 = z + 0.22
        par_h = tier_h * 0.46
        kr = max(0.24, cur_hw * 0.22)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                kx, ky = sx * (cur_hw * 0.84), sy * (cur_hw * 0.84)
                m.add(sw.TERRACOTTA, *g.box(kx - kr, ky - kr, par_z0, kx + kr, ky + kr, par_z0 + par_h * 0.65),
                      piece="parapet shrines")
                g.add_hip_roof(m, sw.GOLD, kx, ky, par_z0 + par_h * 0.65, kr * 2.1, kr * 2.1, par_h * 0.55,
                               piece="parapet caps")
        # Central mid-wall shala pavilions on 4 faces
        for sx, sy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            mx, my = sx * (cur_hw * 0.86), sy * (cur_hw * 0.86)
            rx = kr * 1.35 if sx == 0 else kr * 0.85
            ry = kr * 0.85 if sx == 0 else kr * 1.35
            m.add(sw.TERRACOTTA, *g.box(mx - rx, my - ry, par_z0, mx + rx, my + ry, par_z0 + par_h * 0.72),
                  piece="parapet shrines")
            g.add_hip_roof(m, sw.GOLD, mx, my, par_z0 + par_h * 0.72, rx * 2.1, ry * 2.1, par_h * 0.48,
                           piece="parapet caps")

        # Shrinking recessed storey core rising inside the parapet
        next_hw = cur_hw * 0.76
        m.add(CREAM_STONE, *g.box(-next_hw, -next_hw, z + 0.22, next_hw, next_hw, z + tier_h), piece="tower tiers")
        z += tier_h
        cur_hw = next_hw

    # Neck drum (griva) with 4 cardinal deity niches, ribbed octagonal shikhara cupola & kalasam finials
    neck_h = max(0.45, tier_h * 0.42)
    m.add(TEMPLE_BLUE, *g.prism_n(0, 0, z, z + neck_h, cur_hw * 0.82, cur_hw * 0.78, n=8, phase=math.pi / 8),
          piece="neck drum")
    for sx, sy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        nx, ny = sx * (cur_hw * 0.80), sy * (cur_hw * 0.80)
        m.add(TEMPLE_OCHRE, *g.box(nx - (0.24 if sx == 0 else 0.08), ny - (0.08 if sx == 0 else 0.24), z + 0.04,
                                   nx + (0.24 if sx == 0 else 0.08), ny + (0.08 if sx == 0 else 0.24), z + neck_h - 0.04),
              piece="tier cornices")
    dome_z0 = z + neck_h
    dome_r = cur_hw * 1.12
    dome_h = max(0.85, dome_r * 1.25)
    g.add_dome(m, sw.GOLD, dome_r, dome_h, z0=dome_z0, kind="onion", n=16,
               ribs=8, rib_col=sw.COPPER, piece="shikhara dome")
    # Four cardinal dormer gavaksha gable bosses on the cupola + 4 corner mini-kalasams
    for sx, sy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        m.add(sw.TERRACOTTA, *g.cyl((sx * dome_r * 0.78, sy * dome_r * 0.78, dome_z0 + dome_h * 0.28),
                                    (sx * dome_r * 1.08, sy * dome_r * 1.08, dome_z0 + dome_h * 0.28),
                                    dome_r * 0.26, dome_r * 0.14, n=8), piece="gable dormers")
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            _add_kalasam(m, sw.GOLD, sx * cur_hw * 0.88, sy * cur_hw * 0.88, z, max(0.32, cur_hw * 0.36),
                         piece="kalasam finial")
    _add_kalasam(m, sw.GOLD, 0.0, 0.0, dome_z0 + dome_h - 0.06, max(0.75, dome_r * 0.88), piece="kalasam finial")


# =========================================================================== 30. Temple flagstaff (dhwajasthambam)
def _dhwajasthambam(m: ds._Mesh, v):
    H, thick, bw = v["height"], v["thickness"], v["base_w"]
    n_arms = int(round(v["tiers"]))
    hb = bw / 2.0
    r0 = thick / 2.0
    plinth_h = max(0.95, min(1.8, H * 0.17))

    # Stepped square-to-octagonal carved granite balipeetham stone base
    m.add(sw.GRANITE, *g.box(-hb * 1.15, -hb * 1.15, 0.0, hb * 1.15, hb * 1.15, plinth_h * 0.34), piece="stone plinth")
    m.add(CREAM_STONE, *g.box(-hb * 0.92, -hb * 0.92, plinth_h * 0.34, hb * 0.92, hb * 0.92, plinth_h * 0.72),
          piece="plinth tiers")
    # Turned lotus-petal moulding collar transitioning into brass shaft
    lprof = [
        (0.0, 0.0), (hb * 0.78, 0.0), (hb * 0.86, plinth_h * 0.14),
        (hb * 0.52, plinth_h * 0.28), (r0 * 1.6, plinth_h * 0.36), (0.0, plinth_h * 0.38),
    ]
    m.add(sw.GOLD, *g.lathe(lprof, n=16, cz=plinth_h * 0.70), piece="lotus base")

    # Tall tapered brass-clad cylindrical shaft with ornamental collar rings
    shaft_z0 = plinth_h * 1.04
    shaft_z1 = H - 0.85
    r1 = r0 * 0.62
    m.add(ds.BRASS, *g.cyl((0, 0, shaft_z0), (0, 0, shaft_z1), r0, r1, n=16), piece="brass shaft")
    for k in range(1, 7):
        u = k / 7.0
        z = shaft_z0 + (shaft_z1 - shaft_z0) * u
        rf = r0 * (1.0 - u) + r1 * u
        m.add(sw.GOLD, *g.torus((0, 0, z), (0, 0, 1), rf * 1.18, 0.035, n1=16, n2=6), piece="shaft rings")

    # Multi-tiered ceremonial brass top cross-arms with hanging temple bells
    arm_span_max = max(1.3, bw * 0.82)
    arm_z_top = shaft_z1 - 0.15
    for k in range(n_arms):
        az = arm_z_top - k * 0.46
        span = arm_span_max * (0.65 + 0.35 * k / max(1, n_arms - 1))
        m.add(sw.GOLD, *g.cyl((-span, 0.0, az), (span, 0.0, az), 0.045, n=8), piece="cross arms")
        # Hanging brass bells at cross-arm tips
        for sx in (-1.0, 1.0):
            bx = sx * span * 0.88
            m.add(sw.COPPER, *g.cyl((bx, 0.0, az - 0.24), (bx, 0.0, az - 0.04), 0.10, 0.035, n=10),
                  piece="hanging bells")

    # Ceremonial temple banner / valance hanging cleanly from the upper cross-arms to +x
    ban_z1 = arm_z_top
    ban_z0 = max(shaft_z0 + 1.2, arm_z_top - max(1.8, H * 0.26))
    ban_w = max(1.2, bw * 0.78)
    ban_poly = Polygon([(r1, ban_z1), (r1 + ban_w, ban_z1), (r1 + ban_w * 0.75, 0.5 * (ban_z0 + ban_z1)),
                        (r1 + ban_w, ban_z0), (r1, ban_z0 + 0.25)])
    g.add_poly_y(m, sw.LACQUER_RED, ban_poly, -0.04, 0.04, piece="temple banner")

    # Crowning kalasam pot & trident finial
    _add_kalasam(m, sw.GOLD, 0.0, 0.0, shaft_z1 - 0.05, 0.90, piece="top finial")


# =========================================================================== 31. Hindu temple gateway tower (raja gopuram)
def _raja_gopuram(m: ds._Mesh, v):
    W, D = v["width"], v["depth"]
    tiers = int(round(v["tiers"]))
    door_w = min(v["door_w"], W * 0.45)
    hw, hd = W / 2.0, D / 2.0
    base_h = max(3.2, min(5.5, W * 0.42))
    door_h = base_h * 0.76

    # Heavy granite base storey pierced by an open central gateway passage + flanking approach steps & brass doors
    m.add(sw.GRANITE, *g.box(-hw * 1.06, -hd * 1.06, 0.0, -door_w / 2.0, hd * 1.06, 0.45), piece="base storey")
    m.add(sw.GRANITE, *g.box(door_w / 2.0, -hd * 1.06, 0.0, hw * 1.06, hd * 1.06, 0.45), piece="base storey")
    m.add(sw.GRANITE, *g.box(-hw, -hd, 0.0, -door_w / 2.0, hd, base_h), piece="base storey")
    m.add(sw.GRANITE, *g.box(door_w / 2.0, -hd, 0.0, hw, hd, base_h), piece="base storey")
    m.add(sw.GRANITE, *g.box(-door_w / 2.0, -hd, door_h, door_w / 2.0, hd, base_h), piece="base storey")
    # Moulded base pilasters flanking doorway & outer corners + recessed brass temple door leaves inside passage
    for sx in (-1.0, 1.0):
        for px in (sx * (door_w / 2.0 + 0.22), sx * (hw - 0.24)):
            for sy in (-1.0, 1.0):
                m.add(CREAM_STONE, *g.box(px - 0.20, sy * hd - 0.16, 0.0, px + 0.20, sy * hd + 0.16, base_h),
                      piece="base pilasters")
        # Open-leaf brass doors tucked flat against inner passage jambs
        dx = sx * (door_w / 2.0 - 0.08)
        m.add(ds.BRASS, *g.box(dx - 0.06, -hd * 0.45, 0.0, dx + 0.06, hd * 0.45, door_h - 0.08),
              piece="gateway doors")
    # Base projecting cornice
    m.add(TEMPLE_OCHRE, *g.box(-hw * 1.06, -hd * 1.08, base_h, hw * 1.06, hd * 1.08, base_h + 0.35),
          piece="tier cornices")

    # Tapering polychrome pyramidal tala storeys with miniature pavilion shrines & central sala dormers
    z = base_h + 0.35
    tier_h = max(1.35, min(2.4, W * 0.18))
    cur_hw, cur_hd = hw * 0.96, hd * 0.92
    for t in range(tiers):
        next_hw = cur_hw * (1.0 - 0.42 / max(3, tiers))
        next_hd = cur_hd * (1.0 - 0.48 / max(3, tiers))
        # Tapered storey core via loft
        r0 = np.array([[-cur_hw, -cur_hd, z], [cur_hw, -cur_hd, z], [cur_hw, cur_hd, z], [-cur_hw, cur_hd, z]], float)
        r1 = np.array([[-next_hw, -next_hd, z + tier_h], [next_hw, -next_hd, z + tier_h],
                       [next_hw, next_hd, z + tier_h], [-next_hw, next_hd, z + tier_h]], float)
        m.add(CREAM_STONE, *g.loft([r0, r1], closed=False), piece="tower tiers")
        # Temple-blue polychrome frieze band under every cornice
        m.add(TEMPLE_BLUE, *g.box(-next_hw * 1.02, -next_hd * 1.03, z + tier_h - 0.40,
                                  next_hw * 1.02, next_hd * 1.03, z + tier_h - 0.20), piece="tier friezes")
        # Projecting cornice & row of miniature pavilion niches on front/back faces
        m.add(TEMPLE_OCHRE, *g.box(-next_hw * 1.07, -next_hd * 1.09, z + tier_h - 0.20,
                                   next_hw * 1.07, next_hd * 1.09, z + tier_h + 0.08), piece="tier cornices")
        n_sh = max(3, min(7, int(round(cur_hw * 2.0 / 1.5))))
        sxs = np.linspace(-cur_hw * 0.80, cur_hw * 0.80, n_sh)
        sw_s = (cur_hw * 1.60) / (n_sh * 2.3)
        for sx in sxs:
            for sy in (-1.0, 1.0):
                ny = sy * (0.5 * (cur_hd + next_hd) + 0.14)
                is_mid = abs(sx) < sw_s * 0.6
                h_s = tier_h * (0.86 if is_mid else 0.74)
                w_s = sw_s * (1.28 if is_mid else 1.0)
                m.add(sw.TERRACOTTA, *g.box(sx - w_s, ny - 0.18, z + 0.10, sx + w_s, ny + 0.18, z + h_s),
                      piece="miniature shrines")
                g.add_hip_roof(m, sw.GOLD, sx, ny, z + h_s, w_s * 2.2, 0.46, tier_h * 0.26,
                               piece="shrine caps")
        # End-wall corner kuta pavilions on +/-X faces
        for sx in (-1.0, 1.0):
            nx = sx * (0.5 * (cur_hw + next_hw) + 0.14)
            m.add(sw.TERRACOTTA, *g.box(nx - 0.16, -cur_hd * 0.45, z + 0.12, nx + 0.16, cur_hd * 0.45, z + tier_h * 0.74),
                  piece="miniature shrines")
            g.add_hip_roof(m, sw.GOLD, nx, 0.0, z + tier_h * 0.74, 0.42, cur_hd * 0.96, tier_h * 0.24,
                           piece="shrine caps")
        z += tier_h
        cur_hw, cur_hd = next_hw, next_hd

    # Crowning barrel-vaulted shala roof along X + horseshoe gable ends with kirtimukha bosses + ridge kalasam pots
    barrel_r = max(0.85, cur_hd * 1.22)
    barrel_l = cur_hw * 2.15
    angs = np.linspace(0.0, math.pi, 13)
    arch_yz = [(-cur_hd * 1.15, z)] + [(barrel_r * math.cos(a), z + barrel_r * 1.15 * math.sin(a)) for a in angs] + [
        (cur_hd * 1.15, z)]
    g.add_poly_x(m, sw.TERRACOTTA, Polygon(arch_yz).buffer(0), -barrel_l / 2.0, barrel_l / 2.0, piece="barrel roof")
    # Ornate horseshoe gable trim + apex kirtimukha lion-mask medallions on left and right ends
    for sx in (-1.0, 1.0):
        gx = sx * (barrel_l / 2.0)
        g.add_poly_x(m, sw.GOLD, Polygon(arch_yz).buffer(0.09), gx - 0.11, gx + 0.11, piece="gable finials")
        m.add(sw.COPPER, *g.cyl((gx - 0.14, 0.0, z + barrel_r * 1.15), (gx + 0.14, 0.0, z + barrel_r * 1.15),
                                max(0.24, barrel_r * 0.24), n=10), piece="gable masks")
    # Odd-numbered row of golden kalasam pots along the roof ridge
    n_kal = max(3, (int(round(barrel_l / 1.1)) // 2) * 2 + 1)
    ridge_z = z + barrel_r * 1.15
    for kx in np.linspace(-barrel_l * 0.38, barrel_l * 0.38, n_kal):
        _add_kalasam(m, sw.GOLD, kx, 0.0, ridge_z - 0.04, max(0.65, barrel_r * 0.62), piece="kalasam pots")


# =========================================================================== 32. Hindu hall pillar with bracket capital
def _hindu_pillar(m: ds._Mesh, v):
    H, W, bw = v["height"], v["width"], v["bracket_w"]
    n_bands = int(round(v["bands"]))
    hw = W / 2.0
    hbw = max(hw * 1.35, bw / 2.0)

    # Moulded square stepped granite plinth + carved lotus plinth collar
    base_h = max(0.32, H * 0.12)
    cap_h = max(0.52, H * 0.18)
    m.add(sw.GRANITE, *g.box(-hw * 1.40, -hw * 1.40, 0.0, hw * 1.40, hw * 1.40, base_h * 0.42), piece="base plinth")
    m.add(sw.GRANITE, *g.box(-hw * 1.22, -hw * 1.22, base_h * 0.42, hw * 1.22, hw * 1.22, base_h * 0.80),
          piece="base plinth")
    m.add(TEMPLE_OCHRE, *g.prism_n(0, 0, base_h * 0.80, base_h, hw * 1.28, hw * 1.14, n=8, phase=math.pi / 8),
          piece="carved bands")

    # Alternating square relief blocks & chamfered octagonal drums separated by carved bands
    shaft_h = H - base_h - cap_h
    n_seg = max(3, n_bands * 2 - 1)
    seg_h = shaft_h / n_seg
    z = base_h
    for i in range(n_seg):
        if i % 2 == 0:
            # Square carved relief block
            m.add(CREAM_STONE, *g.box(-hw, -hw, z, hw, hw, z + seg_h), piece="square blocks")
            # Raised ochre panel + circular golden lotus medallion boss on all 4 faces
            pr = hw * 0.62
            mz = z + seg_h * 0.50
            mr = min(hw * 0.36, seg_h * 0.24)
            for sy in (-1.0, 1.0):
                m.add(TEMPLE_OCHRE, *g.box(-pr, sy * hw - 0.03, z + seg_h * 0.18,
                                           pr, sy * hw + 0.03, z + seg_h * 0.82), piece="carved bands")
                m.add(sw.GOLD, *g.cyl((0.0, sy * (hw + 0.01), mz), (0.0, sy * (hw + 0.055), mz),
                                      mr, mr * 0.72, n=12), piece="pendant buds")
            for sx in (-1.0, 1.0):
                m.add(TEMPLE_OCHRE, *g.box(sx * hw - 0.03, -pr, z + seg_h * 0.18,
                                           sx * hw + 0.03, pr, z + seg_h * 0.82), piece="carved bands")
                m.add(sw.GOLD, *g.cyl((sx * (hw + 0.01), 0.0, mz), (sx * (hw + 0.055), 0.0, mz),
                                      mr, mr * 0.72, n=12), piece="pendant buds")
        else:
            # Chamfered octagonal shaft drum + ornamental collar band
            m.add(sw.GRANITE, *g.prism_n(0, 0, z, z + seg_h, hw * 1.04, hw * 1.04, n=8, phase=math.pi / 8),
                  piece="octagonal drums")
            m.add(TEMPLE_OCHRE, *g.prism_n(0, 0, z + seg_h * 0.42, z + seg_h * 0.58,
                                           hw * 1.14, hw * 1.14, n=8, phase=math.pi / 8), piece="carved bands")
        z += seg_h

    # Cushion-shaped lotus capital (kumbha & idal) ringed with golden necking torus
    lot_h = cap_h * 0.42
    lprof = [
        (0.0, 0.0), (hw * 0.92, 0.0), (hw * 1.38, lot_h * 0.42),
        (hw * 1.48, lot_h * 0.70), (hw * 1.14, lot_h), (0.0, lot_h),
    ]
    m.add(TEMPLE_OCHRE, *g.lathe(lprof, n=16, cz=z), piece="lotus capital")
    m.add(sw.GOLD, *g.torus((0, 0, z + lot_h * 0.68), (0, 0, 1), hw * 1.44, max(0.025, hw * 0.08), n1=16, n2=6),
          piece="pendant buds")

    # Four-way stepped Dravidian pushpapodigai corbel bracket arms with stepped soffits & pendant lotus buds
    bz0 = z + lot_h
    br_h = cap_h * 0.42
    arm_t = hw * 0.78
    # Central bracket core
    m.add(CREAM_STONE, *g.box(-hw * 1.05, -hw * 1.05, bz0, hw * 1.05, hw * 1.05, bz0 + br_h), piece="bracket arms")
    for sx, sy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if sx != 0:
            x0, x1 = sorted((sx * hw * 0.95, sx * hbw))
            xm = sx * (hw + (hbw - hw) * 0.52)
            m.add(CREAM_STONE, *g.box(x0, -arm_t, bz0 + br_h * 0.42, x1, arm_t, bz0 + br_h), piece="bracket arms")
            xa, xb = sorted((sx * hw * 0.95, xm))
            m.add(CREAM_STONE, *g.box(xa, -arm_t * 0.86, bz0 + br_h * 0.14, xb, arm_t * 0.86, bz0 + br_h * 0.45),
                  piece="bracket arms")
            # Pendant pushpapodigai lotus bud dropping from bracket tip
            px = sx * (hbw - 0.10)
            m.add(sw.GOLD, *g.cyl((px, 0.0, bz0 + br_h * 0.42), (px, 0.0, bz0 + 0.02), 0.095, 0.028, n=10),
                  piece="pendant buds")
        else:
            y0, y1 = sorted((sy * hw * 0.95, sy * hbw))
            ym = sy * (hw + (hbw - hw) * 0.52)
            m.add(CREAM_STONE, *g.box(-arm_t, y0, bz0 + br_h * 0.42, arm_t, y1, bz0 + br_h), piece="bracket arms")
            ya, yb = sorted((sy * hw * 0.95, ym))
            m.add(CREAM_STONE, *g.box(-arm_t * 0.86, ya, bz0 + br_h * 0.14, arm_t * 0.86, yb, bz0 + br_h * 0.45),
                  piece="bracket arms")
            py = sy * (hbw - 0.10)
            m.add(sw.GOLD, *g.cyl((0.0, py, bz0 + br_h * 0.42), (0.0, py, bz0 + 0.02), 0.095, 0.028, n=10),
                  piece="pendant buds")

    # Stepped top stone abacus beam block reaching H
    m.add(sw.GRANITE, *g.box(-hbw * 1.04, -arm_t * 1.18, bz0 + br_h, hbw * 1.04, arm_t * 1.18, H), piece="abacus")
    m.add(sw.GRANITE, *g.box(-arm_t * 1.18, -hbw * 1.04, bz0 + br_h, arm_t * 1.18, hbw * 1.04, H), piece="abacus")


# =========================================================================== library registration
DESIGNS = (
    ds.Design("md_musical_fountain", CAT, "Music fountain", "ground",
              "Round civic musical fountain with a coped stone basin, water sheet, nozzle rings and arched jets.",
              (_P("diameter", "Diameter", 10.0, 4.0, 30.0, 0.5),
               _P("rim_h", "Rim height", 0.55, 0.20, 1.00, 0.05),
               _P("rings", "Nozzle rings", 2, 1, 6, 1, "", 0),
               _P("jet_h", "Jet height", 3.2, 1.0, 8.0, 0.2))),
    ds.Design("md_amphitheatre", CAT, "Amphitheatre", "ground",
              "Fan-shaped open-air amphitheatre with stepped curved seating tiers, radial aisles and round stage.",
              (_P("stage_r", "Stage radius", 5.0, 3.0, 12.0, 0.5),
               _P("rows", "Seat rows", 6, 2, 15, 1, "", 0),
               _P("arc_deg", "Fan sweep", 180, 90, 270, 15, "°", 0),
               _P("aisles", "Radial aisles", 3, 0, 6, 1, "", 0))),
    ds.Design("md_rumah_rakit", CAT, "Rumah rakit", "ground",
              "Traditional Borneo floating raft house with plank walls, gable roof, log floats and mooring posts.",
              (_P("length", "House length", 6.5, 3.0, 10.0, 0.5),
               _P("width", "House width", 4.5, 3.0, 7.0, 0.5),
               _P("wall_h", "Wall height", 2.4, 2.0, 3.2, 0.1),
               _P("pitch", "Roof pitch", 28, 15, 45, 1, "°", 0))),
    ds.Design("md_oil_derrick", CAT, "Oil derrick", "ground",
              "Miri Grand Old Lady four-legged timber oil derrick tower with X-bracing, crown block and walking beam.",
              (_P("height", "Tower height", 22.0, 15.0, 30.0, 1.0),
               _P("base", "Base width", 6.2, 5.0, 8.0, 0.2),
               _P("top", "Top width", 1.5, 1.0, 2.0, 0.1),
               _P("tiers", "Brace tiers", 7, 5, 11, 1, "", 0))),
    ds.Design("md_suspension_bridge", CAT, "Suspension bridge", "ground",
              "Cable suspension bridge with twin arched portal towers, catenary main cables, hangers and deck.",
              (_P("span", "Main span", 44.0, 20.0, 250.0, 2.0),
               _P("tower_h", "Tower height", 14.0, 6.0, 40.0, 1.0),
               _P("width", "Deck width", 4.5, 2.0, 12.0, 0.5),
               _P("sag", "Cable sag", 5.5, 2.0, 25.0, 0.5))),
    ds.Design("md_express_boat", CAT, "Express boat", "ground",
              "Long torpedo-bodied Rajang River express passenger boat with pointed bow, cabin windows and stern roof.",
              (_P("length", "Boat length", 22.0, 20.0, 40.0, 1.0),
               _P("width", "Beam width", 3.6, 2.5, 4.0, 0.1),
               _P("height", "Cabin height", 3.2, 2.2, 3.8, 0.1),
               _P("windows", "Side windows", 12, 6, 20, 1, "", 0))),
    ds.Design("md_floating_pontoon", CAT, "Boat pontoon", "ground",
              "Floating river pontoon on buoyancy drums with guide piles, waiting shelter and hinged gangway.",
              (_P("length", "Pontoon len", 8.0, 3.0, 20.0, 0.5),
               _P("width", "Pontoon wid", 4.0, 2.5, 6.0, 0.2),
               _P("gangway", "Gangway len", 5.0, 2.5, 12.0, 0.5),
               _P("shelter", "Waiting roof", 1, 0, 1, 1, "", 0))),
    ds.Design("md_tamu_stall", CAT, "Tamu stalls", "ground",
              "Open-sided Sarawak tamu market stall row with raised concrete counters, display shelves and long roof.",
              (_P("bays", "Stall bays", 4, 2, 30, 1, "", 0),
               _P("bay_w", "Bay width", 2.4, 1.8, 4.0, 0.2),
               _P("depth", "Stall depth", 3.2, 2.0, 4.5, 0.2),
               _P("counter_h", "Counter ht", 0.75, 0.40, 1.00, 0.05))),
    ds.Design("md_sibu_swan", CAT, "Sibu swan", "ground",
              "Sibu civic swan sculpture with curving S-neck and lifted wings on a round fountain plinth beside a lamp.",
              (_P("height", "Swan height", 3.2, 1.0, 6.0, 0.2),
               _P("plinth_dia", "Plinth dia", 4.2, 1.5, 8.0, 0.2),
               _P("wing_lift", "Wing lift", 0.6, 0.0, 1.0, 0.1, ""),
               _P("lamps", "Lamp posts", 2, 0, 4, 1, "", 0))),
    ds.Design("md_gurdwara_dome", CAT, "Gurdwara dome", "ground",
              "Ribbed white and gold Gurdwara lotus-bud dome rising from down-turned petals to a tiered kalash spire.",
              (_P("diameter", "Diameter", 5.0, 2.0, 10.0, 0.2),
               _P("height", "Total height", 4.4, 1.8, 9.0, 0.2),
               _P("petals", "Lotus petals", 16, 8, 24, 1, "", 0),
               _P("flutes", "Dome flutes", 16, 8, 32, 2, "", 0))),
    ds.Design("md_nishan_sahib", CAT, "Nishan Sahib", "ground",
              "Saffron-draped Sikh Nishan Sahib flagpole on a stepped stone thara plinth with pennant and khanda.",
              (_P("height", "Pole height", 10.0, 8.0, 30.0, 1.0),
               _P("base_w", "Plinth width", 2.8, 1.4, 4.5, 0.2),
               _P("flag_len", "Flag length", 3.4, 1.5, 6.0, 0.2),
               _P("khanda_h", "Khanda size", 1.1, 0.5, 1.5, 0.1))),
    ds.Design("md_makara_doorway", CAT, "Makara doorway", "wall",
              "Stepped Hindu sanctum doorway with recessed jambs, brass-studded double doors and a makara arch.",
              (_P("width", "Width", 1.6, 1.0, 2.0, 0.1),
               _P("height", "Height", 2.6, 2.0, 3.5, 0.1),
               _P("depth", "Wall depth", 0.35, 0.20, 0.60, 0.05),
               _P("steps", "Jamb steps", 3, 2, 5, 1, "", 0))),
    ds.Design("md_hindu_vimana", CAT, "Hindu vimana", "ground",
              "Tiered Dravidian sanctum shrine tower with pilastered walls, miniature pavilion parapets and kalasam.",
              (_P("width", "Shrine width", 4.8, 3.0, 8.0, 0.2),
               _P("tiers", "Tower tiers", 3, 1, 5, 1, "", 0),
               _P("base_h", "Sanctum ht", 3.0, 2.2, 4.5, 0.2),
               _P("tier_h", "Tier height", 1.3, 0.9, 2.0, 0.1))),
    ds.Design("md_dhwajasthambam", CAT, "Dhwajasthambam", "ground",
              "Brass-clad Hindu temple flagstaff on a lotus-moulded stone base with cross-arms, bells and banner.",
              (_P("height", "Staff height", 7.5, 6.0, 15.0, 0.5),
               _P("thickness", "Shaft dia", 0.32, 0.20, 0.40, 0.02),
               _P("base_w", "Base width", 2.2, 1.0, 2.5, 0.1),
               _P("tiers", "Cross arms", 3, 1, 4, 1, "", 0))),
    ds.Design("md_raja_gopuram", CAT, "Raja gopuram", "ground",
              "Tapering Dravidian raja gopuram gateway tower with passage arch, tiered pavilions and barrel roof.",
              (_P("width", "Base width", 10.0, 6.0, 20.0, 0.5),
               _P("depth", "Base depth", 6.5, 4.0, 12.0, 0.5),
               _P("tiers", "Storey tiers", 5, 3, 9, 1, "", 0),
               _P("door_w", "Door width", 2.6, 2.0, 4.0, 0.2))),
    ds.Design("md_hindu_pillar", CAT, "Hindu pillar", "ground",
              "Carved Dravidian mandapam hall pillar with square and chamfered octagonal shaft and bracket capital.",
              (_P("height", "Height", 3.8, 2.5, 6.0, 0.1),
               _P("width", "Shaft width", 0.52, 0.30, 0.70, 0.05),
               _P("bracket_w", "Bracket span", 1.25, 0.70, 2.00, 0.05),
               _P("bands", "Carved bands", 3, 2, 4, 1, "", 0))),
)

BUILDERS = {
    "md_musical_fountain": _musical_fountain,
    "md_amphitheatre": _amphitheatre,
    "md_rumah_rakit": _rumah_rakit,
    "md_oil_derrick": _oil_derrick,
    "md_suspension_bridge": _suspension_bridge,
    "md_express_boat": _express_boat,
    "md_floating_pontoon": _floating_pontoon,
    "md_tamu_stall": _tamu_stall,
    "md_sibu_swan": _sibu_swan,
    "md_gurdwara_dome": _gurdwara_dome,
    "md_nishan_sahib": _nishan_sahib,
    "md_makara_doorway": _makara_doorway,
    "md_hindu_vimana": _hindu_vimana,
    "md_dhwajasthambam": _dhwajasthambam,
    "md_raja_gopuram": _raja_gopuram,
    "md_hindu_pillar": _hindu_pillar,
}

sw.register(DESIGNS, BUILDERS, doorlike=("md_makara_doorway",), words=EXTRA_WORDS)
