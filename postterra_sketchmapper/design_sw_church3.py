"""Church pieces, part 3 (design_sarawak.py): stepped wall buttress, Gothic double door, hood mould, ribbed barrel
vault, Calvary shrine, Calvary steps, rood beam, fluted entrance porch, square bell tower, rock grotto, Christian
grave plot, sirap shingle roof, zinc roof skin, twin-tower church front, timber roof trusses, fretwork bargeboard,
timber church porch, timber mission chapel, and ridge bell turret.

Every part is a closed, outward-facing mesh with a unique descriptive name. Coordinates match designs.py: x across,
y into the wall (or y <= 0 for facade pieces), z up from bottom-middle."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
KIND = "Church"

BRONZE = (138, 108, 62)
MARBLE = (238, 234, 224)
ZINC = (174, 180, 186)
ZINC_DARK = (138, 146, 154)
AMBER_GLASS = (224, 168, 42)
WAX = (248, 244, 228)
FLAME = (255, 196, 54)
GRAVEL = (212, 208, 198)
ROCK_DARK = (118, 114, 108)
ROCK_LIGHT = (158, 152, 142)


def _clean(geom, tol: float = 4e-4):
    if geom is None or geom.is_empty:
        return geom
    return shapely.make_valid(geom.simplify(tol, preserve_topology=True)).buffer(0)


def _pointed_outline(w: float, h: float) -> np.ndarray:
    return g.arch_outline(w, h, kind="pointed", n=22)


# =========================================================================== #34: Stepped wall buttress (facade)
def _ch_wall_buttress(m: ds._Mesh, v):
    w, h, reach, stages = v["width"], v["height"], v["reach"], int(round(v["stages"]))
    hw = w * 0.5
    pl_h = min(0.75, h * 0.14)
    # Heavy stepped granite base plinth with chamfered drip cap (all y <= 0)
    m.add(sw.GRANITE, *g.box(-hw * 1.18, -reach * 1.14, 0.0, hw * 1.18, 0.0, pl_h * 0.52), piece="base plinth")
    m.add(sw.GRANITE, *g.box(-hw * 1.08, -reach * 1.05, pl_h * 0.52, hw * 1.08, 0.0, pl_h), piece="base plinth")
    rem_h = h - pl_h - 0.35
    sh = rem_h / stages
    z = pl_h
    for i in range(stages):
        frac = 1.0 - 0.52 * (i / max(1, stages))
        r_i = reach * frac
        hw_i = hw * (1.0 - 0.14 * (i / max(1, stages)))
        m.add(ds.STONE, *g.box(-hw_i, -r_i, z, hw_i, 0.0, z + sh - 0.18), piece="buttress stages")
        # Carved Gothic blind trefoil niche recess on front face of each stage (strictly y <= 0)
        nh = max(0.32, (sh - 0.36) * 0.72)
        nw = hw_i * 1.18
        if nh > 0.25 and nw > 0.18:
            n_out = affinity.translate(g.arch_poly(nw, nh, kind="pointed", n=12), 0.0, z + 0.14)
            n_in = _clean(n_out.buffer(-min(0.06, nw * 0.18), join_style=2))
            if not n_in.is_empty:
                g.add_poly_y(m, MARBLE, _clean(n_out.difference(n_in)), -r_i - 0.04, -r_i + 0.01, piece="niche trim")
        # Sloped stone weathering drip cap stepping back to next stage
        r_next = reach * (1.0 - 0.52 * ((i + 1) / max(1, stages)))
        cap_poly = Polygon([(-r_i - 0.06, z + sh - 0.22), (0.0, z + sh - 0.22),
                            (0.0, z + sh + 0.05), (-r_next, z + sh + 0.05)])
        g.add_poly_x(m, sw.GRANITE, _clean(cap_poly), -hw_i - 0.05, hw_i + 0.05, piece="weathering caps")
        z += sh
    # Steeply gabled top weathering cap crowned by crocketed Gothic pinnacle spirelet (all y <= 0)
    r_top = reach * (1.0 - 0.52)
    hw_top = hw * 0.86
    top_poly = Polygon([(-r_top - 0.05, z), (0.0, z), (0.0, h), (-r_top * 0.15, h)])
    g.add_poly_x(m, MARBLE, _clean(top_poly), -hw_top - 0.05, hw_top + 0.05, piece="finial cap")
    pin_r = min(hw_top * 0.58, r_top * 0.44)
    pin_y = -pin_r * 1.15
    pin_h = min(1.35, h * 0.20)
    m.add(MARBLE, *g.prism_n(0.0, pin_y, z + 0.12, z + 0.12 + pin_h * 0.42, pin_r, pin_r * 0.92, n=4,
                             phase=math.pi / 4.0), piece="finial cap")
    m.add(sw.GOLD, *g.prism_n(0.0, pin_y, z + 0.12 + pin_h * 0.42, z + 0.12 + pin_h, pin_r * 0.95, 0.015, n=4,
                              phase=math.pi / 4.0), piece="pinnacle spire")


# =========================================================================== #35: Gothic double door (wall, doorlike)
def _ch_gothic_double_door(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    outer = g.arch_poly(w, h, kind="pointed", n=22)
    f = max(0.09, min(0.20, w * 0.075))
    inner = _clean(outer.buffer(-f, join_style=2))
    # Moulded stone doorframe surround
    g.add_poly_y(m, ds.STONE, _clean(outer.difference(inner)), 0.02, max(0.08, d - 0.01), piece="stone surround")
    bead = _clean(outer.buffer(-0.25 * f, join_style=2).difference(outer.buffer(-0.72 * f, join_style=2)))
    g.add_poly_y(m, sw.GRANITE, bead, -0.04, 0.03, piece="outer moulding")
    # Two heavy planked belian door leaves inside the pointed opening
    rise = min(w * 0.5 * 1.15, h * 0.45)
    sp = h - rise
    y_door = d * 0.48
    left_leaf = _clean(inner.intersection(sbox(-w, 0.0, -0.015, sp)))
    right_leaf = _clean(inner.intersection(sbox(0.015, 0.0, w, sp)))
    g.add_poly_y(m, sw.BELIAN, left_leaf, y_door, y_door + 0.07, piece="door leaves")
    g.add_poly_y(m, sw.BELIAN, right_leaf, y_door, y_door + 0.07, piece="door leaves")
    # Central meeting astragal & transom bar
    m.add(ds.WOOD_DARK, *g.box(-0.04, y_door - 0.02, 0.0, 0.04, y_door + 0.09, sp), piece="astragal")
    m.add(ds.WOOD_DARK, *g.box(-w * 0.5 + f, y_door - 0.03, sp - 0.08, w * 0.5 - f, y_door + 0.09, sp + 0.06),
          piece="transom")
    # Vertical plank battens on door face
    iw = w - 2.0 * f
    for sx in (-1.0, 1.0):
        for k in range(3):
            bx = sx * (0.14 + (iw * 0.5 - 0.22) * k / 2.0)
            m.add(ds.WOOD, *g.box(bx - 0.018, y_door - 0.012, 0.06, bx + 0.018, y_door + 0.01, sp - 0.10),
                  piece="door battens")
    # Scrolled wrought-iron strap hinges & ring pull handles
    for sx in (-1.0, 1.0):
        x_edge = sx * (w * 0.5 - f)
        x_in = sx * (w * 0.14)
        xa, xb = min(x_edge, x_in), max(x_edge, x_in)
        for fz in (0.22, 0.68):
            hz = sp * fz
            m.add(sw.CAST_IRON, *g.box(xa, y_door - 0.022, hz - 0.032, xb, y_door + 0.005, hz + 0.032),
                  piece="strap hinges")
            # Scroll fork at hinge tip
            m.add(sw.CAST_IRON, *g.cyl((x_in, y_door - 0.014, hz), (x_in - sx * 0.10, y_door - 0.014, hz + 0.08),
                                       0.018, n=6), piece="strap hinges")
            m.add(sw.CAST_IRON, *g.cyl((x_in, y_door - 0.014, hz), (x_in - sx * 0.10, y_door - 0.014, hz - 0.08),
                                       0.018, n=6), piece="strap hinges")
        # Iron ring handle near centre meeting stile
        hx = sx * 0.12
        m.add(sw.CAST_IRON, *g.torus((hx, y_door - 0.03, min(1.12, sp * 0.46)), (0, 1, 0), 0.065, 0.014, n1=12, n2=6),
              piece="ring handles")
    # Traceried arch head tympanum
    tymp = _clean(inner.intersection(sbox(-w, sp + 0.04, w, h)))
    g.add_poly_y(m, ds.WOOD_DARK, tymp, y_door + 0.01, y_door + 0.06, piece="tympanum")
    r_oc = min(iw * 0.22, rise * 0.30)
    if r_oc > 0.06:
        oc = ds.circle(0.0, sp + rise * 0.48, r_oc, 20).difference(ds.circle(0.0, sp + rise * 0.48, r_oc * 0.65, 20))
        g.add_poly_y(m, sw.GOLD, _clean(oc), y_door - 0.015, y_door + 0.02, piece="tympanum tracery")


# =========================================================================== #36: Hood mould over arch (facade)
def _ch_hood_mould(m: ds._Mesh, v):
    w, rise, proj = v["width"], v["rise"], v["proj"]
    hw = w * 0.5
    band = max(0.09, min(0.24, w * 0.075))
    # Pointed arch hood band (all y <= 0, springing at z = 0.22)
    z0 = 0.22
    arch_h = z0 + rise
    inner_a = g.arch_poly(w, arch_h, kind="pointed", n=24)
    outer_a = _clean(inner_a.buffer(band, join_style=2))
    clip = sbox(-hw - band - 0.5, z0, hw + band + 0.5, arch_h + band + 0.5)
    hood = _clean(outer_a.difference(inner_a).intersection(clip))
    g.add_poly_y(m, ds.STONE, hood, -proj, 0.0, piece="hood moulding")
    # Outer projecting drip lip
    lip_o = _clean(inner_a.buffer(band * 1.15, join_style=2))
    lip_i = _clean(inner_a.buffer(band * 0.60, join_style=2))
    lip = _clean(lip_o.difference(lip_i).intersection(clip))
    g.add_poly_y(m, MARBLE, lip, -proj * 1.12, -proj * 0.55, piece="drip lip")
    # Horizontal returns & carved foliate label stops at both springings
    ret = max(0.18, band * 1.8)
    for sx in (-1.0, 1.0):
        x0 = sx * hw
        x1 = sx * (hw + band + ret)
        xa, xb = min(x0, x1), max(x0, x1)
        m.add(ds.STONE, *g.box(xa, -proj, z0 - band * 0.35, xb, 0.0, z0 + band * 0.65), piece="returns")
        # Carved block / leaf label stop at outer end
        lx = sx * (hw + band + ret)
        m.add(sw.GRANITE, *g.box(lx - band * 0.65, -proj * 1.05, z0 - band * 1.25,
                                 lx + band * 0.65, 0.0, z0 + band * 0.65), piece="label stops")
    # Carved apex foliate boss
    m.add(sw.GOLD, *g.prism_n(0.0, -proj * 0.55, arch_h + band * 0.3, arch_h + band * 1.85,
                              min(band * 0.72, proj * 0.45), 0.015, n=6), piece="apex finial")


# =========================================================================== #37: Barrel-vaulted ceiling with ribs (ground)
def _ch_barrel_vault(m: ds._Mesh, v):
    span, L, rise, ribs = v["span"], v["length"], v["rise"], int(round(v["ribs"]))
    hs, hl = span * 0.5, L * 0.5
    rise = min(rise, hs * 1.05)
    z_sp = 0.45  # wall cornice springing above base so min_z >= 0
    # Wall cornice ledges on both sides
    for sx in (-1.0, 1.0):
        m.add(ds.STONE, *g.box(sx * hs - 0.24, -hl, 0.0, sx * hs + 0.24, hl, z_sp), piece="wall cornices")
    # Semicircular/segmental barrel shell extruded along y
    n_arc = 21
    angs = np.linspace(math.pi, 0.0, n_arc)
    thick = 0.20
    in_pts = [(hs * math.cos(a), z_sp + rise * math.sin(a)) for a in angs]
    out_pts = [((hs + thick) * math.cos(a), z_sp + (rise + thick) * math.sin(a)) for a in reversed(angs)]
    shell = _clean(Polygon(in_pts + out_pts))
    g.add_poly_y(m, sw.TERRACOTTA, shell, -hl, hl, piece="barrel vault")
    # Transverse dark belian arch ribs & carved corbels along length
    rib_t = max(0.16, min(0.32, span * 0.028))
    rib_in = [((hs - 0.14) * math.cos(a), z_sp + (rise - 0.14) * math.sin(a)) for a in angs]
    rib_out = [((hs + 0.04) * math.cos(a), z_sp + (rise + 0.04) * math.sin(a)) for a in reversed(angs)]
    rib_poly = _clean(Polygon(rib_in + rib_out))
    for i in range(ribs):
        ry = -hl + 0.20 + (L - 0.40) * i / max(1, ribs - 1)
        g.add_poly_y(m, sw.BELIAN, rib_poly, ry - rib_t * 0.5, ry + rib_t * 0.5, piece="transverse ribs")
        for sx in (-1.0, 1.0):
            m.add(sw.GOLD, *g.box(sx * (hs - 0.24), ry - rib_t * 0.7, 0.08,
                                  sx * (hs + 0.08), ry + rib_t * 0.7, z_sp + 0.06), piece="rib corbels")
    # Longitudinal ceiling purlin battens
    for frac in (0.25, 0.50, 0.75):
        a = math.pi * frac
        px = (hs - 0.06) * math.cos(a)
        pz = z_sp + (rise - 0.06) * math.sin(a)
        m.add(ds.WOOD, *g.box(px - 0.06, -hl, pz - 0.06, px + 0.06, hl, pz + 0.06), piece="ceiling battens")


# =========================================================================== #38: Calvary shrine under shingle gable (ground)
def _ch_calvary_shrine(m: ds._Mesh, v):
    w, h, steps = v["width"], v["height"], int(round(v["steps"]))
    hw = w * 0.5
    d = max(1.6, w * 0.65)
    hd = d * 0.5
    # Stepped granite base platform
    sh = min(0.18, h * 0.06)
    z0 = 0.0
    for i in range(steps):
        f = 1.0 - 0.14 * i
        m.add(sw.GRANITE, *g.box(-hw * 0.85 * f, -hd * 0.85 * f, z0,
                                 hw * 0.85 * f, hd * 0.85 * f, z0 + sh), piece="granite steps")
        z0 += sh
    # Central tall wooden Calvary cross with INRI scroll
    eave_h = h * 0.66
    cr_h = max(1.5, h * 0.76 - z0)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.11, cr_h * 0.07), style="latin"), 0.0, z0))
    g.add_poly_y(m, sw.BELIAN, cr, -0.075, 0.075, piece="calvary cross")
    m.add(sw.LIME_WHITE, *g.box(-0.18, -0.095, z0 + cr_h * 0.86, 0.18, -0.07, z0 + cr_h * 0.94), piece="inri plaque")
    # Four belian corner posts with knee braces supporting open gable shelter
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px, py = sx * (hw - 0.18), sy * (hd - 0.18)
            m.add(sw.GRANITE, *g.box(px - 0.14, py - 0.14, 0.0, px + 0.14, py + 0.14, 0.24), piece="post plinths")
            m.add(sw.BELIAN, *g.box(px - 0.08, py - 0.08, 0.24, px + 0.08, py + 0.08, eave_h), piece="shrine posts")
            m.add(ds.WOOD_DARK, *g.cyl((px, py, eave_h - 0.48), (px - sx * 0.38, py, eave_h - 0.04), 0.045, n=6),
                  piece="knee braces")
    # Wall plates & steep shingled gable roof
    for sy in (-hd + 0.18, hd - 0.18):
        m.add(sw.BELIAN, *g.box(-hw - 0.10, sy - 0.08, eave_h - 0.12, hw + 0.10, sy + 0.08, eave_h + 0.04),
              piece="tie beams")
    pitch = math.degrees(math.atan2(max(0.8, h - eave_h), hw + 0.26))
    pitch = max(32.0, min(58.0, pitch))
    top_z = g.add_gable_roof(m, ds.WOOD_DARK, 0.0, 0.0, eave_h, w, d, pitch, thick=0.10, overhang=0.28,
                             ridge_along_x=False, piece="shingle gable")
    # White carved gable bargeboards & finial cross
    span = hw + 0.28
    rise = span * math.tan(math.radians(pitch))
    for sy in (-hd - 0.30, hd + 0.26):
        bb = Polygon([(-span, eave_h - 0.16), (0.0, eave_h + rise - 0.12), (span, eave_h - 0.16),
                      (span, eave_h + 0.04), (0.0, eave_h + rise + 0.08), (-span, eave_h + 0.04)])
        g.add_poly_y(m, sw.LIME_WHITE, _clean(bb), sy, sy + 0.04, piece="bargeboards")
    cr_top = _clean(affinity.translate(g.cross_poly(0.45, 0.05, style="latin"), 0.0, top_z - 0.03))
    g.add_poly_y(m, sw.GOLD, cr_top, -0.025, 0.025, piece="gable cross")


# =========================================================================== #39: Calvary steps (ground)
def _ch_calvary_steps(m: ds._Mesh, v):
    w, flights, steps, landing = v["width"], int(round(v["flights"])), int(round(v["steps"])), v["landing"]
    hw = w * 0.5
    tread = 0.34
    riser = 0.16
    cheek_w = 0.36
    # Total horizontal run
    fl_d = steps * tread
    tot_d = flights * fl_d + flights * landing
    y = -tot_d * 0.5
    z = 0.0
    for f in range(flights):
        # Flight of granite steps
        for s in range(steps):
            y_next = y + tread
            z_next = z + riser
            m.add(sw.GRANITE, *g.box(-hw, y, 0.0, hw, y_next, z_next), piece="granite steps")
            # Sloping cheek wall slice alongside step
            for sx in (-1.0, 1.0):
                cx0 = sx * hw
                cx1 = sx * (hw + cheek_w)
                ca, cb = min(cx0, cx1), max(cx0, cx1)
                m.add(ds.STONE, *g.box(ca, y, 0.0, cb, y_next, z_next + 0.62), piece="cheek walls")
            y, z = y_next, z_next
        # Level paved landing
        y_land = y + landing
        m.add(MARBLE, *g.box(-hw, y, 0.0, hw, y_land, z), piece="landings")
        for sx in (-1.0, 1.0):
            cx0 = sx * hw
            cx1 = sx * (hw + cheek_w)
            ca, cb = min(cx0, cx1), max(cx0, cx1)
            m.add(ds.STONE, *g.box(ca, y, 0.0, cb, y_land, z + 0.65), piece="cheek walls")
            # Pier bollard & cap at each landing
            px = 0.5 * (ca + cb)
            py = y + 0.24
            m.add(sw.GRANITE, *g.box(px - 0.24, py - 0.24, z, px + 0.24, py + 0.24, z + 0.96), piece="landing piers")
            m.add(MARBLE, *g.prism_n(px, py, z + 0.96, z + 1.18, 0.28, 0.04, n=4, phase=math.pi / 4.0),
                  piece="pier caps")
        y = y_land


# =========================================================================== #40: Rood beam with cross (ground)
def _ch_rood_beam(m: ds._Mesh, v):
    span, h, cross_h = v["span"], v["height"], v["cross_h"]
    hs = span * 0.5
    beam_h = max(0.28, span * 0.048)
    beam_d = max(0.24, span * 0.042)
    # Flanking slender timber/stone uprights with plinths & curved knee brackets
    for sx in (-1.0, 1.0):
        px = sx * (hs - 0.14)
        m.add(sw.GRANITE, *g.box(px - 0.20, -0.20, 0.0, px + 0.20, 0.20, 0.32), piece="plinths")
        m.add(sw.BELIAN, *g.box(px - 0.12, -0.12, 0.32, px + 0.12, 0.12, h), piece="uprights")
        m.add(ds.WOOD_DARK, *g.cyl((px, 0.0, h - 0.95), (px - sx * 0.72, 0.0, h - beam_h * 0.4), 0.075, n=8),
              piece="corbel braces")
    # Heavy carved rood beam spanning opening + gilded mouldings
    m.add(sw.BELIAN, *g.box(-hs - 0.12, -beam_d * 0.5, h - beam_h, hs + 0.12, beam_d * 0.5, h), piece="rood beam")
    m.add(sw.GOLD, *g.box(-hs - 0.14, -beam_d * 0.58, h - beam_h * 0.22, hs + 0.14, beam_d * 0.58, h + 0.04),
          piece="beam gilding")
    # Crenellated Gothic cresting along beam top
    n_cr = max(8, int(round(span / 0.42)))
    for i in range(n_cr):
        cx = -hs + 0.3 + (span - 0.6) * i / max(1, n_cr - 1)
        if abs(cx) > 0.35:
            m.add(ds.BRASS, *g.prism_n(cx, 0.0, h + 0.04, h + 0.24, 0.055, 0.01, n=4), piece="cresting")
    # Central moulded boss & large rood cross
    m.add(ds.WOOD_DARK, *g.box(-0.34, -beam_d * 0.72, h, 0.34, beam_d * 0.72, h + 0.26), piece="cross base")
    cr = _clean(affinity.translate(g.cross_poly(cross_h, max(0.12, cross_h * 0.10), style="latin"), 0.0, h + 0.24))
    g.add_poly_y(m, sw.GOLD, cr, -0.07, 0.07, piece="rood cross")
    # Two flanking moulded pedestals for attendant figures
    for sx in (-1.0, 1.0):
        fx = sx * min(hs * 0.42, max(0.85, cross_h * 0.48))
        m.add(ds.STONE, *g.prism_n(fx, 0.0, h + 0.04, h + 0.42, 0.20, 0.24, n=8), piece="figure pedestals")


# =========================================================================== #41: Fluted entrance porch (wall, doorlike)
def _ch_fluted_porch(m: ds._Mesh, v):
    w, h, d, proj, flutes = v["width"], v["height"], v["depth"], v["proj"], int(round(v["flutes"]))
    hw = w * 0.5
    # Stepped deep recessed doorway frame inside the wall opening (y in [0, d])
    m.add(ds.STONE, *g.box(-hw, 0.0, 0.0, -hw + 0.28, d, h), piece="portal jambs")
    m.add(ds.STONE, *g.box(hw - 0.28, 0.0, 0.0, hw, d, h), piece="portal jambs")
    m.add(ds.STONE, *g.box(-hw, 0.0, h - 0.32, hw, d, h), piece="portal lintel")
    # Recessed timber double doors inside opening
    dw = w - 0.64
    dh = h - 0.38
    m.add(sw.BELIAN, *g.box(-dw * 0.5, d * 0.62, 0.04, -0.02, d * 0.74, dh), piece="entrance doors")
    m.add(sw.BELIAN, *g.box(0.02, d * 0.62, 0.04, dw * 0.5, d * 0.74, dh), piece="entrance doors")
    # Projecting vertically fluted side walls extending forward (y in [-proj, 0])
    wall_t = max(0.28, w * 0.075)
    flute_r = min(0.09, proj / max(6.0, flutes * 2.2))
    for sx in (-1.0, 1.0):
        wx0 = sx * hw
        wx1 = sx * (hw + wall_t)
        wa, wb = min(wx0, wx1), max(wx0, wx1)
        m.add(sw.LIME_WHITE, *g.box(wa, -proj, 0.0, wb, 0.06, h - 0.26), piece="fluted walls")
        # Vertical semicircular flutes running up the outer & front wall faces
        for k in range(flutes):
            fy = -proj + 0.12 + (proj - 0.24) * (k + 0.5) / max(1, flutes)
            fx = sx * (hw + wall_t)
            m.add(ds.CONCRETE, *g.cyl((fx, fy, 0.24), (fx, fy, h - 0.32), flute_r, n=8), piece="wall flutes")
        # Side wrought-iron grille panel inset inside porch wall
        g.add_lattice(m, sw.CAST_IRON, sx * (hw - 0.02), sx * (hw + 0.04), 0.90, h - 0.65,
                      -proj * 0.78, -proj * 0.22, nx=2, nz=5, bar=0.025, style="grid", piece="iron grilles")
    # Cantilevered flat modernist concrete canopy slab with fascia cross
    m.add(ds.CONCRETE, *g.box(-hw - wall_t - 0.26, -proj - 0.32, h - 0.28,
                              hw + wall_t + 0.26, 0.06, h + 0.14), piece="canopy slab")
    cr_h = min(1.2, h * 0.26)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.07, cr_h * 0.14), style="latin"), 0.0, h + 0.12))
    g.add_poly_y(m, sw.GOLD, cr, -proj - 0.34, -proj - 0.22, piece="fascia cross")
    # Wide granite entrance steps approaching porch
    g.add_stairs(m, sw.GRANITE, -hw - 0.2, hw + 0.2, -proj - 0.95, 0.0, 0.0, 0.30, 3, piece="porch steps")


# =========================================================================== #42: Square bell tower (ground)
def _ch_bell_tower(m: ds._Mesh, v):
    w, h, stages, openings = v["width"], v["height"], int(round(v["stages"])), int(round(v["openings"]))
    hw = w * 0.5
    spire_h = h * 0.26
    shaft_h = h - spire_h
    pl_h = min(1.4, shaft_h * 0.10)
    # Battered stone plinth & square masonry tower shaft
    m.add(sw.GRANITE, *g.box(-hw - 0.22, -hw - 0.22, 0.0, hw + 0.22, hw + 0.22, pl_h), piece="tower plinth")
    m.add(ds.STONE, *g.box(-hw, -hw, pl_h, hw, hw, shaft_h), piece="tower shaft")
    # Corner stepped angle buttresses up to 80% of shaft
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(sw.GRANITE, *g.box(sx * hw - 0.38, sy * hw - 0.38, 0.0,
                                     sx * hw + 0.38, sy * hw + 0.38, shaft_h * 0.55), piece="corner buttresses")
            m.add(ds.STONE, *g.box(sx * hw - 0.26, sy * hw - 0.26, shaft_h * 0.55,
                                   sx * hw + 0.26, sy * hw + 0.26, shaft_h * 0.85), piece="upper buttresses")
    # Stage string courses, pointed entry portal & lower lancets/clock dials
    st_h = (shaft_h - pl_h) / stages
    for s in range(1, stages + 1):
        sz = pl_h + s * st_h
        m.add(MARBLE, *g.box(-hw - 0.14, -hw - 0.14, sz - 0.16, hw + 0.14, hw + 0.14, sz), piece="string courses")
    # Ground pointed Gothic arched entrance doorway on front (-y)
    dw, dh = min(w * 0.44, 2.2), min(st_h * 0.85, 3.2)
    portal_o = g.arch_poly(dw + 0.34, dh + 0.24, kind="pointed", n=14)
    portal_i = g.arch_poly(dw, dh, kind="pointed", n=14)
    g.add_poly_y(m, MARBLE, _clean(portal_o.difference(portal_i)), -hw - 0.14, -hw + 0.02, piece="portal arch")
    g.add_poly_y(m, sw.BELIAN, portal_i, -hw - 0.08, -hw + 0.04, piece="tower door")
    # Intermediate stained-glass lancets & round clock face medallion below belfry
    for s in range(1, max(1, stages - 1)):
        sz0 = pl_h + s * st_h + st_h * 0.18
        lh = st_h * 0.62
        lw = min(w * 0.26, lh * 0.42)
        if s == stages - 2 and stages >= 3:
            # round tower clock medallion on all 4 faces
            cr = min(w * 0.24, st_h * 0.34)
            cz = pl_h + (s + 0.5) * st_h
            for ax, pos in (((0, 1, 0), (0, -hw - 0.04, cz)), ((0, 1, 0), (0, hw + 0.04, cz)),
                            ((1, 0, 0), (-hw - 0.04, 0, cz)), ((1, 0, 0), (hw + 0.04, 0, cz))):
                m.add(sw.GOLD, *g.torus(pos, ax, cr, max(0.04, cr * 0.14), n1=16, n2=6), piece="clock bezels")
                p0 = np.array(pos) - np.array(ax) * 0.03
                p1 = np.array(pos) + np.array(ax) * 0.03
                m.add(MARBLE, *g.cyl(p0, p1, cr * 0.92, n=16), piece="portal arch")
        else:
            lan = affinity.translate(g.arch_poly(lw, lh, kind="pointed", n=10), 0.0, sz0)
            g.add_poly_y(m, ds.STAINED_GLASS, lan, -hw - 0.04, hw + 0.04, piece="tower lancets")
            g.add_poly_x(m, ds.STAINED_GLASS, lan, -hw - 0.04, hw + 0.04, piece="tower lancets")
    # Top belfry stage with tall pointed louvred openings & arch hoods on all 4 faces
    bel_z0 = shaft_h - st_h + 0.22
    bel_h = max(1.2, st_h * 0.72)
    ow = min(w * 0.74 / openings * 0.72, bel_h * 0.42)
    for i in range(openings):
        off = -w * 0.34 + w * 0.68 * (i + 0.5) / openings
        lan_b = affinity.translate(g.arch_poly(ow, bel_h, kind="pointed", n=12), off, bel_z0)
        hood_b = _clean(lan_b.buffer(0.09, join_style=2).difference(lan_b))
        for sy in (-1.0, 1.0):
            y0, y1 = (sy * hw - 0.06, sy * hw + 0.06)
            g.add_poly_y(m, ds.DARK, lan_b, y0, y1, piece="belfry openings")
            g.add_poly_y(m, MARBLE, hood_b, sy * (hw + 0.09) if sy < 0 else hw - 0.02,
                         -hw + 0.02 if sy < 0 else hw + 0.09, piece="portal arch")
            g.add_lattice(m, sw.BELIAN, off - ow * 0.44, off + ow * 0.44, bel_z0 + 0.06, bel_z0 + bel_h * 0.74,
                          y0 - 0.02, y1 + 0.02, nx=2, nz=6, bar=0.03, style="louvre", piece="belfry louvres")
        for sx in (-1.0, 1.0):
            x0, x1 = (sx * hw - 0.06, sx * hw + 0.06)
            g.add_poly_x(m, ds.DARK, lan_b, x0, x1, piece="belfry openings")
    # Crenellated parapet with alternating merlons, 4 corner pinnacles & octagonal spire with lucarnes + gold cross
    m.add(sw.GRANITE, *g.box(-hw - 0.16, -hw - 0.16, shaft_h, hw + 0.16, hw + 0.16, shaft_h + 0.48), piece="parapet")
    for k in range(3):
        moff = -hw * 0.65 + hw * 0.65 * k
        m.add(sw.GRANITE, *g.box(moff - 0.26, -hw - 0.16, shaft_h + 0.48, moff + 0.26, -hw + 0.14, shaft_h + 0.88),
              piece="parapet")
        m.add(sw.GRANITE, *g.box(moff - 0.26, hw - 0.14, shaft_h + 0.48, moff + 0.26, hw + 0.16, shaft_h + 0.88),
              piece="parapet")
        m.add(sw.GRANITE, *g.box(-hw - 0.16, moff - 0.26, shaft_h + 0.48, -hw + 0.14, moff + 0.26, shaft_h + 0.88),
              piece="parapet")
        m.add(sw.GRANITE, *g.box(hw - 0.14, moff - 0.26, shaft_h + 0.48, hw + 0.16, moff + 0.26, shaft_h + 0.88),
              piece="parapet")
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(MARBLE, *g.prism_n(sx * hw, sy * hw, shaft_h + 0.48, shaft_h + 0.48 + spire_h * 0.46,
                                     w * 0.10, 0.02, n=4), piece="corner pinnacles")
    m.add(ds.LEAD, *g.prism_n(0.0, 0.0, shaft_h + 0.45, h - 0.65, hw * 0.92, 0.05, n=8), piece="tower spire")
    # 4 spire lucarne gablets at mid-spire
    z_luc = shaft_h + 0.45 + spire_h * 0.24
    r_luc = hw * 0.66
    for k in range(4):
        ang = k * math.pi / 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        m.add(MARBLE, *g.obox((r_luc * ca, r_luc * sa, z_luc), (0.28 * (-sa) + 0.18 * ca, 0.28 * ca + 0.18 * sa, 0),
                              (0.28 * ca, 0.28 * sa, 0), (0, 0, spire_h * 0.14)), piece="corner pinnacles")
    cr_h = max(0.85, spire_h * 0.26)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.06, cr_h * 0.14), style="latin"), 0.0, h - 0.70))
    g.add_poly_y(m, sw.GOLD, cr, -0.04, 0.04, piece="spire cross")


# =========================================================================== #43: Rock grotto niche (ground)
def _ch_rock_grotto(m: ds._Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    hw, hd = w * 0.5, d * 0.5
    # Low perimeter stone kerb
    m.add(sw.GRANITE, *g.box(-hw * 1.05, -hd * 1.05, 0.0, hw * 1.05, hd * 1.05, 0.22), piece="grotto kerb")
    # Deterministic lumpy artificial rockwork boulders forming an arched mound
    rng = np.random.default_rng(202612)
    nz = 6
    for iz in range(nz):
        fz = (iz + 0.45) / nz
        z_c = 0.20 + (h - 0.45) * fz
        rad_x = hw * (1.0 - 0.52 * (fz ** 1.4))
        rad_y = hd * (1.0 - 0.45 * (fz ** 1.3))
        n_b = max(5, 11 - iz)
        for k in range(n_b):
            ang = 2.0 * math.pi * k / n_b + rng.uniform(-0.18, 0.18)
            bx = rad_x * 0.78 * math.cos(ang)
            by = rad_y * 0.72 * math.sin(ang)
            # Leave arched statue niche open on upper front face (y < 0, |x| < w*0.24, z in [h*0.40, h*0.84])
            if by < -0.05 and abs(bx) < w * 0.24 and h * 0.36 < z_c < h * 0.84:
                continue
            br = max(0.22, min(w, h) * rng.uniform(0.13, 0.21) * (1.0 - 0.22 * fz))
            bh = br * rng.uniform(0.75, 1.15)
            col = ROCK_DARK if (iz + k) % 2 == 0 else ROCK_LIGHT
            piece = "dark boulders" if col == ROCK_DARK else "light boulders"
            m.add(col, *g.prism_n(bx, by, max(0.02, z_c - bh * 0.5), z_c + bh * 0.5,
                                  br, br * rng.uniform(0.55, 0.85), n=7, phase=float(rng.uniform(0, 1))), piece=piece)
    # Recessed stone niche backing & empty statue pedestal high up
    nw = w * 0.38
    nh = h * 0.42
    nz0 = h * 0.40
    niche_arch = affinity.translate(g.arch_poly(nw, nh, kind="round", n=16), 0.0, nz0)
    g.add_poly_y(m, ds.STONE, niche_arch, -hd * 0.15, hd * 0.18, piece="niche back")
    m.add(MARBLE, *g.prism_n(0.0, -hd * 0.25, nz0 - 0.06, nz0 + 0.16, nw * 0.30, nw * 0.35, n=8), piece="statue ledge")
    # Lower stone altar / kneeling ledge & candles
    m.add(ds.STONE, *g.box(-hw * 0.48, -hd * 0.92, 0.22, hw * 0.48, -hd * 0.28, 0.82), piece="altar ledge")
    for sx in (-0.28, 0.28):
        cx = sx * hw
        m.add(WAX, *g.cyl((cx, -hd * 0.65, 0.82), (cx, -hd * 0.65, 1.06), 0.032, n=8), piece="shrine candles")
        m.add(FLAME, *g.cyl((cx, -hd * 0.65, 1.06), (cx, -hd * 0.65, 1.12), 0.02, 0.002, n=6), piece="flames")


# =========================================================================== #44: Christian grave with cross & kerb (ground)
def _ch_christian_grave(m: ds._Mesh, v):
    w, L, kh, sh = v["width"], v["length"], v["kerb_h"], v["stone_h"]
    hw, hl = w * 0.5, L * 0.5
    kt = 0.12
    # Raised terrazzo/granite perimeter kerb enclosure & gravel slab infill
    m.add(sw.GRANITE, *g.box(-hw, -hl, 0.0, hw, -hl + kt, kh), piece="grave kerb")
    m.add(sw.GRANITE, *g.box(-hw, hl - kt, 0.0, hw, hl, kh), piece="grave kerb")
    m.add(sw.GRANITE, *g.box(-hw, -hl, 0.0, -hw + kt, hl, kh), piece="grave kerb")
    m.add(sw.GRANITE, *g.box(hw - kt, -hl, 0.0, hw, hl, kh), piece="grave kerb")
    m.add(GRAVEL, *g.box(-hw + kt, -hl + kt, 0.0, hw - kt, hl - kt, kh * 0.72), piece="gravel infill")
    # Corner kerb posts
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m.add(MARBLE, *g.box(sx * hw - 0.08, sy * hl - 0.08, 0.0, sx * hw + 0.08, sy * hl + 0.08, kh + 0.08),
                  piece="kerb corners")
    # Headstone plinth & carved arched granite headstone at +y end
    hy = hl - 0.24
    m.add(sw.GRANITE, *g.box(-hw * 0.82, hy - 0.16, kh * 0.70, hw * 0.82, hy + 0.16, kh + 0.14),
          piece="headstone plinth")
    hs_poly = affinity.translate(g.arch_poly(w * 0.72, sh * 0.72, kind="round", n=16), 0.0, kh + 0.14)
    g.add_poly_y(m, ds.STONE, hs_poly, hy - 0.08, hy + 0.08, piece="headstone")
    # Recessed marble inscription plaque
    m.add(MARBLE, *g.box(-w * 0.26, hy - 0.095, kh + 0.24, w * 0.26, hy - 0.06, kh + 0.14 + sh * 0.50),
          piece="inscription plaque")
    # Crowning granite cross on headstone apex + brass flower vase
    cr_h = max(0.32, sh * 0.42)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.05, cr_h * 0.18), style="latin"),
                                   0.0, kh + 0.12 + sh * 0.70))
    g.add_poly_y(m, sw.GRANITE, cr, hy - 0.05, hy + 0.05, piece="headstone cross")
    m.add(ds.BRASS, *g.cyl((0.0, -hl + 0.34, kh * 0.72), (0.0, -hl + 0.34, kh * 0.72 + 0.22), 0.065, 0.09, n=12),
          piece="flower vase")


# =========================================================================== #45: Belian sirap shingle roof (ground)
def _ch_sirap_roof(m: ds._Mesh, v):
    L, w, pitch = v["length"], v["width"], v["pitch"]
    hl, hw = L * 0.5, w * 0.5
    ang = math.radians(pitch)
    # Timber wall plates, tie beams & rafters
    for sy in (-hw + 0.12, hw - 0.12):
        m.add(sw.BELIAN, *g.box(-hl, sy - 0.08, 0.0, hl, sy + 0.08, 0.16), piece="wall plates")
    n_raf = max(4, int(round(L / 1.4)) + 1)
    span = hw + 0.30
    rise = span * math.tan(ang)
    for i in range(n_raf):
        rx = -hl + L * i / (n_raf - 1)
        m.add(ds.WOOD_DARK, *g.cyl((rx, -span, 0.12), (rx, 0.0, 0.12 + rise), 0.055, n=6), piece="rafters")
        m.add(ds.WOOD_DARK, *g.cyl((rx, span, 0.12), (rx, 0.0, 0.12 + rise), 0.055, n=6), piece="rafters")
    # Base roof sheathing slab
    g.add_gable_roof(m, ds.WOOD, 0.0, 0.0, 0.14, L, w, pitch, thick=0.05, overhang=0.30,
                     ridge_along_x=True, piece="sheathing")
    # Overlapping stepped courses of split belian sirap ironwood shingles on both slopes
    slope_len = math.hypot(span, rise)
    n_rows = max(6, min(22, int(round(slope_len / 0.28))))
    for side in (-1.0, 1.0):
        for r in range(n_rows):
            f0 = r / n_rows
            f1 = min(1.0, (r + 1.15) / n_rows)
            ym = side * span * (1.0 - 0.5 * (f0 + f1))
            zm = 0.21 + rise * (0.5 * (f0 + f1)) + 0.015
            dy = -side * span * (f1 - f0) * 0.5
            dz = rise * (f1 - f0) * 0.5
            col = sw.BELIAN if r % 2 == 0 else ds.WOOD_DARK
            piece = "sirap shingles" if r % 2 == 0 else "shingle courses"
            m.add(col, *g.obox((0.0, ym, zm), (hl + 0.30, 0, 0), (0, dy, dz),
                               (0, -side * math.sin(ang) * 0.016, math.cos(ang) * 0.016)), piece=piece)
    # Heavy ridge cap beam & gable verge bargeboards
    m.add(sw.BELIAN, *g.box(-hl - 0.34, -0.11, 0.20 + rise, hl + 0.34, 0.11, 0.34 + rise), piece="ridge cap")
    for sx in (-hl - 0.32, hl + 0.28):
        bb = Polygon([(-span, 0.04), (0.0, 0.04 + rise), (span, 0.04),
                      (span, 0.24), (0.0, 0.24 + rise), (-span, 0.24)])
        g.add_poly_x(m, sw.TIMBER_LIGHT, _clean(bb), sx, sx + 0.04, piece="bargeboards")


# =========================================================================== #46: Corrugated zinc roof skin (ground)
def _ch_zinc_roof(m: ds._Mesh, v):
    L, w, pitch = v["length"], v["width"], v["pitch"]
    hl, hw = L * 0.5, w * 0.5
    ang = math.radians(pitch)
    span = hw + 0.28
    rise = span * math.tan(ang)
    # Timber purlins supporting zinc sheets
    for sy in (-hw + 0.12, hw - 0.12):
        m.add(ds.WOOD, *g.box(-hl, sy - 0.07, 0.0, hl, sy + 0.07, 0.14), piece="wall plates")
    for f in (0.33, 0.67):
        for side in (-1.0, 1.0):
            py = side * span * (1.0 - f)
            pz = 0.12 + rise * f
            m.add(sw.TIMBER_LIGHT, *g.box(-hl, py - 0.05, pz - 0.05, hl, py + 0.05, pz + 0.05), piece="purlins")
    # Corrugated zinc base roof deck
    g.add_gable_roof(m, ZINC, 0.0, 0.0, 0.16, L, w, pitch, thick=0.04, overhang=0.28,
                     ridge_along_x=True, piece="zinc sheets")
    # Raised box-rib corrugations running down both roof slopes
    n_ribs = max(10, min(40, int(round((L + 0.56) / 0.24))))
    for i in range(n_ribs):
        rx = -hl - 0.24 + (L + 0.48) * i / max(1, n_ribs - 1)
        for side in (-1.0, 1.0):
            p0 = (rx, side * span, 0.21)
            p1 = (rx, 0.0, 0.21 + rise)
            m.add(ZINC_DARK, *g.cyl(p0, p1, 0.022, n=5), piece="corrugated ribs")
    # Galvanized metal ridge flashing cap & eave gutters
    m.add(ZINC_DARK, *g.box(-hl - 0.30, -0.14, 0.20 + rise, hl + 0.30, 0.14, 0.28 + rise), piece="ridge flashing")
    for side in (-1.0, 1.0):
        m.add(ds.ALU, *g.box(-hl - 0.28, side * (span + 0.04) - 0.05, 0.08,
                             hl + 0.28, side * (span + 0.04) + 0.05, 0.17), piece="eave gutters")


# =========================================================================== #47: Twin-tower Gothic church front (ground)
def _ch_twin_tower_front(m: ds._Mesh, v):
    w, th, nh = v["width"], v["tower_h"], v["nave_h"]
    tw = min(w * 0.30, 7.2)
    nw = w - 2.0 * tw
    td = tw * 0.92
    # Central gabled nave facade
    nh = min(nh, th * 0.72)
    gable_h = min(nw * 0.52, th * 0.26)
    nave_poly = Polygon([(-nw * 0.5, 0.0), (nw * 0.5, 0.0), (nw * 0.5, nh),
                         (0.0, nh + gable_h), (-nw * 0.5, nh)])
    g.add_poly_y(m, ds.STONE, nave_poly, -td * 0.35, td * 0.45, piece="nave facade")
    # Grand granite entry steps & recessed triple Gothic portals
    g.add_stairs(m, sw.GRANITE, -nw * 0.48, nw * 0.48, -td * 0.68, -td * 0.34, 0.0, 0.48, 3, piece="entry steps")
    pw = min(nw * 0.44, 3.8)
    ph = min(nh * 0.42, 5.0)
    portal = g.arch_poly(pw, ph, kind="pointed", n=18)
    g.add_poly_y(m, sw.BELIAN, portal, -td * 0.39, -td * 0.33, piece="main portal")
    # stepped 2-order marble portal archivolts + gablet hood crowning central portal
    ring_p = _clean(portal.buffer(0.32, join_style=2).difference(portal).intersection(sbox(-nw, 0.0, nw, nh)))
    g.add_poly_y(m, MARBLE, ring_p, -td * 0.48, -td * 0.34, piece="portal arch")
    pgab = Polygon([(-pw * 0.62, ph * 0.68), (0.0, ph + 1.15), (pw * 0.62, ph * 0.68),
                    (pw * 0.52, ph * 0.68), (0.0, ph + 0.92), (-pw * 0.52, ph * 0.68)])
    g.add_poly_y(m, MARBLE, _clean(pgab), -td * 0.52, -td * 0.34, piece="portal arch")
    # gilded centre door astragal & transom
    m.add(sw.GOLD, *g.box(-0.07, -td * 0.42, 0.48, 0.07, -td * 0.37, ph * 0.66), piece="gable cross")
    # Rich spoked Central Gothic rose window with amber hub & stone tracery above portal
    rr = min(nw * 0.29, (nh - ph) * 0.35)
    rz = ph + (nh - ph) * 0.56
    g.add_poly_y(m, ds.STAINED_GLASS, ds.circle(0.0, rz, rr, 24), -td * 0.39, -td * 0.33, piece="rose glass")
    g.add_poly_y(m, AMBER_GLASS, ds.circle(0.0, rz, rr * 0.30, 16), -td * 0.41, -td * 0.35, piece="rose hub")
    g.add_poly_y(m, MARBLE, ds.circle(0.0, rz, rr + 0.20, 24).difference(ds.circle(0.0, rz, rr - 0.10, 24)),
                 -td * 0.46, -td * 0.34, piece="rose tracery")
    g.add_poly_y(m, MARBLE, ds.circle(0.0, rz, rr * 0.34, 16).difference(ds.circle(0.0, rz, rr * 0.24, 16)),
                 -td * 0.45, -td * 0.35, piece="rose tracery")
    for k in range(8):
        ang = k * math.pi / 4.0
        m.add(MARBLE, *g.cyl((rr * 0.28 * math.cos(ang), -td * 0.41, rz + rr * 0.28 * math.sin(ang)),
                             (rr * 0.96 * math.cos(ang), -td * 0.41, rz + rr * 0.96 * math.sin(ang)),
                             max(0.045, rr * 0.055), n=6), piece="rose tracery")
    # Moulded gable coping & gilded gable cross finial
    gcop = Polygon([(-nw * 0.52, nh - 0.15), (0.0, nh + gable_h + 0.28), (nw * 0.52, nh - 0.15),
                    (nw * 0.52, nh - 0.42), (0.0, nh + gable_h - 0.06), (-nw * 0.52, nh - 0.42)])
    g.add_poly_y(m, MARBLE, _clean(gcop), -td * 0.44, -td * 0.30, piece="portal arch")
    cr_n = _clean(affinity.translate(g.cross_poly(max(1.0, gable_h * 0.36), 0.11, style="latin"),
                                     0.0, nh + gable_h + 0.18))
    g.add_poly_y(m, sw.GOLD, cr_n, -td * 0.30, -td * 0.18, piece="gable cross")
    # Twin flanking square Gothic towers with stepped buttresses, side portals, belfry louvres, pinnacles & spires
    spire_h = th * 0.32
    shaft_h = th - spire_h
    for sx in (-1.0, 1.0):
        tx = sx * (nw * 0.5 + tw * 0.5)
        htw, htd = tw * 0.5, td * 0.5
        m.add(ds.STONE, *g.box(tx - htw, -htd, 0.0, tx + htw, htd, shaft_h), piece="tower shafts")
        # Side arched tower entrance portal at ground
        spw, sph = tw * 0.44, min(ph * 0.78, shaft_h * 0.22)
        sport = affinity.translate(g.arch_poly(spw, sph, kind="pointed", n=12), tx, 0.0)
        g.add_poly_y(m, sw.BELIAN, sport, -htd - 0.05, -htd + 0.04, piece="main portal")
        g.add_poly_y(m, MARBLE, _clean(sport.buffer(0.20, join_style=2).difference(sport).intersection(
            sbox(tx - htw, 0.0, tx + htw, shaft_h))), -htd - 0.11, -htd + 0.02, piece="portal arch")
        # Two-stage stepped corner buttresses & horizontal string courses
        for bx in (-1.0, 1.0):
            for by in (-1.0, 1.0):
                m.add(sw.GRANITE, *g.box(tx + bx * htw - 0.38, by * htd - 0.38, 0.0,
                                         tx + bx * htw + 0.38, by * htd + 0.38, shaft_h * 0.45),
                      piece="tower buttresses")
                m.add(sw.GRANITE, *g.box(tx + bx * htw - 0.28, by * htd - 0.28, shaft_h * 0.45,
                                         tx + bx * htw + 0.28, by * htd + 0.28, shaft_h * 0.80),
                      piece="tower buttresses")
        for fz in (0.30, 0.62, 0.96):
            sz = shaft_h * fz
            m.add(MARBLE, *g.box(tx - htw - 0.16, -htd - 0.16, sz - 0.18,
                                 tx + htw + 0.16, htd + 0.16, sz), piece="string courses")
        # Paired stacked lancet belfry openings with stone arch hoods on front & outer side faces
        for fz in (0.42, 0.72):
            lz = shaft_h * fz
            lh = shaft_h * 0.20
            lw = tw * 0.24
            for ox in (-tw * 0.20, tw * 0.20):
                lan = affinity.translate(g.arch_poly(lw, lh, kind="pointed", n=10), tx + ox, lz)
                g.add_poly_y(m, ds.DARK, lan, -htd - 0.05, -htd + 0.04, piece="belfry lancets")
                g.add_poly_y(m, MARBLE, _clean(lan.buffer(0.10, join_style=2).difference(lan)),
                             -htd - 0.10, -htd + 0.02, piece="portal arch")
                if fz > 0.6:
                    # outer tower side belfry lancets
                    lan_s = affinity.translate(g.arch_poly(lw, lh, kind="pointed", n=10), ox, lz)
                    fx_s = tx + sx * htw
                    g.add_poly_x(m, ds.DARK, lan_s, fx_s - 0.05, fx_s + 0.05, piece="belfry lancets")
        # Crenellated tower parapet, four tall corner pinnacles & octagonal spire with gilded cross
        m.add(sw.GRANITE, *g.box(tx - htw - 0.14, -htd - 0.14, shaft_h, tx + htw + 0.14, htd + 0.14, shaft_h + 0.72),
              piece="tower buttresses")
        for bx in (-1.0, 1.0):
            for by in (-1.0, 1.0):
                m.add(MARBLE, *g.prism_n(tx + bx * htw * 0.94, by * htd * 0.94, shaft_h + 0.55,
                                         shaft_h + 0.55 + spire_h * 0.38, tw * 0.10, 0.02, n=4),
                      piece="tower pinnacles")
        m.add(ds.LEAD, *g.prism_n(tx, 0.0, shaft_h + 0.45, th - 0.8, htw * 0.90, 0.06, n=8), piece="tower spires")
        cr_t = _clean(affinity.translate(g.cross_poly(max(1.1, spire_h * 0.24), 0.09, style="latin"),
                                         tx, th - 0.85))
        g.add_poly_y(m, sw.GOLD, cr_t, -0.05, 0.05, piece="spire crosses")


# =========================================================================== #48: Exposed timber roof trusses (ground)
def _ch_roof_trusses(m: ds._Mesh, v):
    span, L, trusses, pitch = v["span"], v["length"], int(round(v["trusses"])), v["pitch"]
    hs, hl = span * 0.5, L * 0.5
    ang = math.radians(pitch)
    rise = hs * math.tan(ang)
    z0 = 0.55  # stone corbel height above ground
    tb = max(0.14, min(0.24, span * 0.024))
    # Longitudinal wall plates, purlins, ridge beam & ceiling boarding
    for sx in (-1.0, 1.0):
        m.add(sw.BELIAN, *g.box(sx * hs - tb * 0.6, -hl, z0 - 0.16, sx * hs + tb * 0.6, hl, z0 + 0.04),
              piece="wall plates")
    for f in (0.35, 0.70):
        for sx in (-1.0, 1.0):
            px = sx * hs * (1.0 - f)
            pz = z0 + rise * f
            m.add(ds.WOOD, *g.box(px - 0.08, -hl, pz - 0.08, px + 0.08, hl, pz + 0.08), piece="purlins")
    m.add(sw.BELIAN, *g.box(-0.09, -hl, z0 + rise - 0.12, 0.09, hl, z0 + rise + 0.10), piece="ridge beam")
    g.add_gable_roof(m, sw.TIMBER_LIGHT, 0.0, 0.0, z0 + 0.06, span, L, pitch, thick=0.06, overhang=0.08,
                     ridge_along_x=False, piece="boarded ceiling")
    # Exposed king-post & arched-brace belian trusses
    for i in range(trusses):
        ty = -hl + 0.25 + (L - 0.50) * i / max(1, trusses - 1)
        # Stone wall corbels
        for sx in (-1.0, 1.0):
            m.add(ds.STONE, *g.box(sx * hs - 0.22, ty - 0.16, 0.0, sx * hs + 0.22, ty + 0.16, z0),
                  piece="wall corbels")
        # Horizontal tie beam & collar beam
        m.add(sw.BELIAN, *g.box(-hs, ty - tb * 0.5, z0 - tb * 0.5, hs, ty + tb * 0.5, z0 + tb * 0.5),
              piece="tie beams")
        # Principal rafters
        for sx in (-1.0, 1.0):
            m.add(sw.BELIAN, *g.cyl((sx * hs, ty, z0), (0.0, ty, z0 + rise), tb * 0.55, n=6),
                  piece="principal rafters")
            # Diagonal queen/king struts
            m.add(ds.WOOD_DARK, *g.cyl((0.0, ty, z0 + rise * 0.12), (sx * hs * 0.45, ty, z0 + rise * 0.55),
                                       tb * 0.40, n=6), piece="truss struts")
            # Curved arch-brace from wall corbel up to tie beam
            brace_pts = [
                (sx * (hs - 0.10), ty, 0.12),
                (sx * (hs - 0.48), ty, z0 * 0.65),
                (sx * (hs - 1.15), ty, z0 - 0.04),
            ]
            m.add(ds.WOOD_DARK, *g.pipe(brace_pts, tb * 0.42, n=6), piece="arch braces")
        # Central king post
        m.add(sw.BELIAN, *g.box(-tb * 0.5, ty - tb * 0.5, z0, tb * 0.5, ty + tb * 0.5, z0 + rise),
              piece="king posts")


# =========================================================================== #49: Fretwork bargeboard (facade)
def _ch_bargeboard(m: ds._Mesh, v):
    w, pitch, bd = v["width"], v["pitch"], v["board_d"]
    hw = w * 0.5
    ang = math.radians(pitch)
    rise = hw * math.tan(ang)
    t = 0.055  # thickness protruding toward -y (all y <= 0)
    dz = bd / math.cos(ang)
    # Main gable bargeboards meeting at apex
    board = Polygon([(-hw, 0.0), (0.0, rise), (hw, 0.0),
                     (hw, dz), (0.0, rise + dz), (-hw, dz)])
    g.add_poly_y(m, sw.LIME_WHITE, _clean(board), -t, 0.0, piece="bargeboards")
    # Moulded upper verge trim
    verge = Polygon([(-hw - 0.06, dz), (0.0, rise + dz), (hw + 0.06, dz),
                     (hw + 0.06, dz + 0.06), (0.0, rise + dz + 0.06), (-hw - 0.06, dz + 0.06)])
    g.add_poly_y(m, sw.BELIAN, _clean(verge), -t * 1.25, 0.0, piece="verge trim")
    # Scalloped trefoil drop fretwork pendants along both lower gable edges (all y <= 0)
    slope = math.hypot(hw, rise)
    n_sc = max(4, min(18, int(round(slope / max(0.22, bd * 0.85)))))
    pr = min(bd * 0.30, slope / (n_sc * 2.2))
    drops = []
    for sx in (-1.0, 1.0):
        for k in range(n_sc):
            f = (k + 0.5) / n_sc
            px = sx * hw * (1.0 - f)
            pz = rise * f - pr * 0.15
            drops.append(Polygon([
                (px - pr * 0.55, pz + pr * 0.45),
                (px + pr * 0.55, pz + pr * 0.45),
                (px + pr * 0.32, pz - pr * 0.65),
                (px, pz - pr * 1.15),
                (px - pr * 0.32, pz - pr * 0.65),
            ]))
    g.add_poly_y(m, sw.LIME_WHITE, _clean(unary_union(drops)), -t, 0.0, piece="fretwork drops")
    # Turned gable apex spire finial & lower pendant drop (strictly y <= 0)
    fin_r = min(0.022, t * 0.36)
    m.add(sw.BELIAN, *g.cyl((0.0, -t * 0.52, rise - bd * 1.1), (0.0, -t * 0.52, rise + dz + bd * 2.2),
                            fin_r * 0.85, fin_r * 0.35, n=10), piece="gable finial")
    m.add(sw.GOLD, *g.cyl((0.0, -t * 0.52, rise + dz + bd * 0.7), (0.0, -t * 0.52, rise + dz + bd * 1.15),
                          fin_r * 1.25, fin_r * 0.85, n=10), piece="finial collar")


# =========================================================================== #50: Timber gabled church porch (wall, doorlike)
def _ch_timber_porch(m: ds._Mesh, v):
    w, h, d, proj, pitch = v["width"], v["height"], v["depth"], v["proj"], v["pitch"]
    hw = w * 0.5
    eave_h = max(2.1, h * 0.76)
    # Recessed timber doorframe & double doors inside the cut wall opening (y in [0, d])
    m.add(sw.BELIAN, *g.box(-hw, 0.0, 0.0, -hw + 0.16, d, h), piece="door frame")
    m.add(sw.BELIAN, *g.box(hw - 0.16, 0.0, 0.0, hw, d, h), piece="door frame")
    m.add(sw.BELIAN, *g.box(-hw, 0.0, h - 0.18, hw, d, h), piece="door frame")
    m.add(ds.WOOD, *g.box(-hw + 0.16, d * 0.55, 0.04, -0.02, d * 0.68, h - 0.18), piece="church doors")
    m.add(ds.WOOD, *g.box(0.02, d * 0.55, 0.04, hw - 0.16, d * 0.68, h - 0.18), piece="church doors")
    # Granite entry plinth, porch floor & front steps (projecting toward -y)
    m.add(sw.GRANITE, *g.box(-hw - 0.10, -proj, 0.0, hw + 0.10, 0.04, 0.28), piece="porch plinth")
    g.add_stairs(m, sw.GRANITE, -hw * 0.75, hw * 0.75, -proj - 0.65, -proj, 0.0, 0.28, 2, piece="entry steps")
    # Belian corner posts, knee braces & balustered side rails
    for sx in (-1.0, 1.0):
        px = sx * (hw - 0.08)
        for py in (-proj + 0.12, -0.14):
            m.add(sw.BELIAN, *g.box(px - 0.085, py - 0.085, 0.28, px + 0.085, py + 0.085, eave_h), piece="porch posts")
        m.add(ds.WOOD_DARK, *g.cyl((px, -proj + 0.12, eave_h - 0.45), (px - sx * 0.40, -proj + 0.12, eave_h - 0.04),
                                   0.048, n=6), piece="knee braces")
        g.add_balustrade(m, ds.WOOD, (px, -proj + 0.16, 0.28), (px, -0.16, 0.28), h=0.88, spacing=0.22,
                         rail_col=sw.BELIAN, post_r=0.04, piece="side rails")
        m.add(sw.BELIAN, *g.box(px - 0.09, -proj - 0.18, eave_h - 0.12, px + 0.09, 0.04, eave_h + 0.04),
              piece="wall plates")
    # Steep shingled gable roof projecting forward from wall
    top_z = g.add_gable_roof(m, ds.WOOD_DARK, 0.0, -proj * 0.5, eave_h, w, proj, pitch, thick=0.10, overhang=0.28,
                             ridge_along_x=False, piece="porch roof")
    # Carved white front bargeboard & apex cross finial
    span = hw + 0.28
    rise = span * math.tan(math.radians(pitch))
    bb = Polygon([(-span, eave_h - 0.16), (0.0, eave_h + rise - 0.12), (span, eave_h - 0.16),
                  (span, eave_h + 0.04), (0.0, eave_h + rise + 0.08), (-span, eave_h + 0.04)])
    g.add_poly_y(m, sw.LIME_WHITE, _clean(bb), -proj - 0.30, -proj - 0.24, piece="bargeboards")
    cr = _clean(affinity.translate(g.cross_poly(0.48, 0.055, style="latin"), 0.0, top_z - 0.04))
    g.add_poly_y(m, sw.GOLD, cr, -proj - 0.26, -proj - 0.20, piece="porch cross")


# =========================================================================== #51: Raised timber mission chapel (ground)
def _ch_mission_chapel(m: ds._Mesh, v):
    w, L, st, bays = v["width"], v["length"], v["stilts"], int(round(v["bays"]))
    hw, hl = w * 0.5, L * 0.5
    wall_h = 3.6
    z_fl = st
    z_eave = z_fl + wall_h
    # Grid of belian stilts & diagonal bracing under chapel floor
    n_x = 3
    n_y = bays + 1
    for ix in range(n_x):
        sx = -hw + 0.35 + (w - 0.70) * ix / (n_x - 1)
        for iy in range(n_y):
            sy = -hl + 0.35 + (L - 0.70) * iy / (n_y - 1)
            m.add(sw.GRANITE, *g.box(sx - 0.16, sy - 0.16, 0.0, sx + 0.16, sy + 0.16, 0.18), piece="stilt footings")
            m.add(sw.BELIAN, *g.box(sx - 0.10, sy - 0.10, 0.18, sx + 0.10, sy + 0.10, z_fl), piece="belian stilts")
    # Floor bearers & raised deck
    m.add(sw.BELIAN, *g.box(-hw, -hl, z_fl - 0.22, hw, hl, z_fl), piece="chapel deck")
    # Weatherboard timber chapel walls & gable triangles
    m.add(sw.TIMBER_LIGHT, *g.box(-hw, -hl, z_fl, hw, hl, z_eave), piece="weatherboard walls")
    pitch = 42.0
    rise = (hw + 0.45) * math.tan(math.radians(pitch))
    gab_p = Polygon([(-hw, z_eave), (hw, z_eave), (0.0, z_eave + hw * math.tan(math.radians(pitch)))])
    g.add_poly_y(m, sw.TIMBER_LIGHT, gab_p, -hl, -hl + 0.18, piece="gable ends")
    g.add_poly_y(m, sw.TIMBER_LIGHT, gab_p, hl - 0.18, hl, piece="gable ends")
    # Side pointed lancet windows with white arch trim, timber pilasters & dark shutters in every bay
    bay_l = L / bays
    for i in range(bays + 1):
        py = -hl + i * bay_l
        for sx in (-1.0, 1.0):
            m.add(sw.BELIAN, *g.box(sx * hw - 0.08, py - 0.09, z_fl, sx * hw + 0.08, py + 0.09, z_eave),
                  piece="window shutters")
    for i in range(bays):
        wy = -hl + (i + 0.5) * bay_l
        for sx in (-1.0, 1.0):
            wx = sx * hw
            win = affinity.translate(g.arch_poly(min(0.88, bay_l * 0.44), 1.90, kind="pointed", n=12), wy, z_fl + 0.95)
            g.add_poly_x(m, ds.STAINED_GLASS, win, wx - 0.045, wx + 0.045, piece="lancet windows")
            g.add_poly_x(m, sw.LIME_WHITE, _clean(win.buffer(0.08, join_style=2).difference(win)),
                         wx - 0.065, wx + 0.065, piece="bargeboards")
            m.add(sw.BELIAN, *g.box(wx - 0.07, wy - 0.58, z_fl + 0.92, wx + 0.07, wy - 0.38, z_fl + 2.58),
                  piece="window shutters")
            m.add(sw.BELIAN, *g.box(wx - 0.07, wy + 0.38, z_fl + 0.92, wx + 0.07, wy + 0.58, z_fl + 2.58),
                  piece="window shutters")
    # Front circular gable rose oculus & covered gabled entrance porch + landing + steps at -y
    g.add_poly_y(m, AMBER_GLASS, ds.circle(0.0, z_eave + hw * 0.38, min(0.75, hw * 0.22), 18),
                 -hl - 0.05, -hl + 0.05, piece="gable oculus")
    g.add_poly_y(m, sw.LIME_WHITE, ds.circle(0.0, z_eave + hw * 0.38, min(0.85, hw * 0.25), 18).difference(
        ds.circle(0.0, z_eave + hw * 0.38, min(0.70, hw * 0.20), 18)), -hl - 0.07, -hl + 0.04, piece="bargeboards")
    pw = min(3.2, w * 0.44)
    m.add(sw.BELIAN, *g.box(-pw * 0.5, -hl - 1.65, z_fl - 0.18, pw * 0.5, -hl, z_fl), piece="entry landing")
    for sx in (-1.0, 1.0):
        px = sx * pw * 0.46
        m.add(sw.BELIAN, *g.box(px - 0.09, -hl - 1.58, 0.0, px + 0.09, -hl - 1.40, z_eave - 0.35),
              piece="porch posts")
        g.add_balustrade(m, ds.WOOD, (px, -hl - 1.45, z_fl), (px, -hl - 0.05, z_fl), h=0.88, spacing=0.22,
                         rail_col=sw.BELIAN, post_r=0.04, piece="porch rails")
    # pitched gable roof canopy over front entrance porch
    g.add_gable_roof(m, sw.BELIAN, 0.0, -hl - 0.82, z_eave - 0.35, pw + 0.25, 1.75, 38.0, thick=0.10, overhang=0.28,
                     ridge_along_x=False, piece="sirap roof")
    g.add_stairs(m, ds.WOOD, -pw * 0.42, pw * 0.42, -hl - 1.65 - max(1.0, st * 1.1), -hl - 1.65, 0.0, z_fl,
                 max(3, int(round(st / 0.22))), piece="entry stair")
    g.add_poly_y(m, sw.BELIAN, affinity.translate(g.arch_poly(1.62, 2.45, kind="pointed", n=14), 0.0, z_fl),
                 -hl - 0.06, -hl + 0.05, piece="chapel door")
    # Steep sirap-shingled gable roof with overhanging eaves, white bargeboards & ridge cap
    top_z = g.add_gable_roof(m, sw.BELIAN, 0.0, 0.0, z_eave, w, L, pitch, thick=0.14, overhang=0.45,
                             ridge_along_x=False, piece="sirap roof")
    span = hw + 0.45
    for sy in (-hl - 0.48, hl + 0.42):
        bb = Polygon([(-span, z_eave - 0.22), (0.0, z_eave + rise - 0.16), (span, z_eave - 0.22),
                      (span, z_eave + 0.06), (0.0, z_eave + rise + 0.12), (-span, z_eave + 0.06)])
        g.add_poly_y(m, sw.LIME_WHITE, _clean(bb), sy, sy + 0.06, piece="bargeboards")
    # Open four-post ridge bellcote turret with hanging bronze bell & gilded cross
    by_t = -hl + 1.8
    m.add(ds.WOOD_DARK, *g.box(-0.52, by_t - 0.52, top_z - 0.35, 0.52, by_t + 0.52, top_z + 0.32),
          piece="bell turret")
    for sx in (-0.42, 0.42):
        for sy in (-0.42, 0.42):
            m.add(ds.WOOD_DARK, *g.box(sx - 0.06, by_t + sy - 0.06, top_z + 0.32,
                                       sx + 0.06, by_t + sy + 0.06, top_z + 1.55), piece="bell turret")
    m.add(BRONZE, *g.lathe([(0, 0), (0.28, 0), (0.20, 0.22), (0.16, 0.42), (0, 0.48)],
                           n=14, cx=0.0, cy=by_t, cz=top_z + 0.52), piece="turret bell")
    m.add(sw.BELIAN, *g.prism_n(0.0, by_t, top_z + 1.52, top_z + 2.85, 0.85, 0.04, n=4, phase=math.pi / 4.0),
          piece="turret spire")
    cr = _clean(affinity.translate(g.cross_poly(0.90, 0.085, style="latin"), 0.0, top_z + 2.80))
    g.add_poly_y(m, sw.GOLD, cr, by_t - 0.04, by_t + 0.04, piece="chapel cross")


# =========================================================================== #52: Timber bell turret on roof ridge (ground, on_ridge)
def _ch_bell_turret(m: ds._Mesh, v):
    w, h, pitch = v["width"], v["height"], v["pitch"]
    hw = w * 0.5
    ang = math.radians(pitch)
    saddle_h = min(h * 0.22, hw * math.tan(ang) * 0.65)
    cage_h = h * 0.44
    spire_h = h - saddle_h - cage_h
    z_base = saddle_h
    z_eave = z_base + cage_h
    # Roof-ridge straddling saddle skirt base (min_z >= 0)
    sad = Polygon([(-hw, 0.0), (0.0, saddle_h * 0.42), (hw, 0.0),
                   (hw, z_base + 0.14), (-hw, z_base + 0.14)])
    g.add_poly_y(m, sw.BELIAN, _clean(sad), -hw, hw, piece="ridge saddle")
    # Four corner belian posts + diagonal knee braces + lower louvred skirt
    pr = max(0.055, w * 0.06)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px, py = sx * (hw - pr), sy * (hw - pr)
            m.add(sw.BELIAN, *g.box(px - pr, py - pr, z_base, px + pr, py + pr, z_eave), piece="turret posts")
            m.add(ds.WOOD_DARK, *g.cyl((px, py, z_eave - cage_h * 0.32),
                                       (px - sx * w * 0.24, py, z_eave - 0.04), pr * 0.65, n=6), piece="braces")
    # Louvred lower skirt rails around belfry base
    skirt_z1 = z_base + cage_h * 0.34
    for sy in (-hw + 0.03, hw - 0.03):
        m.add(ds.WOOD, *g.box(-hw + pr, sy - 0.03, z_base + 0.08, hw - pr, sy + 0.03, skirt_z1), piece="louvre skirt")
    for sx in (-hw + 0.03, hw - 0.03):
        m.add(ds.WOOD, *g.box(sx - 0.03, -hw + pr, z_base + 0.08, sx + 0.03, hw - pr, skirt_z1), piece="louvre skirt")
    # Hanging bronze bell & timber yoke inside open belfry cage
    br = min(hw * 0.56, cage_h * 0.28)
    bh = br * 1.35
    bz = z_base + cage_h * 0.38
    bell_prof = [
        (0.0, bz + bh * 0.12), (br, bz), (br * 0.84, bz + bh * 0.22),
        (br * 0.58, bz + bh * 0.65), (br * 0.46, bz + bh * 0.88), (br * 0.20, bz + bh), (0.0, bz + bh),
    ]
    m.add(BRONZE, *g.lathe(bell_prof, n=18), piece="turret bell")
    m.add(sw.BELIAN, *g.box(-hw + pr, -0.06, bz + bh, hw - pr, 0.06, bz + bh + 0.10), piece="bell yoke")
    # Overhanging eaves cornice, pyramidal shingled spirelet & crowning cross
    m.add(sw.LIME_WHITE, *g.box(-hw - 0.12, -hw - 0.12, z_eave - 0.08, hw + 0.12, hw + 0.12, z_eave + 0.04),
          piece="eaves trim")
    m.add(ds.WOOD_DARK, *g.prism_n(0.0, 0.0, z_eave + 0.04, h - 0.35, (hw + 0.20) * math.sqrt(2), 0.03,
                                   n=4, phase=math.pi / 4.0), piece="turret spire")
    cr_h = max(0.32, spire_h * 0.42)
    cr = _clean(affinity.translate(g.cross_poly(cr_h, max(0.035, cr_h * 0.15), style="latin"), 0.0, h - 0.40))
    g.add_poly_y(m, sw.GOLD, cr, -0.025, 0.025, piece="spire cross")


# =========================================================================== catalogue & registration
DESIGNS = (
    ds.Design("ch_wall_buttress", KIND, "Stepped wall buttress", "facade",
              "Multi-stage stone wall buttress stepping back with sloped granite weathering caps and finial.",
              (_P("width", "Width", 0.9, 0.4, 1.5), _P("height", "Height", 7.0, 3.0, 16.0, step=0.5),
               _P("reach", "Projection", 1.1, 0.4, 1.8),
               _P("stages", "Stages", 3, 1, 4, step=1, unit="", decimals=0))),
    ds.Design("ch_gothic_double_door", KIND, "Gothic double door", "wall",
              "Pointed-arch belian church double door with stone surround, iron strap hinges, ring pulls and tympanum.",
              (_P("width", "Width", 2.6, 1.6, 4.5), _P("height", "Height", 4.0, 2.6, 6.5),
               _P("depth", "Wall depth", 0.4, 0.15, 0.8, step=0.05))),
    ds.Design("ch_hood_mould", KIND, "Hood mould", "facade",
              "Projecting stone pointed-arch hood mould with drip lip, horizontal returns, label stops and apex finial.",
              (_P("width", "Arch width", 2.4, 0.8, 6.0), _P("rise", "Arch rise", 1.3, 0.5, 3.5),
               _P("proj", "Projection", 0.18, 0.06, 0.32, step=0.02))),
    ds.Design("ch_barrel_vault", KIND, "Ribbed barrel vault", "ground",
              "Painted church barrel-vaulted ceiling with transverse belian arch ribs, gilded corbels and battens.",
              (_P("span", "Span", 9.0, 5.0, 18.0, step=0.5), _P("length", "Length", 14.0, 6.0, 36.0, step=1.0),
               _P("rise", "Vault rise", 3.2, 1.5, 7.0),
               _P("ribs", "Arch ribs", 5, 2, 12, step=1, unit="", decimals=0))),
    ds.Design("ch_calvary_shrine", KIND, "Calvary shrine", "ground",
              "Tall belian Calvary cross on stepped granite base under a four-post open shingled gable shelter.",
              (_P("width", "Shelter width", 3.2, 2.0, 5.0), _P("height", "Height", 4.2, 2.5, 6.5),
               _P("steps", "Base steps", 3, 1, 5, step=1, unit="", decimals=0))),
    ds.Design("ch_calvary_steps", KIND, "Calvary steps", "ground",
              "Ceremonial church hill approach in stepped granite flights with landings, cheek walls and piers.",
              (_P("width", "Stair width", 6.0, 3.0, 14.0, step=0.5),
               _P("flights", "Flights", 3, 1, 5, step=1, unit="", decimals=0),
               _P("steps", "Steps per flight", 5, 3, 10, step=1, unit="", decimals=0),
               _P("landing", "Landing depth", 1.8, 1.0, 3.5))),
    ds.Design("ch_rood_beam", KIND, "Rood beam", "ground",
              "Carved chancel rood beam on braced belian uprights carrying a gilded central cross and pedestals.",
              (_P("span", "Span", 5.5, 4.0, 15.0, step=0.5), _P("height", "Beam height", 3.8, 2.5, 10.0, step=0.5),
               _P("cross_h", "Cross height", 2.2, 1.5, 4.5))),
    ds.Design("ch_fluted_porch", KIND, "Fluted entrance porch", "wall",
              "Projecting church entrance narthex with vertically fluted side walls, iron grilles, canopy and cross.",
              (_P("width", "Width", 4.8, 3.0, 8.0, step=0.2), _P("height", "Height", 4.6, 3.2, 7.5, step=0.2),
               _P("depth", "Wall recess", 0.45, 0.2, 1.0, step=0.05), _P("proj", "Projection", 2.8, 1.5, 6.0),
               _P("flutes", "Wall flutes", 8, 4, 14, step=1, unit="", decimals=0))),
    ds.Design("ch_bell_tower", KIND, "Square bell tower", "ground",
              "Multi-stage square stone church bell tower with corner buttresses, louvred belfry, pinnacles and spire.",
              (_P("width", "Tower width", 5.0, 3.0, 9.0, step=0.5), _P("height", "Total height", 16.0, 10.0, 36.0, step=1.0),
               _P("stages", "Stages", 4, 2, 6, step=1, unit="", decimals=0),
               _P("openings", "Belfry openings", 2, 1, 3, step=1, unit="", decimals=0))),
    ds.Design("ch_rock_grotto", KIND, "Rock grotto", "ground",
              "Artificial rock-work shrine mound of irregular stacked boulders with high arched statue niche and altar.",
              (_P("width", "Width", 4.2, 2.0, 9.0), _P("height", "Height", 4.0, 2.0, 7.0),
               _P("depth", "Depth", 2.4, 1.4, 4.5))),
    ds.Design("ch_christian_grave", KIND, "Christian grave plot", "ground",
              "Raised granite kerb grave plot with gravel infill, inscribed headstone, brass vase and cross.",
              (_P("width", "Width", 1.1, 0.9, 1.4, step=0.05), _P("length", "Length", 2.2, 1.8, 2.6, step=0.1),
               _P("kerb_h", "Kerb height", 0.32, 0.2, 0.6, step=0.05),
               _P("stone_h", "Headstone height", 1.1, 0.6, 1.5, step=0.05))),
    ds.Design("ch_sirap_roof", KIND, "Sirap shingle roof", "ground",
              "Belian timber gable roof clad in overlapping stepped courses of weathered split sirap ironwood shingles.",
              (_P("length", "Length", 8.0, 3.0, 18.0, step=0.5), _P("width", "Span width", 6.0, 3.0, 12.0, step=0.5),
               _P("pitch", "Roof pitch", 42, 25, 60, step=1, unit="°", decimals=0))),
    ds.Design("ch_zinc_roof", KIND, "Zinc roof skin", "ground",
              "Ribbed corrugated galvanized zinc metal church roof skin on timber purlins with ridge flashing and gutters.",
              (_P("length", "Length", 8.0, 3.0, 18.0, step=0.5), _P("width", "Span width", 6.0, 3.0, 12.0, step=0.5),
               _P("pitch", "Roof pitch", 28, 12, 50, step=1, unit="°", decimals=0))),
    ds.Design("ch_twin_tower_front", KIND, "Twin-tower church front", "ground",
              "Full Gothic cathedral west facade with twin spired belfry towers flanking a gabled portal and rose window.",
              (_P("width", "Facade width", 22.0, 14.0, 40.0, step=1.0),
               _P("tower_h", "Tower height", 26.0, 16.0, 48.0, step=1.0),
               _P("nave_h", "Nave height", 13.0, 8.0, 22.0, step=0.5))),
    ds.Design("ch_roof_trusses", KIND, "Timber roof trusses", "ground",
              "Row of exposed Gothic king-post and arched-brace belian roof trusses with purlins and boarded ceiling.",
              (_P("span", "Span", 9.0, 5.0, 16.0, step=0.5), _P("length", "Length", 12.0, 4.0, 30.0, step=1.0),
               _P("trusses", "Trusses", 4, 2, 10, step=1, unit="", decimals=0),
               _P("pitch", "Roof pitch", 40, 25, 60, step=1, unit="°", decimals=0))),
    ds.Design("ch_bargeboard", KIND, "Fretwork bargeboard", "facade",
              "Pierced gable timber bargeboards with scalloped drop fretwork pendants, verge trim and turned apex finial.",
              (_P("width", "Gable span", 4.5, 2.0, 14.0, step=0.5),
               _P("pitch", "Roof pitch", 40, 25, 60, step=1, unit="°", decimals=0),
               _P("board_d", "Board depth", 0.32, 0.15, 0.6, step=0.02))),
    ds.Design("ch_timber_porch", KIND, "Timber church porch", "wall",
              "Belian timber gabled entrance porch with braced posts, side rails, shingled roof, bargeboards and cross.",
              (_P("width", "Width", 3.2, 2.0, 5.0), _P("height", "Door height", 3.4, 2.4, 5.0),
               _P("depth", "Wall recess", 0.35, 0.15, 0.8, step=0.05), _P("proj", "Projection", 2.2, 1.4, 4.0),
               _P("pitch", "Roof pitch", 45, 30, 60, step=1, unit="°", decimals=0))),
    ds.Design("ch_mission_chapel", KIND, "Timber mission chapel", "ground",
              "Raised Sarawak timber mission chapel on belian stilts with lancet windows, sirap roof and bell turret.",
              (_P("width", "Width", 8.0, 6.0, 14.0, step=0.5), _P("length", "Length", 16.0, 10.0, 30.0, step=1.0),
               _P("stilts", "Stilt height", 1.4, 0.5, 3.0),
               _P("bays", "Window bays", 5, 3, 9, step=1, unit="", decimals=0))),
    ds.Design("ch_bell_turret", KIND, "Ridge bell turret", "ground",
              "Open timber roof-ridge bell turret with saddle skirt, louvred base, suspended bronze bell and spire.",
              (_P("width", "Turret width", 1.3, 0.8, 2.5), _P("height", "Height", 2.6, 1.2, 4.0),
               _P("pitch", "Roof pitch", 40, 20, 60, step=1, unit="°", decimals=0))),
)

BUILDERS = {
    "ch_wall_buttress": _ch_wall_buttress,
    "ch_gothic_double_door": _ch_gothic_double_door,
    "ch_hood_mould": _ch_hood_mould,
    "ch_barrel_vault": _ch_barrel_vault,
    "ch_calvary_shrine": _ch_calvary_shrine,
    "ch_calvary_steps": _ch_calvary_steps,
    "ch_rood_beam": _ch_rood_beam,
    "ch_fluted_porch": _ch_fluted_porch,
    "ch_bell_tower": _ch_bell_tower,
    "ch_rock_grotto": _ch_rock_grotto,
    "ch_christian_grave": _ch_christian_grave,
    "ch_sirap_roof": _ch_sirap_roof,
    "ch_zinc_roof": _ch_zinc_roof,
    "ch_twin_tower_front": _ch_twin_tower_front,
    "ch_roof_trusses": _ch_roof_trusses,
    "ch_bargeboard": _ch_bargeboard,
    "ch_timber_porch": _ch_timber_porch,
    "ch_mission_chapel": _ch_mission_chapel,
    "ch_bell_turret": _ch_bell_turret,
}

sw.register(
    DESIGNS,
    BUILDERS,
    outlines={"ch_gothic_double_door": _pointed_outline},
    doorlike=("ch_gothic_double_door", "ch_fluted_porch", "ch_timber_porch"),
    on_ridge=("ch_bell_turret",),
)
