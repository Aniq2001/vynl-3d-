"""Mosque & Malay pieces, part 1 (items 1-20 of the Mosque & Malay catalogue): belian broken-pitch hip roof,
octagonal bandstand, woven bamboo kelarai panel, bronze swivel cannon (lantaka), ogee arch opening, domed entrance
porch, corner turret minaret, arched window with star grille, honeycomb muqarnas cornice, windowed dome drum,
stepped mimbar pulpit, minaret corbel gallery, muqarnas entrance portal, square-to-dome pendentive bay, pierced metal
lantern, turned-wood mashrabiya screen, merlon parapet, square-Kufic frieze, star-pattern interlace tile panel and
mihrab niche."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon, box as sbox
from shapely.ops import unary_union

from . import design_sarawak as sw
from . import design_sw_geo as g
from . import designs as ds

_P = ds.Param
KIND = "Mosque & Malay"

BRONZE = (138, 108, 62)
GLASS_TEAL = (108, 168, 174)
GLASS_AMBER = (224, 178, 86)
LEAD_GREY = (118, 124, 130)
MARBLE = (232, 228, 218)
TILE_BLUE = (44, 96, 136)

WORDS = {
    BRONZE: "bronze",
    GLASS_TEAL: "teal glass",
    GLASS_AMBER: "amber glass",
    LEAD_GREY: "lead grey",
    MARBLE: "marble",
    TILE_BLUE: "blue tile",
}


def _star8_poly(cx: float, cz: float, r_out: float, r_in: float) -> Polygon:
    pts = []
    for k in range(16):
        ang = k * math.pi / 8.0
        r = r_out if k % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cz + r * math.sin(ang)))
    return Polygon(pts)


def _arch_ring_poly(w: float, h: float, thick: float, kind: str, **kw) -> Polygon:
    outer = g.arch_poly(w + 2.0 * thick, h + thick, kind=kind, **kw)
    inner = g.arch_poly(w, h, kind=kind, **kw)
    return outer.difference(inner)


# --------------------------------------------------------------------------- 1. Belian shingle hip roof (broken pitch)
def _build_belian_hip_roof(m: ds._Mesh, v: dict):
    w, d = float(v["width"]), float(v["depth"])
    upper_deg, lower_deg = float(v["upper_pitch"]), float(v["lower_pitch"])
    overhang = float(v["overhang"])

    # Lower flat skirt eaves & upper steeper hip roof
    skirt_w = w + 2.0 * overhang
    skirt_d = d + 2.0 * overhang
    skirt_h = overhang * math.tan(math.radians(lower_deg))
    upper_span = min(w, d) / 2.0
    upper_h = max(0.5, upper_span * math.tan(math.radians(upper_deg)))

    # Wall plate & fascia frame underneath
    t_beam = 0.16
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, -d / 2, 0.0, w / 2, -d / 2 + t_beam, 0.22), piece="wall plate")
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, d / 2 - t_beam, 0.0, w / 2, d / 2, 0.22), piece="wall plate")
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2, -d / 2 + t_beam, 0.0, -w / 2 + t_beam, d / 2 - t_beam, 0.22), piece="wall plate")
    m.add(sw.TIMBER_LIGHT, *g.box(w / 2 - t_beam, -d / 2 + t_beam, 0.0, w / 2, d / 2 - t_beam, 0.22), piece="wall plate")

    # Exposed eaves rafters along front & back
    n_raf = max(4, min(14, int(round(skirt_w / 0.9))))
    for i in range(n_raf):
        rx = -w / 2 + w * i / max(1, n_raf - 1)
        m.add(sw.TIMBER_LIGHT, *g.cyl((rx, -d / 2, 0.18 + skirt_h * 0.7), (rx, -skirt_d / 2, 0.12), 0.045, n=6),
              piece="rafters")
        m.add(sw.TIMBER_LIGHT, *g.cyl((rx, d / 2, 0.18 + skirt_h * 0.7), (rx, skirt_d / 2, 0.12), 0.045, n=6),
              piece="rafters")

    # Lower skirt frustum (hip skirt from outer eaves up to wall-line)
    z_eave = 0.14
    z_break = z_eave + max(0.18, skirt_h)
    r_bot = np.array([
        [-skirt_w / 2, -skirt_d / 2, z_eave], [skirt_w / 2, -skirt_d / 2, z_eave],
        [skirt_w / 2, skirt_d / 2, z_eave], [-skirt_w / 2, skirt_d / 2, z_eave],
    ])
    r_top = np.array([
        [-w / 2, -d / 2, z_break], [w / 2, -d / 2, z_break],
        [w / 2, d / 2, z_break], [-w / 2, d / 2, z_break],
    ])
    m.add(sw.BELIAN, *g.loft([r_bot, r_top], closed=False), piece="lower skirt")

    # Upper steep hip roof in belian shingles
    z_top = g.add_hip_roof(m, sw.BELIAN, 0.0, 0.0, z_break - 0.04, w + 0.16, d + 0.16, upper_h, piece="upper hip")

    # Shingle shadow courses along the lower skirt and upper hip
    for frac in (0.35, 0.70):
        cw = skirt_w * (1.0 - frac) + w * frac + 0.04
        cd = skirt_d * (1.0 - frac) + d * frac + 0.04
        cz = z_eave + (z_break - z_eave) * frac
        m.add(sw.BARK, *g.box(-cw / 2, -cd / 2, cz, cw / 2, -cd / 2 + 0.05, cz + 0.04), piece="shingle courses")
        m.add(sw.BARK, *g.box(-cw / 2, cd / 2 - 0.05, cz, cw / 2, cd / 2, cz + 0.04), piece="shingle courses")

    # Timber fascia board around lower perimeter
    fh = 0.14
    m.add(sw.TIMBER_LIGHT, *g.box(-skirt_w / 2, -skirt_d / 2 - 0.04, z_eave - fh, skirt_w / 2, -skirt_d / 2 + 0.02, z_eave + 0.02),
          piece="fascia")
    m.add(sw.TIMBER_LIGHT, *g.box(-skirt_w / 2, skirt_d / 2 - 0.02, z_eave - fh, skirt_w / 2, skirt_d / 2 + 0.04, z_eave + 0.02),
          piece="fascia")
    m.add(sw.TIMBER_LIGHT, *g.box(-skirt_w / 2 - 0.04, -skirt_d / 2, z_eave - fh, -skirt_w / 2 + 0.02, skirt_d / 2, z_eave + 0.02),
          piece="fascia")
    m.add(sw.TIMBER_LIGHT, *g.box(skirt_w / 2 - 0.02, -skirt_d / 2, z_eave - fh, skirt_w / 2 + 0.04, skirt_d / 2, z_eave + 0.02),
          piece="fascia")

    # Ridge cap & carved finials at ridge ends
    if w >= d:
        rx = max(0.08, (w - d) / 2.0)
        m.add(sw.COPPER, *g.cyl((-rx, 0.0, z_top), (rx, 0.0, z_top), 0.09, n=8), piece="ridge cap")
        for sx in (-rx, rx):
            m.add(sw.GOLD, *g.cyl((sx, 0.0, z_top), (sx, 0.0, z_top + 0.45), 0.07, 0.02, n=8), piece="ridge finials")
    else:
        ry = max(0.08, (d - w) / 2.0)
        m.add(sw.COPPER, *g.cyl((0.0, -ry, z_top), (0.0, ry, z_top), 0.09, n=8), piece="ridge cap")
        for sy in (-ry, ry):
            m.add(sw.GOLD, *g.cyl((0.0, sy, z_top), (0.0, sy, z_top + 0.45), 0.07, 0.02, n=8), piece="ridge finials")


# --------------------------------------------------------------------------- 2. Octagonal bandstand
def _build_bandstand(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    plinth_h = float(v["base_height"])
    col_h = float(v["column_height"])
    roof_h = float(v["roof_height"])
    sides = int(round(v["sides"]))
    phase = math.pi / sides

    # Stepped polygonal plinth
    m.add(sw.GRANITE, *g.prism_n(0, 0, 0.0, plinth_h * 0.85, rad + 0.16, rad + 0.10, n=sides, phase=phase), piece="plinth")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, plinth_h * 0.85, plinth_h, rad + 0.22, rad + 0.22, n=sides, phase=phase), piece="deck rim")

    # Front entrance steps
    sw_w = min(rad * 0.72, 1.8)
    n_steps = max(2, int(round(plinth_h / 0.18)))
    g.add_stairs(m, sw.GRANITE, -sw_w / 2, sw_w / 2, -rad - 0.15 - n_steps * 0.28, -rad - 0.15, 0.0, plinth_h, n_steps, piece="steps")

    # Columns, capitals, brackets & cast-iron balustrades (leave front bay open for steps)
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False) + phase
    col_r = rad - 0.14
    pts = [(col_r * math.cos(a), col_r * math.sin(a)) for a in ang]
    # Find front-most bay (smallest average y)
    bay_y = [0.5 * (pts[i][1] + pts[(i + 1) % sides][1]) for i in range(sides)]
    open_bay = int(np.argmin(bay_y))

    for i, (px, py) in enumerate(pts):
        m.add(sw.CAST_IRON, *g.prism_n(px, py, plinth_h, plinth_h + 0.24, 0.12, 0.09, n=8), piece="column bases")
        m.add(sw.CAST_IRON, *g.cyl((px, py, plinth_h + 0.24), (px, py, plinth_h + col_h - 0.18), 0.07, 0.06, n=10), piece="columns")
        m.add(sw.GOLD, *g.prism_n(px, py, plinth_h + col_h - 0.18, plinth_h + col_h, 0.07, 0.14, n=8), piece="capitals")
        # Perimeter frieze beam & balustrade
        nx, ny = pts[(i + 1) % sides]
        m.add(sw.LIME_WHITE, *g.cyl((px, py, plinth_h + col_h), (nx, ny, plinth_h + col_h), 0.11, n=8), piece="ring beam")
        if i != open_bay:
            g.add_balustrade(m, sw.CAST_IRON, (px, py, plinth_h), (nx, ny, plinth_h), h=0.92, spacing=0.24,
                             rail_col=sw.CAST_IRON, post_r=0.035, piece="balustrade")
            # Corner brackets under beam
            mx, my = 0.5 * (px + nx), 0.5 * (py + ny)
            m.add(sw.GOLD, *g.cyl((px, py, plinth_h + col_h - 0.45), (0.65 * px + 0.35 * mx, 0.65 * py + 0.35 * my, plinth_h + col_h), 0.035, n=6),
                  piece="brackets")
            m.add(sw.GOLD, *g.cyl((nx, ny, plinth_h + col_h - 0.45), (0.65 * nx + 0.35 * mx, 0.65 * ny + 0.35 * my, plinth_h + col_h), 0.035, n=6),
                  piece="brackets")

    # Eave cornice ring & bell/ogee copper roof
    z_eave = plinth_h + col_h + 0.05
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_eave - 0.12, z_eave + 0.08, rad + 0.35, rad + 0.45, n=sides, phase=phase), piece="eave cornice")
    g.add_dome(m, sw.COPPER, rad + 0.38, roof_h, z0=z_eave + 0.06, kind="bell", n=sides, ribs=sides, rib_col=sw.GOLD, piece="bell roof")

    # Lantern cupola & finial on top
    z_lan = z_eave + roof_h * 0.88
    lan_r = max(0.32, rad * 0.22)
    lan_h = max(0.45, roof_h * 0.32)
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_lan, z_lan + lan_h, lan_r, lan_r, n=sides, phase=phase), piece="lantern")
    g.add_dome(m, sw.GOLD, lan_r * 1.15, lan_h * 0.85, z0=z_lan + lan_h, kind="onion", n=14, piece="lantern dome")
    g.add_crescent_finial(m, sw.GOLD, 0.0, 0.0, z_lan + lan_h * 1.78, max(0.55, roof_h * 0.30), star=True, balls=2, piece="finial")


# --------------------------------------------------------------------------- 3. Woven bamboo wall panel (kelarai)
def _build_kelarai_panel(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    strips = int(round(v["strips"]))
    thick = 0.07
    fr = min(0.08, w * 0.10, h * 0.10)

    # Outer belian frame (y in [-thick, 0])
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, fr), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, h - fr, w / 2, 0.0, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, fr, -w / 2 + fr, 0.0, h - fr), piece="frame")
    m.add(sw.BELIAN, *g.box(w / 2 - fr, -thick, fr, w / 2, 0.0, h - fr), piece="frame")

    # Thin solid dark backing recessed behind weave
    m.add(sw.BARK, *g.box(-w / 2 + fr, -0.022, fr, w / 2 - fr, 0.0, h - fr), piece="backing")

    # Woven bamboo & rattan checkerboard/diamond strips (y in [-0.052, -0.020])
    iw, ih = w - 2 * fr, h - 2 * fr
    nx = max(3, strips)
    nz = max(3, int(round(strips * ih / max(iw, 0.2))))
    nz = min(14, max(3, nz))
    dx, dz = iw / nx, ih / nz
    for i in range(nx):
        for j in range(nz):
            x0, x1 = -w / 2 + fr + i * dx, -w / 2 + fr + (i + 1) * dx
            z0, z1 = fr + j * dz, fr + (j + 1) * dz
            xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
            if (i + j) % 2 == 0:
                m.add(sw.BAMBOO, *g.box(x0 + 0.004, -0.048, z0 + 0.004, x1 - 0.004, -0.022, z1 - 0.004), piece="bamboo weave")
            else:
                m.add(sw.RATTAN, *g.box(x0 + 0.004, -0.040, z0 + 0.004, x1 - 0.004, -0.022, z1 - 0.004), piece="rattan weave")
            # Raised kelarai diamond boss on alternating cells
            if (i + j) % 3 == 0:
                dia = Polygon([(xm, z0 + dz * 0.18), (x1 - dx * 0.18, zm), (xm, z1 - dz * 0.18), (x0 + dx * 0.18, zm)])
                g.add_poly_y(m, sw.TIMBER_LIGHT, dia, -0.060, -0.044, piece="kelarai bosses")


# --------------------------------------------------------------------------- 4. Heirloom bronze swivel cannon (lantaka)
def _build_lantaka_cannon(m: ds._Mesh, v: dict):
    length = float(v["length"])
    bore = float(v["bore"])
    stand_h = float(v["stand_height"])

    # Carved timber display pedestal / gunpost
    base_r = max(0.24, length * 0.22)
    m.add(sw.BELIAN, *g.prism_n(0, 0, 0.0, 0.12, base_r, base_r * 0.88, n=8), piece="pedestal base")
    m.add(sw.BELIAN, *g.prism_n(0, 0, 0.12, stand_h * 0.72, base_r * 0.42, base_r * 0.34, n=8), piece="pedestal post")
    m.add(sw.TIMBER_LIGHT, *g.prism_n(0, 0, stand_h * 0.72, stand_h * 0.82, base_r * 0.52, base_r * 0.48, n=8), piece="pedestal cap")

    # Bronze swivel pintle & U-yoke
    z_axis = stand_h + bore * 1.1
    m.add(BRONZE, *g.cyl((0, 0, stand_h * 0.82), (0, 0, z_axis - bore * 0.9), bore * 0.55, bore * 0.45, n=10), piece="swivel pintle")
    ym = bore * 1.25
    m.add(BRONZE, *g.box(-ym, -bore * 0.35, z_axis - bore * 1.05, ym, bore * 0.35, z_axis - bore * 0.75), piece="swivel yoke")
    for sx in (-ym + bore * 0.22, ym - bore * 0.22):
        m.add(BRONZE, *g.cyl((sx, 0, z_axis - bore * 0.85), (sx, 0, z_axis + bore * 0.2), bore * 0.26, bore * 0.22, n=8), piece="swivel yoke")

    # Turned bronze lantaka barrel along y (pointing toward -y, breech at +y)
    # Lathe around z then rotate onto -y
    r_breech = bore * 1.15
    r_waist = bore * 0.72
    r_muzzle = bore * 1.28
    prof = [
        (0.0, -0.14 * length),
        (r_breech * 0.38, -0.11 * length),
        (r_breech * 0.42, -0.04 * length),
        (r_breech * 1.05, 0.0),
        (r_breech, 0.24 * length),
        (r_breech * 1.14, 0.26 * length),
        (r_breech * 0.92, 0.29 * length),
        (r_waist, 0.56 * length),
        (r_waist * 1.16, 0.58 * length),
        (r_waist * 0.95, 0.61 * length),
        (r_waist * 0.88, 0.84 * length),
        (r_muzzle, 0.96 * length),
        (r_muzzle * 0.94, length),
        (bore * 0.50, length),
        (bore * 0.46, 0.86 * length),
        (0.0, 0.86 * length),
    ]
    V, F = sw.lathe(prof, n=18)
    # Rotate +z onto -y (y' = -(z - 0.38*length), z' = y + z_axis)
    V2 = np.column_stack([V[:, 0], -(V[:, 2] - 0.38 * length), V[:, 1] + z_axis])
    m.add(BRONZE, *g.orient_out(V2, F), piece="barrel")

    # Trunnion cross-pin, aiming tiller handle & dragon dorsal relief crest
    m.add(sw.GOLD, *g.cyl((-ym - 0.04, 0, z_axis), (ym + 0.04, 0, z_axis), bore * 0.26, n=10), piece="trunnions")
    m.add(sw.GOLD, *g.cyl((0, 0.46 * length, z_axis), (0, 0.74 * length, z_axis - 0.06), bore * 0.24, bore * 0.30, n=8), piece="tiller handle")
    # Raised floral/dragon bands along top of barrel
    for frac in (0.15, 0.42, 0.72):
        by = -(frac - 0.38) * length
        m.add(sw.GOLD, *g.torus((0, by, z_axis), (0, 1, 0), bore * 0.95, bore * 0.14, n1=16, n2=6), piece="relief bands")


# --------------------------------------------------------------------------- 5. Ogee (onion) arch opening
def _build_ogee_arch(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    fr = min(0.14, w * 0.14, h * 0.08)

    # Recessed soffit lining inside wall opening (y in [0, d])
    lining = _arch_ring_poly(w - 0.08, h - 0.04, 0.045, "ogee")
    g.add_poly_y(m, sw.LIME_WHITE, lining, 0.0, d, piece="arch lining")

    # Proud outer ogee architrave frame on wall face (y in [-0.07, 0.02])
    trim = _arch_ring_poly(w, h, fr, "ogee")
    g.add_poly_y(m, MARBLE, trim, -0.07, 0.02, piece="ogee surround")

    # Moulded inner bead and tip finial
    bead = _arch_ring_poly(w - 0.02, h - 0.01, fr * 0.35, "ogee")
    g.add_poly_y(m, sw.GOLD, bead, -0.09, -0.04, piece="gold trim")

    # Flanking colonnettes at springing
    rise = min(w * 0.625, h * 0.46)
    sp = h - rise
    for sx in (-w / 2 - fr * 0.35, w / 2 + fr * 0.35):
        m.add(sw.GRANITE, *g.prism_n(sx, -0.05, 0.0, 0.18, fr * 0.65, fr * 0.55, n=8), piece="column bases")
        m.add(MARBLE, *g.cyl((sx, -0.05, 0.18), (sx, -0.05, sp - 0.14), fr * 0.40, n=10), piece="colonnettes")
        m.add(sw.GOLD, *g.prism_n(sx, -0.05, sp - 0.14, sp + 0.04, fr * 0.42, fr * 0.68, n=8), piece="capitals")

    # Ogee apex finial
    g.add_crescent_finial(m, sw.GOLD, 0.0, -0.05, h + fr - 0.02, max(0.32, fr * 3.0), star=False, balls=2, piece="tip finial")


# --------------------------------------------------------------------------- 6. Domed entrance porch
def _build_domed_porch(m: ds._Mesh, v: dict):
    w, d, h = float(v["width"]), float(v["depth"]), float(v["height"])
    bays = int(round(v["bays"]))
    domes = int(round(v["domes"]))
    plinth_h = 0.45
    wall_t = min(0.45, w * 0.08, d * 0.12)
    z_eave = h * 0.72

    # Base plinth & front steps
    m.add(sw.GRANITE, *g.box(-w / 2 - 0.18, -d / 2 - 0.18, 0.0, w / 2 + 0.18, d / 2 + 0.18, plinth_h), piece="plinth")
    g.add_stairs(m, sw.GRANITE, -w * 0.36, w * 0.36, -d / 2 - 0.90, -d / 2 - 0.18, 0.0, plinth_h, 3, piece="steps")

    # Front wall with `bays` pointed arches
    front_wall = sbox(-w / 2, plinth_h, w / 2, z_eave)
    bay_w = (w - wall_t * (bays + 1)) / bays
    arch_h = (z_eave - plinth_h) * 0.78
    for i in range(bays):
        cx = -w / 2 + wall_t + bay_w * (i + 0.5) + i * wall_t
        hole = g.arch_poly(max(0.35, bay_w), arch_h, "pointed")
        from shapely import affinity
        front_wall = front_wall.difference(affinity.translate(hole, cx, plinth_h))
    g.add_poly_y(m, sw.LIME_WHITE, front_wall, -d / 2, -d / 2 + wall_t, piece="front arcade")

    # Side walls each with one pointed arch
    side_open = max(0.5, d - 2.2 * wall_t)
    side_wall = sbox(-d / 2 + wall_t, plinth_h, d / 2 - wall_t, z_eave)
    side_hole = g.arch_poly(side_open, arch_h, "pointed")
    from shapely import affinity
    side_wall = side_wall.difference(affinity.translate(side_hole, 0.0, plinth_h))
    g.add_poly_x(m, sw.LIME_WHITE, side_wall, -w / 2, -w / 2 + wall_t, piece="side arches")
    g.add_poly_x(m, sw.LIME_WHITE, side_wall, w / 2 - wall_t, w / 2, piece="side arches")

    # Back corner piers & roof deck slab
    for sx in (-w / 2, w / 2 - wall_t):
        m.add(sw.LIME_WHITE, *g.box(sx, d / 2 - wall_t, plinth_h, sx + wall_t, d / 2, z_eave), piece="rear piers")
    m.add(MARBLE, *g.box(-w / 2 - 0.22, -d / 2 - 0.22, z_eave, w / 2 + 0.22, d / 2 + 0.22, z_eave + 0.26), piece="cornice")

    # Pierced parapet band around roof edge
    ph = 0.52
    m.add(sw.LIME_WHITE, *g.box(-w / 2 - 0.14, -d / 2 - 0.14, z_eave + 0.26, w / 2 + 0.14, -d / 2 + 0.06, z_eave + 0.26 + ph), piece="parapet")
    m.add(sw.LIME_WHITE, *g.box(-w / 2 - 0.14, d / 2 - 0.06, z_eave + 0.26, w / 2 + 0.14, d / 2 + 0.14, z_eave + 0.26 + ph), piece="parapet")
    m.add(sw.LIME_WHITE, *g.box(-w / 2 - 0.14, -d / 2, z_eave + 0.26, -w / 2 + 0.06, d / 2, z_eave + 0.26 + ph), piece="parapet")
    m.add(sw.LIME_WHITE, *g.box(w / 2 - 0.06, -d / 2, z_eave + 0.26, w / 2 + 0.14, d / 2, z_eave + 0.26 + ph), piece="parapet")

    # 1 to 3 domes on low drums
    z_deck = z_eave + 0.26
    dome_h = max(0.9, h - z_deck)
    main_r = min(w * 0.26, d * 0.38)
    m.add(MARBLE, *g.prism_n(0, 0, z_deck, z_deck + 0.45, main_r * 1.02, main_r * 1.02, n=16), piece="dome drums")
    g.add_dome(m, sw.GOLD, main_r, dome_h * 0.85, z0=z_deck + 0.45, kind="onion", n=20, piece="domes")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_deck + 0.45 + dome_h * 0.82, max(0.55, dome_h * 0.35), piece="finials")
    if domes >= 3:
        sr = main_r * 0.56
        ox = w * 0.34
        for sx in (-ox, ox):
            m.add(MARBLE, *g.prism_n(sx, 0, z_deck, z_deck + 0.30, sr * 1.02, sr * 1.02, n=12), piece="dome drums")
            g.add_dome(m, sw.GLAZED_GREEN, sr, dome_h * 0.52, z0=z_deck + 0.30, kind="onion", n=16, piece="side domes")
            g.add_crescent_finial(m, sw.GOLD, sx, 0, z_deck + 0.30 + dome_h * 0.50, max(0.38, dome_h * 0.24), star=False, balls=2, piece="finials")


# --------------------------------------------------------------------------- 7. Corner turret minaret
def _build_corner_minaret(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    stages = int(round(v["stages"]))
    r = w / 2.0

    # Substantial square base plinth (keeps tile readable & anchors turret)
    base_h = min(h * 0.20, max(1.4, w * 1.1))
    m.add(sw.GRANITE, *g.box(-r * 1.25, -r * 1.25, 0.0, r * 1.25, r * 1.25, base_h * 0.35), piece="granite foot")
    m.add(sw.LIME_WHITE, *g.box(-r * 1.12, -r * 1.12, base_h * 0.35, r * 1.12, r * 1.12, base_h), piece="base plinth")
    m.add(MARBLE, *g.prism_n(0, 0, base_h, base_h + 0.35, r * 1.18, r * 1.02, n=8, phase=math.pi / 8), piece="transition")

    # Octagonal shaft divided into stages with moulded rings & bracketed balconies
    z_shaft0 = base_h + 0.35
    z_top = h * 0.78
    stage_h = (z_top - z_shaft0) / max(1, stages)
    cur_r = r * 0.98
    for s in range(stages):
        z0 = z_shaft0 + s * stage_h
        z1 = z0 + stage_h
        next_r = cur_r * 0.93
        m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z0, z1, cur_r, next_r, n=8, phase=math.pi / 8), piece="octagonal shaft")
        # Moulded band + balcony at top of each stage
        br = next_r * 1.48
        m.add(MARBLE, *g.prism_n(0, 0, z1 - 0.36, z1, next_r * 1.05, br, n=8, phase=math.pi / 8), piece="balcony corbels")
        m.add(sw.GOLD, *g.prism_n(0, 0, z1, z1 + 0.12, br * 1.04, br * 1.04, n=8, phase=math.pi / 8), piece="balcony decks")
        # Parapet posts & rails around balcony
        ang = np.linspace(0, 2 * math.pi, 8, endpoint=False) + math.pi / 8
        bpts = [(br * 0.94 * math.cos(a), br * 0.94 * math.sin(a)) for a in ang]
        for i in range(8):
            p0, p1 = bpts[i], bpts[(i + 1) % 8]
            m.add(sw.LIME_WHITE, *g.cyl((*p0, z1 + 0.12), (*p0, z1 + 0.72), 0.05, n=6), piece="balcony posts")
            m.add(sw.GOLD, *g.cyl((*p0, z1 + 0.72), (*p1, z1 + 0.72), 0.045, n=6), piece="balcony rails")
        cur_r = next_r

    # Lantern pavilion at top of shaft
    lan_h = h * 0.10
    ang = np.linspace(0, 2 * math.pi, 8, endpoint=False) + math.pi / 8
    for a in ang:
        m.add(MARBLE, *g.cyl((cur_r * 0.85 * math.cos(a), cur_r * 0.85 * math.sin(a), z_top),
                             (cur_r * 0.85 * math.cos(a), cur_r * 0.85 * math.sin(a), z_top + lan_h), 0.07, n=8),
              piece="lantern posts")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_top + lan_h, z_top + lan_h + 0.18, cur_r * 1.15, cur_r * 1.15, n=8, phase=math.pi / 8),
          piece="lantern cornice")

    # Onion dome & crescent finial
    z_dome = z_top + lan_h + 0.18
    dome_h = max(0.8, h - z_dome)
    g.add_dome(m, sw.GOLD, cur_r * 1.05, dome_h * 0.70, z0=z_dome, kind="onion", n=16, piece="onion dome")
    g.add_crescent_finial(m, sw.GOLD, 0, 0, z_dome + dome_h * 0.68, dome_h * 0.42, star=True, balls=2, piece="finial")


# --------------------------------------------------------------------------- 8. Arched window with star grille
def _build_star_grille_window(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    bars = int(round(v["bars"]))
    fr = min(0.11, w * 0.13, h * 0.08)

    # Outer pointed-arch frame & projecting sill
    trim = _arch_ring_poly(w, h, fr, "pointed")
    g.add_poly_y(m, MARBLE, trim, -0.06, 0.02, piece="arch frame")
    m.add(sw.GRANITE, *g.box(-w / 2 - fr - 0.06, -0.10, -0.05, w / 2 + fr + 0.06, d, 0.02), piece="sill")

    # Recessed lining & tinted glass pane at back
    inner_ring = _arch_ring_poly(w - 0.07, h - 0.04, 0.04, "pointed")
    g.add_poly_y(m, sw.LIME_WHITE, inner_ring, 0.0, d, piece="recess lining")
    glass_poly = g.arch_poly(w - 0.08, h - 0.05, "pointed")
    g.add_poly_y(m, GLASS_TEAL, glass_poly, d - 0.04, d - 0.015, piece="coloured glass")

    # Transom rail separating vertical lower bars from upper star grille
    rise = min(w * 0.575, h * 0.45)
    sp = h - rise
    y_gr = max(0.03, d * 0.42)
    m.add(sw.CAST_IRON, *g.box(-w / 2 + 0.04, y_gr - 0.02, sp - 0.025, w / 2 - 0.04, y_gr + 0.02, sp + 0.025), piece="grille")

    # Lower vertical bars & mid horizontal tie bar
    for i in range(1, max(2, bars) + 1):
        bx = -w / 2 + w * i / (max(2, bars) + 1)
        m.add(sw.CAST_IRON, *g.cyl((bx, y_gr, 0.03), (bx, y_gr, sp), 0.014, n=6), piece="grille")
    m.add(sw.CAST_IRON, *g.cyl((-w / 2 + 0.04, y_gr, sp * 0.5), (w / 2 - 0.04, y_gr, sp * 0.5), 0.012, n=6), piece="grille")

    # 8-point geometric star rosette in arched head
    sr = min(w * 0.28, rise * 0.42)
    sz = sp + rise * 0.46
    star = _star8_poly(0.0, sz, sr, sr * 0.48).difference(_star8_poly(0.0, sz, sr * 0.55, sr * 0.28))
    g.add_poly_y(m, sw.GOLD, star, y_gr - 0.025, y_gr + 0.025, piece="star grille")
    # Radial spokes connecting star to arch head
    for k in range(8):
        ang = k * math.pi / 4.0
        m.add(sw.GOLD, *g.cyl((0.0, y_gr, sz), (sr * 1.45 * math.cos(ang), y_gr, sz + sr * 1.15 * math.sin(ang)), 0.011, n=6),
              piece="star grille")


# --------------------------------------------------------------------------- 9. Honeycomb cornice band (muqarnas)
def _build_muqarnas_cornice(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    proj = float(v["projection"])
    tiers = int(round(v["tiers"]))

    # Back anchor plate & upper capping cornice (all y <= 0)
    cap_h = max(0.08, h * 0.20)
    base_h = max(0.06, h * 0.14)
    m.add(sw.LIME_WHITE, *g.box(-w / 2, -0.06, 0.0, w / 2, 0.0, h), piece="backboard")
    m.add(MARBLE, *g.box(-w / 2, -proj, h - cap_h, w / 2, 0.0, h), piece="top cornice")
    m.add(sw.GOLD, *g.box(-w / 2, -0.10, 0.0, w / 2, 0.0, base_h), piece="base moulding")

    # Stepping rows of muqarnas corbel niches
    mid_h = h - cap_h - base_h
    th = mid_h / max(1, tiers)
    cells_base = max(4, min(18, int(round(w / max(0.22, th * 0.95)))))
    for t in range(tiers):
        z0 = base_h + t * th
        z1 = z0 + th
        y_out = -(0.08 + (proj - 0.08) * (t + 1) / tiers)
        y_in = -(0.06 + (proj - 0.08) * t / tiers)
        # Backing step block
        m.add(sw.LIME_WHITE, *g.box(-w / 2, y_in, z0, w / 2, 0.0, z1), piece="corbel tiers")
        # Faceted prism niches protruding across width (staggered every other tier)
        nc = cells_base
        cw = w / nc
        for i in range(nc):
            cx = -w / 2 + (i + 0.5) * cw
            # Alternating concave-illusion bevelled bracket ribs
            m.add(MARBLE, *g.box(cx - cw * 0.44, y_out, z0 + th * 0.45, cx + cw * 0.44, y_in, z1), piece="muqarnas cells")
            m.add(sw.GOLD, *g.prism_n(cx, 0.5 * (y_out + y_in), z0, z0 + th * 0.52, min(cw * 0.22, abs(y_out - y_in) * 0.48),
                                      min(cw * 0.42, abs(y_out - y_in) * 0.48), n=6), piece="muqarnas stalactites")


# --------------------------------------------------------------------------- 10. Dome drum with arched windows
def _build_dome_drum(m: ds._Mesh, v: dict):
    rad = float(v["diameter"]) / 2.0
    h = float(v["height"])
    windows = int(round(v["windows"]))
    wall_t = max(0.22, min(0.55, rad * 0.14))

    # Moulded plinth ring and top cornice ring
    plinth_h = max(0.24, h * 0.14)
    corn_h = max(0.24, h * 0.16)
    ring_plinth = Point(0, 0).buffer(rad + 0.16, resolution=16).difference(Point(0, 0).buffer(max(0.2, rad - wall_t), resolution=16))
    g.add_poly_z(m, sw.GRANITE, ring_plinth, 0.0, plinth_h, piece="plinth ring")

    ring_wall = Point(0, 0).buffer(rad, resolution=16).difference(Point(0, 0).buffer(max(0.2, rad - wall_t), resolution=16))
    g.add_poly_z(m, sw.LIME_WHITE, ring_wall, plinth_h, h - corn_h, piece="drum wall")

    ring_top = Point(0, 0).buffer(rad + 0.20, resolution=16).difference(Point(0, 0).buffer(max(0.2, rad - wall_t), resolution=16))
    g.add_poly_z(m, MARBLE, ring_top, h - corn_h, h, piece="cornice ring")

    # Pilasters and recessed arched window bays around circumference
    win_h = (h - plinth_h - corn_h) * 0.76
    win_w = min(2.0 * math.pi * rad / max(4, windows) * 0.52, win_h * 0.65)
    z_w0 = plinth_h + (h - plinth_h - corn_h - win_h) * 0.45
    for k in range(windows):
        ang = 2.0 * math.pi * k / windows
        ca, sa = math.cos(ang), math.sin(ang)
        # Recessed window pane & arched frame projected onto drum exterior
        wx, wy = (rad + 0.01) * ca, (rad + 0.01) * sa
        tx, ty = -sa, ca
        m.add(GLASS_TEAL, *g.obox((wx, wy, z_w0 + win_h * 0.48),
                                  (tx * win_w * 0.44, ty * win_w * 0.44, 0),
                                  (ca * 0.04, sa * 0.04, 0),
                                  (0, 0, win_h * 0.45)), piece="window glass")
        m.add(sw.GOLD, *g.obox((wx + ca * 0.03, wy + sa * 0.03, z_w0 + win_h * 0.94),
                               (tx * win_w * 0.50, ty * win_w * 0.50, 0),
                               (ca * 0.05, sa * 0.05, 0),
                               (0, 0, 0.06)), piece="window hoods")
        # Pilaster half-way between windows
        pang = ang + math.pi / windows
        pc, ps = math.cos(pang), math.sin(pang)
        m.add(MARBLE, *g.cyl(((rad + 0.06) * pc, (rad + 0.06) * ps, plinth_h),
                             ((rad + 0.06) * pc, (rad + 0.06) * ps, h - corn_h), max(0.06, rad * 0.032), n=8),
              piece="pilasters")


# --------------------------------------------------------------------------- 11. Stepped pulpit (mimbar)
def _build_mimbar_pulpit(m: ds._Mesh, v: dict):
    w = float(v["width"])
    steps = int(round(v["steps"]))
    h = float(v["height"])
    step_d = 0.28
    plat_d = max(0.85, w * 0.85)
    plat_h = min(h * 0.54, steps * 0.24)
    total_d = steps * step_d + plat_d
    y0 = -total_d / 2.0

    # Arched doorway portal at foot of stairs with colonnettes, carved doors & merlon crest
    door_h = min(h * 0.58, 2.2)
    portal_outer = sbox(-w / 2 - 0.14, 0.0, w / 2 + 0.14, door_h + 0.42)
    portal_hole = g.arch_poly(w - 0.12, door_h, "pointed")
    g.add_poly_y(m, sw.BELIAN, portal_outer.difference(portal_hole), y0 - 0.06, y0 + 0.10, piece="entry portal")
    m.add(sw.GOLD, *g.box(-w / 2 - 0.18, y0 - 0.10, door_h + 0.36, w / 2 + 0.18, y0 + 0.12, door_h + 0.48),
          piece="portal crest")
    # Decorative merlon crown & flanking colonnettes on entry portal
    for sx in (-w / 2 - 0.10, w / 2 + 0.10):
        m.add(sw.GOLD, *g.cyl((sx, y0 - 0.06, 0.0), (sx, y0 - 0.06, door_h + 0.36), 0.042, n=8),
              piece="portal columns")
    n_mer = 5
    for k in range(n_mer):
        mx = -w / 2 - 0.08 + (w + 0.16) * k / max(1, n_mer - 1)
        m.add(sw.GOLD, *g.prism_n(mx, y0 - 0.02, door_h + 0.48, door_h + 0.64, 0.055, 0.015, n=6),
              piece="portal merlons")
    # Recessed twin open half-height carved entry gate leaves
    for sgn in (-1, 1):
        gx0 = sgn * (w / 2 - 0.10)
        gx1 = sgn * (w / 2 - 0.26)
        m.add(sw.TIMBER_LIGHT, *g.box(min(gx0, gx1), y0 - 0.02, 0.04, max(gx0, gx1), y0 + 0.08, door_h * 0.62),
              piece="entry leaves")

    # Straight flight of steps + raised speaker platform
    g.add_stairs(m, sw.TIMBER_LIGHT, -w / 2, w / 2, y0 + 0.10, y0 + 0.10 + steps * step_d, 0.0, plat_h, steps, piece="steps")
    m.add(sw.BELIAN, *g.box(-w / 2 - 0.06, y0 + 0.10 + steps * step_d, 0.0, w / 2 + 0.06, y0 + total_d, plat_h), piece="platform base")

    # Carved triangular side panels, recessed gold diamond reliefs, balusters & sloped handrails
    side_poly = Polygon([
        (y0 + 0.10, 0.0), (y0 + total_d, 0.0), (y0 + total_d, plat_h + 0.85),
        (y0 + 0.10 + steps * step_d, plat_h + 0.85), (y0 + 0.10, 0.86),
    ])
    for sgn in (-1, 1):
        sx0, sx1 = sorted((sgn * w / 2, sgn * (w / 2 + 0.07)))
        cx = 0.5 * (sx0 + sx1)
        g.add_poly_x(m, sw.BELIAN, side_poly, sx0, sx1, piece="side panels")
        # Gold trim handrail & carved star medallions on triangular flank
        m.add(sw.GOLD, *g.cyl((cx, y0 + 0.10, 0.90),
                              (cx, y0 + 0.10 + steps * step_d, plat_h + 0.88), 0.045, n=8), piece="handrails")
        m.add(sw.GOLD, *g.cyl((cx, y0 + 0.10 + steps * step_d, plat_h + 0.88),
                              (cx, y0 + total_d, plat_h + 0.88), 0.045, n=8), piece="handrails")
        for k in range(3):
            fy = y0 + 0.35 + (total_d - 0.55) * (k + 0.5) / 3.0
            fz = min(plat_h * 0.62, 0.25 + (fy - y0) * 0.35)
            st = _star8_poly(fy, fz, 0.14, 0.08)
            g.add_poly_x(m, sw.GOLD, st, cx + sgn * 0.025, cx + sgn * 0.055, piece="flank medallions")

    # Four-post canopy over seat platform with ogee arches, velvet cushion, ribbed onion dome & finial
    y_p0 = y0 + 0.14 + steps * step_d
    y_p1 = y0 + total_d - 0.08
    z_can = h * 0.78
    for px in (-w / 2 + 0.04, w / 2 - 0.04):
        for py in (y_p0, y_p1):
            m.add(sw.BELIAN, *g.cyl((px, py, plat_h), (px, py, z_can), 0.055, n=8), piece="canopy posts")
            m.add(sw.GOLD, *g.prism_n(px, py, z_can - 0.12, z_can, 0.06, 0.095, n=8), piece="post capitals")
    # Carved backrest panel, seat bench & arched front canopy crest
    m.add(sw.TIMBER_LIGHT, *g.box(-w / 2 + 0.08, y_p1 - 0.42, plat_h, w / 2 - 0.08, y_p1 - 0.06, plat_h + 0.45), piece="seat")
    m.add(sw.BELIAN, *g.box(-w / 2 + 0.04, y_p1 - 0.06, plat_h, w / 2 - 0.04, y_p1 + 0.04, z_can), piece="backrest")
    from shapely import affinity
    crest_h = min(0.45, (z_can - plat_h) * 0.35)
    crest = sbox(-w / 2, z_can - crest_h, w / 2, z_can).difference(
        affinity.translate(g.arch_poly(w - 0.18, crest_h * 0.92, "ogee"), 0.0, z_can - crest_h))
    g.add_poly_y(m, sw.GOLD, crest, y_p0 - 0.03, y_p0 + 0.05, piece="canopy arches")
    # Canopy cornice, ribbed green onion dome & crescent finial
    cy = 0.5 * (y_p0 + y_p1)
    m.add(sw.GOLD, *g.box(-w / 2 - 0.14, y_p0 - 0.14, z_can, w / 2 + 0.14, y_p1 + 0.14, z_can + 0.16), piece="canopy cornice")
    dome_r = min(w, plat_d) * 0.46
    dome_h = max(0.45, h - z_can - 0.16)
    g.add_dome(m, sw.GLAZED_GREEN, dome_r, dome_h * 0.72, z0=z_can + 0.16, kind="onion", n=18,
               ribs=8, rib_col=sw.GOLD, cx=0.0, cy=cy, piece="canopy dome")
    g.add_crescent_finial(m, sw.GOLD, 0.0, cy, z_can + 0.16 + dome_h * 0.70, max(0.32, dome_h * 0.42), star=True, balls=2, piece="finial")


# --------------------------------------------------------------------------- 12. Minaret balcony with honeycomb corbel
def _build_minaret_balcony(m: ds._Mesh, v: dict):
    r_shaft = float(v["shaft_diameter"]) / 2.0
    proj = float(v["projection"])
    tiers = int(round(v["tiers"]))
    parapet_h = float(v["parapet_height"])
    sides = 8
    phase = math.pi / sides

    # Lower shaft collar for seating context
    shaft_h = max(0.65, r_shaft * 0.55)
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, 0.0, shaft_h, r_shaft, r_shaft, n=sides, phase=phase), piece="shaft core")
    m.add(sw.GOLD, *g.prism_n(0, 0, shaft_h - 0.12, shaft_h, r_shaft * 1.05, r_shaft * 1.05, n=sides, phase=phase), piece="collar ring")

    # Stepped tiers of muqarnas corbel niches flaring from r_shaft to r_outer
    r_outer = r_shaft + proj
    corbel_h = max(0.55, tiers * 0.24)
    th = corbel_h / max(1, tiers)
    for t in range(tiers):
        z0 = shaft_h + t * th
        z1 = z0 + th
        ra = r_shaft + proj * (t / tiers)
        rb = r_shaft + proj * ((t + 1) / tiers)
        m.add(MARBLE, *g.prism_n(0, 0, z0, z1, ra, rb, n=sides, phase=phase), piece="corbel rings")
        # Faceted hanging muqarnas prisms around each tier
        n_cells = sides * 2
        for k in range(n_cells):
            ang = 2.0 * math.pi * (k + 0.5 * (t % 2)) / n_cells
            rm = 0.5 * (ra + rb)
            m.add(sw.LIME_WHITE, *g.prism_n(rm * math.cos(ang), rm * math.sin(ang), z0, z1,
                                            proj * 0.16, proj * 0.26, n=6), piece="muqarnas niches")

    # Balcony walkway deck & upper shaft continuation
    z_deck = shaft_h + corbel_h
    m.add(sw.GRANITE, *g.prism_n(0, 0, z_deck, z_deck + 0.16, r_outer + 0.06, r_outer + 0.06, n=sides, phase=phase), piece="balcony deck")
    m.add(sw.LIME_WHITE, *g.prism_n(0, 0, z_deck + 0.16, z_deck + 0.16 + parapet_h * 1.15, r_shaft * 0.92, r_shaft * 0.92, n=sides, phase=phase),
          piece="upper shaft")

    # Pierced stone parapet around outer ring
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False) + phase
    pts = [(r_outer * 0.94 * math.cos(a), r_outer * 0.94 * math.sin(a)) for a in ang]
    for i in range(sides):
        p0, p1 = pts[i], pts[(i + 1) % sides]
        g.add_balustrade(m, MARBLE, (*p0, z_deck + 0.16), (*p1, z_deck + 0.16), h=parapet_h, spacing=0.22,
                         post_r=0.06, piece="parapet")


# --------------------------------------------------------------------------- 13. Honeycomb-vaulted entrance portal
def _build_muqarnas_portal(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    recess = float(v["depth"])
    tiers = int(round(v["tiers"]))
    pillar_w = max(0.32, w * 0.18)
    inner_w = w - 2.0 * pillar_w
    door_h = h * 0.54
    hood_h = h * 0.28

    # Rectangular pishtaq portal surround (all y <= 0)
    m.add(sw.LIME_WHITE, *g.box(-w / 2, -recess, 0.0, -w / 2 + pillar_w, 0.0, h), piece="portal piers")
    m.add(sw.LIME_WHITE, *g.box(w / 2 - pillar_w, -recess, 0.0, w / 2, 0.0, h), piece="portal piers")
    m.add(sw.LIME_WHITE, *g.box(-w / 2, -recess, door_h + hood_h, w / 2, 0.0, h), piece="portal head")
    # Decorative gold outer border frame
    m.add(sw.GOLD, *g.box(-w / 2 - 0.06, -recess - 0.06, h - 0.18, w / 2 + 0.06, 0.0, h + 0.04), piece="portal cornice")
    for sx in (-w / 2 + 0.08, w / 2 - 0.08):
        m.add(sw.GOLD, *g.cyl((sx, -recess - 0.03, 0.0), (sx, -recess - 0.03, h - 0.18), 0.065, n=8), piece="edge columns")

    # Recessed back wall & inner pointed doorway frame
    m.add(MARBLE, *g.box(-inner_w / 2, -0.08, 0.0, inner_w / 2, 0.0, door_h + hood_h), piece="recess backing")
    door_frame = _arch_ring_poly(inner_w * 0.72, door_h * 0.88, max(0.08, inner_w * 0.07), "pointed")
    g.add_poly_y(m, sw.BELIAN, door_frame, -0.16, -0.04, piece="inner doorway")
    # Twin carved timber door leaves inside recess
    door_leaf = g.arch_poly(inner_w * 0.70, door_h * 0.86, "pointed")
    g.add_poly_y(m, sw.TIMBER_LIGHT, door_leaf, -0.10, -0.04, piece="door leaves")

    # Stepped cascading muqarnas half-vault tiers above doorway
    th = hood_h / max(1, tiers)
    for t in range(tiers):
        z0 = door_h + t * th
        z1 = z0 + th
        frac = (t + 1) / tiers
        y_front = -(0.12 + (recess - 0.12) * frac)
        span = inner_w * (1.0 - 0.45 * (1.0 - frac))
        m.add(MARBLE, *g.box(-inner_w / 2, y_front, z0 + th * 0.5, inner_w / 2, -0.06, z1), piece="muqarnas tiers")
        nc = max(3, min(9, int(round(span / 0.34))))
        for i in range(nc):
            cx = -span / 2 + span * (i + 0.5) / nc
            m.add(sw.GOLD, *g.prism_n(cx, y_front + 0.08, z0, z0 + th * 0.65,
                                      min(0.11, span / nc * 0.38), min(0.16, span / nc * 0.45), n=6),
                  piece="muqarnas niches")


# --------------------------------------------------------------------------- 14. Square-to-dome corner (pendentive)
def _build_pendentive_bay(m: ds._Mesh, v: dict):
    span = float(v["span"])
    pier_h = float(v["pier_height"])
    trans_h = float(v["transition_height"])
    hw = span / 2.0
    pw = max(0.35, span * 0.11)

    # Four corner piers with moulded plinths and capitals
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = sx * (hw - pw / 2), sy * (hw - pw / 2)
            m.add(sw.GRANITE, *g.box(px - pw * 0.62, py - pw * 0.62, 0.0, px + pw * 0.62, py + pw * 0.62, 0.30), piece="pier bases")
            m.add(sw.LIME_WHITE, *g.box(px - pw / 2, py - pw / 2, 0.30, px + pw / 2, py + pw / 2, pier_h), piece="corner piers")
            m.add(sw.GOLD, *g.box(px - pw * 0.58, py - pw * 0.58, pier_h - 0.16, px + pw * 0.58, py + pw * 0.58, pier_h + 0.06), piece="capitals")

    # Four great spanning pointed arches between the piers
    arch_span = span - 2.0 * pw
    arch_wall = sbox(-hw, pier_h, hw, pier_h + trans_h)
    hole = g.arch_poly(arch_span, trans_h * 0.88, "pointed")
    from shapely import affinity
    arch_solid = arch_wall.difference(affinity.translate(hole, 0.0, pier_h))
    g.add_poly_y(m, sw.LIME_WHITE, arch_solid, -hw, -hw + pw, piece="great arches")
    g.add_poly_y(m, sw.LIME_WHITE, arch_solid, hw - pw, hw, piece="great arches")
    g.add_poly_x(m, sw.LIME_WHITE, arch_solid, -hw, -hw + pw, piece="great arches")
    g.add_poly_x(m, sw.LIME_WHITE, arch_solid, hw - pw, hw, piece="great arches")

    # Four stepped pendentive / squinch corner fans bridging square to inscribed circle
    r_ring = hw - pw * 0.35
    steps = 5
    for k in range(steps):
        f0 = k / steps
        f1 = (k + 1) / steps
        z0 = pier_h + trans_h * (0.20 + 0.78 * f0)
        z1 = pier_h + trans_h * (0.20 + 0.78 * f1)
        sq = sbox(-hw + pw * 0.15, -hw + pw * 0.15, hw - pw * 0.15, hw - pw * 0.15)
        r_cut = hw * 1.28 * (1.0 - 0.24 * f1)
        r_cut = max(r_ring * 0.96, r_cut)
        pendentive_slice = sq.difference(Point(0, 0).buffer(r_cut, resolution=16))
        g.add_poly_z(m, MARBLE, pendentive_slice, z0, z1, piece="pendentives")

    # Circular dome ring cornice at top
    ring = Point(0, 0).buffer(r_ring + 0.14, resolution=20).difference(Point(0, 0).buffer(max(0.2, r_ring - pw * 0.75), resolution=20))
    g.add_poly_z(m, sw.GOLD, ring, pier_h + trans_h, pier_h + trans_h + 0.28, piece="dome ring")


# --------------------------------------------------------------------------- 15. Pierced metal lantern
def _build_pierced_lantern(m: ds._Mesh, v: dict):
    h = float(v["height"])
    rad = float(v["diameter"]) / 2.0
    sides = int(round(v["sides"]))
    phase = math.pi / sides

    # Moulded foot base
    foot_h = h * 0.14
    m.add(BRONZE, *g.prism_n(0, 0, 0.0, foot_h * 0.55, rad * 0.78, rad * 0.62, n=sides, phase=phase), piece="lantern foot")
    m.add(sw.GOLD, *g.prism_n(0, 0, foot_h * 0.55, foot_h, rad * 0.64, rad * 0.96, n=sides, phase=phase), piece="base collar")

    # Glowing amber glass inner core
    body_h = h * 0.46
    z_b0 = foot_h
    z_b1 = z_b0 + body_h
    m.add(GLASS_AMBER, *g.prism_n(0, 0, z_b0 + 0.02, z_b1 - 0.02, rad * 0.76, rad * 0.84, n=sides, phase=phase), piece="lantern glass")

    # Pierced corner ribs, horizontal bands & star bosses around body
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False) + phase
    for i, a in enumerate(ang):
        p0 = (rad * 0.94 * math.cos(a), rad * 0.94 * math.sin(a), z_b0)
        p1 = (rad * 1.02 * math.cos(a), rad * 1.02 * math.sin(a), z_b1)
        m.add(BRONZE, *g.cyl(p0, p1, max(0.014, rad * 0.08), n=6), piece="body ribs")
        na = ang[(i + 1) % sides]
        q0 = (rad * 0.94 * math.cos(na), rad * 0.94 * math.sin(na), z_b0)
        q1 = (rad * 1.02 * math.cos(na), rad * 1.02 * math.sin(na), z_b1)
        m.add(BRONZE, *g.cyl(p0, q0, max(0.012, rad * 0.07), n=6), piece="body rails")
        m.add(BRONZE, *g.cyl(p1, q1, max(0.014, rad * 0.08), n=6), piece="body rails")
        # Mid-face star ornament
        ma = 0.5 * (a + na)
        if na < a:
            ma += math.pi
        m.add(sw.GOLD, *g.prism_n(rad * 0.94 * math.cos(ma), rad * 0.94 * math.sin(ma),
                                  z_b0 + body_h * 0.36, z_b0 + body_h * 0.64, rad * 0.18, rad * 0.12, n=6), piece="star bosses")

    # Pierced dome cap, finial & hanging loop
    dome_h = h * 0.28
    g.add_dome(m, BRONZE, rad * 1.04, dome_h, z0=z_b1, kind="onion", n=sides, ribs=sides, rib_col=sw.GOLD, piece="lantern dome")
    z_top = z_b1 + dome_h
    loop_r = max(0.04, h * 0.06)
    m.add(sw.GOLD, *g.torus((0, 0, z_top + loop_r * 0.85), (0, 1, 0), loop_r, max(0.012, loop_r * 0.25), n1=14, n2=6), piece="hanging loop")


# --------------------------------------------------------------------------- 16. Turned-wood lattice screen (mashrabiya)
def _build_mashrabiya_screen(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    nx = int(round(v["columns"]))
    nz = int(round(v["rows"]))
    thick = 0.07
    fr = min(0.08, w * 0.10, h * 0.10)

    # Outer timber frame (all y <= 0)
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, 0.0, w / 2, 0.0, fr), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, h - fr, w / 2, 0.0, h), piece="frame")
    m.add(sw.BELIAN, *g.box(-w / 2, -thick, fr, -w / 2 + fr, 0.0, h - fr), piece="frame")
    m.add(sw.BELIAN, *g.box(w / 2 - fr, -thick, fr, w / 2, 0.0, h - fr), piece="frame")
    # Carved crest rail along top
    m.add(sw.GOLD, *g.box(-w / 2 - 0.02, -thick - 0.015, h - 0.03, w / 2 + 0.02, 0.0, h + 0.02), piece="top trim")

    # Grid of turned wooden beads joined by spindle rods (y centred at -thick/2)
    ym = -thick * 0.52
    iw, ih = w - 2 * fr, h - 2 * fr
    dx, dz = iw / max(2, nx), ih / max(2, nz)
    knob_r = max(0.014, min(0.032, min(dx, dz) * 0.24, thick * 0.42))
    rod_r = knob_r * 0.45

    xs = [-w / 2 + fr + dx * (i + 0.5) for i in range(max(2, nx))]
    zs = [fr + dz * (j + 0.5) for j in range(max(2, nz))]
    # Horizontal & vertical continuous spindle rods
    for z in zs:
        m.add(sw.TIMBER_LIGHT, *g.cyl((-w / 2 + fr, ym, z), (w / 2 - fr, ym, z), rod_r, n=6), piece="spindles")
    for x in xs:
        m.add(sw.TIMBER_LIGHT, *g.cyl((x, ym, fr), (x, ym, h - fr), rod_r, n=6), piece="spindles")
    # Turned knobs at every grid intersection
    for x in xs:
        for z in zs:
            m.add(sw.BELIAN, *g.prism_n(x, ym, z - knob_r, z + knob_r, knob_r * 0.72, knob_r * 0.72, n=6), piece="turned knobs")


# --------------------------------------------------------------------------- 17. Stepped or leaf merlon parapet
def _build_merlon_parapet(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    merlon_w = float(v["merlon_width"])
    thick = 0.24

    # Base moulding & solid lower parapet dado (all y <= 0)
    dado_h = h * 0.46
    merlon_h = h - dado_h
    m.add(sw.GRANITE, *g.box(-w / 2, -thick - 0.05, 0.0, w / 2, 0.0, 0.12), piece="base cornice")
    m.add(sw.LIME_WHITE, *g.box(-w / 2, -thick, 0.12, w / 2, 0.0, dado_h), piece="parapet wall")
    m.add(sw.GOLD, *g.box(-w / 2, -thick - 0.03, dado_h - 0.06, w / 2, 0.0, dado_h + 0.02), piece="string course")

    # Repeating stepped ziggurat merlons with pierced diamond centres
    count = max(2, min(16, int(round(w / max(0.25, merlon_w)))))
    pitch = w / count
    mw = pitch * 0.82
    for i in range(count):
        cx = -w / 2 + (i + 0.5) * pitch
        # 3-step ziggurat merlon polygon in (x, z)
        hw1, hw2, hw3 = mw * 0.50, mw * 0.34, mw * 0.17
        z0, z1, z2, z3 = dado_h, dado_h + merlon_h * 0.36, dado_h + merlon_h * 0.70, h
        poly = Polygon([
            (cx - hw1, z0), (cx + hw1, z0), (cx + hw1, z1), (cx + hw2, z1),
            (cx + hw2, z2), (cx + hw3, z2), (cx + hw3, z3), (cx - hw3, z3),
            (cx - hw3, z2), (cx - hw2, z2), (cx - hw2, z1), (cx - hw1, z1),
        ])
        hole = Polygon([
            (cx, z0 + merlon_h * 0.18), (cx + hw3 * 0.75, z0 + merlon_h * 0.40),
            (cx, z0 + merlon_h * 0.62), (cx - hw3 * 0.75, z0 + merlon_h * 0.40),
        ])
        g.add_poly_y(m, MARBLE, poly.difference(hole), -thick + 0.02, 0.0, piece="merlons")


# --------------------------------------------------------------------------- 18. Square-Kufic style frieze band
def _build_kufic_frieze(m: ds._Mesh, v: dict):
    w = float(v["width"])
    h = float(v["height"])
    relief = float(v["relief"])

    # Recessed dark-green / tile backing strip & top/bottom moulded borders (y <= 0)
    back_t = 0.04
    bh = max(0.06, h * 0.14)
    m.add(sw.GLAZED_GREEN, *g.box(-w / 2, -back_t, 0.0, w / 2, 0.0, h), piece="frieze backing")
    m.add(MARBLE, *g.box(-w / 2, -(back_t + relief * 1.1), 0.0, w / 2, 0.0, bh), piece="borders")
    m.add(MARBLE, *g.box(-w / 2, -(back_t + relief * 1.1), h - bh, w / 2, 0.0, h), piece="borders")

    # Repeating blocky interlocking square-Kufic geometric strokes in raised gold relief
    ih = h - 2.0 * bh
    unit = max(0.22, ih * 0.95)
    n_mod = max(2, min(16, int(round(w / unit))))
    mw = w / n_mod
    bar = min(mw, ih) * 0.14
    y0, y1 = -(back_t + relief), -back_t + 0.005

    for i in range(n_mod):
        x0 = -w / 2 + i * mw + bar * 0.6
        x1 = -w / 2 + (i + 1) * mw - bar * 0.6
        xm = 0.5 * (x0 + x1)
        z0 = bh + bar * 0.6
        z1 = h - bh - bar * 0.6
        zm = 0.5 * (z0 + z1)
        # Outer spiral L-bars & inner stepped Kufic hooks
        m.add(sw.GOLD, *g.box(x0, y0, z0, x0 + bar, y1, z1), piece="kufic strokes")
        m.add(sw.GOLD, *g.box(x0, y0, z1 - bar, x1, y1, z1), piece="kufic strokes")
        m.add(sw.GOLD, *g.box(x1 - bar, y0, zm - bar * 0.5, x1, y1, z1), piece="kufic strokes")
        m.add(sw.GOLD, *g.box(xm - bar * 0.5, y0, z0, x1, y1, z0 + bar), piece="kufic strokes")
        m.add(sw.GOLD, *g.box(xm - bar * 0.5, y0, z0, xm + bar * 0.5, y1, zm + bar * 0.5), piece="kufic strokes")
        m.add(sw.LIME_WHITE, *g.box(x0 + 2 * bar, y0 + relief * 0.25, zm - bar * 0.5, xm - bar * 0.5, y1, zm + bar * 0.5),
              piece="accent squares")


# --------------------------------------------------------------------------- 19. Star-pattern interlace tile panel
def _build_star_tile_panel(m: ds._Mesh, v: dict):
    w, h = float(v["width"]), float(v["height"])
    nx = int(round(v["columns"]))
    nz = int(round(v["rows"]))
    fr = min(0.10, w * 0.09, h * 0.09)

    # Outer marble frame & recessed blue mosaic backing (all y <= 0)
    m.add(MARBLE, *g.box(-w / 2, -0.07, 0.0, w / 2, 0.0, fr), piece="frame")
    m.add(MARBLE, *g.box(-w / 2, -0.07, h - fr, w / 2, 0.0, h), piece="frame")
    m.add(MARBLE, *g.box(-w / 2, -0.07, fr, -w / 2 + fr, 0.0, h - fr), piece="frame")
    m.add(MARBLE, *g.box(w / 2 - fr, -0.07, fr, w / 2, 0.0, h - fr), piece="frame")
    m.add(TILE_BLUE, *g.box(-w / 2 + fr, -0.032, fr, w / 2 - fr, 0.0, h - fr), piece="tile field")

    # Grid of 8-point mosaic stars, green kite fills and raised gold interlace straps
    iw, ih = w - 2 * fr, h - 2 * fr
    dx, dz = iw / max(1, nx), ih / max(1, nz)
    r_star = min(dx, dz) * 0.36
    for i in range(max(1, nx)):
        for j in range(max(1, nz)):
            cx = -w / 2 + fr + (i + 0.5) * dx
            cz = fr + (j + 0.5) * dz
            star = _star8_poly(cx, cz, r_star, r_star * 0.54)
            g.add_poly_y(m, sw.GOLD, star, -0.056, -0.030, piece="star rosettes")
            inner = _star8_poly(cx, cz, r_star * 0.52, r_star * 0.32)
            g.add_poly_y(m, sw.GLAZED_GREEN, inner, -0.064, -0.052, piece="mosaic centres")
            # Corner interlacing strap bars
            for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                m.add(sw.LIME_WHITE, *g.cyl((cx + sx * r_star * 0.65, -0.044, cz + sz * r_star * 0.65),
                                            (cx + sx * dx * 0.48, -0.044, cz + sz * dz * 0.48),
                                            max(0.010, min(dx, dz) * 0.035), n=6), piece="interlace straps")


# --------------------------------------------------------------------------- 20. Mihrab niche
def _build_mihrab_niche(m: ds._Mesh, v: dict):
    w, h, d = float(v["width"]), float(v["height"]), float(v["depth"])
    fr = min(0.26, w * 0.18, h * 0.10)

    # Tall rectangular carved alfiz surround frame on qibla wall (y in [-0.08, 0.02])
    alfiz_outer = sbox(-w / 2 - fr, 0.0, w / 2 + fr, h + fr * 1.48)
    arch_open = g.arch_poly(w, h, "pointed")
    g.add_poly_y(m, MARBLE, alfiz_outer.difference(arch_open), -0.08, 0.02, piece="alfiz frame")
    # Inner stepped golden arch moulding rim & spandrel 8-point rosette bosses
    arch_rim = g.arch_poly(w + 0.14, h + 0.09, "pointed").difference(arch_open)
    g.add_poly_y(m, sw.GOLD, arch_rim, -0.105, -0.04, piece="arch moulding")
    sp_r = min(fr * 0.42, w * 0.10)
    for sx in (-w * 0.36, w * 0.36):
        g.add_poly_y(m, sw.GOLD, _star8_poly(sx, h - sp_r * 1.05, sp_r, sp_r * 0.52),
                     -0.105, -0.06, piece="spandrel stars")
    # Decorative gold inscription frieze, crest moulding & stepped merlon crown
    m.add(sw.GOLD, *g.box(-w / 2 - fr - 0.05, -0.115, h + fr * 1.25, w / 2 + fr + 0.05, 0.02, h + fr * 1.52),
          piece="crest cornice")
    m.add(sw.GLAZED_GREEN, *g.box(-w / 2 - fr * 0.68, -0.098, h + fr * 0.35, w / 2 + fr * 0.68, -0.06, h + fr * 1.08),
          piece="frieze band")
    n_mer = max(5, int(round((w + 2 * fr) / 0.36)))
    for k in range(n_mer):
        mx = -w / 2 - fr * 0.85 + (w + 1.7 * fr) * k / max(1, n_mer - 1)
        m.add(MARBLE, *g.prism_n(mx, -0.045, h + fr * 1.52, h + fr * 1.78, 0.065, 0.018, n=4, phase=math.pi / 4),
              piece="crown merlons")

    # Concave half-octagon recessed niche backing with turquoise tile dado inside depth d
    rise = min(w * 0.575, h * 0.45)
    sp = h - rise
    dado_h = min(1.05, sp * 0.48)
    n_seg = 5
    ang = np.linspace(0.0, math.pi, n_seg + 1)
    rx = w * 0.48
    ry = max(0.18, d * 0.88)
    for k in range(n_seg):
        a0, a1 = ang[k], ang[k + 1]
        p0 = (-rx * math.cos(a0), ry * math.sin(a0))
        p1 = (-rx * math.cos(a1), ry * math.sin(a1))
        poly = Polygon([p0, p1, (p1[0] * 1.08, p1[1] + 0.06), (p0[0] * 1.08, p0[1] + 0.06)])
        g.add_poly_z(m, TILE_BLUE, poly, 0.0, dado_h, piece="tile dado")
        g.add_poly_z(m, sw.LIME_WHITE, poly, dado_h, sp, piece="niche panels")
        # Radial hood rib curving from springing up to top centre
        m.add(sw.GOLD, *g.cyl((p0[0], p0[1], sp), (0.0, 0.06, h - 0.04), 0.032, n=6), piece="hood ribs")

    # Fluted half-dome hood shell capping the niche
    steps = 6
    rings = []
    for k in range(steps):
        t = k / (steps - 1)
        scale_r = max(0.04, math.cos(t * math.pi / 2.0))
        zz = sp + rise * math.sin(t * math.pi / 2.0)
        outer_arc = [[-rx * scale_r * math.cos(a), ry * scale_r * math.sin(a), zz] for a in ang]
        inner_arc = [[-(rx - 0.06) * scale_r * math.cos(a), max(0.02, (ry - 0.06) * scale_r * math.sin(a)), zz - 0.02]
                     for a in reversed(ang)]
        rings.append(np.array(outer_arc + inner_arc, float))
    m.add(TILE_BLUE, *g.loft(rings, closed=False), piece="half-dome hood")

    # Hanging mosque lamp suspended inside the prayer niche
    lamp_y = ry * 0.42
    lamp_z = sp * 0.82
    lr = min(0.16, w * 0.10, ry * 0.35)
    m.add(BRONZE, *g.cyl((0.0, lamp_y, h - 0.10), (0.0, lamp_y, lamp_z + lr * 1.1), 0.012, n=6), piece="lamp chain")
    m.add(GLASS_AMBER, *g.prism_n(0.0, lamp_y, lamp_z - lr, lamp_z + lr * 0.7, lr * 0.72, lr * 0.95, n=8),
          piece="hanging lamp")
    m.add(sw.GOLD, *g.prism_n(0.0, lamp_y, lamp_z + lr * 0.7, lamp_z + lr * 1.2, lr * 0.95, lr * 0.35, n=8),
          piece="lamp cap")

    # Flanking marble colonnettes with golden bases & capitals
    for sx in (-w / 2 - 0.02, w / 2 + 0.02):
        m.add(sw.GRANITE, *g.prism_n(sx, -0.06, 0.0, 0.24, 0.11, 0.09, n=8), piece="column bases")
        m.add(MARBLE, *g.cyl((sx, -0.06, 0.24), (sx, -0.06, sp - 0.18), 0.075, n=10), piece="colonnettes")
        m.add(sw.GOLD, *g.prism_n(sx, -0.06, sp - 0.18, sp + 0.04, 0.08, 0.13, n=8), piece="capitals")


DESIGNS = (
    ds.Design("ml_belian_hip_roof", KIND, "Belian shingle roof", "ground",
              "Broken-pitch ironwood shingle hip roof with a flatter overhanging shade skirt, rafters and ridge finials.",
              (_P("width", "Width", 8.0, 4.0, 18.0, 0.5), _P("depth", "Depth", 6.0, 3.5, 14.0, 0.5),
               _P("upper_pitch", "Upper pitch", 38, 25, 50, 1, "°", 0),
               _P("lower_pitch", "Lower pitch", 18, 10, 30, 1, "°", 0),
               _P("overhang", "Skirt overhang", 1.2, 0.6, 2.5, 0.1))),
    ds.Design("ml_bandstand", KIND, "Octagonal bandstand", "ground",
              "Raised polygonal pavilion with steps, slender columns, cast-iron balustrade and a bell roof with lantern.",
              (_P("diameter", "Diameter", 6.4, 4.0, 12.0, 0.4), _P("base_height", "Plinth height", 0.9, 0.3, 1.8, 0.1),
               _P("column_height", "Column height", 3.2, 2.4, 4.8, 0.2), _P("roof_height", "Roof rise", 2.4, 1.2, 4.5, 0.2),
               _P("sides", "Sides", 8, 6, 12, 1, "", 0))),
    ds.Design("ml_kelarai_panel", KIND, "Woven bamboo panel", "facade",
              "Framed split-bamboo kelarai wall panel woven in alternating bamboo and rattan checks with diamond bosses.",
              (_P("width", "Width", 1.8, 0.8, 4.0, 0.1), _P("height", "Height", 1.6, 0.8, 3.2, 0.1),
               _P("strips", "Weave bands", 6, 4, 10, 1, "", 0))),
    ds.Design("ml_lantaka_cannon", KIND, "Bronze swivel cannon", "ground",
              "Heirloom Malay bronze lantaka swivel cannon with waisted ringed barrel, flared muzzle and timber pedestal.",
              (_P("length", "Barrel length", 1.3, 0.6, 2.0, 0.1), _P("bore", "Bore size", 0.08, 0.05, 0.14, 0.01),
               _P("stand_height", "Stand height", 0.95, 0.6, 1.4, 0.05))),
    ds.Design("ml_ogee_arch", KIND, "Ogee arch opening", "wall",
              "S-curved onion-tipped ogee archway with moulded marble surround, colonnettes and gilded apex finial.",
              (_P("width", "Width", 1.8, 0.8, 3.8, 0.1), _P("height", "Height", 3.0, 1.8, 4.5, 0.1),
               _P("depth", "Push in", 0.35, 0.15, 0.8, 0.05))),
    ds.Design("ml_domed_porch", KIND, "Domed entrance porch", "ground",
              "Projecting mosque entrance porch with pointed archways on thick piers, parapet and gilded onion domes.",
              (_P("width", "Width", 7.2, 4.0, 14.0, 0.4), _P("depth", "Depth", 4.5, 3.0, 8.0, 0.5),
               _P("height", "Height", 6.5, 4.5, 9.5, 0.5), _P("bays", "Front arches", 3, 1, 5, 1, "", 0),
               _P("domes", "Domes", 3, 1, 3, 2, "", 0))),
    ds.Design("ml_corner_minaret", KIND, "Corner turret minaret", "ground",
              "Slender octagonal corner minaret split by moulded bands and bracketed balconies beneath an onion dome.",
              (_P("width", "Width", 2.2, 1.2, 3.8, 0.2), _P("height", "Height", 12.0, 7.0, 24.0, 0.5),
               _P("stages", "Stages", 2, 1, 4, 1, "", 0))),
    ds.Design("ml_star_grille_window", KIND, "Star grille window", "wall",
              "Pointed-arch window with a gilded eight-point star grille in the head, vertical bars and tinted glass.",
              (_P("width", "Width", 1.4, 0.7, 2.8, 0.1), _P("height", "Height", 2.4, 1.2, 4.0, 0.1),
               _P("depth", "Push in", 0.30, 0.15, 0.6, 0.05), _P("bars", "Bars", 4, 2, 8, 1, "", 0))),
    ds.Design("ml_muqarnas_cornice", KIND, "Honeycomb cornice", "facade",
              "Horizontal muqarnas cornice band stepping forward in faceted honeycomb corbel tiers under a roof edge.",
              (_P("width", "Width", 3.6, 1.2, 10.0, 0.2), _P("height", "Height", 0.9, 0.4, 1.8, 0.1),
               _P("projection", "Projection", 0.55, 0.25, 1.1, 0.05), _P("tiers", "Tiers", 3, 1, 4, 1, "", 0))),
    ds.Design("ml_dome_drum", KIND, "Windowed dome drum", "ground",
              "Circular dome drum pierced by arched window bays separated by paired pilasters between plinth and cornice.",
              (_P("diameter", "Diameter", 6.0, 2.4, 14.0, 0.4), _P("height", "Height", 2.4, 1.2, 5.0, 0.2),
               _P("windows", "Windows", 12, 6, 16, 1, "", 0))),
    ds.Design("ml_mimbar_pulpit", KIND, "Stepped pulpit", "ground",
              "Carved mosque mimbar with an arched entry doorway, straight stepped flight and domed seat canopy.",
              (_P("width", "Width", 1.2, 0.8, 1.6, 0.1), _P("steps", "Steps", 7, 5, 12, 1, "", 0),
               _P("height", "Height", 4.2, 3.0, 6.0, 0.2))),
    ds.Design("ml_minaret_balcony", KIND, "Minaret corbel gallery", "ground",
              "Projecting octagonal minaret balcony supported by stepped muqarnas corbel niches with a pierced parapet.",
              (_P("shaft_diameter", "Shaft width", 2.6, 1.5, 5.0, 0.2), _P("projection", "Projection", 0.8, 0.4, 1.4, 0.1),
               _P("tiers", "Corbel tiers", 3, 1, 5, 1, "", 0), _P("parapet_height", "Parapet", 1.0, 0.8, 1.2, 0.1))),
    ds.Design("ml_muqarnas_portal", KIND, "Muqarnas entry portal", "facade",
              "Tall recessed mosque portal frame crowned with cascading tiers of faceted muqarnas honeycomb cells.",
              (_P("width", "Width", 4.2, 2.2, 8.0, 0.2), _P("height", "Height", 5.8, 3.6, 10.0, 0.2),
               _P("depth", "Recess depth", 0.9, 0.45, 1.8, 0.05), _P("tiers", "Tiers", 4, 2, 7, 1, "", 0))),
    ds.Design("ml_pendentive_bay", KIND, "Square-to-dome bay", "ground",
              "Four corner piers and pointed arches bridged by stepped spherical-triangle pendentives to a circular ring.",
              (_P("span", "Bay width", 6.0, 4.0, 14.0, 0.5), _P("pier_height", "Pier height", 3.2, 2.0, 6.0, 0.2),
               _P("transition_height", "Arch rise", 2.6, 1.6, 5.0, 0.2))),
    ds.Design("ml_pierced_lantern", KIND, "Pierced metal lantern", "ground",
              "Multi-sided bronze mosque lantern with amber glass core, star bosses, onion dome cap and hanging loop.",
              (_P("height", "Height", 1.2, 0.4, 2.0, 0.1), _P("diameter", "Diameter", 0.55, 0.25, 1.0, 0.05),
               _P("sides", "Sides", 8, 4, 12, 2, "", 0))),
    ds.Design("ml_mashrabiya_screen", KIND, "Turned lattice screen", "facade",
              "Timber mashrabiya privacy screen of turned wooden knobs joined by vertical and horizontal spindles.",
              (_P("width", "Width", 1.8, 0.8, 3.2, 0.1), _P("height", "Height", 2.0, 0.8, 3.6, 0.1),
               _P("columns", "Columns", 6, 3, 10, 1, "", 0), _P("rows", "Rows", 6, 3, 10, 1, "", 0))),
    ds.Design("ml_merlon_parapet", KIND, "Merlon parapet", "facade",
              "Moulded roof-edge parapet topped by a row of stepped ziggurat merlons with pierced diamond apertures.",
              (_P("width", "Width", 4.0, 1.2, 10.0, 0.2), _P("height", "Height", 1.2, 0.6, 2.0, 0.1),
               _P("merlon_width", "Merlon width", 0.55, 0.3, 0.9, 0.05))),
    ds.Design("ml_kufic_frieze", KIND, "Square-Kufic frieze", "facade",
              "Raised horizontal frieze of blocky interlocking square-Kufic strokes in gold relief between marble borders.",
              (_P("width", "Width", 3.6, 1.2, 10.0, 0.2), _P("height", "Height", 0.7, 0.3, 1.4, 0.1),
               _P("relief", "Relief depth", 0.04, 0.015, 0.06, 0.005, "m", 3))),
    ds.Design("ml_star_tile_panel", KIND, "Star interlace panel", "facade",
              "Framed mosaic panel of repeating eight-point stars, green centres and raised geometric interlace straps.",
              (_P("width", "Width", 2.4, 0.9, 5.0, 0.1), _P("height", "Height", 2.0, 0.9, 4.0, 0.1),
               _P("columns", "Star columns", 3, 2, 5, 1, "", 0), _P("rows", "Star rows", 2, 2, 4, 1, "", 0))),
    ds.Design("ml_mihrab_niche", KIND, "Mihrab niche", "wall",
              "Concave qibla-wall prayer niche beneath a ribbed half-dome hood framed by colonnettes and a carved alfiz.",
              (_P("width", "Width", 1.8, 0.9, 3.0, 0.1), _P("height", "Height", 3.4, 2.2, 4.5, 0.1),
               _P("depth", "Niche depth", 0.75, 0.4, 1.4, 0.05))),
)

BUILDERS = {
    "ml_belian_hip_roof": _build_belian_hip_roof,
    "ml_bandstand": _build_bandstand,
    "ml_kelarai_panel": _build_kelarai_panel,
    "ml_lantaka_cannon": _build_lantaka_cannon,
    "ml_ogee_arch": _build_ogee_arch,
    "ml_domed_porch": _build_domed_porch,
    "ml_corner_minaret": _build_corner_minaret,
    "ml_star_grille_window": _build_star_grille_window,
    "ml_muqarnas_cornice": _build_muqarnas_cornice,
    "ml_dome_drum": _build_dome_drum,
    "ml_mimbar_pulpit": _build_mimbar_pulpit,
    "ml_minaret_balcony": _build_minaret_balcony,
    "ml_muqarnas_portal": _build_muqarnas_portal,
    "ml_pendentive_bay": _build_pendentive_bay,
    "ml_pierced_lantern": _build_pierced_lantern,
    "ml_mashrabiya_screen": _build_mashrabiya_screen,
    "ml_merlon_parapet": _build_merlon_parapet,
    "ml_kufic_frieze": _build_kufic_frieze,
    "ml_star_tile_panel": _build_star_tile_panel,
    "ml_mihrab_niche": _build_mihrab_niche,
}

OUTLINES = {
    "ml_ogee_arch": lambda w, h: g.arch_outline(w, h, "ogee"),
    "ml_star_grille_window": lambda w, h: g.arch_outline(w, h, "pointed"),
    "ml_mihrab_niche": lambda w, h: g.arch_outline(w, h, "pointed"),
}

sw.register(
    DESIGNS,
    BUILDERS,
    outlines=OUTLINES,
    doorlike=("ml_ogee_arch", "ml_mihrab_niche"),
    words=WORDS,
)
