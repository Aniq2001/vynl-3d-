"""A-Frame Cabin & Galvanized Steel C-Purlin Framing designs (category: "A-Frame & Framing").

Six ready-to-place 3D structural and architectural components inspired by Malaysian A-frame timber/steel cabin
construction and cold-formed galvanized steel framing:

* ``aframe_frame``: Phase 1 A-Frame cabin frame & raised pier decking (piers, sill beams, joists, decking planks,
  paired rafters at spacing, collar ties / loft beams, ridge beam, roof purlins).
* ``aframe_cabin``: Phase 2/3 finished A-Frame cabin with matte black standing-seam metal roof & raised seam ribs,
  warm timber gable trim & raised front deck, and recessed glazed front/rear gables with double French doors and
  triangular loft windows.
* ``aframe_truss``: Standalone structural A-frame truss with bottom chord, collar tie and gusset plates.
* ``steel_cpurlin``: Lipped galvanized steel C-purlin (2"x4") with thin-walled C-channel cross-section and web ribs.
* ``steel_hollow``: Hollow rectangular steel section (1.5"x3" RHS).
* ``pier_deck_grid``: Raised concrete pier grid with 2"x4" C-purlin primary bearers and 1.5"x3" secondary steel joists
  at 2-ft (0.61 m) spacing.

Built to the design library conventions: closed outward-facing meshes grouped by colour and named part, metres, x across
(centred at 0), y away from front (starting at 0), z up (ground at 0)."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from . import design_sarawak as sw
from . import designs as ds
from .solid import _polygons

_P = ds.Param
KIND = "A-Frame & Framing"
X, Y, Z = np.eye(3)

_BOX_F = np.array([
    (0, 3, 2), (0, 2, 1),  # bottom (-z)
    (4, 5, 6), (4, 6, 7),  # top (+z)
    (0, 1, 5), (0, 5, 4),  # front (-y)
    (3, 7, 6), (3, 6, 2),  # back (+y)
    (0, 4, 7), (0, 7, 3),  # left (-x)
    (1, 2, 6), (1, 6, 5),  # right (+x)
], dtype=np.int64)


# =========================================================================== fast closed mesh helpers
class _Collect:
    """Batch pieces by (colour, piece) before pushing into designs._Mesh."""

    def __init__(self):
        self.items: list = []

    def add(self, colour, V, F, piece: str | None = None):
        V = np.asarray(V, float)
        F = np.asarray(F, np.int64)
        if len(V) and len(F):
            self.items.append((tuple(colour), V, F, piece))

    def into(self, m: ds._Mesh):
        groups: dict = {}
        for colour, V, F, piece in self.items:
            groups.setdefault((colour, piece), []).append((V, F))
        for (colour, piece), vf in groups.items():
            base = np.cumsum([0] + [len(V) for V, _F in vf[:-1]])
            V = np.vstack([V for V, _F in vf])
            F = np.vstack([F + b for (_V, F), b in zip(vf, base)])
            m.add(colour, V, F, piece=piece)


def _batched(builder):
    def run(m: ds._Mesh, v: dict):
        c = _Collect()
        builder(c, v)
        c.into(m)

    run.__doc__, run.__name__ = builder.__doc__, builder.__name__
    return run


def _box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float):
    """Fast closed outward-facing axis-aligned box (8 vertices, 12 triangles)."""
    xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
    ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
    za, zb = (z0, z1) if z0 <= z1 else (z1, z0)
    if xb - xa < 1e-7 or yb - ya < 1e-7 or zb - za < 1e-7:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    V = np.array([
        (xa, ya, za), (xb, ya, za), (xb, yb, za), (xa, yb, za),
        (xa, ya, zb), (xb, ya, zb), (xb, yb, zb), (xa, yb, zb),
    ], dtype=float)
    return V, _BOX_F


def _add_seg_box(c: _Collect, colour, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
                 piece: str, max_x: float = 1.6, max_y: float = 1.6):
    """Add an axis-aligned box subdivided into clean segments along long x/y spans for crisp depth sorting."""
    xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
    ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
    nx = max(1, int(math.ceil((xb - xa) / max_x))) if max_x > 0 else 1
    ny = max(1, int(math.ceil((yb - ya) / max_y))) if max_y > 0 else 1
    xs = np.linspace(xa, xb, nx + 1)
    ys = np.linspace(ya, yb, ny + 1)
    for ix in range(nx):
        for iy in range(ny):
            c.add(colour, *_box(float(xs[ix]), float(ys[iy]), z0, float(xs[ix + 1]), float(ys[iy + 1]), z1),
                  piece=piece)


def _add_front(c: _Collect, colour, geom, y0: float, y1: float, piece: str, max_y: float = 0.0):
    """Extrude every valid polygon of *geom* in (x, z) across y in [y0, y1] (optionally split into *max_y* runs)."""
    ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
    if yb - ya < 1e-7 or geom is None or geom.is_empty:
        return
    polys = _polygons(geom, 1e-7)
    if not polys:
        return
    if max_y > 0 and (yb - ya) > max_y:
        n = max(1, int(math.ceil((yb - ya) / max_y)))
        ys = np.linspace(ya, yb, n + 1)
        for a, b in zip(ys[:-1], ys[1:]):
            for poly in polys:
                c.add(colour, *ds.front_profile(poly, float(a), float(b)), piece=piece)
    else:
        for poly in polys:
            c.add(colour, *ds.front_profile(poly, ya, yb), piece=piece)


def _triangle_xz(half_w: float, z0: float, z1: float) -> Polygon:
    return Polygon([(-half_w, z0), (half_w, z0), (0.0, z1)])


def _inset_triangle(half_w: float, z0: float, z1: float, offset: float) -> tuple[Polygon, float, float]:
    """Return *(inner_poly, inner_half_w, inner_peak)* shifting both A-frame slopes inward by *offset*
    perpendicular to the slope while keeping the horizontal base at *z0*."""
    rise = max(z1 - z0, 0.2)
    slope = math.hypot(half_w, rise)
    dx = offset * slope / rise
    dz = offset * slope / half_w
    dx = min(dx, 0.42 * half_w)
    dz = min(dz, 0.42 * rise)
    ihw = max(half_w - dx, 0.1)
    ipk = max(z1 - dz, z0 + 0.1)
    return _triangle_xz(ihw, z0, ipk), ihw, ipk


def _grid_positions(start: float, end: float, target_step: float, min_count: int = 2) -> np.ndarray:
    span = max(end - start, 0.0)
    if span < 1e-6:
        return np.array([start])
    n = max(min_count - 1, int(round(span / max(target_step, 0.1))))
    return np.linspace(start, end, n + 1)


def _add_pier(c: _Collect, x: float, y: float, height: float, shaft: float = 0.20, foot: float = 0.28):
    """Concrete pier with a wider base footing pad sitting on z = 0 up to z = *height*."""
    fh = min(0.08, 0.35 * height)
    c.add(ds.CONCRETE, *_box(x - foot / 2, y - foot / 2, 0.0, x + foot / 2, y + foot / 2, fh), piece="piers")
    if height > fh + 1e-5:
        c.add(ds.CONCRETE, *_box(x - shaft / 2, y - shaft / 2, fh, x + shaft / 2, y + shaft / 2, height), piece="piers")


def _cpurlin_profile(width: float, depth: float, thick: float, x0: float = 0.0, z0: float = 0.0,
                     ribs: bool = True) -> Polygon:
    """Lipped C-channel cross-section in (x, z), web at x = *x0*, open channel facing +x, height *depth* from *z0*."""
    t = min(thick, 0.22 * width, 0.15 * depth)
    lip = min(0.24 * depth, max(2.4 * t, 0.014))
    lip = max(lip, t + 1e-3)
    x1 = x0 + width
    z1 = z0 + depth
    # Optional two subtle outward stiffening beads along the back web (as on roll-formed galvanized C-purlins)
    if ribs and depth >= 0.06 and t <= 0.008:
        rb = min(0.55 * t, 0.0022)
        rw = 0.055 * depth
        za, zb = z0 + 0.30 * depth, z0 + 0.70 * depth
        web_outer = [
            (x0, z1),
            (x0, zb + rw), (x0 - rb, zb + 0.4 * rw), (x0 - rb, zb - 0.4 * rw), (x0, zb - rw),
            (x0, za + rw), (x0 - rb, za + 0.4 * rw), (x0 - rb, za - 0.4 * rw), (x0, za - rw),
        ]
    else:
        web_outer = [(x0, z1)]
    pts = [
        (x0, z0),
        (x1, z0),
        (x1, z0 + lip),
        (x1 - t, z0 + lip),
        (x1 - t, z0 + t),
        (x0 + t, z0 + t),
        (x0 + t, z1 - t),
        (x1 - t, z1 - t),
        (x1 - t, z1 - lip),
        (x1, z1 - lip),
        (x1, z1),
        *web_outer,
    ]
    return Polygon(pts)


def _add_platform(c: _Collect, width: float, total_len: float, pier_h: float, spacing: float,
                  include_joists: bool = True, deck_planks: bool = True) -> float:
    """Shared raised pier & timber deck platform for Phase 1 & Phase 2 A-frame cabins. Returns deck top elevation."""
    hw = width / 2.0
    bearer_h = 0.10
    joist_h = 0.08
    plank_h = 0.035
    z_bearer_top = pier_h + bearer_h
    z_joist_top = z_bearer_top + joist_h
    z_floor = z_joist_top + plank_h

    # Concrete pier grid (4 columns across for 6.3 m, rows every ~1.6 m along length)
    inset_x = min(0.22, 0.1 * width)
    inset_y = min(0.22, 0.1 * total_len)
    xs_p = _grid_positions(-hw + inset_x, hw - inset_x, 1.95, min_count=3)
    ys_p = _grid_positions(inset_y, total_len - inset_y, 1.65, min_count=3)
    for x in xs_p:
        for y in ys_p:
            _add_pier(c, float(x), float(y), pier_h)

    # Primary longitudinal bearers resting on piers (subdivided along y for crisp painter depth sorting)
    bw = 0.10
    for x in xs_p:
        _add_seg_box(c, ds.WOOD_DARK, float(x) - bw / 2, 0.04, pier_h,
                     float(x) + bw / 2, total_len - 0.04, z_bearer_top, piece="sill beams", max_x=2.0, max_y=1.6)

    # Perimeter rim fascia wrapping bearers + joists cleanly
    fascia_t = 0.045
    z_f0 = pier_h + 0.02
    z_f1 = z_floor - 0.005
    _add_seg_box(c, ds.WOOD_DARK, -hw, 0.0, z_f0, hw, fascia_t, z_f1, piece="fascia", max_x=1.6, max_y=1.6)
    _add_seg_box(c, ds.WOOD_DARK, -hw, total_len - fascia_t, z_f0, hw, total_len, z_f1, piece="fascia", max_x=1.6, max_y=1.6)
    _add_seg_box(c, ds.WOOD_DARK, -hw, fascia_t, z_f0, -hw + fascia_t, total_len - fascia_t, z_f1, piece="fascia", max_x=1.6, max_y=1.6)
    _add_seg_box(c, ds.WOOD_DARK, hw - fascia_t, fascia_t, z_f0, hw, total_len - fascia_t, z_f1, piece="fascia", max_x=1.6, max_y=1.6)

    # Transverse floor joists at *spacing* + central longitudinal stiffening joist
    if include_joists:
        jw = 0.05
        ys_j = _grid_positions(fascia_t + jw / 2, total_len - fascia_t - jw / 2, spacing, min_count=3)
        for y in ys_j:
            _add_seg_box(c, ds.WOOD, -hw + fascia_t, float(y) - jw / 2, z_bearer_top,
                         hw - fascia_t, float(y) + jw / 2, z_joist_top, piece="floor joists", max_x=1.6, max_y=1.6)
        _add_seg_box(c, ds.WOOD, -jw / 2, fascia_t, z_bearer_top,
                     jw / 2, total_len - fascia_t, z_joist_top, piece="floor joists", max_x=1.6, max_y=1.6)

    # Timber decking planks running across x (board segments along x prevent long-triangle z-sorting over piers)
    if deck_planks:
        plank_pitch = 0.16
        gap = 0.012
        n_planks = max(4, int(round(total_len / plank_pitch)))
        step = total_len / n_planks
        pw = max(0.04, step - gap)
        nx = max(2, int(math.ceil(width / 1.4)))
        xs_b = np.linspace(-hw, hw, nx + 1)
        for i in range(n_planks):
            y0 = i * step + 0.5 * (step - pw)
            for ix in range(nx):
                c.add(sw.TIMBER_LIGHT, *_box(float(xs_b[ix]), y0, z_joist_top, float(xs_b[ix + 1]), y0 + pw, z_floor),
                      piece="decking")

    return z_floor


# =========================================================================== 1. A-Frame Cabin (Frame Stage)
@_batched
def _aframe_frame(c: _Collect, v: dict):
    W, L, H = v["width"], v["length"], v["peak_height"]
    deck_d, sp, pier_h = v["deck_depth"], v["spacing"], v["pier_height"]
    hw = W / 2.0
    total_len = deck_d + L

    z_floor = _add_platform(c, W, total_len, pier_h, sp, include_joists=True, deck_planks=True)
    z_peak = max(H, z_floor + 1.4)
    rise = z_peak - z_floor
    slope = math.hypot(hw, rise)

    # Outer and inner A-frame rafter envelope
    rafter_d = min(0.15, 0.05 * slope)
    rafter_t = 0.075
    outer_tri = _triangle_xz(hw, z_floor, z_peak)
    inner_tri, _ihw, inner_peak = _inset_triangle(hw, z_floor, z_peak, rafter_d)
    chevron = outer_tri.difference(inner_tri)

    # Bottom sole plates along cabin sides anchoring rafter feet
    sole_w, sole_h = 0.11, 0.055
    for sx in (-1.0, 1.0):
        x0 = sx * (hw - sole_w) if sx > 0 else -hw
        _add_seg_box(c, ds.WOOD_DARK, x0, deck_d, z_floor, x0 + sole_w, total_len, z_floor + sole_h,
                     piece="sill beams", max_x=1.5, max_y=1.5)

    # Collar tie heights (main loft beam + upper apex tie)
    z_loft = z_floor + min(2.60, 0.44 * rise)
    z_loft = min(z_loft, inner_peak - 0.55)
    collar_h = min(0.16, 0.06 * rise)
    z_upper = z_floor + 0.78 * rise
    upper_h = min(0.11, 0.05 * rise)

    # Paired sloping rafters + horizontal collar ties at every spacing along cabin length
    ys_r = _grid_positions(deck_d + rafter_t / 2, total_len - rafter_t / 2, sp, min_count=3)
    loft_band = outer_tri.intersection(box(-hw, z_loft - collar_h, hw, z_loft))
    loft_tie = loft_band.intersection(inner_tri.buffer(0.02))
    upper_tie = None
    if inner_peak - z_upper > upper_h + 0.15:
        upper_tie = outer_tri.intersection(box(-hw, z_upper - upper_h, hw, z_upper)).intersection(inner_tri.buffer(0.02))

    for y in ys_r:
        ya, yb = float(y) - rafter_t / 2, float(y) + rafter_t / 2
        _add_front(c, sw.TIMBER_LIGHT, chevron, ya, yb, piece="rafters")
        _add_front(c, ds.WOOD, loft_tie, ya + 0.008, yb - 0.008, piece="collar ties")
        if upper_tie is not None and not upper_tie.is_empty:
            _add_front(c, ds.WOOD, upper_tie, ya + 0.012, yb - 0.012, piece="collar ties")

    # Longitudinal loft-level ledger/edge beams along both sides under the collar ties
    hw_loft = hw * (z_peak - z_loft) / rise
    led_w, led_h = 0.09, 0.14
    for sx in (-1.0, 1.0):
        lx = sx * max(0.2, hw_loft - rafter_d * slope / rise - led_w / 2)
        _add_seg_box(c, ds.WOOD_DARK, lx - led_w / 2, deck_d, z_loft - collar_h - led_h + 0.04,
                     lx + led_w / 2, total_len, z_loft - collar_h + 0.04, piece="collar ties", max_x=1.5, max_y=1.5)

    # Continuous ridge beam tucked right under the rafter apex
    ridge_w = 0.08
    ridge_h = min(0.22, 0.12 * rise)
    _add_seg_box(c, ds.WOOD_DARK, -ridge_w / 2, deck_d, z_peak - ridge_h - 0.06,
                 ridge_w / 2, total_len, z_peak - 0.06, piece="ridge beam", max_x=1.5, max_y=1.5)

    # Horizontal roof purlins running along both slopes (outside the rafters)
    n_purlins = max(3, min(8, int(round(slope / 1.15))))
    pw, pd = 0.06, 0.045  # width along slope, depth outward
    for side in (-1.0, 1.0):
        tx, tz = -side * hw / slope, rise / slope
        nx, nz = side * rise / slope, hw / slope
        for i in range(1, n_purlins + 1):
            frac = i / (n_purlins + 0.6)
            s_pos = frac * slope
            px = side * hw + s_pos * tx + (pd / 2 - 0.006) * nx
            pz = z_floor + s_pos * tz + (pd / 2 - 0.006) * nz
            cx = np.array([px, pz])
            t_vec = np.array([tx, tz])
            n_vec = np.array([nx, nz])
            corners = [
                tuple(cx - 0.5 * pw * t_vec - 0.5 * pd * n_vec),
                tuple(cx + 0.5 * pw * t_vec - 0.5 * pd * n_vec),
                tuple(cx + 0.5 * pw * t_vec + 0.5 * pd * n_vec),
                tuple(cx - 0.5 * pw * t_vec + 0.5 * pd * n_vec),
            ]
            _add_front(c, ds.WOOD, Polygon(corners), deck_d, total_len, piece="purlins", max_y=1.5)


# =========================================================================== 2. A-Frame Cabin (Finished)
@_batched
def _aframe_cabin(c: _Collect, v: dict):
    W, L, H = v["width"], v["length"], v["peak_height"]
    deck_d, pier_h = v["deck_depth"], v["pier_height"]
    hw = W / 2.0
    total_len = deck_d + L

    z_floor = _add_platform(c, W, total_len, pier_h, spacing=0.61, include_joists=False, deck_planks=True)
    z_peak = max(H, z_floor + 1.4)
    rise = z_peak - z_floor
    slope = math.hypot(hw, rise)

    # Eave overhang along y (staying >= 0 when deck_depth == 0)
    ov_front = min(0.20, deck_d) if deck_d > 0.0 else 0.0
    ov_rear = 0.20
    y_roof_0 = deck_d - ov_front
    y_roof_1 = total_len + ov_rear
    roof_len = y_roof_1 - y_roof_0

    # Roof geometry: matte black standing-seam metal outer shell split cleanly into ~0.52 m sheet pans
    z_eave = max(pier_h + 0.04, z_floor - 0.04)
    roof_t = min(0.085, 0.04 * slope)
    outer_roof = _triangle_xz(hw, z_eave, z_peak)
    inner_roof, _rhw, _rpk = _inset_triangle(hw, z_eave, z_peak, roof_t)
    roof_shell = outer_roof.difference(inner_roof)

    n_panels = max(4, int(round(roof_len / 0.52)))
    panel_ys = np.linspace(y_roof_0, y_roof_1, n_panels + 1)
    # Split roof shell vertically into 2 slope bands as well so no long diagonal roof triangles skew painter sorting
    z_mid = z_eave + 0.5 * (z_peak - z_eave)
    shell_lo = roof_shell.intersection(box(-hw - 0.2, z_eave - 0.05, hw + 0.2, z_mid))
    shell_hi = roof_shell.intersection(box(-hw - 0.2, z_mid, hw + 0.2, z_peak + 0.05))
    for ya, yb in zip(panel_ys[:-1], panel_ys[1:]):
        _add_front(c, sw.MATTE_BLACK, shell_lo, float(ya), float(yb), piece="standing seam roof")
        _add_front(c, sw.MATTE_BLACK, shell_hi, float(ya), float(yb), piece="standing seam roof")

    # Raised vertical standing-seam ribs along BOTH roof slopes (at every sheet seam)
    rib_h = 0.040
    rib_w = 0.032
    rib_outer = _triangle_xz(hw + rib_h * slope / rise, z_eave + 0.01, z_peak + rib_h * slope / hw)
    rib_poly = rib_outer.difference(outer_roof)
    rib_poly = rib_poly.intersection(box(-hw - 0.2, z_eave + 0.01, hw + 0.2, z_peak - 0.015))
    rib_lo = rib_poly.intersection(box(-hw - 0.2, z_eave, hw + 0.2, z_mid))
    rib_hi = rib_poly.intersection(box(-hw - 0.2, z_mid, hw + 0.2, z_peak))
    seam_ys = np.linspace(y_roof_0 + 0.06, y_roof_1 - 0.06, n_panels + 1)
    for y in seam_ys:
        _add_front(c, ds.DARK, rib_lo, float(y) - rib_w / 2, float(y) + rib_w / 2, piece="standing seams")
        _add_front(c, ds.DARK, rib_hi, float(y) - rib_w / 2, float(y) + rib_w / 2, piece="standing seams")

    # Crisp folded ridge cap along the apex
    cap_drop = min(0.18, 0.08 * rise)
    cap_half = hw * (cap_drop / rise) + 0.04
    cap_outer = _triangle_xz(cap_half + 0.032, z_peak - cap_drop, z_peak + 0.048)
    cap_inner = _triangle_xz(max(0.02, cap_half - 0.018), z_peak - cap_drop, z_peak - 0.005)
    cap_poly = cap_outer.difference(cap_inner)
    _add_front(c, ds.DARK, cap_poly, y_roof_0 - 0.01, y_roof_1 + 0.01, piece="ridge cap", max_y=1.2)

    # Warm timber gable trim & recessed soffit surround (strictly inside the black metal roof shell)
    trim_t = min(0.16, 0.06 * slope)
    trim_outer, _, _ = _inset_triangle(hw, z_floor, z_peak, roof_t + 0.012)
    inner_gable, ihw, inner_peak = _inset_triangle(hw, z_floor, z_peak, roof_t + trim_t)
    gable_ring = trim_outer.difference(inner_gable)
    _add_front(c, sw.TIMBER_LIGHT, gable_ring, y_roof_0 + 0.02, deck_d + 0.22, piece="gable trim")
    _add_front(c, sw.TIMBER_LIGHT, gable_ring, total_len - 0.22, y_roof_1 - 0.02, piece="gable trim")

    # Interior warm timber loft floor slab (recessed deep inside cabin)
    inner_rise = max(inner_peak - z_floor, 0.5)
    z_transom = z_floor + min(2.35, 0.48 * inner_rise)
    z_transom = min(z_transom, inner_peak - 0.35)
    if L >= 2.6 and z_transom - z_floor >= 1.5:
        loft_slab = inner_gable.intersection(box(-ihw, z_transom - 0.14, ihw, z_transom))
        _add_front(c, ds.WOOD, loft_slab, deck_d + 0.45 * L, total_len - 0.22, piece="interior lining", max_y=1.4)

    # Recessed glazed front & rear gable walls:
    # Build mullions/frames cleanly first, then subtract them from inner_gable so glass panes NEVER overlap timber!
    mull = 0.085
    mull_d = 0.095
    glass_d = 0.024
    hw_trans = ihw * max(0.05, (inner_peak - z_transom) / inner_rise)
    door_w = min(1.80, 1.15 * hw_trans)
    z_upper = z_transom + 0.54 * (inner_peak - z_transom)
    has_upper = (inner_peak - z_transom) > 1.25

    def add_gable_glazing(y_center: float, front_face: bool):
        y0, y1 = y_center - mull_d / 2, y_center + mull_d / 2
        frame_pieces = []

        # Main horizontal transom beam + bottom threshold sill
        transom_bar = inner_gable.intersection(box(-ihw, z_transom - 0.095, ihw, z_transom + 0.03))
        sill_bar = inner_gable.intersection(box(-ihw, z_floor, ihw, z_floor + 0.06))
        _add_front(c, ds.WOOD, transom_bar, y0, y1, piece="window frames")
        _add_front(c, ds.WOOD_DARK, sill_bar, y0 - 0.01, y1 + 0.01, piece="window frames")
        frame_pieces += [transom_bar, sill_bar]

        # Upper horizontal transom + central vertical loft mullion
        if has_upper:
            up_bar = inner_gable.intersection(box(-ihw, z_upper - mull / 2, ihw, z_upper + mull / 2))
            mid_bar = inner_gable.intersection(box(-mull / 2, z_transom, mull / 2, z_upper))
            _add_front(c, ds.WOOD, up_bar, y0, y1, piece="window frames")
            _add_front(c, ds.WOOD, mid_bar, y0, y1, piece="window frames")
            frame_pieces += [up_bar, mid_bar]
        else:
            mid_bar = inner_gable.intersection(box(-mull / 2, z_transom, mull / 2, inner_peak))
            _add_front(c, ds.WOOD, mid_bar, y0, y1, piece="window frames")
            frame_pieces.append(mid_bar)

        # Ground-level double French door jambs
        for x_j in (-door_w / 2, door_w / 2):
            jamb = inner_gable.intersection(box(x_j - mull / 2, z_floor, x_j + mull / 2, z_transom))
            _add_front(c, ds.WOOD, jamb, y0, y1, piece="window frames")
            frame_pieces.append(jamb)

        # Double French door leaves: outer stiles, central meeting stiles, top/bottom rails
        leaf_rail = 0.10
        for side in (-1.0, 1.0):
            xa = 0.008 if side > 0 else -door_w / 2 + mull / 2
            xb = door_w / 2 - mull / 2 if side > 0 else -0.008
            if xb - xa > 0.18:
                st = 0.065
                leaf_box = box(xa, z_floor + 0.055, xb, z_transom - 0.095)
                leaf_hole = box(xa + st, z_floor + 0.055 + leaf_rail, xb - st, z_transom - 0.095 - st)
                leaf_frame = inner_gable.intersection(leaf_box.difference(leaf_hole))
                _add_front(c, sw.TIMBER_LIGHT, leaf_frame, y0 + 0.008, y1 - 0.008, piece="door frames")
                frame_pieces.append(leaf_frame)
        # Central gap strip between the two French doors
        center_gap = inner_gable.intersection(box(-0.012, z_floor + 0.055, 0.012, z_transom - 0.095))
        frame_pieces.append(center_gap)

        # Door handles on front French doors
        if front_face and door_w > 0.7:
            zh = z_floor + min(1.02, 0.48 * (z_transom - z_floor))
            for sx in (-1.0, 1.0):
                hx = sx * 0.055
                c.add(ds.BRASS, *_box(hx - 0.012, y0 - 0.028, zh - 0.08, hx + 0.012, y0 + 0.006, zh + 0.08),
                      piece="hardware")

        # Flanking vertical window mullions (when cabin is wide enough)
        if ihw - door_w / 2 > 0.95:
            x_flank = 0.5 * (door_w / 2 + hw_trans)
            for sx in (-1.0, 1.0):
                xf = sx * x_flank
                flank = inner_gable.intersection(box(xf - mull / 2, z_floor, xf + mull / 2, z_transom))
                _add_front(c, ds.WOOD, flank, y0, y1, piece="window frames")
                frame_pieces.append(flank)

        # Clean non-overlapping glass panes recessed inside every bay (inner_gable minus mullions/frames)
        # Small miter buffer closes hairline seams between adjacent frame bars so no degenerate sliver panes form
        used = shapely.unary_union([g for g in frame_pieces if not g.is_empty]).buffer(0.002, join_style=2)
        panes = shapely.make_valid(inner_gable.difference(used)).buffer(0)
        g_shift = 0.012 if front_face else -0.012
        for poly in _polygons(panes, 1e-4):
            c.add(ds.GLASS, *ds.front_profile(poly, y_center + g_shift - glass_d / 2,
                                              y_center + g_shift + glass_d / 2), piece="glazing")

    add_gable_glazing(deck_d + 0.14, front_face=True)
    add_gable_glazing(total_len - 0.14, front_face=False)


# =========================================================================== 3. A-Frame Structural Truss
@_batched
def _aframe_truss(c: _Collect, v: dict):
    W, H, z_col_req, md = v["width"], v["peak_height"], v["collar_height"], v["member_depth"]
    hw = W / 2.0
    mw = max(0.045, 0.5 * md)  # thickness along y
    d = min(md, 0.18 * hw, 0.18 * H)

    # Bottom chord (z = 0 .. d)
    c.add(sw.GALV_STEEL, *_box(-hw, 0.0, 0.0, hw, mw, d), piece="bottom chord")

    # Left & right sloping rafters meeting cleanly at peak (0, H) and resting on base z = 0
    outer_tri = _triangle_xz(hw, 0.0, H)
    inner_tri, _ihw, inner_peak = _inset_triangle(hw, 0.0, H, d)
    chevron = outer_tri.difference(inner_tri).intersection(box(-hw, d * 0.5, hw, H))
    _add_front(c, sw.GALV_STEEL, chevron, 0.0, mw, piece="rafters")

    # Collar tie safely clamped between bottom chord and apex
    z_col = min(max(z_col_req, d + 0.25), max(d + 0.26, inner_peak - 0.30))
    if inner_peak - z_col > 0.22 and z_col - d > 0.15:
        ct_h = min(d, 0.4 * (z_col - d))
        collar_poly = outer_tri.intersection(box(-hw, z_col - ct_h, hw, z_col)).intersection(inner_tri.buffer(0.01))
        _add_front(c, sw.GALV_STEEL, collar_poly, 0.004, mw - 0.004, piece="collar tie")

    # Steel gusset plates on front & back faces at apex, heels, and collar-tie joints
    gt = 0.010
    gp_size = min(0.36, max(0.18, 2.0 * d))
    apex_plate = outer_tri.intersection(box(-gp_size, H - 1.6 * gp_size, gp_size, H - 0.01))
    heel_l = outer_tri.intersection(box(-hw + 0.01, 0.005, -hw + 1.5 * gp_size, 1.2 * gp_size))
    heel_r = outer_tri.intersection(box(hw - 1.5 * gp_size, 0.005, hw - 0.01, 1.2 * gp_size))
    plates = [apex_plate, heel_l, heel_r]
    if inner_peak - z_col > 0.22 and z_col - d > 0.15:
        x_col = hw * (H - z_col) / H
        for sx in (-1.0, 1.0):
            cx = sx * max(0.05, x_col - 0.35 * gp_size)
            plates.append(outer_tri.intersection(box(cx - 0.55 * gp_size, z_col - 0.85 * gp_size,
                                                     cx + 0.55 * gp_size, z_col + 0.55 * gp_size)))
    for pl in plates:
        _add_front(c, ds.DARK, pl, -gt, 0.0, piece="gusset plates")
        _add_front(c, ds.DARK, pl, mw, mw + gt, piece="gusset plates")


# =========================================================================== 4. Galvanized C-Purlin (2"x4")
@_batched
def _steel_cpurlin(c: _Collect, v: dict):
    L, D, W, t = v["length"], v["depth"], v["width"], v["thick"]
    poly = _cpurlin_profile(W, D, t, x0=-W / 2.0, z0=0.0, ribs=True)
    _add_front(c, sw.GALV_STEEL, poly, 0.0, L, piece="C-purlin")


# =========================================================================== 5. Hollow Steel Section (1.5"x3")
@_batched
def _steel_hollow(c: _Collect, v: dict):
    L, D, W = v["length"], v["depth"], v["width"]
    t = min(0.003, 0.14 * min(W, D))
    outer = box(-W / 2.0, 0.0, W / 2.0, D)
    inner = box(-W / 2.0 + t, t, W / 2.0 - t, D - t)
    _add_front(c, sw.GALV_STEEL, outer.difference(inner), 0.0, L, piece="hollow steel")


# =========================================================================== 6. Raised Pier & Joist Frame
@_batched
def _pier_deck_grid(c: _Collect, v: dict):
    W, L, sp, pier_h = v["width"], v["length"], v["spacing"], v["pier_height"]
    hw = W / 2.0

    # Standard Malaysian framing member sizes: 2"x4" C-purlin primary bearers + 1.5"x3" hollow steel joists
    cp_w, cp_d, cp_t = 0.050, 0.100, 0.003
    hs_w, hs_d = 0.038, 0.075
    plate_h = 0.012
    z_bp = pier_h + plate_h
    z_cp_top = z_bp + cp_d
    z_hs_top = z_cp_top + hs_d

    # Concrete piers on a structural grid (matching the 6x10 handwritten plan: ~1.5 m pier grid)
    inset_x = min(0.16, 0.08 * W)
    inset_y = min(0.16, 0.08 * L)
    xs_b = _grid_positions(-hw + inset_x, hw - inset_x, 1.45, min_count=3)
    ys_p = _grid_positions(inset_y, L - inset_y, 1.55, min_count=3)
    for x in xs_b:
        for y in ys_p:
            _add_pier(c, float(x), float(y), pier_h, shaft=0.18, foot=0.26)
            c.add(ds.DARK, *_box(float(x) - 0.07, float(y) - 0.07, pier_h,
                                 float(x) + 0.07, float(y) + 0.07, z_bp), piece="base plates")

    # Primary 2"x4" galvanized C-purlin bearers running along y over every pier column
    for x in xs_b:
        prof = _cpurlin_profile(cp_w, cp_d, cp_t, x0=float(x) - cp_w / 2, z0=z_bp, ribs=False)
        _add_front(c, sw.GALV_STEEL, prof, 0.0, L, piece="C-purlin bearers", max_y=1.6)

    # Front and rear perimeter 2"x4" rim beams tying the bearer ends together
    for y_rim in (cp_w / 2, L - cp_w / 2):
        _add_seg_box(c, sw.GALV_STEEL, -hw, y_rim - cp_w / 2, z_bp, hw, y_rim + cp_w / 2, z_cp_top,
                     piece="C-purlin bearers", max_x=1.6, max_y=1.6)

    # Secondary 1.5"x3" hollow steel joists running across x at *spacing* (2 ft = 0.61 m)
    ys_j = _grid_positions(hs_w / 2, L - hs_w / 2, sp, min_count=3)
    for y in ys_j:
        _add_seg_box(c, ds.STEEL, -hw, float(y) - hs_w / 2, z_cp_top, hw, float(y) + hs_w / 2, z_hs_top,
                     piece="steel joists", max_x=1.6, max_y=1.6)

    # Left and right longitudinal edge channels capping the secondary joist ends
    for sx in (-1.0, 1.0):
        x0 = -hw if sx < 0 else hw - hs_w
        _add_seg_box(c, ds.STEEL, x0, hs_w, z_cp_top, x0 + hs_w, L - hs_w, z_hs_top,
                     piece="steel joists", max_x=1.6, max_y=1.6)


# =========================================================================== registration
DESIGNS = (
    ds.Design(
        "aframe_frame", KIND, "A-Frame Cabin (Frame Stage)", "ground",
        "Phase 1 timber & steel A-frame cabin on concrete piers: sill beams, floor joists, planked front deck, "
        "paired rafters at spacing, loft collar ties, ridge beam and roof purlins",
        (
            _P("width", "Base width", 6.3, 3.0, 12.0, 0.1),
            _P("length", "Cabin length", 6.3, 3.0, 18.0, 0.1),
            _P("peak_height", "Peak height", 7.4, 3.5, 12.0, 0.1),
            _P("deck_depth", "Front deck", 2.6, 0.0, 5.0, 0.1),
            _P("spacing", "Frame spacing", 0.61, 0.4, 1.5, 0.05),
            _P("pier_height", "Pier height", 0.45, 0.2, 1.5, 0.05),
        ),
    ),
    ds.Design(
        "aframe_cabin", KIND, "A-Frame Cabin (Finished)", "ground",
        "Finished A-frame cabin on piers with raised timber front deck, matte black standing-seam metal roof with "
        "raised ribs, warm timber gable trim, double French doors and upper triangular loft window",
        (
            _P("width", "Base width", 6.3, 3.0, 12.0, 0.1),
            _P("length", "Cabin length", 6.3, 3.0, 18.0, 0.1),
            _P("peak_height", "Peak height", 7.4, 3.5, 12.0, 0.1),
            _P("deck_depth", "Front deck", 2.6, 0.0, 5.0, 0.1),
            _P("pier_height", "Pier height", 0.45, 0.2, 1.5, 0.05),
        ),
    ),
    ds.Design(
        "aframe_truss", KIND, "A-Frame Structural Truss", "ground",
        "Standalone galvanized steel A-frame roof truss with rafters, bottom chord, collar tie and gusset plates",
        (
            _P("width", "Span width", 6.3, 2.4, 12.0, 0.1),
            _P("peak_height", "Peak height", 7.4, 2.5, 12.0, 0.1),
            _P("collar_height", "Collar tie height", 3.0, 1.8, 6.0, 0.1),
            _P("member_depth", "Member depth", 0.10, 0.05, 0.25, 0.01),
        ),
    ),
    ds.Design(
        "steel_cpurlin", KIND, 'Galvanized C-Purlin (2"x4")', "ground",
        "Cold-formed galvanized steel lipped C-purlin channel with return lips and web stiffening ribs",
        (
            _P("length", "Length", 6.0, 1.0, 12.0, 0.5),
            _P("depth", "Web depth", 0.10, 0.05, 0.30, 0.01),
            _P("width", "Flange width", 0.05, 0.03, 0.15, 0.005, decimals=3),
            _P("thick", "Wall thickness", 0.003, 0.002, 0.01, 0.001, decimals=3),
        ),
    ),
    ds.Design(
        "steel_hollow", KIND, 'Hollow Steel Section (1.5"x3")', "ground",
        "Galvanized rectangular hollow steel section (RHS) for secondary floor joists, wall framing and purlins",
        (
            _P("length", "Length", 6.0, 1.0, 12.0, 0.5),
            _P("depth", "Depth", 0.075, 0.025, 0.20, 0.005, decimals=3),
            _P("width", "Width", 0.038, 0.025, 0.15, 0.005, decimals=3),
        ),
    ),
    ds.Design(
        "pier_deck_grid", KIND, "Raised Pier & Joist Frame", "ground",
        'Raised concrete pier foundation with 2"x4" galvanized C-purlin bearers and 1.5"x3" hollow steel joists '
        "at 2-ft spacing",
        (
            _P("width", "Width", 6.0, 2.0, 15.0, 0.5),
            _P("length", "Length", 6.0, 2.0, 20.0, 0.5),
            _P("spacing", "Joist spacing", 0.61, 0.4, 1.5, 0.05),
            _P("pier_height", "Pier height", 0.45, 0.2, 1.5, 0.05),
        ),
    ),
)

BUILDERS = {
    "aframe_frame": _aframe_frame,
    "aframe_cabin": _aframe_cabin,
    "aframe_truss": _aframe_truss,
    "steel_cpurlin": _steel_cpurlin,
    "steel_hollow": _steel_hollow,
    "pier_deck_grid": _pier_deck_grid,
}

sw.register(DESIGNS, BUILDERS)
