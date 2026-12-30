"""Finding doors and windows (gaps in the walls) and marking exterior walls.

Given the square walls from :mod:`~postterra_sketchmapper.planpic.walls`, the straightened picture, its stroke mask,
its outside mask and the current pixel-to-metre scale, :func:`find_openings` finds two kinds of wall gaps:

1. Collinear gaps between two walls on the same line (0.45 to 3.0 m wide).
2. End-to-face gaps between a free wall end and the face of a perpendicular wall ahead of it (0.45 to 2.1 m wide,
   covering standard doors even when the guessed wall-thickness scale overstates pixel sizes slightly).

It also marks each wall's ``exterior`` flag (outside on one side, building on the other). An exterior gap with a
quarter-circle door swing arc stays a ``"door"`` even when a thin threshold line crosses the wall band; otherwise an
exterior gap with something drawn across at least 25 % of its length inside the wall band (glazing lines or a dark
window cut) is a ``"window"``; every other gap is a ``"door"``. What is outside is judged from the closed outline of
the walls with their gaps: when the front door is a plain gap in a line plan, the paper inside runs on into the paper
outside and the picture's own outside mask covers the rooms too. No Qt here.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import Polygon

from .model import Opening, Scale, Wall, _polys

# Gap geometry limits (metres, evaluated at detection-time scale)
COLLINEAR_MIN_M = 0.45
COLLINEAR_MAX_M = 3.0
BAR_GAP_MAX_M = 4.5              # ... and this with a dark window drawn in it as a thick bar
BAR_MIN_SHARE = 0.6              # the bar fills at least this share of its gap
END_TO_FACE_MIN_M = 0.45
END_TO_FACE_MAX_M = 2.6          # allows ~1.0-1.6 m doors even when guessed wall-thickness scale runs ~1.6x high
CORNER_GAP_MAX_M = 1.6           # max leg length of an exterior L-corner opening (corner window / cutaway balcony)

# Wall alignment and exterior probing (multiples of typical thickness T)
COLLINEAR_TOL_T = 0.6            # two walls share a line when their centre lines are within this * T
THICK_RATIO_MAX = 1.8            # collinear walls pair up when their thicknesses are within this factor
TOUCH_TOL_T = 0.6                # a wall end within this * T of a perpendicular wall is already joined, not free
OUTSIDE_PROBE_T = 1.5            # immediate outside probe distance (from wall face)
OUTSIDE_FACADE_T = 7.0           # max march distance across a render's white exterior wall side to reach outside
BAR_FACADE_T = 16.0              # ... in front of a dark window drawn as a thick bar
OUTSIDE_SHARE = 0.5              # fraction of sample rays that must reach outside for a side to count as outside
OUTSIDE_SAMPLES = 15

# Window vs door classification
WINDOW_DRAWN_SHARE = 0.25        # fraction of the gap's length with drawn pixels inside the wall band
DARK_PAGE = 100.0                # a page darker than this: its blurred edge is dark too, and no drawing either
DARK_EDGE_T = 0.35               # ... this * T wide
WINDOW_DARK_DELTA = 30.0         # grey levels darker than the adjacent room floor to count as drawn
DOOR_SWING_OUTSIDE_PAPER = 180.0 # outside grey level at or above which out-swinging exterior doors are checked
DOOR_SWING_ANGLES = 20           # number of angle samples along the quarter-circle swing arc
DOOR_SWING_INNER_MAX = 0.35      # max hit share on the 0.55*R interior control ring (rejects solid fills)
DOOR_SWING_ARC_STRONG = 0.65     # arc hit share that confirms a door swing on its own
DOOR_SWING_ARC_WITH_LEAF = 0.45  # arc hit share that confirms a door swing together with a door leaf
DOOR_SWING_LEAF_MIN = 0.45       # perpendicular door-leaf hit share required with DOOR_SWING_ARC_WITH_LEAF


def find_openings(
    walls: list[Wall],
    rgb: np.ndarray,
    mask: np.ndarray,
    outside: np.ndarray,
    scale: Scale,
) -> list[Opening]:
    """Find doors and windows in ``walls`` and update each wall's ``exterior`` flag in place."""
    if not walls:
        return []
    arr = np.asarray(rgb, dtype=np.float64)
    gray = arr.mean(axis=2) if arr.ndim == 3 else arr
    mask_b = np.asarray(mask, dtype=bool)
    out_b = np.asarray(outside, dtype=bool)
    T = float(np.median([w.thickness for w in walls])) or 1.0
    wall_map = _rasterise_walls(walls, mask_b.shape)

    openings: list[Opening] = []
    barred: list[Opening] = []  # the ones a dark window is drawn in
    used_ends: set[tuple[int, str]] = set()
    id_of = {id(w): idx for idx, w in enumerate(walls)}

    # 1. Collinear gaps
    for horiz in (True, False):
        group = [w for w in walls if w.horizontal == horiz]
        perp = [w for w in walls if w.horizontal != horiz]
        sc = scale.sx if horiz else scale.sy
        collinear_tol = COLLINEAR_TOL_T * T
        bars: list[Wall] = []

        # Sort by perpendicular position then start along the line.
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                pa = a.y0 if horiz else a.x0
                pb = b.y0 if horiz else b.x0
                if abs(pa - pb) > collinear_tol:
                    continue
                if max(a.thickness, b.thickness) > THICK_RATIO_MAX * min(a.thickness, b.thickness):
                    continue
                a0, a1 = (a.x0, a.x1) if horiz else (a.y0, a.y1)
                b0, b1 = (b.x0, b.x1) if horiz else (b.y0, b.y1)
                if a0 > b0:
                    a, b, a0, a1, b0, b1 = b, a, b0, b1, a0, a1
                gap = b0 - a1
                gap_m = gap * sc
                if not (COLLINEAR_MIN_M <= gap_m <= BAR_GAP_MAX_M):
                    continue
                pos = 0.5 * (pa + pb)
                th = 0.5 * (a.thickness + b.thickness)
                bar = _window_bar(a, b, group, horiz, pos, a1, b0)
                if bar is None and gap_m > COLLINEAR_MAX_M:
                    continue
                if _collinear_blocked(a, b, group, perp, horiz, pos, a1, b0, collinear_tol):
                    continue
                op = _gap(horiz, pos, a1, b0, th)
                if not _overlaps_existing(op, openings, T):
                    openings.append(op)
                    if bar is not None:
                        bars.append(bar)
                        barred.append(op)
                    used_ends.add((id_of[id(a)], "hi"))
                    used_ends.add((id_of[id(b)], "lo"))
        for bar in bars:  # the window itself, not a wall
            if any(w is bar for w in walls):
                walls[:] = [w for w in walls if w is not bar]
    wall_map = _rasterise_walls(walls, mask_b.shape)

    # 2. End-to-face gaps (free wall ends facing a perpendicular wall)
    touch = TOUCH_TOL_T * T
    for horiz in (True, False):
        same = [w for w in walls if w.horizontal == horiz]
        perp = [w for w in walls if w.horizontal != horiz]
        sc = scale.sx if horiz else scale.sy
        collinear_tol = COLLINEAR_TOL_T * T

        for w in same:
            wid = id_of[id(w)]
            pos = w.y0 if horiz else w.x0
            w0, w1 = (w.x0, w.x1) if horiz else (w.y0, w.y1)
            for side, end in (("lo", w0), ("hi", w1)):
                if (wid, side) in used_ends:
                    continue
                if _end_touches_perp(horiz, pos, end, w.thickness, perp, touch):
                    continue
                best = None
                for p in perp:
                    pp = p.x0 if horiz else p.y0
                    p0, p1 = (p.y0, p.y1) if horiz else (p.x0, p.x1)
                    if not (p0 - p.thickness / 2.0 - touch <= pos <= p1 + p.thickness / 2.0 + touch):
                        continue
                    face = (pp + p.thickness / 2.0) if side == "lo" else (pp - p.thickness / 2.0)
                    gap = (end - face) if side == "lo" else (face - end)
                    if gap > 0 and (best is None or gap < best[0]):
                        best = (gap, face, p)
                if best is None:
                    continue
                gap, face, far = best
                gap_m = gap * sc
                if not (END_TO_FACE_MIN_M <= gap_m <= END_TO_FACE_MAX_M):
                    continue
                g0, g1 = (face, end) if side == "lo" else (end, face)
                if _span_has_collinear_wall(w, same, horiz, pos, g0, g1, collinear_tol,
                                            0.5 * far.thickness + touch + 2.0):
                    continue
                op = _gap(horiz, pos, g0, g1, w.thickness)
                if not _overlaps_existing(op, openings, T):
                    openings.append(op)
                    used_ends.add((wid, side))

    outside_b = closed_outside(walls, openings, out_b)
    _mark_exterior(walls, outside_b, wall_map, T)

    # 3. Exterior L-corner gaps (corner windows / cutaway balcony corners where two perpendicular walls stop short)
    along_walls = len(openings)
    hor_all = [w for w in walls if w.horizontal]
    ver_all = [w for w in walls if not w.horizontal]
    ver_ends = [(id_of[id(v)], v, side, y) for v in ver_all for side, y in (("lo", v.y0), ("hi", v.y1))
                if not _end_touches_perp(False, v.x0, y, v.thickness, hor_all, touch)]
    for h in hor_all:
        hid = id_of[id(h)]
        for h_side, hx in (("lo", h.x0), ("hi", h.x1)):
            if (hid, h_side) in used_ends or _end_touches_perp(True, h.y0, hx, h.thickness, ver_all, touch):
                continue
            for vid, v, v_side, vy in ver_ends:
                if not (h.exterior or v.exterior) or (vid, v_side) in used_ends:
                    continue
                dx = (hx - v.x0) if h_side == "lo" else (v.x0 - hx)
                dy = (vy - h.y0) if v_side == "lo" else (h.y0 - vy)
                if not (END_TO_FACE_MIN_M <= dx * scale.sx <= CORNER_GAP_MAX_M
                        and END_TO_FACE_MIN_M <= dy * scale.sy <= CORNER_GAP_MAX_M):
                    continue
                hx0, hx1 = (v.x0, hx) if h_side == "lo" else (hx, v.x0)
                vy0, vy1 = (h.y0, vy) if v_side == "lo" else (vy, h.y0)
                if _span_has_collinear_wall(h, hor_all, True, h.y0, hx0, hx1, COLLINEAR_TOL_T * T):
                    continue
                if _span_has_collinear_wall(v, ver_all, False, v.x0, vy0, vy1, COLLINEAR_TOL_T * T):
                    continue
                op_h = _gap(True, h.y0, hx0, hx1, h.thickness)
                op_v = _gap(False, v.x0, vy0, vy1, v.thickness)
                if not _overlaps_existing(op_h, openings, T):
                    openings.append(op_h)
                    used_ends.add((hid, h_side))
                if not _overlaps_existing(op_v, openings, T):
                    openings.append(op_v)
                    used_ends.add((vid, v_side))

    if len(openings) > along_walls:  # the corners close the outline further
        outside_b = closed_outside(walls, openings, out_b)
        _mark_exterior(walls, outside_b, wall_map, T)
    page = out_b
    if out_b.any() and float(np.median(gray[out_b])) < DARK_PAGE:
        page = ndimage.binary_dilation(out_b, iterations=max(1, int(round(DARK_EDGE_T * T))))
    for op in openings:
        _classify(op, gray, mask_b, outside_b, wall_map, T, page,
                  BAR_FACADE_T if any(op is o for o in barred) else OUTSIDE_FACADE_T)
    return openings


def closed_outside(walls: list[Wall], openings: list[Opening], outside: np.ndarray) -> np.ndarray:
    """The outside mask without the part inside the closed outline of the walls and openings."""
    bodies = [w.polygon() for w in walls] + [o.polygon() for o in openings]
    filled = shapely.union_all([Polygon(p.exterior) for p in _polys(shapely.union_all(bodies))])
    inside = Image.new("L", (outside.shape[1], outside.shape[0]), 0)
    draw = ImageDraw.Draw(inside)
    for p in _polys(filled.buffer(-1.0, join_style="mitre")):  # not a pixel outside the walls' outer faces
        draw.polygon([(x, y) for x, y in p.exterior.coords], fill=1)
    return np.asarray(outside, dtype=bool) & (np.asarray(inside) == 0)


def _mark_exterior(walls: list[Wall], outside: np.ndarray, wall_map: np.ndarray, T: float) -> None:
    """Set each wall's ``exterior`` flag: outside on one side of it only."""
    for w in walls:
        o_neg, o_pos = _both_sides_outside(w.horizontal, w.y0 if w.horizontal else w.x0,
                                           w.x0 if w.horizontal else w.y0,
                                           w.x1 if w.horizontal else w.y1,
                                           w.thickness, outside, wall_map, T)
        w.exterior = o_neg != o_pos


def _rasterise_walls(walls: list[Wall], shape: tuple[int, int]) -> np.ndarray:
    """Boolean image of all wall bodies, used to stop outside-probing rays at walls."""
    h, wd = shape
    img = np.zeros((h, wd), dtype=bool)
    for w in walls:
        x0, y0, x1, y1 = w.polygon().bounds
        img[max(0, int(math.floor(y0))):min(h, int(math.ceil(y1))),
            max(0, int(math.floor(x0))):min(wd, int(math.ceil(x1)))] = True
    return img


def _side_outside(
    horiz: bool,
    pos: float,
    lo: float,
    hi: float,
    thick: float,
    sign: int,
    outside: np.ndarray,
    wall_map: np.ndarray,
    T: float,
    facade: float = OUTSIDE_FACADE_T,
) -> bool:
    """Whether moving in direction ``sign`` (-1 or +1) from a horizontal/vertical segment reaches ``outside``
    without crossing another wall."""
    h, wd = outside.shape
    span = hi - lo
    if span <= 1.0:
        return False
    pad = min(0.1 * span, 4.0)
    samples = np.linspace(lo + pad, hi - pad, OUTSIDE_SAMPLES)
    d_near = thick / 2.0 + OUTSIDE_PROBE_T * T
    d_start = max(1, int(math.ceil(thick / 2.0 + 2.0)))
    d_max = max(d_start + 1, int(math.ceil(thick / 2.0 + facade * T)))

    # Fast check at the standard 1.5 * T probe distance.
    c_near = int(round(pos + sign * d_near))
    if horiz:
        if c_near < 0 or c_near >= h:
            return True
        xs = np.clip(samples.astype(int), 0, wd - 1)
        if float(outside[c_near, xs].mean()) >= OUTSIDE_SHARE:
            return True
    else:
        if c_near < 0 or c_near >= wd:
            return True
        ys = np.clip(samples.astype(int), 0, h - 1)
        if float(outside[ys, c_near].mean()) >= OUTSIDE_SHARE:
            return True

    # March outward across a 3D render's white exterior wall side, stopping at any wall body.
    reached = 0
    for s in samples:
        si = int(round(s))
        if horiz:
            if not (0 <= si < wd):
                continue
            for d in range(d_start, d_max + 1):
                y = int(round(pos + sign * d))
                if y < 0 or y >= h:
                    reached += 1
                    break
                if outside[y, si]:
                    reached += 1
                    break
                if d > d_start + 3 and wall_map[y, si]:
                    break
        else:
            if not (0 <= si < h):
                continue
            for d in range(d_start, d_max + 1):
                x = int(round(pos + sign * d))
                if x < 0 or x >= wd:
                    reached += 1
                    break
                if outside[si, x]:
                    reached += 1
                    break
                if d > d_start + 3 and wall_map[si, x]:
                    break
    return reached >= OUTSIDE_SHARE * len(samples)


def _both_sides_outside(
    horiz: bool,
    pos: float,
    lo: float,
    hi: float,
    thick: float,
    outside: np.ndarray,
    wall_map: np.ndarray,
    T: float,
    facade: float = OUTSIDE_FACADE_T,
) -> tuple[bool, bool]:
    o_neg = _side_outside(horiz, pos, lo, hi, thick, -1, outside, wall_map, T, facade)
    o_pos = _side_outside(horiz, pos, lo, hi, thick, +1, outside, wall_map, T, facade)
    return o_neg, o_pos


def _window_bar(a: Wall, b: Wall, same: list[Wall], horiz: bool, pos: float, g0: float, g1: float) -> Wall | None:
    """The bar much thicker than the walls *a* and *b* that fills most of the gap between them without touching them:
    the dark glass of a window in a 3D render."""
    thick = max(a.thickness, b.thickness)
    for c in same:
        if c is a or c is b or c.thickness <= THICK_RATIO_MAX * thick:
            continue
        c0, c1, pc = (c.x0, c.x1, c.y0) if horiz else (c.y0, c.y1, c.x0)
        if abs(pc - pos) < 0.5 * (c.thickness + thick) and c0 > g0 + 2.0 and c1 < g1 - 2.0 \
                and c1 - c0 >= BAR_MIN_SHARE * (g1 - g0):
            return c
    return None


def _collinear_blocked(
    a: Wall,
    b: Wall,
    same: list[Wall],
    perp: list[Wall],
    horiz: bool,
    pos: float,
    g0: float,
    g1: float,
    tol: float,
) -> bool:
    """True when another wall of similar thickness sits in the collinear gap or a perpendicular wall crosses it."""
    max_ab = max(a.thickness, b.thickness)
    for c in same:
        if c is a or c is b:
            continue
        pc = c.y0 if horiz else c.x0
        if abs(pc - pos) > tol:
            continue
        c0, c1 = (c.x0, c.x1) if horiz else (c.y0, c.y1)
        if c1 > g0 + 2.0 and c0 < g1 - 2.0:
            # A much thicker isolated bar between two thinner exterior walls (e.g. dark glass cut in a 3D render)
            # is the window itself, not a wall splitting the gap.
            if c.thickness > THICK_RATIO_MAX * max_ab and c0 > g0 + 2.0 and c1 < g1 - 2.0:
                continue
            return True
    for p in perp:
        pp = p.x0 if horiz else p.y0
        if not (g0 + 2.0 < pp < g1 - 2.0):
            continue
        p0, p1 = (p.y0, p.y1) if horiz else (p.x0, p.x1)
        if p0 - p.thickness / 2.0 <= pos <= p1 + p.thickness / 2.0:
            return True
    return False


def _end_touches_perp(
    horiz: bool, pos: float, end: float, thick: float, perp: list[Wall], touch: float
) -> bool:
    """True when wall end ``(end, pos)`` already sits on or within ``touch`` of a perpendicular wall."""
    for p in perp:
        pp = p.x0 if horiz else p.y0
        p0, p1 = (p.y0, p.y1) if horiz else (p.x0, p.x1)
        if not (p0 - p.thickness / 2.0 - touch <= pos <= p1 + p.thickness / 2.0 + touch):
            continue
        if abs(end - pp) <= p.thickness / 2.0 + touch:
            return True
    return False


def _span_has_collinear_wall(
    w: Wall, same: list[Wall], horiz: bool, pos: float, g0: float, g1: float, tol: float, slack: float = 2.0
) -> bool:
    """True when any other collinear wall overlaps the proposed end-to-face gap by more than *slack* (the end of the
    wall on the far side sticks a little way through the wall across)."""
    for c in same:
        if c is w:
            continue
        pc = c.y0 if horiz else c.x0
        if abs(pc - pos) > max(tol, 0.5 * (c.thickness + w.thickness) - 1.0):  # (a thicker wall beside its line, too)
            continue
        c0, c1 = (c.x0, c.x1) if horiz else (c.y0, c.y1)
        if c1 > g0 + slack and c0 < g1 - slack:
            return True
    return False


def _gap(horiz: bool, pos: float, g0: float, g1: float, thick: float) -> Opening:
    """The gap from g0 to g1 along a line, a door until :func:`_classify` has looked at it."""
    if horiz:
        return Opening("door", g0, pos, g1, pos, thick)
    return Opening("door", pos, g0, pos, g1, thick)


def _classify(op: Opening, gray: np.ndarray, mask: np.ndarray, outside: np.ndarray, wall_map: np.ndarray,
              T: float, background: np.ndarray, facade: float = OUTSIDE_FACADE_T) -> None:
    """Set an opening's ``exterior`` flag and tell a window from a door. *background*: the picture's own outside, which
    is no drawing of a window however dark it is (an entrance on a black page)."""
    horiz, thick = op.horizontal, op.thickness
    pos, g0, g1 = (op.y0, op.x0, op.x1) if horiz else (op.x0, op.y0, op.y1)
    o_neg, o_pos = _both_sides_outside(horiz, pos, g0, g1, thick, outside, wall_map, T, facade)
    op.exterior = o_neg != o_pos
    if op.exterior:
        inside_sign = +1 if o_neg else -1
        if not _has_door_swing(horiz, pos, g0, g1, thick, inside_sign, gray, mask, wall_map, T):
            if _has_window_drawing(horiz, pos, g0, g1, thick, inside_sign, gray, mask, T, background):
                op.kind = "window"


def _side_floor_level(
    horiz: bool,
    pos: float,
    a: int,
    b: int,
    half: float,
    sign: int,
    gray: np.ndarray,
    T: float,
) -> float:
    """Median grey level of the strip adjacent to the wall band on side ``sign``."""
    h, wd = gray.shape
    flr_a = int(round(pos + sign * (half + 2.0)))
    flr_b = int(round(pos + sign * (half + 2.0 + max(T, 4.0))))
    if flr_a > flr_b:
        flr_a, flr_b = flr_b, flr_a
    if horiz:
        flr_a, flr_b = max(0, flr_a), min(h, flr_b)
        strip = gray[flr_a:flr_b, a:b]
    else:
        flr_a, flr_b = max(0, flr_a), min(wd, flr_b)
        strip = gray[a:b, flr_a:flr_b]
    return float(np.median(strip)) if strip.size else 255.0


def _has_door_swing(
    horiz: bool,
    pos: float,
    g0: float,
    g1: float,
    thick: float,
    inside_sign: int,
    gray: np.ndarray,
    mask: np.ndarray,
    wall_map: np.ndarray,
    T: float,
) -> bool:
    """True when the opening has a thin quarter-circle door swing arc (and optional perpendicular leaf)."""
    R = float(g1 - g0)
    if R < 8.0:
        return False
    h, wd = gray.shape
    half = max(1.0, thick / 2.0)
    r_tol = max(2, int(round(0.05 * R)))
    flank_gap = max(3, int(round(0.04 * R)))

    a_lim = wd if horiz else h
    a_clamped = max(0, int(round(g0)))
    b_clamped = min(a_lim, int(round(g1)))
    if b_clamped <= a_clamped:
        return False

    inside_level = _side_floor_level(horiz, pos, a_clamped, b_clamped, half, inside_sign, gray, T)
    outside_level = _side_floor_level(horiz, pos, a_clamped, b_clamped, half, -inside_sign, gray, T)
    signs = [inside_sign]
    if outside_level >= DOOR_SWING_OUTSIDE_PAPER:
        signs.append(-inside_sign)

    # Local ROI covering all candidate arcs/leaves; pad wall_map by 2 px before dilation to avoid border artefacts.
    pad = r_tol + flank_gap + 3
    if horiz:
        x_lo = max(0, int(math.floor(g0)) - pad)
        x_hi = min(wd, int(math.ceil(g1)) + pad + 1)
        y_lo = max(0, int(math.floor(pos - half - R)) - pad)
        y_hi = min(h, int(math.ceil(pos + half + R)) + pad + 1)
    else:
        y_lo = max(0, int(math.floor(g0)) - pad)
        y_hi = min(h, int(math.ceil(g1)) + pad + 1)
        x_lo = max(0, int(math.floor(pos - half - R)) - pad)
        x_hi = min(wd, int(math.ceil(pos + half + R)) + pad + 1)
    if x_hi <= x_lo or y_hi <= y_lo:
        return False

    wx0, wx1 = max(0, x_lo - 2), min(wd, x_hi + 2)
    wy0, wy1 = max(0, y_lo - 2), min(h, y_hi + 2)
    wall_dil = ndimage.binary_dilation(wall_map[wy0:wy1, wx0:wx1], structure=np.ones((5, 5), dtype=bool))
    wall_dil_roi = wall_dil[y_lo - wy0 : y_hi - wy0, x_lo - wx0 : x_hi - wx0]
    mask_roi = mask[y_lo:y_hi, x_lo:x_hi]
    gray_roi = gray[y_lo:y_hi, x_lo:x_hi]
    rh, rw = mask_roi.shape

    arc_angles = np.deg2rad(np.linspace(15.0, 78.0, DOOR_SWING_ANGLES))
    arc_cos = np.cos(arc_angles)
    arc_sin = np.sin(arc_angles)
    drs = np.arange(-r_tol, r_tol + 1, dtype=np.float64)
    dts = np.array([-0.75, 0.0, 0.75], dtype=np.float64)

    inner_angles = np.deg2rad(np.linspace(20.0, 75.0, 18))
    in_cos = np.cos(inner_angles)
    in_sin = np.sin(inner_angles)
    in_drs = np.array([-1.0, 0.0, 1.0], dtype=np.float64)

    leaf_ts = np.linspace(0.15 * R, 0.95 * R, DOOR_SWING_ANGLES)
    r_flank_in = R - r_tol - flank_gap
    r_flank_out = R + r_tol + flank_gap

    def _sample(drawn_roi: np.ndarray, aa: np.ndarray, pp: np.ndarray) -> np.ndarray:
        if horiz:
            rr = np.rint(pp).astype(np.intp) - y_lo
            cc = np.rint(aa).astype(np.intp) - x_lo
        else:
            rr = np.rint(aa).astype(np.intp) - y_lo
            cc = np.rint(pp).astype(np.intp) - x_lo
        ok = (rr >= 0) & (rr < rh) & (cc >= 0) & (cc < rw)
        out = np.zeros(rr.shape, dtype=bool)
        out[ok] = drawn_roi[rr[ok], cc[ok]]
        return out

    for sign in signs:
        side_level = inside_level if sign == inside_sign else outside_level
        drawn_roi = (mask_roi | (gray_roi < side_level - WINDOW_DARK_DELTA)) & ~wall_dil_roi
        if not drawn_roi.any():
            continue
        for h_along, dir_along in ((g0, 1.0), (g1, -1.0)):
            for h_perp in (pos, pos + sign * half):
                # 1. Reject solid dark fills / carpets / furniture blocks via the 0.55 * R interior ring.
                r_in = 0.55 * R + in_drs[None, :]
                aa_in = h_along + dir_along * (r_in * in_cos[:, None])
                pp_in = h_perp + sign * (r_in * in_sin[:, None])
                inner_hit = float(_sample(drawn_roi, aa_in, pp_in).any(axis=1).mean())
                if inner_hit >= DOOR_SWING_INNER_MAX:
                    continue

                # 2. Sample the quarter-circle arc, requiring thin-stroke flanks on both radial sides.
                r_arc = R + drs[None, :, None]
                c = arc_cos[:, None, None]
                s = arc_sin[:, None, None]
                dt = dts[None, None, :]
                aa_arc = h_along + dir_along * (r_arc * c - dt * s)
                pp_arc = h_perp + sign * (r_arc * s + dt * c)
                on_arc = _sample(drawn_roi, aa_arc, pp_arc).any(axis=(1, 2))
                flank_in = _sample(
                    drawn_roi,
                    h_along + dir_along * r_flank_in * arc_cos,
                    h_perp + sign * r_flank_in * arc_sin,
                )
                flank_out = _sample(
                    drawn_roi,
                    h_along + dir_along * r_flank_out * arc_cos,
                    h_perp + sign * r_flank_out * arc_sin,
                )
                arc_hit = float((on_arc & ~(flank_in | flank_out)).mean())
                if arc_hit >= DOOR_SWING_ARC_STRONG:
                    return True
                if arc_hit < DOOR_SWING_ARC_WITH_LEAF:
                    continue

                # 3. Check the perpendicular door leaf line from the hinge along t in [0.15*R, 0.95*R].
                aa_lf = np.broadcast_to(h_along + drs[None, :], (len(leaf_ts), len(drs)))
                pp_lf = np.broadcast_to(h_perp + sign * leaf_ts[:, None], (len(leaf_ts), len(drs)))
                leaf_hit = float(_sample(drawn_roi, aa_lf, pp_lf).any(axis=1).mean())
                if leaf_hit >= DOOR_SWING_LEAF_MIN:
                    return True

    return False


def _has_window_drawing(
    horiz: bool,
    pos: float,
    g0: float,
    g1: float,
    thick: float,
    inside_sign: int,
    gray: np.ndarray,
    mask: np.ndarray,
    T: float,
    background: np.ndarray,
) -> bool:
    """True when at least :data:`WINDOW_DRAWN_SHARE` of the gap's length has drawn pixels inside the wall band."""
    h, wd = gray.shape
    half = max(1.0, thick / 2.0)
    a = int(round(g0))
    b = int(round(g1))
    # Trim proportionally at each jamb so wall-end antialiasing doesn't count as glazing.
    trim = min(6, max(2, int(round(0.06 * (b - a)))))
    if b - a > 2 * trim + 2:
        a += trim
        b -= trim
    p0 = int(math.floor(pos - half))
    p1 = int(math.ceil(pos + half))

    if horiz:
        a, b = max(0, a), min(wd, b)
        p0, p1 = max(0, p0), min(h, p1)
        if b <= a or p1 <= p0:
            return False
        band_g = gray[p0:p1, a:b]
        band_m = mask[p0:p1, a:b]
        band_b = background[p0:p1, a:b]
        axis = 0
    else:
        a, b = max(0, a), min(h, b)
        p0, p1 = max(0, p0), min(wd, p1)
        if b <= a or p1 <= p0:
            return False
        band_g = gray[a:b, p0:p1]
        band_m = mask[a:b, p0:p1]
        band_b = background[a:b, p0:p1]
        axis = 1

    floor_level = _side_floor_level(horiz, pos, a, b, half, inside_sign, gray, T)
    drawn = (band_m | (band_g < floor_level - WINDOW_DARK_DELTA)) & ~band_b
    return float(drawn.any(axis=axis).mean()) >= WINDOW_DRAWN_SHARE


def _overlaps_existing(op: Opening, existing: list[Opening], T: float) -> bool:
    """True when ``op`` substantially overlaps an opening already recorded on the same line."""
    tol = COLLINEAR_TOL_T * T
    for e in existing:
        if e.horizontal != op.horizontal:
            continue
        p1 = op.y0 if op.horizontal else op.x0
        p2 = e.y0 if e.horizontal else e.x0
        if abs(p1 - p2) > tol:
            continue
        a0, a1 = (op.x0, op.x1) if op.horizontal else (op.y0, op.y1)
        b0, b1 = (e.x0, e.x1) if e.horizontal else (e.y0, e.y1)
        if min(a1, b1) - max(a0, b0) > 0.25 * min(a1 - a0, b1 - b0):
            return True
    return False
