"""Finding straight horizontal and vertical walls in the straightened stroke mask.

The straightened picture has every wall aligned with the pixel grid, alongside thin drawing lines (furniture, text,
door swings, window glazing, dimension lines) and small blobs. This module measures the typical wall thickness from
run lengths of dark strokes, strips thin lines and short blobs, turns horizontal and vertical runs into square
:class:`~postterra_sketchmapper.planpic.model.Wall` rectangles (splitting wherever a wall steps or changes thickness),
joins tiny breaks along the same line, and stretches wall ends to close corners and T-junctions. No Qt here.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .model import Wall

# Typical thickness
MIN_RUN_PX = 2                   # shortest dark run considered for wall thickness
MAX_RUN_PX = 60                  # longest dark run considered for wall thickness, unless
MAX_RUN_SHARE = 0.075            # ... runs up to this share of the picture's long side (a small plan's thick walls)
BIG_RUN_LEAD = 2.0               # ... carry this many times more pixels (so a few solid black shapes never win)
THIN_PEAK_MAX = 3                # if the primary thickness peak is <= this, check for a distinct thick-wall peak
THICK_PEAK_MIN = 5               # earliest run length considered for a structural wall peak over thin clutter
THICK_PEAK_REL = 0.35            # thick peak height must be at least this fraction of the thin peak
THICK_WEIGHT_SHARE = 0.35        # thick runs (>= THICK_PEAK_MIN) must carry at least this share of total run weight
THICK_PEAK_SHARPNESS = 3.0       # thick peak must exceed this * median of smooth[THICK_PEAK_MIN:MAX_RUN_PX]
THICK_VALLEY_RATIO = 0.75        # a valley below this * thick peak must separate thin and thick peaks

# Morphology and piece filtering (multiples of typical thickness T)
MIN_THIN_DROP_T = 4.0            # below this thickness, skip the square thin-line opening
THIN_OPEN_SHARE = 0.24           # square opening side = this * T (drops drawing lines, keeps thinner walls)
LINE_OPEN_SHARE = 1.8            # 1 x L line opening length = this * T (extracts straight wall runs)
MIN_WALL_THICK_T = 0.20          # drop 1-2 px edge slivers left along a wall boundary by a line opening
MAX_WALL_THICK_T = 2.8           # runs thicker than this * T are crossings or solid blobs, not a wall cross-section
JUMP_T = 0.5                     # split a ribbon where its middle or thickness jumps by more than this * T
MIN_WALL_LEN_T = 1.5             # drop wall pieces shorter than this * T
MIN_ASPECT = 1.5                 # drop blob-like pieces whose length is less than this * their own thickness
MAX_PIECES = 5000                # more pieces than this are noise (a big floor of a real building has a few hundred)

# Joining and corner closing (multiples of T)
COLLINEAR_OFFSET_T = 0.5         # two pieces count as on the same line when their centres are within this * T
THICK_RATIO_MAX = 1.8            # collinear pieces merge only when their thicknesses are within this factor
JOIN_GAP_T = 1.7                 # collinear pieces closer than this * T are joined (still well below 0.45 m doors)
SNAP_DIST_T = 2.0                # stretch a free wall end to a perpendicular wall's far face when within this * T
OVERLAP_JOIN_T = 0.1             # after corner stretching, collinear pieces that meet or overlap merge into one

# Hollow / double-line CAD wall consolidation
HOLLOW_MAX_T = 8.0               # only test for double-line hollow walls when T <= this
HOLLOW_MIN_PAIRS = 4             # minimum matched parallel pairs across H and V
HOLLOW_MIN_COVERAGE = 0.35       # matched pairs must cover at least this share of total extracted wall length
HOLLOW_MAX_FILL = 0.65           # maximum dark-pixel ratio inside the cavity between paired outlines
HOLLOW_MAX_PLAN_SHARE = 0.08     # W_sep must be <= this * min(plan_w, plan_h) so narrow rooms are not merged
HOLLOW_OVERHANG_W = 1.6          # extend consolidated wall to an overhanging outer end when overhang <= this * W_sep
HOLLOW_KEEP_THICK_SHARE = 0.55   # unpaired lines thinner than this * T_eff are dropped; thick solid walls stay

# Sub-thickness collinear axis alignment and isolated stub suppression
ALIGN_MAX_PX = 3.0               # cap on collinear axis alignment shift in pixels
ALIGN_MAX_T = 0.30               # collinear axis alignment tolerance as a multiple of T
STUB_MIN_WALLS = 6               # only drop isolated stubs when total wall count reaches at least this
STUB_MAX_LEN_T = 3.5             # floating pieces shorter than this * T are stub candidates
STUB_PERP_DIST_T = 2.5           # stub is kept if any perpendicular wall lies within this * T
STUB_COLLINEAR_GAP_T = 18.0      # stub is kept if any collinear wall lies within opening reach (this * T)
NUB_OUT_T = 0.8                  # a piece sticking out of a wall across it by no more than this * T is part of it

# Faint thin walls: in a blurred picture only the middle line of a thin wall is as dark as the threshold
FAINT_MIN_T = 0.35               # such a wall, measured at the lighter level, is this * T to ...
FAINT_MAX_T = 1.3                # ... this * T thick
FAINT_MIN_LEN_T = 4.0            # and at least this * T long
FAINT_CORE = 0.7                 # with the threshold's own strokes along this share of it


def typical_thickness(mask: np.ndarray, big: bool = True) -> float:
    """The typical wall thickness in pixels: the dominant dark-run length in :data:`MIN_RUN_PX`..:data:`MAX_RUN_PX`
    across rows and columns, weighted by the pixels each run length accounts for (so thick walls beat thin drawing
    lines). When heavy 2-3 px text/hatching/furniture dominates the histogram over a distinct sharp structural-wall
    peak at >= 5 px, the structural peak is chosen. With *big*, longer runs (up to :data:`MAX_RUN_SHARE` of the
    picture) are chosen when they clearly outweigh those. Returns ``0.0`` when the mask has no runs in range."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or not m.any():
        return 0.0
    longest = max(MAX_RUN_PX, int(MAX_RUN_SHARE * max(m.shape))) if big else MAX_RUN_PX
    all_counts = np.zeros(longest + 1, dtype=np.int64)
    for arr in (m, m.T):
        padded = np.pad(arr, ((0, 0), (1, 1)), constant_values=False)
        diff = np.diff(padded.astype(np.int8), axis=1)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        lens = ends - starts
        lens = lens[(lens >= MIN_RUN_PX) & (lens <= longest)]
        if lens.size:
            all_counts += np.bincount(lens, minlength=longest + 1)
    all_weights = all_counts * np.arange(longest + 1, dtype=np.float64)
    if all_weights.sum() <= 0:
        return 0.0
    # Smooth lightly over +/-1 px so anti-aliased edge jitter merges into one peak.
    smoothing = np.array([0.25, 0.5, 0.25])
    if longest > MAX_RUN_PX:
        all_smooth = np.convolve(all_weights, smoothing, mode="same")
        peak = int(np.argmax(all_smooth))
        if peak > MAX_RUN_PX and all_smooth[peak] >= BIG_RUN_LEAD * all_smooth[:MAX_RUN_PX + 1].max():
            return _around(all_weights, peak)
    weights = all_weights[:MAX_RUN_PX + 1]
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return 0.0
    smooth = np.convolve(weights, smoothing, mode="same")
    peak = int(np.argmax(smooth[MIN_RUN_PX:])) + MIN_RUN_PX
    if peak <= THIN_PEAK_MAX and MAX_RUN_PX >= THICK_PEAK_MIN:
        peak_thick = int(np.argmax(smooth[THICK_PEAK_MIN:MAX_RUN_PX + 1])) + THICK_PEAK_MIN
        bg_med = float(np.median(smooth[THICK_PEAK_MIN:MAX_RUN_PX]))
        valley = float(np.min(smooth[peak:peak_thick])) if peak_thick > peak else float(smooth[peak_thick])
        if (
            smooth[peak_thick] >= THICK_PEAK_REL * smooth[peak]
            and float(weights[THICK_PEAK_MIN:].sum()) >= THICK_WEIGHT_SHARE * total_weight
            and smooth[peak_thick] >= THICK_PEAK_SHARPNESS * bg_med
            and valley < THICK_VALLEY_RATIO * smooth[peak_thick]
        ):
            peak = peak_thick
    return _around(weights, peak)


def _around(weights: np.ndarray, peak: int) -> float:
    """The mean run length within 1 px of a peak, by weight."""
    lo = max(MIN_RUN_PX, peak - 1)
    hi = min(len(weights) - 1, peak + 1)
    win = weights[lo:hi + 1]
    if win.sum() <= 0:
        return float(peak)
    return float(np.dot(np.arange(lo, hi + 1, dtype=np.float64), win) / win.sum())


def find_walls(mask: np.ndarray, thickness: float, faint: np.ndarray | None = None) -> list[Wall]:
    """Extract horizontal and vertical :class:`Wall` rectangles from a straightened stroke mask. None at all when
    there are more than :data:`MAX_PIECES` candidates: that is noise, and sorting it out would take minutes. *faint*:
    the strokes at a lighter level, in which thin walls that the blur of the picture made too light are looked for."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or thickness <= 0 or not m.any():
        return []
    T = float(thickness)
    if T >= MIN_THIN_DROP_T:
        thin_sz = max(3, int(round(THIN_OPEN_SHARE * T)))
        clean = ndimage.binary_opening(m, np.ones((thin_sz, thin_sz), dtype=bool))
    else:
        clean = m
    if not clean.any():
        return []

    line_len = max(3, int(round(LINE_OPEN_SHARE * T)))
    # Bridge 1-2 px pinches along thin wall tops (safe now that thin drawing lines are already gone).
    h_clean = ndimage.binary_closing(clean, np.ones((1, 3), dtype=bool))
    v_clean = ndimage.binary_closing(clean, np.ones((3, 1), dtype=bool))
    h_mask = ndimage.binary_opening(h_clean, np.ones((1, line_len), dtype=bool))
    v_mask = ndimage.binary_opening(v_clean, np.ones((line_len, 1), dtype=bool))

    hor = _extract_horizontal(h_mask, T, MAX_PIECES)
    ver = [_transpose_wall(w) for w in _extract_horizontal(v_mask.T, T, MAX_PIECES - len(hor))]
    if len(hor) + len(ver) > MAX_PIECES:
        return []

    hor = _merge_collinear(hor, T, JOIN_GAP_T * T)
    ver = _merge_collinear(ver, T, JOIN_GAP_T * T)
    hor, ver = _drop_nubs(hor, ver, T)
    if faint is not None and hor and ver:
        hor, ver = _add_faint_walls(hor, ver, m, np.asarray(faint, dtype=bool), T)

    hor, ver = _snap_corners(hor, ver, T)
    hor, ver = _snap_corners(hor, ver, T)

    hor = _merge_collinear(hor, T, OVERLAP_JOIN_T * T, thick_ratio=2.6)
    ver = _merge_collinear(ver, T, OVERLAP_JOIN_T * T, thick_ratio=2.6)

    hor, ver, T_eff = _consolidate_hollow_walls(hor, ver, m, T)

    hor = _align_wall_axes(hor, T_eff)
    ver = _align_wall_axes(ver, T_eff)

    hor, ver = _drop_isolated_stubs(hor, ver, T_eff)

    return hor + ver


def _drop_nubs(hor: list[Wall], ver: list[Wall], T: float) -> tuple[list[Wall], list[Wall]]:
    """Without the pieces that lie across a longer wall and hardly stick out of it: the uneven side of a thick wall or
    of a dark window, not a wall. Corners were stretched to them, which hid the window's gap."""
    out = NUB_OUT_T * T

    def _nub(w: Wall, across: list[Wall], horiz: bool) -> bool:
        a0, a1, pos = _wall_span(w, horiz)
        for c in across:
            c0, c1, at = _wall_span(c, not horiz)
            half = 0.5 * c.thickness
            if c1 - c0 > a1 - a0 and c0 <= pos <= c1 and a0 >= at - half - out and a1 <= at + half + out:
                return True
        return False

    return [h for h in hor if not _nub(h, ver, True)], [v for v in ver if not _nub(v, hor, False)]


def _add_faint_walls(hor: list[Wall], ver: list[Wall], mask: np.ndarray, faint: np.ndarray,
                     T: float) -> tuple[list[Wall], list[Wall]]:
    """With the thin walls that only show in *faint*: as thick as a wall there, a stroke of *mask* along the middle,
    an end at a wall across them, and no wall found there already."""
    line = np.ones((1, max(3, int(round(LINE_OPEN_SHARE * T)))), dtype=bool)

    def _new(m: np.ndarray, f: np.ndarray, same: list[Wall], across: list[Wall]) -> list[Wall]:
        """Horizontal ones (the vertical ones come here turned)."""
        out = []
        for w in _merge_collinear(_extract_horizontal(ndimage.binary_opening(f, line), T), T, OVERLAP_JOIN_T * T):
            half = 0.5 * w.thickness
            if not FAINT_MIN_T * T <= w.thickness <= FAINT_MAX_T * T or w.length < FAINT_MIN_LEN_T * T:
                continue
            if any(abs(s.y0 - w.y0) < half + 0.5 * s.thickness + 0.5 * T and min(s.x1, w.x1) - max(s.x0, w.x0) > 0.5 * T
                   for s in same):
                continue
            if not any(v.y0 - T <= w.y0 <= v.y1 + T and min(abs(w.x0 - v.x0), abs(w.x1 - v.x0)) <= 0.5 * v.thickness + T
                       for v in across):
                continue
            core = m[max(0, int(w.y0 - half)):int(math.ceil(w.y0 + half)), int(w.x0):int(w.x1)]
            if core.size and float(core.any(axis=0).mean()) >= FAINT_CORE:
                out.append(w)
        return out

    more_h = _new(mask, faint, hor, ver)
    more_v = [_transpose_wall(w) for w in _new(mask.T, faint.T, [_transpose_wall(v) for v in ver],
                                               [_transpose_wall(h) for h in hor])]
    return hor + more_h, ver + more_v


def close_small_gaps(walls: list[Wall], openings: list, T: float) -> bool:
    """Stretch wall ends (in place) over the gaps to the next wall on their line that are too small for a door or
    window (:data:`JOIN_GAP_T`) and were left because the two differ in thickness. A gap one of *openings* covers
    stays. Whether there was any."""
    closed = False
    for a in walls:
        horiz = a.horizontal
        _, a1, ap = _wall_span(a, horiz)
        ahead = None
        for b in walls:
            if b is a or b.horizontal != horiz:
                continue
            b0, _, bp = _wall_span(b, horiz)
            if 0.0 < b0 - a1 <= JOIN_GAP_T * T and abs(ap - bp) < 0.5 * (a.thickness + b.thickness):
                if ahead is None or b0 < ahead[0]:
                    ahead = (b0, b)
        if ahead is None:
            continue
        b0, b = ahead
        mid = 0.5 * (a1 + b0)
        if any(o.horizontal == horiz and _wall_span(o, horiz)[0] <= mid <= _wall_span(o, horiz)[1]
               and abs(_wall_span(o, horiz)[2] - ap) <= 0.5 * (a.thickness + o.thickness) for o in openings):
            continue
        thin, end = (a, b0) if a.thickness <= b.thickness else (b, a1)  # the thinner one is stretched
        name = ("x" if horiz else "y") + ("1" if thin is a else "0")
        setattr(thin, name, end)
        closed = True
    return closed


def _transpose_wall(w: Wall) -> Wall:
    return Wall(w.y0, w.x0, w.y1, w.x1, w.thickness, exterior=w.exterior)


def _extract_horizontal(mask: np.ndarray, T: float, most: int = MAX_PIECES) -> list[Wall]:
    """Turn horizontal wall strips into rectangles, splitting wherever the middle or thickness jumps by > 0.5 T.
    Stops as soon as there are more than *most* of them."""
    if not mask.any():
        return []
    # Find every vertical True-run (col, y0, y1) across the mask in one vectorised pass.
    h, w = mask.shape
    padded = np.pad(mask, ((1, 1), (0, 0)), constant_values=False)
    diff = np.diff(padded.astype(np.int8), axis=0)
    cols_s, rows_s = np.nonzero(diff.T == 1)
    cols_e, rows_e = np.nonzero(diff.T == -1)
    if cols_s.size == 0:
        return []

    max_thick = MAX_WALL_THICK_T * T
    jump = JUMP_T * T
    min_len = MIN_WALL_LEN_T * T
    min_thick = MIN_WALL_THICK_T * T

    # Group runs by column index.
    thicks = (rows_e - rows_s).astype(np.float64)
    keep = thicks <= max_thick
    cols_s = cols_s[keep]
    rows_s = rows_s[keep]
    rows_e = rows_e[keep]
    thicks = thicks[keep]
    if cols_s.size == 0:
        return []
    mids = 0.5 * (rows_s + rows_e)

    # Track active ribbons across consecutive columns.
    # Each ribbon: [last_col, ref_mid, ref_thick, xs_list, mids_list, thicks_list]
    active: list[list] = []
    walls: list[Wall] = []

    def _finish(rib: list) -> None:
        x0, x1 = float(rib[3][0]), float(rib[3][-1] + 1)
        if x1 - x0 < min_len:
            return
        thick = float(np.median(rib[5]))
        if thick >= min_thick and x1 - x0 >= MIN_ASPECT * thick:
            y = float(np.median(rib[4]))
            walls.append(Wall(x0, y, x1, y, thick, exterior=False))

    col_changes = np.flatnonzero(np.diff(cols_s)) + 1
    starts = np.r_[0, col_changes]
    ends = np.r_[col_changes, cols_s.size]

    prev_col = -2
    for s0, e0 in zip(starts, ends):
        col = int(cols_s[s0])
        if col != prev_col + 1:
            for rib in active:
                _finish(rib)
            active.clear()
        if len(walls) > most:
            return walls
        col_runs = [(float(mids[i]), float(thicks[i]), float(rows_s[i]), float(rows_e[i])) for i in range(s0, e0)]
        used_runs = [False] * len(col_runs)
        next_active: list[list] = []

        for rib in active:
            ref_mid, ref_thick = rib[1], rib[2]
            best_j = -1
            best_err = jump + 1.0
            for j, (mid, th, y0, y1) in enumerate(col_runs):
                if used_runs[j]:
                    continue
                dm = abs(mid - ref_mid)
                dt = abs(th - ref_thick)
                if dm <= jump and dt <= jump:
                    err = dm + dt
                    if err < best_err:
                        best_err = err
                        best_j = j
            if best_j >= 0:
                used_runs[best_j] = True
                mid, th, _, _ = col_runs[best_j]
                rib[0] = col
                rib[3].append(col)
                rib[4].append(mid)
                rib[5].append(th)
                # Update reference from the recent tail so gentle 1-px drift stays together while real steps split.
                tail = min(len(rib[4]), 16)
                rib[1] = float(np.median(rib[4][-tail:]))
                rib[2] = float(np.median(rib[5][-tail:]))
                next_active.append(rib)
            else:
                _finish(rib)

        for j, (mid, th, _, _) in enumerate(col_runs):
            if not used_runs[j]:
                next_active.append([col, mid, th, [col], [mid], [th]])

        active = next_active
        prev_col = col

    for rib in active:
        _finish(rib)
    return walls


def _merge_collinear(walls: list[Wall], T: float, max_gap: float, thick_ratio: float = THICK_RATIO_MAX) -> list[Wall]:
    """Join collinear walls of similar orientation and thickness whose gap is at most ``max_gap``."""
    if len(walls) < 2:
        return list(walls)
    horiz = walls[0].horizontal
    tol_pos = COLLINEAR_OFFSET_T * T

    def _span(w: Wall) -> tuple[float, float, float]:
        if horiz:
            return w.x0, w.x1, w.y0
        return w.y0, w.y1, w.x0

    def _make(a0: float, a1: float, pos: float, th: float) -> Wall:
        if horiz:
            return Wall(a0, pos, a1, pos, th, exterior=False)
        return Wall(pos, a0, pos, a1, th, exterior=False)

    items = sorted(walls, key=lambda w: (_span(w)[2], _span(w)[0]))
    changed = True
    while changed:
        changed = False
        out: list[Wall] = []
        used = [False] * len(items)
        for i in range(len(items)):
            if used[i]:
                continue
            a0, a1, ap = _span(items[i])
            at = items[i].thickness
            alen = a1 - a0
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                b0, b1, bp = _span(items[j])
                bt = items[j].thickness
                if abs(ap - bp) > tol_pos:
                    continue
                if max(at, bt) > thick_ratio * min(at, bt):
                    continue
                gap = max(a0, b0) - min(a1, b1)
                if gap <= max_gap:
                    blen = b1 - b0
                    wsum = alen + blen
                    ap = (ap * alen + bp * blen) / wsum
                    at = (at * alen + bt * blen) / wsum
                    a0 = min(a0, b0)
                    a1 = max(a1, b1)
                    alen = a1 - a0
                    used[j] = True
                    changed = True
            out.append(_make(a0, a1, ap, at))
        items = out
    return items


def _snap_corners(hor: list[Wall], ver: list[Wall], T: float) -> tuple[list[Wall], list[Wall]]:
    """Stretch free wall ends to the far face of a perpendicular wall within :data:`SNAP_DIST_T` * T."""
    snap = SNAP_DIST_T * T
    new_hor: list[Wall] = []
    for h in hor:
        x0, x1, y, th = h.x0, h.x1, h.y0, h.thickness
        best_left: tuple[float, float] | None = None
        best_right: tuple[float, float] | None = None
        for v in ver:
            if not (v.y0 - snap <= y <= v.y1 + snap):
                continue
            near_l = v.x0 + v.thickness / 2.0
            far_l = v.x0 - v.thickness / 2.0
            d_l = x0 - near_l
            if -v.thickness <= d_l <= snap and far_l < x0:
                if best_left is None or abs(d_l) < best_left[0]:
                    best_left = (abs(d_l), far_l)
            near_r = v.x0 - v.thickness / 2.0
            far_r = v.x0 + v.thickness / 2.0
            d_r = near_r - x1
            if -v.thickness <= d_r <= snap and far_r > x1:
                if best_right is None or abs(d_r) < best_right[0]:
                    best_right = (abs(d_r), far_r)
        if best_left is not None:
            x0 = best_left[1]
        if best_right is not None:
            x1 = best_right[1]
        new_hor.append(Wall(x0, y, x1, y, th, exterior=h.exterior))

    new_ver: list[Wall] = []
    for v in ver:
        y0, y1, x, th = v.y0, v.y1, v.x0, v.thickness
        best_top: tuple[float, float] | None = None
        best_bot: tuple[float, float] | None = None
        for h in new_hor:
            if not (h.x0 - snap <= x <= h.x1 + snap):
                continue
            near_t = h.y0 + h.thickness / 2.0
            far_t = h.y0 - h.thickness / 2.0
            d_t = y0 - near_t
            if -h.thickness <= d_t <= snap and far_t < y0:
                if best_top is None or abs(d_t) < best_top[0]:
                    best_top = (abs(d_t), far_t)
            near_b = h.y0 - h.thickness / 2.0
            far_b = h.y0 + h.thickness / 2.0
            d_b = near_b - y1
            if -h.thickness <= d_b <= snap and far_b > y1:
                if best_bot is None or abs(d_b) < best_bot[0]:
                    best_bot = (abs(d_b), far_b)
        if best_top is not None:
            y0 = best_top[1]
        if best_bot is not None:
            y1 = best_bot[1]
        new_ver.append(Wall(x, y0, x, y1, th, exterior=v.exterior))
    return new_hor, new_ver


def _wall_span(w: Wall, horiz: bool) -> tuple[float, float, float]:
    """Return ``(start, end, axis_pos)`` for a horizontal or vertical wall."""
    if horiz:
        return w.x0, w.x1, w.y0
    return w.y0, w.y1, w.x0


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median of 1-D arrays *values* and non-negative *weights*."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    half = 0.5 * float(cum[-1])
    idx = int(np.searchsorted(cum, half))
    return float(v[min(idx, len(v) - 1)])


def _cavity_fill(
    mask: np.ndarray,
    horiz: bool,
    p_lo: float,
    t_lo: float,
    p_hi: float,
    t_hi: float,
    s_lo: float,
    s_hi: float,
) -> float | None:
    """Fraction of dark stroke pixels strictly inside the cavity between two parallel outlines."""
    c0 = int(math.ceil(p_lo + 0.5 * t_lo))
    c1 = int(math.floor(p_hi - 0.5 * t_hi))
    if c1 <= c0:
        return None
    if c1 - c0 >= 4:
        c0 += 1
        c1 -= 1
    h, w = mask.shape
    perp_max = h if horiz else w
    along_max = w if horiz else h
    c0 = max(0, min(perp_max, c0))
    c1 = max(0, min(perp_max, c1))
    s0 = max(0, min(along_max, int(math.ceil(s_lo))))
    s1 = max(0, min(along_max, int(math.floor(s_hi))))
    if c1 <= c0 or s1 <= s0:
        return None
    region = mask[c0:c1, s0:s1] if horiz else mask[s0:s1, c0:c1]
    return float(region.mean())


def _collect_hollow_candidates(
    walls: list[Wall],
    mask: np.ndarray,
    horiz: bool,
    T: float,
    sep_min: float,
    sep_max: float,
    max_line_t: float,
) -> list[tuple[int, int, float, float, float, float]]:
    """Collect parallel thin-outline candidate pairs ``(i, j, sep, ov_lo, ov_hi, ov)`` with ``pos_i < pos_j``."""
    n = len(walls)
    if n < 2:
        return []
    spans = [_wall_span(w, horiz) for w in walls]
    order = sorted(range(n), key=lambda k: spans[k][2])
    min_cavity = max(1.0, 0.5 * T)
    cands: list[tuple[int, int, float, float, float, float]] = []
    for a_pos in range(n):
        i = order[a_pos]
        wi = walls[i]
        ti = wi.thickness
        if ti > max_line_t:
            continue
        a0, a1, pi = spans[i]
        len_i = a1 - a0
        for b_pos in range(a_pos + 1, n):
            j = order[b_pos]
            b0, b1, pj = spans[j]
            sep = pj - pi
            if sep > sep_max:
                break
            if sep < sep_min:
                continue
            wj = walls[j]
            tj = wj.thickness
            if tj > max_line_t:
                continue
            if max(ti, tj) > 2.2 * min(ti, tj):
                continue
            if sep - 0.5 * (ti + tj) < min_cavity:
                continue
            ov_lo = max(a0, b0)
            ov_hi = min(a1, b1)
            ov = ov_hi - ov_lo
            len_j = b1 - b0
            if ov < max(2.0 * T, 0.35 * min(len_i, len_j)):
                continue
            fill = _cavity_fill(mask, horiz, pi, ti, pj, tj, ov_lo, ov_hi)
            if fill is None or fill > HOLLOW_MAX_FILL:
                continue
            cands.append((i, j, sep, ov_lo, ov_hi, ov))
    return cands


def _match_hollow_pairs(
    cands: list[tuple[int, int, float, float, float, float]],
    W_sep: float,
    T: float,
    side: dict[int, int] | None = None,
    spans: dict[int, list[tuple[float, float]]] | None = None,
) -> tuple[list[tuple[int, int, float, float, float, float]], dict[int, int], dict[int, list[tuple[float, float]]]]:
    """Greedy 1-to-many pairing along each outline's single wall side with non-overlapping spans."""
    ranked = sorted(cands, key=lambda c: (-c[5], abs(c[2] - W_sep)))
    side_map: dict[int, int] = {} if side is None else side
    span_map: dict[int, list[tuple[float, float]]] = {} if spans is None else spans
    matched: list[tuple[int, int, float, float, float, float]] = []
    ov_tol = max(2.0, 0.5 * T)

    for cand in ranked:
        i, j, sep, ov_lo, ov_hi, ov = cand
        if side_map.get(i, 1) != 1 or side_map.get(j, -1) != -1:
            continue
        if any(min(ov_hi, s1) - max(ov_lo, s0) > ov_tol for s0, s1 in span_map.get(i, ())):
            continue
        if any(min(ov_hi, s1) - max(ov_lo, s0) > ov_tol for s0, s1 in span_map.get(j, ())):
            continue
        side_map[i] = 1
        side_map[j] = -1
        span_map.setdefault(i, []).append((ov_lo, ov_hi))
        span_map.setdefault(j, []).append((ov_lo, ov_hi))
        matched.append(cand)
    return matched, side_map, span_map


def _drop_buried_walls(hor: list[Wall], ver: list[Wall]) -> tuple[list[Wall], list[Wall]]:
    """Drop walls whose entire span lies inside a perpendicular wall's body (e.g. cavity hatching)."""
    def _buried_h(h: Wall) -> bool:
        hy_lo, hy_hi = h.y0 - 0.5 * h.thickness, h.y0 + 0.5 * h.thickness
        for v in ver:
            vx_lo, vx_hi = v.x0 - 0.5 * v.thickness, v.x0 + 0.5 * v.thickness
            if h.x0 >= vx_lo - 1.5 and h.x1 <= vx_hi + 1.5 and hy_hi >= v.y0 and hy_lo <= v.y1:
                return True
        return False

    def _buried_v(v: Wall) -> bool:
        vx_lo, vx_hi = v.x0 - 0.5 * v.thickness, v.x0 + 0.5 * v.thickness
        for h in hor:
            hy_lo, hy_hi = h.y0 - 0.5 * h.thickness, h.y0 + 0.5 * h.thickness
            if v.y0 >= hy_lo - 1.5 and v.y1 <= hy_hi + 1.5 and vx_hi >= h.x0 and vx_lo <= h.x1:
                return True
        return False

    return [h for h in hor if not _buried_h(h)], [v for v in ver if not _buried_v(v)]


def _emit_consolidated_walls(
    walls: list[Wall],
    matched: list[tuple[int, int, float, float, float, float]],
    spans: dict[int, list[tuple[float, float]]],
    horiz: bool,
    W_sep: float,
    T_eff: float,
) -> list[Wall]:
    """Turn matched outline pairs into thick walls (with L-corner overhang extension) and drop thin unpaired lines."""
    out: list[Wall] = []
    paired: set[int] = set()
    max_overhang = HOLLOW_OVERHANG_W * W_sep

    for i, j, _sep, ov_lo, ov_hi, _ov in matched:
        paired.add(i)
        paired.add(j)
        wi, wj = walls[i], walls[j]
        a0_i, a1_i, pos_i = _wall_span(wi, horiz)
        a0_j, a1_j, pos_j = _wall_span(wj, horiz)
        c_lo, c_hi = ov_lo, ov_hi

        # Extend an overhanging outer face at a free L-corner end when overhang <= HOLLOW_OVERHANG_W * W_sep.
        if a0_i < ov_lo and (ov_lo - a0_i) <= max_overhang:
            if not any(s0 < ov_lo - 1e-6 for s0, _ in spans.get(i, ())):
                c_lo = a0_i
        elif a0_j < ov_lo and (ov_lo - a0_j) <= max_overhang:
            if not any(s0 < ov_lo - 1e-6 for s0, _ in spans.get(j, ())):
                c_lo = a0_j

        if a1_i > ov_hi and (a1_i - ov_hi) <= max_overhang:
            if not any(s1 > ov_hi + 1e-6 for _, s1 in spans.get(i, ())):
                c_hi = a1_i
        elif a1_j > ov_hi and (a1_j - ov_hi) <= max_overhang:
            if not any(s1 > ov_hi + 1e-6 for _, s1 in spans.get(j, ())):
                c_hi = a1_j

        pos = 0.5 * (pos_i + pos_j)
        thick = abs(pos_j - pos_i) + 0.5 * (wi.thickness + wj.thickness)
        if horiz:
            out.append(Wall(c_lo, pos, c_hi, pos, thick, exterior=False))
        else:
            out.append(Wall(pos, c_lo, pos, c_hi, thick, exterior=False))

    min_keep_t = HOLLOW_KEEP_THICK_SHARE * T_eff
    for k, w in enumerate(walls):
        if k not in paired and w.thickness >= min_keep_t:
            out.append(w)
    return out


def _consolidate_hollow_walls(
    hor: list[Wall],
    ver: list[Wall],
    mask: np.ndarray,
    T: float,
) -> tuple[list[Wall], list[Wall], float]:
    """Detect and consolidate double-line hollow CAD walls into single solid walls of true thickness.

    Returns ``(hor, ver, T_eff)`` where ``T_eff`` equals ``W_sep + median_line_t`` when consolidation runs,
    or the original ``(hor, ver, T)`` unchanged when the plan is not a hollow-wall drawing.
    """
    if T > HOLLOW_MAX_T or not hor or not ver:
        return hor, ver, T

    all_walls = hor + ver
    xs = [w.x0 for w in all_walls] + [w.x1 for w in all_walls]
    ys = [w.y0 for w in all_walls] + [w.y1 for w in all_walls]
    plan_w = max(xs) - min(xs)
    plan_h = max(ys) - min(ys)
    if plan_w <= 0 or plan_h <= 0:
        return hor, ver, T

    max_dim = float(max(mask.shape[:2]))
    sep_min = max(4.0, 1.8 * T)
    sep_max = min(max(24.0, 0.06 * max_dim), HOLLOW_MAX_PLAN_SHARE * min(plan_w, plan_h))
    if sep_max < sep_min:
        return hor, ver, T

    max_line_t = max(2.2 * T, T + 3.0)
    h_cands = _collect_hollow_candidates(hor, mask, True, T, sep_min, sep_max, max_line_t)
    v_cands = _collect_hollow_candidates(ver, mask, False, T, sep_min, sep_max, max_line_t)
    if not h_cands or not v_cands:
        return hor, ver, T

    # Find the globally dominant separation cluster that appears in both horizontal and vertical walls.
    all_cands = h_cands + v_cands
    best_score = 0.0
    best_center = 0.0
    for c in all_cands:
        s = c[2]
        win = max(2.5, 0.25 * s)
        h_wt = sum(x[5] for x in h_cands if abs(x[2] - s) <= win)
        if h_wt <= 0.0:
            continue
        v_wt = sum(x[5] for x in v_cands if abs(x[2] - s) <= win)
        if v_wt <= 0.0:
            continue
        score = h_wt + v_wt
        if score > best_score:
            best_score = score
            best_center = s
    if best_score <= 0.0:
        return hor, ver, T

    win0 = max(2.5, 0.25 * best_center)
    cluster0 = [c for c in all_cands if abs(c[2] - best_center) <= win0]
    W_sep = _weighted_median(
        np.array([c[2] for c in cluster0], dtype=np.float64),
        np.array([c[5] for c in cluster0], dtype=np.float64),
    )
    if not (sep_min <= W_sep <= sep_max):
        return hor, ver, T

    tol_sep = max(2.5, 0.28 * W_sep)
    h_in = [c for c in h_cands if abs(c[2] - W_sep) <= tol_sep]
    v_in = [c for c in v_cands if abs(c[2] - W_sep) <= tol_sep]
    h_matched, h_side, h_spans = _match_hollow_pairs(h_in, W_sep, T)
    v_matched, v_side, v_spans = _match_hollow_pairs(v_in, W_sep, T)

    if len(h_matched) < 1 or len(v_matched) < 1 or (len(h_matched) + len(v_matched)) < HOLLOW_MIN_PAIRS:
        return hor, ver, T

    total_len = sum(w.length for w in all_walls)
    matched_len = sum(2.0 * c[5] for c in h_matched) + sum(2.0 * c[5] for c in v_matched)
    if total_len <= 0.0 or matched_len < HOLLOW_MIN_COVERAGE * total_len:
        return hor, ver, T

    matched_all = h_matched + v_matched
    m_seps = np.array([c[2] for c in matched_all], dtype=np.float64)
    m_ovs = np.array([c[5] for c in matched_all], dtype=np.float64)
    W_sep = _weighted_median(m_seps, m_ovs)
    if not (sep_min <= W_sep <= sep_max):
        return hor, ver, T
    mad = _weighted_median(np.abs(m_seps - W_sep), m_ovs)
    if mad > max(2.0, 0.20 * W_sep):
        return hor, ver, T

    # Once hollow-wall mode is confirmed, match across [0.55 * W_sep, 1.45 * W_sep] so thinner interior
    # partitions and thicker exterior walls also pair cleanly (longer real overlaps beat short hatch slivers).
    sec_lo = max(sep_min, 0.55 * W_sep)
    sec_hi = min(sep_max, 1.45 * W_sep)
    h_all_in = [c for c in h_cands if sec_lo <= c[2] <= sec_hi]
    v_all_in = [c for c in v_cands if sec_lo <= c[2] <= sec_hi]
    h_matched, _h_side, h_spans = _match_hollow_pairs(h_all_in, W_sep, T)
    v_matched, _v_side, v_spans = _match_hollow_pairs(v_all_in, W_sep, T)

    paired_h = {idx for i, j, *_ in h_matched for idx in (i, j)}
    paired_v = {idx for i, j, *_ in v_matched for idx in (i, j)}
    line_thicks = [hor[idx].thickness for idx in paired_h] + [ver[idx].thickness for idx in paired_v]
    median_line_t = float(np.median(line_thicks))
    T_eff = W_sep + median_line_t

    new_hor = _emit_consolidated_walls(hor, h_matched, h_spans, True, W_sep, T_eff)
    new_ver = _emit_consolidated_walls(ver, v_matched, v_spans, False, W_sep, T_eff)

    new_hor = _merge_collinear(new_hor, T_eff, JOIN_GAP_T * T_eff)
    new_ver = _merge_collinear(new_ver, T_eff, JOIN_GAP_T * T_eff)
    new_hor, new_ver = _drop_buried_walls(new_hor, new_ver)

    new_hor, new_ver = _snap_corners(new_hor, new_ver, T_eff)
    new_hor, new_ver = _snap_corners(new_hor, new_ver, T_eff)

    new_hor = _merge_collinear(new_hor, T_eff, OVERLAP_JOIN_T * T_eff, thick_ratio=2.6)
    new_ver = _merge_collinear(new_ver, T_eff, OVERLAP_JOIN_T * T_eff, thick_ratio=2.6)
    return new_hor, new_ver, T_eff


def _align_wall_axes(walls: list[Wall], T: float) -> list[Wall]:
    """Align non-overlapping collinear wall segments within ``min(3.0, 0.30 * T)`` and compatible thickness
    onto a length-weighted common axis so T-junctions and door gaps line up cleanly."""
    tol = min(ALIGN_MAX_PX, ALIGN_MAX_T * T)
    if len(walls) < 2 or tol <= 0.0:
        return list(walls)

    horiz = walls[0].horizontal
    spans = [_wall_span(w, horiz) for w in walls]
    lengths = [s[1] - s[0] for s in spans]
    order = sorted(range(len(walls)), key=lambda i: -lengths[i])

    # Each cluster: [member_indices, weighted_axis, total_weight]
    clusters: list[list] = []
    for idx in order:
        a0, a1, ap = spans[idx]
        alen = lengths[idx]
        at = walls[idx].thickness
        best_c: list | None = None
        best_d = tol + 1.0
        for cl in clusters:
            d = abs(ap - cl[1])
            if d > tol or d >= best_d:
                continue
            members: list[int] = cl[0]
            # Require compatible thickness and non-overlapping spans with every existing member.
            if any(
                max(at, walls[m].thickness) > THICK_RATIO_MAX * min(at, walls[m].thickness)
                for m in members
            ):
                continue
            if any(min(a1, spans[m][1]) - max(a0, spans[m][0]) > 0.0 for m in members):
                continue
            new_w = cl[2] + alen
            new_axis = (cl[1] * cl[2] + ap * alen) / new_w
            if abs(ap - new_axis) > tol or any(abs(spans[m][2] - new_axis) > tol for m in members):
                continue
            best_d = d
            best_c = cl
        if best_c is not None:
            best_c[0].append(idx)
            new_w = best_c[2] + alen
            best_c[1] = (best_c[1] * best_c[2] + ap * alen) / new_w
            best_c[2] = new_w
        else:
            clusters.append([[idx], ap, alen])

    aligned_pos: dict[int, float] = {}
    for members, axis, _ in clusters:
        if len(members) >= 2:
            for m in members:
                aligned_pos[m] = axis

    out: list[Wall] = []
    for idx, w in enumerate(walls):
        if idx not in aligned_pos:
            out.append(w)
        else:
            pos = aligned_pos[idx]
            if horiz:
                out.append(Wall(w.x0, pos, w.x1, pos, w.thickness, exterior=w.exterior))
            else:
                out.append(Wall(pos, w.y0, pos, w.y1, w.thickness, exterior=w.exterior))
    return out


def _drop_isolated_stubs(hor: list[Wall], ver: list[Wall], T: float) -> tuple[list[Wall], list[Wall]]:
    """Conservatively drop tiny floating stubs (< 3.5 * T) that touch no perpendicular wall (within 2.5 * T)
    and have no collinear neighbor within opening reach (<= 18 * T). Active only when total walls >= 6."""
    if len(hor) + len(ver) < STUB_MIN_WALLS:
        return hor, ver

    max_stub_len = STUB_MAX_LEN_T * T
    perp_tol = STUB_PERP_DIST_T * T
    collinear_gap = STUB_COLLINEAR_GAP_T * T

    def _touches_perp(w: Wall, perps: list[Wall], horiz: bool) -> bool:
        if horiz:
            hx0, hx1, hy, hhalf = w.x0, w.x1, w.y0, 0.5 * w.thickness
            for v in perps:
                vx, vhalf, vy0, vy1 = v.x0, 0.5 * v.thickness, v.y0, v.y1
                dx = max(0.0, hx0 - (vx + vhalf), (vx - vhalf) - hx1)
                dy = max(0.0, (hy - hhalf) - vy1, vy0 - (hy + hhalf))
                if dx <= perp_tol and dy <= perp_tol:
                    return True
        else:
            vx, vhalf, vy0, vy1 = w.x0, 0.5 * w.thickness, w.y0, w.y1
            for h in perps:
                hx0, hx1, hy, hhalf = h.x0, h.x1, h.y0, 0.5 * h.thickness
                dx = max(0.0, hx0 - (vx + vhalf), (vx - vhalf) - hx1)
                dy = max(0.0, (hy - hhalf) - vy1, vy0 - (hy + hhalf))
                if dx <= perp_tol and dy <= perp_tol:
                    return True
        return False

    def _has_collinear_neighbor(idx: int, same: list[Wall], horiz: bool) -> bool:
        w = same[idx]
        a0, a1, ap = _wall_span(w, horiz)
        for j, other in enumerate(same):
            if j == idx:
                continue
            b0, b1, bp = _wall_span(other, horiz)
            pos_tol = max(COLLINEAR_OFFSET_T * T, 0.5 * max(w.thickness, other.thickness))
            if abs(ap - bp) <= pos_tol and (max(a0, b0) - min(a1, b1)) <= collinear_gap:
                return True
        return False

    kept_hor = [
        w for i, w in enumerate(hor)
        if w.length >= max_stub_len or _touches_perp(w, ver, True) or _has_collinear_neighbor(i, hor, True)
    ]
    kept_ver = [
        w for i, w in enumerate(ver)
        if w.length >= max_stub_len or _touches_perp(w, hor, False) or _has_collinear_neighbor(i, ver, False)
    ]
    return kept_hor, kept_ver
