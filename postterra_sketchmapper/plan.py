"""What the Plan (top) view draws, worked out without any drawing code: building footprints, a coloured bar on the
wall under each sticker (a square for roof stickers), wall lengths round the selected building, and the scale bar.

The architectural look adds 45° hatching inside the footprints, dimension lines (with ticks and extension lines)
round the selected building, a striped scale bar and a half-filled north arrow.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely

from .walls import ROOF, building_walls, sticker_wall

SCALE_STEPS = (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
LABEL_OFFSET = 1.2  # metres between a wall and its length label
HATCH_MAX_LINES = 20000  # the hatching of a huge site is spaced wider so it never draws more lines than this
TICK = 0.35  # a dimension tick's length, as a share of the dimension line's offset from the wall


def main_color(image: np.ndarray) -> tuple[int, int, int]:
    """The mean colour of the picture's solid pixels (grey when it has none)."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    rgb = img[..., :3].reshape(-1, 3).astype(float)
    if img.shape[-1] >= 4:
        rgb = rgb[img[..., 3].reshape(-1) > 128]
    if len(rgb) == 0:
        return (128, 128, 128)
    r, g, b = np.round(rgb.mean(axis=0)).astype(int)
    return int(r), int(g), int(b)


def scale_bar_length(view_width_m: float) -> float:
    """The longest round length that is at most a quarter of the view's width."""
    fits = [s for s in SCALE_STEPS if s <= view_width_m / 4]
    return float(fits[-1]) if fits else SCALE_STEPS[0]


def length_label(m: float) -> str:
    return f"{m:.0f} m" if m >= 10 else f"{m:.1f} m"


@dataclass
class PlanGeometry:
    footprints: list = field(default_factory=list)  # (building id, exterior XY, [hole XY])
    marks: list = field(default_factory=list)  # (sticker index, p0, p1, rgb): a bar along the wall
    roof_marks: list = field(default_factory=list)  # (sticker index, centre XY, size, rgb)
    labels: list = field(default_factory=list)  # (XY, text)
    selected: set = field(default_factory=set)
    dimensions: list = field(default_factory=list)  # (building id, Dimension), for the walls that get labels


@dataclass
class Dimension:
    """A dimension line along a wall, set off outside it, with a 45° tick at both ends."""
    line: tuple  # (start XY, end XY)
    extensions: list  # [(wall end XY, just past the line XY)] at both ends
    ticks: list  # [(XY, XY)] 45° strokes through both ends of the line
    label_pos: np.ndarray  # where the length goes: outside the line
    text: str


def hatch_lines(rings, spacing: float, max_lines: int = HATCH_MAX_LINES) -> list:
    """45° hatching inside each (exterior XY, [hole XY]) footprint, *spacing* apart (doubled until there are at most
    *max_lines* pieces), as (start XY, end XY) pairs. The lines start from one common origin, so neighbouring
    footprints are hatched in line."""
    polys = []
    for ext, holes in rings:
        try:
            poly = shapely.Polygon(np.asarray(ext, float)[:, :2], [np.asarray(h, float)[:, :2] for h in holes])
        except (ValueError, TypeError):
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty and poly.area > 0:
            polys.append(poly)
    if not polys or not spacing > 0:
        return []
    bounds = np.array([p.bounds for p in polys])  # minx, miny, maxx, maxy
    lo = bounds[:, 0] - bounds[:, 3]  # the lines are x - y = c: c runs over these spans
    hi = bounds[:, 2] - bounds[:, 1]
    step = float(spacing) * np.sqrt(2.0)
    while float(np.sum((hi - lo) / step + 1)) > max_lines:
        step *= 2.0
    while True:
        out = []
        for poly, (minx, _miny, maxx, _maxy), c0, c1 in zip(polys, bounds, lo, hi):
            cs = np.arange(np.ceil(c0 / step), np.floor(c1 / step) + 1) * step
            if not len(cs):
                continue
            x0, x1 = minx - 1.0, maxx + 1.0
            coords = np.stack([np.stack([np.full_like(cs, x0), x0 - cs], 1),
                               np.stack([np.full_like(cs, x1), x1 - cs], 1)], 1)
            pieces = shapely.get_parts(shapely.intersection(shapely.linestrings(coords), poly))
            for piece in pieces:
                if shapely.get_type_id(piece) != 1 or piece.length <= 0:  # points where a line grazes a corner
                    continue
                xy = np.asarray(piece.coords, float)
                out.append((xy[0], xy[-1]))
        if len(out) <= max_lines:
            return out
        step *= 2.0


def _dimension(a: np.ndarray, b: np.ndarray, normal: np.ndarray, offset: float) -> Dimension:
    d = b - a
    u = d / (np.hypot(*d) or 1.0)
    n = normal
    la, lb = a + offset * n, b + offset * n
    tick = (u + n) / np.sqrt(2.0) * (offset * TICK / 2)
    return Dimension(line=(la, lb),
                     extensions=[(a.copy(), a + offset * 1.25 * n), (b.copy(), b + offset * 1.25 * n)],
                     ticks=[(la - tick, la + tick), (lb - tick, lb + tick)],
                     label_pos=(la + lb) / 2 + offset * 0.6 * n,
                     text=length_label(float(np.hypot(*d))))


def dimension_lines(polygon, walls, offset: float) -> list[Dimension]:
    """One dimension per wall, from the wall's first point to its last, set *offset* off it, away from the solid
    (a closed courtyard, whose first and last points meet, is measured along its longest side)."""
    del polygon  # the walls already carry the footprint
    out = []
    for w in walls:
        a, b = np.asarray(w.segments[0][0], float), np.asarray(w.segments[-1][1], float)
        if np.hypot(*(b - a)) < 1e-6:
            a, b = (np.asarray(p, float) for p in max(w.segments, key=lambda s: float(np.hypot(*(s[1] - s[0])))))
        d = b - a
        length = float(np.hypot(*d))
        if length < 1e-6:
            continue
        normal = np.array([d[1], -d[0]]) / length  # the solid is on the left of the wall's direction
        out.append(_dimension(a, b, normal, float(offset)))
    return out


def scale_bar_blocks(length_px: float, n: int = 4) -> list[tuple[float, float, bool]]:
    """The scale bar's blocks, (start, end, filled), from 0 to *length_px*: filled and empty in turn."""
    w = float(length_px) / max(1, int(n))
    return [(i * w, (i + 1) * w, i % 2 == 0) for i in range(max(1, int(n)))]


def north_arrow(cx: float, cy: float, size: float) -> tuple[np.ndarray, np.ndarray]:
    """A north arrow *size* tall centred on (cx, cy), y up: (filled left half, outlined right half), as triangles.
    The tip is at (cx, cy + size/2)."""
    tip = (cx, cy + size / 2)
    notch = (cx, cy - size * 0.25)
    filled = np.array([tip, (cx - size * 0.36, cy - size / 2), notch], float)
    outline = np.array([tip, notch, (cx + size * 0.36, cy - size / 2)], float)
    return filled, outline


def _facing_segment(wall, c, h):
    """The wall's segment nearest to *c* among those facing along *h*: (a, b, t) or None."""
    best = None
    for a, b in wall.segments:
        d = b - a
        l2 = float(d @ d)
        if l2 <= 0 or (d[1] * h[0] - d[0] * h[1]) / np.sqrt(l2) <= 0.7:
            continue
        t = min(1.0, max(0.0, float((c - a) @ d) / l2))
        dist = float(np.hypot(*(c - (a + t * d))))
        if best is None or dist < best[0]:
            best = (dist, a, b, t)
    return None if best is None else best[1:]


def plan_geometry(buildings, stickers, selected_ids: set[int], selected_wall: tuple[int, int] | None,
                  dim_offset: float = 1.0) -> PlanGeometry:
    g = PlanGeometry(selected=set(selected_ids))
    by_id = {b.id: b for b in buildings}
    walls_of: dict[int, list] = {}

    def walls(bid):
        if bid not in walls_of:
            walls_of[bid] = building_walls(by_id[bid].polygon)
        return walls_of[bid]

    for b in buildings:
        poly = b.polygon
        g.footprints.append((b.id, np.asarray(poly.exterior.coords, float)[:, :2],
                             [np.asarray(r.coords, float)[:, :2] for r in poly.interiors]))

    for i, st in enumerate(stickers):
        n = np.asarray(st.normal, float)
        n = n / (np.linalg.norm(n) or 1.0)
        rgb = main_color(st.image)
        c = np.asarray(st.center, float)[:2]
        if n[2] > 0.7:
            g.roof_marks.append((i, c.copy(), float(min(st.width, st.height)), rgb))
            continue
        h = n[:2] / (np.hypot(*n[:2]) or 1.0)
        bid = getattr(st, "building_id", None)
        for cand in ([bid] if bid in by_id else list(by_id)):  # a sticker on a plain mesh: try every building
            k = sticker_wall(walls(cand), st.center, n)
            if k is None or k == ROOF:
                continue
            seg = _facing_segment(walls(cand)[k], c, h)
            if seg is None:
                continue
            a, b, t = seg
            seg_len = float(np.hypot(*(b - a)))
            half = min(float(st.width), seg_len) / 2
            t = min(max(t, half / seg_len), 1 - half / seg_len)  # keep the bar on its wall at corners
            mid = a + t * (b - a)
            u = (b - a) / seg_len
            g.marks.append((i, mid - half * u, mid + half * u, rgb))
            break

    labelled = sorted(b for b in selected_ids if b in by_id)
    if selected_wall is not None and selected_wall[0] in by_id and selected_wall[0] not in selected_ids:
        labelled.append(selected_wall[0])  # e.g. the wall of the selected sticker: only that wall is named
    for bid in labelled:
        for w in walls(bid):
            if bid not in selected_ids and selected_wall != (bid, w.index):
                continue
            a, b = max(w.segments, key=lambda s: float(np.hypot(*(s[1] - s[0]))))
            d = b - a
            normal = np.array([d[1], -d[0]]) / (np.hypot(*d) or 1.0)
            pos = (a + b) / 2 + LABEL_OFFSET * normal
            text = length_label(w.length)
            if selected_wall == (bid, w.index):
                text = f"{w.name} · {text}"
            g.labels.append((pos, text))
            for dim in dimension_lines(by_id[bid].polygon, [w], dim_offset):
                if selected_wall == (bid, w.index):
                    dim.text = f"{w.name} · {dim.text}"
                g.dimensions.append((bid, dim))
    return g
