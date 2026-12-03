"""What the Plan (top) view draws, worked out without any drawing code: building footprints, a coloured bar on the
wall under each sticker (a square for roof stickers), wall lengths round the selected building, and the scale bar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .walls import ROOF, building_walls, sticker_wall

SCALE_STEPS = (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
LABEL_OFFSET = 1.2  # metres between a wall and its length label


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


def plan_geometry(buildings, stickers, selected_ids: set[int], selected_wall: tuple[int, int] | None) -> PlanGeometry:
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
    return g
