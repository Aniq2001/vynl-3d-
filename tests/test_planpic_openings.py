"""Doors and windows found in the walls of both fixtures (planpic.openings)."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from postterra_sketchmapper.planpic import model, openings, picture, straighten, walls

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "floorplans")


def _prepare(name: str):
    rgb = picture.load(os.path.join(DATA, name))
    s = picture.strokes(rgb)
    st = straighten.straighten(rgb, s)
    mask = st.rgb.astype(float).mean(axis=2) < s.threshold
    T = walls.typical_thickness(mask)
    found_walls = walls.find_walls(mask, T)
    scale = model.Scale.from_thickness(T, model.DEFAULT_WALL_M, guessed=True)
    return st, mask, T, found_walls, scale


def _to_px(H: np.ndarray, x_m: float, y_m: float, px_per_m: float) -> tuple[float, float]:
    p = H @ np.array([x_m * px_per_m, y_m * px_per_m, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def test_line_plan_openings():
    st, mask, T, found_walls, scale = _prepare("line_apartment.png")
    with open(os.path.join(DATA, "line_apartment.json"), encoding="utf-8") as fh:
        truth = json.load(fh)
    H = st.H / st.H[2, 2]
    k = math.sqrt(abs(np.linalg.det(H[:2, :2])))
    m_per_px = 1.0 / (truth["px_per_m"] * k)

    found = openings.find_openings(found_walls, st.rgb, mask, st.outside, scale)
    doors = [o for o in found if o.kind == "door"]
    windows = [o for o in found if o.kind == "window"]
    assert len(doors) == truth["doors"], (len(doors), len(windows), found)
    assert len(windows) == truth["windows"], (len(doors), len(windows), found)

    # Every found opening matches a distinct truth opening: same kind, middle within 0.6 m, width within 15 %.
    matched = set()
    ppm = truth["px_per_m"]
    for op in found:
        mx, my = (op.x0 + op.x1) / 2.0, (op.y0 + op.y1) / 2.0
        best = None
        for idx, t in enumerate(truth["openings"]):
            if idx in matched or t["kind"] != op.kind:
                continue
            tx0, ty0 = _to_px(H, t["x0"], t["y0"], ppm)
            tx1, ty1 = _to_px(H, t["x1"], t["y1"], ppm)
            tmx, tmy = (tx0 + tx1) / 2.0, (ty0 + ty1) / 2.0
            dist_m = math.hypot(mx - tmx, my - tmy) * m_per_px
            if best is None or dist_m < best[0]:
                best = (dist_m, idx, t)
        assert best is not None, op
        dist_m, idx, t = best
        assert dist_m <= 0.6, (op, t, dist_m)
        width_m = op.width * m_per_px
        assert abs(width_m - t["width_m"]) <= 0.15 * t["width_m"], (op, t, width_m)
        matched.add(idx)

    # Exterior walls are marked on the outer box, interior walls are not.
    assert any(w.exterior for w in found_walls)
    assert any(not w.exterior for w in found_walls)


def test_render_openings():
    st, mask, T, found_walls, scale = _prepare("render_apartment.png")
    found = openings.find_openings(found_walls, st.rgb, mask, st.outside, scale)
    doors = [o for o in found if o.kind == "door"]
    windows = [o for o in found if o.kind == "window"]
    assert len(doors) >= 4, (len(doors), len(windows), found)
    assert len(windows) >= 2, (len(doors), len(windows), found)

    for op in found:
        mx, my = (op.x0 + op.x1) / 2.0, (op.y0 + op.y1) / 2.0
        on_line = any(
            (op.horizontal and w.horizontal and abs(my - w.y0) <= T)
            or (not op.horizontal and not w.horizontal and abs(mx - w.x0) <= T)
            for w in found_walls
        )
        assert on_line, (op, T)


def test_openings_empty_walls():
    rgb = np.full((50, 60, 3), 255, dtype=np.uint8)
    mask = np.zeros((50, 60), dtype=bool)
    out = np.ones((50, 60), dtype=bool)
    assert openings.find_openings([], rgb, mask, out, model.Scale(0.01, 0.01)) == []
