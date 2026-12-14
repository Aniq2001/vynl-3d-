"""Walls from the straightened picture: the typical wall thickness and square wall rectangles (planpic.walls)."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest
from scipy import ndimage

from postterra_sketchmapper.planpic import picture, straighten, walls

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "floorplans")


def _straightened(name: str):
    """The straightened picture's stroke mask (re-thresholded gray, as ``detect`` does) and its homography."""
    rgb = picture.load(os.path.join(DATA, name))
    s = picture.strokes(rgb)
    st = straighten.straighten(rgb, s)
    mask = st.rgb.astype(float).mean(axis=2) < s.threshold
    return mask, st.H


@pytest.fixture(scope="module")
def line():
    mask, H = _straightened("line_apartment.png")
    with open(os.path.join(DATA, "line_apartment.json"), encoding="utf-8") as fh:
        truth = json.load(fh)
    H = H / H[2, 2]
    k = math.sqrt(abs(np.linalg.det(H[:2, :2])))  # the line plan's H is a similarity: straightened px per plan px
    T = walls.typical_thickness(mask)
    return mask, H, k, truth, T, walls.find_walls(mask, T)


@pytest.fixture(scope="module")
def render():
    mask, _ = _straightened("render_apartment.png")
    T = walls.typical_thickness(mask)
    return mask, T, walls.find_walls(mask, T)


def _to_px(H, x_m: float, y_m: float, px_per_m: float) -> tuple[float, float]:
    p = H @ np.array([x_m * px_per_m, y_m * px_per_m, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def test_line_plan_thickness(line):
    mask, H, k, truth, T, _ = line
    interior = truth["interior_m"] * truth["px_per_m"] * k
    exterior = truth["exterior_m"] * truth["px_per_m"] * k
    assert abs(T - interior) <= 0.15 * interior or abs(T - exterior) <= 0.15 * exterior, (T, interior, exterior)


def test_line_plan_wall_length(line):
    mask, H, k, truth, T, found = line
    m_per_px = 1.0 / (truth["px_per_m"] * k)
    total = sum(w.length for w in found) * m_per_px
    expected = truth["wall_axis_length_m"] - sum(o["width_m"] for o in truth["openings"])
    assert abs(total - expected) <= 0.10 * expected, (total, expected, len(found))


def test_line_plan_no_furniture_walls(line):
    """No wall runs through a piece of furniture (bed, sofa, table, kitchen counter, bath tub): their 2-px outlines,
    like the door swings, the window lines and the room names, are drawing lines, not walls."""
    mask, H, k, truth, T, found = line
    ppm = truth["px_per_m"]
    inset = 0.1  # metres: the box's own outline is a drawing line, its inside must hold no wall at all
    for x0, y0, x1, y1 in truth["furniture"]:
        ax, ay = _to_px(H, x0 + inset, y0 + inset, ppm)
        bx, by = _to_px(H, x1 - inset, y1 - inset, ppm)
        for w in found:
            body = w.polygon().bounds
            inside_x = min(body[2], bx) - max(body[0], ax)
            inside_y = min(body[3], by) - max(body[1], ay)
            assert not (inside_x > 0 and inside_y > 0), ((x0, y0, x1, y1), w)


def test_line_plan_walls_square_and_well_formed(line):
    *_, found = line
    assert found
    for w in found:
        assert (w.y0 == w.y1 and w.x0 < w.x1) or (w.x0 == w.x1 and w.y0 < w.y1), w
        assert w.thickness > 0 and w.exterior is False


def test_render_walls(render):
    mask, T, found = render
    assert len(found) >= 15, len(found)
    for w in found:
        assert (w.y0 == w.y1 and w.x0 < w.x1) or (w.x0 == w.x1 and w.y0 < w.y1), w
    # The wall bodies cover most of the stroke mask's thick parts (the thin lines dropped).
    size = max(1, int(round(T / 2.0)))
    thick = ndimage.binary_opening(mask, np.ones((size, size), bool))
    bodies = np.zeros_like(mask)
    h, wd = mask.shape
    for w in found:
        x0, y0, x1, y1 = w.polygon().bounds
        bodies[max(0, int(math.floor(y0))):min(h, int(math.ceil(y1))),
               max(0, int(math.floor(x0))):min(wd, int(math.ceil(x1)))] = True
    covered = (thick & bodies).sum() / max(1, thick.sum())
    assert covered >= 0.70, (covered, len(found), T)


def test_typical_thickness_of_a_drawn_grid():
    """Walls 9 px thick in a grid, a few 2-px drawing lines: the walls win."""
    m = np.zeros((400, 400), bool)
    for c in (50, 200, 350):
        m[c - 4:c + 5, 40:361] = True
        m[40:361, c - 4:c + 5] = True
    m[100:102, 80:180] = True
    m[260:360, 280:282] = True
    assert walls.typical_thickness(m) == pytest.approx(9.0, abs=1.0)


def test_find_walls_closes_corners_and_drops_specks():
    """A square room of 10-px walls, a speck of text and a 2-px line: four walls, their ends at the far faces."""
    m = np.zeros((300, 300), bool)
    m[45:55, 45:255] = True     # top
    m[245:255, 45:255] = True   # bottom
    m[45:255, 45:55] = True     # left
    m[45:255, 245:255] = True   # right
    m[120:126, 120:126] = True  # a speck
    m[150:152, 70:220] = True   # a thin drawing line
    found = walls.find_walls(m, walls.typical_thickness(m))
    assert len(found) == 4, found
    hor = sorted((w for w in found if w.horizontal), key=lambda w: w.y0)
    ver = sorted((w for w in found if not w.horizontal), key=lambda w: w.x0)
    assert len(hor) == 2 and len(ver) == 2
    for w in hor:
        assert w.x0 == pytest.approx(45, abs=2) and w.x1 == pytest.approx(255, abs=2)
        assert w.thickness == pytest.approx(10, abs=1.5)
    for w in ver:
        assert w.y0 == pytest.approx(45, abs=2) and w.y1 == pytest.approx(255, abs=2)
    assert hor[0].y0 == pytest.approx(50, abs=1) and ver[1].x0 == pytest.approx(250, abs=1)  # pixel edges


def test_find_walls_on_an_empty_mask():
    m = np.zeros((50, 60), bool)
    assert walls.typical_thickness(m) == 0.0
    assert walls.find_walls(m, 0.0) == []
