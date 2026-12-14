"""Loading a floor plan picture and finding its dark strokes (planpic.picture)."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
from PIL import Image

from postterra_sketchmapper.planpic import picture

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "floorplans")


def test_load_transparent_png_on_white():
    rgba = np.zeros((40, 50, 4), np.uint8)
    rgba[10:20, 10:20] = (0, 0, 0, 255)
    rgb = picture.load(rgba)
    assert rgb.shape == (40, 50, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[0, 0]) == (255, 255, 255) and tuple(rgb[39, 49]) == (255, 255, 255)
    assert tuple(rgb[15, 15]) == (0, 0, 0)


def test_load_transparent_png_file_on_white(tmp_path):
    rgba = np.zeros((30, 30, 4), np.uint8)
    rgba[5:10, 5:10] = (0, 0, 0, 255)
    path = tmp_path / "t.png"
    Image.fromarray(rgba, "RGBA").save(path)
    rgb = picture.load(str(path))
    assert tuple(rgb[20, 20]) == (255, 255, 255) and tuple(rgb[7, 7]) == (0, 0, 0)


def test_load_shrinks_big_pictures():
    big = np.full((4500, 6000, 3), 200, np.uint8)
    rgb = picture.load(big)
    assert max(rgb.shape[:2]) == picture.MAX_SIDE == 2400
    assert rgb.shape == (1800, 2400, 3)


def test_load_gray_array():
    rgb = picture.load(np.full((10, 12), 7, np.uint8))
    assert rgb.shape == (10, 12, 3) and rgb[0, 0, 2] == 7


def test_load_bad_file_says_so(tmp_path):
    path = tmp_path / "not_a_picture.png"
    path.write_text("this is text, not a picture")
    with pytest.raises(ValueError) as err:
        picture.load(str(path))
    assert str(err.value).startswith("Can't read that picture")


def test_load_missing_file_says_so(tmp_path):
    with pytest.raises(ValueError, match="^Can't read that picture"):
        picture.load(str(tmp_path / "nothing.png"))


def test_strokes_render():
    rgb = picture.load(os.path.join(DATA, "render_apartment.png"))
    s = picture.strokes(rgb)
    assert s.dark_background is True
    assert 38 <= s.background <= 46
    share = s.mask.mean()
    assert 0.01 <= share <= 0.05, share
    h, w = s.mask.shape
    for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        assert s.outside[y, x]


def test_strokes_line_plan():
    rgb = picture.load(os.path.join(DATA, "line_apartment.png"))
    truth = json.load(open(os.path.join(DATA, "line_apartment.json")))
    s = picture.strokes(rgb)
    assert s.dark_background is False
    assert s.threshold <= 140
    assert rgb.mean(axis=2)[s.mask].__lt__(128).mean() >= 0.9
    # The middle of the living room is blank paper: not a stroke, and not outside the building's walls.
    living = next(r for r in truth["rooms"] if r["name"] == "Living")
    x, y = int(living["x"] * truth["px_per_m"]), int(living["y"] * truth["px_per_m"])
    assert not s.mask[y, x]
    assert not s.outside[y, x]
    # The white margin is outside; the exterior wall at the left is a stroke.
    assert s.outside[5, 5]
    left = next(w for w in truth["walls"] if w["x0"] == w["x1"] and w["x0"] < 2)
    wy = int((left["y0"] + left["y1"]) / 2 * truth["px_per_m"])
    assert s.mask[wy + 20, int(left["x0"] * truth["px_per_m"])]


def test_strokes_threshold_override():
    rgb = picture.load(os.path.join(DATA, "line_apartment.png"))
    s = picture.strokes(rgb, threshold=10.0)
    assert s.threshold == 10.0
    assert s.mask.sum() < picture.strokes(rgb).mask.sum()


def test_strokes_blank_page_has_no_strokes():
    s = picture.strokes(np.full((60, 80, 3), 255, np.uint8))
    assert not s.mask.any() and s.outside.all()
