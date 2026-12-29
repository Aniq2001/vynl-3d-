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


def test_load_uint16_and_float_0_1(tmp_path):
    u16 = np.full((20, 20), 65535, dtype=np.uint16)
    u16[5:15, 5:15] = 0
    rgb_arr = picture.load(u16)
    assert tuple(rgb_arr[0, 0]) == (255, 255, 255) and tuple(rgb_arr[10, 10]) == (0, 0, 0)

    p16 = tmp_path / "gray16.png"
    Image.fromarray(u16, mode="I;16").save(p16)
    rgb_file = picture.load(str(p16))
    assert tuple(rgb_file[0, 0]) == (255, 255, 255) and tuple(rgb_file[10, 10]) == (0, 0, 0)

    flt = np.ones((20, 20, 3), dtype=np.float32)
    flt[5:15, 5:15] = 0.0
    rgb_flt = picture.load(flt)
    assert tuple(rgb_flt[0, 0]) == (255, 255, 255) and tuple(rgb_flt[10, 10]) == (0, 0, 0)


def test_strokes_tightly_cropped_plan():
    img = np.full((120, 140, 3), 255, dtype=np.uint8)
    img[:10, :] = 0
    img[-10:, :] = 0
    img[:, :10] = 0
    img[:, -10:] = 0
    s = picture.strokes(img)
    assert not s.dark_background
    assert not s.outside.any()
    assert s.mask[5, 50] and not s.mask[60, 70]



def test_slider_keeps_the_shadow_correction():
    """The slider's value counts on the picture with its shadows evened out, not on the shaded one."""
    rgb = picture.load(os.path.join(DATA, "line_apartment.png")).astype(float)
    h, w = rgb.shape[:2]
    light = np.linspace(1.0, 0.45, w)[None, :, None] * np.linspace(1.0, 0.75, h)[:, None, None]
    shaded = np.clip(rgb * light, 0, 255).astype(np.uint8)
    auto = picture.strokes(shaded)
    assert auto.normalized
    moved = picture.strokes(shaded, threshold=auto.threshold + 1)
    assert moved.normalized and moved.threshold == auto.threshold + 1
    assert (moved.mask != auto.mask).mean() < 0.002
    assert (picture.stroke_mask(shaded, moved) != moved.mask).mean() < 0.002


def _cropped_at_the_walls(grey: int) -> np.ndarray:
    """Two rooms with a door between them, walls 14 px thick, the picture cropped along the outer walls."""
    img = np.full((420, 600, 3), 255, dtype=np.uint8)
    img[:14, :] = img[-14:, :] = img[:, :14] = img[:, -14:] = grey
    img[:180, 290:304] = img[250:, 290:304] = grey
    img[100:102, 60:200] = 0  # a thin black drawing line
    return img


@pytest.mark.parametrize("grey", [0, 60, 100])
def test_strokes_of_a_plan_cropped_along_its_grey_walls(grey):
    s = picture.strokes(_cropped_at_the_walls(grey))
    assert not s.dark_background and s.background > 200
    assert not s.outside.any()
    assert s.mask[5, 50] and s.mask[100, 296] and not s.mask[60, 100]


def test_a_render_with_a_narrow_dark_margin_is_not_a_cropped_plan():
    rgb = picture.load(os.path.join(DATA, "render_apartment.png"))
    s = picture.strokes(rgb)
    rows, cols = np.nonzero(~s.outside)
    crop = rgb[max(0, rows.min() - 6):rows.max() + 6, max(0, cols.min() - 6):cols.max() + 6]
    assert picture.strokes(crop).dark_background
