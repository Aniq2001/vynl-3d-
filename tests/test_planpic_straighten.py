"""Straightening a floor plan picture: wall lines, vanishing points and the homography (planpic.straighten)."""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from postterra_sketchmapper.planpic import picture, straighten

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "floorplans")
WHITE = (255, 255, 255)
CORNERS = ((0, 0), (0, -1), (-1, 0), (-1, -1))  # (row, column) of a picture's four corner pixels


@pytest.fixture(scope="module")
def render():
    rgb = picture.load(os.path.join(DATA, "render_apartment.png"))
    return rgb, picture.strokes(rgb)


@pytest.fixture(scope="module")
def line():
    rgb = picture.load(os.path.join(DATA, "line_apartment.png"))
    with open(os.path.join(DATA, "line_apartment.json"), encoding="utf-8") as fh:
        truth = json.load(fh)
    return rgb, picture.strokes(rgb), truth


def _off_square(seg) -> float:
    """How far a segment is from the nearest of horizontal and vertical, in degrees."""
    angle = math.degrees(math.atan2(seg.b[1] - seg.a[1], seg.b[0] - seg.a[0])) % 90.0
    return min(angle, 90.0 - angle)


def _long_segments_after(st, threshold: float, longer_than: float = 60.0, walls_only: bool = False):
    """The stroke segments of a straightened picture (re-thresholded gray, as the later steps do). ``walls_only``
    first drops the 1-2 px drawing lines (furniture, door leaves, windows, text; about 2-5 px once enlarged)."""
    mask = st.rgb.astype(float).mean(axis=2) < threshold
    if walls_only:
        mask = ndimage.binary_opening(mask, np.ones((5, 5), bool))
    return [g for g in straighten.segments(mask) if math.dist(g.a, g.b) > longer_than]


def _length_share(segs, limit_deg: float) -> float:
    """The share of the segments' total length that is within ``limit_deg`` of square."""
    total = sum(g.length for g in segs)
    return sum(g.length for g in segs if _off_square(g) <= limit_deg) / total


def _apply(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(H, float).T
    return p[:, :2] / p[:, 2:3]


def _outer_corners_px(truth) -> np.ndarray:
    """The outer faces' corners of the exterior walls, in line-plan pixels: TL, TR, BR, BL."""
    ext = [w for w in truth["walls"] if w["thickness_m"] == truth["exterior_m"]]
    half = truth["exterior_m"] / 2
    x0 = min(min(w["x0"], w["x1"]) for w in ext) - half
    x1 = max(max(w["x0"], w["x1"]) for w in ext) + half
    y0 = min(min(w["y0"], w["y1"]) for w in ext) - half
    y1 = max(max(w["y0"], w["y1"]) for w in ext) + half
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) * truth["px_per_m"]


def _wall_corners_px(truth) -> np.ndarray:
    """The exterior walls' centre-line corners (solid wall in every picture), in line-plan pixels."""
    ext = [w for w in truth["walls"] if w["thickness_m"] == truth["exterior_m"]]
    xs = sorted({w["x0"] for w in ext} | {w["x1"] for w in ext})
    ys = sorted({w["y0"] for w in ext} | {w["y1"] for w in ext})
    return np.array([(xs[0], ys[0]), (xs[-1], ys[0]), (xs[-1], ys[-1]), (xs[0], ys[-1])]) * truth["px_per_m"]


def _dark_at(st, threshold: float, pts) -> list[bool]:
    gray = st.rgb.astype(float).mean(axis=2)
    out = []
    for x, y in pts:
        xi, yi = int(round(x)), int(round(y))
        out.append(0 <= yi < gray.shape[0] and 0 <= xi < gray.shape[1] and gray[yi, xi] < threshold)
    return out


def _camera_picture(rgb: np.ndarray, tilt_deg: float = -28.0, turn_deg: float = -4.0, focal: float = 1.2,
                    pad: float = 0.25):
    """The plan as a real camera photographs it: the principal point at the centre of the (white-padded) picture,
    the plan turned ``turn_deg`` in its own plane, the camera tilted ``tilt_deg`` about the picture's x axis and
    looking at the plan's centre from ``focal`` x the picture width. That is the plane homography K·[r1 r2 t]
    (K·R·K⁻¹ after moving the plan to where the turned camera looks, so it stays in frame). Returns the picture and
    H_test (line-plan pixels -> picture pixels). The far side is at the top, as in the render."""
    h, w = rgb.shape[:2]
    W, H = int(round(w * (1 + 2 * pad))), int(round(h * (1 + 2 * pad)))
    f = focal * W
    K = np.array([[f, 0.0, (W - 1) / 2], [0.0, f, (H - 1) / 2], [0.0, 0.0, 1.0]])
    a, g = math.radians(tilt_deg), math.radians(turn_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    rz = np.array([[math.cos(g), -math.sin(g), 0.0], [math.sin(g), math.cos(g), 0.0], [0.0, 0.0, 1.0]])
    R = rx @ rz
    u0, v0 = (w - 1) / 2, (h - 1) / 2
    t = np.array([0.0, 0.0, f]) - u0 * R[:, 0] - v0 * R[:, 1]
    h_test = K @ np.column_stack([R[:, 0], R[:, 1], t])
    # Pillow samples pixel (i, j) at its corner-based centre (i + 0.5, j + 0.5): shift by half a pixel both ways.
    half = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    back = half @ np.linalg.inv(h_test) @ np.linalg.inv(half)
    back = back / back[2, 2]
    img = Image.fromarray(rgb).transform((W, H), Image.PERSPECTIVE, tuple(back.ravel()[:8]), Image.BILINEAR,
                                         fillcolor=WHITE)
    return np.asarray(img), h_test


def test_render_vanishing_points(render):
    rgb, s = render
    segs = straighten.segments(s.mask)
    across = [g for g in segs if g.family == 0]
    updown = [g for g in segs if g.family == 1]
    assert len(across) >= 10 and len(updown) >= 10, (len(across), len(updown))
    v = straighten.vanishing_point(updown)
    assert v.shape == (3,) and abs(np.linalg.norm(v) - 1.0) < 1e-9
    x, y = v[0] / v[2], v[1] / v[2]
    assert y < -600 and 150 < x < 450, (x, y)
    h = straighten.vanishing_point(across)
    assert abs(np.linalg.norm(h) - 1.0) < 1e-9
    assert abs(h[2]) < 1e-4 * abs(h[0]) or h[0] / h[2] > 2000, h


def test_render_walls_square_after(render):
    rgb, s = render
    st = straighten.straighten(rgb, s)
    assert st.note == "Straightened: the picture was taken at an angle."
    assert st.rgb.dtype == np.uint8 and st.rgb.ndim == 3 and st.rgb.shape[:2] == st.outside.shape
    assert st.outside.dtype == bool and st.outside[0, 0] and not st.outside.all()
    assert 1500 <= max(st.rgb.shape[:2]) <= 1800, st.rgb.shape
    long = _long_segments_after(st, s.threshold)
    assert len(long) >= 20, len(long)
    # The black wall tops - all the long lines - are square.
    worst = max(_off_square(g) for g in long if g.length > 150)
    assert worst <= 1.0, worst
    # A few short dark strokes are not on the wall tops' plane (a wall's black end face, which stands upright; the
    # kitchen counter's edges), and no homography of the plane squares those. They are a sliver of the length.
    assert _length_share(long, 1.0) >= 0.93, _length_share(long, 1.0)


def test_line_plan_untouched(line):
    rgb, s, truth = line
    st = straighten.straighten(rgb, s)
    assert st.note == ""
    H = st.H / st.H[2, 2]
    assert abs(H[2, 0]) < 1e-6 and abs(H[2, 1]) < 1e-6
    assert abs(H[0, 1]) < 1e-6 and abs(H[1, 0]) < 1e-6  # no turn either
    assert H[0, 0] > 0 and H[0, 0] == pytest.approx(H[1, 1], rel=1e-9)
    assert 1500 <= max(st.rgb.shape[:2]) <= 1800, st.rgb.shape
    # H maps the original pixels onto the straightened picture: the wall corners are still dark there.
    assert all(_dark_at(st, s.threshold, _apply(H, _wall_corners_px(truth))))


def test_rotated_line_plan_squared(line):
    rgb, _, truth = line
    turned = np.asarray(Image.fromarray(rgb).rotate(4, expand=True, fillcolor=WHITE))
    s = picture.strokes(turned)
    st = straighten.straighten(turned, s)
    assert st.note.startswith("Turned"), st.note
    degrees = float(re.search(r"([0-9.]+)°", st.note).group(1))
    assert abs(degrees - 4.0) <= 0.2, st.note
    long = _long_segments_after(st, s.threshold, walls_only=True)
    assert len(long) >= 20, len(long)
    # The 4° turn (nearest-pixel) left a 1-px staircase on every edge, which tilts a short piece of edge by up to
    # atan(1 / length): 0.5° can only be told apart on lines over about 120 px. Those are all square within 0.5°,
    # and so is nearly all of the walls' length.
    worst = max(_off_square(g) for g in long if g.length > 150)
    assert worst <= 0.5, worst
    assert _length_share(long, 0.5) >= 0.98, _length_share(long, 0.5)


def test_perspective_line_plan_squared(line):
    rgb, _, truth = line
    photo, h_test = _camera_picture(rgb)
    s = picture.strokes(photo)
    st = straighten.straighten(photo, s)
    assert st.note == "Straightened: the picture was taken at an angle."
    long = _long_segments_after(st, s.threshold)
    assert len(long) >= 20, len(long)
    worst = max(_off_square(g) for g in long)
    assert worst <= 1.0, worst
    whole = st.H @ h_test  # line-plan pixels -> straightened pixels
    tl, tr, br, bl = _apply(whole, _outer_corners_px(truth))
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    corners = _outer_corners_px(truth)
    true_ratio = (corners[1, 0] - corners[0, 0]) / (corners[3, 1] - corners[0, 1])
    assert width / height == pytest.approx(true_ratio, rel=0.05), (width / height, true_ratio)
    assert all(_dark_at(st, s.threshold, _apply(whole, _wall_corners_px(truth))))
    # H keeps the building in front (w > 0) and unmirrored (det > 0).
    building = np.c_[_apply(h_test, _wall_corners_px(truth)), np.ones(4)] @ st.H.T
    assert np.all(building[:, 2] > 0) and np.linalg.det(st.H) > 0
    # The padding beyond the photo is the background colour and counts as outside.
    background = np.median(photo[s.outside], axis=0)
    for y, x in CORNERS:
        assert st.outside[y, x], (y, x)
        assert np.abs(st.rgb[y, x].astype(float) - background).max() <= 2, (y, x, st.rgb[y, x], background)


@pytest.mark.parametrize("threshold", [None, 128.0])
def test_tight_crop_padding_is_not_a_stroke(line, threshold):
    """A plan cropped along the middle of its exterior walls: the border is mostly wall, so the border's colour and
    even the "outside" flood-filled from it are black. The padding the warp adds must still not be a stroke, or
    re-thresholding the straightened picture turns it into one big stroke along the border. ``threshold`` 128 is
    the "Wall darkness" slider."""
    rgb, _, truth = line
    turned = np.asarray(Image.fromarray(rgb).rotate(0.8, resample=Image.BICUBIC, fillcolor=WHITE))
    x0, y0, x1, y1 = (round(v) for v in _wall_corners_px(truth)[[0, 2]].ravel())  # centre-line corners TL, BR
    tight = np.ascontiguousarray(turned[y0:y1, x0:x1])
    s = picture.strokes(tight, threshold=threshold)
    border = np.concatenate([tight[0], tight[-1], tight[:, 0], tight[:, -1]])
    assert float(np.median(border)) < 128 and s.mask.any()  # the case at hand: walls along most of the border
    st = straighten.straighten(tight, s)
    assert st.note.startswith("Turned"), st.note
    gray = st.rgb.astype(float).mean(axis=2)
    for y, x in CORNERS:
        assert st.outside[y, x] and gray[y, x] >= s.threshold, (y, x, st.rgb[y, x], s.threshold)
    mask = gray < s.threshold
    band = 10
    assert not (mask[:band].any() or mask[-band:].any() or mask[:, :band].any() or mask[:, -band:].any())


def test_blank_page_is_left_alone():
    rgb = np.full((120, 160, 3), 255, np.uint8)
    st = straighten.straighten(rgb, picture.strokes(rgb))
    assert st.note == ""
    assert st.rgb.dtype == np.uint8 and st.rgb.shape[:2] == st.outside.shape and st.outside.all()
