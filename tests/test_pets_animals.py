"""Unit tests for the Cute Animals pet art pack (postterra_sketchmapper.ui.pet_art_animals)."""
from __future__ import annotations

import math

import pytest
from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import pet_art_animals as pack

ALL_KINDS = [k for k, _ in pack.PACK_KINDS]
ALL_POSES = ("sit", "walk", "run", "play", "bow", "sleep", "hop", "happy")
REQUIRED_POSES = ("sit", "walk", "run", "play", "sleep", "hop", "happy")


def _opaque_pixels(img: QtGui.QImage) -> int:
    return sum(1 for x in range(img.width()) for y in range(img.height()) if img.pixelColor(x, y).alpha() > 0)


def _render_body(
    kind: str,
    pose: str,
    *,
    t: float = 0.4,
    blink: bool = False,
    look: float = 0.0,
    dark: bool = False,
    happy: bool = False,
    scale: float = 2.0,
) -> QtGui.QImage:
    w = int(pack.UNIT_W * scale) + 16
    h = int(pack.UNIT_H * scale) + 16
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.translate(8.0, 8.0)
        p.scale(scale, scale)
        pack.paint_body(p, kind, pose, t, blink, look, dark, happy)
    finally:
        p.end()
    return img


def _render_trick(kind: str, u: float, *, dark: bool = False, scale: float = 2.0) -> tuple[QtGui.QImage, QtGui.QImage, str, list]:
    w = int(pack.UNIT_W * scale) + 24
    h = int(pack.UNIT_H * scale) + 24
    body_img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    body_img.fill(Qt.transparent)
    p = QtGui.QPainter(body_img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.translate(12.0, 12.0)
        p.scale(scale, scale)
        draw_pose, sparkles = pack.trick_transform(p, kind, u)
        pack.paint_body(p, kind, draw_pose, u * 1.4, False, 0.0, dark, True)
    finally:
        p.end()

    overlay_img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    overlay_img.fill(Qt.transparent)
    p2 = QtGui.QPainter(overlay_img)
    try:
        p2.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p2.translate(12.0, 12.0)
        p2.scale(scale, scale)
        pack.paint_trick_overlay(p2, kind, u, dark)
    finally:
        p2.end()
    return body_img, overlay_img, draw_pose, sparkles


def _render_toy(kind: str, r: float = 7.0, spin: float = 0.0) -> QtGui.QImage:
    img = QtGui.QImage(36, 36, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.translate(18.0, 18.0)
        pack.paint_toy(p, kind, r, spin)
    finally:
        p.end()
    return img


def _render_treat(kind: str, size: float = 16.0, bite: float = 0.0) -> QtGui.QImage:
    img = QtGui.QImage(40, 40, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.translate(20.0, 22.0)
        pack.paint_treat(p, kind, size, bite)
    finally:
        p.end()
    return img


def test_pack_exports_and_metadata():
    assert pack.PACK_KINDS == [
        ("capybara", "Capybara"),
        ("red_panda", "Red Panda"),
        ("bunny", "Bunny"),
        ("fox", "Fox"),
        ("hamster", "Hamster"),
        ("axolotl", "Axolotl"),
    ]
    assert pack.PACK_RUN_SPEED == {
        "capybara": 44.0,
        "red_panda": 52.0,
        "bunny": 58.0,
        "fox": 60.0,
        "hamster": 54.0,
        "axolotl": 48.0,
    }
    for fn_name in ("paint_body", "head_anchor", "trick_transform", "paint_trick_overlay", "paint_toy", "paint_treat"):
        assert callable(getattr(pack, fn_name))


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("pose", ALL_POSES)
@pytest.mark.parametrize("dark", [False, True])
def test_every_species_renders_non_empty_across_poses_and_themes(kind, pose, dark, qapp):
    img = _render_body(kind, pose, t=0.45, dark=dark)
    assert _opaque_pixels(img) > 250


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_species_poses_themes_and_expressions_are_visibly_distinct(kind, qapp):
    light_sit = _render_body(kind, "sit", t=0.25, dark=False)
    dark_sit = _render_body(kind, "sit", t=0.25, dark=True)
    blink_sit = _render_body(kind, "sit", t=0.25, blink=True, dark=False)
    happy_sit = _render_body(kind, "sit", t=0.25, happy=True, dark=False)
    look_sit = _render_body(kind, "sit", t=0.25, look=1.0, dark=False)

    assert light_sit != dark_sit
    assert light_sit != blink_sit
    assert light_sit != happy_sit
    assert light_sit != look_sit

    # All required poses render distinctly from each other
    pose_imgs = {pose: _render_body(kind, pose, t=0.38, dark=False) for pose in REQUIRED_POSES}
    for i, p1 in enumerate(REQUIRED_POSES):
        for p2 in REQUIRED_POSES[i + 1:]:
            assert pose_imgs[p1] != pose_imgs[p2], f"{kind}: {p1} and {p2} looked identical"

    # Motion poses animate smoothly across time
    for pose in ("walk", "run", "play", "sleep", "happy"):
        assert _render_body(kind, pose, t=0.15) != _render_body(kind, pose, t=0.95), f"{kind} {pose} static"


def test_all_six_species_are_pairwise_distinct(qapp):
    imgs = {kind: _render_body(kind, "sit", t=0.25, dark=False) for kind in ALL_KINDS}
    for i, k1 in enumerate(ALL_KINDS):
        for k2 in ALL_KINDS[i + 1:]:
            assert imgs[k1] != imgs[k2], f"{k1} and {k2} rendered identically"


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("pose", ALL_POSES)
def test_head_anchor_returns_valid_finite_coordinates_in_unit_box(kind, pose):
    for t in (0.0, 0.35, 0.9, 1.7):
        anchor = pack.head_anchor(kind, pose, t)
        assert len(anchor) == 6
        cx, cy, tilt_deg, scale, eye_l, eye_r = anchor
        for val in (cx, cy, tilt_deg, scale):
            assert isinstance(val, (int, float))
            assert math.isfinite(val)
        assert 0.0 <= cx <= pack.UNIT_W
        assert 0.0 <= cy <= pack.UNIT_H
        assert 0.5 <= scale <= 1.5
        assert -90.0 <= tilt_deg <= 90.0

        assert isinstance(eye_l, tuple) and len(eye_l) == 2
        assert all(math.isfinite(v) for v in eye_l)
        assert 0.0 <= eye_l[0] <= pack.UNIT_W
        assert 0.0 <= eye_l[1] <= pack.UNIT_H

        if eye_r is not None:
            assert isinstance(eye_r, tuple) and len(eye_r) == 2
            assert all(math.isfinite(v) for v in eye_r)
            assert 0.0 <= eye_r[0] <= pack.UNIT_W
            assert 0.0 <= eye_r[1] <= pack.UNIT_H
            assert eye_r[0] > eye_l[0]


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("u", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("dark", [False, True])
def test_trick_transform_and_overlay_render_cleanly(kind, u, dark, qapp):
    body_img, overlay_img, draw_pose, sparkles = _render_trick(kind, u, dark=dark)
    assert draw_pose in ALL_POSES
    assert isinstance(sparkles, list) and len(sparkles) >= 1
    for sx, sy, sr, col in sparkles:
        assert math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sr) and sr > 0
        assert isinstance(col, str) and col.startswith("#")
        assert QtGui.QColor(col).isValid()
    assert _opaque_pixels(body_img) > 200
    assert _opaque_pixels(overlay_img) > 15


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_paint_toy_renders_and_spins_cleanly(kind, qapp):
    img0 = _render_toy(kind, r=7.0, spin=0.0)
    img1 = _render_toy(kind, r=7.0, spin=1.35)
    assert _opaque_pixels(img0) > 80
    assert _opaque_pixels(img1) > 80
    assert img0 != img1


def test_toys_are_distinct_across_species(qapp):
    imgs = {kind: _render_toy(kind, r=7.5, spin=0.2) for kind in ALL_KINDS}
    for i, k1 in enumerate(ALL_KINDS):
        for k2 in ALL_KINDS[i + 1:]:
            assert imgs[k1] != imgs[k2], f"toys for {k1} and {k2} looked identical"


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_paint_treat_renders_across_bite_stages(kind, qapp):
    img0 = _render_treat(kind, size=16.0, bite=0.0)
    img5 = _render_treat(kind, size=16.0, bite=0.5)
    img9 = _render_treat(kind, size=16.0, bite=0.9)

    assert _opaque_pixels(img0) > 60
    assert _opaque_pixels(img5) > 35
    assert _opaque_pixels(img9) > 15
    assert img0 != img5
    assert img5 != img9


def test_treats_are_distinct_across_species(qapp):
    imgs = {kind: _render_treat(kind, size=16.0, bite=0.0) for kind in ALL_KINDS}
    for i, k1 in enumerate(ALL_KINDS):
        for k2 in ALL_KINDS[i + 1:]:
            assert imgs[k1] != imgs[k2], f"treats for {k1} and {k2} looked identical"


def test_clamping_and_unknown_fallbacks_do_not_raise(qapp):
    img = _render_body("unknown_pet", "unknown_pose", t=0.5, dark=False)
    assert _opaque_pixels(img) > 200
    body_img, overlay_img, _, _ = _render_trick("capybara", 1.5, dark=False)
    assert _opaque_pixels(body_img) > 200
    assert _opaque_pixels(overlay_img) > 10
    assert _opaque_pixels(_render_treat("bunny", size=14.0, bite=-0.2)) > 40
    assert _opaque_pixels(_render_treat("bunny", size=14.0, bite=1.4)) > 10
