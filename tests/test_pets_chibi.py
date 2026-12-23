"""Unit tests for the Chibi Characters pet art pack (Neko Chibi, Kitsune Chibi, Mini Khubaib)."""
from __future__ import annotations

import math

import pytest
from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import pet_art_chibi

SPECIES = ("neko", "kitsune", "khubaib")
POSES = ("sit", "walk", "run", "play", "bow", "sleep", "hop", "happy")


def _opaque_pixels(img: QtGui.QImage) -> int:
    return sum(1 for x in range(img.width()) for y in range(img.height()) if img.pixelColor(x, y).alpha() > 0)


def _render_body(
    kind: str,
    pose: str = "sit",
    *,
    t: float = 0.4,
    blink: bool = False,
    look: float = 0.0,
    dark: bool = False,
    happy: bool = False,
    scale: float = 2.0,
) -> QtGui.QImage:
    w = int(pet_art_chibi.UNIT_W * scale) + 16
    h = int(pet_art_chibi.UNIT_H * scale) + 16
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.translate(8.0, 8.0)
        p.scale(scale, scale)
        pet_art_chibi.paint_body(p, kind, pose, t, blink, look, dark, happy)
    finally:
        p.end()
    return img


def _render_trick(kind: str, u: float, dark: bool = False) -> tuple[QtGui.QImage, str, list]:
    img = QtGui.QImage(96, 80, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.translate(16.0, 16.0)
        p.scale(2.0, 2.0)
        p.save()
        draw_pose, sparkles = pet_art_chibi.trick_transform(p, kind, u)
        pet_art_chibi.paint_body(p, kind, draw_pose, t=u * 1.4, blink=False, look=0.0, dark=dark, happy=True)
        p.restore()
        pet_art_chibi.paint_trick_overlay(p, kind, u, dark)
    finally:
        p.end()
    return img, draw_pose, sparkles


def _render_overlay_only(kind: str, u: float, dark: bool = False) -> QtGui.QImage:
    img = QtGui.QImage(80, 64, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.translate(8.0, 8.0)
        p.scale(2.0, 2.0)
        pet_art_chibi.paint_trick_overlay(p, kind, u, dark)
    finally:
        p.end()
    return img


def _render_toy(kind: str, r: float = 9.0, spin: float = 0.0) -> QtGui.QImage:
    img = QtGui.QImage(40, 40, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.translate(20.0, 20.0)
        pet_art_chibi.paint_toy(p, kind, r, spin)
    finally:
        p.end()
    return img


def _render_treat(kind: str, size: float = 18.0, bite: float = 0.0) -> QtGui.QImage:
    img = QtGui.QImage(48, 48, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.translate(24.0, 26.0)
        pet_art_chibi.paint_treat(p, kind, size, bite)
    finally:
        p.end()
    return img


# ---------------------------------------------------------------------------------------------- metadata contract
def test_pack_exports_and_metadata():
    assert pet_art_chibi.PACK_KINDS == [
        ("neko", "Neko Chibi"),
        ("kitsune", "Kitsune Chibi"),
        ("khubaib", "Mini Khubaib"),
    ]
    assert pet_art_chibi.PACK_RUN_SPEED == {
        "neko": 52.0,
        "kitsune": 54.0,
        "khubaib": 48.0,
    }
    for fn_name in (
        "paint_body",
        "head_anchor",
        "trick_transform",
        "paint_trick_overlay",
        "paint_toy",
        "paint_treat",
    ):
        assert callable(getattr(pet_art_chibi, fn_name))


# ---------------------------------------------------------------------------------------------- body rendering
@pytest.mark.parametrize("kind", SPECIES)
@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("dark", [False, True])
def test_body_renders_non_empty_across_all_species_poses_and_themes(kind, pose, dark, qapp):
    img = _render_body(kind, pose, t=0.45, dark=dark)
    assert _opaque_pixels(img) > 350


@pytest.mark.parametrize("pose", POSES)
def test_species_are_visibly_distinct_in_every_pose(pose, qapp):
    imgs = [_render_body(k, pose, t=0.4, dark=False) for k in SPECIES]
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            assert imgs[i] != imgs[j], f"{SPECIES[i]} vs {SPECIES[j]} in pose {pose}"


@pytest.mark.parametrize("kind", SPECIES)
def test_themes_expressions_poses_and_animation_are_distinct(kind, qapp):
    light_sit = _render_body(kind, "sit", t=0.0, dark=False)
    dark_sit = _render_body(kind, "sit", t=0.0, dark=True)
    blink_sit = _render_body(kind, "sit", t=0.0, blink=True, dark=False)
    happy_sit = _render_body(kind, "sit", t=0.0, happy=True, dark=False)
    look_l = _render_body(kind, "sit", t=0.0, look=-1.0, dark=False)
    look_r = _render_body(kind, "sit", t=0.0, look=1.0, dark=False)

    assert light_sit != dark_sit
    assert light_sit != blink_sit
    assert light_sit != happy_sit
    assert look_l != look_r

    # Every pose is visually distinct from every other pose
    pose_imgs = {pose: _render_body(kind, pose, t=0.35, dark=False) for pose in POSES}
    for i, p1 in enumerate(POSES):
        for p2 in POSES[i + 1:]:
            assert pose_imgs[p1] != pose_imgs[p2], f"{kind}: {p1} == {p2}"

    # Animations visibly evolve with time t
    for pose in POSES:
        assert _render_body(kind, pose, t=0.2) != _render_body(kind, pose, t=1.1), f"{kind}:{pose}"


# ---------------------------------------------------------------------------------------------- head_anchor
@pytest.mark.parametrize("kind", SPECIES)
@pytest.mark.parametrize("pose", POSES)
def test_head_anchor_valid_across_all_species_and_poses(kind, pose):
    cx, cy, tilt_deg, scale, eye_l, eye_r = pet_art_chibi.head_anchor(kind, pose, t=0.45)

    assert 6.0 <= cx <= 26.0
    assert 2.0 <= cy <= 16.0
    assert -30.0 <= tilt_deg <= 30.0
    assert 0.75 <= scale <= 1.15
    assert isinstance(eye_l, tuple) and len(eye_l) == 2
    assert isinstance(eye_r, tuple) and len(eye_r) == 2
    assert all(math.isfinite(v) for v in (cx, cy, tilt_deg, scale, eye_l[0], eye_l[1], eye_r[0], eye_r[1]))

    # Left eye is left of right eye, and both eyes sit cleanly below the crown anchor
    assert eye_l[0] < eye_r[0]
    assert 2.0 <= (eye_r[0] - eye_l[0]) <= 6.0
    assert cy < eye_l[1] and cy < eye_r[1]
    assert 4.0 <= eye_l[1] <= 20.0
    assert 4.0 <= eye_r[1] <= 20.0


# ---------------------------------------------------------------------------------------------- tricks
@pytest.mark.parametrize("kind", SPECIES)
@pytest.mark.parametrize("dark", [False, True])
def test_trick_transform_and_overlay_render_and_animate(kind, dark, qapp):
    frames = []
    overlays = []
    for u in (0.0, 0.35, 0.7, 1.0):
        img, draw_pose, sparkles = _render_trick(kind, u, dark=dark)
        assert draw_pose in POSES
        assert isinstance(sparkles, list) and len(sparkles) >= 1
        for sx, sy, sr, col in sparkles:
            assert 0.0 <= sx <= pet_art_chibi.UNIT_W
            assert 0.0 <= sy <= pet_art_chibi.UNIT_H
            assert sr > 0.0
            assert QtGui.QColor(col).isValid()
        assert _opaque_pixels(img) > 350
        frames.append(img)

        ov = _render_overlay_only(kind, u, dark=dark)
        assert _opaque_pixels(ov) > 35
        overlays.append(ov)

    # Animation visibly moves across progress u
    assert frames[0] != frames[1]
    assert frames[1] != frames[2]
    assert overlays[0] != overlays[1]
    assert overlays[1] != overlays[2]


def test_trick_overlays_are_distinct_across_species(qapp):
    ovs = [_render_overlay_only(k, 0.5, dark=False) for k in SPECIES]
    assert ovs[0] != ovs[1]
    assert ovs[0] != ovs[2]
    assert ovs[1] != ovs[2]


# ---------------------------------------------------------------------------------------------- toys & treats
def test_toys_render_non_empty_spin_and_are_distinct(qapp):
    shots0 = {k: _render_toy(k, r=9.0, spin=0.0) for k in SPECIES}
    shots1 = {k: _render_toy(k, r=9.0, spin=1.35) for k in SPECIES}

    for k in SPECIES:
        assert _opaque_pixels(shots0[k]) > 100, k
        assert _opaque_pixels(shots1[k]) > 100, k
        assert shots0[k] != shots1[k], f"{k} toy did not animate with spin"

    imgs = list(shots0.values())
    assert imgs[0] != imgs[1]
    assert imgs[0] != imgs[2]
    assert imgs[1] != imgs[2]


@pytest.mark.parametrize("kind", SPECIES)
def test_treat_renders_across_bites_with_crumbs(kind, qapp):
    b0 = _render_treat(kind, size=18.0, bite=0.0)
    b5 = _render_treat(kind, size=18.0, bite=0.5)
    b9 = _render_treat(kind, size=18.0, bite=0.9)

    assert _opaque_pixels(b0) > 80
    assert _opaque_pixels(b5) > 45
    assert _opaque_pixels(b9) > 25
    assert b0 != b5
    assert b5 != b9
    assert b0 != b9


def test_treats_are_distinct_across_species(qapp):
    shots = [_render_treat(k, size=18.0, bite=0.0) for k in SPECIES]
    assert shots[0] != shots[1]
    assert shots[0] != shots[2]
    assert shots[1] != shots[2]
