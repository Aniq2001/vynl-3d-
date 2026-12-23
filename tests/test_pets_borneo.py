"""Unit tests for the Sarawak / Borneo Wildlife pet art pack (Hornbill, Baby Orangutan, Sun Bear)."""
from __future__ import annotations

import math

import pytest
from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import pet_art_borneo as borneo

KINDS = ["hornbill", "orangutan", "sun_bear"]
POSES = ["sit", "walk", "run", "play", "bow", "sleep", "hop", "happy"]


def _render_body(kind: str, pose: str = "sit", t: float = 0.4, blink: bool = False,
                 look: float = 0.0, dark: bool = False, happy: bool = False,
                 w: int = 96, h: int = 72) -> QtGui.QImage:
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        sx, sy = w / borneo.UNIT_W, h / borneo.UNIT_H
        s = min(sx, sy)
        p.translate((w - borneo.UNIT_W * s) * 0.5, h - borneo.UNIT_H * s)
        p.scale(s, s)
        borneo.paint_body(p, kind, pose, t, blink, look, dark, happy)
    finally:
        p.end()
    return img


def _opaque_count(img: QtGui.QImage) -> int:
    return sum(
        1 for y in range(img.height()) for x in range(img.width())
        if img.pixelColor(x, y).alpha() > 0
    )


def _img_bytes(img: QtGui.QImage) -> bytes:
    return img.constBits().tobytes()


# --------------------------------------------------------------------------- contract & metadata

def test_pack_exports_exact_contract():
    assert borneo.PACK_KINDS == [
        ("hornbill", "Hornbill (Kenyalang)"),
        ("orangutan", "Baby Orangutan"),
        ("sun_bear", "Sun Bear"),
    ]
    assert borneo.PACK_RUN_SPEED == {
        "hornbill": 58.0,
        "orangutan": 50.0,
        "sun_bear": 48.0,
    }
    for fn_name in ("paint_body", "head_anchor", "trick_transform", "paint_trick_overlay",
                    "paint_toy", "paint_treat"):
        assert callable(getattr(borneo, fn_name))


# --------------------------------------------------------------------------- body rendering & poses

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("pose", POSES)
def test_every_borneo_pet_renders_non_empty_every_pose(kind, pose, qapp):
    img = _render_body(kind, pose=pose, t=0.65, blink=False, look=0.4, dark=False, happy=(pose == "happy"))
    assert _opaque_count(img) > 400


def test_borneo_species_are_visibly_distinct(qapp):
    shots = {kind: _img_bytes(_render_body(kind, pose="sit", t=0.0)) for kind in KINDS}
    assert len(set(shots.values())) == 3


@pytest.mark.parametrize("kind", KINDS)
def test_poses_and_animation_frames_differ(kind, qapp):
    sit = _img_bytes(_render_body(kind, "sit", t=0.2))
    walk_a = _img_bytes(_render_body(kind, "walk", t=0.1))
    walk_b = _img_bytes(_render_body(kind, "walk", t=0.45))
    run_a = _img_bytes(_render_body(kind, "run", t=0.1))
    play = _img_bytes(_render_body(kind, "play", t=0.25))
    bow = _img_bytes(_render_body(kind, "bow", t=0.25))
    sleep = _img_bytes(_render_body(kind, "sleep", t=0.2))
    hop = _img_bytes(_render_body(kind, "hop", t=0.2))
    happy = _img_bytes(_render_body(kind, "happy", t=0.25))

    assert walk_a != walk_b
    assert len({sit, walk_a, run_a, play, bow, sleep, hop, happy}) >= 7


@pytest.mark.parametrize("kind", KINDS)
def test_light_and_dark_themes_render_distinct_outlines(kind, qapp):
    light = _render_body(kind, "sit", t=0.0, dark=False)
    dark = _render_body(kind, "sit", t=0.0, dark=True)
    assert _opaque_count(light) > 400
    assert _opaque_count(dark) > 400
    assert _img_bytes(light) != _img_bytes(dark)


def test_blink_and_happy_expression_differ(qapp):
    for kind in KINDS:
        normal = _img_bytes(_render_body(kind, "sit", t=0.0, blink=False, happy=False))
        blinked = _img_bytes(_render_body(kind, "sit", t=0.0, blink=True, happy=False))
        smiling = _img_bytes(_render_body(kind, "sit", t=0.0, blink=False, happy=True))
        assert normal != blinked
        assert normal != smiling


def test_iconic_borneo_species_colors_present(qapp):
    # Hornbill: red-orange casque + bright yellow beak + crisp white tail
    hb = _render_body("hornbill", "sit", t=0.0, w=128, h=96)
    red_px = yellow_px = white_px = 0
    for y in range(hb.height()):
        for x in range(hb.width()):
            c = hb.pixelColor(x, y)
            if c.alpha() < 200:
                continue
            if c.red() > 200 and c.green() < 110 and c.blue() < 80:
                red_px += 1
            if c.red() > 220 and c.green() > 170 and c.blue() < 100:
                yellow_px += 1
            if c.red() > 230 and c.green() > 230 and c.blue() > 230:
                white_px += 1
    assert red_px > 25 and yellow_px > 40 and white_px > 60

    # Orangutan: bright orange fur
    ou = _render_body("orangutan", "sit", t=0.0, w=128, h=96)
    orange_px = sum(
        1 for y in range(ou.height()) for x in range(ou.width())
        if (c := ou.pixelColor(x, y)).alpha() > 200 and c.red() > 200 and 80 <= c.green() <= 170 and c.blue() < 90
    )
    assert orange_px > 300

    # Sun Bear: glossy dark fur + bright golden-yellow chest crescent
    sb = _render_body("sun_bear", "sit", t=0.0, w=128, h=96)
    dark_fur_px = gold_px = 0
    for y in range(sb.height()):
        for x in range(sb.width()):
            c = sb.pixelColor(x, y)
            if c.alpha() < 200:
                continue
            if c.red() < 70 and c.green() < 60 and c.blue() < 60:
                dark_fur_px += 1
            if c.red() > 220 and c.green() > 175 and c.blue() < 100:
                gold_px += 1
    assert dark_fur_px > 400 and gold_px > 45


# --------------------------------------------------------------------------- head_anchor

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("pose", POSES)
def test_head_anchor_valid_for_every_species_and_pose(kind, pose):
    cx, cy, tilt_deg, scale, eye_l, eye_r = borneo.head_anchor(kind, pose, t=0.55)
    assert all(math.isfinite(v) for v in (cx, cy, tilt_deg, scale))
    assert 4.0 <= cx <= 28.0
    assert -1.0 <= cy <= 20.0
    assert -45.0 <= tilt_deg <= 45.0
    assert 0.5 <= scale <= 1.3
    assert len(eye_l) == 2 and all(math.isfinite(v) for v in eye_l)
    assert 2.0 <= eye_l[0] <= 30.0 and 0.0 <= eye_l[1] <= 23.0
    if kind == "hornbill":
        assert eye_r is None
    else:
        assert eye_r is not None and len(eye_r) == 2
        assert all(math.isfinite(v) for v in eye_r)
        assert eye_r[0] > eye_l[0]


# --------------------------------------------------------------------------- trick_transform & paint_trick_overlay

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("u", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_trick_transform_and_overlay_render_cleanly(kind, u, qapp):
    img = QtGui.QImage(96, 72, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.scale(3.0, 3.0)
        draw_pose, sparkles = borneo.trick_transform(p, kind, u)
        assert draw_pose in POSES
        assert isinstance(sparkles, list) and len(sparkles) >= 1
        for sx, sy, sr, col in sparkles:
            assert math.isfinite(sx) and math.isfinite(sy) and sr > 0.0
            assert isinstance(col, str) and col.startswith("#")
        borneo.paint_body(p, kind, draw_pose, t=u * 1.4, blink=False, look=0.0, dark=False, happy=True)
    finally:
        p.end()
    assert _opaque_count(img) > 350


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dark", [False, True])
def test_trick_overlay_draws_visible_mid_trick_fx(kind, dark, qapp):
    img = QtGui.QImage(96, 72, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.scale(3.0, 3.0)
        borneo.paint_trick_overlay(p, kind, 0.5, dark)
    finally:
        p.end()
    assert _opaque_count(img) > 40


def test_trick_overlays_are_distinct_across_species(qapp):
    overlays = []
    for kind in KINDS:
        img = QtGui.QImage(96, 72, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QtGui.QPainter(img)
        try:
            p.scale(3.0, 3.0)
            borneo.paint_trick_overlay(p, kind, 0.5, False)
        finally:
            p.end()
        overlays.append(_img_bytes(img))
    assert len(set(overlays)) == 3


# --------------------------------------------------------------------------- toys & treats

def _render_toy(kind: str, r: float = 10.0, spin: float = 0.0) -> QtGui.QImage:
    img = QtGui.QImage(48, 48, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.translate(24.0, 24.0)
        borneo.paint_toy(p, kind, r, spin)
    finally:
        p.end()
    return img


@pytest.mark.parametrize("kind", KINDS)
def test_paint_toy_renders_and_rotates(kind, qapp):
    t0 = _render_toy(kind, r=10.0, spin=0.0)
    t1 = _render_toy(kind, r=10.0, spin=1.1)
    assert _opaque_count(t0) > 120
    assert _opaque_count(t1) > 120
    assert _img_bytes(t0) != _img_bytes(t1)


def test_toys_are_distinct_across_species(qapp):
    toys = [_img_bytes(_render_toy(kind, r=10.0, spin=0.25)) for kind in KINDS]
    assert len(set(toys)) == 3


def _render_treat(kind: str, size: float = 20.0, bite: float = 0.0) -> QtGui.QImage:
    img = QtGui.QImage(48, 48, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        p.translate(24.0, 24.0)
        borneo.paint_treat(p, kind, size, bite)
    finally:
        p.end()
    return img


@pytest.mark.parametrize("kind", KINDS)
def test_paint_treat_renders_and_shrinks_across_bites(kind, qapp):
    b0 = _render_treat(kind, size=20.0, bite=0.0)
    b5 = _render_treat(kind, size=20.0, bite=0.5)
    b9 = _render_treat(kind, size=20.0, bite=0.9)

    c0, c5, c9 = _opaque_count(b0), _opaque_count(b5), _opaque_count(b9)
    assert c0 > 120 and c5 > 50 and c9 > 20
    assert c0 > c5 > c9
    assert len({_img_bytes(b0), _img_bytes(b5), _img_bytes(b9)}) == 3


def test_treats_are_distinct_across_species(qapp):
    treats = [_img_bytes(_render_treat(kind, size=20.0, bite=0.0)) for kind in KINDS]
    assert len(set(treats)) == 3
