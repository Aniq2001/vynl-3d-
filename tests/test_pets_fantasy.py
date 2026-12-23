"""Unit tests for the Fantasy & Tech Mascots pet art pack (Baby Dragon, Survey Drone, Slime)."""
from __future__ import annotations

import pytest
from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import pet_art_fantasy as pack

SPECIES = ("baby_dragon", "drone", "slime")
POSES = ("sit", "walk", "run", "play", "bow", "sleep", "hop", "happy")


def _new_canvas(w: int = 128, h: int = 96) -> QtGui.QImage:
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    return img


def _img_bytes(img: QtGui.QImage) -> bytes:
    return bytes(img.constBits())


def _opaque_pixels(img: QtGui.QImage, min_alpha: int = 10) -> int:
    w, h = img.width(), img.height()
    return sum(1 for x in range(w) for y in range(h) if img.pixelColor(x, y).alpha() >= min_alpha)


def _render_body(
    kind: str,
    pose: str = "sit",
    t: float = 0.4,
    blink: bool = False,
    look: float = 0.0,
    dark: bool = False,
    happy: bool = False,
    w: int = 128,
    h: int = 96,
) -> QtGui.QImage:
    img = _new_canvas(w, h)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.scale(w / pack.UNIT_W, h / pack.UNIT_H)
        pack.paint_body(p, kind, pose, t, blink, look, dark, happy)
    finally:
        p.end()
    return img


# --------------------------------------------------------------------------- pack exports

def test_pack_exports_match_exact_contract():
    assert pack.PACK_KINDS == [
        ("baby_dragon", "Baby Dragon"),
        ("drone", "Survey Drone"),
        ("slime", "Slime"),
    ]
    keys = [k for k, _ in pack.PACK_KINDS]
    assert "baby_dragon" in keys
    assert "dragon" not in keys
    assert pack.PACK_RUN_SPEED == {
        "baby_dragon": 58.0,
        "drone": 64.0,
        "slime": 50.0,
    }


# --------------------------------------------------------------------------- body rendering & poses

@pytest.mark.parametrize("kind", SPECIES)
@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("dark", [False, True])
def test_every_species_renders_every_pose_on_light_and_dark(kind, pose, dark, qapp):
    img = _render_body(kind, pose, t=0.65, dark=dark)
    assert _opaque_pixels(img) > 500, f"{kind}/{pose}/dark={dark} rendered too few pixels"


@pytest.mark.parametrize("pose", POSES)
def test_species_are_visibly_distinct_in_every_pose(pose, qapp):
    shots = [_img_bytes(_render_body(kind, pose, t=0.4)) for kind in SPECIES]
    assert len(set(shots)) == len(SPECIES), f"Species collided visually in pose={pose}"


@pytest.mark.parametrize("kind", SPECIES)
def test_light_and_dark_themes_differ_for_outline_readability(kind, qapp):
    light = _img_bytes(_render_body(kind, "sit", t=0.3, dark=False))
    dark = _img_bytes(_render_body(kind, "sit", t=0.3, dark=True))
    assert light != dark


@pytest.mark.parametrize("kind", SPECIES)
def test_poses_expressions_and_animation_are_visibly_distinct(kind, qapp):
    pose_shots = {
        pose: _img_bytes(_render_body(kind, pose, t=0.35))
        for pose in ("sit", "walk", "run", "play", "sleep", "hop", "happy")
    }
    assert len(set(pose_shots.values())) == len(pose_shots)

    # Animation changes over time in dynamic poses
    for anim_pose in ("walk", "run", "play", "happy"):
        assert _img_bytes(_render_body(kind, anim_pose, t=0.2)) != _img_bytes(_render_body(kind, anim_pose, t=0.95))

    # Blink, happy, and look expressions update the face visibly
    base = _img_bytes(_render_body(kind, "sit", t=0.2, blink=False, look=0.0, happy=False))
    blinked = _img_bytes(_render_body(kind, "sit", t=0.2, blink=True, look=0.0, happy=False))
    smiling = _img_bytes(_render_body(kind, "sit", t=0.2, blink=False, look=0.0, happy=True))
    looking_r = _img_bytes(_render_body(kind, "sit", t=0.2, blink=False, look=1.0, happy=False))
    assert base != blinked
    assert base != smiling
    assert base != looking_r


@pytest.mark.parametrize("kind", SPECIES)
def test_species_color_signatures_and_canvas_clearance(kind, qapp):
    img = _render_body(kind, "sit", t=0.2, dark=False)
    # Keep top row clear across standard sit pose
    assert all(img.pixelColor(x, 0).alpha() == 0 for x in range(img.width()))

    w, h = img.width(), img.height()
    if kind == "baby_dragon":
        emerald_px = gold_px = 0
        for y in range(h):
            for x in range(w):
                c = img.pixelColor(x, y)
                if c.alpha() >= 180:
                    if c.green() > 140 and c.green() > c.red() + 40:
                        emerald_px += 1
                    if c.red() > 210 and c.green() > 170 and c.blue() < 185:
                        gold_px += 1
        assert emerald_px >= 600 and gold_px >= 120
    elif kind == "drone":
        shell_px = cyan_px = dark_visor_px = 0
        for y in range(h):
            for x in range(w):
                c = img.pixelColor(x, y)
                if c.alpha() >= 180:
                    if c.red() > 210 and c.green() > 220 and c.blue() > 225:
                        shell_px += 1
                    if c.green() > 200 and c.blue() > 220 and c.red() < 160:
                        cyan_px += 1
                    if c.red() < 45 and c.green() < 55 and c.blue() < 70:
                        dark_visor_px += 1
        assert shell_px >= 250 and cyan_px >= 40 and dark_visor_px >= 180
    else:  # slime
        aqua_px = 0
        for y in range(h):
            for x in range(w):
                c = img.pixelColor(x, y)
                if c.alpha() >= 160 and c.blue() > 175 and c.green() > 155 and c.red() < 180:
                    aqua_px += 1
        assert aqua_px >= 1200


# --------------------------------------------------------------------------- head_anchor

@pytest.mark.parametrize("kind", SPECIES)
@pytest.mark.parametrize("pose", POSES)
def test_head_anchor_valid_across_all_poses(kind, pose):
    cx, cy, tilt, scale, eye_l, eye_r = pack.head_anchor(kind, pose, t=0.45)
    assert 4.0 <= cx <= 28.0
    assert 1.5 <= cy <= 20.0
    assert -35.0 <= tilt <= 35.0
    assert 0.7 <= scale <= 1.2
    assert isinstance(eye_l, tuple) and len(eye_l) == 2
    assert isinstance(eye_r, tuple) and len(eye_r) == 2
    assert eye_l[0] < eye_r[0]
    for ex, ey in (eye_l, eye_r):
        assert 2.0 <= ex <= 30.0
        assert 2.0 <= ey <= 23.0


# --------------------------------------------------------------------------- tricks & foreground overlays

@pytest.mark.parametrize("kind", SPECIES)
def test_trick_transform_and_overlay_render_distinct_fx(kind, qapp):
    frames = []
    for u in (0.15, 0.50, 0.85):
        img = _new_canvas(128, 96)
        p = QtGui.QPainter(img)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
            p.scale(128 / pack.UNIT_W, 96 / pack.UNIT_H)
            p.save()
            draw_pose, sparkles = pack.trick_transform(p, kind, u)
            assert draw_pose in POSES
            assert isinstance(sparkles, list)
            for sp in sparkles:
                assert len(sp) == 4
                sx, sy, sr, col = sp
                assert 0.0 <= sx <= pack.UNIT_W and 0.0 <= sy <= pack.UNIT_H
                assert sr > 0.0 and isinstance(col, str) and col.startswith("#")
            pack.paint_body(p, kind, draw_pose, t=u * 1.4, blink=False, look=0.0, dark=False, happy=True)
            p.restore()
            pack.paint_trick_overlay(p, kind, u, dark=False)
        finally:
            p.end()
        assert _opaque_pixels(img) > 400
        frames.append(_img_bytes(img))
    assert len(set(frames)) == 3


@pytest.mark.parametrize("kind", SPECIES)
@pytest.mark.parametrize("dark", [False, True])
def test_trick_overlay_draws_visible_foreground_fx(kind, dark, qapp):
    img = _new_canvas(128, 96)
    p = QtGui.QPainter(img)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.scale(128 / pack.UNIT_W, 96 / pack.UNIT_H)
        pack.paint_trick_overlay(p, kind, u=0.52, dark=dark)
    finally:
        p.end()
    assert _opaque_pixels(img) > 60


# --------------------------------------------------------------------------- toys

@pytest.mark.parametrize("kind", SPECIES)
def test_paint_toy_renders_and_spins(kind, qapp):
    def shot(spin: float) -> QtGui.QImage:
        img = _new_canvas(48, 48)
        p = QtGui.QPainter(img)
        try:
            p.translate(24.0, 24.0)
            pack.paint_toy(p, kind, r=12.0, spin=spin)
        finally:
            p.end()
        return img

    img0 = shot(0.0)
    img1 = shot(0.65)
    assert _opaque_pixels(img0) > 120
    assert _img_bytes(img0) != _img_bytes(img1)


def test_toys_are_visibly_distinct_across_species(qapp):
    shots = []
    for kind in SPECIES:
        img = _new_canvas(48, 48)
        p = QtGui.QPainter(img)
        try:
            p.translate(24.0, 24.0)
            pack.paint_toy(p, kind, r=12.0, spin=0.2)
        finally:
            p.end()
        shots.append(_img_bytes(img))
    assert len(set(shots)) == len(SPECIES)


# --------------------------------------------------------------------------- treats

@pytest.mark.parametrize("kind", SPECIES)
def test_paint_treat_renders_and_changes_with_bite(kind, qapp):
    shots = []
    for bite in (0.0, 0.5, 0.9):
        img = _new_canvas(48, 48)
        p = QtGui.QPainter(img)
        try:
            p.translate(24.0, 24.0)
            pack.paint_treat(p, kind, size=18.0, bite=bite)
        finally:
            p.end()
        assert _opaque_pixels(img) > 40, f"{kind} treat empty at bite={bite}"
        shots.append(_img_bytes(img))
    assert len(set(shots)) == 3, f"{kind} treat did not visibly change across bite=0.0, 0.5, 0.9"


def test_treats_are_visibly_distinct_across_species(qapp):
    shots = []
    for kind in SPECIES:
        img = _new_canvas(48, 48)
        p = QtGui.QPainter(img)
        try:
            p.translate(24.0, 24.0)
            pack.paint_treat(p, kind, size=18.0, bite=0.0)
        finally:
            p.end()
        shots.append(_img_bytes(img))
    assert len(set(shots)) == len(SPECIES)
