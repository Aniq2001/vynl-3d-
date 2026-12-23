"""Tests for the Wolf Chibi status-bar pet and its golden chicken-drumstick toy."""
from __future__ import annotations

import random

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import memorymeter, pet, pet_art, store, theme_studio


def _settle() -> None:
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


def _render_wolf(pose: str, *, t: float = 0.4, facing: int = 1, blink: bool = False,
                 look: float = 0.0, dark: bool = False, happy: bool = False) -> QtGui.QImage:
    img = QtGui.QImage(64, 48, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        pet_art.paint(p, "wolf", QtCore.QRectF(8, 8, 44, 33), pose,
                      t=t, facing=facing, blink=blink, look=look, dark=dark, happy=happy)
    finally:
        p.end()
    return img


def _opaque_pixels(img: QtGui.QImage) -> int:
    return sum(1 for x in range(img.width()) for y in range(img.height()) if img.pixelColor(x, y).alpha() > 0)


def test_wolf_registered_in_kinds_run_speed_and_store():
    keys = [k for k, _ in pet.KINDS]
    labels = [label for _, label in pet.KINDS]
    assert keys[:5] == ["cat", "dog", "penguin", "waifu", "wolf"]
    assert labels[:5] == ["Cat", "Dog", "Penguin", "Waifu", "Wolf Chibi"]
    assert pet.RUN_SPEED["wolf"] == pytest.approx(52.0)
    assert "wolf" in store.PET_KINDS
    store.set_pet(on=True, kind="wolf")
    assert store.pet() == {"on": True, "kind": "wolf"}


@pytest.mark.parametrize("pose", ["sit", "walk", "run", "sleep", "hop", "bow", "play", "happy"])
@pytest.mark.parametrize("dark", [False, True])
def test_wolf_renders_crisp_pixels_across_all_poses_and_themes(pose, dark, qapp):
    img = _render_wolf(pose, t=0.45, facing=1, dark=dark)
    assert _opaque_pixels(img) > 250


def test_wolf_dark_outline_differs_from_light_and_blink_happy_facing_work(qapp):
    light_sit = _render_wolf("sit", t=0.0, dark=False)
    dark_sit = _render_wolf("sit", t=0.0, dark=True)
    blink_sit = _render_wolf("sit", t=0.0, blink=True, dark=False)
    happy_sit = _render_wolf("sit", t=0.0, happy=True, dark=False)
    left_sit = _render_wolf("sit", t=0.0, facing=-1, dark=False)

    assert light_sit != dark_sit
    assert light_sit != blink_sit
    assert light_sit != happy_sit
    assert light_sit != left_sit

    # Poses are visually distinct from one another
    poses = {pose: _render_wolf(pose, t=0.35, dark=False)
             for pose in ("sit", "walk", "run", "sleep", "hop", "bow", "happy")}
    assert poses["sit"] != poses["sleep"]
    assert poses["sit"] != poses["run"]
    assert poses["sit"] != poses["bow"]
    assert poses["sit"] != poses["hop"]
    assert poses["sit"] != poses["happy"]

    # Animations advance smoothly over time (including tail wag, walk, run, bow, sleep, happy)
    for pose in ("sit", "walk", "run", "bow", "sleep", "happy"):
        assert _render_wolf(pose, t=0.2) != _render_wolf(pose, t=1.1), pose


def test_wolf_drumstick_toy_renders_cleanly(qapp):
    img0 = QtGui.QImage(32, 32, QtGui.QImage.Format_ARGB32_Premultiplied)
    img0.fill(Qt.transparent)
    p = QtGui.QPainter(img0)
    try:
        pet_art.paint_toy(p, "wolf", QtCore.QPointF(16, 16), 6.5, spin=0.0, alpha=1.0)
    finally:
        p.end()

    img1 = QtGui.QImage(32, 32, QtGui.QImage.Format_ARGB32_Premultiplied)
    img1.fill(Qt.transparent)
    p = QtGui.QPainter(img1)
    try:
        pet_art.paint_toy(p, "wolf", QtCore.QPointF(16, 16), 6.5, spin=1.4, alpha=1.0)
    finally:
        p.end()

    assert _opaque_pixels(img0) > 70
    assert _opaque_pixels(img1) > 70
    assert img0 != img1


def test_pet_widget_switches_to_wolf_and_animates_cleanly(qapp):
    win = QtWidgets.QMainWindow()
    win.setCentralWidget(QtWidgets.QWidget())
    memorymeter.install(win)
    win.resize(900, 300)
    win.show()
    _settle()
    try:
        w = pet.Pet(win.statusBar(), rng=random.Random(7))
        w.set_on(True)
        _settle()
        w.set_kind("wolf")
        assert w.kind() == "wolf"
        seen = set()
        for _ in range(1800):
            w.advance(0.1, pointer=None)
            seen.add(w.pose())
        assert {"sit", "walk", "play", "run", "sleep"} <= seen
        pm = QtGui.QPixmap(w.size())
        pm.fill(Qt.transparent)
        w.render(pm)
        assert not pm.isNull()
    finally:
        win.close()
        win.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_theme_studio_pet_dropdown_includes_wolf_chibi_after_waifu(qapp):
    layout_state = {"mirror": False, "spacing": "normal", "icons": "normal",
                    "tool_names": False, "pet": True, "pet_kind": "wolf"}
    studio = theme_studio.ThemeStudio(
        None,
        apply=lambda _t: None,
        get_layout=lambda: dict(layout_state),
        set_layout=lambda changes: layout_state.update(changes),
        current=ap.preset("dark"),
    )
    try:
        combo = studio.findChild(QtWidgets.QComboBox, "layout_pet_kind")
        assert combo is not None
        items = [(combo.itemData(i), combo.itemText(i)) for i in range(combo.count())]
        assert items[:5] == [
            ("cat", "Cat"),
            ("dog", "Dog"),
            ("penguin", "Penguin"),
            ("waifu", "Waifu"),
            ("wolf", "Wolf Chibi"),
        ]
        assert len(items) == len(pet.KINDS)
        assert combo.currentData() == "wolf"
        assert combo.currentText() == "Wolf Chibi"
    finally:
        studio.close()
        studio.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
