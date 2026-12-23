"""End-to-end tests verifying all 20 pets across pet_art, pet, store, and Theme Studio."""
from __future__ import annotations

import random

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import memorymeter, pet, pet_art, store, theme_studio

EXPECTED_20_KEYS = [
    "cat", "dog", "penguin", "waifu", "wolf",
    "capybara", "red_panda", "bunny", "fox", "hamster", "axolotl",
    "neko", "kitsune", "khubaib",
    "hornbill", "orangutan", "sun_bear",
    "baby_dragon", "drone", "slime",
]
ALL_POSES = ("sit", "walk", "run", "play", "sleep", "hop", "eat", "trick", "watch", "surprised")
ALL_HATS = ("hardhat", "crown", "bow", "shades")


def _settle(rounds: int = 5) -> None:
    for _ in range(rounds):
        QtWidgets.QApplication.processEvents()


def _opaque_pixels(img: QtGui.QImage) -> int:
    return sum(1 for x in range(img.width()) for y in range(img.height()) if img.pixelColor(x, y).alpha() > 0)


def _img_bytes(img: QtGui.QImage) -> bytes:
    return bytes(img.constBits())


def _render_pet(
    kind: str,
    pose: str = "sit",
    *,
    t: float = 0.5,
    facing: int = 1,
    dark: bool = False,
    happy: bool = False,
    hat: str = "none",
    trick_p: float = 0.5,
) -> QtGui.QImage:
    img = QtGui.QImage(80, 64, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        pet_art.paint(
            p,
            kind,
            QtCore.QRectF(14, 14, 52, 39),
            pose,
            t=t,
            facing=facing,
            blink=False,
            look=0.25,
            dark=dark,
            happy=happy,
            hat=hat,
            trick_p=trick_p,
        )
    finally:
        p.end()
    return img


def _render_toy(kind: str, *, r: float = 8.0, spin: float = 0.6) -> QtGui.QImage:
    img = QtGui.QImage(36, 36, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        pet_art.paint_toy(p, kind, QtCore.QPointF(18, 18), r, spin=spin, alpha=1.0)
    finally:
        p.end()
    return img


def _render_treat(kind: str, *, size: float = 16.0, bite: float = 0.0) -> QtGui.QImage:
    img = QtGui.QImage(36, 36, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        pet_art.paint_treat(p, kind, QtCore.QPointF(18, 20), size, bite=bite, alpha=1.0)
    finally:
        p.end()
    return img


# --------------------------------------------------------------------------- 1. Registry & store

def test_all_20_pet_keys_match_across_pet_and_store_and_reject_dragon():
    keys = [k for k, _ in pet.KINDS]
    assert len(keys) == 20
    assert keys == EXPECTED_20_KEYS
    assert list(store.PET_KINDS) == keys
    assert len(set(keys)) == 20
    assert set(pet.RUN_SPEED) == set(keys)
    assert all(speed > 0.0 for speed in pet.RUN_SPEED.values())

    # "dragon" must remain rejected so store.set_pet(kind="dragon") stays ignored
    assert "dragon" not in store.PET_KINDS
    assert "dragon" not in keys
    store.set_pet(on=True, kind="baby_dragon")
    assert store.pet()["kind"] == "baby_dragon"
    store.set_pet(kind="dragon")
    assert store.pet()["kind"] == "baby_dragon"


# --------------------------------------------------------------------------- 2. Art rendering across all 20 pets

@pytest.mark.parametrize("kind", EXPECTED_20_KEYS)
def test_pet_renders_all_poses_hats_and_themes_cleanly(kind, qapp):
    for dark in (False, True):
        for pose in ALL_POSES:
            img = _render_pet(kind, pose, t=0.55, dark=dark, trick_p=0.52)
            assert _opaque_pixels(img) > 150, (kind, pose, dark)

    base = _render_pet(kind, "sit", t=0.2, hat="none")
    base_bytes = _img_bytes(base)
    for hat in ALL_HATS:
        with_hat = _render_pet(kind, "sit", t=0.2, hat=hat)
        assert _opaque_pixels(with_hat) > 150, (kind, hat)
        assert _img_bytes(with_hat) != base_bytes, (kind, hat)


def test_all_20_pets_have_distinct_sit_silhouettes_toys_and_treats(qapp):
    sit_shots = {k: _img_bytes(_render_pet(k, "sit", t=0.0)) for k in EXPECTED_20_KEYS}
    assert len(set(sit_shots.values())) == 20

    toy_shots = {}
    for k in EXPECTED_20_KEYS:
        img = _render_toy(k)
        assert _opaque_pixels(img) > 45, k
        toy_shots[k] = _img_bytes(img)
    assert len(set(toy_shots.values())) == 20

    treat_shots = {}
    for k in EXPECTED_20_KEYS:
        fresh = _render_treat(k, bite=0.0)
        bitten = _render_treat(k, bite=0.6)
        assert _opaque_pixels(fresh) > 45, k
        assert _opaque_pixels(bitten) > 25, k
        assert _img_bytes(fresh) != _img_bytes(bitten), k
        treat_shots[k] = _img_bytes(fresh)
    assert len(set(treat_shots.values())) == 20


# --------------------------------------------------------------------------- 3. Pet widget interactions

def test_pet_widget_switches_and_interacts_cleanly_for_all_20_pets(qapp):
    win = QtWidgets.QMainWindow()
    win.setCentralWidget(QtWidgets.QWidget())
    memorymeter.install(win)
    win.resize(900, 320)
    win.show()
    _settle()
    p = pet.Pet(win.statusBar(), rng=random.Random(7))
    p.set_on(True)
    _settle()
    try:
        # "dragon" must be ignored by Pet.set_kind too
        p.set_kind("cat")
        p.set_kind("dragon")
        assert p.kind() == "cat"

        for kind in EXPECTED_20_KEYS:
            p.set_kind(kind)
            assert p.kind() == kind

            assert p.feed() is True
            p.advance(0.2, pointer=None)
            pm = QtGui.QPixmap(p.size())
            pm.fill(Qt.transparent)
            p.render(pm)
            assert not pm.isNull()

            assert p.toss_toy() is True
            p.advance(0.2, pointer=None)
            pm.fill(Qt.transparent)
            p.render(pm)
            assert not pm.isNull()

            assert p.do_trick() is True
            assert p.pose() == "trick"
            p.advance(0.4, pointer=None)
            pm.fill(Qt.transparent)
            p.render(pm)
            assert not pm.isNull()

            p.react("save")
            assert p.pose() == "hop"
            p.advance(0.2, pointer=None)
            pm.fill(Qt.transparent)
            p.render(pm)
            assert not pm.isNull()
    finally:
        win.close()
        win.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# --------------------------------------------------------------------------- 4. Theme Studio dropdown

def test_theme_studio_pet_dropdown_lists_and_persists_all_20_pets(qapp):
    layout_state = {
        "mirror": False,
        "spacing": "normal",
        "icons": "normal",
        "tool_names": False,
        "pet": True,
        "pet_kind": "cat",
    }

    def _set_layout(changes: dict) -> None:
        layout_state.update(changes)
        if "pet" in changes or "pet_kind" in changes:
            store.set_pet(on=changes.get("pet"), kind=changes.get("pet_kind"))

    studio = theme_studio.ThemeStudio(
        None,
        apply=lambda _t: None,
        get_layout=lambda: dict(layout_state),
        set_layout=_set_layout,
        current=ap.preset("dark"),
    )
    try:
        combo = studio.findChild(QtWidgets.QComboBox, "layout_pet_kind")
        assert combo is not None
        assert combo.count() == 20
        items = [(combo.itemData(i), combo.itemText(i)) for i in range(combo.count())]
        assert items == list(pet.KINDS)

        # Selecting any of the 20 pets updates layout_state and persists cleanly to store
        for idx, (key, _label) in enumerate(pet.KINDS):
            combo.setCurrentIndex(idx)
            assert layout_state["pet_kind"] == key
            if idx > 0:  # index 0 was already selected initially
                assert store.pet()["kind"] == key
    finally:
        studio.close()
        studio.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
