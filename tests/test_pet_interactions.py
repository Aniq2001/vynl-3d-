"""Tests for Pet Interactions: head-rub petting, feeding treats, signature tricks, toy toss,
sleep/wake toggle, right-click menu & customization (species/size/hats), crisp emote bubbles,
safe floating patrol, modeling reaction API (pet.react), and store persistence."""
from __future__ import annotations

import random

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import memorymeter, pet_art, store
from postterra_sketchmapper.ui.pet import (
    HATS,
    KINDS,
    SIZES,
    Pet,
    compute_forbidden_scene_region,
    compute_safe_patrol_band,
    exposed_scene_region,
)


def _settle(rounds: int = 8) -> None:
    for _ in range(rounds):
        QtWidgets.QApplication.processEvents()


def _opaque_pixels(img: QtGui.QImage) -> int:
    return sum(1 for x in range(img.width()) for y in range(img.height()) if img.pixelColor(x, y).alpha() > 0)


def _render_pet(
    kind: str,
    pose: str = "sit",
    *,
    t: float = 0.4,
    facing: int = 1,
    dark: bool = False,
    happy: bool = False,
    hat: str = "none",
    trick_p: float = 0.0,
    petted: bool = False,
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
            dark=dark,
            happy=happy,
            hat=hat,
            trick_p=trick_p,
            petted=petted,
        )
    finally:
        p.end()
    return img


@pytest.fixture
def host(qapp):
    win = QtWidgets.QMainWindow()
    win.setCentralWidget(QtWidgets.QWidget())
    memorymeter.install(win)
    win.resize(900, 320)
    win.show()
    _settle()
    p = Pet(win.statusBar(), rng=random.Random(11))
    p.set_on(True)
    _settle()
    yield win, p
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture
def main_win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    w.show()
    w.apply_ui_layout({"pet": True, "pet_kind": "cat"})
    _settle(12)
    yield w
    w._may_close = lambda: True
    w.close()


# --------------------------------------------------------------------------- 1. Head-rub / Petting

def test_head_rub_mouse_wiggle_triggers_happy_petting_and_wakes_from_sleep(host):
    win, pet = host
    pet.toggle_sleep()
    assert pet.pose() == "sleep"

    br = pet.body_rect()
    cy = br.center().y()
    cx = br.center().x()
    xs = [cx - 8, cx + 8, cx - 8, cx + 8]  # >= 2 horizontal direction reversals inside body_rect()
    for x in xs:
        pt = QtCore.QPointF(x, cy)
        gpos = QtCore.QPointF(pet.mapToGlobal(pt.toPoint()))
        ev = QtGui.QMouseEvent(
            QtCore.QEvent.MouseMove,
            pt,
            pt,
            gpos,
            Qt.NoButton,
            Qt.NoButton,
            Qt.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(pet, ev)
    _settle()

    assert pet.pose() != "sleep"
    assert pet.is_petted()
    assert len(pet.hearts()) >= 3  # shower of extra hearts
    assert any(em["kind"] == "heart" for em in pet.emotes())

    # Renders cleanly during petting wiggle
    pm = QtGui.QPixmap(pet.size())
    pm.fill(Qt.transparent)
    pet.render(pm)
    assert not pm.isNull()

    # Petting decays smoothly after ~2s
    for _ in range(30):
        pet.advance(0.1, pointer=None)
    assert not pet.is_petted()


@pytest.mark.parametrize("kind", [k for k, _ in KINDS])
def test_petted_rendering_differs_across_all_five_pets(kind, qapp):
    normal = _render_pet(kind, "sit", t=0.25, petted=False)
    petted = _render_pet(kind, "sit", t=0.25, petted=True)
    assert _opaque_pixels(petted) > 200
    assert normal != petted


# --------------------------------------------------------------------------- 2. Feed a treat

@pytest.mark.parametrize("kind", [k for k, _ in KINDS])
def test_feed_spawns_treat_munches_and_hops_with_emote(host, kind):
    win, pet = host
    pet.set_kind(kind)
    assert pet.feed() is True
    assert pet.treat_rect() is not None
    assert pet.pose() in ("walk", "eat")

    seen_eat = False
    seen_hop = False
    for _ in range(80):
        pet.advance(0.1, pointer=None)
        if pet.pose() == "eat":
            seen_eat = True
        if seen_eat and pet.pose() == "hop":
            seen_hop = True
            break
    assert seen_eat
    assert seen_hop
    assert pet.treat_rect() is None
    assert len(pet.hearts()) >= 1
    assert any(em["kind"] == "star" for em in pet.emotes())


def test_species_specific_treat_rendering_for_all_five_pets(qapp):
    def shot(kind, bite=0.0):
        img = QtGui.QImage(36, 36, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QtGui.QPainter(img)
        try:
            pet_art.paint_treat(p, kind, QtCore.QPointF(18, 20), 14.0, bite=bite, alpha=1.0)
        finally:
            p.end()
        return img

    shots = {k: shot(k, bite=0.0) for k, _ in KINDS}
    for k, img in shots.items():
        assert _opaque_pixels(img) > 45, k
        bitten = shot(k, bite=0.6)
        assert _opaque_pixels(bitten) > 25, k
        assert img != bitten, k
    # All 5 species have visually distinct treats
    imgs = list(shots.values())
    assert all(a != b for i, a in enumerate(imgs) for b in imgs[i + 1:])


# --------------------------------------------------------------------------- 3. Double-click signature trick

@pytest.mark.parametrize("kind", [k for k, _ in KINDS])
def test_double_click_and_do_trick_for_all_five_pets(host, kind):
    win, pet = host
    pet.set_kind(kind)
    center = pet.body_rect().center()
    gpos = QtCore.QPointF(pet.mapToGlobal(center.toPoint()))
    dbl = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonDblClick,
        center,
        center,
        gpos,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(pet, dbl)
    _settle()

    assert pet.pose() == "trick"
    emote_kinds = {em["kind"] for em in pet.emotes()}
    if kind == "wolf":
        assert "note" in emote_kinds
    else:
        assert "star" in emote_kinds
    assert "sparkle" in emote_kinds

    # Completes smoothly after ~1.4s
    for _ in range(20):
        pet.advance(0.1, pointer=None)
    assert pet.pose() == "sit"

    # Signature trick art animates cleanly across progress 0..1
    f1 = _render_pet(kind, "trick", t=0.2, trick_p=0.15)
    f2 = _render_pet(kind, "trick", t=0.6, trick_p=0.50)
    f3 = _render_pet(kind, "trick", t=1.2, trick_p=0.88)
    assert _opaque_pixels(f2) > 150
    assert f1 != f2 or f2 != f3


# --------------------------------------------------------------------------- 4. Toss toy on demand & Sleep/Wake toggle

def test_toss_toy_on_demand_docked_and_floating(main_win):
    pet = main_win.pet
    assert pet.is_docked()
    assert pet.toss_toy() is True
    assert pet.toy_rect() is not None
    assert pet.pose() == "play"
    for _ in range(15):
        pet.advance(0.1, pointer=None)
    assert pet.pose() in ("play", "run", "sit")

    # Floating on wide Top Bar -> patrol toy play strictly outside 3D scene
    top_center = main_win.top_bar.mapTo(main_win, main_win.top_bar.rect().center())
    assert pet.place_floating(top_center, persist=False)
    forbidden = compute_forbidden_scene_region(main_win, exclude=pet)
    assert pet.toss_toy() is True
    assert pet.toy_rect() is not None
    for _ in range(50):
        pet.advance(0.1, pointer=None)
        assert not forbidden.intersects(pet.body_rect_in_window())

    # Floating in narrow Left Rail -> joyful in-place bounce-play without entering 3D scene
    main_win._place_bar("rail", "left")
    _settle()
    rail_center = main_win.rail_bar.mapTo(main_win, main_win.rail_bar.rect().center())
    assert pet.place_floating(rail_center, persist=False)
    forbidden = compute_forbidden_scene_region(main_win, exclude=pet)
    assert pet.toss_toy() is True
    assert pet.toy_rect() is not None
    for _ in range(45):
        pet.advance(0.1, pointer=None)
        assert not forbidden.intersects(pet.body_rect_in_window())


def test_toggle_sleep_and_dynamic_menu_label(host):
    win, pet = host
    menu_awake = pet.build_context_menu()
    assert "Take a nap" in [a.text() for a in menu_awake.actions()]

    assert pet.toggle_sleep() is True
    assert pet.pose() == "sleep"
    menu_asleep = pet.build_context_menu()
    assert "Wake up" in [a.text() for a in menu_asleep.actions()]

    # Paints zzZ cleanly
    pm = QtGui.QPixmap(pet.size())
    pm.fill(Qt.transparent)
    pet.render(pm)
    assert not pm.isNull()

    assert pet.toggle_sleep() is False
    assert pet.pose() == "sit"


# --------------------------------------------------------------------------- 5. Context menu, Size & Hats

def _find_submenu(menu: QtWidgets.QMenu, title: str) -> QtWidgets.QMenu:
    for act in menu.actions():
        sub = act.menu()
        if sub is not None and act.text() == title:
            return sub
    raise AssertionError(f"Submenu {title!r} not found")


def test_context_menu_actions_species_size_hat_and_return(main_win):
    pet = main_win.pet
    menu = pet.build_context_menu()
    assert menu is not None
    top_texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert "Feed treat" in top_texts
    assert "Play / Toss toy" in top_texts
    assert "Do a trick" in top_texts
    assert "Take a nap" in top_texts
    assert "Return pet to status bar" not in top_texts

    # Switch species via Pet submenu -> updates pet and persists via store.set_pet(kind=...)
    pet_sub = _find_submenu(menu, "Pet")
    assert [a.text() for a in pet_sub.actions()] == [label for _, label in KINDS]
    wolf_act = next(a for a in pet_sub.actions() if a.text() == "Wolf Chibi")
    wolf_act.trigger()
    assert pet.kind() == "wolf"
    assert store.pet()["kind"] == "wolf"

    # Switch Size via Size submenu -> Small, Large, Medium
    size_sub = _find_submenu(menu, "Size")
    assert [a.text() for a in size_sub.actions()] == [label for _, label, _ in SIZES]
    med_h = pet.body_rect().height()

    small_act = next(a for a in size_sub.actions() if "Small" in a.text())
    small_act.trigger()
    _settle()
    assert pet.size_name() == "small"
    assert store.pet()["size"] == "small"
    assert pet.body_rect().height() < med_h

    large_act = next(a for a in size_sub.actions() if "Large" in a.text())
    large_act.trigger()
    _settle()
    assert pet.size_name() == "large"
    assert store.pet()["size"] == "large"
    assert pet.body_rect().height() > med_h

    med_act = next(a for a in size_sub.actions() if "Medium" in a.text())
    med_act.trigger()
    _settle()
    assert pet.size_name() == "medium"
    assert "size" not in store.pet()

    # Switch Hat via Hat submenu -> Hard hat, Crown, Bow, Sunglasses, None
    hat_sub = _find_submenu(menu, "Hat")
    assert [a.text() for a in hat_sub.actions()] == [label for _, label in HATS]
    for key, label in HATS:
        act = next(a for a in hat_sub.actions() if a.text() == label)
        act.trigger()
        assert pet.hat() == key
        if key == "none":
            assert "hat" not in store.pet()
        else:
            assert store.pet()["hat"] == key

    # Undock to Top Bar -> Switching to Large stays strictly clear of 3D scene & Return item appears
    top_center = main_win.top_bar.mapTo(main_win, main_win.top_bar.rect().center())
    assert pet.place_floating(top_center, persist=True)
    pet.set_size("large")
    _settle()
    forbidden = compute_forbidden_scene_region(main_win, exclude=pet)
    assert not forbidden.intersects(pet.body_rect_in_window())

    float_menu = pet.build_context_menu()
    ret_act = next(a for a in float_menu.actions() if a.text() == "Return pet to status bar")
    ret_act.trigger()
    _settle()
    assert pet.is_docked()


@pytest.mark.parametrize("kind", [k for k, _ in KINDS])
def test_all_hats_render_distinctly_on_all_five_pets_with_facing_and_trick(kind, qapp):
    base = _render_pet(kind, "sit", hat="none")
    for hat_key in ("hardhat", "crown", "bow", "shades"):
        with_hat = _render_pet(kind, "sit", hat=hat_key)
        flipped = _render_pet(kind, "sit", facing=-1, hat=hat_key)
        tricked = _render_pet(kind, "trick", trick_p=0.4, hat=hat_key)
        assert with_hat != base, (kind, hat_key)
        assert with_hat != flipped, (kind, hat_key)
        assert _opaque_pixels(tricked) > 150, (kind, hat_key)


# --------------------------------------------------------------------------- 6. Crisp emote bubbles

@pytest.mark.parametrize("dark", [False, True])
def test_all_emote_bubbles_render_crisply_and_distinctly(dark, qapp):
    shots = {}
    for kind in pet_art.EMOTES:
        img = QtGui.QImage(32, 32, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QtGui.QPainter(img)
        try:
            pet_art.paint_emote(p, kind, QtCore.QPointF(16, 16), 12.0, alpha=1.0, dark=dark)
        finally:
            p.end()
        assert _opaque_pixels(img) > 80, (kind, dark)
        shots[kind] = img
    imgs = list(shots.values())
    assert all(a != b for i, a in enumerate(imgs) for b in imgs[i + 1:])


# --------------------------------------------------------------------------- 7. Safe floating patrol

def test_safe_patrol_band_helper_and_narrow_rail_stays_parked(main_win):
    win_rect = QtCore.QRect(0, 0, 1000, 700)
    forbidden = exposed_scene_region([QtCore.QRect(50, 44, 900, 620)], [])

    # Wide top bar (y=6..34) -> broad safe patrol band
    top_body = QtCore.QRect(480, 8, 38, 28)
    lo_dx, hi_dx = compute_safe_patrol_band(top_body, win_rect, forbidden)
    assert hi_dx - lo_dx >= 200
    for dx in (lo_dx, 0, hi_dx):
        assert not forbidden.intersects(top_body.translated(dx, 0))
        assert win_rect.contains(top_body.translated(dx, 0))

    # Narrow left rail (x=0..49) -> narrow band, stays safely parked
    rail_body = QtCore.QRect(6, 300, 38, 28)
    r_lo, r_hi = compute_safe_patrol_band(rail_body, win_rect, forbidden)
    assert r_hi - r_lo < 48

    # Live narrow left rail in MainWindow: pet stays parked and never enters 3D scene
    pet = main_win.pet
    main_win._place_bar("rail", "left")
    _settle()
    rail_center = main_win.rail_bar.mapTo(main_win, main_win.rail_bar.rect().center())
    assert pet.place_floating(rail_center, persist=False)
    start_pos = pet.float_center()
    live_forbidden = compute_forbidden_scene_region(main_win, exclude=pet)
    for _ in range(300):
        pet.advance(0.1, pointer=None)
        assert not live_forbidden.intersects(pet.body_rect_in_window())
    assert pet.float_center() == start_pos


# --------------------------------------------------------------------------- 8. Modeling Reaction API (pet.react)

def test_react_all_modeling_events_and_off_state_safety(host):
    win, pet = host

    # save -> joyful hop + star/sparkle
    pet.react("save")
    assert pet.pose() == "hop"
    assert {"star", "sparkle"} <= {em["kind"] for em in pet.emotes()}

    # export -> celebration double-hop + star & heart
    pet.react("export")
    assert pet.pose() == "hop"
    assert len(pet.hearts()) >= 1
    assert {"star", "heart"} <= {em["kind"] for em in pet.emotes()}
    # Still hopping into second celebration hop after first HOP_S completes
    for _ in range(8):
        pet.advance(0.1, pointer=None)
    assert pet.pose() == "hop"
    for _ in range(10):
        pet.advance(0.1, pointer=None)
    assert pet.pose() == "sit"

    # build -> subtle happy bounce + musical note
    pet.react("build")
    assert pet.pose() == "hop"
    assert any(em["kind"] == "note" for em in pet.emotes())

    # roof -> happy bounce + note & star
    pet.react("roof")
    assert pet.pose() == "hop"
    assert {"note", "star"} <= {em["kind"] for em in pet.emotes()}

    # undo -> cute surprised head-tilt/glance + ?! emote
    pet.react("undo")
    assert pet.pose() == "surprised"
    assert any(em["kind"] == "huh" for em in pet.emotes())
    for _ in range(16):
        pet.advance(0.1, pointer=None)
    assert pet.pose() == "sit"

    # busy_start -> watch pose, stays awake even after long duration, emits focus (...)
    pet.react("busy_start")
    assert pet.pose() == "watch"
    assert any(em["kind"] == "focus" for em in pet.emotes())
    for _ in range(700):  # 70s > NAP_AFTER_S -> must stay awake in watch pose!
        pet.advance(0.1, pointer=None)
    assert pet.pose() == "watch"

    # busy_done -> exits watch pose with happy hop + star emote
    pet.react("busy_done")
    assert pet.pose() == "hop"
    assert any(em["kind"] == "star" for em in pet.emotes())
    assert not any(em["kind"] == "focus" for em in pet.emotes())

    # Unknown event name -> safe no-op, never raises
    pet.react("unknown_event_xyz")
    pet.react("")

    # Off-state -> safe no-op
    pet.set_on(False)
    pet.react("save")
    pet.react("export")
    pet.react("busy_start")
    assert pet.feed() is False
    assert pet.do_trick() is False
    assert pet.toss_toy() is False
    assert pet.toggle_sleep() is False


# --------------------------------------------------------------------------- 9. Store persistence & restore

def test_store_pet_backward_compatibility_and_size_hat_restore(qapp):
    # Exact default dict shape preserved for existing tests
    assert store.pet() == {"on": False, "kind": "cat"}

    store.set_pet(on=True, kind="dog", size="large", hat="hardhat")
    assert store.pet() == {"on": True, "kind": "dog", "size": "large", "hat": "hardhat"}

    # Unknown size / hat ignored
    store.set_pet(size="giant", hat="sombrero")
    assert store.pet() == {"on": True, "kind": "dog", "size": "large", "hat": "hardhat"}

    # Restored automatically inside a fresh Pet instance without gui.py edits
    win = QtWidgets.QMainWindow()
    win.setCentralWidget(QtWidgets.QWidget())
    memorymeter.install(win)
    win.resize(800, 300)
    win.show()
    _settle()
    try:
        p = Pet(win.statusBar(), kind=store.pet()["kind"], rng=random.Random(2))
        p.set_on(True)
        _settle()
        assert p.size_name() == "large"
        assert p.hat() == "hardhat"
    finally:
        win.close()
        win.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    # Resetting back to defaults removes optional keys cleanly
    store.set_pet(size="medium", hat="none")
    assert store.pet() == {"on": True, "kind": "dog"}
