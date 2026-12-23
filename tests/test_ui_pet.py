"""The pet in the status row: off by default, cat / dog / penguin / waifu / wolf, kept out of the way, still without animations."""
import random

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import memorymeter, motion, pet_art, store
from postterra_sketchmapper.ui.pet import KINDS, Pet


def _settle():
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


@pytest.fixture
def host(qapp):
    """A window with the app's status row (memory reading and message), the pet in it, switched on."""
    win = QtWidgets.QMainWindow()
    win.setCentralWidget(QtWidgets.QWidget())
    memorymeter.install(win)
    win.resize(900, 300)
    win.show()
    _settle()
    p = Pet(win.statusBar(), rng=random.Random(4))
    p.set_on(True)
    _settle()
    yield win, p
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def _span_ok(win, p):
    """The pet's body and its toy stand inside its free stretch (status bar coordinates)."""
    left, right = p.span()
    g = p.geometry()
    if not (left <= g.left() and g.right() <= right):
        return False
    for r in (p.body_rect(), p.toy_rect()):
        if r is not None and not (left <= g.left() + r.left() and g.left() + r.right() <= right + 0.5):
            return False
    return True


def _body_centre(p):
    return p.mapToGlobal(p.body_rect().center().toPoint())


# --------------------------------------------------------------------------- the setting

def test_the_pet_is_off_until_switched_on_and_kept():
    assert store.pet() == {"on": False, "kind": "cat"}
    store.set_pet(on=True, kind="penguin")
    assert store.pet() == {"on": True, "kind": "penguin"}
    store.set_pet(kind="dragon")  # not a pet: ignored
    assert store.pet()["kind"] == "penguin"
    store.set_pet(kind="waifu")
    assert store.pet() == {"on": True, "kind": "waifu"}


def test_four_pets_to_choose_from():
    expected_keys = [
        "cat", "dog", "penguin", "waifu", "wolf",
        "capybara", "red_panda", "bunny", "fox", "hamster", "axolotl",
        "neko", "kitsune", "khubaib",
        "hornbill", "orangutan", "sun_bear",
        "baby_dragon", "drone", "slime",
    ]
    assert len(KINDS) == 20
    assert [k for k, _ in KINDS] == expected_keys
    assert [t for _, t in KINDS[:5]] == ["Cat", "Dog", "Penguin", "Waifu", "Wolf Chibi"]
    assert list(store.PET_KINDS) == [k for k, _ in KINDS]  # every pet in the list can be kept


# --------------------------------------------------------------------------- where it lives

def test_it_sits_in_the_free_part_of_the_status_row(host):
    win, p = host
    assert p.isVisible() and _span_ok(win, p)
    bar = win.statusBar()
    assert p.geometry().bottom() <= bar.rect().bottom() and p.height() <= bar.height()
    meter = win.memory_meter
    assert p.geometry().left() > meter.mapTo(bar, QtCore.QPoint(meter.width(), 0)).x()  # never on the reading


def _text_end(w, bar):
    """Where *w*'s text ends (status bar x), no further than its own right edge."""
    end = w.contentsRect().left() + min(w.width(), w.fontMetrics().horizontalAdvance(w.text()))
    return w.mapTo(bar, QtCore.QPoint(end, 0)).x()


def test_a_status_message_pushes_it_aside_and_a_long_one_stops_before_its_corner(host):
    win, p = host
    bar, msg = win.statusBar(), win.status_message
    bar.showMessage("Imported 12 buildings from the scan")
    _settle()
    assert p.isVisible() and p.geometry().left() > _text_end(msg, bar)
    bar.showMessage("A very long message " * 40)
    _settle()
    assert p.isVisible() and p.geometry().left() > _text_end(msg, bar)  # cut short with … before the pet's corner
    assert _span_ok(win, p)
    bar.clearMessage()
    _settle()
    assert p.isVisible()


def test_a_line_laid_over_the_message_pushes_it_aside_too(host):
    """The tool's hint line (ui/large_toolset.py) is drawn over the message's place: the pet keeps off its text,
    and however long the line, the pet still has its corner."""
    win, p = host
    bar, msg = win.statusBar(), win.status_message
    line = QtWidgets.QLabel("Click or drag to select. Shift = add or take out. Ctrl = add. " * 3, msg)
    line.setGeometry(msg.rect())
    line.hide()
    bar.showMessage("x")  # the app's hint line comes and goes as messages do
    bar.clearMessage()
    _settle()
    line.show()
    _settle()
    text_end = _text_end(line, bar)
    assert p.isVisible() and p.span()[0] > text_end and p.geometry().left() > text_end
    line.hide()
    _settle()
    assert p.span()[0] < text_end  # the line gone, its room is the pet's again


def test_switched_off_it_is_gone(host):
    win, p = host
    p.set_on(False)
    _settle()
    assert not p.isVisible() and not p.moving()


def test_it_is_big_enough_to_see_and_the_row_makes_room(qapp):
    win = QtWidgets.QMainWindow()
    win.setCentralWidget(QtWidgets.QWidget())
    memorymeter.install(win)
    win.resize(900, 300)
    win.show()
    _settle()
    bar = win.statusBar()
    before = bar.minimumHeight()
    p = Pet(bar, rng=random.Random(1))
    p.set_on(True)
    _settle()
    try:
        assert p.body_rect().height() >= 26 and bar.height() >= 32
        assert p.body_rect().bottom() <= p.height() and p.body_rect().top() >= 0
        p.set_on(False)
        _settle()
        assert bar.minimumHeight() == before  # the row goes back to its own height
    finally:
        win.close()


# --------------------------------------------------------------------------- what it does

@pytest.mark.parametrize("kind", ["cat", "dog", "penguin", "waifu"])
def test_it_walks_both_ways_plays_and_naps_and_never_leaves_its_stretch(host, kind):
    win, p = host
    p.set_kind(kind)
    seen, ways, xs = set(), set(), []
    for _ in range(1800):  # three minutes, a tenth of a second at a time, the pointer far away
        p.advance(0.1, pointer=None)
        seen.add(p.pose())
        if p.pose() == "walk":
            ways.add(p.facing())
        xs.append(p.body_rect().center().x() + p.x())
        assert _span_ok(win, p)
    assert {"sit", "walk", "play", "run", "sleep"} <= seen
    assert ways == {-1, 1} and max(xs) - min(xs) >= 150  # strolls left and right along the row


def test_it_plays_with_a_toy_that_rolls_and_is_put_away(host):
    win, p = host
    toy_xs = []
    for _ in range(1800):
        p.advance(0.1, pointer=None)
        if p.toy_rect() is not None:
            toy_xs.append(round(p.toy_rect().center().x()))
        elif toy_xs:
            break  # the game is over
    assert len(set(toy_xs)) > 5  # the toy rolled about
    assert p.toy_rect() is None and p.pose() in ("sit", "walk", "sleep")


def test_left_alone_it_naps_and_the_pointer_wakes_it(host):
    win, p = host
    for _ in range(1800):
        p.advance(0.1, pointer=None)
        if p.pose() == "sleep":
            break
    assert p.pose() == "sleep"
    near = _body_centre(p) + QtCore.QPoint(30, 0)
    p.advance(0.1, pointer=near)
    assert p.pose() != "sleep" and p.look() > 0  # awake, looking at the pointer on its right


def test_a_click_makes_it_hop_with_a_heart(host):
    win, p = host
    QTest.mouseClick(p, Qt.LeftButton, Qt.NoModifier, p.body_rect().center().toPoint())
    assert p.pose() == "hop" and p.hearts()
    for _ in range(30):
        p.advance(0.1, pointer=None)
    assert p.pose() != "hop" and not p.hearts()


def test_it_stands_still_without_animations(host, monkeypatch):
    win, p = host
    monkeypatch.setattr(p, "_app_active", lambda: True)
    motion.set_enabled(False, remember=False)
    try:
        p.sync()
        assert not p.moving()
    finally:
        motion.set_enabled(True, remember=False)
    monkeypatch.setattr("postterra_sketchmapper.ui.graphics.current",
                        lambda: type("P", (), {"animations": True})())
    p.sync()
    assert p.moving()
    win.statusBar().hide()  # Present hides the status row: the pet goes with it and stops
    _settle()
    assert not p.isVisible() and not p.moving()


@pytest.mark.parametrize("kind", ["cat", "dog", "penguin", "waifu"])
@pytest.mark.parametrize("pose", ["sit", "walk", "run", "play", "sleep", "hop"])
def test_every_pet_draws_every_pose(kind, pose, qapp):
    img = QtGui.QImage(64, 48, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        pet_art.paint(p, kind, QtCore.QRectF(8, 8, 44, 33), pose, t=1.3, facing=1, blink=False, look=0.5, dark=False)
    finally:
        p.end()
    drawn = sum(1 for x in range(64) for y in range(48) if img.pixelColor(x, y).alpha() > 0)
    assert drawn > 150


def test_the_kinds_look_different(qapp):
    def shot(kind):
        img = QtGui.QImage(64, 48, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QtGui.QPainter(img)
        pet_art.paint(p, kind, QtCore.QRectF(8, 8, 44, 33), "sit", t=0.0, facing=1, blink=False, look=0.0, dark=False)
        p.end()
        return img

    shots = [shot(kind) for kind, _ in KINDS]
    assert all(a != b for i, a in enumerate(shots) for b in shots[i + 1:])


def test_set_kind_changes_the_pet(host):
    win, p = host
    p.set_kind("penguin")
    assert p.kind() == "penguin"
    p.set_kind("unicorn")
    assert p.kind() == "penguin"


# --------------------------------------------------------------------------- in the app

@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    yield w
    w._may_close = lambda: True
    w.close()  # closed, not deleted (queued calls of a deleted window would fault the next test)


def test_the_window_has_no_pet_until_it_is_switched_on(win):
    win.show()
    _settle()
    assert win.ui_layout()["pet"] is False and win.ui_layout()["pet_kind"] == "cat"
    assert win.pet is None or not win.pet.isVisible()
    win.apply_ui_layout({"pet": True, "pet_kind": "dog"})
    _settle()
    assert win.pet.isVisible() and win.pet.kind() == "dog"
    assert store.pet() == {"on": True, "kind": "dog"} and win.ui_layout()["pet"] is True
    win.apply_ui_layout({"pet": False})
    _settle()
    assert not win.pet.isVisible() and store.pet()["on"] is False


def test_a_pet_switched_on_comes_back_next_start(win):
    store.set_pet(on=True, kind="penguin")
    from postterra_sketchmapper import gui

    w2 = gui.MainWindow()
    try:
        w2.show()
        _settle()
        assert w2.pet is not None and w2.pet.is_on() and w2.pet.kind() == "penguin"
    finally:
        w2._may_close = lambda: True
        w2.close()


def test_choosing_the_waifu_shows_her_and_keeps_the_choice(win):
    win.show()
    win.apply_ui_layout({"pet": True, "pet_kind": "waifu"})
    _settle()
    assert win.pet.isVisible() and win.pet.kind() == "waifu"
    assert store.pet() == {"on": True, "kind": "waifu"} and win.ui_layout()["pet_kind"] == "waifu"
    from postterra_sketchmapper import gui

    w2 = gui.MainWindow()  # the next start
    try:
        w2.show()
        _settle()
        assert w2.pet is not None and w2.pet.is_on() and w2.pet.kind() == "waifu"
    finally:
        w2._may_close = lambda: True
        w2.close()


def test_the_waifu_moves_as_she_walks_and_breathes_as_she_sleeps(qapp):
    def shot(pose, t):
        img = QtGui.QImage(64, 48, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QtGui.QPainter(img)
        pet_art.paint(p, "waifu", QtCore.QRectF(8, 8, 44, 33), pose, t=t, facing=1, blink=False, look=0.0, dark=False)
        p.end()
        return img

    for pose in ("walk", "run", "play", "sleep"):
        assert shot(pose, 0.3) != shot(pose, 1.1), pose
    assert shot("sit", 0.0) != shot("walk", 0.0) != shot("sleep", 0.0)


def test_present_hides_the_pet(win):
    win.show()
    win.apply_ui_layout({"pet": True})
    _settle()
    win.enter_present()
    _settle()
    assert not win.pet.isVisible()
    win.leave_present()
    _settle()
    assert win.pet.isVisible()


def test_switching_animations_or_graphics_starts_and_stops_it_at_once(win, monkeypatch):
    from postterra_sketchmapper.ui import graphics

    monkeypatch.setattr(graphics, "_current", graphics._current)  # put back after the test
    win.show()
    win.apply_ui_layout({"pet": True})
    _settle()
    monkeypatch.setattr(win.pet, "_app_active", lambda: True)
    win.pet.sync()
    assert win.pet.moving()
    try:
        win.motion_act.setChecked(False)
        assert not win.pet.moving()
        win.motion_act.setChecked(True)
        assert win.pet.moving()
    finally:
        motion.set_enabled(True, remember=False)
    win.set_graphics_quality("low")
    assert not win.pet.moving()
    win.set_graphics_quality("high")
    assert win.pet.moving()


@pytest.mark.parametrize("kind", ["cat", "dog", "penguin", "waifu"])
def test_every_pet_has_its_own_toy(kind, qapp):
    img = QtGui.QImage(32, 32, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    try:
        pet_art.paint_toy(p, kind, QtCore.QPointF(16, 16), 6.0, spin=0.7)
    finally:
        p.end()
    assert sum(1 for x in range(32) for y in range(32) if img.pixelColor(x, y).alpha() > 0) > 60


def test_esdeath_waifu_stays_inside_canvas_and_shows_style_b_details(qapp):
    """Cap and hair stay clear of the top edge across poses, dark outlines adapt, and Style B details show."""
    def shot(pose, dark=False, happy=False):
        img = QtGui.QImage(128, 96, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QtGui.QPainter(img)
        try:
            pet_art.paint(p, "waifu", QtCore.QRectF(0, 0, 128, 96), pose, t=0.4, facing=1, dark=dark, happy=happy)
        finally:
            p.end()
        return img

    sit_light = shot("sit", dark=False)
    sit_dark = shot("sit", dark=True)
    play = shot("play")
    hop = shot("hop", happy=True)
    for pose in ("sit", "walk", "run", "play", "hop", "sleep"):
        img = shot(pose, happy=(pose == "hop"))
        assert all(img.pixelColor(x, 0).alpha() == 0 for x in range(128)), pose
    assert sit_light != sit_dark
    assert len({sit_light.constBits().tobytes(), play.constBits().tobytes(), hop.constBits().tobytes()}) == 3

    ice_px = black_px = blush_px = 0
    for y in range(96):
        for x in range(128):
            c = sit_light.pixelColor(x, y)
            if c.alpha() >= 180:
                if c.blue() > 205 and c.blue() - c.red() > 35:
                    ice_px += 1
                if c.red() < 55 and c.green() < 55 and c.blue() < 65:
                    black_px += 1
            hc = hop.pixelColor(x, y)
            if hc.alpha() >= 160 and hc.red() > 215 and hc.green() < 165 and hc.blue() < 185:
                blush_px += 1
    assert ice_px >= 400 and black_px >= 150 and blush_px >= 60
