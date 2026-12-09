"""The pet in the status row: off by default, cat / dog / penguin, kept out of the way, still without animations."""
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
    left, right = p.span()
    g = p.geometry()
    return left <= g.left() and g.right() <= right


# --------------------------------------------------------------------------- the setting

def test_the_pet_is_off_until_switched_on_and_kept():
    assert store.pet() == {"on": False, "kind": "cat"}
    store.set_pet(on=True, kind="penguin")
    assert store.pet() == {"on": True, "kind": "penguin"}
    store.set_pet(kind="dragon")  # not a pet: ignored
    assert store.pet()["kind"] == "penguin"


def test_three_pets_to_choose_from():
    assert [k for k, _ in KINDS] == ["cat", "dog", "penguin"]
    assert [t for _, t in KINDS] == ["Cat", "Dog", "Penguin"]


# --------------------------------------------------------------------------- where it lives

def test_it_sits_in_the_free_part_of_the_status_row(host):
    win, p = host
    assert p.isVisible() and _span_ok(win, p)
    bar = win.statusBar()
    assert p.geometry().bottom() <= bar.rect().bottom() and p.height() <= bar.height()
    meter = win.memory_meter
    assert p.geometry().left() > meter.mapTo(bar, QtCore.QPoint(meter.width(), 0)).x()  # never on the reading


def test_a_status_message_pushes_it_aside_and_a_long_one_hides_it(host):
    win, p = host
    bar = win.statusBar()
    bar.showMessage("Imported 12 buildings from the scan")
    _settle()
    msg = win.status_message
    text_end = msg.mapTo(bar, QtCore.QPoint(msg.fontMetrics().horizontalAdvance(msg.text()), 0)).x()
    assert p.isVisible() and p.geometry().left() > text_end
    bar.showMessage("A very long message " * 40)
    _settle()
    assert not p.isVisible() and p.is_on()  # no room: not shown, still switched on
    bar.clearMessage()
    _settle()
    assert p.isVisible()


def test_switched_off_it_is_gone(host):
    win, p = host
    p.set_on(False)
    _settle()
    assert not p.isVisible() and not p.moving()


# --------------------------------------------------------------------------- what it does

def test_it_strolls_and_sits_and_never_leaves_its_stretch(host):
    win, p = host
    seen = set()
    for _ in range(1200):  # two minutes, a tenth of a second at a time, the pointer far away
        p.advance(0.1, pointer=None)
        seen.add(p.pose())
        assert _span_ok(win, p)
    assert {"sit", "walk"} <= seen


def test_left_alone_it_naps_and_the_pointer_wakes_it(host):
    win, p = host
    for _ in range(900):
        p.advance(0.1, pointer=None)
    assert p.pose() == "sleep"
    near = p.mapToGlobal(p.rect().center()) + QtCore.QPoint(30, 0)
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


@pytest.mark.parametrize("kind", ["cat", "dog", "penguin"])
@pytest.mark.parametrize("pose", ["sit", "walk", "sleep", "hop"])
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

    cat, dog, penguin = shot("cat"), shot("dog"), shot("penguin")
    assert cat != dog and dog != penguin and cat != penguin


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
