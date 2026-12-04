"""Animations: a gentle spring, glides that jump straight to the end when motion is off, the glass pill that slides
under the chosen button, and pages that fade in."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import motion, store
from postterra_sketchmapper.ui.toolrail import ToolRail
from postterra_sketchmapper.ui.widgets import Segmented


@pytest.fixture
def still(qapp):
    motion.set_enabled(False, remember=False)
    yield
    motion.set_enabled(True, remember=False)


@pytest.fixture
def moving(qapp):
    motion.set_enabled(True, remember=False)
    yield


def _row(n=3):
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    group = QtWidgets.QButtonGroup(box)
    buttons = []
    for i in range(n):
        b = QtWidgets.QToolButton(text=f"B{i}", checkable=True)
        b.setFixedWidth(40 + 10 * i)
        group.addButton(b)
        lay.addWidget(b)
        buttons.append(b)
    box.resize(300, 40)
    box.show()
    QtWidgets.QApplication.processEvents()
    return box, buttons


def test_the_spring_starts_at_0_ends_at_1_and_overshoots_a_little():
    curve = motion.SPRING
    assert curve.valueForProgress(0.0) == pytest.approx(0.0) and curve.valueForProgress(1.0) == pytest.approx(1.0)
    peak = max(curve.valueForProgress(i / 200) for i in range(201))
    assert 1.02 < peak < 1.15


def test_motion_is_on_by_default_and_the_choice_is_remembered(qapp):
    assert store.motion() == motion.system_default()
    store.set_motion(False)
    assert store.motion() is False
    store.set_motion(True)
    assert store.motion() is True


def test_animate_jumps_to_the_end_when_motion_is_off(still):
    w = QtWidgets.QWidget()
    done = []
    anim = motion.animate(w, b"pos", QtCore.QPoint(30, 40), done=lambda: done.append(1))
    assert anim is None and w.pos() == QtCore.QPoint(30, 40) and done == [1]


def test_animate_glides_to_the_end_when_motion_is_on(moving):
    w = QtWidgets.QWidget()
    done = []
    anim = motion.animate(w, b"pos", QtCore.QPoint(50, 0), ms=120, done=lambda: done.append(1))
    assert anim is not None and w.pos() != QtCore.QPoint(50, 0)
    QTest.qWait(300)
    assert w.pos() == QtCore.QPoint(50, 0) and done == [1]


def test_a_new_animation_of_the_same_property_takes_over(moving):
    w = QtWidgets.QWidget()
    first = motion.animate(w, b"pos", QtCore.QPoint(100, 0), ms=400)
    motion.animate(w, b"pos", QtCore.QPoint(0, 60), ms=100)
    assert first.state() == QtCore.QAbstractAnimation.Stopped
    QTest.qWait(300)
    assert w.pos() == QtCore.QPoint(0, 60)


def test_stopping_a_glide_leaves_the_widget_where_it_is_and_can_be_done_again(moving):
    w = QtWidgets.QWidget()
    motion.animate(w, b"pos", QtCore.QPoint(200, 0), ms=400)
    QTest.qWait(60)
    assert motion.is_running(w, b"pos")
    motion.stop(w, b"pos")
    at = w.pos()
    assert not motion.is_running(w, b"pos") and at != QtCore.QPoint(200, 0)
    QTest.qWait(100)
    assert w.pos() == at
    motion.stop(w, b"pos")  # nothing running: harmless
    motion.stop(QtWidgets.QWidget(), b"geometry")


def test_a_glide_that_qt_already_deleted_is_not_running(moving):
    w = QtWidgets.QWidget()
    anim = motion.animate(w, b"pos", QtCore.QPoint(50, 0), ms=400)
    anim.stop()  # stopped behind motion's back: Qt deletes it
    QtWidgets.QApplication.processEvents()
    assert not motion.is_running(w, b"pos")
    motion.stop(w, b"pos")


def test_the_pill_sits_under_the_checked_button(still):
    box, buttons = _row()
    pill = motion.SlidingPill(box, buttons)
    buttons[2].setChecked(True)
    QtWidgets.QApplication.processEvents()
    assert pill.widget.isVisible() and pill.widget.geometry() == buttons[2].geometry()
    kids = box.children()
    assert kids.index(pill.widget) < kids.index(buttons[0])  # drawn under the buttons' text


def test_the_pill_slides_to_a_newly_checked_button(moving):
    box, buttons = _row()
    pill = motion.SlidingPill(box, buttons)
    buttons[0].setChecked(True)
    QTest.qWait(500)
    buttons[2].setChecked(True)
    QTest.qWait(30)
    assert pill.widget.geometry() != buttons[2].geometry()  # still on its way
    QTest.qWait(600)
    assert pill.widget.geometry() == buttons[2].geometry()


def test_the_pill_follows_its_button_when_the_layout_changes(still):
    box, buttons = _row()
    pill = motion.SlidingPill(box, buttons)
    buttons[1].setChecked(True)
    QtWidgets.QApplication.processEvents()
    buttons[0].setFixedWidth(90)
    QTest.qWait(50)
    assert pill.widget.geometry() == buttons[1].geometry()


def test_the_pill_hides_when_no_button_is_checked(still):
    box, buttons = _row()
    pill = motion.SlidingPill(box, buttons)
    QtWidgets.QApplication.processEvents()
    assert not pill.widget.isVisible()


def test_the_pill_can_follow_a_button_chosen_by_the_caller(still):
    box, buttons = _row()
    for b in buttons:
        b.setCheckable(False)  # like the step bar: the current step isn't a checked button
    chosen = {"b": buttons[1]}
    pill = motion.SlidingPill(box, buttons, current=lambda: chosen["b"])
    QtWidgets.QApplication.processEvents()
    assert pill.widget.geometry() == buttons[1].geometry()
    chosen["b"] = buttons[2]
    pill.slide()
    assert pill.widget.geometry() == buttons[2].geometry()
    chosen["b"] = None
    pill.slide()
    assert not pill.widget.isVisible()


def test_fade_in_leaves_nothing_behind(moving):
    w = QtWidgets.QLabel("page")
    w.resize(100, 40)
    w.show()
    motion.fade_in(w, ms=80)
    assert w.graphicsEffect() is not None
    QTest.qWait(300)
    assert w.graphicsEffect() is None


def test_fade_in_does_nothing_when_motion_is_off(still):
    w = QtWidgets.QLabel("page")
    w.show()
    motion.fade_in(w)
    assert w.graphicsEffect() is None


def test_segmented_switches_have_a_sliding_pill(still):
    seg = Segmented(["3D", "Plan + 3D", "3 views"])
    seg.show()
    seg.set_index(2)
    QtWidgets.QApplication.processEvents()
    assert seg.pill.widget.geometry() == seg._buttons[2].geometry()


def test_the_tool_rail_pill_follows_the_chosen_tool_but_not_the_sun(qapp, still):
    owner = QtWidgets.QWidget()
    group = QtGui.QActionGroup(owner)
    tools = []
    for name in ("Select", "Rectangle", "Polygon"):
        act = QtGui.QAction(name, owner, checkable=True)
        group.addAction(act)
        tools.append(act)
    sun = QtGui.QAction("Sun", owner, checkable=True)
    rail = ToolRail(tools, bottom=[sun])
    rail.resize(80, 400)
    rail.show()
    tools[1].setChecked(True)
    QtWidgets.QApplication.processEvents()
    buttons = rail.buttons()
    assert rail.pill.widget.geometry() == buttons[1].geometry()
    sun.setChecked(True)
    QtWidgets.QApplication.processEvents()
    assert rail.pill.widget.geometry() == buttons[1].geometry()
    assert buttons[-1].property("pilled") is not True  # the Sun keeps its own checked look
