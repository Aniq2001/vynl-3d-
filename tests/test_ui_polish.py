"""Tests for UI design polish & smooth animations across motion, theme, topbar, toolrail, and tray."""
import re
from dataclasses import replace

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import motion
from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui.toolrail import RailBar, RailButton, ToolRail
from postterra_sketchmapper.ui.topbar import TopBar


@pytest.fixture
def moving(qapp):
    motion.set_enabled(True, remember=False)
    yield
    motion.set_enabled(True, remember=False)
    motion.set_rail_effect("glide")


@pytest.fixture
def still(qapp):
    motion.set_enabled(False, remember=False)
    yield
    motion.set_enabled(True, remember=False)
    motion.set_rail_effect("glide")


# --------------------------------------------------------------------------- motion.py curves & helpers

def test_new_easing_curves_are_monotonic_smooth_and_bounded():
    for curve in (motion.SMOOTH, motion.DECEL, motion.SNAPPY, motion.GENTLE):
        assert curve.valueForProgress(0.0) == pytest.approx(0.0, abs=1e-4)
        assert curve.valueForProgress(1.0) == pytest.approx(1.0, abs=1e-4)
        vals = [curve.valueForProgress(i / 50) for i in range(51)]
        assert all(a <= b + 1e-6 for a, b in zip(vals, vals[1:]))


def test_stop_all_stops_multiple_running_animations(moving):
    w = QtWidgets.QWidget()
    motion.animate(w, b"pos", QtCore.QPoint(120, 40), ms=400)
    motion.animate(w, b"maximumHeight", 200, ms=400, start=20)
    assert motion.is_running(w, b"pos") and motion.is_running(w, b"maximumHeight")
    motion.stop_all(w)
    assert not motion.is_running(w, b"pos") and not motion.is_running(w, b"maximumHeight")


def test_rapid_reveal_panel_never_drifts_resting_position(moving):
    host = QtWidgets.QWidget()
    host.resize(300, 200)
    w = QtWidgets.QLabel("panel", host)
    w.setGeometry(20, 30, 120, 40)
    host.show()
    QtWidgets.QApplication.processEvents()
    rest = w.pos()
    for _ in range(4):
        motion.reveal_panel(w, ms=90, rise=8)
        QTest.qWait(15)
    QTest.qWait(260)
    assert w.pos() == rest
    assert w.graphicsEffect() is None
    assert not hasattr(w, "_motion_rest_pos")
    host.close()


def test_animate_height_expands_collapses_and_interrupts_cleanly(moving):
    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    box = QtWidgets.QLabel("collapsible content")
    box.setMinimumHeight(0)
    lay.addWidget(box)
    host.resize(240, 200)
    host.show()
    QtWidgets.QApplication.processEvents()

    done = []
    anim = motion.animate_height(box, 0, ms=90, hide_on_zero=True, done=lambda: done.append("closed"))
    assert anim is not None
    QTest.qWait(220)
    assert not box.isVisible() and box.maximumHeight() == motion.QWIDGETSIZE_MAX and done == ["closed"]

    motion.animate_height(box, 60, ms=90, restore_max=True, done=lambda: done.append("opened"))
    assert box.isVisible()
    QTest.qWait(220)
    assert box.isVisible() and box.maximumHeight() == motion.QWIDGETSIZE_MAX and done == ["closed", "opened"]
    host.close()


def test_animate_height_and_width_jump_immediately_when_motion_off(still):
    w = QtWidgets.QWidget()
    w.show()
    done = []
    assert motion.animate_height(w, 0, ms=200, hide_on_zero=True, done=lambda: done.append("h")) is None
    assert not w.isVisible() and w.maximumHeight() == motion.QWIDGETSIZE_MAX
    assert motion.animate_width(w, 180, ms=200, done=lambda: done.append("w")) is None
    assert w.maximumWidth() == 180 and done == ["h", "w"]
    w.close()


def test_collapsible_section_toggles_smoothly_and_cancels_on_rapid_clicks(moving):
    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    sec = motion.CollapsibleSection("Face style", QtWidgets.QLabel("Inner content"), open_=True, ms=80)
    lay.addWidget(sec)
    host.resize(260, 200)
    host.show()
    QtWidgets.QApplication.processEvents()

    states = []
    sec.toggled.connect(states.append)
    # rapid clicks: collapse -> re-open -> collapse
    sec.header.click()
    QTest.qWait(20)
    sec.header.click()
    QTest.qWait(20)
    sec.header.click()
    QTest.qWait(220)
    assert states == [False, True, False]
    assert not sec.is_open() and not sec.body.isVisible()
    sec.set_open(True, animate_change=False)
    assert sec.is_open() and sec.body.isVisible()
    host.close()


def test_hover_elevation_tracks_hover_and_press(moving):
    b = QtWidgets.QPushButton("Action")
    b.resize(100, 32)
    b.show()
    elev = motion.HoverElevation(b, hover_ms=60, press_ms=50)
    QtWidgets.QApplication.sendEvent(b, QtGui.QHoverEvent(QtCore.QEvent.HoverEnter, QtCore.QPointF(10, 10),
                                                          QtCore.QPointF(10, 10), QtCore.QPointF(-1, -1)))
    QTest.qWait(140)
    assert elev.hover == pytest.approx(1.0)
    QtWidgets.QApplication.sendEvent(b, QtGui.QHoverEvent(QtCore.QEvent.HoverLeave, QtCore.QPointF(-5, -5),
                                                          QtCore.QPointF(-5, -5), QtCore.QPointF(10, 10)))
    QTest.qWait(180)
    assert elev.hover == pytest.approx(0.0)
    b.close()


# --------------------------------------------------------------------------- theme.py QSS & visual hierarchy

@pytest.mark.parametrize("pid", ["light", "dark", "christmas", "cny", "raya", "gawai", "sakura", "ocean"])
def test_polished_stylesheet_renders_cleanly_for_everyday_and_festive_themes(pid):
    qss = th.stylesheet(ap.preset(pid))
    assert "QTabBar::tab:selected" in qss
    assert "QScrollBar:vertical { background: transparent; width: 8px;" in qss
    assert "QLineEdit#FindBox:focus" in qss
    assert "QToolButton#TrayFoldHeader:hover" in qss
    assert "QRadioButton::indicator:checked" in qss
    assert "$" not in qss  # no unresolved template placeholders


def test_roundness_zero_still_zeroes_every_new_radius():
    qss = th.stylesheet(replace(ap.preset("light"), roundness=0.0))
    assert not re.search(r"radius: [1-9]", qss)


def test_contrast_stylesheet_styles_tabs_and_fold_headers_sharply():
    qss = th.stylesheet("contrast")
    assert "QTabBar::tab:selected" in qss and "QToolButton#TrayFoldHeader:hover" in qss
    assert "QScrollBar::handle:vertical, QScrollBar::handle:horizontal" in qss


# --------------------------------------------------------------------------- topbar & toolrail polish

def test_topbar_buttons_have_consistent_cursor_and_smooth_file_update(moving):
    top = TopBar(QtWidgets.QMenu(), QtGui.QAction("Undo"), QtGui.QAction("Redo"), ["Start", "Model"])
    top.resize(900, 54)
    top.show()
    QtWidgets.QApplication.processEvents()
    for b in (top.menu_btn, top.undo_btn, top.redo_btn, top.theme_btn, top.export_btn):
        assert b.cursor().shape() == Qt.PointingHandCursor
    top.set_file_name("Sarawak Longhouse.bin")
    assert top.file_label.text() == "Sarawak Longhouse.bin"
    QTest.qWait(260)
    assert top.file_label.graphicsEffect() is None
    top.close()


def test_rail_button_tactile_press_animates_and_resets_cleanly(moving):
    owner = QtWidgets.QWidget()
    act = QtGui.QAction("Select", owner, checkable=True)
    act.setChecked(True)
    rail = ToolRail([act])
    rail.resize(60, 120)
    rail.show()
    QtWidgets.QApplication.processEvents()
    b = rail.buttons()[0]
    assert isinstance(b, RailButton) and b.press == 0.0
    QTest.mousePress(b, Qt.LeftButton)
    QTest.qWait(130)
    assert b.press > 0.5
    QTest.mouseRelease(b, Qt.LeftButton)
    QTest.qWait(220)
    assert b.press == pytest.approx(0.0, abs=0.02)
    rail.close()
    owner.deleteLater()


def test_accent_pill_paints_indicator_bar_in_vertical_and_horizontal_rail(qapp):
    owner = QtWidgets.QWidget()
    group = QtGui.QActionGroup(owner)
    acts = []
    for name in ("Select", "Rect"):
        a = QtGui.QAction(name, owner, checkable=True)
        group.addAction(a)
        acts.append(a)
    acts[0].setChecked(True)
    rail = ToolRail(acts)
    rail.setStyleSheet(th.stylesheet("light"))
    rail.resize(60, 180)
    rail.show()
    QtWidgets.QApplication.processEvents()
    rail.pill.snap()
    img = rail.pill.widget.grab().toImage()
    accent = th.qcolor(th.palette("light")["accent"])
    found_accent = any(
        abs(img.pixelColor(x, y).red() - accent.red()) < 15
        and abs(img.pixelColor(x, y).green() - accent.green()) < 15
        and abs(img.pixelColor(x, y).blue() - accent.blue()) < 15
        for x in range(min(6, img.width()))
        for y in range(img.height())
    )
    assert found_accent, "accent indicator bar should be painted on the leading edge of the vertical pill"
    rail.set_orientation(Qt.Horizontal)
    rail.resize(180, 60)
    QtWidgets.QApplication.processEvents()
    rail.pill.snap()
    img_h = rail.pill.widget.grab().toImage()
    found_bottom = any(
        abs(img_h.pixelColor(x, y).red() - accent.red()) < 15
        and abs(img_h.pixelColor(x, y).green() - accent.green()) < 15
        and abs(img_h.pixelColor(x, y).blue() - accent.blue()) < 15
        for x in range(img_h.width())
        for y in range(max(0, img_h.height() - 6), img_h.height())
    )
    assert found_bottom, "accent indicator bar should sit along the bottom edge of a horizontal pill"
    rail.close()
    owner.deleteLater()


def test_tray_has_smooth_scroll_and_collapsible_sections(qapp, tmp_path, monkeypatch):
    from postterra_sketchmapper import gui

    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    win = gui.MainWindow()
    win.synchronous = True
    try:
        assert win.comp_list.verticalScrollMode() == QtWidgets.QAbstractItemView.ScrollPerPixel
        assert win.mat_list.verticalScrollMode() == QtWidgets.QAbstractItemView.ScrollPerPixel
        assert win.scene_list.verticalScrollMode() == QtWidgets.QAbstractItemView.ScrollPerPixel
        assert isinstance(win.style_face_section, motion.CollapsibleSection)
        assert isinstance(win.style_edges_section, motion.CollapsibleSection)
        assert isinstance(win.mi_stats_section, motion.CollapsibleSection)
        assert win.style_face_section.is_open() and win.mi_stats_section.is_open()
        win.open_panel("styles")
        QtWidgets.QApplication.processEvents()
        assert win.current_panel() == "styles"
    finally:
        win._may_close = lambda: True
        win.close()
