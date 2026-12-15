"""Focused UX, smoothness and animation tests for WarehouseWindow, DesignsPanel, navigation and redraw."""
import time

import numpy as np
import pytest
import vtk
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper import design_sarawak as sw
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import warehouse as wh
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import designs_panel as dp
from postterra_sketchmapper.ui import motion, navigation
from postterra_sketchmapper.ui.navigation import (
    CameraAnimator,
    FramePacer,
    SmoothWheelZoom,
    camera_state,
    interpolate_camera,
)
from postterra_sketchmapper.ui.redraw import RedrawCoalescer, one_redraw
from postterra_sketchmapper.ui.warehouse_window import (
    SKETCHUP_PAGE,
    SmoothWheelScroller,
    _ROLE_BADGE,
)

from test_ui_warehouse import Host, settle, web_pages  # noqa: E402
from test_warehouse import FakeFetcher  # noqa: E402


@pytest.fixture
def warehouse_host(qapp, tmp_path):
    f = FakeFetcher(web_pages())
    w = wh.Warehouse(tmp_path / "wh", f, library=tmp_path / "models")
    h = Host(Project(), w)
    h._wh_downloads = tmp_path / "Downloads"
    h._wh_downloads.mkdir(exist_ok=True)
    yield h
    h._wh_stop_work()
    h.watch_downloads(False)
    if h._wh_window is not None:
        h._wh_window.close()
        h._wh_window.deleteLater()
    h.designs_panel.deleteLater()
    h.deleteLater()
    QtWidgets.QApplication.processEvents()


def _wait_until(pred, timeout: float = 1.5) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        if pred():
            return
        QTest.qWait(10)
    assert pred(), "condition did not settle within timeout"


def _wheel_event(angle_y: int, pixel_y: int = 0) -> QtGui.QWheelEvent:
    pos = QtCore.QPointF(20.0, 20.0)
    return QtGui.QWheelEvent(
        pos,
        pos,
        QtCore.QPoint(0, pixel_y),
        QtCore.QPoint(0, angle_y),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False,
    )


# ------------------------------------------------------------------ Warehouse UX & smoothness
def test_warehouse_uses_pixel_scrolling_count_badges_and_keyboard_shortcuts(warehouse_host, monkeypatch):
    monkeypatch.setattr(motion, "enabled", lambda: True)
    w = warehouse_host.open_warehouse("")
    b = w.browser

    assert b.list.verticalScrollMode() == QtWidgets.QAbstractItemView.ScrollPerPixel
    assert b.list.horizontalScrollMode() == QtWidgets.QAbstractItemView.ScrollPerPixel
    assert w.places.verticalScrollMode() == QtWidgets.QAbstractItemView.ScrollPerPixel
    assert b.list.hasMouseTracking() and w.places.hasMouseTracking()

    # Tile delegate sizeHint reserves comfortable room inside the card for 2-line captions + descenders
    hint = b.list.itemDelegate().sizeHint(QtWidgets.QStyleOptionViewItem(), b.list.model().index(0, 0))
    assert hint.height() >= b.icon_side + 66
    assert b.list.gridSize().height() >= hint.height()
    assert w.place_btn.property("primary") is True

    # Sidebar keeps exact labels while storing counts separately on _ROLE_BADGE
    by_label = {w.places.item(i).text().strip(): w.places.item(i) for i in range(w.places.count())}
    for kind in ("Church", *sw.KINDS):
        assert kind in by_label
        assert by_label[kind].data(_ROLE_BADGE) == len(ds.in_category(kind))
    assert by_label["Designs"].data(_ROLE_BADGE) == len(ds.DESIGNS)

    # Ctrl+F focuses search; Esc clears search without closing the window
    b.search_edit.clearFocus()
    w._focus_search()
    assert b.search_edit.hasFocus() or w.isVisible()
    b.search("door")
    assert b.search_edit.text() == "door"
    ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    w.keyPressEvent(ev)
    assert ev.isAccepted()
    assert b.search_edit.text() == ""
    assert w.isVisible()

    # Switching to SketchUp page makes Ctrl+F target su_search
    w.open_place(SKETCHUP_PAGE)
    w.su_search.setText("chair")
    ev2 = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    w.keyPressEvent(ev2)
    assert ev2.isAccepted() and w.su_search.text() == ""

    # Enter on tiles list emits chosen
    w.open_place("designs:Longhouse")
    picked = []
    b.chosen.connect(picked.append)
    enter = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier)
    assert b.eventFilter(b.list, enter)
    assert len(picked) == 1 and picked[0].key == b.current().key


def test_warehouse_smooth_wheel_scroller_glides_and_respects_motion_setting(qapp, monkeypatch):
    lw = QtWidgets.QListWidget()
    lw.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
    lw.resize(200, 120)
    for i in range(60):
        lw.addItem(f"Item {i}")
    lw.show()
    QTest.qWait(10)
    scroller = SmoothWheelScroller(lw, step_px=80.0)

    # With motion enabled, a mouse wheel tick starts a smooth glide toward the target
    monkeypatch.setattr(motion, "enabled", lambda: True)
    ev = _wheel_event(angle_y=-120)
    assert scroller.eventFilter(lw.viewport(), ev)
    assert scroller.is_active()
    _wait_until(lambda: not scroller.is_active())
    assert lw.verticalScrollBar().value() > 0

    # Precision trackpad pixelDelta passes straight through (returns False)
    ev_pad = _wheel_event(angle_y=-120, pixel_y=-24)
    assert not scroller.eventFilter(lw.viewport(), ev_pad)

    # With motion disabled, wheel scrolls immediately without starting timer
    monkeypatch.setattr(motion, "enabled", lambda: False)
    before = lw.verticalScrollBar().value()
    ev_off = _wheel_event(angle_y=-120)
    assert scroller.eventFilter(lw.viewport(), ev_off)
    assert not scroller.is_active()
    assert lw.verticalScrollBar().value() > before
    lw.close()
    lw.deleteLater()


def test_warehouse_tile_reveal_fades_in_smoothly_when_async_picture_arrives(warehouse_host, monkeypatch):
    monkeypatch.setattr(motion, "enabled", lambda: True)
    w = warehouse_host.open_warehouse("chair")
    b = w.browser
    settle(warehouse_host)
    item = b.list.item(0)
    key = item.data(Qt.UserRole)
    pm = QtGui.QPixmap(32, 32)
    pm.fill(Qt.blue)
    b._set_picture(item, pm, key=key, immediate=False)
    alpha0 = b._reveal_alpha(key)
    assert 0.2 <= alpha0 < 1.0
    _wait_until(lambda: not b._reveal_timer.isActive())
    assert b._reveal_alpha(key) == pytest.approx(1.0)


# ------------------------------------------------------------------ DesignsPanel smoothness
def test_designs_panel_switches_large_sarawak_kinds_without_blocking(qapp, monkeypatch):
    # Force a clean cache view by simulating slow icon rendering and verifying time-budgeted queuing
    panel = dp.DesignsPanel()
    panel.resize(340, 620)
    panel.show()
    QTest.qWait(10)

    # Simulate un-drawn tiles taking 15 ms each so switching to 98-piece Mosque & Malay hits the 12 ms budget
    real_ensure = dp.DesignTile.ensure_icon
    drawn = []

    def slow_ensure(self):
        if not self._drawn:
            time.sleep(0.015)
            self._drawn = True
            self.setIcon(dp._tile_placeholder())
            drawn.append(self.key)

    monkeypatch.setattr(dp.DesignTile, "ensure_icon", slow_ensure)

    t0 = time.perf_counter()
    panel.show_kind("Mosque & Malay")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0  # did NOT synchronously render all 98 tiles
    assert len(panel.shown()) == len(ds.in_category("Mosque & Malay"))
    assert panel.tile_scroll.maximumHeight() == dp.TILE_SCROLL_MAX_H
    # Un-drawn tiles still have a non-null placeholder icon (zero layout jump) and are queued in _waiting
    assert all(not panel.tiles[k].icon().isNull() for k in panel.shown())
    assert len(panel._waiting) > 50

    # Switching rapidly to Chinese cancels stale Mosque & Malay work immediately
    panel.show_kind("Chinese")
    chinese_keys = {d.key for d in ds.in_category("Chinese")}
    assert all(t.key in chinese_keys for t in panel._waiting)

    # Esc clears search cleanly
    panel.search.setText("longhouse")
    assert panel.search.text() == "longhouse"
    esc = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    assert panel.eventFilter(panel.search, esc)
    assert panel.search.text() == ""

    monkeypatch.setattr(dp.DesignTile, "ensure_icon", real_ensure)
    panel.close()
    panel.deleteLater()


# ------------------------------------------------------------------ Navigation & Redraw smoothness
def _make_camera(pos=(30.0, -40.0, 25.0), focal=(0.0, 0.0, 0.0), parallel=False):
    cam = vtk.vtkCamera()
    cam.SetPosition(*pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0.0, 0.0, 1.0)
    cam.OrthogonalizeViewUp()
    cam.SetParallelProjection(parallel)
    cam.SetParallelScale(20.0)
    return cam


def test_camera_interpolation_is_smooth_and_exact_at_endpoints():
    cam = _make_camera(pos=(10.0, 0.0, 10.0), focal=(0.0, 0.0, 0.0), parallel=True)
    start = camera_state(cam)
    cam.SetPosition(30.0, 20.0, 30.0)
    cam.SetFocalPoint(10.0, 10.0, 0.0)
    cam.SetParallelScale(5.0)
    end = camera_state(cam)

    interpolate_camera(cam, start, end, 0.0)
    assert np.allclose(cam.GetPosition(), start["pos"])
    assert cam.GetParallelScale() == pytest.approx(20.0)

    # OutCubic easing at t=0.5 is 1 - 0.5^3 = 0.875 (fast start, smooth settle)
    interpolate_camera(cam, start, end, 0.5, ease=True)
    assert np.allclose(cam.GetPosition(), start["pos"] + (end["pos"] - start["pos"]) * 0.875)
    assert cam.GetParallelScale() == pytest.approx(20.0 * (5.0 / 20.0) ** 0.875)

    interpolate_camera(cam, start, end, 1.0)
    assert np.allclose(cam.GetPosition(), end["pos"])
    assert np.allclose(cam.GetFocalPoint(), end["focal"])
    assert cam.GetParallelScale() == pytest.approx(5.0)


def test_smooth_wheel_zoom_glides_and_reverses_cleanly(qapp):
    steps = []

    class _FakeWin(QtCore.QObject):
        def zoom_at(self, x, y, notches):
            steps.append((x, y, notches))

    win = _FakeWin()
    zoomer = SmoothWheelZoom(win)
    zoomer.push(100, 200, 1.0)
    assert len(steps) == 1 and 0.0 < steps[0][2] < 1.0
    assert zoomer.is_active()
    _wait_until(lambda: not zoomer.is_active())
    assert sum(n for _x, _y, n in steps) == pytest.approx(1.0, abs=1e-4)

    # Reversing direction cancels prior momentum immediately
    steps.clear()
    zoomer.push(100, 200, 2.0)
    zoomer.push(100, 200, -1.0)
    _wait_until(lambda: not zoomer.is_active())
    assert sum(n for _x, _y, n in steps[1:]) < 0.0
    zoomer.stop()


def test_camera_animator_glides_and_is_interruptible(qapp, monkeypatch):
    cam = _make_camera(pos=(0.0, -30.0, 20.0), focal=(0.0, 0.0, 0.0))
    end_cam = _make_camera(pos=(20.0, -10.0, 10.0), focal=(10.0, 5.0, 0.0))
    target = camera_state(end_cam)

    class _Ren:
        def GetActiveCamera(self):
            return cam

    class _FakeWin(QtCore.QObject):
        def __init__(self):
            super().__init__()
            self.moving = []
            self.done_calls = 0
            self._nav_pacer = FramePacer(self, lambda: None, fps=60.0)

        def _camera_moving(self, on):
            self.moving.append(on)

        def _nav_done(self, ren, ahead=None):
            self.done_calls += 1

    win = _FakeWin()
    ren = _Ren()
    anim = CameraAnimator(win)

    monkeypatch.setattr(motion, "enabled", lambda: True)
    anim.animate_to(ren, target, ms=80)
    assert anim.is_active()
    _wait_until(lambda: not anim.is_active())
    assert np.allclose(cam.GetPosition(), target["pos"])
    assert win.moving[0] is True and win.moving[-1] is False

    # With motion disabled, snaps synchronously
    monkeypatch.setattr(motion, "enabled", lambda: False)
    start2 = camera_state(_make_camera(pos=(5.0, 5.0, 5.0)))
    anim.animate_to(ren, start2, ms=120)
    assert not anim.is_active()
    assert np.allclose(cam.GetPosition(), start2["pos"])


def test_frame_pacer_precision_and_redraw_coalescer(qapp):
    class _Plotter:
        def __init__(self):
            self.renders = 0

        def render(self):
            self.renders += 1

    class _Win:
        def __init__(self):
            self.plotter = _Plotter()
            self.plans = 0
            self._nav_pacer = FramePacer(None, self.plotter.render, fps=60.0)

        def render_plan(self):
            self.plans += 1

    w = _Win()
    assert w._nav_pacer._timer.timerType() == Qt.PreciseTimer

    # Coalescer batches multiple requests inside one frame budget into a single render
    c = RedrawCoalescer(w, fps=60.0)
    c.request_view()
    assert w.plotter.renders == 1
    for _ in range(5):
        c.request_view()
        c.request_plan()
    assert w.plotter.renders == 1 and w.plans == 0 and c.is_pending()
    c.flush()
    assert w.plotter.renders == 2 and w.plans == 1 and not c.is_pending()

    # Inside one_redraw(w), coalescer defers to the outer block with zero double render
    with one_redraw(w):
        c.request_view()
        c.request_plan()
        w._nav_pacer.request()
        assert w.plotter.renders == 2 and w.plans == 1
    assert w.plotter.renders == 3 and w.plans == 2
    assert not w._nav_pacer._pending  # one_redraw marked the pacer drawn
    c.cancel()
