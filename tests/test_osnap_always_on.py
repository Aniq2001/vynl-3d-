"""Object snap is always on (the owner, 2026-12-19): no OSNAP button, F3 key or typed command turns it off. And since
it can't be turned off, it must catch only points that are there: a triangle or an L was caught at the corners of the
box round it."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtGui, QtWidgets
from shapely.geometry import Polygon

from postterra_sketchmapper import cad, gui

TRIANGLE = [(16, 0), (24, 2), (18, 9)]
ELL = [(-14, 0), (-6, 0), (-6, 3), (-10, 3), (-10, 8), (-14, 8)]


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1280, 800)
    w.show()
    w.plotter.ren_win.SetOffScreenRendering(1)
    w.plotter.ren_win.SetSize(1000, 700)
    yield w
    w._may_close = lambda: True
    w.close()


def test_nothing_turns_object_snap_off(win):
    assert win.osnap_on is True
    assert list(win.cmd_bar.buttons) == ["SNAP", "GRID", "ORTHO", "AXIS"]
    assert not [b for b in win.findChildren(QtWidgets.QToolButton) if b.text() == "OSNAP"]
    keys = [k.toString() for a in win.findChildren(QtGui.QAction) for k in a.shortcuts()]
    assert "F3" not in keys and {"F6", "F7", "F8", "F9"} <= set(keys)
    assert cad.resolve_command("osnap") is None and cad.resolve_command("os") is None
    win.run_command("osnap")
    assert win.osnap_on is True
    for name in ("SNAP", "GRID", "ORTHO", "AXIS"):  # the others still switch
        was = win._toggle_state(name)
        win._set_toggle(name, not was)
        assert win._toggle_state(name) is (not was) and win.cmd_bar.buttons[name].isChecked() is (not was)
        win._set_toggle(name, was)
    assert win.osnap_on is True


def _shapes(win):
    win.new_h.setValue(0.0)
    win._create_building(Polygon(TRIANGLE))
    win._create_building(Polygon(ELL))
    win._after_model_change(select=[])
    c = win.plotter.renderer.GetActiveCamera()
    c.SetPosition(5, -30, 45)
    c.SetFocalPoint(5, 3, 0)
    c.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()


def _caught(win, p, mode):
    """Where the tool puts the point with the mouse a few pixels off *p*."""
    win._cancel_drawing()
    win.set_mode(mode)
    x, y = np.asarray(gui._world_to_display(win.plotter, (*p, 0.0)))[:2] + (4, -3)
    return np.asarray(win._cad_xy(win._ground_point(x, y)[:2], None, (x, y))[0], float)[:2]


@pytest.mark.parametrize("mode", ["line", "rect", "poly", "circle"])
def test_real_corners_are_caught_and_box_corners_are_not(win, mode):
    _shapes(win)
    for p in TRIANGLE + ELL + [(20, 1), (-8, 3)]:  # corners and two middles of sides
        assert np.allclose(_caught(win, p, mode), p, atol=1e-3), p
    for p in [(24, 9), (24, 0), (16, 9), (-6, 8)]:  # corners of the boxes round them: nothing is there
        assert not np.allclose(_caught(win, p, mode), p, atol=1e-3), p


def test_a_faces_centre_is_its_own(win):
    _shapes(win)
    assert np.allclose(_caught(win, (58 / 3, 11 / 3), "line"), (58 / 3, 11 / 3), atol=1e-3)
    assert not np.allclose(_caught(win, (20, 4.5), "line"), (20, 4.5), atol=1e-3)  # the middle of its box


def test_a_moved_face_is_caught_where_it_is_now(win):
    _shapes(win)
    win._snap_geometry()
    m = win.project.models[0]
    M = np.array(m.matrix, float)
    M[0, 3] += 5.0
    m.matrix = M
    win._cad_model_changed()
    ends = np.asarray(win._snap_geometry()[0])[:, :2]
    assert np.min(np.linalg.norm(ends - (21, 0), axis=1)) < 1e-3
    assert np.min(np.linalg.norm(ends - (16, 0), axis=1)) > 1.0
