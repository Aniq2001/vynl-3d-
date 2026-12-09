"""A big model is always drawn as it is, even while the camera moves: no cut-down copy is made of it.

Making that copy crashed PostTerra on a detailed SketchUp church (5 million triangles): the simplifier needed more
memory than the PC had free and, deep in VTK on a background thread, ran out with no error PostTerra could catch.
The church turns at about 30 frames a second on the original, so the copy is not needed."""
import time

import pytest
import pyvista as pv
from PySide6 import QtCore, QtWidgets


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _big_model(win, tmp_path) -> int:
    path = tmp_path / "big.stl"
    pv.Sphere(radius=5.0, theta_resolution=400, phi_resolution=400).save(path)  # ~318,000 triangles
    win.project.import_model(path)
    win.render_model()
    return max(a.GetMapper().GetInput().GetNumberOfCells() for a in win.model_actors)


def _settle(seconds=1.5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        QtCore.QThread.msleep(20)
    QtCore.QThreadPool.globalInstance().waitForDone(5000)
    QtWidgets.QApplication.processEvents()


def test_a_big_model_stays_the_original_while_the_camera_moves(win, tmp_path):
    full = _big_model(win, tmp_path)
    assert full > 300_000
    _settle()
    win.lod.moving()
    assert max(a.GetMapper().GetInput().GetNumberOfCells() for a in win.model_actors) == full
    win.lod.stopped()


def test_no_cut_down_copy_is_made_of_a_big_model(win, tmp_path):
    _big_model(win, tmp_path)
    _settle()
    assert win.lod.built == 0 and not win.lod._jobs
    assert all(not k.startswith("model_") for k in win.lod._items)
