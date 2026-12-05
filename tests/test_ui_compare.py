"""Present's Compare: the plain design on the left of a slider line, the finished one on the right, in one view."""
import numpy as np
import pytest
import pyvista as pv
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui.compare import CompareHandle, CompareSplit, window_center_shift


def test_the_window_centre_shift():
    assert window_center_shift(0.5) == -1.0 and window_center_shift(0.25) == -3.0 and window_center_shift(1.0) == 0.0


def _scene(parallel):
    pl = pv.Plotter(off_screen=True, window_size=(400, 300))
    pl.set_background("black")
    cube = pv.Cube(center=(0.3, 0, 0))
    pl.add_mesh(cube, color="blue", lighting=False)
    pl.camera_position = [(4, -5, 3), (0, 0, 0), (0, 0, 1)]
    if parallel:
        pl.enable_parallel_projection()
    return pl, cube


def _left_actor(cube):
    actor = pv.Actor(mapper=pv.DataSetMapper(cube))
    actor.prop.color = "red"  # a different colour: the masks compare where something is drawn, not its colour
    actor.prop.lighting = False
    return actor


@pytest.mark.parametrize("parallel", [False, True])
def test_the_left_part_matches_the_full_picture_pixel_for_pixel(parallel):
    pl, cube = _scene(parallel)
    full = pl.screenshot(return_img=True)[..., :3].any(axis=2)
    split = CompareSplit(pl, lambda: [_left_actor(cube)])
    split.start(0.5)
    split.renderer.SetBackground(0, 0, 0)
    pl.render()  # (a screenshot alone gives the last frame)
    img = pl.screenshot(return_img=True)[..., :3]
    left = img[:, :198].any(axis=2)
    assert (left == full[:, :198]).mean() > 0.995
    assert img[:, :198, 0].max() > 200 and img[:, :198, 2].max() < 50  # the left shows the other (red) copy
    assert img[:, 202:, 2].max() > 200  # the right still shows the blue one
    pl.close()


def test_the_split_follows_the_camera_each_frame():
    pl, cube = _scene(False)
    split = CompareSplit(pl, lambda: [_left_actor(cube)])
    split.start(0.55)  # the line crosses the cube
    split.renderer.SetBackground(0, 0, 0)
    pl.camera.azimuth = 40
    pl.render()
    img = pl.screenshot(return_img=True)[..., :3]
    # the red copy on the left and the blue one on the right: this really compares two renderers
    assert img[:, :215, 0].max() > 200 and img[:, 225:, 2].max() > 200
    split.stop()
    pl.render()
    full = pl.screenshot(return_img=True)[..., :3]
    assert full[..., 0].max() < 50  # stopped: no red copy left
    w = int(400 * 0.55) - 2
    assert (img[:, :w].any(axis=2) == full[:, :w].any(axis=2)).mean() > 0.995
    pl.close()


def test_stopping_removes_the_second_renderer():
    pl, cube = _scene(False)
    rw = pl.ren_win
    renderers, layers = rw.GetRenderers().GetNumberOfItems(), rw.GetNumberOfLayers()
    split = CompareSplit(pl, lambda: [_left_actor(cube)])
    split.start(0.5)
    assert split.active and rw.GetRenderers().GetNumberOfItems() == renderers + 1
    split.set_split(2.0)
    assert split.split == 0.95
    split.rebuild()
    assert split.renderer.GetViewProps().GetNumberOfItems() == 1
    split.stop()
    assert not split.active and rw.GetRenderers().GetNumberOfItems() == renderers
    assert rw.GetNumberOfLayers() == layers
    pl.close()


def test_the_handle_drags_the_line_and_stays_inside_the_view(qapp):
    view = QtWidgets.QWidget()
    view.resize(400, 300)
    view.show()
    h = CompareHandle(view)
    got = []
    h.moved.connect(got.append)
    h.set_split(0.5)
    assert h.width() == 28 and h.height() == 300 and h.geometry().center().x() in (199, 200)
    assert h.cursor().shape() == Qt.SplitHCursor
    QTest.mousePress(h, Qt.LeftButton, Qt.NoModifier, h.rect().center())
    QTest.mouseMove(h, QPoint(100 + h.width() // 2, 150))
    QTest.mouseRelease(h, Qt.LeftButton, Qt.NoModifier, QPoint(100 + h.width() // 2, 150))
    assert got and got[-1] == pytest.approx(0.75, abs=0.02)
    QTest.mousePress(h, Qt.LeftButton, Qt.NoModifier, h.rect().center())
    QTest.mouseMove(h, QPoint(5000, 150))
    QTest.mouseRelease(h, Qt.LeftButton, Qt.NoModifier, QPoint(5000, 150))
    assert got[-1] == pytest.approx(0.95)
    view.resize(800, 300)  # the handle stays on the same share of the view
    QtWidgets.QApplication.processEvents()
    assert h.height() == 300 and abs(h.geometry().center().x() - 760) <= 1
    view.close()


@pytest.mark.parametrize("fxaa", [False, True])
def test_the_left_side_smooths_edges_as_the_3d_view_does(fxaa):
    pl, cube = _scene(False)
    pl.renderer.SetUseFXAA(fxaa)
    split = CompareSplit(pl, lambda: [_left_actor(cube)])
    split.start(0.5)
    assert bool(split.renderer.GetUseFXAA()) is fxaa
    split.stop()
    pl.close()
