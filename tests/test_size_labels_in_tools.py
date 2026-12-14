"""The size labels of the selected building ("6.00 m", "height 3.00 m") can be clicked to type a new size in the
Move, Rotate and Scale tools too, not only in Select (owner's feedback of 14 Dec on the Scale grips picture: "make
the user can click this measurement to edit what height and width they want").

Through the 3D view's own mouse handlers (every observer of the press, in order). The view is mapped as in
tests/test_scale_grips_window.py: world (X, Y, Z) at screen (100 X + 30 Y, 100 Z + 30 Y)."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

D = np.array([-0.3, 1.0, -0.3]) / np.linalg.norm([-0.3, 1.0, -0.3])


def _screen(p):
    x, y, z = (float(c) for c in np.asarray(p, float)[:3])
    return 100 * x + 30 * y, 100 * z + 30 * y, y


def _ray(sx, sy):
    return np.array([sx / 100.0, 0.0, sy / 100.0]) - 100 * D, D


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._grip_ray = w._display_ray = _ray
    w._grip_screen = _screen
    w._label_display = lambda p: _screen(p)[:2]
    w._grip_keys = lambda: (False, False)
    w._view_at = lambda x, y: w.main_view
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    b = w.project.add_building(box(0, 0, 6, 4), 3.0)
    w._after_model_change()
    w._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": np.array([3.0, 0.0, 1.5]),
                                 "normal": np.array([0.0, -1.0, 0.0])}  # the building is under every press
    w.bid = b.id
    yield w
    w._may_close = lambda: True
    w.close()


def _click(win, x, y):
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(x), int(y), 0, 0)
    iren.InvokeEvent("LeftButtonPressEvent")
    iren.InvokeEvent("LeftButtonReleaseEvent")
    QtWidgets.QApplication.processEvents()  # a click is handled on the next turn (gui._release_click)


def _label(win, kind):
    win._select_building(win.bid)
    return next(bx for bx in win._size_boxes if bx.kind == kind)


def _on_text(win, bx):
    ax, ay = win._label_display(bx.point)
    return ax + 30, ay + 9  # on the label's text, right of where it hangs


@pytest.mark.parametrize("mode", ["select", "movebld", "rotatebld", "scalebld"])
def test_a_click_on_the_height_label_opens_its_typing_box(win, mode):
    win.set_mode(mode)
    bx = _label(win, "height")
    _click(win, *_on_text(win, bx))
    assert win._size_edit is not None and win._size_edit[1].kind == "height"
    assert win.project.building(win.bid).polygon.bounds == (0, 0, 6, 4)  # nothing moved, turned or scaled
    assert win._drag is None and win._grip is None
    editor = win._size_edit[0]
    editor.setText("4.5")
    editor.returnPressed.emit()
    b = win.project.building(win.bid)
    assert b.roof_z - b.base_z == pytest.approx(4.5)


def test_a_click_on_a_wall_label_types_its_length_in_scale(win):
    win.set_mode("scalebld")
    bx = _label(win, "side")
    _click(win, *_on_text(win, bx))
    assert win._size_edit is not None and win._size_edit[1].kind == "side"


def test_the_grip_under_a_label_still_takes_a_press_right_on_it(win):
    win.set_mode("scalebld")
    bx = _label(win, "height")  # it hangs from a corner's middle, where an edge grip is
    x, y = win._label_display(bx.point)
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(x), int(y), 0, 0)
    iren.InvokeEvent("LeftButtonPressEvent")
    assert win._grip is not None and win._size_edit is None
