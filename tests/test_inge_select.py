"""Select as IngeTrazo's (ui/inge_select.py, ui/sketchup_extras.py)."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_backspace_in_select_deletes_the_selection_only(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 4, 4), 3.0)
    win._after_model_change()
    win.set_mode("select")
    press = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Backspace, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(win.plotter.interactor, press)
    assert prj.building(b.id) is not None  # nothing selected: nothing goes
    win._select_building(b.id)
    QtWidgets.QApplication.sendEvent(win.plotter.interactor, press)
    assert prj.building(b.id) is None


def test_an_empty_click_in_an_open_group_first_clears_the_selection(win):
    prj = win.project
    a = prj.add_building(box(0, 0, 4, 4), 3.0)
    c = prj.add_building(box(6, 0, 10, 4), 3.0)
    g = prj.make_group([a.id, c.id], [])
    win._after_model_change()
    win.set_mode("select")
    win.open_group(g.id)
    assert win.edit_path
    win._select_building(a.id)
    assert win._group_click(None, False, 10, 10) is True
    assert win.edit_path and not win._has_selection()  # still inside
    win._last_click = None
    assert win._group_click(None, False, 300, 300) is True
    assert not win.edit_path  # the next one leaves the group


def test_lasso_and_box_inks():
    from postterra_sketchmapper.ui import sketchup_extras as se

    assert se.WINDOW_INK == (51, 102, 199) and se.CROSS_INK == (40, 158, 92)
