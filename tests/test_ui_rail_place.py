"""The tool bar in the real window: dragged or sent to any edge (lying in a row on the top or bottom, on its own row
under the top bar), kept for the next start, mirrored with the layout; and the "Find a tool" box on the top bar."""
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import store


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    yield w
    w._may_close = lambda: True
    w.close()
    w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def _settle():
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


def _all_actions(menu):
    for act in menu.actions():
        if act.menu() is not None:
            yield from _all_actions(act.menu())
        else:
            yield act


# --------------------------------------------------------------------------- moving the tool bar

def test_the_tool_bar_can_be_dragged_and_floated(win):
    assert win.rail_bar.isMovable() and win.rail_bar.isFloatable()
    assert win.rail_bar.allowedAreas() == Qt.AllToolBarAreas


def test_place_rail_top_lies_down_on_its_own_row(win):
    win.show()
    _settle()
    win.place_rail("top")
    _settle()
    assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea and win.toolBarBreak(win.rail_bar)
    assert win.rail.orientation() == Qt.Horizontal and store.rail_place() == "top"
    assert win.rail_bar.geometry().top() >= win.top_bar_holder.geometry().bottom()


def test_a_bar_dropped_beside_the_top_bar_gets_its_own_row(win):
    win.show()
    _settle()
    win.addToolBar(Qt.TopToolBarArea, win.rail_bar)  # what a drop beside the top bar does
    win._rail_moved()
    _settle()
    assert win.toolBarBreak(win.rail_bar) and store.rail_place() == "top"
    assert win.rail_bar.geometry().top() >= win.top_bar_holder.geometry().bottom()


def test_the_place_is_kept_for_the_next_start(win, qapp):
    win.place_rail("bottom")
    from postterra_sketchmapper import gui

    w2 = gui.MainWindow()
    try:
        assert w2.toolBarArea(w2.rail_bar) == Qt.BottomToolBarArea
        assert w2.rail.orientation() == Qt.Horizontal
    finally:
        w2._may_close = lambda: True
        w2.close()
        w2.deleteLater()


def test_mirror_moves_a_side_bar_but_not_a_top_one(win):
    win.place_rail("left")
    win.apply_ui_layout({"mirror": True})
    assert win.toolBarArea(win.rail_bar) == Qt.RightToolBarArea and store.rail_place() == "right"
    win.place_rail("top")
    win.apply_ui_layout({"mirror": False})
    assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea and store.rail_place() == "top"


def test_the_view_menu_and_right_click_move_the_bar(win):
    act = next(a for a in _all_actions(win.main_menu) if a.text() == "Tool bar on the top")
    act.trigger()
    assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea
    win.rail_bar.placeWanted.emit("right")
    assert win.toolBarArea(win.rail_bar) == Qt.RightToolBarArea
    assert win.rail.orientation() == Qt.Vertical


def test_a_1366_window_shows_every_tool_on_top(win):
    win.resize(1366, 740)
    win.show()
    win.place_rail("top")
    _settle()
    right = win.rail.mapTo(win, QtCore.QPoint(win.rail.width(), 0)).x()
    assert right <= win.width() and all(b.isVisible() for b in win.rail.buttons())
    assert win.top_bar.height() == 54


def test_present_and_back_keeps_the_bar_on_top(win):
    win.show()
    win.place_rail("top")
    _settle()
    win.enter_present()
    assert not win.rail_bar.isVisible()
    win.leave_present()
    _settle()
    assert win.rail_bar.isVisible()
    assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea and win.rail.orientation() == Qt.Horizontal
