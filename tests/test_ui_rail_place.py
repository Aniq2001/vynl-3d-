"""The tool bar in the real window: dragged or sent to any edge (lying in a row on the top or bottom, on its own row
under the top bar), kept for the next start, mirrored with the layout; and the "Find a tool" box on the top bar."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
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
    w.close()  # closed, not deleted, like the other window tests: queued calls of a deleted window would fault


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


# --------------------------------------------------------------------------- the "Find a tool" box

def test_find_box_sits_just_left_of_the_left_panel_button(win):
    lay = win.top_bar.layout()
    assert lay.indexOf(win.top_bar.find_box) + 1 == lay.indexOf(win.top_bar.panel_btns[0])


def test_ctrl_k_goes_to_the_find_box(win, qapp):
    win.show()
    win.activateWindow()
    _settle()
    act = next(a for a in _all_actions(win.main_menu) if "Ctrl+K" in [s.toString() for s in a.shortcuts()])
    act.trigger()
    _settle()
    assert qapp.focusWidget() is win.top_bar.find_box


def test_the_find_box_runs_a_rail_tool(win):
    win.show()
    win.activateWindow()
    _settle()
    win.focus_find_box()
    box = win.top_bar.find_box
    QTest.keyClicks(box, "push")
    QTest.keyClick(box, Qt.Key_Return)
    assert win.click_mode == "pushpull" and box.text() == ""


def test_the_find_box_knows_camera_tools_panels_and_commands(win):
    names = {(e.name, e.where) for e in win.top_bar.find_box.entries()}
    assert ("Orbit", "View › Camera") in names
    assert any(where == "Panel" for _, where in names) and ("Shapes", "Tool") in names
    assert any(n.startswith("Import 3D model") for n, _ in names)
    assert ("Tool bar on the top", "View › Tool bar") in names


def test_typing_in_the_find_box_never_fires_tool_keys(win, qapp):
    win.show()
    win.activateWindow()
    win.focus_find_box()
    _settle()
    before = win.click_mode
    QTest.keyClicks(qapp.focusWidget(), "rl ")
    assert win.click_mode == before and win.top_bar.find_box.text() == "rl "


def test_present_hides_the_find_box(win):
    win.show()
    _settle()
    assert win.top_bar.find_box.isVisible()
    win.enter_present()
    assert not win.top_bar.find_box.isVisible()
    win.leave_present()
    _settle()
    assert win.top_bar.find_box.isVisible()


def test_a_bar_on_the_trays_side_gets_a_column_of_its_own(win):
    """The panel icons stand on the right: a tool bar sent there stands beside them, full height, in one column,
    not squeezed under them (and the same on the left when mirrored)."""
    win.show()
    _settle()
    win.place_rail("right")
    _settle()
    rail_g, tray_g = win.rail_bar.geometry(), win.tray_bar.geometry()
    assert rail_g.right() < tray_g.left() or tray_g.right() < rail_g.left()
    assert win.rail.lanes() == 1
    win.apply_ui_layout({"mirror": True})
    win.place_rail("left")
    _settle()
    assert win.toolBarArea(win.tray_bar) == Qt.LeftToolBarArea
    rail_g, tray_g = win.rail_bar.geometry(), win.tray_bar.geometry()
    assert rail_g.right() < tray_g.left() or tray_g.right() < rail_g.left()
    assert win.rail.lanes() == 1


def test_a_bar_dropped_into_the_trays_column_gets_its_own(win):
    win.show()
    _settle()
    win.addToolBar(Qt.RightToolBarArea, win.rail_bar)  # what a drop under the panel icons does
    win._rail_moved()
    _settle()
    rail_g, tray_g = win.rail_bar.geometry(), win.tray_bar.geometry()
    assert rail_g.right() < tray_g.left() or tray_g.right() < rail_g.left()
    assert store.rail_place() == "right" and win.rail.lanes() == 1


# --------------------------------------------------------------------------- moving the panel icons

def _row(bar):
    g = bar.geometry()
    return g.top(), g.bottom()


def test_the_panel_icons_can_be_dragged_and_floated(win):
    assert win.tray_bar.isMovable() and win.tray_bar.isFloatable()
    assert win.tray_bar.allowedAreas() == Qt.AllToolBarAreas


def test_panel_icons_on_top_lie_down_right_after_the_tools(win):
    """Where the user pointed: the tool bar and the panel icons share the row under the top bar, the panel icons
    straight after the tools (the tool bar no longer stretches across, so its Sun sits just after the tools)."""
    win.show()
    _settle()
    win.place_rail("top")
    win.place_tray("top")
    _settle()
    rail, tray = win.rail_bar.geometry(), win.tray_bar.geometry()
    assert win.toolBarArea(win.tray_bar) == Qt.TopToolBarArea and store.bar_place("tray") == "top"
    assert win.tray_rail.orientation() == Qt.Horizontal
    assert _row(win.rail_bar) == _row(win.tray_bar)  # one row
    assert rail.top() >= win.top_bar_holder.geometry().bottom()  # under the top bar
    sun = win.rail.buttons()[-1]
    sun_right = sun.mapTo(win, QtCore.QPoint(sun.width(), 0)).x()
    first = win.tray_rail.buttons()[0]
    first_left = first.mapTo(win, QtCore.QPoint(0, 0)).x()
    assert 0 <= first_left - sun_right < 60


def test_panel_icons_on_top_alone_get_their_own_row(win):
    win.show()
    _settle()
    win.place_tray("top")
    _settle()
    assert win.toolBarArea(win.rail_bar) == Qt.LeftToolBarArea
    assert win.tray_bar.geometry().top() >= win.top_bar_holder.geometry().bottom()
    assert win.tray_rail.orientation() == Qt.Horizontal
    win.place_rail("top")  # the tool bar joins their row
    _settle()
    assert _row(win.rail_bar) == _row(win.tray_bar)
    assert win.rail_bar.geometry().right() < win.tray_bar.geometry().left()  # tools first, then the panel icons


def test_panel_icons_and_tool_bar_on_one_side_stand_in_two_columns(win):
    win.show()
    _settle()
    win.place_tray("left")
    _settle()
    rail, tray = win.rail_bar.geometry(), win.tray_bar.geometry()
    assert win.toolBarArea(win.tray_bar) == Qt.LeftToolBarArea and win.tray_rail.orientation() == Qt.Vertical
    assert rail.right() < tray.left() or tray.right() < rail.left()
    assert win.rail.lanes() == 1


def test_the_panel_icons_come_back_where_they_were_left(win):
    win.place_tray("bottom")
    from postterra_sketchmapper import gui

    w2 = gui.MainWindow()
    try:
        assert w2.toolBarArea(w2.tray_bar) == Qt.BottomToolBarArea
        assert w2.tray_rail.orientation() == Qt.Horizontal
    finally:
        w2._may_close = lambda: True
        w2.close()


def test_the_view_menu_and_right_click_move_the_panel_icons(win):
    act = next(a for a in _all_actions(win.main_menu) if a.text() == "Panel icons on the top")
    act.trigger()
    assert win.toolBarArea(win.tray_bar) == Qt.TopToolBarArea
    win.tray_bar.placeWanted.emit("right")
    assert win.toolBarArea(win.tray_bar) == Qt.RightToolBarArea and win.tray_rail.orientation() == Qt.Vertical
    assert any(a.text() == "Top" for a in win.tray_bar.place_menu().actions())


def test_mirror_flips_side_panel_icons_but_leaves_top_ones(win):
    win.place_tray("top")
    win.apply_ui_layout({"mirror": True})
    assert win.toolBarArea(win.tray_bar) == Qt.TopToolBarArea and store.bar_place("tray") == "top"
    win.apply_ui_layout({"mirror": False})
    win.place_tray("right")
    win.apply_ui_layout({"mirror": True})
    assert win.toolBarArea(win.tray_bar) == Qt.LeftToolBarArea


def test_panel_icons_dropped_on_top_lie_down_in_the_tools_row(win):
    win.show()
    _settle()
    win.place_rail("top")
    _settle()
    win.addToolBar(Qt.TopToolBarArea, win.tray_bar)  # what a drop on the top edge does
    win._tray_moved()
    _settle()
    assert _row(win.rail_bar) == _row(win.tray_bar) and store.bar_place("tray") == "top"
    assert win.tray_rail.orientation() == Qt.Horizontal


def test_the_panel_icons_grip_follows_the_theme(win):
    from postterra_sketchmapper.ui import appearance as ap

    win.apply_ui_theme(ap.preset("dark"))
    assert win.tray_bar._grip == win.rail_bar._grip and win.tray_bar._grip != QtGui.QColor("#8a8a8a")
