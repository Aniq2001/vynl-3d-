"""The compact window (2026-12-11, for a big 3D view): the 3D | Plan + 3D | 3 views tabs and Scenes in the top bar,
Fit, Show and the view pickers at the end of the tool row, and the command line in the status row (its history opens
on request), so nothing stands between the tool row and the 3D view and the bottom is one row."""
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest


def _settle():
    for _ in range(6):
        QtWidgets.QApplication.processEvents()


def _rect(w, win):
    return QtCore.QRect(w.mapTo(win, QtCore.QPoint(0, 0)), w.size())


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    w.show()
    _settle()
    yield w
    w._may_close = lambda: True
    w.close()  # closed, not deleted (queued calls of a deleted window would fault the next test)


def _on_top(win):
    win.place_rail("top", keep=False)
    win.place_tray("top", keep=False)
    _settle()


def test_the_view_tabs_and_scenes_sit_in_the_top_bar_before_find(win):
    win.resize(2200, 900)
    _settle()
    tabs, find, top = win.view_bar_widget, win.top_bar.find_box, win.top_bar
    assert top.isAncestorOf(tabs) and tabs.isVisible()
    assert top.isAncestorOf(win.scenes_bar) and win.scenes_bar.isVisible()
    assert top.app_name.isVisible() and top.file_label.isVisible(), "a wide window has room for the names"
    assert _rect(tabs, win).right() < _rect(find, win).left()
    assert _rect(tabs, win).left() > _rect(top.file_label, win).right()


@pytest.mark.parametrize("width", [1700, 1400, 1100])
def test_a_narrow_window_drops_names_but_never_overlaps(win, width):
    win.resize(width, 900)
    _settle()
    top = win.top_bar
    parts = [w for w in (top.menu_btn, top.logo, top.app_name, top.file_label, win.view_bar_widget.switch,
                         win.scenes_bar, top.find_box, *top.panel_btns, top.undo_btn, top.redo_btn, top.mode_seg,
                         top.theme_btn, top.export_btn) if w.isVisibleTo(win)]
    rects = [_rect(w, win) for w in parts]
    bar = _rect(top, win)
    assert all(bar.contains(r) for r in rects), "something is pushed off the top bar"
    assert all(a.right() < b.left() for a, b in zip(rects, rects[1:])), "two pieces of the top bar overlap"
    assert top.export_btn in parts and win.view_bar_widget.switch in parts
    order = [top.file_label, top.app_name, win.scenes_bar]  # dropped in this order
    shown = [w.isVisibleTo(win) for w in order]
    assert shown == sorted(shown), f"{shown}: the file name goes first, then the app's name, then Scenes"


def test_fit_show_and_the_view_picker_end_the_tool_row(win):
    _on_top(win)
    tools = win.view_tools_bar
    assert win.toolBarArea(tools) == Qt.TopToolBarArea and tools.isVisible()
    rail, tray = _rect(win.rail_bar, win), _rect(win.tray_bar, win)
    fit, show = _rect(win.view_bar_widget.fit_btn, win), _rect(win.view_bar_widget.show_btn, win)
    picker = _pickers(win)
    assert len(picker) == 1 and picker[0].isVisible()
    assert abs(_rect(tools, win).top() - rail.top()) <= 2, "the view tools should share the tool row"
    assert _rect(picker[0], win).left() > tray.right() and fit.left() > _rect(picker[0], win).right()
    assert show.left() > fit.right() and show.right() > win.width() - 40, "Show should end the row on the right"


def test_nothing_stands_between_the_tool_row_and_the_3d_view(win):
    _on_top(win)
    view = _rect(win.plotter.interactor, win)
    assert win._central_layout.itemAt(0).widget() is win.plotter.interactor
    assert 0 <= view.top() - _rect(win.rail_bar, win).bottom() <= 3


def test_with_the_bars_on_the_sides_the_view_tools_have_a_row_under_the_top_bar(win):
    win.place_rail("left", keep=False)
    win.place_tray("right", keep=False)
    _settle()
    tools = _rect(win.view_tools_bar, win)
    top = _rect(win.top_bar_holder, win)
    assert win.view_tools_bar.isVisible() and tools.top() >= top.bottom() and tools.height() <= 44
    assert win.view_bar_widget.show_btn.isVisible()


def _pickers(win):
    return [b for b in win.view_bar.findChildren(QtWidgets.QToolButton) if b.isVisibleTo(win)]


def test_each_view_has_one_small_picker_with_its_choices(win):
    _on_top(win)
    win.resize(1800, 900)
    win.choose_layout(1)
    _settle()
    (one,) = _pickers(win)
    texts = [a.text() for a in one.menu().actions() if a.text()]
    assert one.text().startswith("3D") and "Plan (top)" in texts and not any("Move" in t for t in texts)
    win.choose_layout(3)
    _settle()
    three = _pickers(win)
    assert len(three) == 3 and all(b.width() <= 140 for b in three), [b.width() for b in three]
    first = {a.text(): a for a in three[0].menu().actions() if a.text()}
    assert not first["◀ Move left"].isEnabled() and first["Move right ▶"].isEnabled() and "Fit this view" in first
    tray = win.tray_bar
    assert tray.width() >= tray.sizeHint().width(), "the panel icons were squeezed into a » menu"
    assert abs(_rect(win.view_tools_bar, win).top() - _rect(win.rail_bar, win).top()) <= 2
    first["Front"].trigger()
    _settle()
    assert win.order[0].kind == "Front" and _pickers(win)[0].text().startswith("Front")
    win.choose_layout(1)


def test_a_full_tool_row_gives_fit_and_show_a_row_of_their_own(win):
    _on_top(win)
    need = win.rail_bar.sizeHint().width() + win.tray_bar.sizeHint().width()
    win.resize(need + 60, 900)  # the tools and panel icons fit, Fit and Show do not
    _settle()
    rail, tools = _rect(win.rail_bar, win), _rect(win.view_tools_bar, win)
    assert win.rail_bar.width() >= win.rail_bar.sizeHint().width() - 1
    assert win.tray_bar.width() >= win.tray_bar.sizeHint().width() - 1
    assert tools.top() >= rail.bottom() and win.view_bar_widget.show_btn.isVisible()
    win.resize(need + 900, 900)  # room again: back in the tool row
    _settle()
    assert abs(_rect(win.view_tools_bar, win).top() - _rect(win.rail_bar, win).top()) <= 2


def test_the_3d_view_has_the_same_edge_on_the_left_and_the_right(win):
    _on_top(win)  # nothing on the sides: the view itself meets both edges
    view = _rect(win.plotter.interactor, win)
    assert view.left() == win.width() - 1 - view.right() > 0, (view.left(), win.width() - 1 - view.right())
    win.place_rail("left", keep=False)  # the default: tools on the left, panel icons on the right
    win.place_tray("right", keep=False)
    _settle()
    rail, tray = _rect(win.rail, win), _rect(win.tray_rail, win)
    assert abs(rail.left() - (win.width() - 1 - tray.right())) <= 1, (rail.left(), win.width() - 1 - tray.right())


def test_the_start_hint_stays_out_of_the_status_message(win):
    assert "HELP" not in win.status_message.text_shown()


def test_the_bottom_row_splits_between_typing_and_messages(win):
    win.resize(2000, 900)
    _settle()
    cmd, msg = _rect(win.cmd_bar, win), _rect(win.status_message, win)
    assert win.cmd_bar.edit.width() >= 260, "room to type"  # off screen the letters are ~1.5x wider than on Windows
    assert msg.width() >= 0.4 * (cmd.width() + msg.width()), "room for messages and the pet"


def test_the_command_line_is_one_row_in_the_status_row(win):
    bar, cmd = win.statusBar(), win.cmd_bar
    assert bar.isAncestorOf(cmd) and cmd.isVisible()
    assert not cmd.history.isVisibleTo(win)
    assert bar.height() <= 40
    meter, msg = _rect(win.memory_meter, win), _rect(win.status_message, win)
    assert meter.right() < _rect(cmd, win).left() and _rect(cmd, win).right() < msg.left()


def test_the_history_opens_on_click_and_for_help(win):
    cmd, bar = win.cmd_bar, win.statusBar()
    row = bar.height()
    cmd.history_btn.click()
    _settle()
    assert cmd.history.isVisibleTo(win)
    hist, edit = _rect(cmd.history, win), _rect(cmd.edit, win)
    assert edit.height() >= 20 and hist.bottom() < edit.top(), "the messages sit above the typing box, not over it"
    assert bar.height() >= row + hist.height() - 4, "the row grows to hold the messages"
    cmd.history_btn.click()
    _settle()
    assert not cmd.history.isVisibleTo(win) and bar.height() <= row + 2
    QTest.keyClicks(cmd.edit, "help")
    QTest.keyClick(cmd.edit, Qt.Key_Return)
    _settle()
    assert cmd.history.isVisibleTo(win) and "MIRROR (mi)" in cmd.history.toPlainText()
    QTest.keyClick(cmd.edit, Qt.Key_Escape)


def test_a_command_answer_shows_in_the_status_row(win):
    win.cmd_bar.log("Distance = 5.000 m")
    _settle()
    assert win.status_message.text_shown() == "Distance = 5.000 m"


def test_the_3d_view_gets_all_the_height_but_three_rows(win):
    _on_top(win)
    view, status = _rect(win.plotter.interactor, win), _rect(win.statusBar(), win)
    assert 0 <= status.top() - view.bottom() <= 3, "nothing between the 3D view and the status row"
    rows = win.top_bar.height() + _rect(win.rail_bar, win).height() + status.height()
    assert win.height() - view.height() <= rows + 4, "only the top bar, the tool row and the status row"


def test_present_hides_the_moved_bars_and_brings_them_back(win):
    _on_top(win)
    moved = (win.view_tools_bar, win.view_bar_widget, win.cmd_bar)
    win.enter_present()
    _settle()
    assert not any(w.isVisible() for w in moved)
    win.leave_present()
    _settle()
    assert all(w.isVisible() for w in moved)


def test_festive_hanging_items_keep_off_every_control_of_the_top_rows(win):
    from postterra_sketchmapper.ui import appearance as ap, festive, theme
    from postterra_sketchmapper.ui.festive_stage import control_rects

    _on_top(win)
    try:
        theme.set_active(ap.preset("cny"))
        festive.retheme(win)
        _settle()
        stage = win._festive_stage
        host = stage.parentWidget()
        rows = (win.top_bar, win.rail_bar, win.tray_bar, win.view_tools_bar)
        controls = control_rects(rows, host)
        over = [(k, c) for k, r in stage.items() for c in controls if r.translated(stage.pos()).intersects(c)]
        assert over == []
        assert stage.band().bottom() < _rect(win.plotter.interactor, win).top()
    finally:
        theme.set_active(ap.preset("light"))
        festive.retheme(win)
