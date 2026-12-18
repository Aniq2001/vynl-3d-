"""Live Union / Subtract / Intersect as IngeTrazo's (ui/inge_live.py, live_bool.py)."""
import pytest
from shapely.geometry import box

from postterra_sketchmapper import live_bool as lb
from postterra_sketchmapper.project import _solid_of
from test_live_bool import box_model


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def _house_and_cutter(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = box_model(prj, (1, 1, 1), (2, 2, 4))
    win._after_model_change()
    return b, c


def vol(win, b):
    return _solid_of(win.project.building(b.id)).volume()


def test_two_clicks_make_a_live_hole_and_the_piece_shows_as_a_ghost(win):
    b, c = _house_and_cutter(win)
    win._set_selection({b.id}, set())
    win.start_live("subtract")
    assert win.click_mode == "solid_live_subtract" and win._selection() == ([], [])
    assert win.statusBar().currentMessage() == "Click the solid that cuts, then the one it cuts"
    assert win._last_hint == "Click the live piece (1)."
    assert win.live_pick(("m", c.id)) and win._last_hint.startswith("Click the solid it acts on (2)")
    assert win.live_pick(("b", b.id))
    assert win.statusBar().currentMessage() == "Done. Click the ghost of the piece to move or change it"
    assert win.project.model(c.id) is None and vol(win, b) == pytest.approx(46)
    assert "ig_live_ghosts" in win.plotter.actors and win.click_mode == "solid_live_subtract"
    win.undo()
    assert win.project.model(c.id) is not None and vol(win, b) == pytest.approx(48)


def test_the_pointer_and_label_say_what_a_click_does(win):
    from postterra_sketchmapper.ui import inge_solid

    b, c = _house_and_cutter(win)
    win.start_live("union")
    win._ig_sol_item_at = lambda x, y: ("m", c.id)
    win._ext_tools_move(10, 10)
    assert win._ig_sol_badge == "1" and any(k.startswith("ig_live_label") for k in win.plotter.actors)
    win._ext_tools_move(12, 12)
    assert sum(k.startswith("ig_live_label") for k in win.plotter.actors) == 1  # one label, not one per move
    assert win._tool_cursor().pixmap().cacheKey() == inge_solid.solid_cursor("1", "union").pixmap().cacheKey()


def test_an_opened_piece_moves_the_hole_and_esc_puts_it_back(win, qapp):
    b, c = _house_and_cutter(win)
    win.start_live("subtract")
    win.live_pick(("m", c.id))
    win.live_pick(("b", b.id))
    assert win._ig_live_edit(f"b{b.id}", 0) and win.click_mode == "select"
    mid = win._selection()[1][0]
    m = win.project.model(mid)
    win.project.checkpoint()
    m.matrix = m.matrix.copy()
    m.matrix[2, 3] -= 0.5
    win._after_model_change()
    qapp.processEvents()
    assert vol(win, b) == pytest.approx(48 - 2.5)
    win.escape_pressed()
    assert win.project.model(mid) is None and lb.pieces_shown(win.project)
    assert vol(win, b) == pytest.approx(48 - 2.5)


def test_the_right_click_menu_of_a_live_result(win):
    from PySide6 import QtWidgets

    b, c = _house_and_cutter(win)
    win.start_live("subtract")
    win.live_pick(("m", c.id))
    win.live_pick(("b", b.id))
    win.set_mode("select")
    win._set_selection({b.id}, set())
    menu = QtWidgets.QMenu()
    win._ext_context_items(menu)
    texts = [a.text() for a in menu.actions()]
    assert "Live Pieces" in texts and "Apply Live Boolean" in texts and "Remove Live Boolean" in texts
    next(a for a in menu.actions() if a.text() == "Remove Live Boolean").trigger()
    assert vol(win, b) == pytest.approx(48) and len(win.project.models) == 1 and not lb.records(win.project)


def test_a_click_on_the_ghost_opens_the_piece(win):
    from test_erase_edges import aim, px

    b, c = _house_and_cutter(win)
    win.start_live("subtract")
    win.live_pick(("m", c.id))
    win.live_pick(("b", b.id))
    aim(win, (1.5, -10, 6), (1.5, 1.5, 3))
    at = px(win, (1.5, 1.0, 3.5))  # the part of the piece above the roof
    assert win._ig_live_piece_at(*at) == (f"b{b.id}", 0)
    assert win._ext_tools_click(win.click_mode, *at) and win.click_mode == "select"
    assert lb.open_piece_of(win.project, win._selection()[1][0]) == (f"b{b.id}", 0)
