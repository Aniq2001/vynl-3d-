"""Every new line shows a start pin and a finish pin (ui/line_pins.py): while it is drawn, and after, through undo,
erase and save / open. Chained pieces share the pin where they meet."""
from __future__ import annotations

import numpy as np
import pytest

from postterra_sketchmapper import lines3d, line_erase
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.line_pins import is_drawn, pin_points

PX = 20.0  # 20 px = 1 m on the ground


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    w._in_plan = lambda x, y: False
    w._ground_point = lambda x, y: np.array([x / PX, y / PX, float(w.project.ground_z())])
    w._model_hit = lambda x, y: None  # open ground
    w.set_mode("line")
    yield w
    w._may_close = lambda: True
    w.close()


def _line(win):
    got = lines3d.line_models(win.project)
    assert len(got) == 1
    return got[0]


def _shown_pins(win, m) -> np.ndarray:
    """The pin points the line's own actor draws (its vertex cells)."""
    import pyvista as pv

    actor = win._md_drawn[m.id][1]
    mesh = pv.wrap(actor.GetMapper().GetInput())
    if not mesh.n_verts:
        return np.zeros((0, 3))
    ids = np.asarray(mesh.verts).reshape(-1, 2)[:, 1]
    return np.asarray(mesh.points)[ids]


def _preview_pins(win):
    actor = win.plotter.actors.get("preview_pins")
    if actor is None or not win.plotter.renderer.HasViewProp(actor):
        return None
    return np.asarray(actor.GetMapper().GetInput().GetPoints().GetData())


def _same_xy(P, Q):
    P, Q = np.asarray(P, float)[:, :2], np.asarray(Q, float)[:, :2]
    return len(P) == len(Q) and all(np.min(np.linalg.norm(Q - p, axis=1)) < 1e-3 for p in P)


def test_pin_points_of_a_chain_share_their_corners():
    prj = Project()
    m = lines3d.add_lines(prj, [(np.array([[0, 0, 0], [4, 0, 0], [4, 3, 0]], float), False)])
    assert not is_drawn(m)  # lines from other commands keep no pins
    m.source = lines3d.DRAWN
    assert is_drawn(m)
    assert _same_xy(pin_points(m), [[0, 0], [4, 0], [4, 3]])  # start, the shared corner, finish


def test_start_pin_on_first_click_and_finish_pin_follows_the_mouse(win):
    assert win.click_at(40, 40)
    assert _same_xy(_preview_pins(win), [[2, 2]])  # the start pin
    win._il_move(200, 40)
    assert _same_xy(_preview_pins(win), [[2, 2], [10, 2]])  # and the finish pin under the mouse
    win._il_move(200, 100)
    assert _same_xy(_preview_pins(win), [[2, 2], [10, 5]])


def test_kept_line_shows_both_pins_and_chained_pieces_share_one(win):
    assert win.click_at(40, 40)
    assert win.click_at(200, 40)
    m = _line(win)
    assert m.source == lines3d.DRAWN
    assert _same_xy(_shown_pins(win, m), [[2, 2], [10, 2]])
    assert win.click_at(200, 160)
    m = _line(win)
    assert _same_xy(_shown_pins(win, m), [[2, 2], [10, 2], [10, 8]])  # three pins for two pieces
    actor = win._md_drawn[m.id][1]
    assert actor.GetProperty().GetPointSize() >= 8 and actor.GetProperty().GetRenderPointsAsSpheres()
    win.escape_pressed()  # the line ends: the drawing pins go, the kept ones stay
    assert _preview_pins(win) is None
    win._sketch_after_render()
    assert _same_xy(_shown_pins(win, _line(win)), [[2, 2], [10, 2], [10, 8]])


def test_pins_come_back_with_undo(win):
    for xy in ((40, 40), (200, 40), (200, 160)):
        assert win.click_at(*xy)
    win.escape_pressed()
    win.undo()  # the second piece goes: two pins left
    assert _same_xy(_shown_pins(win, _line(win)), [[2, 2], [10, 2]])
    win.redo()
    assert _same_xy(_shown_pins(win, _line(win)), [[2, 2], [10, 2], [10, 8]])


def test_erasing_a_piece_keeps_the_pins_of_what_is_left(win):
    for xy in ((40, 40), (200, 40), (200, 160)):
        assert win.click_at(*xy)
    win.escape_pressed()
    m = _line(win)
    assert line_erase.erase_piece(win.project, m.id, np.array([10.0, 5.0, m.bounds()[0][2]]))
    win._after_model_change(select=[])
    m = _line(win)
    assert is_drawn(m)
    assert _same_xy(_shown_pins(win, m), [[2, 2], [10, 2]])


def test_pins_survive_save_and_open(win, tmp_path):
    for xy in ((40, 40), (200, 40), (200, 160)):
        assert win.click_at(*xy)
    win.escape_pressed()
    path = tmp_path / "pins.ptsm"
    win.project.save(str(path))
    again = Project.open(str(path))
    m = lines3d.line_models(again)[0]
    assert is_drawn(m)
    assert _same_xy(pin_points(m), [[2, 2], [10, 2], [10, 8]])


def test_old_lines_and_other_commands_lines_have_no_pins(win):
    prj = win.project
    prj.checkpoint()
    m = lines3d.add_lines(prj, [(np.array([[0, 0, 0], [3, 0, 0]], float), False)], name="Cut lines")
    win._after_model_change(select=[])
    assert not len(_shown_pins(win, m))


def test_3d_line_tool_keeps_its_pins_too(win):
    prj = win.project
    pts = [np.array([0.0, 0.0, 1.0]), np.array([3.0, 0.0, 2.0]), np.array([3.0, 4.0, 2.0])]
    win._md_state = {"project": prj, "pts": list(pts), "lock": None}
    win._md_show_line(np.array([5.0, 4.0, 2.0]))
    assert _preview_pins(win) is not None and len(_preview_pins(win)) == 4  # every point and the one under the mouse
    win._md_finish_line()
    assert _preview_pins(win) is None
    m = _line(win)
    assert is_drawn(m)
    win._sketch_after_render()
    assert len(_shown_pins(win, m)) == 3
