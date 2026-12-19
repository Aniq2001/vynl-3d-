"""The Eraser as IngeTrazo's (ui/inge_eraser.py): a sweep marks red, letting go erases in one step, Esc keeps all."""
import numpy as np
import pytest
from shapely.geometry import box

from test_erase_edges import aim, box_model, gone_lines, px


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_a_sweep_marks_red_and_erases_on_release_in_one_step(win):
    prj = win.project
    box_model(prj)
    prj.add_guide((6.0, 0.0), (0.0, 1.0), 0.0)
    win._after_model_change()
    win.render_guides()
    aim(win, (6, -30, 6), (6, 0, 2))
    win.set_mode("eraser")
    n = len(prj._undo)
    a, c = px(win, (2, 0, 0.2)), px(win, (9, 0, 0.2))
    assert win._begin_eraser_drag(*a)
    win._drag_update(*c)
    marks = win._drag["ig_marks"]  # marked (no lines drawn: the owner, 18 December)
    assert "ig_er_marks" not in win.plotter.actors
    assert len(marks) >= 2  # the model's box and the guide
    assert len(prj.models) == 1 and len(prj.guides) == 1 and len(prj._undo) == n  # nothing gone yet
    assert "Let go" in win.statusBar().currentMessage()
    win._end_drag()
    assert not prj.models and not prj.guides and len(prj._undo) == n + 1
    assert "ig_er_marks" not in win.plotter.actors
    win.undo()
    assert len(prj.models) == 1 and len(prj.guides) == 1


def test_a_sweep_over_a_building_line_marks_it_then_takes_it_with_its_faces(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.set_mode("eraser")
    x, y = px(win, (0, 0, 2))
    assert win._begin_eraser_drag(x - 12, y)
    win._drag_update(x + 2, y)
    k = len(prj.view_solid(b.id).faces)
    assert win._drag["ig_marks"] and not prj.building(b.id).exploded
    win._end_drag()
    assert prj.building(b.id).exploded and len(prj.view_solid(b.id).faces) == k - 2


def test_the_eraser_draws_no_highlight_lines(win):
    """The owner, 18 December: the Eraser's lines were way too big, so it draws none (no blue edge under the
    mouse, no red sweep marks); what is swept still goes on release."""
    prj = win.project
    prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.set_mode("eraser")
    x, y = px(win, (0, 0, 2))
    win._hover_label_update(x + 2, y - 2)
    assert "ig_er_hover" not in win.plotter.actors
    win._ig_er_show({"ig_marks": {("edge", 1): [np.array([[0.0, 0, 0], [1.0, 0, 0]])]}})
    assert "ig_er_marks" not in win.plotter.actors
    assert "Let go to erase" in win.statusBar().currentMessage()

