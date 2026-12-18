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
    marks = win.plotter.actors.get("ig_er_marks")
    assert marks is not None and np.allclose(marks.GetProperty().GetColor(), (0.90, 0.20, 0.15), atol=0.01)
    assert marks.GetBounds()[0] < 0.1  # the model's box is red too, with the guide
    assert len(prj.models) == 1 and len(prj.guides) == 1 and len(prj._undo) == n  # nothing gone yet
    assert "Let go" in win.statusBar().currentMessage()
    win._end_drag()
    assert not prj.models and not prj.guides and len(prj._undo) == n + 1
    assert "ig_er_marks" not in win.plotter.actors
    win.undo()
    assert len(prj.models) == 1 and len(prj.guides) == 1


def test_a_sweep_over_a_building_line_marks_it_then_takes_only_that_line(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.set_mode("eraser")
    x, y = px(win, (0, 0, 2))
    assert win._begin_eraser_drag(x - 12, y)
    win._drag_update(x + 2, y)
    assert "ig_er_marks" in win.plotter.actors and not gone_lines(prj, b.id)
    win._end_drag()
    assert prj.building(b.id) is not None and len(gone_lines(prj, b.id)) == 1


def test_the_edge_under_the_mouse_lights_blue(win):
    prj = win.project
    prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.set_mode("eraser")
    x, y = px(win, (0, 0, 2))
    win._hover_label_update(x + 2, y - 2)
    assert "ig_er_hover" in win.plotter.actors
    win._hover_label_update(*px(win, (5, 0, 2)))  # the middle of a face: nothing to take
    assert "ig_er_hover" not in win.plotter.actors
    win._hover_label_update(x + 2, y - 2)
    win.set_mode("select")
    assert "ig_er_hover" not in win.plotter.actors
