"""Selecting the Tape Measure's lines (ui/labelpick.py, ui/guide_look.py). The owner's recording: a click did select a
guide, but it lit up bright under the mouse and turned dull and patchy once picked, so it looked as if nothing was."""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

_KEEP = []


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    import vtk

    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.set_theme("light")
    w.plotter.ren_win.SetSize(800, 600)
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(800, 600)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    _KEEP.append(rw)
    for r in (ren, w.plotter.renderer):  # the same view for picking (off screen the window's has no size) and drawing
        cam = r.GetActiveCamera()
        cam.SetPosition(5.0, -25.0, 4.0)
        cam.SetFocalPoint(5.0, 0.0, 3.0)
        cam.SetViewUp(0, 0, 1)
        r.ResetCameraClippingRange()
    w._renderer_at = lambda x, y: ren
    for x in (2.0, 5.0, 8.0):  # three upright guides, as in the recording
        w.project.add_guide_3d(np.array([x, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    w.render_guides()
    w.set_mode("select")
    yield w
    w._may_close = lambda: True
    w.close()


def _on(win, i, z=3.0):
    from postterra_sketchmapper.gui import _world_to_display

    return _world_to_display(win.plotter, ((2.0, 5.0, 8.0)[i], 0.0, z), win._renderer_at(0, 0))


def _xs(win, name) -> set:
    """Where the upright lines of actor *name* stand."""
    actor = win.plotter.actors.get(name)
    if actor is None:
        return set()
    return set(np.round(np.asarray(pv.wrap(actor.GetMapper().GetInput()).points, float)[:, 0], 2).tolist())


def _rgb(win, name):
    return np.array(win.plotter.actors[name].GetProperty().GetColor())


def test_a_click_makes_the_guide_stand_out_more_than_the_mouse_on_it_did(win):
    assert win._hover_label_update(*_on(win, 1))
    hover = win.plotter.actors["label_hover_line"].GetProperty().GetLineWidth()
    assert win.click_at(*_on(win, 1))
    assert win.selected_label_now() == ("guide", 1)
    picked = win.plotter.actors["label_selection"]
    assert picked.GetProperty().GetLineWidth() > hover
    r, g, b = _rgb(win, "label_selection")
    assert b > 0.9 and r < 0.2  # a bright blue, far from the guides' black
    assert _xs(win, "label_selection") == {5.0}
    assert _xs(win, "guides") == {2.0, 8.0}  # its black dashes are not drawn too, so none show through


def test_the_mouse_on_a_picked_guide_leaves_it_looking_picked(win):
    assert win.click_at(*_on(win, 1))
    assert win._hover_label_update(*_on(win, 1, 2.0))  # still something to click: the hand stays
    assert "label_hover_line" not in win.plotter.actors and _xs(win, "label_selection") == {5.0}
    assert win._hover_label_update(*_on(win, 0))  # another one lights up
    assert _xs(win, "label_hover_line") == {2.0} and _xs(win, "guides") == {8.0}
    assert not win._hover_label_update(5, 5)
    assert _xs(win, "guides") == {2.0, 8.0} and _xs(win, "label_selection") == {5.0}


def test_a_click_beside_it_lets_it_go_and_it_is_black_again(win):
    assert win.click_at(*_on(win, 1))
    win.select_label_at(5, 5)
    assert win.selected_label_now() is None and "label_selection" not in win.plotter.actors
    assert _xs(win, "guides") == {2.0, 5.0, 8.0}


def test_ctrl_click_adds_guides_and_takes_them_out(win):
    assert win.click_at(*_on(win, 0))
    assert win.select_label_at(*_on(win, 2), toggle=True)
    assert win.selected_guides_now() == ([0, 2], [])
    assert _xs(win, "label_selection") == {2.0, 8.0} and _xs(win, "guides") == {5.0}
    assert win.select_label_at(*_on(win, 0), toggle=True)
    assert win.selected_guides_now() == ([2], [])
    assert win.select_label_at(*_on(win, 1), toggle=True)
    assert win.delete_selected_label() and len(win.guides) == 1  # both go, in one step
    win.undo()
    assert len(win.guides) == 3


def test_ctrl_click_takes_a_measurement_and_a_guide_together(win):
    win._add_measurement(np.array([3.0, 0.0, 5.0]), np.array([4.0, 0.0, 5.0]))
    assert win.select_label("measure", 0)
    assert win.select_label_at(*_on(win, 1), toggle=True)
    assert win.selected_measurements_now() == [0] and win.selected_guides_now() == ([1], [])


def test_the_view_says_what_is_selected(win):
    win._hint("model")  # what Select says with a building there
    assert "guide" in win._chip_text  # ... names it as something to click
    hint = win._chip_text
    win.click_at(*_on(win, 1))
    assert win._chip_text.startswith("Guide selected") and "Delete" in win._chip_text
    win.select_label_at(*_on(win, 2), toggle=True)
    assert win._chip_text.startswith("2 guides selected")
    win.select_label_at(5, 5)
    assert win._chip_text == hint


def test_a_guide_on_an_exploded_building_is_picked_before_its_face(win):
    win._fs_apart = lambda x, y: True  # one click takes a face or an edge there
    assert win._fs_free(5, 5) and not win._fs_free(*_on(win, 1))
    assert win.click_at(*_on(win, 1))
    assert win.selected_label_now() == ("guide", 1)


def test_a_picked_measurement_keeps_its_look_under_the_mouse_too(win):
    win._add_measurement(np.array([3.0, 0.0, 5.0]), np.array([4.0, 0.0, 5.0]))
    assert win.select_label("measure", 0)
    from postterra_sketchmapper.gui import _world_to_display

    x, y = _world_to_display(win.plotter, (3.2, 0.0, 5.0), win._renderer_at(0, 0))
    assert win._hover_label_update(x, y)
    assert "label_hover_line" not in win.plotter.actors and "label_selection_line" in win.plotter.actors
