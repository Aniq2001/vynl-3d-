"""Bug feedback 3: "Measurement label cannot be selected or erased".

The Measure tool's yellow labels (and the Dimension tool's and text labels) are picked by the Select tool (Entity Info
shows the one picked), Delete or the Eraser removes one, and Ctrl+Z brings it back (ui/labelpick.py)."""
import numpy as np
import pytest

_KEEP = []  # the off-screen render windows of the renderers below live as long as the tests


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _renderer(position, focal=(0.0, 0.0, 0.0), size=(800, 600)):
    """A renderer of its own to judge screen positions in (as tests/test_extension_tools.py does)."""
    import vtk

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*size)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    _KEEP.append(rw)
    return ren


def _measured(win, a=(0.0, 0.0, 0.0), b=(3.0, 4.0, 0.0)):
    """A measurement made with the Measure tool, seen from the front: the display point of its label."""
    from postterra_sketchmapper.gui import _world_to_display

    win.set_mode("tape")
    assert win._tape_at(a) and win._tape_at(b)
    ren = _renderer((1.5, -30.0, 20.0), focal=(1.5, 2.0, 0.0))
    win._renderer_at = lambda x, y: ren
    mid = (np.asarray(a, float) + np.asarray(b, float)) / 2
    return _world_to_display(win.plotter, mid, ren)


def _entity_texts(win) -> list:
    """The texts in Entity Info, filled in for the current selection."""
    from PySide6 import QtWidgets

    win._fill_entity()
    texts = []

    def walk(lay):
        for i in range(lay.count()):
            it = lay.itemAt(i)
            w = it.widget()
            if isinstance(w, (QtWidgets.QLabel, QtWidgets.QPushButton)):
                texts.append(w.text())
            elif it.layout() is not None:
                walk(it.layout())
    walk(win.ei_box)
    return texts


def _label_actors(win) -> list:
    return sorted(k for k in win.plotter.actors if k.startswith("measure_label"))


# ------------------------------------------------------------------------------------------------------- the bug
def test_select_click_on_a_measurement_label_selects_it_and_entity_info_shows_it(win):
    x, y = _measured(win)
    win.set_mode("select")
    assert win.click_at(x + 14, y + 6)  # on the label: it reads right and up from its point
    assert win.selected_label_now() == ("measure", 0)
    texts = _entity_texts(win)
    assert "Measurement" in texts and "5.000 m" in texts and "Delete" in texts
    assert "label_selection-labels" in win.plotter.actors  # drawn in the selection colour


def test_a_click_beside_the_label_does_not_pick_it_and_clears_the_pick(win):
    x, y = _measured(win)
    win.set_mode("select")
    assert win.click_at(x + 14, y + 6)
    win.click_at(x - 60, y + 40)  # empty ground, well away from the label and its line
    assert win.selected_label_now() is None
    assert "label_selection-labels" not in win.plotter.actors
    assert "No selection" in _entity_texts(win)


def test_delete_key_removes_the_picked_measurement_and_undo_brings_it_back(win):
    x, y = _measured(win)
    win.set_mode("select")
    assert not win.delete_act.isEnabled()
    assert win.click_at(x + 14, y + 6)
    assert win.delete_act.isEnabled()  # it was greyed out with only a label picked
    win.delete_act.trigger()
    assert win.project.measurements == [] and win.measurements == []
    assert _label_actors(win) == [] and "measure_0" not in win.plotter.actors
    win.undo()
    assert len(win.measurements) == 1 and win.measurements[0][2] == pytest.approx(5.0)
    assert _label_actors(win) == ["measure_label_0-labels"]


def test_eraser_removes_a_measurement_label_and_undo_brings_it_back(win):
    x, y = _measured(win)
    win.set_mode("eraser")
    assert win.click_at(x + 14, y + 6)
    assert win.project.measurements == [] and _label_actors(win) == []
    win.undo()
    assert len(win.project.measurements) == 1 and _label_actors(win) == ["measure_label_0-labels"]
    win.redo()
    assert win.project.measurements == []


def test_eraser_on_the_measured_line_removes_it_too(win):
    from postterra_sketchmapper.gui import _world_to_display

    _measured(win, (0.0, 0.0, 0.0), (6.0, 0.0, 0.0))
    ren = win._renderer_at(0, 0)
    x, y = _world_to_display(win.plotter, (1.0, 0.0, 0.0), ren)  # along the line, far from its label
    win.set_mode("eraser")
    assert win.click_at(x, y)
    assert win.project.measurements == []


def test_the_label_over_a_building_wins_over_the_building(win):
    from shapely.geometry import box

    win.project.add_building(box(-5, -5, 10, 10), 3.0, base_z=0.0)
    win._after_model_change()
    x, y = _measured(win, (0.0, 0.0, 3.0), (3.0, 4.0, 3.0))  # measured on the roof
    win.set_mode("eraser")
    assert win.click_at(x + 14, y + 6)
    assert win.project.measurements == [] and len(win.project.buildings) == 1


def test_clear_measurements_is_one_undo_step(win):
    _measured(win)
    _measured(win, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    win.clear_measurements()
    assert win.measurements == [] and _label_actors(win) == []
    win.undo()
    assert len(win.measurements) == 2 and _label_actors(win) == ["measure_label_0-labels", "measure_label_1-labels"]


def test_measuring_is_an_undo_step_but_not_a_change_to_save(win):
    _measured(win)
    assert not win.project.has_unsaved_changes  # measurements are not saved with the design
    win.undo()
    assert win.measurements == [] and _label_actors(win) == []


def test_view_switch_hides_the_labels_too(win):
    _measured(win)
    win.show_measures_act.setChecked(False)
    assert not win.plotter.actors["measure_label_0-labels"].GetVisibility()
    assert not win.plotter.actors["measure_0"].GetVisibility()
    win.show_measures_act.setChecked(True)
    assert win.plotter.actors["measure_label_0-labels"].GetVisibility()


def test_present_lets_a_picked_label_go(win):
    x, y = _measured(win)
    win.set_mode("select")
    assert win.click_at(x + 14, y + 6)
    win.enter_present()
    assert win.selected_label_now() is None and "label_selection-labels" not in win.plotter.actors
    win.leave_present()


def test_a_hidden_measurement_is_not_picked(win):
    x, y = _measured(win)
    win.show_measures_act.setChecked(False)
    win.set_mode("eraser")
    win.click_at(x + 14, y + 6)
    assert len(win.project.measurements) == 1


# ------------------------------------------------------------------------------------- dimensions and text labels
def _dimensioned(win):
    from postterra_sketchmapper import dimensions as dm
    from postterra_sketchmapper.gui import _world_to_display
    from shapely.geometry import box

    win.project.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("dimension")
    assert win.dimension_click_at(np.array([0.0, 0.0, 3.0]))
    assert win.dimension_click_at(np.array([10.0, 0.0, 3.0]))
    assert win.dimension_click_at(np.array([4.0, -2.0, 3.0]))
    ren = _renderer((5.0, -40.0, 30.0), focal=(5.0, 0.0, 2.0))
    win._renderer_at = lambda x, y: ren
    return _world_to_display(win.plotter, dm.label_point(win.project.dimensions[0]), ren)


def test_select_picks_a_dimension_label_and_delete_removes_it(win):
    x, y = _dimensioned(win)
    win.set_mode("select")
    assert win.click_at(x + 14, y + 6)
    assert win.selected_label_now() == ("dimension", 0)
    texts = _entity_texts(win)
    assert "Dimension" in texts and "10.00 m" in texts
    win.delete_act.trigger()
    assert win.project.dimensions == [] and len(win.project.buildings) == 1
    win.undo()
    assert len(win.project.dimensions) == 1


def test_select_picks_a_text_label(win):
    from postterra_sketchmapper.gui import _world_to_display

    win.add_text_label("Gate", (2.0, 0.0, 0.0))
    ren = _renderer((2.0, -30.0, 20.0), focal=(2.0, 0.0, 0.0))
    win._renderer_at = lambda x, y: ren
    x, y = _world_to_display(win.plotter, (2.0, 0.0, 0.0), ren)
    win.set_mode("select")
    assert win.click_at(x + 10, y + 6)
    assert win.selected_label_now() == ("text", 0)
    assert "Text label" in _entity_texts(win)
    win.delete_act.trigger()
    assert win.project.annotations == []
    win.undo()
    assert [a["text"] for a in win.project.annotations] == ["Gate"]


def test_label_box_matches_what_vtk_draws():
    """The pick box is the text's own size at the window's DPI, right and up from the label's point, as pyvista's
    point labels (left and bottom justified) are drawn."""
    from postterra_sketchmapper.ui.labelpick import label_box

    x0, x1, y0, y1 = label_box((100.0, 200.0), "5.00 m", 14, 72)
    assert x0 < 100 < x1 and y0 < 200 < y1
    assert 30 < x1 - 100 < 70 and 8 < y1 - 200 < 25
    wide = label_box((100.0, 200.0), "123456.00 m", 14, 72)
    assert wide[1] > x1
