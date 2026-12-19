"""Regression tests for:
1. SketchUp Wall-Edge Eraser & Coplanar Face Healing (Solid.coplanar_split_edges, Solid.erase_coplanar_edge,
   Project.erase_face_edge, MainWindow._coplanar_edge_at, click & drag Eraser on split wall/window/roof edges).
2. Highlightable & Deletable Measurements (line + label highlight, hover glow, Ctrl+click toggle, drag-box/lasso
   multi-select, Entity Info, right-click Erase, single-undo Delete, Eraser priority over buildings) and 3D guide safety.
"""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.solid import Solid

_KEEP = []
SOUTH = (0.0, -1.0, 0.0)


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


def _aim_plotter(win, position, focal=(5.0, 3.0, 2.0), size=(800, 600)):
    """Point the real MainWindow 3D camera at a real offscreen viewport size so _model_hit and _world_to_display
    use genuine 800x600 pixel coordinates and live VTK ray picking."""
    win.plotter.ren_win.SetSize(*size)
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    return win.plotter.renderer


def _entity_texts(win) -> list[str]:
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


def _sound(s: Solid) -> bool:
    return s.is_closed() and s.volume() > 0 and all(s._planar(f) for f in range(len(s.faces)))


# ==============================================================================
# Part A: Solid + Project + UI Wall-Edge Eraser & Coplanar Face Healing
# ==============================================================================
def test_solid_doorway_coplanar_split_edge_erases_and_heals_cleanly():
    """Draw a 3-sided doorway on a wall, push in (-0.16 m) & back flush, erase a drawn doorway edge -> 1 clean wall."""
    s0 = Solid.from_prism(box(0, 0, 10, 6), 0.0, 4.0)
    wall = s0.face_at((5, 0, 2), SOUTH)
    s1 = s0.split_face(wall, (3, 0, 0), (3, 0, 2.2), (4, 0, 2.2), (4, 0, 0))
    assert _sound(s1) and len(s1.faces) == 7

    # Push inward -0.16 m (recessed doorway), then check flush / coplanar split case
    door = s1.face_at((3.5, 0, 1.0), SOUTH)
    s_in = s1.push_pull(door, -0.16)
    assert _sound(s_in) and s_in.volume() == pytest.approx(240.0 - 2.2 * 0.16)
    door_in = s_in.face_at((3.5, 0.16, 1.0), SOUTH)
    s_flush = s_in.push_pull(door_in, 0.16)
    assert _sound(s_flush) and s_flush.volume() == pytest.approx(240.0)

    # On the split wall (e.g. freshly drawn or dragged back to 0.00 m), 3 coplanar interior edges exist
    splits = s1.coplanar_split_edges()
    assert len(splits) == 3

    # Erasing ANY of the 3 drawn doorway edges heals the wall back to 1 clean face (6 faces, 8 vertices)
    for edge in (((3, 0, 0), (3, 0, 2.2)), ((3, 0, 2.2), (4, 0, 2.2)), ((4, 0, 2.2), (4, 0, 0))):
        healed = s1.erase_coplanar_edge(*edge)
        assert healed is not None
        assert _sound(healed)
        assert len(healed.faces) == 6
        assert len(healed.vertices) == 8  # redundant collinear floor/wall vertices stripped cleanly
        assert healed.volume() == pytest.approx(240.0)
        assert healed.coplanar_split_edges() == []


def test_solid_window_rectangle_coplanar_edge_erases_and_heals_hole():
    """Draw a 4-sided window on a wall, erase any of its 4 split edges -> heals hole back into 1 clean face."""
    s0 = Solid.from_prism(box(0, 0, 10, 6), 0.0, 4.0)
    wall = s0.face_at((5, 0, 2), SOUTH)
    s1 = s0.draw_on_face(wall, [(2, 0, 1), (4, 0, 1), (4, 0, 2.5), (2, 0, 2.5)])
    assert _sound(s1) and len(s1.faces) == 7
    assert len(s1.coplanar_split_edges()) == 4

    healed = s1.erase_coplanar_edge((2, 0, 2.5), (4, 0, 2.5))
    assert healed is not None
    assert _sound(healed)
    assert len(healed.faces) == 6
    assert len(healed.vertices) == 8
    assert healed.coplanar_split_edges() == []


def test_solid_outer_corner_edge_is_not_coplanar_split():
    s0 = Solid.from_prism(box(0, 0, 10, 6), 0.0, 4.0)
    assert s0.coplanar_split_edges() == []
    assert s0.erase_coplanar_edge((0, 0, 0), (0, 0, 4)) is None


def test_eraser_click_on_wall_doorway_edge_heals_face_without_deleting_building_and_undo_restores(win):
    from postterra_sketchmapper.gui import _world_to_display

    b = win.project.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0)
    win.project.split_face(b.id, (5, 0, 2), SOUTH, (3, 0, 0), (3, 0, 2.2), (4, 0, 2.2), (4, 0, 0))
    assert len(win.project.building(b.id).solid.faces) == 7
    win._after_model_change()

    ren = _aim_plotter(win, (5.0, -18.0, 3.0), focal=(5.0, 0.0, 2.0))
    # Click right on the doorway's left vertical split edge (3, 0, 1.1)
    x, y = _world_to_display(win.plotter, (3.0, 0.0, 1.1), ren)
    win.set_mode("eraser")
    assert win._erase_at(x, y)

    # Building survives, wall healed back into 1 clean face (6 faces total)
    assert len(win.project.buildings) == 1
    healed = win.project.building(b.id).solid
    assert len(healed.faces) == 6
    assert healed.coplanar_split_edges() == []
    assert "healed" in win.statusBar().currentMessage().lower()

    # Undo restores the split doorway cleanly
    win.undo()
    assert len(win.project.building(b.id).solid.faces) == 7
    assert len(win.project.building(b.id).solid.coplanar_split_edges()) == 3


def test_eraser_drag_across_wall_window_edge_heals_surface_without_deleting_building(win):
    from postterra_sketchmapper.gui import _world_to_display

    b = win.project.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0)
    win.project.draw_on_face(b.id, (5, 0, 2), SOUTH, [(2, 0, 1), (4, 0, 1), (4, 0, 2.5), (2, 0, 2.5)])
    assert len(win.project.building(b.id).solid.faces) == 7
    win._after_model_change()

    ren = _aim_plotter(win, (5.0, -14.0, 3.0), focal=(5.0, 0.0, 2.0))
    p_start = _world_to_display(win.plotter, (0.5, 0.0, 1.75), ren)
    p_end = _world_to_display(win.plotter, (3.5, 0.0, 1.75), ren)  # sweeps across x=2 vertical window edge
    assert abs(p_end[0] - p_start[0]) + abs(p_end[1] - p_start[1]) > 4

    win.set_mode("eraser")
    assert win._begin_eraser_drag(*p_start)
    win._eraser_drag_to(*p_end)
    d = win._drag
    win._drag = None
    win._end_eraser_drag(d)

    assert d["moved"] is True
    assert d["erased_edge"] is True
    assert len(win.project.buildings) == 1
    assert len(win.project.building(b.id).solid.faces) == 6


def test_eraser_click_middle_of_plain_building_takes_that_face_its_edge_goes_with_its_faces(win):
    from postterra_sketchmapper.gui import _world_to_display

    win.project.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0)
    win._after_model_change()

    ren = _aim_plotter(win, (5.0, -18.0, 3.0), focal=(5.0, 0.0, 2.0))
    x, y = _world_to_display(win.plotter, (5.0, 0.0, 2.0), ren)
    win.set_mode("eraser")
    assert win._erase_at(x, y)  # the middle of the front wall: that face only (the owner, 18 December)
    assert len(win.project.buildings) == 1 and len(win.project.buildings[0].solid.faces) == 5
    win.undo()
    assert win._erase_at(*_world_to_display(win.plotter, (0.0, 0.0, 2.0), ren))
    b = win.project.buildings[0]  # SketchUp: the corner goes with its two walls (the owner's video, 18 December)
    assert len(win.project.buildings) == 1 and b.exploded and len(b.solid.faces) == 4


def test_eraser_does_not_erase_back_wall_split_edge_through_front_wall(win):
    from postterra_sketchmapper.gui import _world_to_display

    b = win.project.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0)
    # Split the NORTH (back) wall at y=6
    win.project.split_face(b.id, (5, 6, 2), (0, 1, 0), (4, 6, 0), (4, 6, 2.5), (6, 6, 2.5), (6, 6, 0))
    assert len(win.project.building(b.id).solid.faces) == 7
    win._after_model_change()

    # Look at the SOUTH (front) wall; back edge projects near screen center but is back-facing & occluded
    ren = _aim_plotter(win, (5.0, -18.0, 2.0), focal=(5.0, 0.0, 2.0))
    x, y = _world_to_display(win.plotter, (4.0, 6.0, 1.5), ren)
    assert win._coplanar_edge_at(x, y) is None


# ==============================================================================
# Part B: Highlightable & Deletable Measurements + 3D Guide Safety
# ==============================================================================
def _add_measure(win, a, b, ren=None):
    win.set_mode("tape")
    assert win._tape_at(a) and win._tape_at(b)
    if ren is None:
        ren = _renderer((3.0, -30.0, 20.0), focal=(3.0, 2.0, 0.0))
    win._renderer_at = lambda x, y: ren
    return ren


def test_select_measurement_highlights_both_line_and_label_and_delete_undoes(win):
    from postterra_sketchmapper.gui import _world_to_display

    ren = _add_measure(win, (0.0, 0.0, 0.0), (6.0, 0.0, 0.0))
    # Click right on the measurement line (away from the midpoint label)
    lx, ly = _world_to_display(win.plotter, (1.0, 0.0, 0.0), ren)
    win.set_mode("select")
    assert not win.delete_act.isEnabled()
    assert win.click_at(lx, ly)

    assert win.selected_measurements_now() == [0]
    assert "label_selection_line" in win.plotter.actors
    assert "label_selection-labels" in win.plotter.actors
    assert win.delete_act.isEnabled()

    # Delete removes it in 1 undo step, Undo restores it
    assert win.delete_selected_label()
    assert win.project.measurements == []
    assert "label_selection_line" not in win.plotter.actors
    assert "label_selection-labels" not in win.plotter.actors
    assert not win.delete_act.isEnabled()

    win.undo()
    assert len(win.project.measurements) == 1
    assert win.measurements[0][2] == pytest.approx(6.0)


def test_hover_measurement_in_select_and_eraser_activates_and_clears_hover_line(win):
    from postterra_sketchmapper.gui import _world_to_display

    ren = _add_measure(win, (0.0, 0.0, 0.0), (6.0, 0.0, 0.0))
    lx, ly = _world_to_display(win.plotter, (1.5, 0.0, 0.0), ren)
    empty_x, empty_y = _world_to_display(win.plotter, (0.0, 12.0, 0.0), ren)

    for mode in ("select", "eraser"):
        win.set_mode(mode)
        assert win._hover_label_update(lx, ly)
        assert "label_hover_line" in win.plotter.actors
        assert win._hover_label == ("measure", 0)

        # Moving away clears hover highlight
        assert not win._hover_label_update(empty_x, empty_y)
        assert "label_hover_line" not in win.plotter.actors
        assert win._hover_label is None

    # Switching away from select/eraser clears active hover highlight
    win.set_mode("select")
    assert win._hover_label_update(lx, ly)
    assert "label_hover_line" in win.plotter.actors
    win.set_mode("orbit")
    assert "label_hover_line" not in win.plotter.actors


def test_box_select_and_ctrl_toggle_multiple_measurements_and_delete_in_one_undo(win):
    from postterra_sketchmapper.gui import _world_to_display

    ren = _add_measure(win, (0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
    _add_measure(win, (0.0, 3.0, 0.0), (4.0, 3.0, 0.0), ren=ren)
    _add_measure(win, (0.0, 9.0, 0.0), (4.0, 9.0, 0.0), ren=ren)
    assert len(win.measurements) == 3

    # Box covering measurements 0 and 1 (not 2)
    pts = [
        _world_to_display(win.plotter, p, ren)
        for p in ((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (0.0, 3.0, 0.0), (4.0, 3.0, 0.0))
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    rect = (min(xs) - 10, min(ys) - 10, max(xs) + 10, max(ys) + 10)
    found = win.measures_in_box(ren, rect, crossing=False)
    assert found == [0, 1]

    win.set_mode("select")
    assert win.select_measurements(found)
    assert win.selected_measurements_now() == [0, 1]
    assert "label_selection_line" in win.plotter.actors
    assert "label_selection-labels" in win.plotter.actors
    assert win.delete_act.isEnabled()

    texts = _entity_texts(win)
    assert "Measurements" in texts
    assert "2 measurement(s)" in texts
    assert "8.000 m" in texts
    assert "Delete" in texts

    # Ctrl+click on measurement 2 adds it to selection; Ctrl+click on measurement 1 removes it
    m2x, m2y = _world_to_display(win.plotter, (1.0, 9.0, 0.0), ren)
    assert win.select_label_at(m2x, m2y, toggle=True)
    assert win.selected_measurements_now() == [0, 1, 2]

    m1x, m1y = _world_to_display(win.plotter, (1.0, 3.0, 0.0), ren)
    assert win.select_label_at(m1x, m1y, toggle=True)
    assert win.selected_measurements_now() == [0, 2]

    # Context menu offers Erase for multi-selected measurements
    menu = win.view_menu_at(m2x, m2y)
    assert any(a.text() == "Erase" for a in menu.actions())

    # Delete removes [0, 2] in ONE undo step, leaving only the middle measurement (at y=3)
    undo_before = len(win.project._undo)
    assert win.delete_selected_label()
    assert len(win.project._undo) == undo_before + 1
    assert len(win.project.measurements) == 1
    assert win.measurements[0][0][1] == pytest.approx(3.0)

    win.undo()
    assert len(win.project.measurements) == 3


def test_eraser_click_on_measurement_over_building_deletes_only_measurement(win):
    from postterra_sketchmapper.gui import _world_to_display

    win.project.add_building(box(-2, -2, 8, 8), 3.0, base_z=0.0)
    win._after_model_change()
    ren = _aim_plotter(win, (3.0, -20.0, 16.0), focal=(3.0, 3.0, 3.0))
    win.set_mode("tape")
    assert win._tape_at((0.0, 0.0, 3.0)) and win._tape_at((6.0, 0.0, 3.0))

    lx, ly = _world_to_display(win.plotter, (1.2, 0.0, 3.0), ren)
    win.set_mode("eraser")
    assert win._erase_at(lx, ly)
    assert win.project.measurements == []
    assert len(win.project.buildings) == 1


def test_3d_guides_do_not_crash_labelpick_and_can_be_highlighted_and_deleted(win):
    from postterra_sketchmapper.gui import _world_to_display

    # 1. Via Project.add_guide_3d (vertical guide on a wall)
    win.project.add_guide_3d((2.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    # 2. Raw 3D-only dict without legacy "p"/"u"/"z" keys
    win.project.guides.append({"p3": np.array([5.0, 0.0, 2.0]), "u3": np.array([0.0, 0.0, 1.0])})
    win.render_guides()

    ren = _renderer((3.5, -25.0, 3.0), focal=(3.5, 0.0, 2.0))
    win._renderer_at = lambda x, y: ren

    # label_at hits the vertical 3D guide cleanly without KeyError
    gx, gy = _world_to_display(win.plotter, (2.0, 0.0, 2.5), ren)
    assert win.label_at(gx, gy) == ("guide", 0)

    # Selecting it highlights & fills Entity Info cleanly without KeyError
    win.set_mode("select")
    assert win.select_label("guide", 0)
    assert "label_selection" in win.plotter.actors
    texts = _entity_texts(win)
    assert "Guide" in texts and "Delete" in texts

    # guides_in_box finds both 3D guides cleanly without KeyError
    g1x, g1y = _world_to_display(win.plotter, (5.0, 0.0, 2.5), ren)
    rect = (min(gx, g1x) - 10, min(gy, g1y) - 10, max(gx, g1x) + 10, max(gy, g1y) + 10)
    gl, gp = win.guides_in_box(ren, rect, crossing=True)
    assert gl == [0, 1] and gp == []

    # Highlighting & deleting both 3D guides works cleanly
    assert win.select_guides(gl, gp)
    assert "label_selection" in win.plotter.actors
    assert win.delete_selected_label()
    assert win.project.guides == []
