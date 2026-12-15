"""Regression tests for Bug Reports 2, 4, and 5 (Measure tool & Guidelines).

Bug 2: Measure tool & guidelines must go upright (vertical wall inference + blue Z axis lock), and manual
       VCB distance key-in must preserve the upright / locked direction rather than dropping to the ground.
Bug 4: Guidelines created by the Measure tool must be selectable (click and drag selection box + Delete)
       and erasable (Eraser click and drag-erase), with Undo/Redo support.
Bug 5: Creating a new project, opening another project, or opening a scan must completely clear all
       guidelines, guide points, active guide-placement state, highlights, and VTK actors.
"""
import numpy as np
import pytest
from PySide6.QtCore import Qt

_KEEP = []


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _front_view(win, pos=(4.0, -30.0, 20.0), focal=(4.0, 2.0, 0.0)):
    import vtk

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(800, 600)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    _KEEP.append(rw)
    win._renderer_at = lambda x, y: ren
    return ren


def _screen(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return _world_to_display(win.plotter, p, win._renderer_at(0, 0))


# ---- Bug 2: upright measure / guidelines + axis lock + manual VCB key-in ------------------------------------
def test_vertical_guide_line_with_blue_lock_and_manual_vcb_keyin(win):
    win.set_mode("tape")
    win._guide = {"kind": "line", "a": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 0.0}
    win._tape_start = np.array([5.0, 0.0, 0.0])  # clicked near the middle of a 10 m wall
    assert win.arrow_lock(Qt.Key_Up)
    # Ray passing through the clicked point at z=0 (mouse didn't move up yet): typing a distance still goes UP.
    win._display_ray = lambda x, y: (np.array([5.0, -10.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    win._cmd_submit("2.25")
    assert len(win.guides) == 1
    g = win.guides[-1]
    assert g["z"] == pytest.approx(2.25)
    assert np.allclose(g["p"], [0.0, 0.0])
    assert win._axis_lock is None  # released cleanly after finishing


def test_vertical_guide_line_on_wall_inference_and_manual_keyin(win):
    win.set_mode("tape")
    win._guide = {"kind": "line", "a": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 0.0}
    win._tape_start = np.array([5.0, 0.0, 0.0])
    win._tape_point = lambda x, y: np.array([5.0, 0.0, 1.4])
    win._ground_point = lambda x, y: np.array([5.0, 2.0, 0.0])
    win._cmd_submit("1.8")
    g = win.guides[-1]
    assert g["z"] == pytest.approx(1.8) and np.allclose(g["p"], [0.0, 0.0])


def test_guide_line_from_roof_edge_starts_at_roof_height(win):
    from shapely.geometry import box

    win.project.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("tape")
    win._guide_mode = True
    win._tape_point = lambda x, y: np.array([5.0, 0.0, 3.0])
    win._pick_tolerance = lambda screen, pixels=12: 0.4
    assert win._guide_click(100, 100)
    assert win._guide is not None and win._guide["kind"] == "line"
    assert win._guide["z"] == pytest.approx(3.0)


def test_vertical_guide_point_with_blue_lock_no_mouse_move_manual_keyin(win):
    win.set_mode("tape")
    win._guide = {"kind": "point", "start": np.array([2.0, 3.0, 0.0])}
    win._tape_start = np.array([2.0, 3.0, 0.0])
    assert win.arrow_lock(Qt.Key_Up)
    win._display_ray = lambda x, y: (np.array([2.0, -7.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    win._tape_point = lambda x, y: np.array([2.0, 3.0, 0.0])
    win._cmd_submit("1.75")
    assert len(win.guide_points) == 1
    assert np.allclose(win.guide_points[-1], [2.0, 3.0, 1.75])


def test_vertical_tape_measure_with_blue_lock_without_mouse_move_and_repeat(win):
    win.set_mode("tape")
    assert win._tape_at((2.0, 1.0, 0.0))
    assert win.arrow_lock(Qt.Key_Up)
    win._display_ray = lambda x, y: (np.array([2.0, -10.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    win._tape_point = lambda x, y: np.array([2.0, 1.0, 0.0])
    win._cmd_submit("1.5")
    m1 = win.project.measurements[-1]
    assert np.allclose(m1["a"], [2.0, 1.0, 0.0]) and np.allclose(m1["b"], [2.0, 1.0, 1.5])
    # Starting again at the exact same corner and pressing Up locks Z again instead of unlocking!
    assert win._tape_at((2.0, 1.0, 0.0))
    assert win.arrow_lock(Qt.Key_Up)
    win._cmd_submit("2.4")
    m2 = win.project.measurements[-1]
    assert np.allclose(m2["a"], [2.0, 1.0, 0.0]) and np.allclose(m2["b"], [2.0, 1.0, 2.4])


def test_tape_measure_with_red_and_green_axis_lock_manual_keyin(win):
    win.set_mode("tape")
    assert win._tape_at((1.0, 1.0, 0.0))
    assert win.arrow_lock(Qt.Key_Right)
    win._display_ray = lambda x, y: (np.array([1.0, -10.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    win._tape_point = lambda x, y: np.array([1.0, 1.0, 0.0])
    win._cmd_submit("3.0")
    assert np.allclose(win.project.measurements[-1]["b"], [4.0, 1.0, 0.0])

    assert win._tape_at((1.0, 1.0, 0.0))
    assert win.arrow_lock(Qt.Key_Left)
    win._display_ray = lambda x, y: (np.array([-9.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    win._cmd_submit("2.0")
    assert np.allclose(win.project.measurements[-1]["b"], [1.0, 3.0, 0.0])


# ---- Bug 4: Select (click + box) + Delete AND Eraser (click + drag-erase) -----------------------------------
def test_select_box_picks_multiple_guides_and_delete_removes_all_in_one_undo(win):
    _front_view(win)
    for y in (1.0, 2.5, 4.0):
        win.project.add_guide((0.0, y), (1.0, 0.0), 0.0)
    win.project.add_guide_point((4.0, 2.5, 0.0))
    win.render_guides()
    p0 = _screen(win, (1.0, 0.0, 0.0))
    p1 = _screen(win, (7.0, 5.0, 0.0))
    win.set_mode("select")
    # Drag left-to-right window box across all 3 guidelines and the guide point (matching bug report video)
    assert win._begin_box_select(min(p0[0], p1[0]), min(p0[1], p1[1]))
    win._box_drag_to(max(p0[0], p1[0]), max(p0[1], p1[1]))
    win._end_drag()
    gl, gp = win.selected_guides_now()
    assert gl == [0, 1, 2] and gp == [0]
    assert "label_selection" in win.plotter.actors
    assert win.delete_act.isEnabled()
    win.delete_act.trigger()
    assert win.guides == [] and win.guide_points == []
    assert "guides" not in win.plotter.actors
    win.undo()
    assert len(win.guides) == 3 and len(win.guide_points) == 1
    assert "guides" in win.plotter.actors


def test_select_click_and_delete_elevated_upright_guide(win):
    _front_view(win, pos=(4.0, -25.0, 8.0), focal=(4.0, 0.0, 2.0))
    win.project.add_guide((0.0, 0.0), (1.0, 0.0), 2.0)
    win.render_guides()
    x, y = _screen(win, (4.0, 0.0, 2.03))
    win.set_mode("select")
    assert win.click_at(x, y)
    assert win.selected_label_now() == ("guide", 0)
    win.delete_act.trigger()
    assert win.guides == []
    win.undo()
    assert len(win.guides) == 1 and win.guides[0]["z"] == pytest.approx(2.0)


def test_eraser_drag_sweeps_and_erases_multiple_guides(win):
    _front_view(win)
    for y in (1.0, 2.5, 4.0):
        win.project.add_guide((0.0, y), (1.0, 0.0), 0.0)
    win.render_guides()
    start = _screen(win, (4.0, 0.0, 0.03))
    end = _screen(win, (4.0, 5.0, 0.03))
    win.set_mode("eraser")
    assert win._begin_eraser_drag(*start)
    win._drag_update(*end)
    win._end_drag()
    assert win.guides == []
    assert "guides" not in win.plotter.actors


def test_angle_guide_erased_with_eraser_and_restored_by_undo(win):
    _front_view(win)
    assert win.add_angle_guide((0.0, 2.0, 0.0), (1.0, 0.0), 0.0)
    assert len(win.guides) == 1
    x, y = _screen(win, (5.0, 2.0, 0.03))
    win.set_mode("eraser")
    assert win.click_at(x, y)
    assert win.guides == []
    win.undo()
    assert len(win.guides) == 1


# ---- Bug 5: New Project / Open Project / Open Scan completely clears all guides -----------------------------
def test_new_scene_clears_guides_selection_and_pending_guide_state(win):
    _front_view(win)
    win.project.add_guide((0.0, 2.0), (1.0, 0.0), 0.0)
    win.project.add_guide_point((2.0, 3.0, 1.0))
    win.render_guides()
    win.select_label("guide", 0)
    win._guide = {"kind": "line", "a": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 0.0}
    win._axis_lock = {"axis": "z", "mode": "tape", "base": None}
    assert "guides" in win.plotter.actors and "label_selection" in win.plotter.actors

    win.new_scene()
    assert win.guides == [] and win.guide_points == []
    assert win._guide is None and win._axis_lock is None
    assert win.selected_label_now() is None and win.selected_guides_now() == ([], [])
    assert "guides" not in win.plotter.actors
    assert "label_selection" not in win.plotter.actors


def test_open_project_and_load_scan_clear_guides_and_actors(win):
    from postterra_sketchmapper.io_loaders import PointCloud
    from postterra_sketchmapper.project import Project

    win.project.add_guide((0.0, 2.0), (1.0, 0.0), 0.0)
    win.project.add_guide_point((1.0, 1.0, 0.0))
    win.render_guides()
    win.select_label("guide", 0)
    win._project_opened(Project())
    assert win.guides == [] and win.guide_points == []
    assert "guides" not in win.plotter.actors and "label_selection" not in win.plotter.actors

    win.project.add_guide((0.0, 3.0), (1.0, 0.0), 0.0)
    win.render_guides()
    cloud = PointCloud(np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]))
    win._data_loaded(cloud, "sample.las", "auto", "auto")
    assert win.guides == [] and win.guide_points == []
    assert "guides" not in win.plotter.actors
