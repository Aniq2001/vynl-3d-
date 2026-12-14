"""Bug reports 12-14 (Measure tool guides and the sticker panel).

2: the Measure tool's guide line could not go upright, even with the blue (Z) lock, and a typed length dropped the
   tape (and the guide) back onto the ground.
3: the sticker panel flashed after a new picture was added: its tiles' size followed the panel's width, the grid's
   height followed the tiles, and the panel's scroll bar came and went with that height, changing the width again.
4: a guide could not be selected (Select) or erased (Eraser, Delete key); undo brings it back.
5: guides stayed after File > New (and Open)."""
import numpy as np
import pytest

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


def _front_view(win):
    import vtk

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(800, 600)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(4.0, -30.0, 20.0)
    cam.SetFocalPoint(4.0, 2.0, 0.0)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    _KEEP.append(rw)
    win._renderer_at = lambda x, y: ren
    return ren


def _guide(win, y=2.0, z=0.0):
    win.add_angle_guide((0.0, y, z), (1.0, 0.0), 0.0)  # a guide line along X through (0, y, z)
    assert len(win.guides) == 1


def _screen(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return _world_to_display(win.plotter, p, win._renderer_at(0, 0))


# ---- bug 5 --------------------------------------------------------------------------------------------------
def test_new_design_has_no_guides(win):
    _guide(win)
    win.guide_points.append(np.array([1.0, 1.0, 0.0]))
    win.new_scene()
    assert win.guides == [] and win.guide_points == []
    assert "guides" not in win.plotter.actors


def test_opening_a_project_has_no_guides_of_the_last_one(win):
    from postterra_sketchmapper.project import Project

    _guide(win)
    win._project_opened(Project())
    assert win.guides == [] and "guides" not in win.plotter.actors


# ---- bug 4 --------------------------------------------------------------------------------------------------
def test_select_picks_a_guide_and_delete_removes_it_and_undo_brings_it_back(win):
    _front_view(win)
    _guide(win)
    x, y = _screen(win, (6.0, 2.0, 0.03))
    win.set_mode("select")
    assert win.click_at(x, y)
    assert win.selected_label_now() == ("guide", 0)
    assert win.delete_act.isEnabled()
    win.delete_act.trigger()
    assert win.guides == []
    win.undo()
    assert len(win.guides) == 1 and "guides" in win.plotter.actors
    win.redo()
    assert win.guides == []


def test_eraser_removes_a_guide_line_and_a_guide_point(win):
    _front_view(win)
    _guide(win)
    win.guide_points.append(np.array([2.0, 6.0, 0.0]))
    win.render_guides()
    win.set_mode("eraser")
    assert win.click_at(*_screen(win, (6.0, 2.0, 0.03)))
    assert win.guides == [] and len(win.guide_points) == 1
    assert win.click_at(*_screen(win, (2.0, 6.0, 0.0)))
    assert win.guide_points == []
    win.undo()
    assert len(win.guide_points) == 1


def test_edit_delete_guides_is_one_undo_step(win):
    _guide(win)
    edit = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.text().replace("&", "") == "Edit")
    assert win.delete_guides_act in edit.actions()
    win.delete_guides_act.trigger()
    assert win.guides == []
    win.undo()
    assert len(win.guides) == 1


# ---- bug 2 --------------------------------------------------------------------------------------------------
def _line_guide_from_ground_edge(win):
    win.set_mode("tape")
    win._guide = {"kind": "line", "a": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 0.0}
    win._tape_start = np.array([0.0, 0.0, 0.0])


def test_blue_lock_puts_the_guide_line_above_the_edge(win):
    _line_guide_from_ground_edge(win)
    win._axis_lock = {"axis": "z", "mode": "tape", "base": None}
    win._display_ray = lambda x, y: (np.array([3.0, -10.0, 2.5]), np.array([0.0, 1.0, 0.0]))
    assert win._guide_finish(win._guide_target(win._guide, 0, 0))
    g = win.guides[-1]
    assert g["z"] == pytest.approx(2.5) and np.allclose(g["p"], [0.0, 0.0])


def test_guide_follows_the_wall_up_and_a_typed_distance_keeps_it_upright(win):
    _line_guide_from_ground_edge(win)
    win._tape_point = lambda x, y: np.array([3.0, 0.0, 1.5])  # on the wall straight above the edge
    win._ground_point = lambda x, y: np.array([3.0, 0.4, 0.0])
    assert win._guide_typed("3")
    g = win.guides[-1]
    assert g["z"] == pytest.approx(3.0) and np.allclose(g["p"], [0.0, 0.0])


def test_guide_beside_the_edge_on_the_ground_stays_on_the_ground(win):
    _line_guide_from_ground_edge(win)
    win._tape_point = lambda x, y: np.array([3.0, 2.0, 0.0])
    win._ground_point = lambda x, y: np.array([3.0, 2.0, 0.0])
    assert win._guide_typed("1.5")
    g = win.guides[-1]
    assert g["z"] == pytest.approx(0.0) and np.allclose(g["p"], [0.0, 1.5])


def test_a_typed_tape_length_keeps_the_upright_direction(win):
    win.set_mode("tape")
    assert win._tape_at((1.0, 1.0, 0.0))
    win._axis_lock = {"axis": "z", "mode": "tape", "base": None}
    win._display_ray = lambda x, y: (np.array([1.0, -10.0, 0.7]), np.array([0.0, 1.0, 0.0]))
    win._cmd_submit("1.1")
    m = win.project.measurements[-1]
    assert np.allclose(m["a"], [1.0, 1.0, 0.0]) and np.allclose(m["b"], [1.0, 1.0, 1.1])


def test_the_blue_arrow_locks_again_for_the_next_measurement(win):
    """The lock of the last measurement was kept, so Up for the next one turned the lock off instead of on."""
    from PySide6.QtCore import Qt

    win.set_mode("tape")
    assert win._tape_at((1.0, 1.0, 0.0))
    win.arrow_lock(Qt.Key_Up)
    win._display_ray = lambda x, y: (np.array([1.0, -10.0, 0.7]), np.array([0.0, 1.0, 0.0]))
    win._cmd_submit("1.1")
    assert win._tape_at((4.0, 1.0, 0.0))
    win.arrow_lock(Qt.Key_Up)  # blue again, from the new first point
    win._display_ray = lambda x, y: (np.array([4.0, -10.0, 0.7]), np.array([0.0, 1.0, 0.0]))
    win._cmd_submit("2")
    assert np.allclose(win.project.measurements[-1]["b"], [4.0, 1.0, 2.0])


# ---- bug 3 --------------------------------------------------------------------------------------------------
def _red(w=16, h=8):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0], img[..., 3] = 220, 255
    return img


def _settles(qapp, widgets, probe, rounds=14):
    """The probe's readings over a few event-loop rounds after the layout had a moment: one value when it settled."""
    seen = []
    for _ in range(rounds):
        qapp.processEvents()
        seen.append(probe())
    return len(set(seen[5:])) <= 1, seen


def test_sticker_page_does_not_flash_after_a_new_picture(win, qapp):
    """The real Stickers page: a picture added (and picked) at every window height, the page must settle."""
    from PySide6 import QtWidgets

    panel = win.library_panel
    area = panel.parentWidget()
    while area is not None and not isinstance(area, QtWidgets.QScrollArea):
        area = area.parentWidget()
    assert area is not None
    win.tabs.setCurrentWidget(area)
    win.show()
    panel.add_image("MAP_KECIK", _red(40, 30))
    bar = area.verticalScrollBar()
    probe = lambda: (bar.isVisible(), panel.grid.gridSize().width(), panel.grid.height())  # noqa: E731
    flashing = []
    for h in range(420, 1300, 4):
        win.resize(1500, h)
        ok, seen = _settles(qapp, [area], probe)
        if not ok:
            flashing.append((h, seen))
            break
    assert not flashing, f"the sticker page kept changing: {flashing}"
