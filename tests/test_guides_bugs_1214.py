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
    edit = next(a.menu() for a in win.menuBar().actions() if a.menu() and a.text().replace("&", "") == "Edit")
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


# ---- bug 3 --------------------------------------------------------------------------------------------------
def _red(w=16, h=8):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0], img[..., 3] = 220, 255
    return img


def test_sticker_tiles_do_not_flash_when_the_panel_scroll_bar_comes_and_goes(qapp, tmp_path):
    from PySide6 import QtWidgets

    from postterra_sketchmapper.library import StickerLibrary
    from postterra_sketchmapper.ui.library_panel import LibraryPanel

    store = StickerLibrary(tmp_path)
    store.ensure_starters()
    panel = LibraryPanel(store, QtWidgets.QListWidget())
    panel.add_image("MAP_KECIK", _red(40, 30))  # the 7th tile: a third row
    page = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(page)
    lay.addWidget(panel)
    lay.addStretch(1)
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(page)
    area.show()
    flashing = []
    for h in range(300, 900, 3):  # somewhere the page's height sits on the edge of needing the scroll bar
        area.resize(300, h)
        sizes = []
        for _ in range(12):
            qapp.processEvents()
            sizes.append(panel.grid.gridSize().width())
        if len(set(sizes[4:])) > 1:
            flashing.append((h, sizes))
            break
    area.close()
    assert not flashing, f"the tiles kept changing size: {flashing}"
