"""Drawing stays smooth on big designs (measured with tools/bench_drawing.py: Polygon on a 400-building town took about
45 ms a mouse move, about 22 frames a second).

* The snap grid read every corner of every outline again on every mouse move (twice a move): the corners are kept
  until an outline changes.
* One mouse move drew the 3D view up to four times (the preview, the red/green axis guide and its label, the snap
  marker each drew a frame): now once.
* The line under way and its length label were taken out of the view and made again on every move: they are now kept
  and only their points and text change.

The real window, its view mapped 40 px = 1 m on the ground (as in tests/test_ground_line_steady.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import cad
from postterra_sketchmapper.project import Project

PX = 40.0


# ------------------------------------------------------------------ the snap grid's corners
def test_the_corners_for_snapping_are_read_once_until_an_outline_changes():
    prj = Project()
    a = prj.add_building(box(0, 0, 10, 10), 5.0)
    corners = cad.OutlineCorners()
    first = corners(prj.buildings)
    assert corners(prj.buildings) is first  # nothing changed: the same corners, not read again
    assert {tuple(p) for p in first} >= {(0, 0), (10, 10)}
    prj.add_building(box(20, 0, 30, 10), 5.0)
    assert (30, 10) in {tuple(p) for p in corners(prj.buildings)}  # a new building's corners join
    a.polygon = box(0, 0, 12, 10)
    assert (12, 10) in {tuple(p) for p in corners(prj.buildings)}  # a changed outline is read again
    prj.buildings.clear()
    assert corners(prj.buildings) is None


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._ground_point = lambda x, y: np.array([x / PX, y / PX, 0.0])
    w._in_plan = lambda x, y: False
    w._model_hit = lambda x, y: None
    w.snap.setCurrentIndex(w.snap.findData(0.5))
    yield w
    w._may_close = lambda: True
    w.close()


def test_the_snap_grid_sees_a_building_added_after_it_was_used(win):
    win.project.add_building(box(0, 0, 10, 10), 5.0)
    assert np.allclose(win._snap_xy((10.1, 9.9)), (10, 10))
    win.project.add_building(box(20.3, 0.3, 30.3, 10.3), 5.0)  # off the 0.5 m grid
    assert np.allclose(win._snap_xy((30.25, 10.25)), (30.3, 10.3))


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


def _move(win, x, y):
    win._on_mouse_move(_Mouse(x, y), "MouseMoveEvent")


def _two_corners(win):
    win.set_mode("poly")
    assert win.click_at(100, 100) and win.click_at(100, 340)  # (2.5, 2.5), (2.5, 8.5) m


# ------------------------------------------------------------------ one frame per mouse move
def test_a_mouse_move_while_drawing_draws_the_view_once(win, monkeypatch):
    _two_corners(win)
    frames = []
    monkeypatch.setattr(win.plotter, "render", lambda *a, **k: frames.append(1))
    for x, y in ((340, 341), (340, 600), (500, 342), (120, 600)):  # the axis guide comes and goes
        frames.clear()
        _move(win, x, y)
        assert len(frames) == 1, (x, y, len(frames))
    assert win.plotter.actors.get("preview") is not None


def test_a_mouse_move_while_drawing_keeps_the_glass_for_later(win, monkeypatch):
    """The glass panels read the view back from the graphics card after a frame (a few ms each): a moving preview
    line changes nothing they show, so they read once the mouse rests instead."""
    _two_corners(win)
    held = []
    monkeypatch.setattr(win.plotter, "render", lambda *a, **k: held.append(win.glass.holding))
    _move(win, 340, 600)
    assert held == [True]
    assert not win.glass.holding  # only while the move is handled


# ------------------------------------------------------------------ the preview is kept, not made again
def _label_texts(actor):
    data = actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetInputDataObject(0, 0)
    arr = data.GetPointData().GetAbstractArray("labels")
    return [arr.GetValue(i) for i in range(arr.GetNumberOfValues())]


def test_the_line_under_way_and_its_label_are_kept_and_follow_the_mouse(win):
    _two_corners(win)
    _move(win, 340, 600)
    line, label = win.plotter.actors["preview"], win.plotter.actors["preview_label-labels"]
    _move(win, 500, 600)
    assert win.plotter.actors["preview"] is line and win.plotter.actors["preview_label-labels"] is label
    pts = np.asarray(line.GetMapper().GetInput().points)
    assert np.allclose(pts[-1][:2], (12.5, 15.0))  # follows the mouse (on the 0.5 m grid)
    assert _label_texts(label) == [f"{np.hypot(12.5 - 2.5, 15.0 - 8.5):.2f} m"]
    win._cancel_drawing()
    assert "preview" not in win.plotter.actors and "preview_label-labels" not in win.plotter.actors
