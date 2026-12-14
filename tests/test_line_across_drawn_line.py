"""Line started on a line drawn before (an edge two faces of a wall share), as in the owner's video of 12 Dec: the
first click lands on one of the two faces, whichever the picker hit. The line then went only on that face: on the
other one the line under way jumped back to its first point ("0.00 m") and clicks there said "Keep the line on the
face it started on". As in SketchUp, the line goes on the face the mouse is on while only its first point is down.

The real window, with its 3D view mapped as in tests/test_line_on_wall_preview.py: (x, y) px -> (x / 100, 0, y / 100)
m on the south wall (12 m wide, 6 m high), which a line at x = 6 m has split into two faces."""
import numpy as np
import pytest
from shapely.geometry import box

SOUTH = (0.0, -1.0, 0.0)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    b = w.project.add_building(box(0, 0, 12, 7.2), 6.0)
    w.project.split_face(b.id, (3.0, 0.0, 3.0), SOUTH, (6.0, 0.0, 0.0), (6.0, 0.0, 6.0))  # the line drawn before
    w.render_model()

    def at(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0])

    def face_under(x, y):  # the face the picker hits: on the drawn line, one of the two
        s = w.project.view_solid(b.id)
        f = s.face_at(at(x, y), SOUTH)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": at(x, y), "normal": s.normal(f)}

    w._face_under = face_under
    w._on_face_plane = lambda x, y, fd: at(x, y)
    w._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at(x, y), "normal": np.array(SOUTH)}
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))  # no snap step: the points land where the mouse is
    w.bid = b.id
    yield w
    w._may_close = lambda: True
    w.close()


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


def _south_faces(win):
    s = win.project.view_solid(win.bid)
    return sum(1 for f in range(len(s.faces)) if np.allclose(s.normal(f), SOUTH))


@pytest.mark.parametrize("end_x", [1200, 0], ids=["to the right edge", "to the left edge"])
def test_a_line_from_a_drawn_line_goes_on_either_face(win, end_x):
    """From the middle of the drawn line to either side wall's edge: one of the two is the face the first click did
    not land on."""
    win.set_mode("line")
    assert win.click_at(600, 300)  # on the drawn line, 3 m up
    near_x = 600 + (30 if end_x > 600 else -30)  # 0.3 m onto that side's face: it jumped back to the first point
    win._on_mouse_move(_Mouse(near_x, 300), "MouseMoveEvent")
    end = np.asarray(win.plotter.actors["preview"].GetMapper().GetInput().points)[-1]
    assert np.allclose(end[[0, 2]], (near_x / 100.0, 3.0), atol=0.01), "the line under way stays at its first point"
    assert win.click_at(end_x, 300), "the click on the other face is refused"
    assert win._face_draw is None
    assert _south_faces(win) == 3  # that side's face is split in two


def test_near_the_edge_it_started_on_the_line_follows_the_mouse():
    """Within the edge snap of the edge the line starts on, the snap took the end back to the first point: a line of
    0.00 m that did not move. Now that point is inside the face (or, past the face, not on it)."""
    from postterra_sketchmapper.ui.facetools import line_point_on_face

    wall = box(0, 0, 6, 6)
    assert line_point_on_face(wall, (3.0, 0.0), (3.0, 0.2), 0.4) == ((3.0, 0.2), "inside")  # up from the floor edge
    assert line_point_on_face(wall, (6.0, 3.0), (5.7, 3.0), 0.4) == ((5.7, 3.0), "inside")  # in from a side
    assert line_point_on_face(wall, (6.0, 3.0), (6.3, 3.0), 0.4) == (None, None)  # off the face
    # further along an edge than the snap reaches back is still that edge, as before
    assert line_point_on_face(wall, (0.0, 3.0), (5.8, 3.1), 0.4) == ((6.0, 3.0), "edge")


def test_a_bent_line_stays_on_the_face_its_second_point_is_on(win):
    """Once a point inside a face is down, the line is that face's (it bends there): the other face refuses."""
    win.set_mode("line")
    assert win.click_at(600, 300)
    assert win.click_at(900, 400)  # inside the right face: the line bends there
    assert not win.click_at(300, 400)  # the left face: no
    assert win.click_at(1200, 400)  # the right face's edge: the bent line splits it
    assert _south_faces(win) == 3
