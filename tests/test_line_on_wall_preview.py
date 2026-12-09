"""Drawing on a wall with Line (and Rectangle on a face): the line under way follows the mouse, as in SketchUp, so you
see where the next click will land. It only moved on a click before: the mouse moves never reached it.

The real window, with its 3D view mapped as in tests/test_ui_cut.py (off screen the view has no size to pick in):
(x, y) px -> (x / 100, 0, y / 100) m on the south wall."""
import numpy as np
import pytest
from shapely.geometry import box

SOUTH = (0.0, -1.0, 0.0)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.solid import Solid

    w = gui.MainWindow()
    w.synchronous = True
    b = w.project.add_building(box(0, 0, 12, 7.2), 6.0)  # the south wall: 12 m wide, 6 m high, on y = 0
    w.render_model()
    s = Solid.from_prism(b.polygon, b.base_z, b.roof_z)

    def at(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0])

    def face_under(x, y):
        f = s.face_at(at(x, y), SOUTH)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": at(x, y), "normal": s.normal(f)}

    w._face_under = face_under
    w._on_face_plane = lambda x, y, fd: at(x, y)
    w._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at(x, y), "normal": np.array(SOUTH)}
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))  # no snap step: the points land where the mouse is
    yield w
    w._may_close = lambda: True
    w.close()


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


def _move(win, x, y):
    win._on_mouse_move(_Mouse(x, y), "MouseMoveEvent")


def _preview_points(win):
    actor = win.plotter.actors.get("preview")
    assert actor is not None, "no line is drawn while drawing"
    return np.asarray(actor.GetMapper().GetInput().points)


def test_the_line_under_way_follows_the_mouse(win):
    win.set_mode("line")
    assert win.click_at(300, 0)  # on the wall's bottom edge, 3 m along
    assert win._face_draw is not None
    _move(win, 300, 220)  # straight up the wall
    assert np.allclose(_preview_points(win)[-1][[0, 2]], (3.0, 2.2), atol=0.01)
    _move(win, 520, 240)  # then across
    assert np.allclose(_preview_points(win)[-1][[0, 2]], (5.2, 2.4), atol=0.01)


def test_a_rectangle_on_a_wall_follows_the_mouse(win):
    win.set_mode("rect")
    assert win.click_at(200, 100)
    assert win._face_draw is not None
    _move(win, 400, 300)
    pts = _preview_points(win)[:, [0, 2]]
    assert np.allclose(pts.min(0), (2.0, 1.0), atol=0.01) and np.allclose(pts.max(0), (4.0, 3.0), atol=0.01)
