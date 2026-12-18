"""The Angle Dimension as IngeTrazo's Angular Dimension (ui/inge_angledim.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import round_dims as rd
from postterra_sketchmapper.ui import inge_angledim as ia
from test_erase_edges import aim, px


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_the_corner_of_two_edges_and_the_angle_the_mouse_is_in():
    c = ia.corner_of(((0, 0, 0), (4, 0, 0)), ((1, 1, 0), (1, 5, 0)))  # lines meet past the ends, at (1, 0)
    assert np.allclose(c, (1, 0, 0))
    assert ia.corner_of(((0, 0, 0), (4, 0, 0)), ((0, 1, 0), (4, 1.01, 0))) is None  # parallel within 0.5°
    p, q = np.array([5.0, 0, 0]), np.array([1.0, 5, 0])
    for at, deg in (((2, 2, 0), 90.0), ((-1, 1, 0), 90.0), ((2, -1, 0), 90.0)):
        d = ia.placed(c, p, q, at)
        assert rd.angle_degrees(d) == pytest.approx(deg)
        assert np.linalg.norm(np.asarray(d["a"]) - c) == pytest.approx(np.linalg.norm(np.subtract(at, c)))
    slant = np.array([1 + 3.0, 3.0, 0])  # a 45° side: the mouse inside the 45° or the 135° angle
    assert rd.angle_degrees(ia.placed(c, p, slant, (3, 1, 0))) == pytest.approx(45.0)
    assert rd.angle_degrees(ia.placed(c, p, slant, (0, 2, 0))) == pytest.approx(135.0)
    assert ia.placed(c, p, q, c) is None


def test_two_edges_then_the_arc(win):
    prj = win.project
    prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (14, -14, 12), (5, 3, 2))
    win.set_mode("mmangle")
    assert win.tool_actions["mmangle"].shortcut().toString() == "Shift+D"
    assert win._last_hint == "Click an edge, or the vertex of the angle"
    x, y = px(win, (3, 0, 4))  # the top edge of the front wall
    assert win.click_at(x + 1, y + 1)
    assert win._ext_state["ig"] == "edges"
    assert not win.click_at(*px(win, (12, -5, 0)))  # nothing there
    assert "Click a second edge" in win.statusBar().currentMessage()
    n = len(prj.dimensions)
    assert win.click_at(*px(win, (10, 2, 4)))  # the top edge of the right wall: corner (10, 0, 4)
    assert np.allclose(win._ext_state["c"], (10, 0, 4), atol=1e-6)
    assert win.click_at(*px(win, (8.5, 1.5, 4)))  # inside the box's corner: 90°
    d = prj.dimensions[-1]
    assert len(prj.dimensions) == n + 1 and d["kind"] == "angle"
    assert rd.angle_degrees(d) == pytest.approx(90.0, abs=1e-6)
    win.undo()
    assert len(prj.dimensions) == n


def test_points_in_line_are_refused(win, monkeypatch):
    pts = iter([np.zeros(3), np.array([2.0, 0, 0]), np.array([-3.0, 0, 0])])
    monkeypatch.setattr(win, "_mm_point", lambda x, y: next(pts))
    monkeypatch.setattr(win, "_ig_dim_edge", lambda x, y: None)
    win.set_mode("mmangle")
    assert win.click_at(10, 10) and win.click_at(20, 10)
    assert not win.click_at(30, 10)
    assert "in line" in win.statusBar().currentMessage()
