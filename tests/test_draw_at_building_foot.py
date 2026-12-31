"""A shape drawn from the foot of a building meets its wall: the click goes where the dot on the edge is shown
(video of 17 December: the new block stood a hand's breadth from the main building)."""
import numpy as np
import pytest
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, box

from postterra_sketchmapper import gui


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.show_ground.setChecked(True)  # off at the start: these tests look at it
    yield w
    w._may_close = lambda *a: True
    w.close()


def screen(w, p):
    return gui._world_to_display(w.plotter, tuple(float(v) for v in p))


def south(b):
    P = np.asarray(b.polygon.exterior.coords)[:, :2]
    return min(zip(P[:-1], P[1:]), key=lambda e: (e[0] + e[1])[1])


def scene(w, base_z):
    b = w.project.add_building(rotate(box(0.013, 0.027, 20, 24), 21.3, origin=(0, 0)), 6.0)
    b.base_z = base_z
    w.project._rebuild()
    w._after_model_change(select=[])
    a, c = south(b)
    m = (a + c) / 2
    w.plotter.ren_win.SetSize(1400, 900)
    cam = w.plotter.camera  # (the first use of it sets a view of its own)
    cam.SetPosition(m[0] + 3, m[1] - 14, 16)
    cam.SetFocalPoint(m[0], m[1], 0)
    cam.SetViewUp(0, 0, 1)
    w.plotter.renderer.ResetCameraClippingRange()
    w.plotter.render()
    return b, a, c


@pytest.mark.parametrize("base_z", [0.0, 0.12, 0.4])
def test_a_turned_rectangle_from_the_foot_of_a_turned_building_touches_its_wall(win, base_z):
    b, a, c = scene(win, base_z)
    edge = LineString([a, c])
    win.set_mode("rrect")
    x, y = screen(win, (*(a + (c - a) * 0.22), base_z))
    p = win._plan_point(x, y - 2)
    assert edge.distance(Point(p[:2])) < 1e-6
    assert win._rrect_click(x, y - 2)
    x, y = screen(win, (*(a + (c - a) * 0.62), base_z))
    assert win._rrect_click(x, y - 2)
    out = np.array([c[1] - a[1], a[0] - c[0]]) / np.linalg.norm(c - a)  # away from the building
    win._rrect_point(np.array([*((a + c) / 2 + 4.0 * out), 0.0]))
    new = win.project.buildings[-1]
    assert len(win.project.buildings) == 2
    assert new.id != b.id and new.polygon.distance(b.polygon) < 1e-6
    assert new.polygon.intersection(b.polygon.buffer(0.001)).length > 10.0  # along the whole side, no wedge


def test_the_square_rectangle_and_the_line_start_on_the_edge_too(win):
    b, a, c = scene(win, 0.12)
    edge = LineString([a, c])
    x, y = screen(win, (*(a + (c - a) * 0.22), 0.12))
    for tool in ("rect", "poly"):
        win.set_mode(tool)
        assert edge.distance(Point(win._cad_point_at(x, y - 2)[:2])) < 1e-6


def test_a_roof_edge_far_above_the_ground_does_not_pull_a_point_on_the_ground(win):
    b, a, c = scene(win, 0.0)
    win.set_mode("rect")
    x, y = screen(win, (*(a + (c - a) * 0.22), 6.0))
    g = win._ground_point(x, y)
    p = win._cad_point_at(x, y)
    assert g is None or np.linalg.norm(np.asarray(p[:2]) - g[:2]) < 0.5


def test_nothing_shows_under_a_new_block(win):
    """The ground is drawn right at the buildings' feet, behind what lies on it."""
    scene(win, 0.12)
    win.project.add_building(box(40, 0, 45, 5), 3.0)
    win._after_model_change(select=[])
    low = min(b.base_z for b in win.project.buildings)
    for name in ("ground", "grid"):
        z = win.plotter.actors[name].GetBounds()[4:]
        assert low - 0.002 <= z[0] <= z[1] <= low


def test_a_new_block_goes_down_to_the_lower_building_it_touches(win):
    prj = win.project
    prj.add_building(box(0, 0, 10, 10), 5.0, base_z=-0.4)
    assert prj._foot_z(box(10, 0, 14, 4), 0.0) == -0.4  # touching: down to its foot
    assert prj._foot_z(box(12, 0, 14, 4), 0.0) == 0.0  # apart: its own ground
    assert prj._foot_z(box(10, 0, 14, 4), 5.0) == 5.0  # a floor up: not pulled down to the street
