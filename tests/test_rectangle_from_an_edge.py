"""A rectangle started at the foot of a wall goes where the mouse is, the wall or the ground, and sits right on the
wall's edge with no thin strip left under it (video of 17 December, 08:26)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import gui


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def screen(w, p):
    return gui._world_to_display(w.plotter, tuple(float(v) for v in p))


def scene(w, height=4.8):
    b = w.project.add_building(box(0.013, 0.027, 14.45, 31.5), height)
    w._after_model_change(select=[])
    w.plotter.ren_win.SetSize(1400, 900)
    cam = w.plotter.camera  # (the first use of it sets a view of its own)
    cam.SetPosition(10, -14, 9)
    cam.SetFocalPoint(6, 0, 1.5)
    cam.SetViewUp(0, 0, 1)
    w.plotter.renderer.ResetCameraClippingRange()
    w.plotter.render()
    w.set_mode("rect")
    return b


def drawn(w, b):
    """(x0, z0, x1, z1) of the smallest face on the front wall."""
    s = w.project.view_solid(b.id)
    front = [s.vertices[s.faces[f][0]] for f in range(len(s.faces)) if s.normal(f)[1] < -0.9]
    assert len(front) == 2, f"{len(front)} faces on the wall: a strip was left"
    r = min(front, key=lambda r: np.ptp(r[:, 0]) * np.ptp(r[:, 2]))
    return r[:, 0].min(), r[:, 2].min(), r[:, 0].max(), r[:, 2].max()


@pytest.mark.parametrize("dy", [0, 3, 7])
def test_a_rectangle_from_just_above_the_foot_sits_on_the_foot(win, dy):
    b = scene(win)
    x, y = screen(win, (3, 0.027, 0))
    assert win._rect_click(x, y + dy)
    assert win._rect_click(*screen(win, (6, 0.027, 3)))
    x0, z0, x1, z1 = drawn(win, b)
    assert z0 == pytest.approx(0, abs=1e-6) and 2 < z1 < 4 and 2 < x1 - x0 < 4


def test_a_rectangle_from_the_foot_goes_over_the_ground_with_the_mouse(win):
    b = scene(win)
    x, y = screen(win, (3, 0.027, 0))
    assert win._rect_click(x, y + 3)
    win._update_preview(*screen(win, (6, 0.027, 3)))
    assert win._face_draw is not None  # on the wall
    win._update_preview(*screen(win, (8, -4, 0)))
    assert win._face_draw is None and len(win._draw_pts) == 1  # over the ground
    win._update_preview(*screen(win, (6, 0.027, 3)))
    assert win._face_draw is not None and not win._draw_pts  # and back
    n = len(win.project.models)
    assert win._rect_click(*screen(win, (8, -4, 0)))
    assert len(win.project.models) == n + 1 and win.project.building(b.id).solid is None
    lo, hi = win.project.models[-1].bounds()
    assert hi[1] == pytest.approx(0.027, abs=1e-6) and lo[1] == pytest.approx(-4, abs=0.1)
    assert hi[0] - lo[0] == pytest.approx(5, abs=0.2)


def test_a_selected_flat_shape_is_marked_by_its_own_sides_not_a_box(win):
    scene(win)
    win._rect_xy((20, -9))
    win._rect_xy((25, -5))
    m = win.project.models[-1]
    win._set_selection(set(), {m.id})
    z = win.plotter.actors["model_highlight"].GetBounds()[4:]
    assert z[1] - z[0] < 1e-6


def test_a_side_near_the_top_goes_on_it_and_none_goes_past_the_wall(win):
    b = scene(win)
    win._rect_click(*screen(win, (3, 0.027, 1.5)))  # in the middle of the wall
    win._rect_click(*screen(win, (6, -4, 0)))  # the mouse past its foot: down to the foot
    assert drawn(win, b)[1] == pytest.approx(0, abs=1e-6)
    win.undo()
    win._rect_click(*screen(win, (3, 0.027, 1.5)))
    x, y = screen(win, (6, 0.027, 4.8))
    win._rect_click(x, y - 5)
    assert drawn(win, b)[3] == pytest.approx(4.8, abs=1e-6)


def test_a_rectangle_from_the_top_edge_goes_on_the_roof_or_the_wall(win):
    b = scene(win, 3.0)
    x, y = screen(win, (3, 0.027, 3))
    win._rect_click(x, y - 3)
    win._update_preview(*screen(win, (6, 4, 3)))
    assert win._face_draw["normal"][2] > 0.9
    win._update_preview(*screen(win, (6, 0.027, 1)))
    assert win._face_draw["normal"][1] < -0.9
    assert b.id == win._face_draw["bid"]
