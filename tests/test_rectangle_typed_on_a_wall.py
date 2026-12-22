"""A typed size on a wall goes the way the mouse went, as it does on the ground (the owner's video of 22 December: from
the wall's bottom right corner "5,21" always went right, off the wall, and nothing was drawn; the wall beside it, from
its bottom left corner, took it)."""
import numpy as np
import pytest

from test_rectangle_from_an_edge import drawn, scene, screen, win  # noqa: F401

L, R, Y, TOP = 0.013, 14.45, 0.027, 4.8  # the front wall


@pytest.mark.parametrize("x, z, mx, mz, want", [
    (L, 0, 3, 3, (L, 0, L + 3, 2)),  # from each corner of the wall, the mouse inside it
    (R, 0, 10, 3, (R - 3, 0, R, 2)),
    (L, TOP, 3, 2, (L, TOP - 2, L + 3, TOP)),
    (R, TOP, 10, 2, (R - 3, TOP - 2, R, TOP)),
    (7, 2.5, 4, 1, (4, .5, 7, 2.5)),  # from its middle, down and to the left
])
def test_a_typed_size_goes_towards_the_mouse(win, x, z, mx, mz, want):  # noqa: F811
    b = scene(win)
    assert win._rect_click(*screen(win, (x, Y, z)))
    win._update_preview(*screen(win, (mx, Y, mz)))
    assert win._face_draw is not None
    win._cmd_submit("3,2")
    assert win._face_draw is None
    assert drawn(win, b) == pytest.approx(want, abs=.03)


@pytest.mark.parametrize("wall, start, mouse", [
    (0, (14.45, 0.027, 0), (13, 0.027, 3)),  # the front wall and the one beside it, both from the corner they share
    (1, (14.45, 0.027, 0), (14.45, 2, 3)),
])
def test_both_walls_of_a_corner_take_it(win, wall, start, mouse):  # noqa: F811
    b = scene(win)
    cam = win.plotter.camera
    cam.SetPosition(34, -20, 12)
    cam.SetFocalPoint(13, 3, 1.5)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    assert win._rect_click(*screen(win, start))
    win._update_preview(*screen(win, mouse))
    win._cmd_submit("5,4")
    s = win.project.view_solid(b.id)
    n = [(0, -1), (1, 0)][wall]
    on = [s.vertices[s.faces[f][0]] for f in range(len(s.faces)) if np.dot(s.normal(f)[:2], n) > .9]
    assert len(on) == 2
    r = min(on, key=lambda r: np.ptp(r[:, 1 - (wall == 0)]))
    assert np.ptp(r[:, wall]) == pytest.approx(5, abs=1e-6) and np.ptp(r[:, 2]) == pytest.approx(4, abs=1e-6)


def test_where_there_is_no_room_it_goes_the_other_way(win):  # noqa: F811
    """The mouse on its way to the command line, or not moved yet, does not lose the rectangle."""
    b = scene(win)
    assert win._rect_click(*screen(win, (R, Y, 0)))
    win._cmd_submit("3,2")  # the mouse was not moved
    assert drawn(win, b) == pytest.approx((R - 3, 0, R, 2), abs=.03)


def test_a_minus_turns_it_round(win):  # noqa: F811
    b = scene(win)
    assert win._rect_click(*screen(win, (7, Y, 2.5)))
    win._update_preview(*screen(win, (4, Y, 1)))
    win._cmd_submit("-3,2")
    assert drawn(win, b) == pytest.approx((7, .5, 10, 2.5), abs=.03)
