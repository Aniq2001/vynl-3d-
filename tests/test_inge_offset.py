"""Offset on a face as IngeTrazo's (ui/inge_offset.py)."""
import numpy as np
import pytest

from test_click_drags import click, move, no_snap, one, win  # noqa: F401
from test_erase_edges import aim, px


def front_areas(prj, bid):
    s = prj.building(bid).solid
    return sorted(s.polygon2d(f)[0].area for f in range(len(s.faces)) if s.normal(f)[1] < -0.9)


def has(areas, a, tol=0.05):
    return any(abs(v - a) < tol for v in areas)


def test_the_distance_is_from_the_clicked_edge_and_shows_its_marks(win):
    prj = win.project
    b = one(win)
    aim(win, (5, -18, 4), (5, 0, 2))
    win.set_mode("offset")
    no_snap(win)
    move(win, px(win, (5, 0, 0.3)))
    assert "ig_off_ref" in win.plotter.actors  # the reference edge before the click
    n = len(prj._undo)
    click(win, px(win, (5, 0, 0.3)))  # by the bottom edge of the front wall
    assert win._face_draw is not None and win._face_draw["ig_ref"] is not None
    move(win, px(win, (9.5, 0, 1.5)))  # 1.5 m above the bottom edge (only 0.5 m from the right one)
    assert {"ig_off_ref", "ig_off_dash", "ig_off_dot"} <= set(win.plotter.actors)
    fd = win._face_draw
    assert win._offset_distance(fd, win._on_face_plane(*px(win, (9.5, 0, 1.5)), fd)) == pytest.approx(1.5, abs=0.03)
    click(win, px(win, (9.5, 0, 1.5)))
    assert len(prj._undo) == n + 1
    assert has(front_areas(prj, b.id), 7 * 1, 0.25)  # 10 x 4 less 1.5 all round (to a pixel)
    assert not {"ig_off_dash", "ig_off_dot"} & set(win.plotter.actors)


def test_a_click_on_the_edge_does_nothing_and_no_double_click_repeat(win):
    prj = win.project
    one(win)
    aim(win, (5, -18, 4), (5, 0, 2))
    win.set_mode("offset")
    no_snap(win)
    n = len(prj._undo)
    a = px(win, (5, 0, 0.3))
    click(win, a)
    win._on_face_plane = lambda x, y, fd: np.array([5.0, 0.0, 0.0])  # right on the edge's line: 0, still moving
    click(win, px(win, (5, 0, 0.0)))
    assert win._face_draw is not None and len(prj._undo) == n
    win.escape_pressed()
    assert win._face_draw is None and len(prj._undo) == n


def test_typed_goes_the_way_of_the_mouse_and_a_retype_makes_it_again_in_one_step(win):
    prj = win.project
    b = one(win)
    aim(win, (5, -18, 4), (5, 0, 2))
    win.set_mode("offset")
    no_snap(win)
    n = len(prj._undo)
    click(win, px(win, (5, 0, 0.3)))
    move(win, px(win, (5, 0, 1.2)))
    win._cmd_submit("0.5")
    assert len(prj._undo) == n + 1 and has(front_areas(prj, b.id), 9 * 3)
    win._cmd_submit("1")  # straight after: made again at 1 m, still one step
    assert len(prj._undo) == n + 1 and has(front_areas(prj, b.id), 8 * 2)
    win.undo()
    assert prj.building(b.id).solid is None  # the plain block again
