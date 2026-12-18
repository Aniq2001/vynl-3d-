"""Offset outside a face (on the wall round it, or a flat face that stands alone) and lines beside free lines."""
import numpy as np
import pytest

from postterra_sketchmapper import face_make, lines3d, offsets
from test_click_drags import click, move, no_snap, one, win  # noqa: F401
from test_erase_edges import aim, px

L = np.array([[0, 0, 0], [4, 0, 0], [4, 3, 0]], float)


def runs(win):
    return [r for m in lines3d.line_models(win.project) for r in lines3d.runs_of(m)]


def test_a_line_beside_a_bent_line():
    plane = offsets.line_plane(L)
    for d in (0.5, -0.5):
        (P, closed), = offsets.parallel((L, False), plane, d)
        assert not closed and len(P) == 3
        assert offsets.side_distance((L, False), plane, P[0] * 0.5 + P[1] * 0.5) == pytest.approx(d)
        y = 0.5 if plane[3][2] * d > 0 else -0.5
        assert np.allclose(P, [(0, y, 0), (4 - y, y, 0), (4 - y, 3, 0)])
    sq = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], float)
    (P, closed), = offsets.parallel((sq, True), offsets.line_plane(sq), 1.0)
    assert closed and np.allclose(sorted({round(v, 6) for v in P[:, 0]}), [-1, 5])
    with pytest.raises(ValueError):
        offsets.parallel((sq, True), offsets.line_plane(sq), -2.5)
    up = np.array([[0, 0, 0], [0, 0, 3]], float)
    assert abs(offsets.line_plane(up, (0, -1, 0.2))[3][1]) > 0.99


def test_offset_outwards_on_the_wall_round_a_window(win):
    prj = win.project
    b = one(win)
    prj.draw_on_face(b.id, (5, 0, 2), (0, -1, 0), [(4, 0, 1), (6, 0, 1), (6, 0, 3), (4, 0, 3)])
    win._after_model_change()
    aim(win, (5, -18, 4), (5, 0, 2))
    win.set_mode("offset")
    no_snap(win)
    faces = len(prj.building(b.id).solid.faces)
    n = len(prj._undo)
    click(win, px(win, (5.9, 0, 2)))  # by the window's right edge: the edge the distance is from (IngeTrazo's)
    move(win, px(win, (6.5, 0, 2)))
    click(win, px(win, (6.5, 0, 2)))
    s = prj.building(b.id).solid
    assert len(s.faces) == faces + 1 and len(prj._undo) == n + 1 and s.is_closed() and not prj.models
    assert "outwards" in win.statusBar().currentMessage()
    areas = sorted(s.polygon2d(f)[0].area for f in range(len(s.faces)) if s.normal(f)[1] < -0.9)
    assert areas[0] == pytest.approx(4, abs=0.01) and areas[1] == pytest.approx(5, abs=0.15)  # 3 x 3 less 2 x 2
    win.undo()
    click(win, px(win, (5.9, 0, 2)))
    move(win, px(win, (6.5, 0, 2)))
    win._cmd_submit("0.25")  # outside: the typed distance goes that way
    s = prj.building(b.id).solid
    assert sorted(s.polygon2d(f)[0].area for f in range(len(s.faces)) if s.normal(f)[1] < -0.9)[0] == \
        pytest.approx(2.5 * 2.5 - 4)


def test_offset_round_a_roof_makes_a_flat_face(win):
    prj = win.project
    b = one(win)
    aim(win, (5, -18, 22), (5, 2, 2))
    win.set_mode("offset")
    no_snap(win)
    click(win, px(win, (5, 0.3, 4)))  # by the front edge of the roof
    move(win, px(win, (5, -1, 4)))
    click(win, px(win, (5, -1, 4)))
    (m,) = prj.models
    assert face_make.face_of(m)[1].area == pytest.approx(12 * 8 - 60, abs=0.6) and prj.building(b.id).solid is None
    a = px(win, (5, 3, 4))
    click(win, a)
    move(win, px(win, (5, 1, 4)))
    win._cmd_submit("1")  # inside, as before
    assert len(prj.building(b.id).solid.faces) == 7


def test_parallel_lines_by_click_typed_and_double_click(win):
    prj = win.project
    m = lines3d.add_lines(prj, [(L, False)])
    win._after_model_change()
    aim(win, (2, -14, 14), (2, 1, 0))
    win.set_mode("offset")
    no_snap(win)
    n = len(prj._undo)
    click(win, px(win, (2, 0, 0)))
    assert win._lo is not None
    move(win, px(win, (2, -1, 0)))
    click(win, px(win, (2, -1, 0)))
    assert len(prj._undo) == n + 1 and len(runs(win)) == 2 and win._lo is None
    assert runs(win)[1][0][:, 1].min() == pytest.approx(-1, abs=0.05)
    win.undo()
    win._after_model_change(select=[])
    win._set_selection(set(), {m.id})
    click(win, px(win, (2, 0, 0)))
    move(win, px(win, (2, 1, 0)))
    win._cmd_submit("0.5")
    assert runs(win)[1][0][0][1] == pytest.approx(0.5)
    win.undo()
    at = px(win, (2, 0, 0))
    click(win, at)
    click(win, at)  # a double click: 0.5 m again
    assert runs(win)[1][0][0][1] == pytest.approx(0.5)
    win.undo()
    click(win, at)
    win.escape_pressed()
    assert win._lo is None and win.click_mode == "offset" and len(runs(win)) == 1
