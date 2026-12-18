"""Move on an edge or a corner of a building takes it any way; shapes that would cross themselves are refused."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import edge_moves
from postterra_sketchmapper.solid import FaceError, Solid
from test_click_drags import click, event, move, no_snap, one, win  # noqa: F401
from test_erase_edges import aim, px


def drag(win, a, b):
    event(win, "LeftButtonPressEvent", a)
    move(win, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    move(win, b)
    event(win, "LeftButtonReleaseEvent", b)
    if win._drag_held():  # IngeTrazo's Move: letting go keeps it on the mouse, the next click puts it down
        event(win, "LeftButtonPressEvent", b)
        event(win, "LeftButtonReleaseEvent", b)


def verts(win, bid):
    from postterra_sketchmapper.project import _solid_of

    return _solid_of(win.project.building(bid)).vertices


def has(V, p, tol=0.06):
    return bool(np.min(np.linalg.norm(V - np.asarray(p, float), axis=1)) < tol)


def test_the_engine_refuses_a_shape_that_crosses_itself():
    s = Solid.from_prism(box(0, 0, 10, 6), 0.0, 4.0)
    top = [i for i, v in enumerate(s.vertices) if v[0] < 1e-6 and v[2] > 1]
    out = edge_moves.moved(s, top, (2, 0, 1))
    assert out.volume() != pytest.approx(s.volume()) and edge_moves.crossings(out, out.vertices[top]) == 0
    with pytest.raises(FaceError):
        edge_moves.moved(s, top, (0, 0, -9))
    with pytest.raises(FaceError):
        edge_moves.moved(s, top, (14, 0, 0))
    el = Solid.from_prism(box(0, 0, 10, 10).difference(box(4, 4, 10, 10)), 0.0, 3.0)
    ids = [i for i, v in enumerate(el.vertices) if abs(v[0] - 4) < 1e-6 and abs(v[1] - 4) < 1e-6]
    assert edge_moves.moved(el, ids, (1, 1, 0)).volume() > 0
    with pytest.raises(FaceError):  # the inner corner through the outer wall
        edge_moves.moved(el, ids, (-6, 0, 0))


def test_a_wall_top_of_a_plain_block_goes_up_and_sideways(win):
    prj = win.project
    b = one(win)
    aim(win, (5, -18, 16), (5, 2, 2))
    win.set_mode("movebld")
    no_snap(win)
    n = len(prj._undo)
    a = px(win, (5, 0, 4))
    drag(win, a, px(win, (5, 0, 6)))
    assert has(verts(win, b.id), (0, 0, 6)) and has(verts(win, b.id), (0, 6, 4)) and len(prj._undo) == n + 1
    assert "raised" in win.statusBar().currentMessage()
    win._cmd_submit("3")
    assert has(verts(win, b.id), (0, 0, 7), 1e-6) and len(prj._undo) == n + 1
    win._cmd_submit("-1")
    assert has(verts(win, b.id), (0, 0, 3), 1e-6)
    win.undo()
    assert has(verts(win, b.id), (0, 0, 4), 1e-6) and len(prj._undo) == n
    win._after_model_change(select=[])
    drag(win, a, px(win, (6.5, 1, 4)))  # level, both ways at once
    assert has(verts(win, b.id), (1.5, 1, 4)) and has(verts(win, b.id), (0, 0, 0))
    win.undo()
    win._after_model_change(select=[])
    event(win, "LeftButtonPressEvent", a)
    move(win, px(win, (6.5, 1, 4)))
    win.arrow_lock(Qt.Key_Right)
    move(win, px(win, (7, 1, 4)))
    event(win, "LeftButtonReleaseEvent", px(win, (7, 1, 4)))
    event(win, "LeftButtonPressEvent", px(win, (7, 1, 4)))  # IngeTrazo's Move: the next click puts it down
    event(win, "LeftButtonReleaseEvent", px(win, (7, 1, 4)))
    V = verts(win, b.id)
    assert has(V, (2, 0, 4), 0.3) and np.isclose(V[:, 1].min(), 0) and "red" in win.statusBar().currentMessage()


def test_a_corner_on_the_ground_stays_on_it_and_a_selected_block_moves_whole(win):
    prj = win.project
    b = one(win)
    aim(win, (3, -22, 22), (3, 2, 0))
    win.set_mode("movebld")
    no_snap(win)
    drag(win, px(win, (0, 0, 0)), px(win, (-2, -1, 0)))
    V = verts(win, b.id)
    assert has(V, (-2, -1, 0)) and has(V, (0, 0, 4)) and np.isclose(V[:, 2].min(), 0)
    win.undo()
    win.pick_selection([b.id]) if hasattr(win, "pick_selection") else win._after_model_change(select=[b.id])
    assert b.id in win._selection()[0]
    drag(win, px(win, (5, 0, 4)), px(win, (7, 0, 4)))
    assert prj.building(b.id).solid is None and prj.building(b.id).polygon.bounds[0] == pytest.approx(2, abs=0.1)


def test_two_clicks_esc_and_going_too_far(win):
    prj = win.project
    b = one(win)
    aim(win, (5, -18, 16), (5, 2, 2))
    win.set_mode("movebld")
    no_snap(win)
    n = len(prj._undo)
    a = px(win, (5, 0, 4))
    click(win, a)
    move(win, px(win, (5, 0, 5)))
    assert has(verts(win, b.id), (0, 0, 5))
    win.escape_pressed()
    assert prj.building(b.id).solid is None and len(prj._undo) == n
    click(win, a)
    move(win, px(win, (5, 0, 5)))
    move(win, px(win, (5, 0, -3)))
    assert "pass through" in win.statusBar().currentMessage()
    move(win, px(win, (5, 0, 5.5)))
    click(win, px(win, (5, 0, 5.5)))
    assert has(verts(win, b.id), (10, 0, 5.5)) and len(prj._undo) == n + 1 and win._drag is None
