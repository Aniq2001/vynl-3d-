"""Shapes on a plane an arrow key chooses, flat faces with New height 0, the 2 Point Arc, the Line's Up and Down."""
import numpy as np
import pytest
from PySide6.QtCore import Qt

from postterra_sketchmapper import face_make, lines3d
from postterra_sketchmapper.ui.arc_two import bow_arc, bow_of_radius, tangent_bow
from test_click_drags import click, move, no_snap, one, win  # noqa: F401
from test_erase_edges import aim, px

Z = (0, 0, 1)


def faces(win):
    return [face_make.face_of(m) for m in win.project.models if face_make.face_of(m) is not None]


def runs(win):
    return [r for m in lines3d.line_models(win.project) for r in lines3d.runs_of(m)]


def test_the_bow_of_an_arc():
    line, r = bow_arc((0, 0, 0), (4, 0, 0), 2.0, Z)
    assert r == pytest.approx(2) and np.allclose(line[0], 0) and np.allclose(line[-1], (4, 0, 0))
    assert line[len(line) // 2][1] == pytest.approx(2, abs=0.05)  # to the left of a-b
    assert bow_arc((0, 0, 0), (4, 0, 0), 0.0, Z) is None
    assert bow_of_radius(6, 5) == pytest.approx(1) and bow_of_radius(6, 5, True) == pytest.approx(9)
    with pytest.raises(ValueError):
        bow_of_radius(6, 2)
    h = tangent_bow((0, 0, 0), (4, 0, 0), (0, 1, 0), Z)
    assert h == pytest.approx(2)  # leaving square to the line: half a circle
    line, _r = bow_arc((0, 0, 0), (4, 0, 0), tangent_bow((0, 0, 0), (4, 0, 0), (1, -1, 0), Z), Z, 200)
    way = line[1] - line[0]
    assert np.allclose(way / np.linalg.norm(way), np.array([1, -1, 0]) / 2 ** 0.5, atol=0.02)
    assert tangent_bow((0, 0, 0), (4, 0, 0), (1, 0, 0), Z) is None


def test_an_arrow_key_stands_a_rectangle_up_as_a_face(win):
    prj = win.project
    aim(win, (4, -20, 10), (4, 0, 2))
    win.set_mode("rect")
    no_snap(win)
    assert win.arrow_lock(Qt.Key_Left) and "green" in win.statusBar().currentMessage()
    n = len(prj._undo)
    click(win, px(win, (1, 0, 0)))
    move(win, px(win, (5, 0, 3)))
    click(win, px(win, (5, 0, 3)))
    assert not prj.buildings and len(prj._undo) == n + 1
    (plane, poly), = faces(win)
    assert poly.area == pytest.approx(12, abs=0.3) and abs(abs(plane.n[1]) - 1) < 1e-6
    click(win, px(win, (1, 0, 5)))  # the plane stays for the next one
    move(win, px(win, (3, 0, 6)))
    win._cmd_submit("2,1")
    assert len(faces(win)) == 2 and faces(win)[1][1].area == pytest.approx(2)
    click(win, px(win, (1, 0, 0)))
    win.escape_pressed()
    assert win._pd is None and win.click_mode == "rect"
    win.arrow_lock(Qt.Key_Down)
    assert win._pd_axis is None


def test_circle_polygon_and_arcs_on_a_chosen_plane(win):
    aim(win, (-20, 4, 10), (0, 4, 2))
    win.set_mode("circle")
    no_snap(win)
    win.arrow_lock(Qt.Key_Right)
    click(win, px(win, (0, 3, 3)))
    move(win, px(win, (0, 4, 3)))
    win._cmd_submit("2")
    assert faces(win)[0][1].area == pytest.approx(np.pi * 4, rel=0.03)
    assert abs(abs(faces(win)[0][0].n[0]) - 1) < 1e-6
    win.set_mode("ngon")
    assert win._pd_axis is None  # another tool starts afresh
    win.arrow_lock(Qt.Key_Right)
    click(win, px(win, (0, 9, 3)))
    move(win, px(win, (0, 10, 3)))
    click(win, px(win, (0, 10, 3)))
    assert len(faces(win)[1][1].exterior.coords) == 7
    win.set_mode("arc3")
    win.arrow_lock(Qt.Key_Right)
    for p in ((0, 12, 0), (0, 14, 2), (0, 16, 0)):
        move(win, px(win, p))
        click(win, px(win, p))
    (P, closed), = runs(win)
    assert not closed and np.allclose(P[:, 0], 0, atol=0.05) and np.ptp(P[:, 0]) < 1e-9 and P[:, 2].max() == pytest.approx(2, abs=0.1)


def test_new_height_0_makes_a_flat_face(win):
    from shapely.geometry import box

    prj = win.project
    win.new_h.setValue(0)
    assert win.new_h.value() == 0 and win.shapes_panel.height_box.value() == 0
    n = len(prj._undo)
    assert win._create_building(box(0, 0, 4, 3))
    (plane, poly), = faces(win)
    assert not prj.buildings and poly.area == pytest.approx(12) and len(prj._undo) == n + 1
    assert np.allclose(plane.n, Z) or np.allclose(plane.n, (0, 0, -1))
    assert win._create_building(box(10, 0, 20, 10).difference(box(12, 2, 18, 8)))
    assert faces(win)[1][1].area == pytest.approx(64)
    win.new_h.setValue(6)
    assert win._create_building(box(30, 0, 34, 3)) and prj.buildings[0].height == pytest.approx(6)


def test_two_point_arc_on_the_ground_and_typed(win):
    prj = win.project
    aim(win, (5, -14, 14), (5, 0, 0))
    win.lts_actions["arc2"].trigger()
    no_snap(win)
    assert win.click_mode == "arc2"
    click(win, px(win, (0, 0, 0)))
    move(win, px(win, (6, 0, 0)))
    click(win, px(win, (6, 0, 0)))
    move(win, px(win, (3, 1, 0)))
    n = len(prj._undo)
    click(win, px(win, (3, 1, 0)))
    (P, closed), = runs(win)
    assert len(prj._undo) == n + 1 and not closed
    assert P[:, 1].max() == pytest.approx(1, abs=0.05) and win._arc2_radius == pytest.approx(5, abs=0.2)
    win.undo()
    for text, high in (("2", 2.0), ("5r", 1.0)):
        click(win, px(win, (0, 0, 0)))
        move(win, px(win, (6, 0, 0)))
        click(win, px(win, (6, 0, 0)))
        move(win, px(win, (3, 1.2, 0)))
        win._cmd_submit("12s")
        win._cmd_submit(text)
        (P, _c), = runs(win)
        assert P[:, 1].max() == pytest.approx(high, abs=0.1) and len(P) == 13
        win.undo()
    click(win, px(win, (0, 0, 0)))
    move(win, px(win, (6, 0, 0)))
    click(win, px(win, (6, 0, 0)))
    win._cmd_submit("2r")
    assert "must be at least 3.0" in win.statusBar().currentMessage() and not runs(win)


def test_two_point_arc_runs_on_smoothly_and_rounds_a_corner(win):
    prj = win.project
    lines3d.add_lines(prj, [(np.array([[0, -4, 0], [0, 0, 0]], float), False)])
    lines3d.add_lines(prj, [(np.array([[10, 0, 0], [14, 0, 0], [14, 4, 0]], float), False)])
    win._after_model_change()
    win.osnap_on = True
    aim(win, (6, -16, 18), (6, 0, 0))
    win.set_mode("arc2")
    no_snap(win)
    click(win, px(win, (0, 0, 0)))
    move(win, px(win, (4, 0, 0)))
    click(win, px(win, (4, 0, 0)))
    move(win, px(win, (2, 1.9, 0)))
    assert win._pd["tangent"] and win._pd["h"] == pytest.approx(2, abs=0.01)  # (half a circle)
    win.escape_pressed()
    at = px(win, (14, 0, 0))
    click(win, at)
    click(win, at)  # no arc drawn yet: it asks for the radius
    assert "Type the radius" in win.statusBar().currentMessage()
    win._cmd_submit("1")
    (P, _c), = [r for r in runs(win) if r[0][:, 0].max() > 9]
    assert len(P) > 4 and np.min(np.linalg.norm(P - (14, 0, 0), axis=1)) > 0.3
    assert win._arc2_radius == 1


def test_two_point_arc_splits_a_wall(win):
    b = one(win)
    aim(win, (5, -18, 4), (5, 0, 2))
    win.set_mode("arc2")
    no_snap(win)
    n = len(win.project._undo)
    for p in ((3, 0, 0), (7, 0, 0), (5, 0, 2)):
        move(win, px(win, p))
        click(win, px(win, p))
    s = win.project.building(b.id).solid
    assert s is not None and len(s.faces) == 7 and len(win.project._undo) == n + 1


def test_up_in_line_goes_straight_up(win):
    prj = win.project
    aim(win, (4, -20, 10), (4, 0, 2))
    win.set_mode("line")
    no_snap(win)
    assert win.arrow_lock(Qt.Key_Up) and win.click_mode == "line"  # no first point yet: it says so
    click(win, px(win, (2, 0, 0)))
    win.arrow_lock(Qt.Key_Up)
    assert win.click_mode == "line" and win._il["lock"] == "z"  # one Line tool, held on blue (ui/inge_line.py)
    move(win, px(win, (2, 0, 3)))
    win._cmd_submit("3")
    assert np.allclose(win._il["pts"], [(2, 0, 0), (2, 0, 3)], atol=0.05)
    win.escape_pressed()
    assert len(runs(win)) == 1 and not prj.buildings


def test_up_and_down_hold_a_line_on_a_wall(win):
    one(win)
    aim(win, (5, -18, 4), (5, 0, 2))
    win.set_mode("line")
    no_snap(win)
    click(win, px(win, (3, 0, 0)))
    assert win._face_draw is not None
    win.arrow_lock(Qt.Key_Up)
    assert win.click_mode == "line"
    move(win, px(win, (4, 0, 2)))
    win._cmd_submit("1.5")
    assert np.allclose(win._face_draw["path"][-1], (3, 0, 1.5), atol=0.05)
    move(win, px(win, (5, 0, 4)))  # the top edge of the wall
    win.arrow_lock(Qt.Key_Down)
    assert "Parallel" in win.statusBar().currentMessage()
    move(win, px(win, (6, 0, 2.5)))
    click(win, px(win, (6, 0, 2.5)))
    assert np.allclose(win._face_draw["path"][-1], (6, 0, 1.5), atol=0.06)


def test_down_in_line_follows_an_edge_on_the_ground(win):
    from shapely.geometry import Polygon

    prj = win.project
    prj.add_building(Polygon([(0, 4), (6, 6), (4, 12), (-2, 10)]), 3.0)
    win._after_model_change()
    aim(win, (4, -16, 20), (4, 0, 0))
    win.set_mode("line")
    no_snap(win)
    click(win, px(win, (1, -3, 0)))
    move(win, px(win, (3, 5, 0)))
    win.arrow_lock(Qt.Key_Down)
    assert "Parallel" in win.statusBar().currentMessage()
    click(win, px(win, (7, -2, 0)))
    d = np.subtract(win._il["pts"][-1], win._il["pts"][0])[:2]  # (the ground Line: ui/inge_line.py)
    assert abs(d[0] * 2 - d[1] * 6) / np.hypot(*d) < 0.02
