"""Rectangles that move and turn freely: a shape drawn flat on a wall or roof moves and turns on that face afterwards
(drawnshape.py, Project.move_drawn, Move / Rotate in ui/freerect.py), and Rectangle (R) draws turned rectangles
after Tab."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import drawnshape as ds
from postterra_sketchmapper.solid import FaceError, Solid

FRONT = np.array([0.0, -1.0, 0.0])  # the block's front wall (y = 0) looks this way
WINDOW = [(2, 0, 2), (4, 0, 2), (4, 0, 4), (2, 0, 4)]  # a 2 x 2 m rectangle on it, its middle at x 3, z 3


def _block_with_window():
    s = Solid.from_prism(box(0, 0, 10, 4), 0.0, 6.0)
    s = s.draw_on_face(s.face_at((5, 0, 3), FRONT), WINDOW)
    return s, s.face_at((3, 0, 3), FRONT)


def _corners(s, at, n=FRONT):
    f = s.face_at(at, n)
    return np.round(s.loop_points(f), 6)


# ---------------------------------------------------------------------------------------------- which faces are shapes
def test_a_rectangle_on_a_wall_is_a_shape_the_wall_round_it_is_not():
    s, g = _block_with_window()
    assert ds.is_drawn_shape(s, g)
    assert not ds.is_drawn_shape(s, s.face_at((8, 0, 3), FRONT))  # the wall round it
    assert not ds.is_drawn_shape(s, s.face_at((5, 2, 6), (0, 0, 1)))  # the roof: nothing drawn on it


def test_a_band_split_off_by_one_line_is_not_a_shape():
    s = Solid.from_prism(box(0, 0, 10, 4), 0.0, 6.0).cut_walls(3.0)
    assert not ds.is_drawn_shape(s, s.face_at((5, 0, 4), FRONT))
    assert not ds.is_drawn_shape(s, s.face_at((5, 0, 1), FRONT))


def test_a_pushed_rectangle_is_part_of_the_building_not_a_shape():
    s, g = _block_with_window()
    s = s.push_pull(g, -0.3)  # pushed in: a recess
    f = s.face_at((3, 0.3, 3), FRONT)
    assert f is not None and not ds.is_drawn_shape(s, f)
    with pytest.raises(FaceError, match="Push/Pull"):
        ds.move_drawn(s, f, (1, 0, 0))


# ---------------------------------------------------------------------------------------------- moving and turning
def test_moved_along_the_wall_the_wall_heals_and_stays_closed():
    s, g = _block_with_window()
    out = ds.move_drawn(s, g, (3.0, 0.0, 0.5))
    assert out.is_closed() and out.volume() == pytest.approx(s.volume())
    g2 = out.face_at((6, 0, 3.5), FRONT)
    assert ds.is_drawn_shape(out, g2) and out.area(g2) == pytest.approx(4.0)
    xz = _corners(out, (6, 0, 3.5))[:, [0, 2]]
    assert sorted(map(tuple, xz)) == [(5, 2.5), (5, 4.5), (7, 2.5), (7, 4.5)]
    wall = out.face_at((3, 0, 3), FRONT)  # where it was: the wall again
    assert wall != g2 and out.area(wall) == pytest.approx(60.0 - 4.0)
    assert len(out.faces) == len(s.faces)


def test_turned_about_its_middle_keeps_its_size():
    s, g = _block_with_window()
    out = ds.move_drawn(s, g, angle=30.0)
    assert out.is_closed()
    g2 = out.face_at((3, 0, 3), FRONT)
    assert ds.is_drawn_shape(out, g2) and out.area(g2) == pytest.approx(4.0)
    P = out.loop_points(g2)
    rel = P[:, [0, 2]] - (3.0, 3.0)
    angles = sorted(round(math.degrees(math.atan2(z, x)) % 90.0, 6) for x, z in rel)
    assert angles == pytest.approx([75.0] * 4)  # the corners (45° + 30°) all turned 30°
    assert np.allclose(np.hypot(rel[:, 0], rel[:, 1]), math.sqrt(2.0))


def test_off_the_face_is_refused_and_to_its_edge_and_back_stays_closed():
    s, g = _block_with_window()
    with pytest.raises(FaceError, match="on the face"):
        ds.move_drawn(s, g, (7.0, 0.0, 0.0))  # past the wall's end
    door = ds.move_drawn(s, g, (0.0, 0.0, -2.0))  # down onto the floor edge: a door
    assert door.is_closed()
    d = door.face_at((3, 0, 1), FRONT)
    assert ds.is_drawn_shape(door, d)
    back = ds.move_drawn(door, d, (4.0, 0.0, 1.0))  # and up off it again
    assert back.is_closed() and back.volume() == pytest.approx(s.volume())


def test_a_rectangle_on_a_roof_moves_and_turns():
    s = Solid.from_prism(box(0, 0, 10, 4), 0.0, 6.0)
    s = s.draw_on_face(s.face_at((5, 2, 6), (0, 0, 1)), [(1, 1, 6), (3, 1, 6), (3, 2, 6), (1, 2, 6)])
    g = s.face_at((2, 1.5, 6), (0, 0, 1))
    assert ds.is_drawn_shape(s, g)
    out = ds.move_drawn(s, g, (5.0, 1.0, 0.0), 90.0)
    assert out.is_closed()
    g2 = out.face_at((7, 2.5, 6), (0, 0, 1))
    assert ds.is_drawn_shape(out, g2)
    x0, y0, x1, y1 = (min(out.loop_points(g2)[:, 0]), min(out.loop_points(g2)[:, 1]),
                      max(out.loop_points(g2)[:, 0]), max(out.loop_points(g2)[:, 1]))
    assert (x1 - x0, y1 - y0) == pytest.approx((1.0, 2.0))  # 2 x 1 turned a quarter: 1 x 2


def test_project_move_drawn_is_one_undo_step():
    from postterra_sketchmapper.project import Project

    prj = Project()
    b = prj.add_building(box(0, 0, 10, 4), 6.0, base_z=0.0)
    prj.draw_on_face(b.id, (3, 0, 3), FRONT, WINDOW)
    steps = len(prj._undo)
    prj.move_drawn(b.id, (3, 0, 3), FRONT, (2.0, 0.0, 0.0), 45.0)
    assert len(prj._undo) == steps + 1
    s = prj.building(b.id).solid
    assert ds.is_drawn_shape(s, s.face_at((5, 0, 3), FRONT)) and s.is_closed()
    assert prj.building(b.id).polygon.equals(box(0, 0, 10, 4))  # the building stays where it was
    prj.undo()
    s = prj.building(b.id).solid
    assert ds.is_drawn_shape(s, s.face_at((3, 0, 3), FRONT))
    assert sorted(map(tuple, _corners(s, (3, 0, 3))[:, [0, 2]])) == [(2, 2), (2, 4), (4, 2), (4, 4)]


# ---------------------------------------------------------------------------------------------- in the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _front_view(w, monkeypatch, snap=0.0):
    """Looking straight at the front wall: screen (x, y) is the wall's point (x / 100, 0, y / 100)."""
    monkeypatch.setattr(w, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(w, "_display_ray", lambda x, y: (np.array([x / 100.0, -50.0, y / 100.0]),
                                                         np.array([0.0, 1.0, 0.0])))
    monkeypatch.setattr(w, "_model_hit", lambda x, y: {"bid": 1, "mid": None, "roof": False,
                                                       "pos": np.array([x / 100.0, 0.0, y / 100.0]),
                                                       "normal": FRONT.copy()})
    monkeypatch.setattr(w, "_edge_under", lambda x, y, bid: None)  # no edge under the mouse: inside the shape
    monkeypatch.setattr(w, "_snap_step", lambda: snap)


def _window_building(w):
    b = w.project.add_building(box(0, 0, 10, 4), 6.0, base_z=0.0)
    w.project.draw_on_face(b.id, (3, 0, 3), FRONT, WINDOW)
    w._after_model_change(select=[b.id])
    return b.id


def _drag(w, path):
    (x0, y0), *rest = path
    assert w._begin_drag(x0, y0)
    for x, y in rest:
        w._drag_update(x, y)
    w._end_drag()


def test_move_on_a_drawn_rectangle_moves_just_it_then_typed_is_exact(win, monkeypatch):
    _front_view(win, monkeypatch, snap=0.1)
    bid = _window_building(win)
    win.set_mode("movebld")
    steps = len(win.project._undo)
    _drag(win, [(300, 300), (380, 300), (452, 300)])  # 1.52 m to the right, snapped to 1.5
    s = win.project.building(bid).solid
    assert ds.is_drawn_shape(s, s.face_at((4.5, 0, 3), FRONT))
    assert sorted(map(tuple, _corners(s, (4.5, 0, 3))[:, [0, 2]])) == [(3.5, 2), (3.5, 4), (5.5, 2), (5.5, 4)]
    assert win.project.building(bid).polygon.equals(box(0, 0, 10, 4))  # the building did not move
    assert len(win.project._undo) == steps + 1
    assert win._typed_after_drag("2")  # exactly 2 m the same way
    s = win.project.building(bid).solid
    assert sorted(map(tuple, _corners(s, (5, 0, 3))[:, [0, 2]])) == [(4, 2), (4, 4), (6, 2), (6, 4)]
    assert len(win.project._undo) == steps + 1
    win.project.undo()
    s = win.project.building(bid).solid
    assert ds.is_drawn_shape(s, s.face_at((3, 0, 3), FRONT))


def test_move_stops_where_the_shape_still_fits_on_the_wall(win, monkeypatch):
    _front_view(win, monkeypatch)
    bid = _window_building(win)
    win.set_mode("movebld")
    _drag(win, [(300, 300), (500, 300), (1500, 300)])  # the last one would take it off the wall's end
    s = win.project.building(bid).solid
    assert ds.is_drawn_shape(s, s.face_at((5, 0, 3), FRONT))  # where it last fitted: 2 m along


def test_rotate_on_a_drawn_rectangle_turns_just_it(win, monkeypatch):
    _front_view(win, monkeypatch, snap=0.1)
    bid = _window_building(win)
    win.set_mode("rotatebld")
    a = math.radians(31.0)  # snapped to 30°
    _drag(win, [(380, 300), (300 + 80 * math.cos(a), 300 + 80 * math.sin(a))])
    s = win.project.building(bid).solid
    g = s.face_at((3, 0, 3), FRONT)
    assert ds.is_drawn_shape(s, g)
    rel = s.loop_points(g)[:, [0, 2]] - (3.0, 3.0)
    assert sorted(round(math.degrees(math.atan2(z, x)) % 90.0, 4) for x, z in rel) == pytest.approx([75.0] * 4)
    assert win.project.building(bid).polygon.equals(box(0, 0, 10, 4))  # the building did not turn
    assert win._typed_after_drag("45")  # exactly 45° from where it was: its corners straight up, down and across
    s = win.project.building(bid).solid
    r = math.sqrt(2.0)
    got = sorted(map(tuple, _corners(s, (3, 0, 3))[:, [0, 2]]))
    assert np.allclose(got, sorted([(3 - r, 3.0), (3 + r, 3.0), (3.0, 3 - r), (3.0, 3 + r)]), atol=1e-5)


def test_move_on_the_wall_round_it_still_moves_the_building(win, monkeypatch):
    _front_view(win, monkeypatch)
    bid = _window_building(win)
    win.set_mode("movebld")
    assert win._begin_drag(800, 300)  # on the wall, not in the rectangle
    assert win._drag["kind"] == "move"
    win._end_drag()


def test_tab_turns_the_rectangle_and_back_keeping_the_first_corner(win):
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    win.set_mode("rect")
    assert win._rect_xy((1.0, 1.0))
    tab = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Tab, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(win.plotter.interactor, tab)
    assert win.click_mode == "rrect"
    assert np.allclose(win._su_state["pts"][0][:2], (1.0, 1.0))  # the corner already clicked stays
    assert win.tool_actions["rect"].isChecked()  # still the Rectangle on the rail
    QtWidgets.QApplication.sendEvent(win.plotter.interactor, tab)
    assert win.click_mode == "rect" and np.allclose(win._draw_pts[0], (1.0, 1.0))
    QtWidgets.QApplication.sendEvent(win.plotter.interactor, tab)
    gz = win.project.ground_z()
    assert win._rrect_point(np.array([1.0 + 3 * math.sqrt(2), 1.0 + 3 * math.sqrt(2), gz]))  # a side at 45°
    before = {b.id for b in win.project.buildings}
    assert win._rrect_finish(4.0)
    (new,) = [b for b in win.project.buildings if b.id not in before]
    assert new.polygon.area == pytest.approx(24.0)
    xy = np.asarray(new.polygon.exterior.coords)[:-1]
    sides = [math.degrees(math.atan2(*(q - p)[::-1])) % 90.0 for p, q in zip(xy, np.roll(xy, -1, axis=0))]
    assert sides == pytest.approx([45.0] * 4)


def test_the_rectangle_hint_names_tab():
    from postterra_sketchmapper import gui

    tip = next(t for m, _l, _k, t in gui.TOOLS if m == "rect")
    assert "Tab" in tip and "Click two corners on the ground" in tip
