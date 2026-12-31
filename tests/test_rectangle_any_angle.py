"""Testers' feedback on the Rectangle tool:

1. "Rectangle to create model need to be free, not fixed to 1 angle only (rotation maybe or snapping align to grid
   need improve)": the drawing axes turn (AXES / the Turn axes chip) and the Rectangle, the snap grid and the ground
   grid follow them; a Rectangle started on a turned building's edge lines up with it; Any angle (Rotated Rectangle)
   snaps its first side along the axes, parallel to a nearby edge or square to it; typed length, width and angle.
2. "Creating rectangle on side facade does not show the preview line, as opposed to flat ground": the rectangle under
   way on a wall or a sloping roof follows the mouse, with its size label (rectdraw.py, ui/rectaxes.py,
   ui/facetools.py)."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import rectdraw as rd
from postterra_sketchmapper.modeling import snap_point


def _side_angles(poly):
    xy = np.asarray(poly.exterior.coords)[:-1]
    return [math.degrees(math.atan2(*(q - p)[::-1])) % 90.0 for p, q in zip(xy, np.roll(xy, -1, axis=0))]


def _sides(poly):
    xy = np.asarray(poly.exterior.coords)
    return sorted(np.round(np.hypot(*np.diff(xy, axis=0).T), 6))


# ---------------------------------------------------------------------------------------------- geometry (rectdraw)
def test_a_frame_rectangle_square_to_the_plain_axes_is_the_old_box():
    assert rd.frame_rectangle((1, 2), (4, 6)).equals(box(1, 2, 4, 6))
    assert rd.frame_rectangle((4, 6), (1, 2)).equals(box(1, 2, 4, 6))
    assert rd.frame_rectangle((10, 10), (13, 12), from_centre=True).equals(box(7, 8, 13, 12))


def test_a_frame_rectangle_on_turned_axes_has_its_sides_along_them():
    poly = rd.frame_rectangle((0, 0), (10, 0), 30.0)
    assert poly.exterior.is_ccw
    assert _side_angles(poly) == pytest.approx([30.0] * 4)
    w, h = rd.frame_size((0, 0), (10, 0), 30.0)
    assert (w, h) == pytest.approx((10 * math.cos(math.radians(30)), 5.0))
    assert poly.area == pytest.approx(w * h)


def test_the_turned_grid_is_the_plain_grid_at_no_turn_and_runs_through_the_origin():
    for xy in ((1.26, -3.74), (0.1, 0.24), (-7.77, 2.5)):
        assert np.allclose(rd.grid_snap(xy, 0.5), snap_point(xy, grid=0.5))
    p = rd.grid_snap((3.1, 1.7), 1.0, 30.0, origin=(2.0, 1.0))
    uv = rd.to_axes(p, 30.0, (2.0, 1.0))
    assert np.allclose(uv, np.round(uv))  # whole steps along the red and green axes from the origin
    assert np.allclose(rd.grid_snap((3.02, 0.01), 1.0, 30.0, vertices=[[3.0, 0.0]], radius=0.1), (3.0, 0.0))


def test_inference_along_the_axes_parallel_or_square_to_an_edge():
    p, kind, _e = rd.infer_direction((0, 0), (10, 0.3))
    assert kind == "x" and np.allclose(p, (10, 0))
    p, kind, _e = rd.infer_direction((0, 0), (0.2, -6))
    assert kind == "y" and np.allclose(p, (0, -6))
    a = math.radians(20)
    edge = [[0, 0, 10 * math.cos(a), 10 * math.sin(a)]]
    b = np.array([20.0, 0.0])
    near = b + 5 * np.array([math.cos(math.radians(21.5)), math.sin(math.radians(21.5))])
    p, kind, e = rd.infer_direction(b, near, edge)
    assert kind == "parallel" and np.allclose(e, edge[0])
    assert math.degrees(math.atan2(*(p - b)[::-1])) == pytest.approx(20.0)
    square = b + 5 * np.array([math.cos(math.radians(109)), math.sin(math.radians(109))])
    p, kind, _e = rd.infer_direction(b, square, edge)
    assert kind == "perpendicular" and math.degrees(math.atan2(*(p - b)[::-1])) == pytest.approx(110.0)
    p, kind, _e = rd.infer_direction(b, b + (3, 4), edge)  # 53°: nothing near
    assert kind is None and np.allclose(p, b + (3, 4))
    p, kind, _e = rd.infer_direction((0, 0), (10, 5.9), axes=31.0)  # turned axes: the red axis is at 31°
    assert kind == "x" and math.degrees(math.atan2(p[1], p[0])) == pytest.approx(31.0)


def test_the_edge_a_point_is_on_when_it_is_turned_from_the_axes():
    a = math.radians(20)
    seg = [[0, 0, 10 * math.cos(a), 10 * math.sin(a)], [0, 0, 0, 5]]
    on = (5 * math.cos(a), 5 * math.sin(a))
    assert rd.edge_angle_at(on, seg, 0.03) == pytest.approx(20.0)
    assert rd.edge_angle_at((on[0], on[1] + 0.5), seg, 0.03) is None  # off it
    assert rd.edge_angle_at((0, 3), seg, 0.03) is None  # on the edge along the green axis: square already
    assert rd.edge_angle_at(on, seg, 0.03, axes=20.0) is None  # the axes already follow it


def test_a_rotated_rectangle_from_typed_sizes():
    poly = rd.rotated_by_size((0, 0), 12.0, 8.0, 30.0)
    assert poly.area == pytest.approx(96.0) and _side_angles(poly) == pytest.approx([30.0] * 4)
    assert _sides(poly) == pytest.approx([8, 8, 12, 12])


def test_the_ground_grid_turns_with_the_axes():
    _c, lines = rd.grid_lines((0, 0), 20.0, 5.0, 30.0)
    angles = {round(rd.fold90(rd.segment_angle(*ln)), 6) for ln in lines}
    assert angles == {30.0}
    _c, plain = rd.grid_lines((0, 0), 20.0, 5.0)
    assert {round(rd.fold90(rd.segment_angle(*ln)), 6) for ln in plain} == {0.0}


# ---------------------------------------------------------------------------------------------- in the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))  # no snap step unless a test sets one
    w.show_ground.setChecked(True)  # off at the start: these tests look at it
    yield w
    w._may_close = lambda: True
    w.close()


def _plan_view(w, monkeypatch, scale=10.0):
    """Looking straight down: screen (x, y) is the ground point (x / scale, y / scale)."""
    gz = w.project.ground_z()
    monkeypatch.setattr(w, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(w, "_ground_point", lambda x, y: np.array([x / scale, y / scale, gz]))
    monkeypatch.setattr(w, "_model_hit", lambda x, y: None)
    monkeypatch.setattr(w, "_pick_tolerance", lambda screen, pixels=12: 0.3)
    return lambda p: (float(p[0]) * scale, float(p[1]) * scale)


def _new(w, before):
    (b,) = [b for b in w.project.buildings if b.id not in before]
    return b


def test_turned_axes_make_the_rectangle_and_the_grid_turn(win):
    win.set_draw_axes(30.0)
    win.set_mode("rect")
    before = {b.id for b in win.project.buildings}
    assert win._rect_xy((0.0, 0.0)) and win._rect_xy((10.0, 0.0))
    poly = _new(win, before).polygon
    assert _side_angles(poly) == pytest.approx([30.0] * 4)
    assert poly.area == pytest.approx(10 * math.cos(math.radians(30)) * 5.0)
    win.snap.setCurrentIndex(win.snap.findData(0.5))
    uv = rd.to_axes(win._snap_xy((3.13, 1.71)), 30.0)
    assert np.allclose(uv, np.round(uv * 2) / 2)  # half metres along the turned axes
    grid = win.plotter.actors.get("grid")
    assert grid is not None
    P = np.asarray(grid.GetMapper().GetInput().points)[:2, :2]
    assert rd.fold90(rd.segment_angle(P[0], P[1])) == pytest.approx(30.0)


def test_typed_width_height_go_along_the_turned_axes(win):
    win.set_draw_axes(30.0)
    win.set_mode("rect")
    before = {b.id for b in win.project.buildings}
    assert win._rect_xy((0.0, 0.0))
    win._cursor_xy = rd.from_axes((5.0, 5.0), 30.0)  # the mouse up and right on the turned axes
    assert win._tool_typed("20,40")
    poly = _new(win, before).polygon
    assert _sides(poly) == pytest.approx([20, 20, 40, 40]) and _side_angles(poly) == pytest.approx([30.0] * 4)
    corner = rd.from_axes((20.0, 40.0), 30.0)
    assert min(np.hypot(*(np.asarray(poly.exterior.coords) - corner).T)) < 1e-6


def test_the_size_label_reads_the_rectangles_own_sides(win):
    win.set_draw_axes(45.0)
    win.set_mode("rect")
    assert win._rect_xy((0.0, 0.0))
    label = win._rect_label(rd.from_axes((6.0, 4.0), 45.0))
    assert label.startswith("6.00 × 4.00 m") and "axes 45.0°" in label


def test_a_rectangle_started_on_a_turned_buildings_edge_lines_up_with_it(win):
    a = math.radians(25)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    house = [tuple(c) for c in (np.zeros(2), 12 * u, 12 * u + 8 * v, 8 * v)]
    from shapely.geometry import Polygon

    win.project.add_building(Polygon(house), 6.0)
    win._after_model_change()
    win.set_mode("rect")
    start = 12 * u + 2 * v  # on the house's right side (the edge along v)
    assert win._rect_xy(start)
    assert win._rect_angle is not None and rd.fold90(win._rect_angle) == pytest.approx(25.0)
    assert "lined up with the edge" in win._rect_label(start + 4 * u + 3 * v)
    win.snap.setCurrentIndex(win.snap.findData(0.5))
    q = win._snap_xy(start + 4.13 * u + 2.88 * v)  # its size snaps in half metres, square to the house
    assert np.allclose(rd.to_axes(q, 25.0, start), (4.0, 3.0))
    before = {b.id for b in win.project.buildings}
    assert win._rect_xy(q)
    poly = _new(win, before).polygon
    assert _side_angles(poly) == pytest.approx([25.0] * 4) and poly.area == pytest.approx(12.0)


def test_a_rectangle_started_on_open_ground_stays_square_to_the_axes(win):
    a = math.radians(25)
    from shapely.geometry import Polygon

    win.project.add_building(Polygon([(0, 0), (12 * math.cos(a), 12 * math.sin(a)), (0, 8)]), 6.0)
    win._after_model_change()
    win.set_mode("rect")
    before = {b.id for b in win.project.buildings}
    assert win._rect_xy((30.0, 30.0)) and win._rect_xy((33.0, 34.0))
    assert _new(win, before).polygon.equals(box(30, 30, 33, 34))


def test_axes_are_saved_with_the_design_and_the_command_turns_them(win, tmp_path):
    from postterra_sketchmapper.project import Project

    assert win.run_command("AXES 30")
    assert win.draw_axes()[0] == pytest.approx(30.0) and win.axes_turned()
    assert win.rect_chips._buttons[2].text() == "Axes 30.0°"
    win.project.add_building(box(0, 0, 4, 4), 3.0)
    path = tmp_path / "turned.ptsm"
    win.project.save(str(path))
    again = Project.open(str(path))
    assert again.axes["angle"] == pytest.approx(30.0)
    assert win.run_command("AXES 0")
    assert not win.axes_turned() and win.project.axes is None
    plain = tmp_path / "plain.ptsm"
    win.project.save(str(plain))
    assert Project.open(str(plain)).axes is None


def test_turn_axes_by_two_clicks(win, monkeypatch):
    screen = _plan_view(win, monkeypatch)
    win.set_mode("drawaxes")
    assert win.rect_chips.isVisibleTo(win.rect_chips.parentWidget()) and win.rect_chips.index() == 2
    assert win.click_at(*screen((2.0, 1.0)))
    target = np.array([2.0, 1.0]) + 10 * np.array([math.cos(math.radians(40)), math.sin(math.radians(40))])
    assert win.click_at(*screen(target))
    angle, origin = win.draw_axes()
    assert angle == pytest.approx(40.0, abs=0.01) and np.allclose(origin, (2.0, 1.0))
    assert win.click_mode == "rect"  # straight on to drawing


def test_red_green_inference_follows_turned_axes(win):
    win.set_draw_axes(30.0)
    red = rd.axis_dirs(30.0)[0]
    out = win._along_axis(red * 10 + rd.axis_dirs(30.0)[1] * 0.2, np.zeros(3))
    assert win._axis_hit == "x" and np.allclose(out, red * 10)
    win.ortho_on = True
    try:
        o = win._ortho_xy((0.0, 0.0), red * 6 + rd.axis_dirs(30.0)[1] * 2)
    finally:
        win.ortho_on = False
    assert np.allclose(o, red * 6)
    assert np.allclose(win._on_axis_line((0.0, 0.0), red * 6 + rd.axis_dirs(30.0)[1] * 2, "y"),
                       rd.axis_dirs(30.0)[1] * 2)


def test_any_angle_first_side_snaps_parallel_to_a_nearby_edge(win, monkeypatch):
    screen = _plan_view(win, monkeypatch)
    a = math.radians(20)
    from shapely.geometry import Polygon

    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    win.project.add_building(Polygon([tuple(c) for c in (np.zeros(2), 10 * u, 10 * u + 6 * v, 6 * v)]), 6.0)
    win._after_model_change()
    win.set_mode("rrect")
    start = 10 * u + 6 * v + 1.0 * v  # just beyond the house's far side
    assert win.click_at(*screen(start))
    near = start + 7 * np.array([math.cos(math.radians(21.6)), math.sin(math.radians(21.6))])
    q = win._plan_point(*screen(near), win._su_state["pts"][0])
    assert win._rr_infer is not None and win._rr_infer[0] == "parallel"
    assert rd.segment_angle(start, q[:2]) == pytest.approx(20.0)
    win._rrect_preview(*screen(near))
    assert "parallel to the edge" in " ".join(_label_texts(win._preview_kept[2]))
    assert "rect_guide" in win.plotter.actors and "rect_guide_edge" in win.plotter.actors
    assert win.click_at(*screen(near))
    before = {b.id for b in win.project.buildings}
    assert win.click_at(*screen(q[:2] + 4 * v))
    poly = _new(win, before).polygon
    assert _side_angles(poly) == pytest.approx([20.0] * 4)
    assert "rect_guide" not in win.plotter.actors


def test_any_angle_typed_length_width_and_angle(win, monkeypatch):
    screen = _plan_view(win, monkeypatch)
    win.set_mode("rrect")
    assert win.click_at(*screen((5.0, 5.0)))
    before = {b.id for b in win.project.buildings}
    assert win._su_typed("12,8,30")
    poly = _new(win, before).polygon
    assert poly.area == pytest.approx(96.0) and _side_angles(poly) == pytest.approx([30.0] * 4)
    win.set_draw_axes(10.0)  # the angle counts from the red axis
    assert win.click_at(*screen((40.0, 5.0)))
    assert win._su_typed("10<20")
    assert rd.segment_angle(*[p[:2] for p in win._su_state["pts"]]) == pytest.approx(30.0)
    before = {b.id for b in win.project.buildings}
    assert win._su_typed("-3")
    poly = _new(win, before).polygon
    assert poly.area == pytest.approx(30.0) and _side_angles(poly) == pytest.approx([30.0] * 4)


def test_the_chips_switch_between_rectangle_any_angle_and_turn_axes(win):
    win.set_mode("rect")
    chips = win.rect_chips
    assert chips.isVisibleTo(chips.parentWidget()) and chips.index() == 0
    assert win._rect_xy((1.0, 1.0))
    chips.choose(1)
    assert win.click_mode == "rrect" and np.allclose(win._su_state["pts"][0][:2], (1.0, 1.0))
    assert chips.index() == 1
    chips.choose(0)
    assert win.click_mode == "rect" and np.allclose(win._draw_pts[0], (1.0, 1.0))
    chips.choose(2)
    assert win.click_mode == "drawaxes"
    win.set_mode("select")
    assert not chips.isVisibleTo(chips.parentWidget())


# ---------------------------------------------------------------------------------------------- the preview on faces
def _face_view(w, monkeypatch, bid, f):
    """Looking straight at face *f*: screen (x, y) is the point x / 100 along its u axis, y / 100 along v."""
    from postterra_sketchmapper.solid import face_axes

    s = w.project.view_solid(bid)
    n = s.normal(f)
    u, v = face_axes(n)
    o = min(s.vertices[s.faces[f][0]], key=lambda p: round(float(p @ u + p @ v), 6))  # its lower left corner

    def at(x, y):
        return o + x / 100.0 * u + y / 100.0 * v

    monkeypatch.setattr(w, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(w, "_face_under", lambda x, y: {"bid": bid, "solid": s, "face": f, "pos": at(x, y),
                                                         "normal": n})
    monkeypatch.setattr(w, "_on_face_plane", lambda x, y, fd: at(x, y))
    return o, n, u, v


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


@pytest.mark.parametrize("which", ["wall", "slope"])
def test_a_rectangle_on_a_wall_or_a_sloping_roof_shows_its_outline_and_size_while_the_mouse_moves(win, monkeypatch,
                                                                                                   which):
    from postterra_sketchmapper import designs as ds

    b = win.project.add_building(box(0, 0, 10, 8), 6.0)
    ds.apply_roof(win.project, "roof_gable", b.id, {"pitch": 30})
    win._after_model_change()
    s = win.project.view_solid(b.id)
    want = (lambda n: abs(n[2]) < 0.05) if which == "wall" else (lambda n: 0.5 < n[2] < 0.95)
    f = max((g for g in range(len(s.faces)) if want(s.normal(g))), key=s.area)
    o, n, u, v = _face_view(win, monkeypatch, b.id, f)
    win.set_mode("rect")
    assert win.click_at(100, 100)
    assert win._face_draw is not None
    win._on_mouse_move(_Mouse(250, 180), "MouseMoveEvent")
    line = win.plotter.actors.get("preview")
    assert line is not None and line.GetVisibility()
    P = np.asarray(line.GetMapper().GetInput().points)
    assert np.allclose((P - o) @ n, 0.03, atol=1e-6)  # just in front of the face
    uv = np.column_stack([(P - o) @ u, (P - o) @ v])
    assert np.allclose(uv.min(0), (1.0, 1.0), atol=0.01) and np.allclose(uv.max(0), (2.5, 1.8), atol=0.01)
    label = win._preview_kept[2]  # (renderer, line, label) of the preview shown (gui._show_preview)
    assert label is not None and label.GetVisibility()
    assert "1.50 × 0.80 m" in _label_texts(label)
    win._on_mouse_move(_Mouse(400, 300), "MouseMoveEvent")  # it keeps following
    P = np.asarray(win.plotter.actors["preview"].GetMapper().GetInput().points)
    uv = np.column_stack([(P - o) @ u, (P - o) @ v])
    assert np.allclose(uv.max(0), (4.0, 3.0), atol=0.01)


def _label_texts(actor):
    """The texts of a label actor made by plotter.add_point_labels (as ui/redraw.set_point_labels finds them)."""
    data = actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetInputDataObject(0, 0)
    arr = data.GetPointData().GetAbstractArray("labels")
    return [arr.GetValue(i) for i in range(arr.GetNumberOfValues())]
