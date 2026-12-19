"""The pencil's references (ui/line_refs.py): a piece that gets parallel to an earlier line and as long as it goes exactly
there, with a dashed line from that line's end to the mouse; and the angle at the corner, a square at 90 degrees."""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import lines3d

PX = 20.0  # 20 px = 1 m on the ground
MAGENTA = "#d946ef"
SOUTH = (0.0, -1.0, 0.0)


# ------------------------------------------------------------------ the match (no window)
def _match(base, p, segs, tol=0.5, **kw):
    from postterra_sketchmapper.ui.line_refs import match

    return match(np.array(base, float), np.array(p, float), np.array(segs, float).reshape(-1, 2, 3), tol, **kw)


def test_the_third_side_matches_the_first_and_the_dashes_close_the_shape():
    top, right = ((0, 6, 0), (8, 6, 0)), ((8, 6, 0), (8, 0, 0))
    got = _match((8, 0, 0), (0.3, 0.2, 0), [top, right])
    assert got.end == pytest.approx((0, 0, 0)) and got.start == pytest.approx((0, 6, 0))  # dashed: (0, 6) to (0, 0)
    assert got.line[0] == pytest.approx(top[0]) and got.line[1] == pytest.approx(top[1])
    assert _match((8, 0, 0), (1.0, 0.0, 0), [top, right]) is None  # parallel, but 1 m too short
    assert _match((8, 0, 0), (0.0, 1.0, 0), [top, right]) is None  # as long, but not parallel


def test_a_slanted_line_and_one_going_the_same_way_match_too():
    slant = ((0, 0, 0), (3, 4, 0))
    back = _match((10, 4, 0), (7.1, 0.1, 0), [slant])
    assert back.end == pytest.approx((7, 0, 0)) and back.start == pytest.approx((0, 0, 0))
    on = _match((10, 0, 0), (12.9, 4.1, 0), [slant])
    assert on.end == pytest.approx((13, 4, 0)) and on.start == pytest.approx((3, 4, 0))


def test_the_piece_just_drawn_is_no_reference_and_a_held_direction_stays_held():
    last = ((0, 0, 0), (5, 0, 0))
    assert _match((5, 0, 0), (10, 0, 0), [last]) is None and _match((5, 0, 0), (0.1, 0, 0), [last]) is None
    slant = ((0, 0, 0), (4, 0.2, 0))
    assert _match((9, 5, 0), (13, 5, 0), [slant]) is not None
    assert _match((9, 5, 0), (13, 5, 0), [slant], held=True) is None  # held on red: it would leave the axis


def test_angle_between_two_pieces():
    from postterra_sketchmapper.ui.line_refs import angle_at, angle_mark

    c, a = np.zeros(3), np.array([0.0, 5.0, 0.0])
    assert angle_at(c, a, np.array([4.0, 0.0, 0.0])) == pytest.approx(90.0)
    assert angle_at(c, a, np.array([4.0, 4.0, 0.0])) == pytest.approx(45.0)
    assert len(angle_mark(c, a, np.array([4.0, 0.0, 0.0]), 1.0)) == 3  # a square's two sides
    arc = angle_mark(c, a, np.array([4.0, 4.0, 0.0]), 1.0)
    assert len(arc) > 5 and np.linalg.norm(arc, axis=1) == pytest.approx(1.0)
    assert len(angle_mark(c, a, np.array([0.0, -4.0, 0.0]), 1.0)) == 0  # straight on: nothing to mark


# ------------------------------------------------------------------ in line with an earlier corner, any shape
X, Y, Z = np.eye(3)
A, B, C = (0.0, 8.0, 0.0), (10.0, 9.0, 0.0), (9.0, 0.0, 0.0)  # the recording's: a top side and a right side, no rectangle


def _line_up(base, p, segs, tol=0.5, way=None):
    from postterra_sketchmapper.ui.line_refs import line_up, lineups

    got = line_up(np.array(base, float), np.array(p, float),
                  lineups(np.array(base, float), np.array(segs, float), (X, Y), Z), tol, way)
    return None if got is None else np.round(got, 6)


def _in_line(base, to, segs):
    from postterra_sketchmapper.ui.line_refs import in_line, lineups

    return in_line(np.array(to, float), lineups(np.array(base, float), np.array(segs, float), (X, Y), Z))


def test_a_side_of_any_length_stops_where_the_closing_side_is_parallel():
    segs = [(A, B), (B, C)]
    for t in (0.6, 1.3, 1.7):  # shorter and longer than the right side: any four-sided shape
        on = np.array(A) + t * (np.array(C) - B)
        got = _line_up(C, on + (0.25, 0.02, 0), segs)
        assert abs(np.cross(got - A, np.array(C) - B)[2]) < 1e-4  # on the line through A, parallel to the right side
        rows = _in_line(C, got, segs)
        assert len(rows) == 1 and rows[0].start == pytest.approx(A)
        assert {tuple(q) for q in rows[0].line.tolist()} == {B, C}  # ... and it knows which side that is
    assert _line_up(C, (-3.0, -3.0, 0), segs) is None and not _in_line(C, (-3.0, -3.0, 0), segs)


def test_straight_below_a_corner_and_square_to_its_side():
    segs = [(A, B), (B, C)]
    assert _line_up(C, (0.2, -4.0, 0), segs) == pytest.approx((0.0, -4.0, 0.0))  # along the green axis from A
    square = np.array(A) + 0.5 * np.array([1.0, -10.0, 0.0])  # a right angle at A
    got = _line_up(C, square + (0.02, 0.01, 0), segs, tol=0.1)
    assert abs(np.dot(got - A, np.array(B) - A)) < 1e-4


def test_in_line_with_two_corners_at_once_goes_to_the_crossing():
    segs = [((0, 0, 0), (0, 5, 0)), ((0, 5, 0), (4, 7, 0)), ((4, 7, 0), (9, 3, 0))]
    assert _line_up((9, 3, 0), (4.1, 0.1, 0), segs, tol=0.2) == pytest.approx((4, 0, 0))  # below one, beside the other
    assert len(_in_line((9, 3, 0), (4, 0, 0), segs)) == 2


def test_a_held_direction_only_stops_on_it():
    segs = [(A, B), (B, C)]
    got = _line_up(C, (0.2, 0.0, 0), segs, way=-X)
    assert got == pytest.approx((0.0, 0.0, 0.0))
    assert _line_up(C, (5.0, 0.0, 0), segs, way=-X) is None


def test_the_line_under_way_is_not_in_line_with_itself():
    segs = [((0, 0, 0), (5, 0, 0))]
    assert _line_up((5, 0, 0), (9, 0.1, 0), segs) is None  # straight on: no dashes over the line itself


# ------------------------------------------------------------------ in the window, on the ground
class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


def _move(win, x, y):
    win._on_mouse_move(_Mouse(x, y), "MouseMoveEvent")


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.plotter.ren_win.SetSize(800, 600)
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    yield w
    w._may_close = lambda: True
    w.close()


@pytest.fixture
def ground(win):
    win._in_plan = lambda x, y: False
    win._ground_point = lambda x, y: np.array([x / PX, y / PX, float(win.project.ground_z())])
    win._model_hit = lambda x, y: None
    win._pick_tolerance = lambda screen, pixels=10: pixels / PX
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetPosition(5.0, 5.0, 56.0)  # the same 20 px to a metre, from above
    cam.SetFocalPoint(5.0, 5.0, 0.0)
    cam.SetViewUp(0, 1, 0)
    win.set_mode("line")
    return win


def _points(win, name):
    return np.asarray(pv.wrap(win.plotter.actors[name].GetMapper().GetInput()).points, float)


def _text(actor) -> str:
    data = actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetInputDataObject(0, 0)
    return str(data.GetPointData().GetAbstractArray("labels").GetValue(0))


def _angle_text(win) -> str:
    return _text(win.plotter.actors["preview_angle_label-labels"])


def _length_text(win) -> str:
    return _text(win._preview_kept[2])


def _three_sides(win):
    """The first two sides of the recording: along the top to the right, then down; the mouse starts back."""
    for x, y in ((40, 160), (200, 160), (200, 40)):
        assert win.click_at(x, y)


def test_dragging_the_third_side_shows_the_dashed_reference_and_snaps(ground):
    win = ground
    _three_sides(win)
    _move(win, 120, 41)  # parallel, but only half as long: no dashes yet
    assert "preview_refs" not in win.plotter.actors
    _move(win, 43, 42)  # 3 px short and 2 px low
    refs = win.plotter.actors["preview_refs"]
    assert tuple(refs.GetProperty().GetColor()) == pytest.approx(pv.Color(MAGENTA).float_rgb, abs=1e-3)
    P = _points(win, "preview_refs")[:, :2]
    assert P.min(0) == pytest.approx((2, 2), abs=0.01) and P.max(0) == pytest.approx((10, 8), abs=0.01)
    assert "same length" in _length_text(win) and "parallel" in _length_text(win)
    assert win.click_at(43, 42)
    run = lines3d.runs_of(lines3d.line_models(win.project)[0])[0][0]
    assert run[-1][:2] == pytest.approx((2.0, 2.0), abs=1e-6)  # exactly: the fourth side closes square
    assert "preview_refs" not in win.plotter.actors


def test_the_corner_shows_its_angle(ground):
    win = ground
    assert win.click_at(40, 160)
    _move(win, 100, 160)
    assert "preview_angle" not in win.plotter.actors  # the first piece has no corner
    assert win.click_at(200, 160)
    _move(win, 200, 100)
    assert _angle_text(win) == "90°" and "preview_angle" in win.plotter.actors
    _move(win, 140, 100)
    assert _angle_text(win) == "45°"
    win.escape_pressed()
    assert not [n for n in win.plotter.actors if n.startswith(("preview_refs", "preview_angle"))]


def test_a_line_that_was_ended_is_still_a_reference(ground):
    win = ground
    for x, y in ((40, 160), (200, 160)):
        assert win.click_at(x, y)
    win.escape_pressed()
    assert win.click_at(200, 40)  # a new line, lower down
    _move(win, 42, 41)
    assert "preview_refs" in win.plotter.actors
    assert win.click_at(42, 41)
    ends = np.vstack([r[0] for m in lines3d.line_models(win.project) for r in lines3d.runs_of(m)])[:, :2]
    assert np.abs(ends - (2.0, 2.0)).sum(1).min() < 1e-6


def test_an_arrow_key_still_holds_its_axis(ground):
    win = ground
    for x, y in ((40, 160), (200, 190), (200, 40)):  # a top side well off the red axis
        assert win.click_at(x, y)
    win._display_ray = lambda x, y: (np.array([x / PX, y / PX, 10.0]), np.array([0.0, 0.0, -1.0]))  # from above
    assert win.arrow_lock(Qt.Key_Right)
    _move(win, 42, 40)
    assert "same length" not in _length_text(win)  # that would leave the axis
    assert win.click_at(42, 40)
    run = lines3d.runs_of(lines3d.line_models(win.project)[0])[0][0]
    assert run[-1][:2] == pytest.approx((2.0, 2.0), abs=1e-6)  # on the axis, in line with the first corner


def test_a_corner_under_the_mouse_wins(ground):
    win = ground
    _three_sides(win)
    corner = np.array([2.2, 2.1])
    win._cad_xy = lambda xy, base=None, screen=None: (setattr(win, "_snap_hit", _corner(corner)), (corner, None))[1]
    _move(win, 43, 42)
    assert "preview_refs" not in win.plotter.actors


def _corner(p):
    from postterra_sketchmapper import cad

    return cad.Snap(kind=cad.ENDPOINT, point=(float(p[0]), float(p[1])))


def _odd_shape(win):
    """The recording's second shape: its right side leans, and the third goes off at an angle."""
    for x, y in ((40, 160), (240, 180), (220, 20)):
        assert win.click_at(x, y)


def test_dashes_show_for_a_shape_that_is_no_rectangle(ground):
    win = ground
    _odd_shape(win)
    _move(win, 100, 90)
    assert "preview_refs" not in win.plotter.actors
    _move(win, 12, -60)  # far past the matching length, near the line down from the first corner
    P = _points(win, "preview_refs")[:, :2]
    assert np.linalg.norm(P - (2, 8), axis=1).min() < 0.01  # from the first corner ...
    assert "in line with a corner" in _length_text(win)
    assert win.click_at(12, -60)
    run = np.asarray(lines3d.runs_of(lines3d.line_models(win.project)[0])[0][0])[:, :2]
    u, v = run[3] - run[0], run[2] - run[1]
    assert abs(u[0] * v[1] - u[1] * v[0]) < 1e-5  # ... and the closing side will be parallel to the right one


def test_a_line_ended_and_gone_on_with_still_lines_up(ground):
    win = ground
    _odd_shape(win)
    win.escape_pressed()
    assert win.click_at(220, 20)  # on from where it stopped
    _move(win, 12, -60)
    assert "in line with a corner" in _length_text(win)


def test_object_snap_off_moves_nothing(ground):
    win = ground
    _odd_shape(win)
    win.osnap_on = False
    _move(win, 12, -60)
    assert "preview_refs" not in win.plotter.actors


# ------------------------------------------------------------------ on a wall
@pytest.fixture
def wall(win):
    """(x, y) px -> (x / 100, 0, y / 100) m on the south wall, 12 m wide and 6 m high."""
    from postterra_sketchmapper.solid import Solid

    b = win.project.add_building(box(0, 0, 12, 7.2), 6.0)
    win.render_model()
    s = Solid.from_prism(b.polygon, b.base_z, b.roof_z)
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetPosition(5.0, -20.0, 5.0)  # 10 px are about 0.2 m on the wall
    cam.SetFocalPoint(5.0, 0.0, 3.0)
    cam.SetViewUp(0, 0, 1)

    def at(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0])

    def face_under(x, y):
        f = s.face_at(at(x, y), SOUTH)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": at(x, y), "normal": s.normal(f)}

    win._face_under = face_under
    win._on_face_plane = lambda x, y, fd: at(x, y)
    win._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at(x, y), "normal": np.array(SOUTH)}
    win.set_mode("line")
    return win


def test_a_door_drawn_on_a_wall_gets_its_references(wall):
    win = wall
    assert win.click_at(300, 0)  # on the wall's foot
    assert win.click_at(300, 220) and win.click_at(420, 220)  # up and across
    _move(win, 424, 5)  # back down: as long as the first side, on the wall's foot again
    assert "preview_refs" in win.plotter.actors and _angle_text(win) == "90°"
    win._cancel_drawing()
    assert not [n for n in win.plotter.actors if n.startswith(("preview_refs", "preview_angle"))]


def test_references_inside_a_wall_go_exactly_there(wall):
    win = wall
    fd = {"path": [np.array([4.0, 0, 2.0]), np.array([4.0, 0, 4.0]), np.array([6.0, 0, 4.0])]}
    win.click_at(300, 0)
    fd = {**win._face_draw, **fd}
    end, kind = win._line_point(fd, np.array([6.05, 0.0, 2.06]), fd["path"][-1])
    assert end == pytest.approx((6.0, 0.0, 2.0), abs=1e-9) and kind == "inside"


def test_a_point_on_a_wall_lines_up_with_an_earlier_one(wall):
    win = wall
    assert win.click_at(300, 100) or win._face_draw is not None
    fd = {**(win._face_draw or {}), "path": [np.array([3.0, 0, 1.0]), np.array([5.0, 0, 2.0]), np.array([6.0, 0, 3.5])]}
    end, kind = win._line_point(fd, np.array([3.07, 0.0, 5.0]), fd["path"][-1])
    assert end == pytest.approx((3.0, 0.0, 5.0), abs=1e-9) and kind == "inside"  # straight above the first point


# ------------------------------------------------------------------ in the air: from a building or a model
def test_in_the_air_a_corner_and_the_wall_under_the_mouse_win(win):
    """The owner's 3D pencil (18 December): off the ground the points are found on what the mouse is on."""
    from types import SimpleNamespace

    pts = [np.array([0.0, 0.0, 3.0]), np.array([4.0, 0.0, 3.0]), np.array([4.0, 2.0, 5.0])]
    win._gpt_metres_per_px = lambda p: 0.05
    win._in_plan = lambda x, y: False
    win._model_hit = lambda x, y: None
    win.pinpoint_pick_3d = lambda *a, **k: None
    p = np.array([0.1, 2.05, 5.0])  # near the same length as the first piece, back
    assert win._lr_point(pts, p, 10, 10) == pytest.approx((0.0, 2.0, 5.0))
    win.pinpoint_pick_3d = lambda *a, **k: SimpleNamespace(kind="endpoint", point=p.copy())
    assert win._lr_point(pts, p, 10, 10) == pytest.approx(p)  # a corner is there
    win.pinpoint_pick_3d = lambda *a, **k: None
    win._model_hit = lambda x, y: {"pos": p.copy(), "normal": np.array([1.0, 0.0, 0.0])}
    assert win._lr_point(pts, p, 10, 10) == pytest.approx(p)  # it would leave the wall at x = 0.1
