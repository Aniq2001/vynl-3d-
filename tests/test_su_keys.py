"""SketchUp's Quick Reference Card keys that ui/su_keys.py adds: typed values (3:12, 10m, 24s, 5r, x5, a field of
view in Zoom), Select's Ctrl / Shift clicks, Push/Pull with Ctrl, Shift and Alt locks, Zoom with Shift, Orbit with
Alt, the Eraser's Ctrl / Alt, the Flip tool and the Protractor's Ctrl."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import cad
from postterra_sketchmapper.ui import su_keys as sk


# ---------------------------------------------------------------------------------------------- typed values
@pytest.mark.parametrize("text, deg", [("3:12", math.degrees(math.atan2(3, 12))), ("1:1", 45.0), ("0:5", 0.0),
                                       ("-3:12", -math.degrees(math.atan2(3, 12))), (" 6 : 12 ", 26.565051177)])
def test_a_slope_reads_as_an_angle(text, deg):
    assert cad.parse_angle(text) == pytest.approx(deg)


@pytest.mark.parametrize("text", ["0:0", "3:", ":12", "3:12:4"])
def test_a_slope_without_rise_and_run_is_refused(text):
    with pytest.raises(cad.CadInputError):
        cad.parse_angle(text)


def test_plain_angles_still_read_as_before():
    assert cad.parse_angle("30") == 30.0 and cad.parse_angle("-45deg") == -45.0


@pytest.mark.parametrize("text, n", [("24s", 24), (" 12 S ", 12), ("8s", 8)])
def test_segments_typed_like_sketchup(text, n):
    assert sk.parse_segments(text) == n


@pytest.mark.parametrize("text", ["24", "s", "2.5s", "-4s", "5r", "24m", ""])
def test_other_text_is_not_segments(text):
    assert sk.parse_segments(text) is None


@pytest.mark.parametrize("text, r", [("5r", 5.0), (" 7.5 R ", 7.5), ("250cmr", 2.5)])
def test_radius_typed_like_sketchup(text, r):
    assert sk.parse_radius(text) == pytest.approx(r)


@pytest.mark.parametrize("text", ["5", "r", "24s", "5m", ""])
def test_other_text_is_not_a_radius(text):
    assert sk.parse_radius(text) is None


@pytest.mark.parametrize("text, want", [("10m", True), ("850cm", True), ("2*3m", True), ("1200 mm", True),
                                        ("1.5", False), ("2", False), ("3:12", False)])
def test_a_length_has_a_unit(text, want):
    assert sk.has_length_unit(text) is want


def test_radius_makes_the_bulge():
    assert sk.bulge_for_radius(8.0, 5.0) == pytest.approx(2.0)  # 5 - sqrt(25 - 16)
    assert sk.bulge_for_radius(8.0, 4.0) == pytest.approx(4.0)  # a half circle
    with pytest.raises(ValueError):
        sk.bulge_for_radius(8.0, 3.9)


def test_segments_pick_the_sides_of_a_turn():
    from postterra_sketchmapper.modeling import bulge_arc

    for n in (4, 8, 12, 30):
        per_turn = sk.per_turn_for_segments(n, 8.0, 2.0)
        assert len(bulge_arc((0, 0), (8, 0), 2.0, (0, 1), per_turn)) + 1 == n
    assert len(bulge_arc((0, 0), (8, 0), 2.0, (0, 1), sk.per_turn_for_segments(7, 8.0, 2.0))) + 1 == 8  # even


# ---------------------------------------------------------------------------------------------- in the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _scale_drag(win, bid, press):
    prj = win.project
    win._after_model_change()  # drawn once, as in the app (the first drawing forgets an older drag)
    lo, hi = np.array(prj.building(bid).polygon.bounds[:2]), np.array(prj.building(bid).polygon.bounds[2:])
    ctr = (lo + hi) / 2
    prj.checkpoint()
    d = {"kind": "scale", "ids": [bid], "mids": [], "pos": np.array([*press, 1.0]), "origin": (*ctr, 0.0),
         "copy": None, "r0": float(np.hypot(*(np.array(press) - ctr))), "base": prj.item_pose([bid], [])}
    win._remember_drag(d)
    return d


def _size(win, bid):
    x0, y0, x1, y1 = win.project.building(bid).polygon.bounds
    return x1 - x0, y1 - y0


def test_scale_takes_a_typed_length_on_the_side_dragged(win):
    b = win.project.add_building(box(0, 0, 8, 4), 3.0, base_z=0.0)
    _scale_drag(win, b.id, (8.0, 2.0))  # pressed on the east wall: the width
    undo = len(win.project._undo)
    win._cmd_submit("10m")
    assert _size(win, b.id) == pytest.approx((10.0, 5.0))
    assert len(win.project._undo) == undo  # one undo step with the drag
    win._cmd_submit("600cm")  # another length replaces it
    assert _size(win, b.id) == pytest.approx((6.0, 3.0))


def test_scale_length_on_the_north_side_sets_the_depth(win):
    b = win.project.add_building(box(0, 0, 8, 4), 3.0, base_z=0.0)
    _scale_drag(win, b.id, (4.0, 4.0))
    win._cmd_submit("2m")
    assert _size(win, b.id) == pytest.approx((4.0, 2.0))


def test_scale_plain_number_is_still_a_factor(win):
    b = win.project.add_building(box(0, 0, 8, 4), 3.0, base_z=0.0)
    _scale_drag(win, b.id, (8.0, 2.0))
    win._cmd_submit("2")
    assert _size(win, b.id) == pytest.approx((16.0, 8.0))


def test_24s_remakes_the_circle_just_drawn(win):
    win.set_mode("circle")
    win._circle_center = np.array([0.0, 0.0])
    assert win._circle_radius(5.0)
    (b,) = win.project.buildings
    assert len(b.polygon.exterior.coords) - 1 == win.circle_sides.value() == 24
    undo = len(win.project._undo)
    win._cmd_submit("12s")
    (b,) = win.project.buildings
    assert len(b.polygon.exterior.coords) - 1 == 12 == win.circle_sides.value()
    assert len(win.project._undo) == undo  # still one step: Ctrl+Z takes the circle away
    x0, y0, x1, y1 = b.polygon.bounds
    assert (x1 - x0) / 2 == pytest.approx(5.0)


def test_24s_remakes_a_flat_circle_too(win):
    win.new_h.setValue(0.0)
    win.set_mode("circle")
    win._circle_center = np.array([0.0, 0.0])
    assert win._circle_radius(5.0)
    undo = len(win.project._undo)
    win._cmd_submit("12s")
    (m,) = win.project.models
    assert sum(len(p.vertices) for p in m.parts) == 12 and len(win.project._undo) == undo
    win.undo()
    assert not win.project.models
    win._cmd_submit("8s")  # nothing just drawn: only the next one
    assert not win.project.models


def test_24s_before_a_circle_sets_its_sides(win):
    win.set_mode("circle")
    win._cmd_submit("36s")
    assert win.circle_sides.value() == 36
    assert not win.project.buildings


def test_curve_takes_a_radius_and_segments(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 8, 4), 3.0, base_z=0.0)
    win._after_model_change()
    d = win._curve_drag_start({"pos": np.array([4.0, 0.0, 1.0])}, b)
    d["base"] = prj.building_pose([b.id])
    prj.checkpoint()
    win._curve_drag_update(d, 1.0)  # bent 1 m out of the south wall
    win._remember_drag(d)
    win._cmd_submit("5r")
    poly = prj.building(b.id).polygon
    assert poly.bounds[1] == pytest.approx(-2.0, abs=1e-6)  # radius 5 over an 8 m wall: 2 m out
    win._cmd_submit("12s")
    poly = prj.building(b.id).polygon
    assert len(poly.exterior.coords) - 1 == 4 + 11  # 12 pieces: 11 corners along the arc
    assert poly.bounds[1] == pytest.approx(-2.0, abs=1e-6)
    win._cmd_submit("1.5")  # a bulge after it keeps the 12 pieces
    assert len(prj.building(b.id).polygon.exterior.coords) - 1 == 4 + 11


def test_x_goes_to_the_command_line_after_a_copy(win):
    from PySide6 import QtCore, QtGui
    from PySide6.QtCore import Qt

    def press_x():
        e = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_X, Qt.NoModifier, "x")
        return win._type_filter.eventFilter(win.plotter.interactor, e)

    assert not press_x()  # X is the Text tool
    b = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win.project.checkpoint()
    win._remember_drag({"kind": "move", "ids": [b.id], "mids": [], "copy": ([b.id], []), "last": (6.0, 0.0),
                        "base": win.project.item_pose([b.id], [])})
    assert press_x()
    assert win.cmd_bar.edit.text() == "x"


def test_zoom_tool_takes_a_typed_field_of_view(win):
    win.set_mode("zoom")
    win._cmd_submit("50")
    assert win._main_camera().GetViewAngle() == pytest.approx(50.0)
    win._cmd_submit("35deg")
    assert win._main_camera().GetViewAngle() == pytest.approx(35.0)


# ---------------------------------------------------------------------------------------------- Select clicks
def _two_blocks(win, monkeypatch):
    """Two blocks; a click at x < 400 lands on the first, at x >= 400 on the second."""
    a = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    b = win.project.add_building(box(10, 0, 14, 4), 3.0, base_z=0.0)
    win._after_model_change()
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_sticker_at", lambda x, y: None)
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": a.id if x < 400 else b.id, "mid": None,
                                                         "roof": False, "pos": np.zeros(3), "normal": np.zeros(3)})
    win.set_mode("select")
    return a.id, b.id


def _selected(win):
    return set(win._selected_building_ids())


def test_ctrl_click_adds_and_never_takes_out(win, monkeypatch):
    a, b = _two_blocks(win, monkeypatch)
    win.click_at(100, 100, shift=False)
    assert _selected(win) == {a}
    win.click_at(500, 100, ctrl=True, shift=False)
    assert _selected(win) == {a, b}
    win.click_at(100, 100, ctrl=True, shift=False)  # already selected: stays
    assert _selected(win) == {a, b}


def test_shift_click_adds_or_takes_out(win, monkeypatch):
    a, b = _two_blocks(win, monkeypatch)
    win.click_at(100, 100, shift=False)
    win.click_at(500, 100, shift=True)
    assert _selected(win) == {a, b}
    win.click_at(100, 100, shift=True)
    assert _selected(win) == {b}


def test_ctrl_shift_click_takes_out_only(win, monkeypatch):
    a, b = _two_blocks(win, monkeypatch)
    win.click_at(100, 100, shift=False)
    win.click_at(500, 100, ctrl=True, shift=True)  # not selected: stays out
    assert _selected(win) == {a}
    win.click_at(100, 100, ctrl=True, shift=True)
    assert _selected(win) == set()


def test_a_plain_click_still_selects_just_that(win, monkeypatch):
    a, b = _two_blocks(win, monkeypatch)
    win.click_at(100, 100, shift=False)
    win.click_at(500, 100, shift=False)
    assert _selected(win) == {b}


# ---------------------------------------------------------------------------------------------- Push/Pull with Ctrl
def _top(s):
    return int(np.argmax([s.normal(f)[2] for f in range(len(s.faces))]))


def test_ctrl_pull_makes_new_sides_and_leaves_the_walls():
    from postterra_sketchmapper.solid import Solid

    s = Solid.from_prism(box(0, 0, 4, 4), 0.0, 3.0)
    plain = s.push_pull(_top(s), 2.0)
    copy = s.push_pull(_top(s), 2.0, new_sides=True)
    for out in (plain, copy):
        assert out.is_closed() and out.volume() == pytest.approx(4 * 4 * 5)
    assert len(plain.faces) == 6  # the walls stretched up to 5 m
    assert len(copy.faces) == 10  # the old walls (to 3 m) and four new sides above them: a line round at 3 m
    walls = [f for f in range(len(copy.faces)) if abs(copy.normal(f)[2]) < 0.1]
    tops = sorted(round(float(copy.vertices[[i for loop in copy.faces[f] for i in loop], 2].max()), 6) for f in walls)
    assert tops == [3.0] * 4 + [5.0] * 4


def test_ctrl_push_in_is_a_plain_push():
    from postterra_sketchmapper.project import Project

    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    prj.push_pull_face(b.id, (2, 2, 3), (0, 0, 1), -1.0, copy=True)
    s = prj.building(b.id).solid
    assert s is not None and s.volume() == pytest.approx(4 * 4 * 2) and len(s.faces) == 6


def test_ctrl_pull_on_a_block_is_one_undo_step():
    from postterra_sketchmapper.project import Project

    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    undo = len(prj._undo)
    prj.push_pull_face(b.id, (2, 2, 3), (0, 0, 1), 2.0, copy=True)
    s = prj.building(b.id).solid
    assert s.is_closed() and s.volume() == pytest.approx(80.0) and len(s.faces) == 10
    assert len(prj._undo) == undo + 1
    prj.undo()
    assert prj.building(b.id).solid is None and prj.building(b.id).roof_z == pytest.approx(3.0)


def test_ctrl_in_push_pull_means_copy(win, monkeypatch):
    win.set_mode("pushpull")
    iren = win.plotter.iren.interactor
    monkeypatch.setattr(iren, "GetControlKey", lambda: 1)
    assert win._pushpull_copy()
    monkeypatch.setattr(iren, "GetControlKey", lambda: 0)
    assert not win._pushpull_copy()
    win._ctrl_tapped()  # a tap of Ctrl: copying on until tapped again
    assert win._pushpull_copy()
    win._ctrl_tapped()
    assert not win._pushpull_copy()
    win.set_mode("movebld")
    assert not win._pushpull_copy()


def test_ctrl_push_pull_drag_on_a_block(win, monkeypatch):
    """Looking along +y: screen (x, y) is the point (x / 100, -50, y / 100); the top of a 4 x 4 x 3 block dragged
    from 3 m up to 5 m with Ctrl held leaves a line round at 3 m."""
    b = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change()
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([x / 100.0, -50.0, y / 100.0]),
                                                           np.array([0.0, 1.0, 0.0])))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": b.id, "mid": None, "roof": False,
                                                         "pos": np.array([2.0, 2.0, 3.0]),
                                                         "normal": np.array([0.0, 0.0, 1.0])})
    monkeypatch.setattr(win, "_edge_under", lambda x, y, bid: None)
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)
    monkeypatch.setattr(win.plotter.iren.interactor, "GetControlKey", lambda: 1)
    win.set_mode("pushpull")
    undo = len(win.project._undo)
    assert win._begin_drag(200, 300)
    assert win._drag.get("pushcopy") is True
    win._drag_update(200, 500)
    win._end_drag()
    s = win.project.building(b.id).solid
    assert s is not None and s.is_closed() and s.volume() == pytest.approx(80.0) and len(s.faces) == 10
    assert len(win.project._undo) == undo + 1


# ---------------------------------------------------------------------------------------------- Shift / Alt held
def test_the_axis_a_move_goes_along_most():
    assert sk.dominant_axis((3.0, 1.0)) == "x"
    assert sk.dominant_axis((0.5, -2.0, 0.1)) == "y"
    assert sk.dominant_axis((0.1, 0.1, 0.5)) == "z"
    assert sk.dominant_axis((0.0, 0.0)) is None and sk.dominant_axis(None) is None


def _top_view(win, monkeypatch, hit_bid=None):
    """Looking straight down: screen (x, y) is the ground point (x / 100, y / 100)."""
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([x / 100.0, y / 100.0, 50.0]),
                                                           np.array([0.0, 0.0, -1.0])))
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([x / 100.0, y / 100.0, 0.0]))
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)
    if hit_bid is not None:
        monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": hit_bid, "mid": None, "roof": False,
                                                             "pos": np.array([x / 100.0, y / 100.0, 3.0]),
                                                             "normal": np.array([0.0, 0.0, 1.0])})
        monkeypatch.setattr(win, "_edge_under", lambda x, y, bid: None)


def test_shift_held_in_a_move_keeps_it_on_its_axis(win, monkeypatch):
    from PySide6.QtCore import Qt

    b = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    _top_view(win, monkeypatch, b.id)
    win.ortho_on = False
    win.set_mode("movebld")
    assert win._begin_drag(200, 200)
    win._drag_update(500, 250)  # 3 m east, 0.5 m north: mostly red
    monkeypatch.setattr(win, "_mouse_xy", lambda: (500, 250))
    assert win._hold_lock_on(Qt.Key_Shift)
    assert win._drag["lock"] == "x"
    win._drag_update(600, 400)  # 4 m east, 2 m north: held on red
    x0, y0, _x1, _y1 = win.project.building(b.id).polygon.bounds
    assert (x0, y0) == pytest.approx((4.0, 0.0), abs=1e-6)
    monkeypatch.setattr(win, "_mouse_xy", lambda: (600, 400))
    assert win._hold_lock_off(Qt.Key_Shift)  # let go: free again
    assert win._drag["lock"] is None
    x0, y0, _x1, _y1 = win.project.building(b.id).polygon.bounds
    assert (x0, y0) == pytest.approx((4.0, 2.0), abs=1e-6)
    win._end_drag()


def test_alt_held_in_a_line_keeps_the_side_on_its_axis(win, monkeypatch):
    from PySide6.QtCore import Qt

    _top_view(win, monkeypatch)
    win.ortho_on = False
    win.set_mode("poly")
    assert win._poly_click(0, 0)
    monkeypatch.setattr(win, "_mouse_xy", lambda: (300, 50))  # mostly red from the first corner
    assert win._hold_lock_on(Qt.Key_Alt)
    assert win._axis_lock["axis"] == "x"
    assert win._poly_click(500, 120)  # held: straight east
    assert np.allclose(win._draw_pts[-1], (5.0, 0.0), atol=1e-6)
    win._hold_lock_off(Qt.Key_Alt)  # (the click let it go already, as an arrow's lock does)
    assert win._axis_lock is None
    monkeypatch.setattr(win, "_mouse_xy", lambda: (520, 400))  # mostly green from (5, 0)
    assert win._hold_lock_on(Qt.Key_Alt) and win._axis_lock["axis"] == "y"
    assert win._hold_lock_off(Qt.Key_Alt) and win._axis_lock is None  # let go before clicking: free again
    assert win._poly_click(800, 400)  # not held: wherever the mouse is
    assert np.allclose(win._draw_pts[-1], (8.0, 4.0), atol=1e-6)


# ---------------------------------------------------------------------------------------------- Zoom / Orbit keys
def _camera(position, focal=(0.0, 0.0, 0.0)):
    import vtk

    cam = vtk.vtkCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    cam.OrthogonalizeViewUp()
    return cam


def test_free_orbit_keeps_the_distance_and_lets_the_horizon_tilt():
    from postterra_sketchmapper.ui.navigation import orbit_camera

    free, level = _camera((0, -10, 10)), _camera((0, -10, 10))
    sk.free_orbit_camera(free, (0, 0, 0), 60.0, 0.0)
    orbit_camera(level, (0, 0, 0), 60.0, 0.0)
    assert np.linalg.norm(free.GetPosition()) == pytest.approx(np.linalg.norm((0, -10, 10)))
    right = lambda cam: np.cross(np.subtract(cam.GetFocalPoint(), cam.GetPosition()), cam.GetViewUp())  # noqa: E731
    assert abs(right(level)[2]) < 1e-6  # gravity: the horizon stays level
    assert abs(right(free)[2]) > 0.5  # no gravity: it tilts
    sk.free_orbit_camera(free, (0, 0, 0), -60.0, 0.0)  # and back again
    assert np.allclose(free.GetPosition(), (0, -10, 10), atol=1e-9)


class _Iren:
    """What navigation reads from VTK's interactor during a drag."""

    def __init__(self, x, y, shift=False, alt=False):
        self.pos, self.shift, self.alt = (x, y), shift, alt

    def GetEventPosition(self):
        return self.pos

    def GetShiftKey(self):
        return int(self.shift)

    def GetAltKey(self):
        return int(self.alt)

    def GetControlKey(self):
        return 0

    def GetRepeatCount(self):
        return 0


def _nav_drag(win, path, **keys):
    (x0, y0), *rest = path
    win._nav_left_early(_Iren(x0, y0, **keys), "LeftButtonPressEvent")
    for x, y in rest:
        win._nav_move(_Iren(x, y, **keys), "MouseMoveEvent")
    win._nav_release_left(_Iren(*path[-1], **keys), "LeftButtonReleaseEvent")


def test_shift_drag_in_zoom_changes_the_field_of_view(win):
    win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change()
    cam = win._main_camera()
    cam.SetViewAngle(35.0)
    pos = cam.GetPosition()
    win.set_mode("zoom")
    _nav_drag(win, [(300, 200), (300, 300)], shift=True)  # 100 pixels up: 10 degrees narrower
    assert cam.GetViewAngle() == pytest.approx(25.0)
    assert np.allclose(cam.GetPosition(), pos)  # the camera itself stays
    _nav_drag(win, [(300, 300), (300, 200)])  # without Shift: a zoom as before
    assert cam.GetViewAngle() == pytest.approx(25.0) and not np.allclose(cam.GetPosition(), pos)


def test_alt_drag_in_orbit_has_no_gravity(win):
    win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change()
    cam = win._main_camera()
    win.set_mode("orbit")
    _nav_drag(win, [(300, 200), (420, 200)])
    right = lambda: np.cross(np.subtract(cam.GetFocalPoint(), cam.GetPosition()), cam.GetViewUp())  # noqa: E731
    assert abs(right()[2]) < 1e-6
    _nav_drag(win, [(300, 200), (420, 200)], alt=True)
    assert abs(right()[2]) > 1e-3


# ---------------------------------------------------------------------------------------------- Eraser: soften
def _corner(s):
    """The ends of the upright edge at (0, 0) of a prism."""
    return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.0])


def _line_count(s, soft=20.0):
    from postterra_sketchmapper.ui.facetools import solid_edge_lines

    return sum(len(line) - 1 for line in solid_edge_lines(s, soft))


def test_a_softened_line_is_not_drawn_and_a_hardened_one_is():
    from postterra_sketchmapper.solid import Solid

    s = Solid.from_prism(box(0, 0, 4, 4), 0.0, 3.0)
    n = _line_count(s)
    soft = s.marked(*_corner(s), "soft")
    assert _line_count(soft) == n - 1
    assert _line_count(soft.marked(*_corner(s), None)) == n
    round_ = Solid.from_prism(box(0, 0, 4, 4).buffer(2.0, quad_segs=8), 0.0, 3.0)  # soft folds round the corners
    m = _line_count(round_)
    i, j = next((i, j) for i, j in round_.edges() if abs(round_.vertices[i, 2] - round_.vertices[j, 2]) > 1
                and round_.vertices[i, 0] > 4.05 and round_.vertices[i, 1] > 4.05)  # inside a corner's arc
    assert _line_count(round_.marked(round_.vertices[i], round_.vertices[j], "hard")) == m + 1


def test_a_mark_is_only_for_an_edge():
    from postterra_sketchmapper.solid import FaceError, Solid

    s = Solid.from_prism(box(0, 0, 4, 4), 0.0, 3.0)
    with pytest.raises(FaceError):
        s.marked((0, 0, 0), (4, 4, 3), "soft")


def test_marks_move_turn_save_and_stay_through_edits():
    from postterra_sketchmapper.solid import Solid, mark_key

    s = Solid.from_prism(box(0, 0, 4, 4), 0.0, 3.0).marked(*_corner(None), "soft")
    a = np.eye(4)
    a[:3, 3] = (10.0, 5.0, 0.0)
    moved = s.transformed(a)
    assert moved.marks == {mark_key((10, 5, 0), (10, 5, 3)): "soft"}
    assert Solid.from_dict(moved.to_dict()).marks == moved.marks
    assert s.scaled_z(0.0, 2.0).marks == {mark_key((0, 0, 0), (0, 0, 6)): "soft"}


def test_softening_on_a_block_is_one_undo_step_and_survives_a_push():
    from postterra_sketchmapper.project import Project
    from postterra_sketchmapper.solid import mark_key

    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    undo = len(prj._undo)
    prj.mark_edge(b.id, (0, 0, 0), (0, 0, 3), "soft")
    assert len(prj._undo) == undo + 1
    key = mark_key((0, 0, 0), (0, 0, 3))
    assert prj.building(b.id).solid.marks == {key: "soft"}
    prj.push_pull_face(b.id, (4, 2, 1.5), (1, 0, 0), 1.0)  # the east wall out: the west corner line is still there
    assert prj.building(b.id).solid.marks == {key: "soft"}
    prj.mark_edge(b.id, (0, 0, 0), (0, 0, 3), None)  # back to normal: none, and it stays none
    assert not prj.building(b.id).solid.marks
    prj.push_pull_face(b.id, (5, 2, 1.5), (1, 0, 0), 1.0)
    assert not prj.building(b.id).solid.marks
    prj.undo()
    prj.undo()
    assert prj.building(b.id).solid.marks == {key: "soft"}


def test_eraser_ctrl_softens_and_alt_shows_again(win, monkeypatch):
    from postterra_sketchmapper.project import _solid_of
    from postterra_sketchmapper.solid import mark_key

    b = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change()
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": b.id, "mid": None, "roof": False,
                                                         "pos": np.zeros(3), "normal": np.array([0.0, -1.0, 0.0])})
    monkeypatch.setattr(win, "_su_edge_near", lambda x, y, bid: (np.array([0.0, 0, 0]), np.array([0.0, 0, 3])))
    monkeypatch.setattr(win, "_sticker_at", lambda x, y: None)
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    key = mark_key((0, 0, 0), (0, 0, 3))
    win.set_mode("eraser")
    monkeypatch.setattr(win, "_su_alt_held", lambda: False)
    assert win.click_at(100, 100, ctrl=True)
    assert _solid_of(win.project.building(b.id)).marks == {key: "soft"}
    assert win.project.building(b.id) is not None  # softened, not erased
    monkeypatch.setattr(win, "_su_alt_held", lambda: True)
    assert win.click_at(100, 100)
    assert _solid_of(win.project.building(b.id)).marks == {key: "hard"}
    assert win.click_at(100, 100)
    assert not _solid_of(win.project.building(b.id)).marks


# ---------------------------------------------------------------------------------------------- Flip / Protractor
def test_flip_along_with_ctrl_flips_a_copy(win):
    b = win.project.add_building(box(0, 0, 4, 2), 3.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    win._set_selection({b.id}, set())
    assert win.flip_selection("x", copy=True)
    assert len(win.project.buildings) == 2  # the original and its flipped copy
    assert win.flip_selection("y", copy=False)
    assert len(win.project.buildings) == 2


def test_ctrl_tap_in_the_protractor_measures_only(win):
    win.set_mode("protractor")
    guides = len(win.guides)
    win._ctrl_tapped()
    assert win.add_angle_guide((0.0, 0.0, 0.0), (1.0, 0.0), 30.0)
    assert len(win.guides) == guides  # measured only
    assert "30.0°" in win.statusBar().currentMessage()
    win._ctrl_tapped()
    assert win.add_angle_guide((0.0, 0.0, 0.0), (1.0, 0.0), 30.0)
    assert len(win.guides) == guides + 1


# ---------------------------------------------------------------------------------------------- Line on a face
def test_a_typed_length_draws_a_line_on_a_wall(win, monkeypatch):
    """Looking straight at the front wall: screen (x, y) is the wall's point (x / 100, 0, y / 100)."""
    b = win.project.add_building(box(0, 0, 10, 4), 6.0, base_z=0.0)
    win._after_model_change()
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([x / 100.0, -50.0, y / 100.0]),
                                                           np.array([0.0, 1.0, 0.0])))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": b.id, "mid": None, "roof": False,
                                                         "pos": np.array([x / 100.0, 0.0, y / 100.0]),
                                                         "normal": np.array([0.0, -1.0, 0.0])})
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)
    win.set_mode("line")
    assert win.click_at(300, 0)  # on the floor edge of the front wall
    win._last_mouse = (300, 250)  # the mouse above it: straight up
    assert win._face_typed("2")
    assert np.allclose(win._face_draw["path"][-1], (3.0, 0.0, 2.0), atol=1e-6)
    win._last_mouse = (600, 200)  # then across
    assert win._face_typed("150cm")
    assert np.allclose(win._face_draw["path"][-1], (4.5, 0.0, 2.0), atol=1e-6)
    assert win._face_typed("R")  # the other typed words go on as before (R: round the walls)


# ---------------------------------------------------------------------------------------------- Lasso: Alt
@pytest.mark.parametrize("keys, want", [((False, False, True), {1, 2, 3}),  # Alt adds
                                        ((False, True, True), {1}),  # Shift+Alt takes out
                                        ((True, False, False), {1, 2, 3}),  # Ctrl adds (as before)
                                        ((False, False, False), {2, 3})])  # nothing held: just what it rings
def test_lasso_alt_adds_and_shift_alt_takes_out(win, monkeypatch, keys, want):
    ids = [win.project.add_building(box(10 * i, 0, 10 * i + 4, 4), 3.0).id for i in range(3)]
    win._after_model_change()
    win._set_selection({ids[0], ids[1]}, set())
    monkeypatch.setattr(win, "items_in_box", lambda ren, shape, crossing: ({ids[1], ids[2]}, set()))
    iren = win.plotter.iren.interactor
    ctrl, shift, alt = keys
    iren.SetControlKey(int(ctrl))
    iren.SetShiftKey(int(shift))
    iren.SetAltKey(int(alt))
    try:
        loop = [(0, 0), (50, 0), (50, 50), (0, 50)]
        win._end_box({"kind": "box", "press": (0, 0), "end": (0, 50), "started": True, "ren": None,
                      "lasso": True, "loop": loop})
    finally:
        iren.SetControlKey(0)
        iren.SetShiftKey(0)
        iren.SetAltKey(0)
    assert set(win._selected_building_ids()) == {ids[i - 1] for i in want}


class _SlantRenderer:
    """A fixed slanted view: world (x, y, z) shows at pixel (100x + 30y, 100z + 30y)."""

    def SetWorldPoint(self, x, y, z, w):
        self._p = (x, y, z)

    def WorldToDisplay(self):
        pass

    def GetDisplayPoint(self):
        x, y, z = self._p
        return (100 * x + 30 * y, 100 * z + 30 * y, 0.0)


def test_the_eraser_finds_the_line_under_the_mouse(win, monkeypatch):
    b = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change()
    monkeypatch.setattr(win, "_renderer_at", lambda x, y: _SlantRenderer())
    ends = win._su_edge_near(403, 150, b.id)  # 3 pixels from the upright corner line at (4, 0)
    assert sorted(map(tuple, np.round(ends, 6))) == [(4.0, 0.0, 0.0), (4.0, 0.0, 3.0)]
    assert win._su_edge_near(200, 150, b.id) is None  # in the middle of the front wall: no line near
