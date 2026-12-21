"""The owner, 18 December: axis snapping can be turned off and on (AXIS on the status row, F6). Off, a line drawn
near the red/green/blue direction goes where the mouse is; on, it snaps onto the axis as before. Arrow keys still hold
an axis either way."""
import numpy as np

from test_erase_edges import aim, px, win  # noqa: F401


def test_the_axis_switch_turns_axis_snapping_off_and_on(win):  # noqa: F811
    assert win._toggle_state("AXIS") is True and "AXIS" in win.cmd_bar.buttons
    aim(win, (5, -18, 8), (5, 0, 2))
    base = np.array([0.0, 0.0, 3.0])
    x, y = px(win, (6.0, 0.0, 3.0))  # just beside the red axis through the base, a few pixels off it
    y += 4
    on = win._md_point(x, y, base, [base])
    assert on is not None and on[1] == "x"  # snapped onto the red axis
    win._set_toggle("AXIS", False)
    assert win.axis_snap_on is False and not win.cmd_bar.buttons["AXIS"].isChecked()
    assert "AXIS off" in win.statusBar().currentMessage()
    off = win._md_point(x, y, base, [base])
    assert off is None or off[1] is None  # no axis snap
    win._set_toggle("AXIS", True)
    assert win._md_point(x, y, base, [base])[1] == "x"


def test_the_axis_switch_is_remembered_for_the_next_start(win):  # noqa: F811
    from postterra_sketchmapper import gui

    win._set_toggle("AXIS", False)
    w2 = gui.MainWindow()
    try:
        assert w2.axis_snap_on is False and not w2.cmd_bar.buttons["AXIS"].isChecked()
        w2._set_toggle("AXIS", True)
    finally:
        w2._may_close = lambda *a: True
        w2.close()
    w3 = gui.MainWindow()
    try:
        assert w3.axis_snap_on is True and w3.cmd_bar.buttons["AXIS"].isChecked()
    finally:
        w3._may_close = lambda *a: True
        w3.close()


def _angle(win, degrees, length=10.0):
    """The angle of a line drawn on the ground from (1.3, 1.7) with the mouse at *degrees* from the red axis."""
    a = np.radians(degrees)
    base = np.array([1.3, 1.7, 0.0])
    p, _snap = win._cad_xy(base[:2] + length * np.array([np.cos(a), np.sin(a)]), base=base)
    d = np.asarray(p, float)[:2] - base[:2]
    return float(np.degrees(np.arctan2(d[1], d[0])))


def test_axis_off_lets_a_line_on_the_ground_go_where_the_mouse_is(win):  # noqa: F811
    win._set_toggle("SNAP", False)
    for near, axis in ((2.0, 0.0), (88.0, 90.0)):
        assert abs(_angle(win, near) - axis) < 1e-6  # on: pulled straight
    win._set_toggle("AXIS", False)
    for near in (2.0, 88.0):
        assert abs(_angle(win, near) - near) < 1e-6  # off: where the mouse is
    win._set_toggle("AXIS", True)
    assert abs(_angle(win, 2.0)) < 1e-6


def test_axis_off_also_frees_lines_when_the_drawing_axes_are_turned(win):  # noqa: F811
    win._set_toggle("SNAP", False)
    win.project.axes = {"origin": (0.0, 0.0, 0.0), "angle": 30.0}
    assert win.axes_turned()
    assert abs(_angle(win, 32.0) - 30.0) < 1e-6
    win._set_toggle("AXIS", False)
    assert abs(_angle(win, 32.0) - 32.0) < 1e-6


def test_axis_off_leaves_no_axis_held_and_still_rounds_to_the_snap_step(win):  # noqa: F811
    _angle(win, 2.0)
    win._set_toggle("AXIS", False)
    base = np.array([0.0, 0.0, 0.0])
    p, _snap = win._cad_xy(np.array([8.012, 0.231]), base=base)
    assert np.allclose(np.asarray(p, float)[:2], (8.0, 0.25))  # SNAP is on: 5 cm steps, not the axis
    assert win._axis_hit is None


def test_ortho_still_keeps_lines_square_with_axis_off(win):  # noqa: F811
    win._set_toggle("SNAP", False)
    win._set_toggle("AXIS", False)
    win._set_toggle("ORTHO", True)
    assert abs(_angle(win, 30.0)) < 1e-6


def test_axis_off_lets_a_line_on_a_wall_go_where_the_mouse_is(win):  # noqa: F811
    from shapely.geometry import box

    from postterra_sketchmapper.solid import Solid

    win._set_toggle("SNAP", False)
    wall = Solid.from_prism(box(0.0, 0.0, 10.0, 6.0), 0.0, 4.0)
    fd = {"solid": wall, "face": wall.face_at((5.0, 0.0, 2.0), (0, -1, 0)), "normal": np.array([0.0, -1.0, 0.0])}
    start, mouse = np.array([3.0, 0.0, 1.5]), np.array([6.0, 0.0, 1.8])  # 5.7 degrees off level
    on, _kind = win._line_point(fd, mouse, start)
    assert np.allclose(on, (6.0, 0.0, 1.5), atol=1e-6)  # on: made level
    win._set_toggle("AXIS", False)
    off, _kind = win._line_point(fd, mouse, start)
    assert np.allclose(off, mouse, atol=1e-6)  # off: where the mouse is
