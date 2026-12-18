"""The pure parts of ui/sketchup_tools.py: Walk / Look Around camera moves, Protractor angles, Rotated Rectangle and
where 3D Text's letters face."""
import math

import numpy as np
import pytest

from postterra_sketchmapper.ui import sketchup_tools as st


def test_look_around_turns_left_and_up_but_never_over():
    pos, focal = (0, 0, 1.7), (0, 10, 1.7)  # looking north
    f = st.look_around(pos, focal, 90.0, 0.0)  # 90° left: west
    assert np.allclose(f, [-10, 0, 1.7], atol=1e-9)
    f = st.look_around(pos, focal, 0.0, 30.0)
    assert np.allclose(f, [0, 10 * math.cos(math.radians(30)), 1.7 + 10 * math.sin(math.radians(30))])
    f = st.look_around(pos, focal, 0.0, 200.0)  # clamped at 85° up
    d = (f - np.array(pos)) / 10.0
    assert math.degrees(math.asin(d[2])) == pytest.approx(85.0)
    assert np.linalg.norm(f - np.array(pos)) == pytest.approx(10.0)


def test_walk_moves_level_whatever_the_head_does():
    pos, focal = np.array([0.0, 0.0, 1.7]), np.array([0.0, 10.0, -3.0])  # looking north and down
    p, f = st.walk_camera(pos, focal, forward=2.0)
    assert np.allclose(p, [0, 2, 1.7]) and np.allclose(f - p, focal - pos)  # level step, same look
    p, f = st.walk_camera(pos, focal, right=1.0, up=0.5)
    assert np.allclose(p, [1, 0, 2.2])  # right of north is east
    p, f = st.walk_camera(pos, (0, 10, 1.7), yaw_deg=-90.0)  # a right turn: now facing east
    assert np.allclose(f, [10, 0, 1.7], atol=1e-9)
    p, f = st.walk_camera(pos, (0, 0, -5.0), forward=1.0)  # looking straight down still walks (north)
    assert np.allclose(p, [0, 1, 1.7])


@pytest.mark.parametrize("text, deg", [("30", 30.0), ("-45°", -45.0), ("12.5 deg", 12.5), ("1:1", 45.0),
                                       ("1:2", math.degrees(math.atan(0.5))), ("1:0", 90.0)])
def test_parse_angle(text, deg):
    assert st.parse_angle(text) == pytest.approx(deg)


@pytest.mark.parametrize("text", ["", "abc", "0:0", "1:x"])
def test_parse_angle_refuses(text):
    assert st.parse_angle(text) is None


def test_turn_and_signed_angle():
    assert np.allclose(st.turn((1, 0), 90), [0, 1], atol=1e-12)
    assert st.signed_angle((1, 0), (0, 1)) == pytest.approx(90.0)
    assert st.signed_angle((1, 0), (1, -1)) == pytest.approx(-45.0)
    assert st.signed_angle((0, 1), st.turn((0, 1), 37.5)) == pytest.approx(37.5)


def test_rotated_rectangle_any_angle_and_side():
    a, b = (0, 0), (3, 4)  # a 5 m side at 53°
    left = st.rotated_rectangle(a, b, 2.0)
    right = st.rotated_rectangle(a, b, -2.0)
    assert left.area == pytest.approx(10.0) and right.area == pytest.approx(10.0)
    assert left.exterior.is_ccw and right.exterior.is_ccw
    assert left.contains(st_point(0.5, 1.5)) and right.contains(st_point(1.5, 0.5))
    assert st.side_offset(a, b, (-4, 3)) == pytest.approx(5.0)
    assert st.side_offset(a, b, (4, -3)) == pytest.approx(-5.0)


def st_point(x, y):
    from shapely.geometry import Point

    return Point(x, y)


def test_text_axes_on_walls_roofs_and_ceilings():
    r, u = st.text_axes((0, -1, 0), (1, 0, 0))  # a wall facing south: reads east, upright
    assert np.allclose(r, [1, 0, 0]) and np.allclose(u, [0, 0, 1])
    assert np.allclose(np.cross(r, u), [0, -1, 0])  # extruded out of the wall
    r, u = st.text_axes((1, 0, 0), (0, 1, 0))  # a wall facing east: reads north
    assert np.allclose(r, [0, 1, 0]) and np.allclose(np.cross(r, u), [1, 0, 0])
    r, u = st.text_axes((0, 0, 1), (0.6, 0.8, 0.3))  # flat on a roof: along the screen's right, level
    assert np.allclose(r, [0.6, 0.8, 0]) and np.allclose(np.cross(r, u), [0, 0, 1])
    s = math.sqrt(0.5)
    r, u = st.text_axes((0, -s, s), (1, 0, 0))  # a 45° roof slope facing south: reads east, up the slope
    assert np.allclose(r, [1, 0, 0]) and np.allclose(u, [0, s, s])
    r, u = st.text_axes((0, 0, -1), (1, 0, 0))  # a ceiling: faces down
    assert np.allclose(np.cross(r, u), [0, 0, -1])


def test_typed_numbers():
    assert st._numbers("3") == [3.0]
    assert st._numbers("3,5") == [3.0, 5.0]
    assert st._numbers(" 2.5m ; 4 ") == [2.5, 4.0]
    assert st._numbers("abc") == [] and st._numbers("") == []


def test_profile_icons_draw(qapp):
    from postterra_sketchmapper import sketchup_shapes as ss

    for p in ss.SWEEP_PROFILES.values():
        assert not st.profile_icon(p["pts"]).isNull()
    for p in ss.LATHE_PROFILES.values():
        assert not st.profile_icon(st._lathe_outline(p["pts"])).isNull()


def test_the_3d_text_box_gives_back_its_settings(qapp):
    """IngeTrazo's box (ui/inge_text3d.py): one line, lengths typed, Extruded 0 = flat; align and colour kept."""
    s = {"text": "Line one\nLine two", "family": "Arial", "bold": True, "italic": False, "align": "center",
         "height": 2.5, "depth": 0.0, "colour": (10, 20, 30)}
    dlg = st.Text3DDialog(None, s)
    out = dlg.settings()
    assert out["text"] == "Line one Line two" and out["bold"] and not out["italic"] and out["align"] == "center"
    assert out["height"] == pytest.approx(2.5) and out["depth"] == 0.0 and out["colour"] == (10, 20, 30)
    dlg.depth.setText("30cm")
    assert dlg.settings()["depth"] == pytest.approx(0.3) and dlg.ok_button.isEnabled()
    dlg.height_box.setText("0.5mm")  # under 1 mm
    assert not dlg.ok_button.isEnabled()
    dlg.deleteLater()
    d = st.Text3DDialog(None, None).settings()
    assert d["bold"] and d["height"] == pytest.approx(0.25) and d["depth"] == pytest.approx(0.05)
