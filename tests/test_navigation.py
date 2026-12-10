"""Moving round the model as in SketchUp (ui/navigation.py): the wheel zooms at the mouse with no limit, the orbit
keeps the horizon level, a pan keeps the point under the mouse; and the tools have SketchUp's keys."""
import math

import numpy as np
import pytest
import vtk

from postterra_sketchmapper.ui.navigation import (MAX_PITCH, ZOOM_STEP, FramePacer, centre_camera, orbit_camera,
                                                  pan_camera, zoom_camera, zoom_window_camera)

VIEW = (1000, 600)


def _camera(pos=(30.0, -40.0, 25.0), focal=(0.0, 0.0, 0.0), parallel=False, up=(0.0, 0.0, 1.0)):
    cam = vtk.vtkCamera()
    cam.SetPosition(*pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)
    cam.OrthogonalizeViewUp()
    cam.SetParallelProjection(parallel)
    cam.SetParallelScale(20.0)
    cam.SetClippingRange(0.001, 1e9)
    return cam


def _pixel(cam, p, view=VIEW):
    """Where world point *p* is drawn in a view of *view* pixels (y up)."""
    w, h = view
    m = cam.GetCompositeProjectionTransformMatrix(w / h, -1, 1)
    v = [sum(m.GetElement(i, j) * c for j, c in enumerate((*p, 1.0))) for i in range(4)]
    return np.array([(v[0] / v[3] + 1) * w / 2, (v[1] / v[3] + 1) * h / 2])


def _pos(cam):
    return np.array(cam.GetPosition())


def _dop(cam):
    return np.array(cam.GetDirectionOfProjection())


def _pitch(cam):
    return math.degrees(math.asin(_dop(cam)[2]))


def _heading(cam):
    d = _dop(cam)
    return math.degrees(math.atan2(d[1], d[0]))


def test_a_wheel_notch_goes_a_fifth_of_the_way_and_keeps_the_point_under_the_mouse():
    cam = _camera()
    p = np.array([6.0, 4.0, 3.0])  # off the middle of the view
    px, d0, dop = _pixel(cam, p), np.linalg.norm(p - _pos(cam)), _dop(cam)
    ahead = zoom_camera(cam, p, 1, floor=0.05)
    assert np.linalg.norm(p - _pos(cam)) == pytest.approx(d0 * (1 - ZOOM_STEP))
    assert ahead == pytest.approx(d0 * (1 - ZOOM_STEP))
    assert np.allclose(_pixel(cam, p), px, atol=1e-6)
    assert np.allclose(_dop(cam), dop)  # zooming does not turn the view


def test_the_wheel_has_no_limit_it_slows_near_the_point_then_goes_through_it():
    cam = _camera()
    p = np.array([6.0, 4.0, 3.0])
    u = (p - _pos(cam)) / np.linalg.norm(p - _pos(cam))
    start, d0 = _pos(cam), np.linalg.norm(p - _pos(cam))
    along = []
    for _ in range(120):
        zoom_camera(cam, p, 1, floor=0.1)
        along.append(float(np.dot(_pos(cam) - start, u)))
    assert all(b > a for a, b in zip(along, along[1:]))  # every notch moves in: it never sticks
    assert along[-1] > d0 + 1.0  # and it carries on past the point


def test_zooming_out_has_no_end_and_out_undoes_in():
    cam = _camera()
    p = np.array([6.0, 4.0, 3.0])
    c0 = _pos(cam)
    for _ in range(3):
        zoom_camera(cam, p, 1, floor=0.05)
    for _ in range(3):
        zoom_camera(cam, p, -1, floor=0.05)
    assert np.allclose(_pos(cam), c0)
    d0 = np.linalg.norm(p - c0)
    for _ in range(100):
        zoom_camera(cam, p, -1, floor=0.05)
    assert np.linalg.norm(p - _pos(cam)) > 1e6 * d0


def test_a_touchpad_fraction_of_a_notch_zooms_a_fraction():
    cam = _camera()
    p = np.array([0.0, 0.0, 0.0])
    d0 = np.linalg.norm(p - _pos(cam))
    zoom_camera(cam, p, 0.25, floor=0.05)
    assert np.linalg.norm(p - _pos(cam)) == pytest.approx(d0 * (1 - ZOOM_STEP) ** 0.25)


def test_a_flat_view_zooms_about_the_mouse():
    cam = _camera(pos=(0.0, 0.0, 100.0), focal=(0.0, 0.0, 0.0), parallel=True, up=(0.0, 1.0, 0.0))
    p = np.array([12.0, -7.0, 0.0])
    px = _pixel(cam, p)
    for _ in range(4):
        zoom_camera(cam, p, 1, floor=0.05)
    assert cam.GetParallelScale() == pytest.approx(20.0 * (1 - ZOOM_STEP) ** 4)
    assert np.allclose(_pixel(cam, p), px, atol=1e-6)
    assert np.allclose(_dop(cam), (0, 0, -1))


def test_the_orbit_turns_about_the_pivot_and_keeps_the_horizon_level():
    cam = _camera()
    pivot = np.array([5.0, 2.0, 1.0])
    r0, pitch0, heading0 = np.linalg.norm(_pos(cam) - pivot), _pitch(cam), _heading(cam)
    orbit_camera(cam, pivot, 30.0, 10.0)
    assert np.linalg.norm(_pos(cam) - pivot) == pytest.approx(r0)
    assert (_heading(cam) - heading0) % 360 == pytest.approx(30.0)
    assert _pitch(cam) == pytest.approx(pitch0 - 10.0)  # the camera rose: it looks further down
    right = np.cross(_dop(cam), cam.GetViewUp())
    assert abs(right[2]) < 1e-9  # the screen's right stays level


def test_the_orbit_stops_short_of_straight_down_and_starts_from_a_plan():
    cam = _camera()
    orbit_camera(cam, (0, 0, 0), 0.0, 500.0)
    assert _pitch(cam) == pytest.approx(-MAX_PITCH)
    orbit_camera(cam, (0, 0, 0), 0.0, -500.0)
    assert _pitch(cam) == pytest.approx(MAX_PITCH)
    plan = _camera(pos=(0.0, 0.0, 50.0), focal=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))  # straight down, north up
    orbit_camera(plan, (0, 0, 0), 20.0, 0.0)
    assert np.all(np.isfinite(_pos(plan))) and _pitch(plan) == pytest.approx(-MAX_PITCH)
    assert abs(np.cross(_dop(plan), plan.GetViewUp())[2]) < 1e-9


@pytest.mark.parametrize("parallel", [False, True])
def test_a_pan_keeps_the_point_under_the_mouse(parallel):
    cam = _camera(parallel=parallel)
    p = np.array([4.0, -3.0, 2.0])
    depth = float(np.dot(p - _pos(cam), _dop(cam)))
    px = _pixel(cam, p)
    pan_camera(cam, 40, -25, depth, VIEW)
    assert np.allclose(_pixel(cam, p), px + (40, -25), atol=1e-6)


def test_frame_pacer_coalesces_moves_and_draws_the_latest_position(qapp):
    from PySide6 import QtTest

    renders = []
    pacer = FramePacer(None, lambda: renders.append(1), fps=100)
    pacer.request()
    pacer.request()
    pacer.request()
    assert len(renders) == 1
    pacer.flush()
    assert len(renders) == 2
    pacer.flush()
    assert len(renders) == 2
    QtTest.QTest.qWait(12)
    pacer.request()
    assert len(renders) == 3


def test_centre_and_zoom_window():
    cam = _camera()
    p = np.array([8.0, 5.0, 2.0])
    assert centre_camera(cam, p)
    assert np.allclose(_pixel(cam, p), (500, 300), atol=1e-6)
    depth = float(np.dot(p - _pos(cam), _dop(cam)))
    assert zoom_window_camera(cam, p, 0.1)
    assert float(np.dot(p - _pos(cam), _dop(cam))) == pytest.approx(depth * 0.1)
    assert np.allclose(_pixel(cam, p), (500, 300), atol=1e-6)
    assert not centre_camera(cam, _pos(cam) - 5 * _dop(cam))  # behind the camera


def test_the_tools_have_sketchups_keys_and_no_key_is_used_twice():
    from postterra_sketchmapper.gui import CAMERA_TOOLS, TOOLS

    keys = {mode: key for mode, _label, key, _tip in TOOLS + CAMERA_TOOLS}
    sketchup = {"select": "Space", "line": "L", "rect": "R", "circle": "C", "curve": "A", "pushpull": "P",
                "offset": "F", "movebld": "M", "rotatebld": "Q", "scalebld": "S", "eraser": "E", "paint": "B",
                "tape": "T", "orbit": "O", "pan": "H", "zoom": "Z"}
    assert {m: keys[m] for m in sketchup} == sketchup
    assert len(set(keys.values())) == len(keys)
    # SketchUp's own keys for things this app does differently are not given to other tools
    assert not {"G", "K", "I", "Shift+Z", "Shift+S"} & set(keys.values())
