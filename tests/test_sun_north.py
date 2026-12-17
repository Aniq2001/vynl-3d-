"""The sun by the Location's north (sun_study.sun_turned; gui.apply_sun asks it)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import gui
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.sun_study import sun_turned

from test_panel_facts import fresh, win  # noqa: F401  (fixtures)

EAST = np.array([0.8, 0.0, 0.6])


def test_turned_by_the_location():
    prj = Project()
    assert np.allclose(sun_turned(prj, EAST), EAST)
    prj.set_location(lat=1.55, lon=110.35)
    assert np.allclose(sun_turned(prj, EAST), EAST, atol=1e-4)
    prj.set_location(lat=1.55, lon=110.35, north=90.0)  # the drawing's +Y points east: so does the sun
    assert np.allclose(sun_turned(prj, EAST), [0, 0.8, 0.6], atol=1e-4)
    prj.set_location(lat=1.55, lon=110.35, north=-30.0)
    v = sun_turned(prj, EAST)
    assert np.linalg.norm(v) == pytest.approx(1.0) and np.degrees(np.arctan2(v[1], v[0])) == pytest.approx(-30, abs=.02)


def test_the_window_lights_by_it(fresh):  # noqa: F811
    if not hasattr(gui, "sun_turned"):
        pytest.skip("gui.apply_sun does not ask sun_turned yet")
    win, prj = fresh, fresh.project
    prj.add_building(box(0, 0, 10, 6), 5.0)
    prj.set_location(lat=1.55, lon=110.35)
    win._after_model_change(select=[])
    win.sun_time.setValue(36)  # 9:00 solar time: in the east
    win.sun_on.setChecked(True)
    try:
        assert win._sun_vec[0] > 0.3 and abs(win._sun_vec[1]) < win._sun_vec[0]
        was = win._sun_vec.copy()
        prj.set_location(lat=1.55, lon=110.35, north=90.0)  # only its Turn
        win._after_model_change(select=[])
        assert win._sun_vec[1] == pytest.approx(was[0], abs=1e-3) and win._sun_vec[0] == pytest.approx(-was[1], abs=1e-3)
        light = np.array(win._sun_scene_light.position) - np.array(win._sun_scene_light.focal_point)
        assert np.allclose(light / np.linalg.norm(light), win._sun_vec, atol=1e-6)
    finally:
        win.sun_on.setChecked(False)
