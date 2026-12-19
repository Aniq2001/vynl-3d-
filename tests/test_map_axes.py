"""The owner's video of 18 December: tracing a turned building on a map, the sides must snap along the building, not
to the map's north and east. The axes turn to the photo's edges round the shape's first point (map_axes.py)."""
import math

import cv2
import numpy as np
import pytest

from postterra_sketchmapper import map_axes
from test_erase_edges import aim, px, win  # noqa: F401
from test_map_texture_copy import _add_geotiff_ground_model

ANGLE = 20.0


def _photo(angle=ANGLE, n=600, size=120.0):
    """A map 120 m a side: grey ground, a building 60 x 30 m turned *angle* degrees at the middle, a small one beside."""
    big = np.full((4 * n, 4 * n, 3), (95, 100, 98), np.uint8)
    s = 4 * n / size
    for (cx, cy), (w, h) in (((0, 0), (60, 30)), ((-35, 35), (14, 9))):
        c = (4 * n / 2 + cx * s, 4 * n / 2 - cy * s)
        box = cv2.boxPoints((c, (w * s, h * s), -angle))
        cv2.fillPoly(big, [box.astype(np.int32)], (70, 80, 120))
    img = cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(3)
    return np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)


def test_the_direction_of_a_turned_building_is_found():
    for a in (0.0, 7.0, 20.0, -33.0):
        got = map_axes.edge_angle(_photo(a))
        assert got == pytest.approx(a, abs=1.5)
    rng = np.random.default_rng(1)
    assert map_axes.edge_angle(np.clip(100 + rng.normal(0, 25, (300, 300, 3)), 0, 255)) is None  # grass: no turn


def test_tracing_a_turned_building_on_the_map_snaps_along_it(win, tmp_path):  # noqa: F811
    prj = win.project
    corners = np.array([[-60.0, 60.0], [60.0, 60.0], [60.0, -60.0], [-60.0, -60.0]])
    _add_geotiff_ground_model(prj, tmp_path, name="ortho.tif", img=_photo(), corners=corners, lock_group=True)
    win._after_model_change()
    aim(win, (0.0, -1.0, 150.0), (0.0, 0.0, 0.0))
    t = math.radians(ANGLE)
    along, across = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    a = -30 * along - 15 * across  # a corner of the building
    win.set_mode("freehand")
    assert win.click_at(*px(win, (*a, 0.0)))
    assert win._infer_axes_angle() == pytest.approx(ANGLE, abs=1.0)
    assert "follow the building" in win.statusBar().currentMessage()
    off = math.radians(ANGLE + 2.0)  # the mouse 2 degrees off the building's side, 50 m along
    q = a + 50 * np.array([math.cos(off), math.sin(off)])
    p = win._plan_point(*px(win, (*q, 0.0)), base=np.array([*a, 0.0]))
    d = p[:2] - a
    assert abs(math.degrees(math.atan2(d[1], d[0])) - ANGLE) < 0.3  # on the building's own red axis
    win._set_toggle("AXIS", False)
    assert win._infer_axes_angle() == 0.0  # AXIS off: no turned axes either
    win._set_toggle("AXIS", True)
