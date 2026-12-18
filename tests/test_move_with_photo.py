"""Moving a building with a ground photo chosen too keeps it on the ground (user's scene, 2026-12-18).

The Move tool's Free 3D drag slides things in the plane facing the camera, so dragging up the screen lifts what
moves. It is meant for models that really move in 3D. A flat ground photo stays on the ground, and a locked one
does not move at all, so neither may turn a building's flat move into a lift: in the user's scene a building
chosen with its locked map photo ended 32.6 m north and 6.3 m up, off its roof in the photo."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.freemove_tools import FreeMoveTools

CAMERA = np.array([0.0, -50.0, 257.0])  # a near-top-down view looking north, about 79 degrees down


class _DragHost(FreeMoveTools):
    def __init__(self, prj):
        self.project = prj
        self._free_3d = True  # the Move tool's default
        self.ortho_on = False
        self.model_actors, self.model_objs = [], []
        self.plotter = SimpleNamespace(
            camera=SimpleNamespace(focal_point=(0.0, 0.0, 0.0), position=tuple(CAMERA)),
            iren=SimpleNamespace(interactor=SimpleNamespace(GetAltKey=lambda: 0)),
        )

    def _snap_step(self):
        return 0.0

    def _move_lock(self, d):
        return None


def _scene(tmp_path, locked=True):
    from PIL import Image

    prj = Project()
    b = prj.add_building(box(-10, -5, 10, 5), height=6.0)
    photo = tmp_path / "map.png"
    Image.new("RGB", (40, 30), (90, 120, 160)).save(photo)
    m = prj.add_photo_ground(photo, local_corners=[(-30, 20), (30, 20), (30, -20), (-30, -20)])
    if locked:
        g = prj.make_group([], [m.id], name="map (Location Locked)")
        prj.set_group_locked(g.id, True)
    return prj, b, m


def _drag_up_the_screen(prj, bids, mids, to=(0.0, 10.0, 0.0)):
    """Press on the middle of the building, let go over a spot 10 m north of it on the ground."""
    host = _DragHost(prj)
    start = np.array([0.0, 0.0, 0.0])
    d = {"kind": "move", "ids": list(bids), "mids": list(mids), "pos": start,
         "base": prj.item_pose(list(bids), list(mids)), "lock": None, "copy": None}
    return host._freemove_drag_update(d, 200, 150, CAMERA, np.asarray(to, float) - CAMERA, lambda v: v)


def test_a_building_chosen_with_its_locked_map_photo_slides_on_the_ground(tmp_path):
    prj, b, m = _scene(tmp_path, locked=True)
    photo_at = np.asarray(m.matrix, float).copy()
    _drag_up_the_screen(prj, [b.id], [m.id])
    b = prj.building(b.id)
    assert b.base_z == pytest.approx(0.0, abs=1e-6)  # was lifted 1.9 m
    assert b.polygon.bounds[1] == pytest.approx(5.0, abs=1e-6)  # 10 m north, under the mouse
    assert np.allclose(np.asarray(m.matrix, float), photo_at)  # the locked photo stays


def test_a_building_chosen_with_a_ground_photo_both_slide_on_the_ground(tmp_path):
    prj, b, m = _scene(tmp_path, locked=False)
    z0 = float(np.asarray(m.matrix, float)[2, 3])
    _drag_up_the_screen(prj, [b.id], [m.id])
    assert prj.building(b.id).base_z == pytest.approx(0.0, abs=1e-6)
    assert prj.building(b.id).polygon.bounds[1] == pytest.approx(5.0, abs=1e-6)
    assert float(np.asarray(m.matrix, float)[2, 3]) == pytest.approx(z0, abs=1e-6)  # still on the ground
    assert float(np.asarray(m.matrix, float)[1, 3]) == pytest.approx(10.0, abs=1e-6)


def test_a_model_that_really_moves_still_gets_the_free_3d_drag(tmp_path):
    prj, b, _m = _scene(tmp_path, locked=True)
    _g, bar = ds.place_model(prj, "steel_cpurlin", (0.0, 0.0, 0.0))
    z0 = float(bar.bounds()[0][2])
    msg = _drag_up_the_screen(prj, [], [bar.id])
    assert "Free 3D" in msg
    assert float(bar.bounds()[0][2]) > z0 + 1.0  # lifted, as Free 3D is meant to
