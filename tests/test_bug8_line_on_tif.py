"""Bug 8: Line tool (L) and other ground drawing tools on top of a GeoTIFF / photo ground.

Reproduces the user's screen recording where a GeoTIFF (.tif) is loaded onto the ground (either plain or inside a
locked group such as ``KU1001_EBEELS2026``) and the user clicks on the GeoTIFF with Line (L) to trace a building
outline. Previously ``_model_hit(x, y)`` hit the GeoTIFF (``bid=None, mid=<id>``), which prevented Line from switching
to ground-outline drawing and showed "Click on a face of a building (on one of its edges)".
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

PX = 20.0  # 20 px = 1 m on the ground
SOUTH = (0.0, -1.0, 0.0)


def _make_tif(path, w=64, h=64):
    img = np.full((h, w, 3), (180, 195, 175), dtype=np.uint8)
    img[16:48, 16:48] = (120, 140, 110)
    Image.fromarray(img).save(path, format="TIFF")
    return path


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


def _move(win, x, y):
    win._on_mouse_move(_Mouse(x, y), "MouseMoveEvent")


def _preview_points(win):
    actor = win.plotter.actors.get("preview")
    assert actor is not None, "expected an active cyan preview actor"
    return np.asarray(actor.GetMapper().GetInput().points, float)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))

    tif = _make_tif(tmp_path / "KU1001_EBEELS2026.tif")
    photo = w.project.add_photo_ground(
        tif,
        local_corners=[[-5.0, 30.0], [30.0, 30.0], [30.0, -5.0], [-5.0, -5.0]],
    )
    w._after_model_change()

    # Map screen (x, y) px -> ground (x / PX, y / PX, ground_z) and simulate VTK picking the GeoTIFF quad
    def ground_point(x, y):
        return np.array([x / PX, y / PX, float(w.project.ground_z())])

    def photo_hit(x, y):
        z_top = float(photo.bounds()[1][2])
        return {
            "bid": None,
            "mid": photo.id,
            "pos": np.array([x / PX, y / PX, z_top]),
            "normal": np.array([0.0, 0.0, 1.0]),
            "obj": None,
            "cell": 0,
            "part": 0,
            "roof": False,
        }

    w._in_plan = lambda x, y: False
    w._ground_point = ground_point
    w._model_hit = photo_hit
    w._test_photo = photo
    w._test_photo_hit = photo_hit
    yield w
    w._may_close = lambda: True
    w.close()


def _lock_photo_in_group(win):
    photo = win._test_photo
    grp = win.project.make_group([], [photo.id], name="KU1001_EBEELS2026")
    win.project.set_group_locked(grp.id, True)
    win._after_model_change()
    _, locked_mids = win.project.locked_items()
    assert photo.id in locked_mids
    return grp


@pytest.mark.parametrize("locked_group", [False, True], ids=["plain_geotiff", "locked_group_geotiff"])
def test_line_tool_draws_building_directly_on_geotiff(win, locked_group):
    """Clicking directly on a GeoTIFF (plain or inside a locked group) with Line (L) starts a ground outline,
    shows no 'Click on a face of a building' error, renders its preview above the GeoTIFF, and creates a 3D building."""
    if locked_group:
        _lock_photo_in_group(win)
    assert len(win.model_actors) > 0  # GeoTIFF actor is in the scene

    win.set_mode("line")
    assert win.click_at(40, 40)  # (2, 2) m directly on the GeoTIFF
    assert win.click_mode == "line"  # Line stays Line (ui/inge_line.py)
    assert win._face_draw is None
    assert len(win._il["pts"]) == 1
    assert "Click on a face of a building" not in win.statusBar().currentMessage()

    # Move mouse and verify preview line sits cleanly ABOVE the GeoTIFF
    _move(win, 200, 40)  # (10, 2) m
    pts = _preview_points(win)
    photo_z = float(win._test_photo.bounds()[1][2])
    assert float(pts[:, 2].min()) > photo_z + 0.0005

    # Trace remaining corners over the GeoTIFF and close back to the first corner
    assert win.click_at(200, 40)   # (10, 2)
    assert win.click_at(200, 160)  # (10, 8)
    assert win.click_at(40, 160)   # (2, 8)
    assert win.click_at(40, 40)    # close back to (2, 2)

    assert len(win.project.buildings) == 1
    b = win.project.buildings[0]
    assert b.polygon.area == pytest.approx(48.0, abs=0.5)
    assert b.roof_z > photo_z


def test_preview_stays_above_raised_geotiff(win):
    """Even if a GeoTIFF is raised above ground_z, preview lines stay cleanly above the GeoTIFF."""
    win._test_photo.matrix[2, 3] = 0.25
    win._after_model_change()
    photo_z = float(win._test_photo.bounds()[1][2])
    assert photo_z == pytest.approx(0.25)

    win.set_mode("line")
    assert win.click_at(40, 40)
    _move(win, 200, 40)
    pts = _preview_points(win)
    assert float(pts[:, 2].min()) > photo_z + 0.0005


def test_line_tool_still_splits_building_face_when_geotiff_present(win):
    """Zero regression: with a GeoTIFF on the ground, clicking with Line (L) on an actual building's wall STILL enters
    face-splitting mode (_face_draw) and splits the face."""
    _lock_photo_in_group(win)
    b = win.project.add_building(box(0, 0, 12, 7.2), 6.0)
    win._after_model_change()

    def wall_at(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0])

    def face_under(x, y):
        s = win.project.view_solid(b.id)
        f = s.face_at(wall_at(x, y), SOUTH)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": wall_at(x, y), "normal": s.normal(f)}

    win._face_under = face_under
    win._on_face_plane = lambda x, y, fd: wall_at(x, y)
    win._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": wall_at(x, y), "normal": np.array(SOUTH)}

    win.set_mode("line")
    assert win.click_at(600, 0)    # bottom edge of south wall at x = 6 m
    assert win.click_mode == "line"
    assert win._face_draw is not None
    assert win._face_draw["bid"] == b.id
    assert win.click_at(600, 600)  # top edge of south wall at x = 6 m
    assert win._face_draw is None

    s = win.project.view_solid(b.id)
    south_faces = sum(1 for f in range(len(s.faces)) if np.allclose(s.normal(f), SOUTH))
    assert south_faces == 2


def test_rectangle_circle_polygon_rrect_work_on_locked_geotiff(win):
    """Rectangle (R), Circle (C), Polygon (Shift+L), and Rotated Rectangle all work cleanly over a locked GeoTIFF."""
    _lock_photo_in_group(win)
    win.inference_on = False
    win.osnap_on = False
    photo_z = float(win._test_photo.bounds()[1][2])

    # Rectangle (R)
    win.set_mode("rect")
    assert win.click_at(20, 20)   # (1, 1)
    _move(win, 100, 80)           # (5, 4)
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(100, 80)
    assert len(win.project.buildings) == 1
    assert win.project.buildings[-1].polygon.area == pytest.approx(12.0, abs=0.2)

    # Polygon (Shift+L)
    win.set_mode("poly")
    assert win.click_at(140, 20)  # (7, 1)
    _move(win, 220, 20)           # (11, 1)
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(220, 20)
    assert win.click_at(220, 80)  # (11, 4)
    assert win.click_at(140, 80)  # (7, 4)
    assert win.finish_polygon()
    assert len(win.project.buildings) == 2
    assert win.project.buildings[-1].polygon.area == pytest.approx(12.0, abs=0.2)

    # Circle (C)
    win.set_mode("circle")
    assert win.click_at(200, 200)  # centre (10, 10)
    _move(win, 260, 200)           # radius 3 m
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(260, 200)
    assert len(win.project.buildings) == 3
    assert win.project.buildings[-1].polygon.area > 20.0

    # Rotated Rectangle
    win.set_mode("rrect")
    assert win.click_at(320, 40)   # (16, 2)
    _move(win, 400, 40)            # (20, 2)
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(400, 40)
    assert win.click_at(400, 100)  # width 3 m -> 4 x 3 = 12 m²
    assert len(win.project.buildings) == 4
    assert win.project.buildings[-1].polygon.area == pytest.approx(12.0, abs=0.2)


def test_arc3_freehand_arc_center_pie_work_on_locked_geotiff(win):
    """3-Point Arc, Freehand, Center-Point Arc, and Pie all work cleanly over a locked GeoTIFF."""
    _lock_photo_in_group(win)
    photo_z = float(win._test_photo.bounds()[1][2])

    # 3-Point Arc -> an arc (ui/inge_round.py)
    win.set_mode("arc3")
    assert win.click_at(40, 40)    # (2, 2)
    _move(win, 100, 100)           # (5, 5)
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(100, 100)
    assert win.click_at(160, 40)   # (8, 2)
    assert win.click_mode == "arc3"
    assert not win.project.buildings
    win.new_h.setValue(6.0)
    win.set_mode("rect")
    assert win.click_at(40, 40) and win.click_at(160, 100)
    assert len(win.project.buildings) == 1

    # Freehand (click fallback + Enter)
    win.set_mode("freehand")
    assert win.click_at(220, 40)   # (11, 2)
    assert win.click_at(300, 40)   # (15, 2)
    assert win.click_at(300, 120)  # (15, 6)
    _move(win, 220, 120)           # (11, 6)
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(220, 120)
    assert win.finish_polygon()
    assert len(win.project.buildings) == 2

    # Center-Point Arc -> closes into a building on Enter
    win.set_mode("arc_center")
    assert win.click_at(100, 260)  # centre (5, 13)
    assert win.click_at(160, 260)  # start (8, 13), r = 3 m
    _move(win, 100, 320)           # 90 deg sweep
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(100, 320)
    assert win.click_mode == "poly"
    assert win.finish_polygon()
    assert len(win.project.buildings) == 3

    # Pie -> immediately creates wedge building
    win.set_mode("pie")
    assert win.click_at(300, 260)  # centre (15, 13)
    assert win.click_at(360, 260)  # start (18, 13), r = 3 m
    _move(win, 300, 320)           # 90 deg sweep
    assert float(_preview_points(win)[:, 2].min()) > photo_z + 0.0005
    assert win.click_at(300, 320)
    assert len(win.project.buildings) == 4


def test_tape_measure_works_on_locked_geotiff(win):
    """Tape Measure (T) measures distances directly on top of a locked GeoTIFF."""
    _lock_photo_in_group(win)
    photo_z = float(win._test_photo.bounds()[1][2])
    win._tape_point = lambda x, y: np.array([x / PX, y / PX, photo_z])

    win.set_mode("tape")
    assert win.click_at(40, 40)    # (2, 2, photo_z)
    _move(win, 240, 40)            # (12, 2, photo_z) -> 10 m
    assert win.plotter.actors.get("preview") is not None
    assert win.click_at(240, 40)
    assert len(win.measurements) == 1
    assert win.measurements[0][2] == pytest.approx(10.0, abs=1e-4)
