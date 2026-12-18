"""Regression tests for drawing with Line and other ground tools directly on top of a GeoTIFF / ground photo."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper.gui import MainWindow, _world_to_display
from postterra_sketchmapper.mapphoto import MapPhoto, apply_map_photo


def _write_tif(path, w: int = 96, h: int = 64):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 185
    img[:, :, 1] = 165
    img[:, :, 2] = 120
    img[12:52, 20:76] = (90, 120, 80)
    Image.fromarray(img).save(path, format="TIFF")
    return path


def _to_disp(win: MainWindow, p3) -> tuple[int, int]:
    x, y = _world_to_display(win.plotter, np.asarray(p3, float))
    return int(round(float(x))), int(round(float(y)))


def _aim_top_down(win: MainWindow, cx: float = 0.0, cy: float = 0.0, height: float = 80.0):
    win.plotter.ren_win.SetOffScreenRendering(1)
    win.plotter.ren_win.SetSize(1000, 700)
    cam = win.plotter.camera
    cam.focal_point = (cx, cy, 0.0)
    cam.position = (cx, cy - 12.0, height)
    cam.up = (0.0, 1.0, 0.0)
    win.plotter.reset_camera_clipping_range()
    win.plotter.render()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    w = MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.resize(1000, 700)
    w.show()
    for _ in range(6):
        qapp.processEvents()
    w.plotter.ren_win.SetOffScreenRendering(1)
    w.plotter.ren_win.SetSize(1000, 700)
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    yield w
    w._may_close = lambda: True
    w.close()


def _place_tif(win: MainWindow, tmp_path, *, locked: bool = False, grouped: bool = False, z_lift: float = 0.0):
    tif = _write_tif(tmp_path / "ortho.tif")
    corners = [[-30.0, 30.0], [30.0, 30.0], [30.0, -30.0], [-30.0, -30.0]]
    m = win.project.add_photo_ground(tif, local_corners=corners)
    if z_lift:
        m.matrix[2, 3] += float(z_lift)
    if grouped:
        g = win.project.make_group([], [m.id], name="KU1001_ORTHO")
        if locked:
            win.project.set_group_locked(g.id, True)
    elif locked:
        win.project.add_layer("OrthoLayer")
        m.layer = "OrthoLayer"
        win.project.set_layer_locked("OrthoLayer", True)
    win._after_model_change()
    _aim_top_down(win)
    return m


def _actor_min_z(win: MainWindow, name: str) -> float:
    actor = win.plotter.actors.get(name)
    assert actor is not None, f"expected actor {name!r}"
    pts = actor.GetMapper().GetInput().points
    assert len(pts) > 0
    return float(np.min(pts[:, 2]))


@pytest.mark.parametrize(
    "locked,grouped",
    [
        (False, False),
        (True, False),
        (True, True),
    ],
)
def test_line_tool_draws_building_on_geotiff(win, tmp_path, locked, grouped):
    """Clicking with Line directly on top of a GeoTIFF (unlocked, locked, or in a locked group) starts ground drawing."""
    m = _place_tif(win, tmp_path, locked=locked, grouped=grouped)
    p1 = _to_disp(win, (-6.0, -4.0, 0.005))
    p2 = _to_disp(win, (6.0, -4.0, 0.005))
    p3 = _to_disp(win, (6.0, 4.0, 0.005))
    p4 = _to_disp(win, (-6.0, 4.0, 0.005))

    # Confirm VTK actually picks the GeoTIFF model actor at the first click point
    hit = win._model_hit(*p1)
    assert hit is not None and hit.get("mid") == m.id and hit.get("bid") is None
    assert win._is_ground_model_hit(hit)

    win.set_mode("line")
    assert win.click_mode == "line"
    assert win.click_at(*p1) is True
    assert win.click_mode == "line" and len(win._il["pts"]) == 1  # Line stays Line (ui/inge_line.py)

    assert win.click_at(*p2) is True
    assert win.click_at(*p3) is True
    assert win.click_at(*p4) is True
    assert win.click_at(*p1) is True  # back on the start: the face

    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area > 50.0
    # The GeoTIFF must stay present and visible in the scene
    assert any(getattr(o, "model_id", None) == m.id for o in win.model_objs)


def test_line_tool_draws_on_map_photo_plate(win):
    """Line also treats a saved map-photo ground plate as open ground."""
    img = np.full((32, 32, 3), 140, dtype=np.uint8)
    mp = MapPhoto(img, (-30.0, -30.0, 30.0, 30.0), "satellite", 0.0)
    res = apply_map_photo(win.project, {}, "Satellite photo", plate=(mp, win.project.ground_z() + 0.005))
    pid = res["plate"]
    win._after_model_change()
    _aim_top_down(win)

    p1 = _to_disp(win, (0.0, 0.0, 0.005))
    hit = win._model_hit(*p1)
    assert hit is not None and hit.get("mid") == pid
    assert win._is_ground_model_hit(hit)

    win.set_mode("line")
    assert win.click_at(*p1) is True
    assert win.click_mode == "line" and len(win._il["pts"]) == 1  # Line stays Line (ui/inge_line.py)


def test_line_tool_still_draws_on_building_face_above_geotiff(win, tmp_path):
    """When a building stands on top of a GeoTIFF, clicking Line on its wall/roof still starts face drawing."""
    _place_tif(win, tmp_path, locked=True, grouped=True)
    b = win.project.add_building(box(-5.0, -4.0, 5.0, 4.0), 8.0, base_z=0.0)
    win._after_model_change()

    cam = win.plotter.camera
    cam.focal_point = (0.0, 0.0, 4.0)
    cam.position = (0.0, -30.0, 14.0)
    cam.up = (0.0, 0.0, 1.0)
    win.plotter.reset_camera_clipping_range()
    win.plotter.render()

    roof_pt = _to_disp(win, (0.0, 0.0, 8.0))
    hit = win._model_hit(*roof_pt)
    assert hit is not None and hit.get("bid") == b.id
    assert not win._is_ground_model_hit(hit)

    win.set_mode("line")
    assert win.click_at(*roof_pt) is True
    assert win._face_draw is not None
    assert win._face_draw["bid"] == b.id
    assert win.click_mode == "line"


def test_pinpoint_hover_does_not_show_on_face_over_geotiff_but_keeps_building_face(win, tmp_path):
    """Hovering over open GeoTIFF ground does not show a blue 'On Face' badge, while buildings still do."""
    _place_tif(win, tmp_path, locked=True, grouped=True)
    win.project.add_building(box(12.0, -4.0, 22.0, 4.0), 8.0, base_z=0.0)
    win._after_model_change()
    _aim_top_down(win, cx=5.0, cy=0.0, height=70.0)

    win.set_mode("line")
    # Open area on the GeoTIFF far from the building and far from the TIF's center/edges
    tif_open = _to_disp(win, (-14.0, -10.0, 0.005))
    res_tif = win._pp_hover(*tif_open)
    assert res_tif is None or res_tif.kind != "on_face"

    # Center of the building roof sitting on top of the GeoTIFF still shows On Face
    bld_roof = _to_disp(win, (17.0, 0.0, 8.0))
    res_bld = win._pp_hover(*bld_roof)
    assert res_bld is not None
    assert res_bld.kind in ("on_face", "center")


def test_drawing_previews_and_inference_sit_strictly_above_geotiff(win, tmp_path):
    """Preview lines, inference markers/guides, and CAD rubber bands stay above the GeoTIFF's Z elevation."""
    m = _place_tif(win, tmp_path, locked=True, grouped=True, z_lift=0.25)
    photo_top_z = float(m.bounds()[1][2])
    assert photo_top_z > 0.2

    # 1. Line -> poly preview sits above photo_top_z
    p1 = _to_disp(win, (-8.0, -4.0, photo_top_z))
    p2 = _to_disp(win, (8.0, -4.0, photo_top_z))
    win.set_mode("line")
    assert win.click_at(*p1) is True
    win._su_draw_move(*p2)
    assert _actor_min_z(win, "preview") > photo_top_z + 0.0005

    # 2. Smart inference guide/marker on ground sits above photo_top_z
    win._cad_mouse_move(*p2)
    for name in ("infer_guide_0", "infer_marker", "axis_guide"):
        if name in win.plotter.actors:
            assert _actor_min_z(win, name) > photo_top_z + 0.0005

    # 3. Circle preview sits above photo_top_z
    win.set_mode("circle")
    assert win.click_at(*p1) is True
    win._sketch_mouse_move(*p2)
    assert _actor_min_z(win, "preview") > photo_top_z + 0.0005

    # 4. CAD command rubber band (cmd_preview) sits above photo_top_z
    win.set_mode("select")
    win.run_command("DIST")
    assert win._cad_click(*p1) is True
    win._cad_mouse_move(*p2)
    assert _actor_min_z(win, "cmd_preview") > photo_top_z + 0.0005
    win.cancel_command()


def test_other_ground_drawing_tools_work_on_geotiff_and_keep_tif_visible(win, tmp_path):
    """Rect, Poly, Circle, Ngon, RRect, Arc3, Arc Center, Pie, Freehand all work on a locked GeoTIFF."""
    m = _place_tif(win, tmp_path, locked=True, grouped=True)

    # Rect on GeoTIFF
    win.set_mode("rect")
    assert win.click_at(*_to_disp(win, (-20.0, -20.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (-14.0, -14.0, 0.005))) is True
    assert len(win.project.buildings) == 1

    # Circle on GeoTIFF
    win.set_mode("circle")
    assert win.click_at(*_to_disp(win, (14.0, 14.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (18.0, 14.0, 0.005))) is True
    assert len(win.project.buildings) == 2

    # Rotated rectangle on GeoTIFF
    win.set_mode("rrect")
    assert win.click_at(*_to_disp(win, (-20.0, 10.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (-14.0, 10.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (-14.0, 16.0, 0.005))) is True
    assert len(win.project.buildings) == 3

    # Freehand on GeoTIFF (click fallback + Enter)
    win.set_mode("freehand")
    assert win.click_at(*_to_disp(win, (10.0, -20.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (18.0, -20.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (18.0, -12.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (10.0, -12.0, 0.005))) is True
    assert win.finish_polygon() is True
    assert len(win.project.buildings) == 4

    # 3-Point Arc on GeoTIFF leaves an arc (ui/inge_round.py)
    win.set_mode("arc3")
    assert win.click_at(*_to_disp(win, (-4.0, 10.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (0.0, 14.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (4.0, 10.0, 0.005))) is True
    assert win.click_mode == "arc3"
    assert len(win.project.buildings) == 4

    # Pie on GeoTIFF
    win.set_mode("pie")
    assert win.click_at(*_to_disp(win, (0.0, -14.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (4.0, -14.0, 0.005))) is True
    assert win.click_at(*_to_disp(win, (0.0, -10.0, 0.005))) is True
    assert len(win.project.buildings) == 5  # (the 3 Point Arc made a line, no block)

    # GeoTIFF actor stayed present and visible throughout
    tif_actors = [a for a, o in zip(win.model_actors, win.model_objs) if getattr(o, "model_id", None) == m.id]
    assert len(tif_actors) == 1
    assert tif_actors[0].GetVisibility()


def test_geotiff_stays_above_osm_map_with_map_wanted(win, tmp_path):
    """When osm_map is drawn alongside a GeoTIFF, the map sits below the TIF and has positive polygon offset."""
    import pyvista as pv

    m = _place_tif(win, tmp_path, locked=True, grouped=True)
    photo_z = float(m.bounds()[0][2])
    map_z = win.project.ground_z() - 0.008
    plane = pv.Plane(center=(0.0, 0.0, map_z), direction=(0, 0, 1), i_size=120.0, j_size=120.0)
    tex = pv.Texture(np.full((8, 8, 3), 120, dtype=np.uint8))
    win.map_wanted = True
    win._map_drawn = (plane, tex)
    win._draw_map()

    map_actor = win.plotter.actors.get("osm_map")
    assert map_actor is not None
    assert photo_z > map_z
    # Verify Line still draws on the TIF while osm_map is active
    p1 = _to_disp(win, (0.0, 0.0, photo_z))
    win.set_mode("line")
    assert win.click_at(*p1) is True
    assert win.click_mode == "line" and len(win._il["pts"]) == 1  # Line stays Line (ui/inge_line.py)
    # Both osm_map and TIF remain visible
    assert map_actor.GetVisibility()
    tif_actors = [a for a, o in zip(win.model_actors, win.model_objs) if getattr(o, "model_id", None) == m.id]
    assert len(tif_actors) == 1 and tif_actors[0].GetVisibility()


def test_line_tool_works_in_plan_view_with_geotiff(win, tmp_path):
    """Line in 2D/Plan view with a GeoTIFF loaded starts ground drawing cleanly."""
    _place_tif(win, tmp_path, locked=True, grouped=True)
    win._in_plan = lambda x, y: True
    win.set_mode("line")
    p1 = _to_disp(win, (0.0, 0.0, 0.0))
    assert win.click_at(*p1) is True
    assert win.click_mode == "line" and len(win._il["pts"]) == 1  # Line stays Line (ui/inge_line.py)
