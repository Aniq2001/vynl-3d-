"""Tests for start-to-finish line/polygon closing snap and stuck Smart Inference label cleanup."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtWidgets
from shapely.geometry import box


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(round(x)), int(round(y)))

    def GetEventPosition(self):
        return self.xy


def _settle():
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.processEvents()


def _to_disp(win, pt):
    ren = win.plotter.renderer
    ren.SetWorldPoint(float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
    ren.WorldToDisplay()
    dx, dy, _dz = ren.GetDisplayPoint()
    return float(dx), float(dy)


def _label_texts(actor) -> list[str]:
    data = actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetInputDataObject(0, 0)
    arr = data.GetPointData().GetAbstractArray("labels")
    return [arr.GetValue(i) for i in range(arr.GetNumberOfValues())]


def _place_geotiff(win, tmp_path, width_m: float = 40.0):
    img = np.full((64, 64, 3), 185, dtype=np.uint8)
    path = tmp_path / "site.tif"
    Image.fromarray(img).save(path, format="TIFF")
    half = float(width_m) * 0.5
    corners = [[-half, half], [half, half], [half, -half], [-half, -half]]
    model = win.project.add_photo_ground(path, local_corners=corners)
    win._after_model_change()
    return model


def _aim_camera(win, position, focal, up=(0.0, 0.0, 1.0)):
    ren = win.plotter.renderer
    ren.GetRenderWindow().SetOffScreenRendering(1)
    ren.GetRenderWindow().SetSize(1000, 700)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)
    cam.SetParallelProjection(False)
    cam.SetViewAngle(35.0)
    ren.ResetCameraClippingRange()
    win.plotter.render()
    _settle()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.show()
    _settle()
    w.plotter.ren_win.SetOffScreenRendering(1)
    w.plotter.ren_win.SetSize(1000, 700)
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    yield w
    w._may_close = lambda: True
    w.close()


# ---------------------------------------------------------------------------
# 1. Stuck Smart Inference labels ("infer_label-labels") cleanup
# ---------------------------------------------------------------------------
def test_infer_label_actor_removed_on_clear_reset_cancel_mode_off_and_leave(win, tmp_path):
    photo = _place_geotiff(win, tmp_path, width_m=40.0)
    z0 = float(photo.bounds()[1][2])
    _aim_camera(win, position=(4.0, -24.0, z0 + 18.0), focal=(4.0, 2.0, z0))

    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    # Draw two corners along a 25-deg angled edge, then trigger "Perpendicular to edge"
    rad25 = math.radians(25.0)
    u = np.array([math.cos(rad25), math.sin(rad25)])
    v = np.array([-math.sin(rad25), math.cos(rad25)])
    p0 = (0.0, 0.0, z0)
    p1 = (6.0 * u[0], 6.0 * u[1], z0)
    p_perp = (p1[0] + 4.0 * v[0], p1[1] + 4.0 * v[1], z0)

    def _trigger_perp():
        win.set_mode("poly")
        assert win._poly_click(*_to_disp(win, p0))
        assert win._poly_click(*_to_disp(win, p1))
        mx, my = _to_disp(win, p_perp)
        win._on_mouse_move(_Mouse(mx, my), "MouseMoveEvent")
        assert win._infer_result is not None and win._infer_result.kind == "perpendicular"
        assert "infer_label-labels" in win.plotter.actors

    # 1a. Moving cursor off-inference to an unrelated angle clears infer_label-labels
    _trigger_perp()
    p_free = (p1[0] + 4.5 * math.cos(math.radians(68.0)), p1[1] + 4.5 * math.sin(math.radians(68.0)), z0)
    win._on_mouse_move(_Mouse(*_to_disp(win, p_free)), "MouseMoveEvent")
    assert win._infer_result is None
    assert "infer_label-labels" not in win.plotter.actors

    # 1b. _infer_clear removes infer_label-labels
    mx, my = _to_disp(win, p_perp)
    win._on_mouse_move(_Mouse(mx, my), "MouseMoveEvent")
    assert "infer_label-labels" in win.plotter.actors
    win._infer_clear(render=False)
    assert "infer_label-labels" not in win.plotter.actors

    # 1c. _infer_reset removes infer_label-labels
    win._on_mouse_move(_Mouse(mx, my), "MouseMoveEvent")
    assert "infer_label-labels" in win.plotter.actors
    win._infer_reset(render=False)
    assert "infer_label-labels" not in win.plotter.actors

    # 1d. _on_mouse_leave removes infer_label-labels
    win._on_mouse_move(_Mouse(mx, my), "MouseMoveEvent")
    assert "infer_label-labels" in win.plotter.actors
    win._on_mouse_leave(None, "LeaveEvent")
    assert "infer_label-labels" not in win.plotter.actors

    # 1e. _cancel_drawing removes infer_label-labels
    win._on_mouse_move(_Mouse(mx, my), "MouseMoveEvent")
    assert "infer_label-labels" in win.plotter.actors
    win._cancel_drawing()
    assert "infer_label-labels" not in win.plotter.actors

    # 1f. set_mode("select") removes infer_label-labels
    _trigger_perp()
    win.set_mode("select")
    assert "infer_label-labels" not in win.plotter.actors


# ---------------------------------------------------------------------------
# 2. Low-oblique (~12 deg) camera on GeoTIFF: vertical/depth pixel snap beats axis/perp
# ---------------------------------------------------------------------------
def test_low_oblique_geotiff_vertical_depth_snap_closes_polygon(win, tmp_path):
    photo = _place_geotiff(win, tmp_path, width_m=60.0)
    z0 = float(photo.bounds()[1][2])
    # ~12 deg elevation camera looking north over the GeoTIFF
    _aim_camera(win, position=(4.0, -34.0, z0 + 7.4), focal=(4.0, 2.0, z0))

    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    corners = [(0.0, 0.0, z0), (8.0, 0.0, z0), (8.0, 6.0, z0), (0.0, 6.0, z0)]
    for c in corners:
        assert win._poly_click(*_to_disp(win, c)) is True
    assert len(win._draw_pts) == 4

    sx0, sy0 = _to_disp(win, corners[0])
    # Offset 8 px vertically (foreshortened depth axis): world-space delta is much larger than horizontal
    hover_x, hover_y = sx0, sy0 + 8.0
    raw_ground = win._ground_point(hover_x, hover_y)
    assert raw_ground is not None
    world_delta = float(np.linalg.norm(raw_ground[:2] - np.array([0.0, 0.0])))
    assert world_delta > 0.35, f"Expected foreshortened world delta > 0.35 m at 12 deg, got {world_delta:.3f} m"

    win._on_mouse_move(_Mouse(hover_x, hover_y), "MouseMoveEvent")
    res = win._infer_result
    assert res is not None
    assert res.kind == "end"
    assert res.label == "Start Point · Close"
    assert np.allclose(res.point, (0.0, 0.0), atol=1e-4)
    assert win._poly_closing is True

    # Preview line ends exactly on start point, and clicking closes into a 3D building
    prev_pts = np.asarray(win.plotter.actors["preview"].GetMapper().GetInput().points)
    assert np.allclose(prev_pts[-1][:2], (0.0, 0.0), atol=1e-4)
    assert win._poly_click(hover_x, hover_y) is True
    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area == pytest.approx(48.0, abs=1.0)


# ---------------------------------------------------------------------------
# 3. Zoomed-out top-down over a large 50 m GeoTIFF building
# ---------------------------------------------------------------------------
def test_zoomed_out_large_50m_geotiff_closing_snap(win, tmp_path):
    photo = _place_geotiff(win, tmp_path, width_m=140.0)
    z0 = float(photo.bounds()[1][2])
    _aim_camera(win, position=(0.0, 0.0, z0 + 170.0), focal=(0.0, 0.0, z0), up=(0.0, 1.0, 0.0))

    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    corners = [(-25.0, -15.0, z0), (25.0, -15.0, z0), (25.0, 15.0, z0), (-25.0, 15.0, z0)]
    for c in corners:
        assert win._poly_click(*_to_disp(win, c)) is True

    sx0, sy0 = _to_disp(win, corners[0])
    # 10 px away from start point -> well beyond fixed 0.3 m world threshold
    hx, hy = sx0 + 7.0, sy0 + 7.0
    raw = win._ground_point(hx, hy)
    assert float(np.linalg.norm(raw[:2] - np.array([-25.0, -15.0]))) > 1.0

    win._on_mouse_move(_Mouse(hx, hy), "MouseMoveEvent")
    assert win._infer_result is not None
    assert win._infer_result.kind == "end"
    assert win._infer_result.label == "Start Point · Close"
    assert np.allclose(win._infer_result.point, (-25.0, -15.0), atol=0.15)

    assert win._poly_click(hx, hy) is True
    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area == pytest.approx(1500.0, rel=0.05)


# ---------------------------------------------------------------------------
# 4. Closing snap works with OSNAP=False, ORTHO=True, and inference_on=False
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("osnap_on", "ortho_on", "inference_on"),
    [
        (False, False, True),
        (True, True, True),
        (True, False, False),
    ],
    ids=["osnap_off", "ortho_on", "inference_off"],
)
def test_closing_snap_works_regardless_of_osnap_ortho_or_inference(win, tmp_path, osnap_on, ortho_on, inference_on):
    photo = _place_geotiff(win, tmp_path, width_m=80.0)
    z0 = float(photo.bounds()[1][2])
    _aim_camera(win, position=(0.0, 0.0, z0 + 90.0), focal=(0.0, 0.0, z0), up=(0.0, 1.0, 0.0))

    win.osnap_on = osnap_on
    win.ortho_on = ortho_on
    win.inference_on = inference_on
    win.set_mode("poly")

    # Non-axis-aligned triangle/quad so ORTHO cannot accidentally align with pts[0]
    corners = [(0.0, 0.0, z0), (14.0, 2.0, z0), (10.0, 12.0, z0)]
    for c in corners:
        # Place exact corners directly when ORTHO would otherwise force orthogonal segments
        if ortho_on:
            win._draw_pts.append(np.array([c[0], c[1]], float))
        else:
            assert win._poly_click(*_to_disp(win, c)) is True

    sx0, sy0 = _to_disp(win, corners[0])
    hx, hy = sx0 + 8.0, sy0 - 5.0
    win._on_mouse_move(_Mouse(hx, hy), "MouseMoveEvent")

    assert win._poly_closing is True
    if inference_on:
        assert win._infer_result is not None
        assert win._infer_result.kind == "end"
        assert win._infer_result.label == "Start Point · Close"
    else:
        assert "osnap_marker" in win.plotter.actors
        assert "osnap_label-labels" in win.plotter.actors
        assert _label_texts(win.plotter.actors["osnap_label-labels"]) == ["Start Point · Close"]

    assert win._poly_click(hx, hy) is True
    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area > 30.0


# ---------------------------------------------------------------------------
# 5. Small polygon safety guard: hovering near pts[-1] must NOT jump to pts[0]
# ---------------------------------------------------------------------------
def test_small_polygon_guard_does_not_snap_prematurely_near_last_corner(win, tmp_path):
    photo = _place_geotiff(win, tmp_path, width_m=80.0)
    z0 = float(photo.bounds()[1][2])
    _aim_camera(win, position=(0.0, 0.0, z0 + 60.0), focal=(0.0, 0.0, z0), up=(0.0, 1.0, 0.0))

    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    # Small 0.8 m square where pts[0] and pts[-1] are close on screen
    win._draw_pts = [
        np.array([0.0, 0.0], float),
        np.array([0.8, 0.0], float),
        np.array([0.8, 0.8], float),
        np.array([0.0, 0.8], float),
    ]

    s_first = np.array(_to_disp(win, (0.0, 0.0, z0)))
    s_last = np.array(_to_disp(win, (0.0, 0.8, z0)))

    # Hover 20% of the way from pts[-1] toward pts[0] -> must NOT jump to pts[0]
    near_last = s_last + 0.2 * (s_first - s_last)
    win._on_mouse_move(_Mouse(near_last[0], near_last[1]), "MouseMoveEvent")
    assert win._poly_closing is False

    # Hover right on/very near pts[0] -> snaps cleanly to pts[0]
    near_first = s_first + 0.1 * (s_last - s_first)
    win._on_mouse_move(_Mouse(near_first[0], near_first[1]), "MouseMoveEvent")
    assert win._poly_closing is True
    assert win._infer_result is not None and win._infer_result.kind == "end"


# ---------------------------------------------------------------------------
# 6. Persistent green "poly_start_marker" lifecycle
# ---------------------------------------------------------------------------
def test_poly_start_marker_appears_during_draw_and_clears_on_finish_and_cancel(win, tmp_path):
    photo = _place_geotiff(win, tmp_path, width_m=40.0)
    z0 = float(photo.bounds()[1][2])
    _aim_camera(win, position=(0.0, -22.0, z0 + 20.0), focal=(0.0, 2.0, z0))

    win.ortho_on = False
    win.set_mode("poly")
    assert "poly_start_marker" not in win.plotter.actors

    # First click places start corner -> marker appears immediately
    assert win._poly_click(*_to_disp(win, (0.0, 0.0, z0))) is True
    assert "poly_start_marker" in win.plotter.actors

    # Cancel clears it cleanly
    win._cancel_drawing()
    assert "poly_start_marker" not in win.plotter.actors

    # Draw a full polygon and close it -> marker appears during draw and clears on finish
    corners = [(0.0, 0.0, z0), (6.0, 0.0, z0), (6.0, 5.0, z0), (0.0, 5.0, z0)]
    for c in corners:
        assert win._poly_click(*_to_disp(win, c)) is True
        assert "poly_start_marker" in win.plotter.actors

    sx0, sy0 = _to_disp(win, corners[0])
    assert win._poly_click(sx0 + 4.0, sy0 + 4.0) is True
    assert len(win.project.buildings) == 1
    assert "poly_start_marker" not in win.plotter.actors


# ---------------------------------------------------------------------------
# 7. On-face Line tool closing snap (preview + click closes shape on face)
# ---------------------------------------------------------------------------
def test_on_face_line_tool_snaps_preview_and_closes_loop_near_start(win):
    b = win.project.add_building(box(0, 0, 12, 8), 8.0)
    win.render_model()
    south = np.array([0.0, -1.0, 0.0])

    # Aim camera squarely at the south wall (y = 0)
    _aim_camera(win, position=(6.0, -24.0, 4.0), focal=(6.0, 0.0, 4.0), up=(0.0, 0.0, 1.0))

    # Provide deterministic _face_under on south wall while using real VTK _display_ray / _on_face_plane!
    def _face_under(x, y):
        s = win.project.view_solid(b.id)
        o, d = win._display_ray(x, y)
        denom = float(np.dot(d, south))
        if abs(denom) < 1e-9:
            return None
        t = float(np.dot(np.array([6.0, 0.0, 4.0]) - o, south)) / denom
        if t <= 0:
            return None
        p = o + t * d
        f = s.face_at(p, south)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": p, "normal": s.normal(f)}

    win._face_under = _face_under
    win.set_mode("line")

    # Click 4 corners of a window opening inside the south wall
    pts = [
        (3.0, 0.0, 2.0),
        (7.0, 0.0, 2.0),
        (7.0, 0.0, 5.0),
        (3.0, 0.0, 5.0),
    ]
    for pt in pts:
        assert win.click_at(*_to_disp(win, pt)) is True
    assert win._face_draw is not None
    assert len(win._face_draw["path"]) == 4

    # Hover 8 px from the starting point -> preview snaps to path[0] and shows "Close · ..."
    sx0, sy0 = _to_disp(win, pts[0])
    hx, hy = sx0 + 6.0, sy0 - 5.0
    win._on_mouse_move(_Mouse(hx, hy), "MouseMoveEvent")

    label_actor = win.plotter.actors.get("preview_label-labels")
    assert label_actor is not None
    texts = _label_texts(label_actor)
    assert len(texts) == 1 and texts[0].startswith("Close · "), f"Expected Close label, got {texts!r}"

    # Click 8 px from start point -> closes the loop and cuts a new face on the south wall!
    before_south = sum(
        1 for f in range(len(win.project.view_solid(b.id).faces))
        if np.allclose(win.project.view_solid(b.id).normal(f), south)
    )
    assert win.click_at(hx, hy) is True
    assert win._face_draw is None
    after_south = sum(
        1 for f in range(len(win.project.view_solid(b.id).faces))
        if np.allclose(win.project.view_solid(b.id).normal(f), south)
    )
    assert after_south == before_south + 1


# ---------------------------------------------------------------------------
# 8. Stuck osnap_label-labels and axis_label-labels cleanup when inference_on=False
# ---------------------------------------------------------------------------
def test_inference_off_osnap_and_axis_labels_clear_on_finish_cancel_mode_and_leave(win, tmp_path):
    photo = _place_geotiff(win, tmp_path, width_m=80.0)
    z0 = float(photo.bounds()[1][2])
    _aim_camera(win, position=(0.0, 0.0, z0 + 90.0), focal=(0.0, 0.0, z0), up=(0.0, 1.0, 0.0))

    win.inference_on = False
    win.osnap_on = True
    win.ortho_on = False

    def _start_3_corners():
        win.set_mode("poly")
        for c in ((0.0, 0.0, z0), (14.0, 0.0, z0), (14.0, 10.0, z0)):
            assert win._poly_click(*_to_disp(win, c)) is True

    sx0, sy0 = _to_disp(win, (0.0, 0.0, z0))
    close_x, close_y = sx0 + 6.0, sy0 + 4.0

    # 8a. osnap_marker + osnap_label-labels ("Start Point · Close") cleared on mouse leave, Esc, select, and finish
    _start_3_corners()
    win._on_mouse_move(_Mouse(close_x, close_y), "MouseMoveEvent")
    assert "osnap_marker" in win.plotter.actors
    assert "osnap_label-labels" in win.plotter.actors

    win._on_mouse_leave(None, "LeaveEvent")
    assert "osnap_marker" not in win.plotter.actors
    assert "osnap_label-labels" not in win.plotter.actors

    win._on_mouse_move(_Mouse(close_x, close_y), "MouseMoveEvent")
    assert "osnap_label-labels" in win.plotter.actors
    win._cancel_drawing()
    assert "osnap_marker" not in win.plotter.actors
    assert "osnap_label-labels" not in win.plotter.actors

    _start_3_corners()
    win._on_mouse_move(_Mouse(close_x, close_y), "MouseMoveEvent")
    assert "osnap_label-labels" in win.plotter.actors
    win.set_mode("select")
    assert "osnap_marker" not in win.plotter.actors
    assert "osnap_label-labels" not in win.plotter.actors

    _start_3_corners()
    win._on_mouse_move(_Mouse(close_x, close_y), "MouseMoveEvent")
    assert "osnap_label-labels" in win.plotter.actors
    assert win._poly_click(close_x, close_y) is True
    assert len(win.project.buildings) == 1
    assert "osnap_marker" not in win.plotter.actors
    assert "osnap_label-labels" not in win.plotter.actors

    # 8b. axis_guide + axis_label-labels ("On Green Axis") cleared on mouse leave, Esc, and select
    axis_x, axis_y = _to_disp(win, (14.0, 18.0, z0))
    _start_3_corners()
    win._on_mouse_move(_Mouse(axis_x, axis_y), "MouseMoveEvent")
    assert "axis_guide" in win.plotter.actors
    assert "axis_label-labels" in win.plotter.actors

    win._on_mouse_leave(None, "LeaveEvent")
    assert win._axis_key is None
    assert "axis_guide" not in win.plotter.actors
    assert "axis_label-labels" not in win.plotter.actors

    win._on_mouse_move(_Mouse(axis_x, axis_y), "MouseMoveEvent")
    assert "axis_label-labels" in win.plotter.actors
    win._cancel_drawing()
    assert win._axis_key is None
    assert "axis_guide" not in win.plotter.actors
    assert "axis_label-labels" not in win.plotter.actors

    _start_3_corners()
    win._on_mouse_move(_Mouse(axis_x, axis_y), "MouseMoveEvent")
    assert "axis_label-labels" in win.plotter.actors
    win.set_mode("select")
    assert win._axis_key is None
    assert "axis_guide" not in win.plotter.actors
    assert "axis_label-labels" not in win.plotter.actors

