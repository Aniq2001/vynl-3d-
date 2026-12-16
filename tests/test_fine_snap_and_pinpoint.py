"""Comprehensive automated QA tests for:

1. Finer Snap Increments (default 0.05 m, 0.01 m–1 m + Off options, tight corner
   capture radius, fine Push/Pull wall increments, and cadtools SNAP toggle).
2. 3D Pinpoint Engine & Tape Measure Accuracy (`extract_scene_snap_3d`,
   `find_pinpoint_3d`, end-to-end 6.00 m wall Tape Measure exactness, live
   `PinpointTools` hover overlay across Tape/Line/Push-Pull, and `osnap_on`).
"""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.pinpoint3d import (
    PINPOINT_COLORS,
    PINPOINT_LABELS,
    extract_scene_snap_3d,
    find_pinpoint_3d,
)
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def _settle() -> None:
    for _ in range(6):
        QtWidgets.QApplication.processEvents()


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1280, 800)
    w.show()
    _settle()
    yield w
    w._may_close = lambda: True
    w.close()


def _make_perspective_camera(eye, target, *, width=1000.0, height=800.0, focal=900.0):
    """Simple pinhole perspective camera returning ``(world_to_screen, ray_for_pixel)``."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    cx, cy = width * 0.5, height * 0.5

    def world_to_screen(pts):
        arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        rel = arr - eye[None, :]
        z = rel @ fwd
        front = z > 1e-6
        safe_z = np.where(front, z, 1.0)
        sx = cx + focal * ((rel @ right) / safe_z)
        sy = cy + focal * ((rel @ up) / safe_z)
        return np.column_stack([sx, sy]), front

    def ray_for_pixel(px, py):
        d = fwd + ((px - cx) / focal) * right + ((py - cy) / focal) * up
        d /= np.linalg.norm(d)
        return eye.copy(), d

    return world_to_screen, ray_for_pixel


def _world_to_disp(win, pt):
    from postterra_sketchmapper.gui import _world_to_display

    return _world_to_display(win.plotter, pt)


def _setup_6m_building_view(win):
    """Add a 10 x 8 x 6.00 m building and aim the 3D camera cleanly at its front-left corner."""
    win.plotter.ren_win.SetOffScreenRendering(1)
    win.plotter.ren_win.SetSize(1000, 700)
    b = win.project.add_building(box(0.0, 0.0, 10.0, 8.0), 6.0, base_z=0.0)
    win._after_model_change()
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetPosition(-10.0, -14.0, 8.5)
    cam.SetFocalPoint(4.0, 3.0, 3.0)
    cam.SetViewUp(0.0, 0.0, 1.0)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    _settle()
    return b


def _has_point(pts: np.ndarray, target, atol: float = 1e-5) -> bool:
    if len(pts) == 0:
        return False
    d = np.linalg.norm(pts - np.asarray(target, dtype=np.float64)[None, :], axis=1)
    return bool(np.min(d) <= atol)


# ===========================================================================
# 1. Finer Snap Increments
# ===========================================================================


def test_default_snap_step_and_fine_combo_options(win):
    assert win._snap_step() == pytest.approx(0.05, abs=1e-9)
    assert win.snap.currentText() == "0.05 m"
    assert win._grid_step == pytest.approx(0.05, abs=1e-9)

    actual = [(win.snap.itemText(i), float(win.snap.itemData(i))) for i in range(win.snap.count())]
    expected = [
        ("Off", 0.0),
        ("0.01 m", 0.01),
        ("0.02 m", 0.02),
        ("0.05 m", 0.05),
        ("0.1 m", 0.1),
        ("0.25 m", 0.25),
        ("0.5 m", 0.5),
        ("1 m", 1.0),
    ]
    assert actual == expected


def test_snap_xy_uses_5cm_increments_and_does_not_hijack_25cm_away(win):
    win.project.add_building(box(0.0, 0.0, 10.0, 8.0), 6.0, base_z=0.0)
    win._after_model_change()
    assert win._snap_step() == pytest.approx(0.05)

    # 5 cm increments away from any corner
    p1 = win._snap_xy((2.03, 3.12))
    assert np.allclose(p1, [2.05, 3.10], atol=1e-6)
    p2 = win._snap_xy((2.08, 3.17))
    assert np.allclose(p2, [2.10, 3.15], atol=1e-6)

    # Point 0.25 m away from corner (0, 0) must NOT be hijacked to (0, 0)
    near_25cm = win._snap_xy((0.25, 0.0))
    assert np.allclose(near_25cm, [0.25, 0.0], atol=1e-6)
    near_25cm_diag = win._snap_xy((-0.25, 0.0))
    assert np.allclose(near_25cm_diag, [-0.25, 0.0], atol=1e-6)

    # Very close to corner (within radius = min(0.20, max(0.05, 0.05 * 1.5)) = 0.075 m) still snaps to corner
    very_close = win._snap_xy((0.04, 0.02))
    assert np.allclose(very_close, [0.0, 0.0], atol=1e-6)


def test_push_pull_wall_advances_in_5cm_increments_not_half_metre_leaps(win):
    b = _setup_6m_building_view(win)
    assert win._snap_step() == pytest.approx(0.05)

    # Pick the right wall (x = 10, normal = (+1, 0, 0))
    wall_pt = np.array([10.0, 4.0, 3.0], dtype=np.float64)
    from postterra_sketchmapper.modeling import edge_geometry, nearest_edge

    ring, edge = nearest_edge(b.polygon, wall_pt[:2])
    en = edge_geometry(b.polygon, ring, edge)[2]
    assert np.allclose(en, [1.0, 0.0], atol=1e-6)

    win.project.checkpoint()
    win._drag = {
        "kind": "wall",
        "ids": [b.id],
        "pos": wall_pt.copy(),
        "dir": np.array([en[0], en[1], 0.0], dtype=np.float64),
        "ring": ring,
        "edge": edge,
        "base": win.project.building_pose([b.id]),
    }

    # Dragging by +0.05 m, +0.10 m, +0.15 m, +0.20 m moves the wall cleanly in 5 cm steps
    for target_t in (0.05, 0.10, 0.15, 0.20):
        px, py = _world_to_disp(win, wall_pt + np.array([target_t, 0.0, 0.0]))
        win._drag_update(px, py)
        updated = win.project.building(b.id)
        max_x = float(updated.polygon.bounds[2])
        assert max_x == pytest.approx(10.0 + target_t, abs=0.051)
        # Specifically verify fine 0.05 m quantization (multiple of 0.05, NOT rounded to 0.0 or 0.5)
        actual_t = win._drag["t"]
        assert abs(round(actual_t / 0.05) * 0.05 - actual_t) < 1e-6
        assert actual_t > 0.0 and actual_t < 0.45

    # Exact synthetic ray test: raw +0.06 m snaps to +0.05 m, +0.14 m snaps to +0.15 m (never 0.0 or 0.5)
    orig_ray = win._display_ray
    try:
        for raw_dx, expected_t in ((0.06, 0.05), (0.14, 0.15), (0.23, 0.25)):
            ray_o = wall_pt + np.array([raw_dx, 0.0, 5.0])
            ray_d = np.array([0.0, 0.0, -1.0])
            win._display_ray = lambda _x, _y, o=ray_o, d=ray_d: (o, d)
            win._drag_update(0, 0)
            assert win._drag["t"] == pytest.approx(expected_t, abs=1e-9)
            assert win.project.building(b.id).polygon.bounds[2] == pytest.approx(10.0 + expected_t, abs=1e-6)
    finally:
        win._display_ray = orig_ray
        win._drag = None


def test_cadtools_snap_toggle_off_and_on_restores_fine_step(win):
    assert win._toggle_state("SNAP") is True
    assert win._snap_step() == pytest.approx(0.05)

    # Toggle SNAP off -> 0.0 ("Off")
    win._set_toggle("SNAP", False)
    assert win._toggle_state("SNAP") is False
    assert win._snap_step() == pytest.approx(0.0)
    assert win.snap.currentText() == "Off"

    # Toggle SNAP back on -> restores 0.05 m
    win._set_toggle("SNAP", True)
    assert win._toggle_state("SNAP") is True
    assert win._snap_step() == pytest.approx(0.05)
    assert win.snap.currentText() == "0.05 m"

    # Choose an even finer step (0.02 m), toggle off & back on -> restores 0.02 m
    win.snap.setCurrentIndex(win.snap.findData(0.02))
    assert win._snap_step() == pytest.approx(0.02)
    win._set_toggle("SNAP", False)
    assert win._snap_step() == pytest.approx(0.0)
    win._set_toggle("SNAP", True)
    assert win._snap_step() == pytest.approx(0.02)

    # Fallback when _grid_step is not in combo -> falls back cleanly to 0.05 m
    win._set_toggle("SNAP", False)
    win._grid_step = 0.1234
    win._set_toggle("SNAP", True)
    assert win._snap_step() == pytest.approx(0.05)


# ===========================================================================
# 2. 3D Pinpoint Engine & Tape Measure Accuracy
# ===========================================================================


def test_extract_scene_snap_3d_buildings_roofs_and_guides():
    prj = Project()
    prj.new_scene()

    # 10 x 8 x 6.00 m building
    b = prj.add_building(box(0.0, 0.0, 10.0, 8.0), 6.0, base_z=0.0)
    # Second building with a gable roof (eave at 4.0 m, rise 2.0 m)
    b_roof = prj.add_building(box(20.0, 0.0, 30.0, 8.0), 4.0, base_z=0.0)
    b_roof = prj.set_roof(b_roof.id, RoofSpec(kind="gable", rise=2.0, overhang=0.0))
    roof_top_z = b_roof.roof.top()
    assert roof_top_z >= 6.0 - 1e-4
    # 2D ground guide + 3D vertical-wall guide + guide point
    prj.add_guide((0.0, 2.0), (1.0, 0.0), 0.0)
    prj.guides.append({"p3": [0.0, 0.0, 3.0], "u3": [1.0, 0.0, 0.0]})
    prj.guide_points.append(np.array([5.0, 5.0, 6.0], dtype=np.float64))

    snap = extract_scene_snap_3d(prj)

    # Exact 3D bottom (z=0) AND top (z=6.00) corners of the 6.00 m building
    for x in (0.0, 10.0):
        for y in (0.0, 8.0):
            assert _has_point(snap.endpoints, (x, y, 0.0)), f"Missing bottom corner ({x}, {y}, 0)"
            assert _has_point(snap.endpoints, (x, y, 6.0)), f"Missing top corner ({x}, {y}, 6)"

    # Exact 3D vertical and horizontal edge midpoints of the 6.00 m building
    assert _has_point(snap.midpoints, (0.0, 0.0, 3.0))
    assert _has_point(snap.midpoints, (10.0, 0.0, 3.0))
    assert _has_point(snap.midpoints, (5.0, 0.0, 6.0))
    assert _has_point(snap.midpoints, (0.0, 4.0, 0.0))

    # Edges include the exact vertical 6.00 m edge (0,0,0)-(0,0,6)
    has_vertical_edge = False
    for a, c in zip(snap.edges_a, snap.edges_b):
        if (
            (np.allclose(a, (0.0, 0.0, 0.0), atol=1e-5) and np.allclose(c, (0.0, 0.0, 6.0), atol=1e-5))
            or (np.allclose(c, (0.0, 0.0, 0.0), atol=1e-5) and np.allclose(a, (0.0, 0.0, 6.0), atol=1e-5))
        ):
            has_vertical_edge = True
            break
    assert has_vertical_edge, "Expected exact 6.00 m vertical corner edge in SceneSnap3D"

    # Gable roof ridge endpoints extracted from the roof solid
    ridge_verts = b_roof.roof.solid.vertices[np.isclose(b_roof.roof.solid.vertices[:, 2], roof_top_z, atol=1e-4)]
    assert len(ridge_verts) >= 2
    for rv in ridge_verts:
        assert _has_point(snap.endpoints, rv), f"Missing roof ridge vertex {rv}"

    # Guides (2D + 3D origins and explicit guide_point) + guide x edge intersections
    assert _has_point(snap.guide_pts, (0.0, 2.0, 0.0))
    assert _has_point(snap.guide_pts, (0.0, 0.0, 3.0))
    assert _has_point(snap.guide_pts, (5.0, 5.0, 6.0))
    assert _has_point(snap.intersections, (10.0, 2.0, 0.0))
    assert _has_point(snap.intersections, (10.0, 0.0, 3.0))

    # Respects hidden_bids cleanly
    snap_hidden = extract_scene_snap_3d(prj, hidden_bids={b.id})
    assert not _has_point(snap_hidden.endpoints, (0.0, 0.0, 6.0))
    assert _has_point(snap_hidden.endpoints, ridge_verts[0])


def test_find_pinpoint_3d_endpoint_midpoint_on_edge_on_face_and_off_silhouette():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0.0, 0.0, 10.0, 8.0), 6.0, base_z=0.0)
    snap = extract_scene_snap_3d(prj)

    w2s, ray_for_px = _make_perspective_camera(eye=(-8.0, -12.0, 7.0), target=(4.0, 3.0, 3.0))

    # 1. Near top corner (0, 0, 6) slightly OUTSIDE the mesh silhouette (hit_point=None) -> green Endpoint
    top_corner = np.array([0.0, 0.0, 6.0])
    top_px, _ = w2s(top_corner.reshape(1, 3))
    off_top_cursor = top_px[0] + np.array([-5.0, 4.0])  # ~6.4 px off-corner outside silhouette
    ro, rd = ray_for_px(*off_top_cursor)
    hit_top = find_pinpoint_3d(
        ro, rd, snap, world_to_screen=w2s, cursor_xy=off_top_cursor, hit_point=None, px_tol=12.0
    )
    assert hit_top is not None
    assert hit_top.kind == "endpoint"
    assert hit_top.label == "Endpoint" == PINPOINT_LABELS["endpoint"]
    assert hit_top.color == "#22c55e" == PINPOINT_COLORS["endpoint"]
    assert np.allclose(hit_top.point, top_corner, atol=1e-6)

    # 2. Edge center (0, 0, 3) -> cyan Midpoint (#06b6d4)
    mid_pt = np.array([0.0, 0.0, 3.0])
    mid_px, _ = w2s(mid_pt.reshape(1, 3))
    near_mid = mid_px[0] + np.array([3.0, -2.0])
    ro, rd = ray_for_px(*near_mid)
    hit_mid = find_pinpoint_3d(
        ro, rd, snap, world_to_screen=w2s, cursor_xy=near_mid, hit_point=None, px_tol=12.0
    )
    assert hit_mid is not None
    assert hit_mid.kind == "midpoint"
    assert hit_mid.label == "Midpoint"
    assert hit_mid.color == "#06b6d4"
    assert np.allclose(hit_mid.point, mid_pt, atol=1e-6)

    # 3. Along vertical edge away from endpoints & midpoint (0, 0, 1.8) -> red On Edge (#ef4444)
    edge_pt = np.array([0.0, 0.0, 1.8])
    edge_px, _ = w2s(edge_pt.reshape(1, 3))
    near_edge = edge_px[0] + np.array([-2.0, 0.0])
    ro, rd = ray_for_px(*near_edge)
    hit_edge = find_pinpoint_3d(
        ro, rd, snap, world_to_screen=w2s, cursor_xy=near_edge, hit_point=None, px_tol=12.0
    )
    assert hit_edge is not None
    assert hit_edge.kind == "on_edge"
    assert hit_edge.label == "On Edge"
    assert hit_edge.color == "#ef4444"
    assert hit_edge.point[0] == pytest.approx(0.0, abs=1e-5)
    assert hit_edge.point[1] == pytest.approx(0.0, abs=1e-5)
    assert 1.5 < hit_edge.point[2] < 2.1

    # 4. Interior wall face (away from corners, midpoints, center, and edges) -> blue On Face (#2563eb)
    face_pt = np.array([2.7, 0.0, 2.2])
    face_px, _ = w2s(face_pt.reshape(1, 3))
    ro, rd = ray_for_px(*face_px[0])
    hit_face = find_pinpoint_3d(
        ro, rd, snap, world_to_screen=w2s, cursor_xy=face_px[0], hit_point=face_pt, px_tol=12.0
    )
    assert hit_face is not None
    assert hit_face.kind == "on_face"
    assert hit_face.label == "On Face"
    assert hit_face.color == "#2563eb"
    assert np.allclose(hit_face.point, face_pt, atol=1e-6)

    # 5. Headless ray-only mode (no world_to_screen) also snaps corners accurately
    ray_o = np.array([-5.0, -5.0, 6.08])
    ray_d = np.array([5.0, 5.0, 0.0])
    hit_ray = find_pinpoint_3d(ray_o, ray_d, snap, hit_point=None, world_tol=0.25)
    assert hit_ray is not None
    assert hit_ray.kind == "endpoint"
    assert np.allclose(hit_ray.point, top_corner, atol=1e-6)


def test_tape_measure_end_to_end_6m_wall_snaps_exact_6_00m(win):
    _setup_6m_building_view(win)
    win.set_mode("tape")
    assert win.click_mode == "tape"
    assert win.osnap_on is True

    bot_corner = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    top_corner = np.array([0.0, 0.0, 6.0], dtype=np.float64)
    bx, by = _world_to_disp(win, bot_corner)
    tx, ty = _world_to_disp(win, top_corner)

    # Slightly off-corner clicks (4 px off top corner outside silhouette, 4 px off bottom corner)
    # Previously without 3D pinpoint snapping this read ~5.97 m or missed the silhouette entirely!
    p1 = win._tape_point(tx - 4, ty + 3)
    assert p1 is not None
    assert np.allclose(p1, top_corner, atol=1e-4)
    assert win._pp_last is not None and win._pp_last.kind == "endpoint"

    assert win._tape_click(tx - 4, ty + 3) is True
    assert win._tape_start is not None
    assert np.allclose(win._tape_start, top_corner, atol=1e-4)

    assert win._tape_click(bx + 3, by - 3) is True
    assert len(win.measurements) == 1
    a, b_pt, dist = win.measurements[-1]
    assert np.allclose(a, top_corner, atol=1e-4)
    assert np.allclose(b_pt, bot_corner, atol=1e-4)
    assert dist == pytest.approx(6.00, abs=1e-4)


def test_hover_in_tape_line_pushpull_activates_pinpoint_overlay_and_clear_hides_it(win):
    _setup_6m_building_view(win)

    top_corner = np.array([0.0, 0.0, 6.0], dtype=np.float64)
    mid_vertical = np.array([0.0, 0.0, 3.0], dtype=np.float64)
    on_vertical_edge = np.array([0.0, 0.0, 1.7], dtype=np.float64)

    tx, ty = _world_to_disp(win, top_corner)
    mx, my = _world_to_disp(win, mid_vertical)
    ex, ey = _world_to_disp(win, on_vertical_edge)

    # 1. Tape Measure hover -> Endpoint, Midpoint, On Edge with visible overlay
    win.set_mode("tape")
    win._pp_hover(tx - 3, ty + 2)
    assert win._pp_last is not None
    assert win._pp_last.kind == "endpoint"
    assert win._pp_last.color == "#22c55e"
    assert win._pp_overlay is not None and win._pp_overlay.isVisible()

    win._pp_hover(mx + 2, my - 1)
    assert win._pp_last is not None
    assert win._pp_last.kind == "midpoint"
    assert win._pp_last.color == "#06b6d4"
    assert win._pp_overlay.isVisible()

    win._pp_hover(ex - 2, ey)
    assert win._pp_last is not None
    assert win._pp_last.kind == "on_edge"
    assert win._pp_last.color == "#ef4444"
    assert win._pp_overlay.isVisible()

    # 2. Line tool hover activates overlay
    win.set_mode("line")
    assert win._pp_last is None
    assert not win._pp_overlay.isVisible()
    win._pp_hover(tx + 2, ty - 2)
    assert win._pp_last is not None and win._pp_last.kind == "endpoint"
    assert win._pp_overlay.isVisible()

    # 3. Push/Pull tool hover activates overlay
    win.set_mode("pushpull")
    assert not win._pp_overlay.isVisible()
    win._pp_hover(mx - 2, my + 1)
    assert win._pp_last is not None and win._pp_last.kind == "midpoint"
    assert win._pp_overlay.isVisible()

    # 4. _pp_clear() immediately hides overlay and clears _pp_last
    win._pp_clear()
    assert win._pp_last is None
    assert win._pp_overlay.isHidden() is True
    assert win._pp_overlay.isVisible() is False


def test_osnap_off_disables_pinpoint_snapping_cleanly(win):
    _setup_6m_building_view(win)
    top_corner = np.array([0.0, 0.0, 6.0], dtype=np.float64)
    tx, ty = _world_to_disp(win, top_corner)

    win.set_mode("tape")
    win._pp_hover(tx - 3, ty + 2)
    assert win._pp_last is not None and win._pp_last.kind == "endpoint"
    assert win._pp_overlay is not None and win._pp_overlay.isVisible()

    # Turn OSNAP off via cadtools toggle -> hides overlay & disables pinpoint_pick_3d
    win._set_toggle("OSNAP", False)
    assert win.osnap_on is False
    assert win._pp_last is None
    assert win._pp_overlay.isHidden() is True

    assert win.pinpoint_pick_3d(tx - 3, ty + 2, show=True) is None
    assert win._pp_hover(tx - 3, ty + 2) is None
    assert win._pp_last is None
    assert win._pp_overlay.isHidden() is True

    # With osnap_on=False, an off-silhouette _tape_point does NOT snap to the 6.00 m top corner
    p_off = win._tape_point(tx - 6, ty + 6)
    if p_off is not None:
        assert not np.allclose(p_off, top_corner, atol=1e-2)

    # Turning OSNAP back on re-enables pinpoint snapping immediately
    win._set_toggle("OSNAP", True)
    assert win.osnap_on is True
    hit = win.pinpoint_pick_3d(tx - 3, ty + 2, show=True)
    assert hit is not None and hit.kind == "endpoint"
    assert np.allclose(hit.point, top_corner, atol=1e-4)
    assert win._pp_overlay.isVisible()
