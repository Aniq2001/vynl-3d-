"""Comprehensive automated QA tests for all 4 new 1:1 SketchUp manual tools:

1. Live 3D "On Face" Protractor & Rotate Gizmo + 3D On-Face Angled Guidelines
2. Manual Wall-Triangle Push/Pull Roof Carving & Sloped Eave Pull (Videos 2 & 3)
3. SketchUp 4-Pin Texture Positioner — Fixed Pins & Free Pins (Video 2 484.9s & 659.1s)
4. Interactive 2-Click On-Face Image Import + Map Texture Sampling (Video 4)
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import cad, map_texture_copy
from postterra_sketchmapper.project import Project, SurfaceTexture, guide_endpoints_3d
from postterra_sketchmapper.solid import Solid
from postterra_sketchmapper.texture_uv import (
    apply_fixed_pin_drag,
    apply_free_pin_drag,
    bake_warped_face_image,
    compute_face_uvs,
    default_pin_state,
    is_quad_convex,
    solve_homography_2d,
)
from postterra_sketchmapper.ui.image_place_tools import (
    DEFAULT_FACE_OFFSET,
    IMAGE_PLACE_MODE,
    PLACED_IMAGE_SOURCE_PREFIX,
    build_placed_image_model,
    compute_placed_quad,
    parse_image_place_size,
)
from postterra_sketchmapper.ui.protractor_gizmo import (
    protractor_axis_info,
    protractor_ring_segments,
    rotate_in_plane,
)
from postterra_sketchmapper.ui.sketchtools import classify_face_line_snap


def _make_checkered_image(w: int = 128, h: int = 64) -> np.ndarray:
    """Distinct 4-quadrant RGB image so orientation, warp, and sampling bugs are obvious."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2, : w // 2] = (230, 40, 40)      # top-left: Red
    img[: h // 2, w // 2 :] = (40, 210, 60)     # top-right: Green
    img[h // 2 :, : w // 2] = (40, 90, 230)     # bottom-left: Blue
    img[h // 2 :, w // 2 :] = (240, 210, 40)    # bottom-right: Yellow
    return img


def _make_window(qapp):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    qapp.processEvents()
    return win


# ===========================================================================
# 1. Live 3D "On Face" Protractor & Rotate Gizmo + 3D Angled Guides
# ===========================================================================


def test_protractor_axis_colors_and_coplanar_ring_segments():
    # Axis color detection: Blue (Z), Green (Y), Red (X), Black/Charcoal (sloped face)
    k_z, rgb_z, lbl_z = protractor_axis_info((0, 0, 1))
    assert k_z == "z" and rgb_z[2] > rgb_z[0] and "Blue" in lbl_z

    k_y, rgb_y, lbl_y = protractor_axis_info((0, -1, 0))
    assert k_y == "y" and rgb_y[1] > rgb_y[0] and rgb_y[1] > rgb_y[2] and lbl_y == "On Face"

    k_x, rgb_x, lbl_x = protractor_axis_info((1, 0, 0))
    assert k_x == "x" and rgb_x[0] > rgb_x[1] and rgb_x[0] > rgb_x[2] and lbl_x == "On Face"

    sloped_n = np.array([0.0, -0.6, 0.8])
    k_s, rgb_s, lbl_s = protractor_axis_info(sloped_n)
    assert k_s == "face" and max(rgb_s) < 0.35 and lbl_s == "On Face"

    # Ring segments must be strictly coplanar with the hovered normal (vertical wall + sloped roof)
    for center, normal in (
        (np.array([5.0, 0.0, 2.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([2.0, 3.0, 5.0]), sloped_n / np.linalg.norm(sloped_n)),
    ):
        segs = protractor_ring_segments(center, normal, radius=1.2, locked=True)
        assert len(segs) >= 24  # ring + tick marks + crosshair + lock rim
        n_unit = normal / np.linalg.norm(normal)
        for seg in segs:
            pts = np.asarray(seg, float)
            dists = np.abs((pts - center) @ n_unit)
            assert np.all(dists < 1e-6)


def test_3d_onface_protractor_guides_and_project_roundtrip(qapp):
    win = _make_window(qapp)
    prj = win.project
    prj.add_building(box(0, 0, 10, 8), 4.0)
    win._after_model_change()

    # Place a 3D guide on the vertical Y-facing front wall (normal = (0, -1, 0)) at 30 deg & 4:12 slope
    centre = np.array([5.0, 0.0, 2.0])
    wall_n = np.array([0.0, -1.0, 0.0])
    base_u = np.array([1.0, 0.0, 0.0])

    assert win.add_3d_angle_guide(centre, wall_n, base_u, 30.0) is True
    pitch_deg = cad.parse_angle("4:12")
    assert pitch_deg == pytest.approx(math.degrees(math.atan(4.0 / 12.0)), abs=1e-6)
    assert win.add_3d_angle_guide(centre, wall_n, base_u, pitch_deg) is True

    assert len(prj.guides) == 2
    for g, expected_deg in zip(prj.guides, (30.0, pitch_deg)):
        assert g.get("p3") is not None and g.get("u3") is not None
        u3 = np.asarray(g["u3"], float)
        assert abs(np.dot(u3, wall_n)) < 1e-6  # lies cleanly on the vertical wall plane
        expected_u = rotate_in_plane(base_u, wall_n, expected_deg)
        assert abs(abs(np.dot(u3, expected_u)) - 1.0) < 1e-6
        a, b = guide_endpoints_3d(g, reach=20.0)
        assert np.linalg.norm(b - a) == pytest.approx(40.0, abs=1e-4)

    # Also add a legacy 2D ground guide so render_guides exercises BOTH 2D + 3D guides simultaneously
    prj.add_guide((0.0, 0.0), (1.0, 0.0), 0.0)
    assert len(prj.guides) == 3
    win.render_guides(render=True)

    # Project.to_dict() / from_dict() round-trip preserves 3D guides faithfully
    data = prj.to_dict()
    reloaded = Project.from_dict(data)
    assert len(reloaded.guides) == 3
    assert np.allclose(reloaded.guides[0]["p3"], centre)
    assert np.allclose(reloaded.guides[0]["u3"], prj.guides[0]["u3"])
    assert np.allclose(reloaded.guides[1]["u3"], prj.guides[1]["u3"])
    assert reloaded.guides[2].get("p3") is None  # legacy 2D guide stays 2D

    # Offscreen MainWindow hover, Shift plane lock, arrow-key override, and clear
    win.set_mode("protractor")
    win._pg_last_plane = (centre.copy(), wall_n.copy(), "On Face")
    win._pg_show(centre, wall_n, label="On Face", render=True)
    assert win._pg_actors

    assert win._hold_lock_on(Qt.Key_Shift) is True
    assert win._pg_lock_active is True and win._pg_locked_plane is not None
    assert win._hold_lock_off(Qt.Key_Shift) is True
    assert win._pg_lock_active is False and win._pg_locked_plane is None

    assert win._pg_arrow_key(Qt.Key_Right) is True
    assert win._pg_axis_override == "x"
    assert win._pg_arrow_key(Qt.Key_Down) is True
    assert win._pg_axis_override is None

    win.set_mode("select")
    assert win._pg_actors == []


# ===========================================================================
# 2. Manual Wall-Triangle Push/Pull Roof Carving & Sloped Eave Pull
# ===========================================================================


def test_wall_triangle_roof_carving_and_sloped_eave_pull():
    # Exact Video 2 & 3 workflow: 10 x 8 x 4 box
    s = Solid.from_prism(box(0, 0, 10, 8), 0.0, 4.0)
    assert s.is_closed() and s.volume() == pytest.approx(320.0)

    # Verify wall-line snapping prioritizes Midpoint & Endpoint even on non-grid widths
    wall_poly = box(0.0, 0.0, 9.5, 4.0)
    pt_mid, kind_mid, lbl_mid = classify_face_line_snap(wall_poly, None, (4.73, 3.98), tol=0.25, step=0.5)
    assert kind_mid == "edge" and lbl_mid == "Midpoint" and np.allclose(pt_mid, [4.75, 4.0], atol=1e-6)
    pt_end, kind_end, lbl_end = classify_face_line_snap(wall_poly, None, (0.04, 3.97), tol=0.25, step=0.5)
    assert kind_end == "edge" and lbl_end == "Endpoint" and np.allclose(pt_end, [0.0, 4.0], atol=1e-6)

    # Split the front wall (y = 0) with 2 diagonals from top midpoint (5, 0, 4) to eaves at z = 1.5
    front = s.face_at((5.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    s = s.split_face(front, (5.0, 0.0, 4.0), (0.0, 0.0, 1.5))
    front_right = s.face_at((8.0, 0.0, 3.0), (0.0, -1.0, 0.0))
    s = s.split_face(front_right, (5.0, 0.0, 4.0), (10.0, 0.0, 1.5))
    assert s.is_closed() and s.volume() == pytest.approx(320.0)

    # Check opposite-wall carving limit on upper-left triangle
    ul_face = s.face_at((1.0, 0.0, 3.5), (0.0, -1.0, 0.0))
    assert s.push_limit(ul_face) == pytest.approx(-8.0, abs=1e-5)

    # Push upper-left triangle PAST the back wall (-9.5 m -> auto-clamped cleanly to -8.0 m)
    s = s.push_pull(ul_face, -9.5)
    assert s.is_closed()
    # Removed wedge volume = (0.5 * 5 * 2.5) * 8 = 50.0 m^3 -> 270.0 m^3
    assert s.volume() == pytest.approx(270.0, abs=1e-3)

    # Upper-right diagonal split MUST still be intact; push it through (-8.0 m)
    ur_face = s.face_at((9.0, 0.0, 3.5), (0.0, -1.0, 0.0))
    assert s.push_limit(ur_face) == pytest.approx(-8.0, abs=1e-5)
    s = s.push_pull(ur_face, -8.0)
    assert s.is_closed()
    # Final watertight gable volume = 320 - 2 * 50 = 220.0 m^3
    assert s.volume() == pytest.approx(220.0, abs=1e-3)
    assert len(s.faces) == 7  # bottom, left wall, right wall, front gable, back gable, 2 roof slopes

    # Pull one of the newly carved sloped roof faces outward (+0.5 m) cleanly
    left_slope_n = np.array([-2.5, 0.0, 5.0])
    left_slope_n /= np.linalg.norm(left_slope_n)
    slope_idx = s.face_at((2.5, 4.0, 2.75), left_slope_n)
    slope_area = math.hypot(5.0, 2.5) * 8.0
    s_eave = s.push_pull(slope_idx, 0.5)
    assert s_eave.is_closed()
    assert s_eave.volume() > s.volume() + 0.4 * slope_area


# ===========================================================================
# 3. SketchUp 4-Pin Texture Positioner (Fixed Pins + Free Pins)
# ===========================================================================


def test_texture_uv_four_fixed_pins_free_pins_and_bake():
    bounds_st = (0.0, 0.0, 4.0, 2.0)  # (s0, t0, s1, t1)
    st0 = default_pin_state(bounds_st, fixed_mode=True)
    assert st0.fixed_mode is True
    assert is_quad_convex(st0.pins_2d)

    # Pin 0 — Red Move: pure translation of all 4 pins
    st_move = apply_fixed_pin_drag(st0, 0, (1.5, 0.75))
    delta = np.asarray(st_move.pins_2d) - np.asarray(st0.pins_2d)
    assert np.allclose(delta, np.array([[1.5, 0.75]] * 4))

    # Pin 1 — Green Scale + Rotate around Red anchor
    st_sr = apply_fixed_pin_drag(st0, 1, (0.0, 8.0))  # +90 deg rotation, 2x uniform scale
    assert np.allclose(st_sr.pins_2d[0], (0.0, 0.0), atol=1e-6)
    assert np.allclose(st_sr.pins_2d[1], (0.0, 8.0), atol=1e-6)
    # V axis rotated +90 deg & scaled 2x: (0, 2) -> (-4, 0)
    assert np.allclose(st_sr.pins_2d[2], (-4.0, 0.0), atol=1e-6)

    # Pin 2 — Blue Shear / V-Scale keeping Red & Green U axis fixed
    st_sh = apply_fixed_pin_drag(st0, 2, (1.0, 3.0))
    assert np.allclose(st_sh.pins_2d[0], st0.pins_2d[0])
    assert np.allclose(st_sh.pins_2d[1], st0.pins_2d[1])
    assert np.allclose(st_sh.pins_2d[2], (1.0, 3.0))
    assert np.allclose(st_sh.pins_2d[3], (5.0, 3.0))

    # Pin 3 — Yellow Distort (perspective warp)
    st_dist = apply_fixed_pin_drag(st0, 3, (3.2, 2.6))
    assert np.allclose(st_dist.pins_2d[3], (3.2, 2.6))
    assert is_quad_convex(st_dist.pins_2d)

    # Free Pins — 4 independent corner homography & exact inverse UV mapping
    st_free = default_pin_state(bounds_st, fixed_mode=False)
    st_free = apply_free_pin_drag(st_free, 0, (0.3, 0.2))
    st_free = apply_free_pin_drag(st_free, 3, (3.6, 2.3))
    H = solve_homography_2d(st_free.source_uvs, st_free.pins_2d)
    assert H.shape == (3, 3)
    uvs = compute_face_uvs(np.asarray(st_free.pins_2d, float), st_free)
    assert np.allclose(uvs, np.asarray(st_free.source_uvs, float), atol=1e-6)

    # bake_warped_face_image produces valid RGB output preserving 4:2 face aspect at requested max dim
    src = _make_checkered_image(128, 64)
    baked_id = bake_warped_face_image(src, bounds_st, st0, out_px=64, repeat=True)
    assert baked_id.shape == (32, 64, 3) and baked_id.dtype == np.uint8
    baked_warp = bake_warped_face_image(src, bounds_st, st_free, out_px=64, repeat=True)
    assert baked_warp.shape == (32, 64, 3) and not np.array_equal(baked_id, baked_warp)


def test_mainwindow_texture_position_session_context_menu_and_undo(qapp):
    win = _make_window(qapp)
    prj = win.project
    b = prj.add_building(box(0, 0, 8, 6), 4.0)
    src_img = _make_checkered_image(128, 128)
    orig_tex = SurfaceTexture(src_img.copy(), 4.0, 4.0, "Checkered")
    prj.building_textures[b.id] = {"walls": orig_tex, "roof": orig_tex}
    win._after_model_change(select=[b.id])

    # Right-click context menu on a selected building includes Texture -> Position (4 Pins) & Reset Position
    menu = win.view_menu_at(0, 0)
    tex_sub = next(
        (a.menu() for a in menu.actions() if a.menu() is not None and a.menu().title().replace("&", "") == "Texture"),
        None,
    )
    assert tex_sub is not None
    sub_labels = [a.text() for a in tex_sub.actions()]
    assert "Position (4 Pins)" in sub_labels
    assert "Reset Position" in sub_labels

    # Start via CAD command POSTEX on selected building
    assert win.run_command("POSTEX") is True
    assert win.is_texture_positioning() is True
    assert win._texpos_state["pin_state"].fixed_mode is True

    # Toggle Fixed <-> Free Pins via Shift key hook and public method
    assert win._texpos_key("Shift") is True
    assert win._texpos_state["pin_state"].fixed_mode is False
    assert win.toggle_texture_pin_mode() is True
    assert win._texpos_state["pin_state"].fixed_mode is True

    # Cancel restores cleanly without adding an undo entry
    undo_before = len(prj._undo)
    assert win.drag_texture_pin(0, (1.0, 0.5)) is True
    assert win._texpos_key("Esc") is True
    assert win.is_texture_positioning() is False
    assert len(prj._undo) == undo_before

    # Begin -> drag pin -> toggle free -> drag -> finish -> 1 undo step -> undo restores original
    assert win.begin_texture_position({"bid": b.id, "surface": "walls"}) is True
    assert win.drag_texture_pin(1, (5.5, 1.2)) is True
    assert win.toggle_texture_pin_mode() is True
    assert win.drag_texture_pin(3, (6.0, 3.8)) is True
    assert win.finish_texture_position() is True
    assert win.is_texture_positioning() is False
    assert len(prj._undo) == undo_before + 1

    warped_tex = prj.building_textures[b.id]["walls"]
    assert not np.array_equal(warped_tex.image, orig_tex.image)

    assert prj.undo() is True
    restored_tex = prj.building_textures[b.id]["walls"]
    assert np.array_equal(restored_tex.image, orig_tex.image)


# ===========================================================================
# 4. Interactive 2-Click On-Face Image Import + Map Texture Sampling
# ===========================================================================


def test_placed_image_model_horizontal_vertical_and_map_sampling(tmp_path, qapp):
    img = _make_checkered_image(200, 100)  # aspect = 2:1
    img_path = tmp_path / "site_plan.png"
    Image.fromarray(img).save(img_path)

    # Pure helper: horizontal map plate + vertical wall quad
    horiz = build_placed_image_model(
        img,
        origin_xyz=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
        u_axis=(1.0, 0.0, 0.0),
        width=20.0,
        height=10.0,
        name="SitePlan",
        source_path=str(img_path),
    )
    assert horiz.source.startswith(PLACED_IMAGE_SOURCE_PREFIX)
    assert len(horiz.parts) == 1
    h_world = (horiz.parts[0].vertices @ horiz.matrix[:3, :3].T) + horiz.matrix[:3, 3]
    assert np.allclose(h_world[:, 2], DEFAULT_FACE_OFFSET, atol=1e-6)
    assert map_texture_copy.is_ground_map_model(horiz) is True

    # Sample the horizontally placed image with map_texture_copy.sample_from_ground_model!
    sample = map_texture_copy.sample_from_ground_model(horiz)
    assert sample is not None and sample.is_projected
    assert sample.bounds == pytest.approx((0.0, 0.0, 20.0, 10.0), abs=1e-4)
    assert sample.image.shape[:2] == (100, 200)
    # Top-left pixel (row 0, col 0) is Red; bottom-right pixel (row -1, col -1) is Yellow
    assert tuple(sample.image[5, 5, :3]) == (230, 40, 40)
    assert tuple(sample.image[-5, -5, :3]) == (240, 210, 40)

    # Vertical front-wall quad (normal = (0, -1, 0), u_axis = (1, 0, 0))
    vert = build_placed_image_model(
        img,
        origin_xyz=(2.0, 0.0, 0.5),
        normal=(0.0, -1.0, 0.0),
        u_axis=(1.0, 0.0, 0.0),
        width=6.0,
        height=3.0,
        name="FacadePhoto",
    )
    v_verts = (vert.parts[0].vertices @ vert.matrix[:3, :3].T) + vert.matrix[:3, 3]
    assert np.allclose(v_verts[:, 1], -DEFAULT_FACE_OFFSET, atol=1e-6)
    assert float(v_verts[:, 2].min()) == pytest.approx(0.5, abs=1e-5)
    assert float(v_verts[:, 2].max()) == pytest.approx(3.5, abs=1e-5)

    # Scaling modes: Uniform, Ctrl By Center, Shift Non-Uniform, and VCB parsing
    origin_q, w_u, h_u, _su, _sv = compute_placed_quad(
        (0, 0, 0), (8, 1, 0), (0, 0, 1), (1, 0, 0), aspect_wh=2.0
    )
    assert w_u == pytest.approx(8.0) and h_u == pytest.approx(4.0)
    assert np.allclose(origin_q, [0.0, 0.0, 0.0])

    origin_c, w_c, h_c, _su, _sv = compute_placed_quad(
        (5, 5, 0), (9, 6, 0), (0, 0, 1), (1, 0, 0), aspect_wh=2.0, by_center=True
    )
    assert w_c == pytest.approx(8.0) and h_c == pytest.approx(4.0)
    assert np.allclose(origin_c, [1.0, 3.0, 0.0])

    _origin_n, w_n, h_n, _su, _sv = compute_placed_quad(
        (0, 0, 0), (9, 7, 0), (0, 0, 1), (1, 0, 0), aspect_wh=2.0, non_uniform=True
    )
    assert w_n == pytest.approx(9.0) and h_n == pytest.approx(7.0)

    assert parse_image_place_size("12", 2.0) == pytest.approx((12.0, 6.0))
    assert parse_image_place_size("12,8", 2.0) == pytest.approx((12.0, 8.0))

    # Offscreen MainWindow: File menu action, commit_placed_image + Undo, and IMPORTIMG + VCB _cmd_submit
    win = _make_window(qapp)
    assert hasattr(win, "import_image_face_act")
    assert "Import Image on Face" in win.import_image_face_act.text()

    n0 = len(win.project.models)
    placed = win.commit_placed_image(img_path, (0, 0, 0), normal=(0, 0, 1), u_axis=(1, 0, 0), width=10.0)
    assert placed is not None and len(win.project.models) == n0 + 1
    assert map_texture_copy.sample_from_ground_model(placed) is not None

    assert win.project.undo() is True
    assert len(win.project.models) == n0

    # CAD command IMPORTIMG enters place_image mode -> Stage 1 -> Stage 2 -> VCB "12,8" commits!
    assert win.run_command(f'IMPORTIMG "{img_path}"') is True
    assert win.is_placing_image() is True
    assert win.click_mode == IMAGE_PLACE_MODE

    # Simulate Stage 1 -> Stage 2 state cleanly and submit exact dimensions via _cmd_submit
    win._imgplace_state["stage"] = 2
    win._imgplace_state["origin"] = np.array([1.0, 2.0, 0.0])
    win._imgplace_state["normal"] = np.array([0.0, 0.0, 1.0])
    win._imgplace_state["u_axis"] = np.array([1.0, 0.0, 0.0])
    win._imgplace_state["v_axis"] = np.array([0.0, 1.0, 0.0])
    win._cmd_submit("12,8")

    assert win.is_placing_image() is False
    assert len(win.project.models) == n0 + 1
    m = win.project.models[-1]
    verts = m.parts[0].vertices
    assert float(verts[:, 0].max() - verts[:, 0].min()) == pytest.approx(12.0, abs=1e-4)
    assert float(verts[:, 1].max() - verts[:, 1].min()) == pytest.approx(8.0, abs=1e-4)
