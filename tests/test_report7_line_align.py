"""Regression tests for Report 7 ("feedback: the line isnt align properly").

Covers all four verified root causes:
1. Z-lift parallax & ray-plane Z mismatch on ground / GeoTIFF at oblique 3D camera angles.
2. Active polygon points & segments (``_draw_pts``) in Smart Inference (closing onto ``pts[0]``
   and rotated-building 90° alignment without cursor trapping on ``base_xy``).
3. Excluding flat ground photos (GeoTIFF / map plates) from snap geometry across CAD,
   Smart Inference, and 3D Pinpoint extraction while keeping real 3D models snappable.
4. Suppressing conflicting ``PinpointDotOverlay`` (``On Face``) badges when ground inference /
   osnap / axis guides are active in ground drawing modes.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper.gui import MainWindow, _world_to_display
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.mapphoto import MapPhoto, apply_map_photo
from postterra_sketchmapper.pinpoint3d import extract_scene_snap_3d
from postterra_sketchmapper.project import ModelObject


def _write_tif(path, w: int = 64, h: int = 64):
    img = np.full((h, w, 3), (175, 190, 165), dtype=np.uint8)
    img[16:48, 16:48] = (115, 135, 105)
    Image.fromarray(img).save(path, format="TIFF")
    return path


def _to_disp(win: MainWindow, p3) -> tuple[float, float]:
    x, y = _world_to_display(win.plotter, np.asarray(p3, float))
    return float(x), float(y)


def _preview_points(win: MainWindow) -> np.ndarray:
    actor = win.plotter.actors.get("preview")
    assert actor is not None, "expected active preview actor"
    return np.asarray(actor.GetMapper().GetInput().points, dtype=float)


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(round(x)), int(round(y)))

    def GetEventPosition(self):
        return self.xy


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


def _place_geotiff(win: MainWindow, tmp_path, *, z_lift: float = 0.0):
    tif = _write_tif(tmp_path / "site_ortho.tif")
    corners = [[-25.0, 25.0], [25.0, 25.0], [25.0, -25.0], [-25.0, -25.0]]
    photo = win.project.add_photo_ground(tif, local_corners=corners)
    if z_lift:
        photo.matrix[2, 3] += float(z_lift)
    win._after_model_change()
    return photo


def _aim_oblique_zoomed(win: MainWindow, target_xy=(0.0, 0.0), target_z: float = 0.005):
    """Zoomed-in oblique 3D camera (~30° elevation) where a 50 mm Z-lift used to cause 15-30 px parallax."""
    win.plotter.ren_win.SetOffScreenRendering(1)
    win.plotter.ren_win.SetSize(1000, 700)
    cam = win.plotter.camera
    cam.focal_point = (float(target_xy[0]), float(target_xy[1]), float(target_z))
    cam.position = (float(target_xy[0]) - 6.0, float(target_xy[1]) - 9.0, float(target_z) + 5.5)
    cam.up = (0.0, 0.0, 1.0)
    win.plotter.reset_camera_clipping_range()
    win.plotter.render()


# ---------------------------------------------------------------------------
# 1. Oblique 3D camera + zoomed-in GeoTIFF: zero Z-lift parallax & ray alignment
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("z_lift", [0.0, 0.245], ids=["default_z_0.005", "raised_z_0.25"])
def test_oblique_zoomed_geotiff_preview_matches_cursor_and_commit(win, tmp_path, z_lift):
    photo = _place_geotiff(win, tmp_path, z_lift=z_lift)
    photo_z = float(photo.bounds()[1][2])
    expected_z = 0.005 + z_lift
    assert photo_z == pytest.approx(expected_z, abs=1e-4)
    assert win._ground_surface_z() == pytest.approx(photo_z, abs=1e-6)

    _aim_oblique_zoomed(win, target_xy=(2.0, 1.0), target_z=photo_z)

    # Verify _ground_point intersects the visible GeoTIFF plane (z = photo_z) while preserving p[2] == ground_z
    target_world = np.array([3.25, 1.85, photo_z], dtype=float)
    sx, sy = _to_disp(win, target_world)
    gp = win._ground_point(sx, sy)
    assert gp is not None
    assert gp[0] == pytest.approx(target_world[0], abs=1e-2)
    assert gp[1] == pytest.approx(target_world[1], abs=1e-2)
    assert gp[2] == pytest.approx(float(win.project.ground_z()), abs=1e-9)

    # Draw in poly mode with smart inference active; pick an off-axis target so cursor isn't axis-snapped
    win.set_mode("poly")
    p0_world = np.array([0.5, 0.2, photo_z], dtype=float)
    p1_world = np.array([3.1, 1.6, photo_z], dtype=float)  # ~28.3 deg off X axis
    x0, y0 = _to_disp(win, p0_world)
    x1, y1 = _to_disp(win, p1_world)
    ix1, iy1 = int(round(x1)), int(round(y1))

    assert win._poly_click(int(round(x0)), int(round(y0))) is True
    win._on_mouse_move(_Mouse(ix1, iy1), "MouseMoveEvent")

    pts = _preview_points(win)
    preview_end = pts[-1]
    assert float(pts[:, 2].min()) > photo_z + 0.0005

    # Screen-space projection of preview line endpoint must land within < 2.0 px of cursor (ix1, iy1)
    proj_x, proj_y = _to_disp(win, preview_end)
    px_err = math.hypot(proj_x - ix1, proj_y - iy1)
    assert px_err < 2.0, f"Preview endpoint parallax {px_err:.2f} px >= 2.0 px at photo_z={photo_z}"

    # Preview endpoint XY must match the committed _poly_click corner exactly
    assert win._poly_click(ix1, iy1) is True
    committed = np.asarray(win._draw_pts[-1], dtype=float)
    assert np.allclose(preview_end[:2], committed[:2], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Active polygon closing onto pts[0] on a GeoTIFF (0 buildings)
# ---------------------------------------------------------------------------
def test_active_polygon_closing_snaps_endpoint_pts0_over_perpendicular(win, tmp_path):
    _place_geotiff(win, tmp_path)
    assert len(win.project.buildings) == 0

    px_scale = 40.0  # 40 px = 1 m -> pick tolerance ~0.25 m
    win._in_plan = lambda x, y: False
    win._ground_point = lambda x, y: np.array([x / px_scale, y / px_scale, 0.0], dtype=float)
    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    # Trace 3 edges at ~25 deg with corner 3 slightly off so perpendicular from edge 3 misses pts[0] by ~0.12 m
    rad25 = math.radians(25.0)
    u = np.array([math.cos(rad25), math.sin(rad25)])
    v = np.array([-math.sin(rad25), math.cos(rad25)])
    c0 = np.array([0.0, 0.0])
    c1 = 10.0 * u
    c2 = c1 + 6.0 * v
    c3 = 6.0 * v + 0.12 * u  # slightly shifted along u so perp from c3 misses c0 by 0.12 m

    # Directly seed corners so we test closing behavior deterministically
    for c in (c0, c1, c2, c3):
        win._poly_xy(c)

    # Snapshot _snap_cache before resolving to verify it is NOT mutated by active polygon segments
    cached_segs_before, _ = win._snap_geometry()
    cached_len_before = len(cached_segs_before)

    # Drag cursor back near c0 (within 0.14 m of c0, and also within 3 deg of perpendicular from c3)
    near_c0 = c0 + np.array([0.08, -0.06])
    out, snap = win._cad_xy(
        near_c0,
        base=np.array([c3[0], c3[1], 0.0]),
        screen=(near_c0[0] * px_scale, near_c0[1] * px_scale),
    )
    res = win._infer_result
    assert res is not None
    assert res.kind == "end", f"Expected green Endpoint on pts[0], got {res.kind!r} ({res.label!r})"
    assert np.allclose(out, c0, atol=1e-6)
    assert snap is not None

    # Moving just slightly away from base_xy (c3) must NOT trap/glue the cursor back onto c3
    away_from_c3 = c3 + np.array([0.10, 0.10])
    out_away, _ = win._cad_xy(
        away_from_c3,
        base=np.array([c3[0], c3[1], 0.0]),
        screen=(away_from_c3[0] * px_scale, away_from_c3[1] * px_scale),
    )
    assert float(np.linalg.norm(out_away - c3)) > 0.05

    # Cached snap geometry must stay untouched
    cached_segs_after, _ = win._snap_geometry()
    assert len(cached_segs_after) == cached_len_before


# ---------------------------------------------------------------------------
# 3. Rotated building (~25 deg) tracing on GeoTIFF + GeoTIFF snap exclusion
# ---------------------------------------------------------------------------
def test_rotated_building_90deg_alignment_and_geotiff_snap_exclusion(win, tmp_path):
    photo = _place_geotiff(win, tmp_path)
    # Also add a saved map-photo ground plate to verify both GeoTIFF and map-photo plates are excluded
    mp_img = np.full((16, 16, 3), 130, dtype=np.uint8)
    mp = MapPhoto(mp_img, (-30.0, -30.0, 30.0, 30.0), "satellite", 0.0)
    apply_map_photo(win.project, {}, "Map plate", plate=(mp, win.project.ground_z() + 0.004))
    win._after_model_change()

    # 3a. Flat ground photos / map plates MUST NOT pollute snap geometry or 3D pinpoint extraction
    segs, centers = win._snap_geometry()
    assert len(segs) == 0
    assert len(centers) == 0

    n_segs, n_centers = win._infer_neighbor_geometry()
    assert len(n_segs) == 0
    assert len(n_centers) == 0

    snap3d = extract_scene_snap_3d(win.project)
    assert len(snap3d.endpoints) == 0
    assert len(snap3d.edges_a) == 0
    assert len(snap3d.centers) == 0

    # Real 3D imported model (non-flat) MUST still snap cleanly
    verts = np.array(
        [
            [40.0, 40.0, 0.0],
            [44.0, 40.0, 0.0],
            [44.0, 44.0, 0.0],
            [40.0, 44.0, 0.0],
            [40.0, 40.0, 3.0],
            [44.0, 40.0, 3.0],
            [44.0, 44.0, 3.0],
            [40.0, 44.0, 3.0],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=int,
    )
    real_3d = ModelObject(
        id=win.project._next_model_id(),
        name="Real3D",
        parts=[MeshPart(name="box", vertices=verts, faces=faces)],
        matrix=np.eye(4),
        source="real_box.obj",
    )
    win.project.models.append(real_3d)
    win._after_model_change()

    segs_with_3d, centers_with_3d = win._snap_geometry()
    assert len(segs_with_3d) == 4  # only the 3D box, NOT the GeoTIFF or map plate
    assert len(centers_with_3d) == 1
    snap3d_with_3d = extract_scene_snap_3d(win.project)
    assert len(snap3d_with_3d.endpoints) >= 8

    # Remove the 3D model for clean 0-building GeoTIFF tracing test
    win.project.models.remove(real_3d)
    win._after_model_change()
    assert photo in win.project.models

    # 3b. Trace a rotated building at 25 deg on the GeoTIFF
    px_scale = 30.0  # 30 px = 1 m -> pick tolerance ~0.33 m
    win._in_plan = lambda x, y: False
    win._ground_point = lambda x, y: np.array([x / px_scale, y / px_scale, 0.0], dtype=float)
    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    rad25 = math.radians(25.0)
    u = np.array([math.cos(rad25), math.sin(rad25)])
    v = np.array([-math.sin(rad25), math.cos(rad25)])
    c0 = np.array([0.0, 0.0])
    c1 = 10.0 * u
    c2_exact = c1 + 6.0 * v
    c3_exact = 6.0 * v

    # Click corner 0 and corner 1 (edge 1 at 25 deg)
    assert win._poly_click(c0[0] * px_scale, c0[1] * px_scale) is True
    assert win._poly_click(c1[0] * px_scale, c1[1] * px_scale) is True

    # Edge 2: aim ~1.3 deg off exact 115 deg -> must snap exact 90.00 deg perpendicular to edge 1
    rad116_3 = math.radians(116.3)
    raw_c2 = c1 + 6.0 * np.array([math.cos(rad116_3), math.sin(rad116_3)])
    assert win._poly_click(raw_c2[0] * px_scale, raw_c2[1] * px_scale) is True
    p0, p1, p2 = [np.asarray(p, float) for p in win._draw_pts]
    e1 = p1 - p0
    e2 = p2 - p1
    angle_12 = math.degrees(math.acos(np.clip(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)), -1.0, 1.0)))
    assert angle_12 == pytest.approx(90.0, abs=1e-4)

    # Edge 3: aim slightly off exact closing corner (p0 + e2) along -u and v.
    # Must snap exact 90.00 deg perpendicular to edge 2 AND align with pts[0] so corner 3 lands on exact (p0 + e2)!
    expected_c3 = p0 + e2
    raw_c3 = expected_c3 + 0.08 * u + 0.10 * v
    assert win._poly_click(raw_c3[0] * px_scale, raw_c3[1] * px_scale) is True
    p3 = np.asarray(win._draw_pts[-1], float)
    assert np.allclose(p3, expected_c3, atol=1e-6), f"Expected exact corner p0+e2={expected_c3}, got {p3}"

    e3 = p3 - p2
    angle_23 = math.degrees(math.acos(np.clip(np.dot(e2, e3) / (np.linalg.norm(e2) * np.linalg.norm(e3)), -1.0, 1.0)))
    assert angle_23 == pytest.approx(90.0, abs=1e-4)

    # Edge 4: close back near c0 -> green Endpoint snaps to c0 and closes at exact 90.00 deg!
    near_c0 = c0 + 0.07 * u - 0.05 * v
    win._cad_mouse_move(near_c0[0] * px_scale, near_c0[1] * px_scale)
    assert win._infer_result is not None and win._infer_result.kind == "end"
    assert np.allclose(win._infer_result.point, c0, atol=1e-6)

    e4 = c0 - p3
    angle_34 = math.degrees(math.acos(np.clip(np.dot(e3, e4) / (np.linalg.norm(e3) * np.linalg.norm(e4)), -1.0, 1.0)))
    angle_41 = math.degrees(math.acos(np.clip(np.dot(e4, e1) / (np.linalg.norm(e4) * np.linalg.norm(e1)), -1.0, 1.0)))
    assert angle_34 == pytest.approx(90.0, abs=1e-4)
    assert angle_41 == pytest.approx(90.0, abs=1e-4)

    assert win._poly_click(near_c0[0] * px_scale, near_c0[1] * px_scale) is True
    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area == pytest.approx(60.0, abs=0.2)


# ---------------------------------------------------------------------------
# 4. Zero conflicting overlay: PinpointDotOverlay hidden when ground inference active
# ---------------------------------------------------------------------------
def test_no_conflicting_pinpoint_overlay_during_ground_inference_in_poly_mode(win, tmp_path):
    photo = _place_geotiff(win, tmp_path)
    photo_z = float(photo.bounds()[1][2])
    # Place a nearby 3D building so 3D faces exist in the scene too
    win.project.add_building(box(-12.0, -6.0, -4.0, 6.0), 6.0, base_z=0.0)
    win._after_model_change()

    _aim_oblique_zoomed(win, target_xy=(2.0, 2.0), target_z=photo_z)
    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    # Click two corners at 25 deg on the GeoTIFF
    rad25 = math.radians(25.0)
    u = np.array([math.cos(rad25), math.sin(rad25)])
    v = np.array([-math.sin(rad25), math.cos(rad25)])
    p0 = np.array([0.0, 0.0, photo_z])
    p1 = np.array([4.0 * u[0], 4.0 * u[1], photo_z])
    p2_perp = np.array([p1[0] + 3.0 * v[0], p1[1] + 3.0 * v[1], photo_z])

    assert win._poly_click(*[int(round(c)) for c in _to_disp(win, p0)]) is True
    assert win._poly_click(*[int(round(c)) for c in _to_disp(win, p1)]) is True

    # Move along perpendicular direction -> "Perpendicular to edge" inference activates
    mx, my = _to_disp(win, p2_perp)
    win._on_mouse_move(_Mouse(mx, my), "MouseMoveEvent")

    assert win._infer_result is not None
    assert win._infer_result.kind == "perpendicular"
    # PinpointDotOverlay MUST be hidden / cleared so no "On Face" pill covers "Perpendicular to edge"
    assert win._pp_last is None
    if win._pp_overlay is not None:
        assert win._pp_overlay.isHidden() is True
        assert win._pp_overlay.isVisible() is False

    # Also verify no bogus "On Face" pill appears in poly mode even if ground inference is cleared
    win._infer_result = None
    win._snap_hit = None
    win._axis_hit = None
    bld_pt = _to_disp(win, (-8.0, 0.0, 6.0))
    res = win._pp_hover(bld_pt[0], bld_pt[1])
    assert res is None or res.kind != "on_face"
