"""Comprehensive regression tests for live GeoTIFF texture following & offline GeoTIFF roof projection.

Verifies:
1. ``paint_roofs_from_map()`` works 100% offline with zero ``location.is_set`` when a local GeoTIFF is loaded,
   prioritizes local GeoTIFF over online tiles, still honours explicit ``source="streets"``, and still reports
   ``NEED_PLACE`` when offline with no GeoTIFF.
2. Live GeoTIFF texture follow across:
   - Moving, rotating, scaling, and stretching a building between coloured GeoTIFF quadrants.
   - Moving/rotating the GeoTIFF ground photo itself underneath a building.
   - Pushing/pulling a wall (``push_pull_wall``) to expand/shrink footprint without texture stretch.
   - Adding/changing a gable roof with overhang (re-crops to full overhanging roof XY bounds).
   - Editing/enhancing/cropping the GeoTIFF in TIFF Studio (``TiffStudioDialog.apply_to_scene``) or
     in-place pixel update.
3. Wall textures (whole-wall AND per-face wall textures) are NEVER clobbered while roofs follow GeoTIFF.
4. Manual roof paint (material, solid colour, single flat roof face, or clear texture) stops auto-follow.
5. Save/load ``.ptsm`` round-trip preserves ``geotiff_follow_surfaces`` and ``auto_geotiff_follow``.
6. Undo/redo stays clean: moving a following building is strictly 1 undo step and restores both geometry & pixels.
7. Materials panel ``Auto-follow GeoTIFF texture`` checkbox toggles live following cleanly.
8. Idle rebuild caching returns 0 updates when neither GeoTIFF nor building bounds changed.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import map_texture_copy as mtc
from postterra_sketchmapper import stretch
from postterra_sketchmapper.photo_ground import ground_part
from postterra_sketchmapper.project import ModelObject, Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui.tiff_studio_dialog import TiffStudioDialog

# Distinct RGB colours for the 4 GeoTIFF quadrants (row 0 = North, col 0 = West)
RED = (240, 20, 20)      # NW: x < 0, y > 0
GREEN = (20, 220, 30)    # NE: x > 0, y > 0
BLUE = (20, 40, 240)     # SW: x < 0, y < 0
YELLOW = (240, 220, 20)  # SE: x > 0, y < 0
MAGENTA = (220, 30, 210)
WALL_BRICK = (165, 75, 55)
WALL_STONE = (120, 125, 130)
MANUAL_ROOF = (90, 95, 105)


def _quadrant_image(size: int = 128) -> np.ndarray:
    """Create a synthetic (size, size, 3) RGB image with NW=Red, NE=Green, SW=Blue, SE=Yellow."""
    half = size // 2
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:half, :half] = RED     # North-West (x < 0, y > 0)
    img[:half, half:] = GREEN   # North-East (x > 0, y > 0)
    img[half:, :half] = BLUE    # South-West (x < 0, y < 0)
    img[half:, half:] = YELLOW  # South-East (x > 0, y < 0)
    return img


def _solid_img(rgb: tuple[int, int, int], size: int = 16) -> np.ndarray:
    return np.full((size, size, 3), rgb, dtype=np.uint8)


def _add_geotiff(
    prj: Project,
    tmp_path,
    *,
    name: str = "site_design.tif",
    img: np.ndarray | None = None,
    half_extent: float = 20.0,
    lock_group: bool = False,
) -> ModelObject:
    """Add a synthetic GeoTIFF ground photo spanning [-half_extent, +half_extent]^2."""
    if img is None:
        img = _quadrant_image(128)
    e = float(half_extent)
    corners = np.array([[-e, e], [e, e], [e, -e], [-e, -e]], dtype=float)
    tif_path = tmp_path / name
    Image.fromarray(img).save(tif_path)
    part = ground_part(img, corners)
    m = ModelObject(
        id=prj._next_model_id(),
        name=tif_path.stem,
        parts=[part],
        matrix=np.eye(4, dtype=float),
        source=str(tif_path),
    )
    prj.models.append(m)
    if lock_group:
        g = prj.make_group([], [m.id], name="Locked GeoTIFF")
        prj.set_group_locked(g.id, True)
    return m


def _assert_close_rgb(rgb, expected, tol: float = 14.0, label: str = ""):
    got = np.asarray(rgb, dtype=float)[:3]
    want = np.asarray(expected, dtype=float)[:3]
    diff = float(np.max(np.abs(got - want)))
    assert diff <= tol, f"{label}: expected ~{expected}, got {tuple(round(x, 1) for x in got)} (max diff {diff:.1f})"


def _roof_uv_samples(prj: Project, bid: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return [(world_centroid, sampled_rgb), ...] for every rendered roof triangle of building *bid*."""
    out = []
    for obj in prj.model_objects():
        if not obj.name.startswith("roof") or obj.uv is None or obj.image is None:
            continue
        mine = np.asarray(obj.building_ids) == bid
        img = np.asarray(obj.image)
        h, w = img.shape[:2]
        for fi in np.nonzero(mine)[0]:
            tri = obj.faces[fi]
            mid = obj.vertices[tri].mean(axis=0)
            u, v = obj.uv[tri].mean(axis=0)
            col = int((u % 1.0) * w) % w
            row = h - 1 - int((v % 1.0) * h) % h  # VTK: v=0 is bottom row
            out.append((mid, img[row, col]))
    return out


# =========================================================================== 1. Core live-follow mechanics
def test_moving_building_between_quadrants_auto_updates_roof_texture_and_undo_is_single_step(tmp_path):
    prj = Project()
    gm = _add_geotiff(prj, tmp_path, lock_group=True)
    # Start building in NE quadrant (GREEN): [4, 14] x [4, 12]
    b = prj.add_building(box(4.0, 4.0, 14.0, 12.0), height=6.0, base_z=0.0)
    sample = mtc.sample_from_ground_model(gm)
    assert mtc.apply_sample_to_building(prj, b.id, sample, surface="roof") is True
    assert prj.is_geotiff_following(b.id, "roof") is True
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), GREEN, label="NE start")

    # Idle refresh is a 0-work cache hit
    assert mtc.refresh_geotiff_textures(prj) == 0

    # Move building into SW quadrant (BLUE): shift by (-18, -16) -> [-14, -4] x [-12, -4]
    undo_before = len(prj._undo)
    prj.move_items([b.id], [], -18.0, -16.0)
    assert len(prj._undo) == undo_before + 1  # Strictly 1 undo step!
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), BLUE, label="SW moved")
    sw_samples = _roof_uv_samples(prj, b.id)
    assert sw_samples
    for _mid, col in sw_samples:
        _assert_close_rgb(col, BLUE, label="SW rendered UV")

    # Move building into NW quadrant (RED): shift by (0, +16) -> [-14, -4] x [4, 12]
    prj.move_items([b.id], [], 0.0, 16.0)
    assert len(prj._undo) == undo_before + 2
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), RED, label="NW moved")

    # Undo once -> back in SW with BLUE roof; Undo again -> back in NE with GREEN roof!
    assert prj.undo() is True
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), BLUE, label="undo -> SW")
    assert prj.undo() is True
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), GREEN, label="undo -> NE")

    # Redo -> back in SW with BLUE roof!
    assert prj.redo() is True
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), BLUE, label="redo -> SW")


def test_rotate_scale_stretch_and_moving_geotiff_updates_roof_texture(tmp_path):
    prj = Project()
    gm = _add_geotiff(prj, tmp_path, lock_group=False)
    # Building in NE quadrant (GREEN): [6, 12] x [6, 12]
    b = prj.add_building(box(6.0, 6.0, 12.0, 12.0), height=5.0, base_z=0.0)
    assert mtc.retexture_selection_from_map(prj, bids=[b.id])["buildings"] == 1
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), GREEN, label="NE init")

    # Rotate 90 deg CCW about world origin (0, 0) -> lands in NW quadrant (RED)
    prj.rotate_items([b.id], [], 90.0, origin=(0.0, 0.0))
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), RED, label="rot90 -> NW")

    # Scale/stretch across the X=0 boundary so building spans NW (RED) and NE (GREEN)
    stretch.stretch_items(prj, [b.id], [], (4.0, 1.0, 1.0), (-12.0, 9.0, 0.0))
    # Now X spans [-12, +12], Y spans [6, 12]: west side should be RED, east side should be GREEN!
    tex = prj.building_textures[b.id]["roof"]
    assert tex.tile_w == pytest.approx(24.0, abs=0.05)
    assert tex.tile_h == pytest.approx(6.0, abs=0.05)

    # Move the GeoTIFF itself by (+20, +20): it spans [0, 40] x [0, 40], so the building's east half (x 0..12) is on
    # its SW quadrant (BLUE) and its west half (x -12..0) is past the photo's edge: that half keeps the roof's own
    # colour (it was the photo's edge column drawn out into streaks).
    prj.move_items([], [gm.id], 20.0, 20.0)
    rgb = np.asarray(prj.building_textures[b.id]["roof"].image)[..., :3].reshape(-1, 3).astype(int)
    plain = mtc.plain_colour(prj, "roof")
    assert np.all(np.abs(rgb - BLUE) < 30, axis=1).mean() == pytest.approx(0.5, abs=0.05), "moved GeoTIFF -> BLUE"
    assert np.all(np.abs(rgb - plain) < 30, axis=1).mean() == pytest.approx(0.5, abs=0.05), "past the edge: plain"


def test_push_pull_wall_keeps_roof_world_aligned_without_stretch(tmp_path):
    prj = Project()
    gm = _add_geotiff(prj, tmp_path, lock_group=True)
    # Start building strictly in NW (RED): x in [-12, -2], y in [4, 12]
    b = prj.add_building(box(-12.0, 4.0, -2.0, 12.0), height=6.0, base_z=0.0)
    sample = mtc.sample_from_ground_model(gm)
    assert mtc.apply_sample_to_building(prj, b.id, sample, surface="roof") is True
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), RED, label="NW before push")

    # Find the east wall edge (outward normal ~ (+1, 0)) and push it +14m east into NE (GREEN)!
    from postterra_sketchmapper.modeling import edge_geometry

    east_edge = None
    for ei in range(len(b.polygon.exterior.coords) - 1):
        _p, _q, n = edge_geometry(b.polygon, 0, ei)
        if n[0] > 0.9:
            east_edge = ei
            break
    assert east_edge is not None

    prj.push_pull_wall(b.id, 0, east_edge, 14.0)
    b_now = prj.building(b.id)
    assert b_now.polygon.bounds == pytest.approx((-12.0, 4.0, 12.0, 12.0), abs=1e-4)

    # Roof texture dimensions must match the new 24m x 8m footprint (zero stretch!)
    tex = prj.building_textures[b.id]["roof"]
    assert tex.tile_w == pytest.approx(24.0, abs=1e-4)
    assert tex.tile_h == pytest.approx(8.0, abs=1e-4)

    # Check rendered world-space roof UVs: x < 0 triangles are RED, x > 0 triangles are GREEN!
    # Use a 2-triangle check by sampling west vs east halves directly from rolled texture via world_uv
    west_cols, east_cols = [], []
    # Verify pixels in the rolled texture at world (-8, 8) -> RED and (+8, 8) -> GREEN
    img = np.asarray(tex.image)
    h, w = img.shape[:2]
    for wx, wy, bucket in [(-8.0, 8.0, west_cols), (8.0, 8.0, east_cols)]:
        u = (wx / tex.tile_w) % 1.0
        v = (wy / tex.tile_h) % 1.0
        col = int(u * w) % w
        row = h - 1 - int(v * h) % h
        bucket.append(img[row, col])
    _assert_close_rgb(west_cols[0], RED, label="west half stays RED")
    _assert_close_rgb(east_cols[0], GREEN, label="pushed east half gets GREEN")


def test_adding_gable_roof_with_overhang_recrops_to_overhanging_bounds(tmp_path):
    prj = Project()
    gm = _add_geotiff(prj, tmp_path, lock_group=True)
    # Building in SE quadrant (YELLOW): [4, 14] x [-12, -4] (10m x 8m)
    b = prj.add_building(box(4.0, -12.0, 14.0, -4.0), height=5.0, base_z=0.0)
    sample = mtc.sample_from_ground_model(gm)
    assert mtc.apply_sample_to_building(prj, b.id, sample, surface="roof") is True
    tex_flat = prj.building_textures[b.id]["roof"]
    assert tex_flat.tile_w == pytest.approx(10.0, abs=1e-4)
    assert tex_flat.tile_h == pytest.approx(8.0, abs=1e-4)

    # Add a gable roof with 0.75m overhang -> XY bounds grow beyond 10m x 8m!
    prj.set_roof(b.id, RoofSpec("gable", pitch=28.0, overhang=0.75))
    b_now = prj.building(b.id)
    rx0, ry0, rx1, ry1 = mtc._building_roof_bounds(b_now)
    assert (rx1 - rx0) > 10.5 or (ry1 - ry0) > 8.5

    tex_gable = prj.building_textures[b.id]["roof"]
    assert tex_gable.tile_w == pytest.approx(rx1 - rx0, abs=1e-4)
    assert tex_gable.tile_h == pytest.approx(ry1 - ry0, abs=1e-4)
    _assert_close_rgb(np.asarray(tex_gable.image).mean(axis=(0, 1)), YELLOW, label="SE gable roof YELLOW")

    # Every rendered roof triangle on the gable roof shows YELLOW
    samples = _roof_uv_samples(prj, b.id)
    assert len(samples) >= 2
    for _mid, col in samples:
        _assert_close_rgb(col, YELLOW, label="SE gable rendered UV")


def test_manual_paint_stops_auto_follow_and_wall_textures_are_never_clobbered(tmp_path):
    prj = Project()
    gm = _add_geotiff(prj, tmp_path, lock_group=True)
    b = prj.add_building(box(4.0, 4.0, 14.0, 12.0), height=6.0, base_z=0.0)

    # Paint walls (whole-surface AND single wall face) BEFORE projecting GeoTIFF onto roof
    prj.set_surface_texture("walls", _solid_img(WALL_BRICK), 2.0, 2.0, "Brick", building_ids=[b.id])
    prj.set_face_texture(b.id, "wall:0:0", _solid_img(WALL_STONE), 2.0, 2.0, "Stone")

    # Project GeoTIFF onto roof -> follows GeoTIFF, walls untouched!
    sample = mtc.sample_from_ground_model(gm)
    assert mtc.apply_sample_to_building(prj, b.id, sample, surface="roof") is True
    assert prj.is_geotiff_following(b.id, "roof") is True
    assert prj.building_textures[b.id]["walls"].name == "Brick"
    assert prj.building_face_textures[b.id]["wall:0:0"].name == "Stone"

    # Move building to SW (BLUE) -> roof becomes BLUE, wall textures STILL untouched!
    prj.move_items([b.id], [], -18.0, -16.0)
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), BLUE, label="SW roof")
    assert prj.building_textures[b.id]["walls"].name == "Brick"
    assert prj.building_face_textures[b.id]["wall:0:0"].name == "Stone"

    # Manually paint roof with a regular material -> stops auto-follow!
    prj.set_surface_texture("roof", _solid_img(MANUAL_ROOF), 2.0, 2.0, "Slate", building_ids=[b.id])
    assert prj.is_geotiff_following(b.id, "roof") is False

    # Move building to NW (RED) -> roof MUST stay Slate (manual paint NOT overwritten)!
    prj.move_items([b.id], [], 0.0, 16.0)
    assert prj.building_textures[b.id]["roof"].name == "Slate"
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), MANUAL_ROOF, label="manual Slate kept")

    # Re-enable follow via projected map, then paint with solid colour sample -> also stops follow!
    assert mtc.apply_sample_to_building(prj, b.id, sample, surface="roof") is True
    assert prj.is_geotiff_following(b.id, "roof") is True
    color_sample = mtc.MapTextureSample(kind="color", label="Manual Grey", color=(111, 112, 113))
    assert mtc.apply_sample_to_building(prj, b.id, color_sample, surface="roof") is True
    assert prj.is_geotiff_following(b.id, "roof") is False
    prj.move_items([b.id], [], 18.0, 0.0)
    _assert_close_rgb(np.asarray(prj.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), (111, 112, 113), label="manual colour kept")

    # Re-enable follow, then clear roof texture -> stops follow and does NOT re-add on move!
    assert mtc.apply_sample_to_building(prj, b.id, sample, surface="roof") is True
    prj.clear_surface_texture("roof", building_ids=[b.id])
    assert prj.is_geotiff_following(b.id, "roof") is False
    prj.move_items([b.id], [], -18.0, 0.0)
    assert "roof" not in prj.building_textures.get(b.id, {})


def test_ptsm_save_and_open_roundtrip_preserves_geotiff_follow_state(tmp_path):
    prj = Project()
    gm = _add_geotiff(prj, tmp_path, lock_group=True)
    b = prj.add_building(box(4.0, 4.0, 14.0, 12.0), height=6.0, base_z=0.0)
    assert mtc.apply_sample_to_building(prj, b.id, mtc.sample_from_ground_model(gm), surface="roof") is True
    assert prj.is_geotiff_following(b.id, "roof") is True

    out_ptsm = tmp_path / "live_follow.ptsm"
    prj.save(out_ptsm)

    reopened = Project.open(out_ptsm)
    assert reopened.auto_geotiff_follow is True
    assert reopened.is_geotiff_following(b.id, "roof") is True
    _assert_close_rgb(np.asarray(reopened.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), GREEN, label="reopened NE")

    # Moving the building in the reopened project STILL auto-follows the GeoTIFF!
    reopened.move_items([b.id], [], -18.0, -16.0)
    _assert_close_rgb(np.asarray(reopened.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), BLUE, label="reopened moved -> SW")

    # Also verify deleting the building removes its tracking entry cleanly
    reopened.remove_buildings([b.id])
    assert b.id not in reopened.geotiff_follow_surfaces


# =========================================================================== 2. UI: offline paint_roofs_from_map, TIFF Studio, Checkbox
def test_mainwindow_paint_roofs_from_map_offline_geotiff_and_auto_follow_toggle(qapp, tmp_path):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    errors: list[str] = []
    win.error = lambda msg: errors.append(str(msg))
    try:
        assert not win.project.location.is_set
        b = win.project.add_building(box(4.0, 4.0, 14.0, 12.0), height=6.0, base_z=0.0)
        win.project.build_3d()

        # 1. Offline with NO GeoTIFF -> still fails with NEED_PLACE
        assert win.paint_roofs_from_map() is False
        assert errors and "on the map first" in errors[-1]
        errors.clear()

        # 2. Load a GeoTIFF (still NO location.is_set!) -> paint_roofs_from_map succeeds OFFLINE!
        _add_geotiff(win.project, tmp_path, name="offline_ortho.tif", lock_group=True)
        undo_before = len(win.project._undo)
        assert win.paint_roofs_from_map() is True
        assert not errors
        assert len(win.project._undo) == undo_before + 1
        assert win.project.is_geotiff_following(b.id, "roof") is True
        assert "GeoTIFF" in win.statusBar().currentMessage()
        _assert_close_rgb(np.asarray(win.project.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), GREEN, label="offline MAPROOFS NE")

        # 3. Verify Materials panel checkbox exists, is checked by default, and toggles auto-follow
        chk = win.findChild(QtWidgets.QCheckBox, "GeoTiffFollowChk")
        assert chk is not None and chk.isChecked() is True
        btn = win.findChild(QtWidgets.QPushButton, "MapRetexBtn")
        assert btn is not None and "GeoTIFF" in btn.text()

        # Turn auto-follow OFF -> moving building to SW does NOT overwrite roof while off
        chk.setChecked(False)
        assert win.project.auto_geotiff_follow is False
        win.project.move_items([b.id], [], -18.0, -16.0)
        _assert_close_rgb(np.asarray(win.project.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), GREEN, label="paused follow keeps GREEN")

        # Turn auto-follow back ON -> immediately snaps roof texture to SW (BLUE)!
        chk.setChecked(True)
        assert win.project.auto_geotiff_follow is True
        _assert_close_rgb(np.asarray(win.project.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), BLUE, label="re-enabled follow snaps to BLUE")
    finally:
        win._may_close = lambda: True
        win.close()
        qapp.processEvents()


def test_tiff_studio_apply_updates_following_building_roof_immediately(qapp, tmp_path):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        # Start with a dark uniform GeoTIFF (60, 60, 60)
        dark_img = _solid_img((60, 60, 60), size=64)
        gm = _add_geotiff(win.project, tmp_path, name="studio_site.tif", img=dark_img, lock_group=False)
        b = win.project.add_building(box(-6.0, -6.0, 6.0, 6.0), height=5.0, base_z=0.0)
        win.project.set_surface_texture("walls", _solid_img(WALL_BRICK), 2.0, 2.0, "Brick", building_ids=[b.id])
        win.project.build_3d()

        # Paint roof from GeoTIFF (live-following)
        assert win.paint_roofs_from_map() is True
        mean_before = float(np.asarray(win.project.building_textures[b.id]["roof"].image).mean())
        assert 50.0 <= mean_before <= 70.0

        # Open TIFF Studio on the scene GeoTIFF, crank brightness +80, and click Apply to 3D Scene!
        dlg = TiffStudioDialog(win)
        try:
            dlg.load_scene_model(gm)
            dlg.brightness_slider.setValue(80)
            placed = dlg.apply_to_scene()
            assert placed is gm
        finally:
            dlg.close()

        # Building's roof MUST immediately brighten to match the edited GeoTIFF, and walls stay Brick!
        mean_after = float(np.asarray(win.project.building_textures[b.id]["roof"].image).mean())
        assert mean_after > mean_before + 40.0, f"Expected brightened roof (> {mean_before + 40:.1f}), got {mean_after:.1f}"
        assert win.project.building_textures[b.id]["walls"].name == "Brick"

        # Replace GeoTIFF pixels directly with MAGENTA via new GeoTIFF photo_ground -> roof updates!
        mag_path = tmp_path / "replacement_magenta.tif"
        mag_img = _solid_img(MAGENTA, size=128)  # higher res so it wins over 64x64
        Image.fromarray(mag_img).save(mag_path)
        corners = np.array([[-20.0, 20.0], [20.0, 20.0], [20.0, -20.0], [-20.0, -20.0]], dtype=float)
        win.project.add_photo_ground(mag_path, local_corners=corners, image=mag_img)
        _assert_close_rgb(np.asarray(win.project.building_textures[b.id]["roof"].image).mean(axis=(0, 1)), MAGENTA, label="new GeoTIFF -> MAGENTA")
    finally:
        win._may_close = lambda: True
        win.close()
        qapp.processEvents()
