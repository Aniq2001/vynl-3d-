"""Unit and offscreen Qt tests for the Location-Locked TIFF / GeoTIFF Photo Studio."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper import photo_ground
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.tiff_studio import (
    EditRecipe,
    GeoRef,
    apply_recipe,
    crop_model_world_corners,
    load_tiff_document,
    normalize_rotation_deg,
    oriented_crop_corners,
    save_geotiff,
    transform_georef,
)


def _synthetic_aerial(w: int = 200, h: int = 160) -> np.ndarray:
    """Deterministic synthetic aerial RGB image with roof, dark road, and noisy shadow patch."""
    rng = np.random.default_rng(42)
    img = np.full((h, w, 3), (82, 108, 74), dtype=np.uint8)
    # Bright roof rectangle
    r_y0, r_y1 = int(h * 0.22), int(h * 0.48)
    r_x0, r_x1 = int(w * 0.24), int(w * 0.56)
    img[r_y0:r_y1, r_x0:r_x1] = (232, 224, 212)
    # Dark asphalt road strip
    rd_y0, rd_y1 = int(h * 0.52), int(h * 0.66)
    img[rd_y0:rd_y1, int(w * 0.05) : int(w * 0.95)] = (34, 38, 44)
    # Noisy shadow area
    sh_y0, sh_y1 = int(h * 0.68), int(h * 0.94)
    sh_x0, sh_x1 = int(w * 0.55), int(w * 0.90)
    noise = rng.normal(0.0, 14.0, size=(sh_y1 - sh_y0, sh_x1 - sh_x0, 3))
    shadow = np.clip(np.array([52.0, 58.0, 64.0]) + noise, 0.0, 255.0).astype(np.uint8)
    img[sh_y0:sh_y1, sh_x0:sh_x1] = shadow
    return img


def _expected_crop_corners(
    wf: tuple[float, float, float, float, float, float],
    crop_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Exact outer real-world corners (UL, UR, LR, LL) of pixel crop_box=(x0, y0, x1, y1)."""
    a, d, b, e, c, f = (float(v) for v in wf)
    x0, y0, x1, y1 = crop_box
    cols = np.array([x0 - 0.5, x1 - 0.5, x1 - 0.5, x0 - 0.5], dtype=float)
    rows = np.array([y0 - 0.5, y0 - 0.5, y1 - 0.5, y1 - 0.5], dtype=float)
    return np.column_stack([a * cols + b * rows + c, d * cols + e * rows + f])


def test_geotiff_crop_upscale_enhance_location_locked_roundtrip(tmp_path: Path):
    w, h = 200, 160
    px = 0.25
    origin_x, origin_y = 500000.0, 160000.0
    # Pixel-is-area outer UL at (origin_x, origin_y) -> pixel (0, 0) centre is shifted by (+px/2, -px/2).
    src_wf = (px, 0.0, 0.0, -px, origin_x + 0.5 * px, origin_y - 0.5 * px)
    src_geo = GeoRef(wf=src_wf, epsg=32649, orig_size=(w, h))
    src_img = _synthetic_aerial(w, h)

    src_path = tmp_path / "aerial_utm49n.tif"
    save_geotiff(src_path, src_img, src_geo)

    # Embedded GeoTIFF tags read back exact wf and EPSG:32649.
    read_wf, read_epsg = photo_ground.read_geotiff(src_path)
    assert read_epsg == 32649
    assert read_wf == pytest.approx(src_wf, abs=1e-9)

    rgba, geo = load_tiff_document(src_path)
    assert rgba.shape == (h, w, 4)
    assert rgba.dtype == np.uint8
    assert geo.epsg == 32649
    assert geo.has_location

    crop_box = (40, 30, 160, 110)  # 120 x 80 source pixels
    expected_corners = _expected_crop_corners(src_wf, crop_box)

    recipe = EditRecipe(
        crop_box=crop_box,
        cut_polygons=[("erase", [(60, 45), (90, 45), (90, 75), (60, 75)])],
        feather_px=2.0,
        auto_enhance=True,
        brightness=10.0,
        contrast=15.0,
        saturation=20.0,
        gamma=1.1,
        sharpness=80.0,
        denoise=30.0,
        upscale=2.0,
        location_locked=True,
    )
    edited_rgba, edited_geo = apply_recipe(rgba, recipe, geo)

    assert edited_rgba.shape == (160, 240, 4)
    assert edited_rgba.dtype == np.uint8
    assert edited_geo is not None
    assert edited_geo.epsg == 32649
    assert edited_geo.has_location

    # Source erase box [60..90, 45..75] -> cropped [20..50, 15..45] -> 2x [40..100, 30..90].
    assert int(edited_rgba[60, 70, 3]) == 0
    # Kept region far from cutout (source (140, 95) -> cropped (100, 65) -> 2x (200, 130)).
    assert int(edited_rgba[130, 200, 3]) == 255

    # Enhanced RGB in kept region differs noticeably from the raw upscaled crop.
    raw_crop = Image.fromarray(src_img[30:110, 40:160], mode="RGB").resize((240, 160), Image.LANCZOS)
    raw_arr = np.asarray(raw_crop, dtype=float)
    kept_diff = np.abs(edited_rgba[100:155, 130:230, :3].astype(float) - raw_arr[100:155, 130:230])
    assert float(kept_diff.mean()) > 2.0

    out_path = tmp_path / "edited_location_locked.tif"
    save_geotiff(out_path, edited_rgba, edited_geo)
    assert out_path.is_file()

    # Delete sidecars to prove embedded OGC GeoTIFF tags alone carry the exact location & CRS.
    tfw = out_path.with_suffix(".tfw")
    assert tfw.is_file()
    tfw.unlink()
    prj_sidecar = out_path.with_suffix(".prj")
    if prj_sidecar.is_file():
        prj_sidecar.unlink()

    reloaded_wf, reloaded_epsg = photo_ground.read_geotiff(out_path)
    assert reloaded_epsg == 32649
    assert reloaded_wf is not None
    assert np.allclose(photo_ground.world_corners(reloaded_wf, 240, 160), expected_corners, atol=1e-6)

    place = photo_ground.photo_place(out_path)
    assert place.epsg == 32649
    assert place.wf is not None
    assert place.how == "its GeoTIFF tags"
    assert np.allclose(photo_ground.world_corners(place.wf, 240, 160), expected_corners, atol=1e-6)


def test_rotated_geotiff_crop_and_upscale_location_lock(tmp_path: Path):
    w, h = 140, 100
    rot_wf = (0.20, 0.05, -0.05, -0.20, 500100.0, 160200.0)
    src_geo = GeoRef(wf=rot_wf, epsg=32649, orig_size=(w, h))
    src_path = tmp_path / "rotated_utm49n.tif"
    save_geotiff(src_path, _synthetic_aerial(w, h), src_geo)

    with Image.open(src_path) as im:
        assert 34264 in im.tag_v2, "Rotated GeoTIFF must write ModelTransformationTag (34264)"

    rgba, geo = load_tiff_document(src_path)
    assert geo.epsg == 32649
    assert geo.wf == pytest.approx(rot_wf, abs=1e-9)

    crop_box = (20, 10, 100, 70)  # 80 x 60 -> 1.5x = 120 x 90
    expected_corners = _expected_crop_corners(rot_wf, crop_box)

    edited_rgba, edited_geo = apply_recipe(
        rgba,
        EditRecipe(crop_box=crop_box, upscale=1.5, location_locked=True),
        geo,
    )
    assert edited_rgba.shape == (90, 120, 4)
    assert edited_geo is not None and edited_geo.epsg == 32649

    out_path = tmp_path / "rotated_cropped_upscaled.tif"
    save_geotiff(out_path, edited_rgba, edited_geo)
    for ext in (".tfw", ".prj"):
        side = out_path.with_suffix(ext)
        if side.is_file():
            side.unlink()

    with Image.open(out_path) as im:
        assert 34264 in im.tag_v2

    reloaded_wf, reloaded_epsg = photo_ground.read_geotiff(out_path)
    assert reloaded_epsg == 32649
    assert reloaded_wf is not None
    assert np.allclose(photo_ground.world_corners(reloaded_wf, 120, 90), expected_corners, atol=1e-5)


def test_keep_polygon_cutout_and_crop_model_world_corners(tmp_path: Path):
    # 1. "keep" polygon cutout leaves inside opaque and outside transparent.
    img = _synthetic_aerial(120, 80)
    keep_poly = [(30, 20), (90, 20), (90, 60), (30, 60)]
    edited_rgba, _ = apply_recipe(img, EditRecipe(cut_polygons=[("keep", keep_poly)]))
    assert edited_rgba.shape == (80, 120, 4)
    assert int(edited_rgba[40, 60, 3]) == 255
    assert int(edited_rgba[5, 5, 3]) == 0
    assert int(edited_rgba[75, 115, 3]) == 0

    # 2. crop_model_world_corners computes the exact sub-quad of a ground-photo ModelObject.
    photo_path = tmp_path / "ground_photo.png"
    Image.fromarray(_synthetic_aerial(200, 100), mode="RGB").save(photo_path)

    prj = Project()
    orig_corners = np.array(
        [[10.0, 40.0], [50.0, 40.0], [50.0, 20.0], [10.0, 20.0]],
        dtype=float,
    )
    m = prj.add_photo_ground(photo_path, corners=orig_corners)

    sub = crop_model_world_corners(m, (50, 25, 150, 75), 200, 100)
    expected_sub = np.array(
        [[20.0, 35.0], [40.0, 35.0], [40.0, 25.0], [20.0, 25.0]],
        dtype=float,
    )
    assert np.allclose(sub, expected_sub, atol=1e-6)

    # Also verify bilinear interpolation on a rotated ground-photo quad.
    rot_corners = np.array(
        [[0.0, 10.0], [20.0, 30.0], [30.0, 20.0], [10.0, 0.0]],
        dtype=float,
    )
    m_rot = prj.add_photo_ground(photo_path, corners=rot_corners)
    sub_rot = crop_model_world_corners(m_rot, (50, 25, 150, 75), 200, 100)
    ul, ur, lr, ll = rot_corners

    def _bilerp(u: float, v: float) -> np.ndarray:
        top = (1.0 - u) * ul + u * ur
        bot = (1.0 - u) * ll + u * lr
        return (1.0 - v) * top + v * bot

    expected_rot_sub = np.array(
        [_bilerp(0.25, 0.25), _bilerp(0.75, 0.25), _bilerp(0.75, 0.75), _bilerp(0.25, 0.75)],
        dtype=float,
    )
    assert np.allclose(sub_rot, expected_rot_sub, atol=1e-6)


def test_tiff_studio_dialog_apply_to_scene_and_wiring(tmp_path: Path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    w, h = 200, 160
    px = 0.25
    origin_x, origin_y = 500000.0, 160000.0
    src_wf = (px, 0.0, 0.0, -px, origin_x + 0.5 * px, origin_y - 0.5 * px)
    src_tif = tmp_path / "site_ortho.tif"
    save_geotiff(src_tif, _synthetic_aerial(w, h), GeoRef(wf=src_wf, epsg=32649, orig_size=(w, h)))

    win = MainWindow()
    win._may_close = lambda: True
    win.synchronous = True
    win.map_wanted = False
    dlg = None
    try:
        win.resize(1280, 800)
        win.show()
        app.processEvents()

        dlg = win.open_tiff_studio(path=str(src_tif))
        app.processEvents()
        assert dlg is not None
        assert dlg.lock_chk.isChecked() is True
        assert "32649" in dlg.lock_badge.text()

        # Set crop box and enable enhancement on the dialog.
        crop_box = (40, 30, 160, 110)
        expected_corners = _expected_crop_corners(src_wf, crop_box)
        if hasattr(dlg, "set_crop_box"):
            dlg.set_crop_box(crop_box)
        elif hasattr(dlg, "_on_crop_changed"):
            dlg._on_crop_changed(crop_box)
        elif hasattr(dlg, "canvas") and hasattr(dlg.canvas, "cropChanged"):
            dlg.canvas.cropChanged.emit(crop_box)
        else:
            dlg._crop_box = crop_box

        auto_chk = dlg.findChild(QtWidgets.QCheckBox, "TiffAutoEnhance")
        assert auto_chk is not None
        auto_chk.setChecked(True)
        dlg.render_preview()
        app.processEvents()

        recipe = dlg.current_recipe()
        assert recipe.crop_box == crop_box
        assert recipe.auto_enhance is True
        assert recipe.location_locked is True

        # Export full-res location-locked GeoTIFF and verify embedded EPSG:32649 + exact cropped corners.
        out_tif, out_geo = dlg.export_geotiff(tmp_path / "exported.tif")
        assert Path(out_tif).is_file()
        assert out_geo is not None and out_geo.epsg == 32649
        exp_wf, exp_epsg = photo_ground.read_geotiff(out_tif)
        assert exp_epsg == 32649
        assert exp_wf is not None
        assert np.allclose(photo_ground.world_corners(exp_wf, 120, 80), expected_corners, atol=1e-6)

        # Apply to 3D scene -> lands at exact location-locked spot AND locked in a locked group.
        placed = dlg.apply_to_scene()
        app.processEvents()
        assert placed is not None
        assert placed in win.project.models
        assert placed.id in win.project.locked_items()[1]

        lo, hi = placed.bounds()
        world_lo = lo[:2] + np.asarray(win.project.offset, float)[:2]
        world_hi = hi[:2] + np.asarray(win.project.offset, float)[:2]
        assert np.allclose(world_lo, expected_corners.min(axis=0), atol=1e-4)
        assert np.allclose(world_hi, expected_corners.max(axis=0), atol=1e-4)

        # Select the placed ground photo and verify Entity Info displays "EntityEditTiffBtn".
        win._select_model(placed.id)
        win.open_panel("entity")
        win._fill_entity()
        app.processEvents()
        entity_body = win.tray_page_body("entity") if hasattr(win, "tray_page_body") else win
        edit_btn = (
            entity_body.findChild(QtWidgets.QPushButton, "EntityEditTiffBtn")
            or win.findChild(QtWidgets.QPushButton, "EntityEditTiffBtn")
        )
        assert edit_btn is not None

        # Verify typed CAD command TIFFSTUDIO runs cleanly without error.
        dlg.close()
        app.processEvents()
        win._cmd_submit("TIFFSTUDIO")
        app.processEvents()
        cmd_dlg = getattr(win, "_tiff_studio_dlg", None)
        assert cmd_dlg is not None
    finally:
        for d in {dlg, getattr(win, "_tiff_studio_dlg", None)}:
            if d is not None:
                d.close()
        win._may_close = lambda: True
        win.close()
        app.processEvents()


def _expected_oriented_world_corners(
    wf: tuple[float, float, float, float, float, float],
    crop_box: tuple[int, int, int, int] | None,
    src_w: int,
    src_h: int,
    rotation_deg: float,
) -> np.ndarray:
    """Exact real-world outer corners (UL, UR, LR, LL) of an oriented crop or rotated full image."""
    a, d, b, e, c, f = (float(v) for v in wf)
    edge = oriented_crop_corners(crop_box, src_w, src_h, rotation_deg=rotation_deg)
    cols = edge[:, 0] - 0.5
    rows = edge[:, 1] - 0.5
    return np.column_stack([a * cols + b * rows + c, d * cols + e * rows + f])


def test_oriented_crop_rotation_and_scale_location_locked_roundtrip(tmp_path: Path):
    w, h = 240, 200
    px = 0.20
    origin_x, origin_y = 500000.0, 160000.0
    src_wf = (px, 0.0, 0.0, -px, origin_x + 0.5 * px, origin_y - 0.5 * px)
    src_geo = GeoRef(wf=src_wf, epsg=32649, orig_size=(w, h))

    # Paint a bright tilted stripe along +22.5 deg CW through the crop centre (120, 100)
    rgba = np.full((h, w, 4), (40, 60, 80, 255), dtype=np.uint8)
    cx, cy = 120.0, 100.0
    theta = 22.5
    rad = np.deg2rad(theta)
    ux, uy = np.cos(rad), np.sin(rad)
    vx, vy = -np.sin(rad), np.cos(rad)
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx + 0.5) - cx
    dy = (yy + 0.5) - cy
    du = dx * ux + dy * uy
    dv = dx * vx + dy * vy
    stripe = (np.abs(dv) <= 3.0) & (np.abs(du) <= 45.0)
    rgba[stripe] = (250, 240, 230, 255)

    # Also test an erase polygon near a rotated corner OUTSIDE the unrotated crop AABB!
    crop_box = (70, 60, 170, 140)  # 100 x 80 centered at (120, 100)
    # Source point at rotated crop local (du=+42, dv=-32) near top-right corner of rotated crop
    er_x = cx + 42.0 * ux - 32.0 * vx
    er_y = cy + 42.0 * uy - 32.0 * vy
    erase_poly = [
        (er_x - 8.0, er_y - 8.0),
        (er_x + 8.0, er_y - 8.0),
        (er_x + 8.0, er_y + 8.0),
        (er_x - 8.0, er_y + 8.0),
    ]

    recipe = EditRecipe(
        crop_box=crop_box,
        cut_polygons=[("erase", erase_poly)],
        rotation_deg=theta,
        scale_x=1.5,
        scale_y=1.25,
        upscale=1.0,
        location_locked=True,
    )
    out_rgba, out_geo = apply_recipe(rgba, recipe, src_geo)

    # 100 * 1.5 = 150, 80 * 1.25 = 100
    assert out_rgba.shape == (100, 150, 4)
    assert out_geo is not None and out_geo.epsg == 32649

    # The tilted stripe must now be perfectly horizontal along the vertical centre row (~50)
    centre_row = out_rgba[49:51, 30:120, 0].mean()
    off_row = out_rgba[20:24, 30:120, 0].mean()
    assert centre_row > 220.0
    assert off_row < 70.0

    # The erase polygon at local (du=+42, dv=-32) maps to out pixel:
    # out_x = (50 + 42) * 1.5 = 138, out_y = (40 - 32) * 1.25 = 10
    assert int(out_rgba[10, 138, 3]) == 0
    # Un-erased corner stays opaque
    assert int(out_rgba[85, 15, 3]) == 255

    # GeoTIFF roundtrip with sidecars deleted must preserve all 4 tilted world corners to < 1e-5
    expected_corners = _expected_oriented_world_corners(src_wf, crop_box, w, h, theta)
    out_path = tmp_path / "oriented_crop_22p5.tif"
    save_geotiff(out_path, out_rgba, out_geo)
    for ext in (".tfw", ".prj"):
        side = out_path.with_suffix(ext)
        if side.is_file():
            side.unlink()

    with Image.open(out_path) as im:
        assert 34264 in im.tag_v2, "Rotated oriented crop must write ModelTransformationTag (34264)"

    reloaded_wf, reloaded_epsg = photo_ground.read_geotiff(out_path)
    assert reloaded_epsg == 32649
    assert reloaded_wf is not None
    assert np.allclose(photo_ground.world_corners(reloaded_wf, 150, 100), expected_corners, atol=1e-5)


def test_full_image_rotation_and_scale_location_lock(tmp_path: Path):
    w, h = 120, 80
    px = 0.5
    src_wf = (px, 0.0, 0.0, -px, 400000.25, 200000.75)
    src_geo = GeoRef(wf=src_wf, epsg=32649, orig_size=(w, h))

    # Paint distinct colour marker near source top-left (col=10..20, row=5..15)
    rgba = np.full((h, w, 4), (70, 90, 110, 255), dtype=np.uint8)
    rgba[5:15, 10:20] = (255, 30, 30, 255)

    # 1. Exact +90° CW full-image rotation: (120 x 80) -> (80 x 120)
    out90, geo90 = apply_recipe(rgba, EditRecipe(rotation_deg=90.0, location_locked=True), src_geo)
    assert out90.shape == (120, 80, 4)
    # Source (col=15, row=10) rotated +90 CW lands at (out_col = h - 1 - 10 = 69, out_row = 15)
    assert int(out90[15, 69, 0]) > 240
    assert int(out90[15, 69, 1]) < 45
    assert int(out90[..., 3].min()) == 255
    expected90 = _expected_oriented_world_corners(src_wf, None, w, h, 90.0)
    assert geo90 is not None and geo90.wf is not None
    assert np.allclose(photo_ground.world_corners(geo90.wf, 80, 120), expected90, atol=1e-6)

    # 2. Arbitrary +37.5° CW full-image rotation + 1.5x scale -> expanded bounds + transparent corners + exact GeoTIFF
    angle = 37.5
    out_rot, geo_rot = apply_recipe(
        rgba,
        EditRecipe(rotation_deg=angle, scale_x=1.5, scale_y=1.5, location_locked=True),
        src_geo,
    )
    oh, ow = out_rot.shape[:2]
    assert ow > int(w * 1.5)
    assert oh > int(h * 1.5)
    # Padded outer corner must be transparent alpha=0
    assert int(out_rot[0, 0, 3]) == 0
    # Centre remains opaque
    assert int(out_rot[oh // 2, ow // 2, 3]) == 255

    out_path = tmp_path / "full_rot_37p5.tif"
    save_geotiff(out_path, out_rot, geo_rot)
    for ext in (".tfw", ".prj"):
        side = out_path.with_suffix(ext)
        if side.is_file():
            side.unlink()
    rwf, repsg = photo_ground.read_geotiff(out_path)
    assert repsg == 32649
    assert rwf is not None
    expected_rot = _expected_oriented_world_corners(src_wf, None, w, h, angle)
    assert np.allclose(photo_ground.world_corners(rwf, ow, oh), expected_rot, atol=1e-5)

    # 3. Angle normalization boundary checks
    assert normalize_rotation_deg(360.0) == 0.0
    assert normalize_rotation_deg(-180.0) == 180.0
    assert normalize_rotation_deg(270.0) == pytest.approx(-90.0)
    assert normalize_rotation_deg(-270.0) == pytest.approx(90.0)


def test_crop_model_world_corners_rotated_and_unlocked(tmp_path: Path):
    photo_path = tmp_path / "ground_rot.png"
    Image.fromarray(_synthetic_aerial(200, 100), mode="RGB").save(photo_path)

    prj = Project()
    orig_corners = np.array(
        [[0.0, 20.0], [40.0, 20.0], [40.0, 0.0], [0.0, 0.0]],
        dtype=float,
    )
    mdl = prj.add_photo_ground(photo_path, corners=orig_corners)

    # Locked rotated crop (+30°): corners must match oriented_crop_corners mapped linearly into world space
    rot_sub = crop_model_world_corners(mdl, (50, 25, 150, 75), 200, 100, rotation_deg=30.0, location_locked=True)
    src_c = oriented_crop_corners((50, 25, 150, 75), 200, 100, rotation_deg=30.0)
    expected_world = np.column_stack([src_c[:, 0] / 200.0 * 40.0, 20.0 - src_c[:, 1] / 100.0 * 20.0])
    assert np.allclose(rot_sub, expected_world, atol=1e-6)

    # Unlocked full-image scale (1.5x width, 2.0x height) at 0° expands quad around centre (20, 10)
    unlocked_full = crop_model_world_corners(
        mdl, None, 200, 100, rotation_deg=0.0, scale_x=1.5, scale_y=2.0, location_locked=False
    )
    assert np.allclose(unlocked_full.mean(axis=0), [20.0, 10.0], atol=1e-6)
    assert np.linalg.norm(unlocked_full[1] - unlocked_full[0]) == pytest.approx(60.0, abs=1e-5)
    assert np.linalg.norm(unlocked_full[3] - unlocked_full[0]) == pytest.approx(40.0, abs=1e-5)

    # Unlocked rotated crop + scale (2.0x width, 1.5x height)
    unlocked_crop = crop_model_world_corners(
        mdl, (50, 25, 150, 75), 200, 100, rotation_deg=30.0, scale_x=2.0, scale_y=1.5, location_locked=False
    )
    assert np.allclose(unlocked_crop.mean(axis=0), rot_sub.mean(axis=0), atol=1e-6)
    base_w = float(np.linalg.norm(rot_sub[1] - rot_sub[0]))
    base_h = float(np.linalg.norm(rot_sub[3] - rot_sub[0]))
    assert np.linalg.norm(unlocked_crop[1] - unlocked_crop[0]) == pytest.approx(base_w * 2.0, abs=1e-5)
    assert np.linalg.norm(unlocked_crop[3] - unlocked_crop[0]) == pytest.approx(base_h * 1.5, abs=1e-5)


def test_tiff_studio_canvas_interactive_rotate_and_scale_drag():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.ui.tiff_studio_dialog import TiffCanvasWidget

    canvas = TiffCanvasWidget()
    try:
        canvas.resize(700, 520)
        canvas.show()
        rgba = np.full((200, 300, 4), (100, 130, 160, 255), dtype=np.uint8)
        canvas.set_images(rgba, rgba, src_size=(300, 200), fit=True)
        app.processEvents()

        rot_events: list[float] = []
        scale_events: list[tuple[float, float]] = []
        crop_events: list[object] = []
        canvas.rotationChanged.connect(lambda d: rot_events.append(d))
        canvas.scaleChanged.connect(lambda sx, sy: scale_events.append((sx, sy)))
        canvas.cropChanged.connect(lambda box: crop_events.append(box))

        def _send_mouse(etype, pt: QtCore.QPointF, btn=QtCore.Qt.LeftButton, btns=QtCore.Qt.LeftButton, mods=QtCore.Qt.NoModifier):
            ev = QtGui.QMouseEvent(etype, pt, pt, btn, btns, mods)
            QtWidgets.QApplication.sendEvent(canvas, ev)
            app.processEvents()

        # 1. Oriented crop: drag top Rotate handle freely, then Shift-snap to 15°, then resize BR, then move, then dbl-click reset
        canvas.set_tool("crop")
        canvas.set_crop_box((60, 40, 240, 160))
        app.processEvents()

        handles = canvas._crop_handle_points((60.0, 40.0, 240.0, 160.0))
        rot_h = handles["rotate"]
        ctr_w = canvas.src_to_widget(150.0, 100.0)
        r_dist = float(np.hypot(rot_h.x() - ctr_w.x(), rot_h.y() - ctr_w.y()))

        # Drag ~33° clockwise from top (-90° -> -57°)
        target_free = QtCore.QPointF(
            ctr_w.x() + r_dist * np.cos(np.deg2rad(-57.0)),
            ctr_w.y() + r_dist * np.sin(np.deg2rad(-57.0)),
        )
        _send_mouse(QtCore.QEvent.MouseButtonPress, rot_h)
        _send_mouse(QtCore.QEvent.MouseMove, target_free)
        assert abs(canvas.rotation_deg() - 33.0) < 2.0
        assert len(rot_events) >= 1

        # Drag with Shift held -> snaps cleanly to 30.0° (15° increment)
        _send_mouse(QtCore.QEvent.MouseMove, target_free, mods=QtCore.Qt.ShiftModifier)
        assert canvas.rotation_deg() == pytest.approx(30.0, abs=1e-6)
        _send_mouse(QtCore.QEvent.MouseButtonRelease, target_free, btns=QtCore.Qt.NoButton)

        # Resize rotated BR handle outward along rotated basis -> TL stays anchored!
        tl_before = canvas._oriented_box_corners_src(tuple(float(v) for v in canvas.crop_box()))[0]
        handles_rot = canvas._crop_handle_points(tuple(float(v) for v in canvas.crop_box()))
        br_pt = handles_rot["br"]
        _send_mouse(QtCore.QEvent.MouseButtonPress, br_pt)
        _send_mouse(QtCore.QEvent.MouseMove, QtCore.QPointF(br_pt.x() + 18.0, br_pt.y() + 14.0))
        _send_mouse(QtCore.QEvent.MouseButtonRelease, QtCore.QPointF(br_pt.x() + 18.0, br_pt.y() + 14.0), btns=QtCore.Qt.NoButton)
        assert len(crop_events) >= 1
        tl_after = canvas._oriented_box_corners_src(tuple(float(v) for v in canvas.crop_box()))[0]
        assert np.hypot(tl_after[0] - tl_before[0], tl_after[1] - tl_before[1]) < 1.5

        # Move oriented crop box by dragging inside its centre
        old_box = canvas.crop_box()
        assert old_box is not None
        mid_w = canvas.src_to_widget(0.5 * (old_box[0] + old_box[2]), 0.5 * (old_box[1] + old_box[3]))
        _send_mouse(QtCore.QEvent.MouseButtonPress, mid_w)
        _send_mouse(QtCore.QEvent.MouseMove, QtCore.QPointF(mid_w.x() + 20.0, mid_w.y() + 10.0))
        _send_mouse(QtCore.QEvent.MouseButtonRelease, QtCore.QPointF(mid_w.x() + 20.0, mid_w.y() + 10.0), btns=QtCore.Qt.NoButton)
        moved_box = canvas.crop_box()
        assert moved_box is not None
        assert moved_box[0] > old_box[0]
        assert (moved_box[2] - moved_box[0]) == (old_box[2] - old_box[0])

        # Double-click rotate handle resets rotation to 0.0°
        rot_h2 = canvas._crop_handle_points(tuple(float(v) for v in moved_box))["rotate"]
        _send_mouse(QtCore.QEvent.MouseButtonDblClick, rot_h2)
        assert canvas.rotation_deg() == 0.0

        # 2. Full-image Rotate / Scale tool (no crop box)
        canvas.set_crop_box(None)
        canvas.set_tool("transform")
        canvas.set_split_enabled(True)
        canvas.grab()  # triggers full paintEvent with split + full transform overlay

        f_handles = canvas._full_xform_handle_points()
        f_ctr = canvas.src_to_widget(150.0, 100.0)
        f_rot = f_handles["rotate"]
        f_r = float(np.hypot(f_rot.x() - f_ctr.x(), f_rot.y() - f_ctr.y()))
        target_45 = QtCore.QPointF(
            f_ctr.x() + f_r * np.cos(np.deg2rad(-45.0)),
            f_ctr.y() + f_r * np.sin(np.deg2rad(-45.0)),
        )
        _send_mouse(QtCore.QEvent.MouseButtonPress, f_rot)
        _send_mouse(QtCore.QEvent.MouseMove, target_45, mods=QtCore.Qt.ShiftModifier)
        _send_mouse(QtCore.QEvent.MouseButtonRelease, target_45, btns=QtCore.Qt.NoButton)
        assert canvas.rotation_deg() == pytest.approx(45.0, abs=1e-6)

        # Drag corner scale handle outward -> increases scale_x and scale_y uniformly
        f_handles2 = canvas._full_xform_handle_points()
        f_br = f_handles2["br"]
        outward = QtCore.QPointF(f_ctr.x() + (f_br.x() - f_ctr.x()) * 1.4, f_ctr.y() + (f_br.y() - f_ctr.y()) * 1.4)
        _send_mouse(QtCore.QEvent.MouseButtonPress, f_br)
        _send_mouse(QtCore.QEvent.MouseMove, outward)
        _send_mouse(QtCore.QEvent.MouseButtonRelease, outward, btns=QtCore.Qt.NoButton)
        assert len(scale_events) >= 1
        sx, sy = canvas.scale_xy()
        assert sx > 1.25 and abs(sx - sy) < 1e-3

        # Render full rotated + scaled split preview without error
        canvas.grab()
    finally:
        canvas.close()
        app.processEvents()


def test_tiff_studio_dialog_rotation_scale_controls_and_3d_apply(tmp_path: Path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    w, h = 200, 160
    px = 0.25
    origin_x, origin_y = 500000.0, 160000.0
    src_wf = (px, 0.0, 0.0, -px, origin_x + 0.5 * px, origin_y - 0.5 * px)
    src_tif = tmp_path / "site_rot_scale.tif"
    save_geotiff(src_tif, _synthetic_aerial(w, h), GeoRef(wf=src_wf, epsg=32649, orig_size=(w, h)))

    win = MainWindow()
    win._may_close = lambda: True
    win.synchronous = True
    win.map_wanted = False
    dlg = None
    try:
        win.resize(1280, 800)
        win.show()
        app.processEvents()

        dlg = win.open_tiff_studio(path=str(src_tif))
        app.processEvents()
        assert dlg is not None

        # Verify all new Rotation & Scale controls exist and stay bidirectionally synced
        rot_spin = dlg.findChild(QtWidgets.QDoubleSpinBox, "TiffRotationSpin")
        rot_slider = dlg.findChild(QtWidgets.QSlider, "TiffRotationSlider")
        scale_spin = dlg.findChild(QtWidgets.QDoubleSpinBox, "TiffScaleSpin")
        scale_x_spin = dlg.findChild(QtWidgets.QDoubleSpinBox, "TiffScaleXSpin")
        scale_y_spin = dlg.findChild(QtWidgets.QDoubleSpinBox, "TiffScaleYSpin")
        lock_aspect = dlg.findChild(QtWidgets.QCheckBox, "TiffLockAspectCheck")
        btn_p15 = dlg.findChild(QtWidgets.QPushButton, "TiffRotP15Btn")
        btn_p90 = dlg.findChild(QtWidgets.QPushButton, "TiffRotP90Btn")
        btn_0 = dlg.findChild(QtWidgets.QPushButton, "TiffRot0Btn")
        btn_reset = dlg.findChild(QtWidgets.QPushButton, "TiffResetTransformBtn")
        tool_xform = dlg.findChild(QtWidgets.QToolButton, "TiffToolTransform")
        assert all(w_ is not None for w_ in (rot_spin, rot_slider, scale_spin, scale_x_spin, scale_y_spin, lock_aspect, btn_p15, btn_p90, btn_0, btn_reset, tool_xform))

        # Exact arbitrary degree typed by user
        rot_spin.setValue(17.5)
        app.processEvents()
        assert dlg.rotation_deg() == pytest.approx(17.5)
        assert rot_slider.value() == 175
        assert dlg.canvas.rotation_deg() == pytest.approx(17.5)

        # Quick rotation buttons
        btn_p15.click()
        assert dlg.rotation_deg() == pytest.approx(32.5)
        btn_0.click()
        assert dlg.rotation_deg() == pytest.approx(0.0)
        btn_p90.click()
        assert dlg.rotation_deg() == pytest.approx(90.0)

        # Non-uniform scale with Lock Aspect unchecked
        lock_aspect.setChecked(False)
        scale_x_spin.setValue(150.0)
        scale_y_spin.setValue(125.0)
        app.processEvents()
        assert dlg.scale_xy() == pytest.approx((1.5, 1.25))

        # Reset transform restores 0° and 100%
        btn_reset.click()
        assert dlg.rotation_deg() == 0.0
        assert dlg.scale_xy() == (1.0, 1.0)

        # Apply an oriented rotated crop (20°) + 1.5x scale (Location Locked) to 3D scene
        crop_box = (40, 30, 160, 110)
        dlg.set_crop_box(crop_box)
        dlg.set_rotation_deg(20.0)
        dlg.set_scale(1.5, 1.5)
        app.processEvents()
        recipe = dlg.current_recipe()
        assert recipe.rotation_deg == pytest.approx(20.0)
        assert recipe.scale_x == pytest.approx(1.5)
        assert recipe.scale_y == pytest.approx(1.5)

        placed = dlg.apply_to_scene()
        app.processEvents()
        assert placed is not None
        assert placed.id in win.project.locked_items()[1]

        expected_world = _expected_oriented_world_corners(src_wf, crop_box, w, h, 20.0)
        m = np.asarray(placed.matrix, dtype=float)
        local_v = np.asarray(placed.parts[0].vertices[:4], dtype=float)
        world_v = (local_v @ m[:3, :3].T + m[:3, 3])[:, :2] + np.asarray(win.project.offset, float)[:2]
        assert np.allclose(world_v, expected_world, atol=1e-4)

        # Export rotated + scaled Location-Locked GeoTIFF and confirm embedded tags
        out_tif, out_geo = dlg.export_geotiff(tmp_path / "dialog_rot20.tif")
        assert out_geo is not None and out_geo.epsg == 32649
        exp_wf, exp_epsg = photo_ground.read_geotiff(out_tif)
        assert exp_epsg == 32649
        assert np.allclose(photo_ground.world_corners(exp_wf, 180, 120), expected_world, atol=1e-5)

        # Also test Location-Unlocked free scale & rotation placement in 3D scene
        dlg.clear_crop()
        dlg.lock_chk.setChecked(False)
        dlg.set_rotation_deg(35.0)
        dlg.set_scale(2.0, 1.5)
        app.processEvents()
        placed_free = dlg.apply_to_scene()
        app.processEvents()
        assert placed_free is not None
        assert placed_free.id not in win.project.locked_items()[1]
        # Texture has transparent rotated corners from 35° CW full-image rotation
        img_free = placed_free.parts[0].image
        assert img_free.shape[2] == 4 and int(img_free[0, 0, 3]) == 0
    finally:
        for d in {dlg, getattr(win, "_tiff_studio_dlg", None)}:
            if d is not None:
                d.close()
        win._may_close = lambda: True
        win.close()
        app.processEvents()


def test_tiff_studio_qa_regressions(tmp_path: Path):
    """Regression suite for all QA findings: clamp-on-0°, R@S order, spin wrap, NaN guard, toolbar fit, lifecycle."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    w, h = 200, 160
    px = 0.5
    origin_x, origin_y = 500000.0, 160000.0
    src_wf = (px, 0.0, 0.0, -px, origin_x + 0.5 * px, origin_y - 0.5 * px)
    src_rgba = _synthetic_aerial(w, h)
    src_geo = GeoRef(wf=src_wf, epsg=32649, orig_size=(w, h))
    src_tif = tmp_path / "qa_reg.tif"
    save_geotiff(src_tif, src_rgba, src_geo)

    # 1. Full-image non-uniform scale (2.0 x 0.5) + 45° rotation must compose R(theta) @ S(sx, sy) with 90° corners (zero shear)
    out_rgba, out_geo = apply_recipe(
        src_rgba,
        EditRecipe(rotation_deg=45.0, scale_x=2.0, scale_y=0.5, location_locked=True),
        src_geo,
    )
    assert out_geo is not None and out_geo.wf is not None
    oh, ow = out_rgba.shape[:2]
    exp_side = (w * 2.0 + h * 0.5) * np.sqrt(0.5)
    assert abs(ow - exp_side) <= 1.5 and abs(oh - exp_side) <= 1.5
    # Verify opaque painted rectangle inside output has 90° corners and 5:1 aspect (400x80)
    ys, xs = np.nonzero(out_rgba[..., 3] > 200)
    # Image's 4 corners mapped via R(45)@S(2,0.5) should have UL->UR orthogonal to UL->LL
    # Confirm by mapping source corners through inverse of out_geo.wf -> out pixel space
    a, d, b, e, c, f = out_geo.wf
    M_out = np.array([[a, b], [d, e]], dtype=float)
    inv_M = np.linalg.inv(M_out)
    src_world_corners = photo_ground.world_corners(src_wf, w, h)
    out_img_corners = np.array([inv_M @ (pt - np.array([c, f])) + 0.5 for pt in src_world_corners])
    v_top = out_img_corners[1] - out_img_corners[0]
    v_left = out_img_corners[3] - out_img_corners[0]
    cos_ang = abs(np.dot(v_top, v_left) / (np.linalg.norm(v_top) * np.linalg.norm(v_left)))
    assert cos_ang < 0.01  # 90.0° right angle, zero shear!
    assert (np.linalg.norm(v_top) / np.linalg.norm(v_left)) == pytest.approx((w * 2.0) / (h * 0.5), rel=0.02)

    # Unlocked 3D quad under R(45)@S(2,0.5) must match output aspect (square bounding frame for 400x80 @ 45°)
    prj = Project()
    mdl = prj.add_photo_ground(src_tif, corners=src_world_corners)
    unlocked_quad = crop_model_world_corners(mdl, None, w, h, rotation_deg=45.0, scale_x=2.0, scale_y=0.5, location_locked=False)
    uw_m = float(np.linalg.norm(unlocked_quad[1] - unlocked_quad[0]))
    uh_m = float(np.linalg.norm(unlocked_quad[3] - unlocked_quad[0]))
    assert uw_m == pytest.approx(exp_side * px, rel=1e-4)
    assert uh_m == pytest.approx(exp_side * px, rel=1e-4)

    # 2. Non-finite / non-positive scale_x & scale_y must raise ValueError everywhere
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(ValueError):
            apply_recipe(src_rgba, EditRecipe(scale_x=bad), src_geo)
        with pytest.raises(ValueError):
            crop_model_world_corners(mdl, None, w, h, scale_x=bad, location_locked=False)

    # 3. Overhanging rotated crop returned to 0° must re-clamp on crop_model_world_corners + dialog + canvas
    overhang_corners = crop_model_world_corners(mdl, (-78, 70, 102, 90), w, h, rotation_deg=0.0, location_locked=True)
    clamped_corners = crop_model_world_corners(mdl, (0, 70, 102, 90), w, h, rotation_deg=0.0, location_locked=True)
    assert np.allclose(overhang_corners, clamped_corners, atol=1e-6)

    win = MainWindow()
    win._may_close = lambda: True
    win.synchronous = True
    win.map_wanted = False
    dlg = None
    try:
        win.resize(1280, 800)
        win.show()
        app.processEvents()

        dlg = win.open_tiff_studio(path=str(src_tif))
        app.processEvents()
        assert dlg is not None

        # (a) Show/fit lifecycle: image centre must sit near canvas widget centre (not shifted to 420x340 top-left)
        img_mid_w = dlg.canvas.src_to_widget(w * 0.5, h * 0.5)
        assert abs(img_mid_w.x() - dlg.canvas.width() * 0.5) < 5.0
        assert abs(img_mid_w.y() - dlg.canvas.height() * 0.5) < 5.0

        # (b) Toolbar buttons must not truncate at default 1180x740
        for obj in ("TiffToolPan", "TiffToolCrop", "TiffToolTransform", "TiffToolKeepPoly", "TiffToolErasePoly", "TiffSplitBtn", "TiffFitBtn"):
            btn = dlg.findChild(QtWidgets.QToolButton, obj)
            assert btn is not None and btn.width() >= btn.sizeHint().width() - 1, f"{obj} truncated: {btn.width()} < {btn.sizeHint().width()}"

        # (c) Dark theme QCheckBox text rule present
        assert "QCheckBox {" in dlg.styleSheet()

        # (d) Spinbox wrap across +180° -> -179.5° and -180° normalization
        dlg.set_rotation_deg(180.0)
        dlg.rotation_spin.stepUp()
        app.processEvents()
        assert dlg.rotation_deg() == pytest.approx(-179.5)
        assert dlg.rotation_spin.value() == pytest.approx(-179.5)
        assert dlg.rotation_slider.value() == -1795
        dlg.rotation_spin.stepDown()
        app.processEvents()
        assert dlg.rotation_deg() == pytest.approx(180.0)
        assert dlg.rotation_spin.value() == pytest.approx(180.0)

        # (e) NaN guard on dialog & canvas setters
        with pytest.raises(ValueError):
            dlg.set_scale(float("nan"))
        with pytest.raises(ValueError):
            dlg.canvas.set_scale_xy(1.0, float("inf"))

        # (f) Overhanging rotated crop returned to 0° re-clamps cleanly in dialog & canvas
        dlg.set_rotation_deg(90.0)
        dlg.set_crop_box((-78, 70, 102, 90))
        assert dlg._crop_box == (-78, 70, 102, 90)
        dlg.set_rotation_deg(0.0)
        assert dlg._crop_box == (0, 70, 102, 90)
        assert dlg.canvas.crop_box() == (0, 70, 102, 90)

        # (g) Reopening an already-cropped/rotated scene model loads live texture (not uncropped disk file)
        dlg.set_crop_box((40, 30, 160, 110))
        dlg.set_rotation_deg(15.0)
        placed = dlg.apply_to_scene()
        app.processEvents()
        assert placed is not None
        assert placed.parts[0].image.shape[:2] == (80, 120)

        assert dlg.load_scene_model(placed) is True
        assert dlg._full_rgba is not None and dlg._full_rgba.shape[:2] == (80, 120)
        assert dlg._full_geo is not None and dlg._full_geo.has_location
        # Second apply preserves the 120x80 cropped texture and stays Location Locked without squashing
        placed2 = dlg.apply_to_scene()
        assert placed2 is placed
        assert placed2.parts[0].image.shape[:2] == (80, 120)
    finally:
        for d in {dlg, getattr(win, "_tiff_studio_dlg", None)}:
            if d is not None:
                d.close()
        win._may_close = lambda: True
        win.close()
        app.processEvents()
