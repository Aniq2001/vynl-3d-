"""Unit and offscreen Qt tests for the Location-Locked TIFF / GeoTIFF Photo Studio."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtWidgets

from postterra_sketchmapper import photo_ground
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.tiff_studio import (
    EditRecipe,
    GeoRef,
    apply_recipe,
    crop_model_world_corners,
    load_tiff_document,
    save_geotiff,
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
