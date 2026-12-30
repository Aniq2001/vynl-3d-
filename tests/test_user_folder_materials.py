"""Comprehensive tests for copying user-folder textures into SketchMapper's Materials library.

Covers:
1. Pure-Python ``UserMaterialLibrary`` (zero Qt):
   - Single-folder & nested subfolder import across PNG, JPG, BMP, WebP, TIFF
   - Non-image file skipping, hidden/cache folder skipping, corrupt image handling
   - Duplicate filename disambiguation without overwriting distinct textures
   - SHA-256 content deduplication on re-import
   - Persistence across new library instances via ``index.json``
   - Non-RGB decoding: grayscale (L), opaque & semi-transparent RGBA, 16-bit TIFF (I;16)
   - ``refresh_folders()`` picking up newly added textures
   - ``remove_material()`` deleting both manifest entry and copied local file
   - ``clear_all()`` and self-import protection
2. ``MainWindow`` Materials panel & Paint Bucket wiring:
   - ``Folder…`` button & ``QFileDialog`` + ``QSettings`` folder memory
   - ``win.import_user_material_folder(tmp_dir)`` populating ``win.mat_list`` with thumbnails & tooltips
   - Startup auto-loading of previously copied materials in a fresh ``MainWindow``
   - Selecting an imported item sets the active Paint Bucket material (including name collisions like ``Brick.png``)
   - Painting a building wall face and applying to a selected 3D model apply the exact copied texture pixels
   - Right-click context menu: ``Refresh from folder``, ``Open materials folder``, ``Remove from Materials``
"""
from __future__ import annotations

import subprocess
import sys
from unittest import mock

import numpy as np
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.project import MeshPart, ModelObject
from postterra_sketchmapper.ui import store
from postterra_sketchmapper.ui.tray import USER_MATERIAL_ROLE
from postterra_sketchmapper.user_materials import (
    DEFAULT_TILE_SIZE,
    UserMaterialLibrary,
    load_rgb_image,
)


def _solid_rgb(rgb: tuple[int, int, int], size: int = 32) -> np.ndarray:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :] = rgb
    return arr


def _save_rgb(path, rgb: tuple[int, int, int], size: int = 32) -> np.ndarray:
    arr = _solid_rgb(rgb, size=size)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)
    return arr


def _make_window(qapp):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    qapp.processEvents()
    return win


# ===========================================================================
# 1. Pure-Python UserMaterialLibrary (zero Qt)
# ===========================================================================
def test_user_materials_module_has_zero_qt_imports():
    code = (
        "import sys; "
        "import postterra_sketchmapper.user_materials; "
        "assert not any(m.startswith('PySide6') for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_import_single_and_nested_subfolders_skips_non_images_and_cache(tmp_path):
    src = tmp_path / "MyTextures"
    lib_root = tmp_path / "lib"

    red = _save_rgb(src / "red_brick.png", (210, 45, 35))
    green = _save_rgb(src / "moss.jpg", (40, 180, 55))
    blue = _save_rgb(src / "nested" / "slate.tif", (45, 85, 215))
    gold = _save_rgb(src / "nested" / "deep" / "brass.webp", (215, 175, 45))
    _save_rgb(src / "tile.bmp", (120, 130, 140))

    # Non-image files & hidden/cache directories must be ignored
    (src / "readme.txt").write_text("not an image", encoding="utf-8")
    (src / "meta.json").write_text("{}", encoding="utf-8")
    _save_rgb(src / ".hidden_tex.png", (10, 10, 10))
    _save_rgb(src / ".git" / "ignored.png", (20, 20, 20))
    _save_rgb(src / "__pycache__" / "ignored2.png", (30, 30, 30))
    _save_rgb(src / ".cache" / "ignored3.png", (40, 40, 40))

    # Corrupt file with a supported image extension counts as failed and is not copied
    (src / "broken.png").write_bytes(b"not a valid png file")

    lib = UserMaterialLibrary(lib_root)
    summary = lib.import_from_folder(src, recursive=True)

    assert summary.added == 5
    assert summary.skipped == 0
    assert summary.failed == 1
    assert len(summary.items) == 5
    assert (lib_root / "index.json").is_file()

    listed = lib.list_materials()
    assert len(listed) == 5
    names = {it.name for it in listed}
    assert names == {"red_brick", "moss", "slate", "brass", "tile"}
    assert all((it.tile_w, it.tile_h) == DEFAULT_TILE_SIZE for it in listed)

    # Every file was actually copied into lib_root
    for it in listed:
        assert (lib_root / it.filename).is_file()

    # Exact lossless pixels preserved for PNG and TIFF
    by_name = {it.name: it for it in listed}
    assert np.array_equal(lib.load_image(by_name["red_brick"].key), red)
    assert np.array_equal(lib.load_image(by_name["slate"].key), blue)
    # JPEG/WebP are lossy, check shape, dtype, and approximate colour
    moss_img = lib.load_image(by_name["moss"].key)
    assert moss_img.shape == green.shape and moss_img.dtype == np.uint8
    assert np.abs(moss_img.astype(int) - green.astype(int)).mean() < 10
    brass_img = lib.load_image(by_name["brass"].key)
    assert brass_img.shape == gold.shape and brass_img.dtype == np.uint8
    assert np.abs(brass_img.astype(int) - gold.astype(int)).mean() < 10

    # Re-importing the exact same folder deduplicates by SHA-256 without creating copies
    again = lib.import_from_folder(src, recursive=True)
    assert again.added == 0
    assert again.skipped == 5
    assert again.failed == 1
    assert len(lib.list_materials()) == 5

    # Persistence across a brand-new library instance
    lib2 = UserMaterialLibrary(lib_root)
    assert len(lib2.list_materials()) == 5
    assert {it.name for it in lib2.list_materials()} == names
    assert np.array_equal(lib2.load_image(by_name["red_brick"].key), red)


def test_non_recursive_import_and_duplicate_filename_disambiguation(tmp_path):
    src = tmp_path / "Textures"
    lib_root = tmp_path / "lib"

    c1 = _save_rgb(src / "wood.png", (180, 110, 60))
    c2 = _save_rgb(src / "sub_a" / "wood.png", (70, 130, 190))
    c3 = _save_rgb(src / "sub_b" / "wood.png", (80, 190, 90))

    # Non-recursive only sees top-level wood.png
    lib_nr = UserMaterialLibrary(tmp_path / "lib_nr")
    res_nr = lib_nr.import_from_folder(src, recursive=False)
    assert res_nr.added == 1
    assert len(lib_nr.list_materials()) == 1

    # Recursive imports all 3 distinct wood.png files without overwriting any
    lib = UserMaterialLibrary(lib_root)
    res = lib.import_from_folder(src, recursive=True)
    assert res.added == 3
    assert res.skipped == 0
    items = lib.list_materials()
    assert len(items) == 3
    assert len({it.filename for it in items}) == 3
    assert len({it.key for it in items}) == 3
    assert len({it.name for it in items}) == 3

    loaded_colors = {tuple(int(v) for v in lib.load_image(it.key)[0, 0]) for it in items}
    assert loaded_colors == {
        tuple(int(v) for v in c1[0, 0]),
        tuple(int(v) for v in c2[0, 0]),
        tuple(int(v) for v in c3[0, 0]),
    }


def test_non_rgb_image_loading_grayscale_rgba_and_16bit_tiff(tmp_path):
    src = tmp_path / "NonRGB"
    src.mkdir()

    # 1. Grayscale (L)
    gray = np.full((24, 32), 140, dtype=np.uint8)
    Image.fromarray(gray, mode="L").save(src / "concrete_gray.png")

    # 2. Opaque RGBA
    rgba_opaque = np.zeros((16, 20, 4), dtype=np.uint8)
    rgba_opaque[:, :] = (40, 150, 220, 255)
    Image.fromarray(rgba_opaque, mode="RGBA").save(src / "glass_opaque.png")

    # 3. Semi-transparent RGBA (50% red over white -> ~255, 127, 127)
    rgba_semi = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba_semi[:, :] = (255, 0, 0, 128)
    Image.fromarray(rgba_semi, mode="RGBA").save(src / "tint_semi.png")

    # 4. 16-bit grayscale TIFF (half-scale 32768 -> ~127..128, NOT clipped to 255!)
    u16 = np.full((20, 24), 32768, dtype=np.uint16)
    Image.fromarray(u16).save(src / "height_16bit.tif")

    lib = UserMaterialLibrary(tmp_path / "lib")
    res = lib.import_from_folder(src)
    assert res.added == 4 and res.failed == 0

    by_name = {it.name: it for it in lib.list_materials()}

    g_img = lib.load_image(by_name["concrete_gray"].key)
    assert g_img.shape == (24, 32, 3) and g_img.dtype == np.uint8
    assert tuple(int(v) for v in g_img[0, 0]) == (140, 140, 140)

    o_img = lib.load_image(by_name["glass_opaque"].key)
    assert o_img.shape == (16, 20, 3) and o_img.dtype == np.uint8
    assert tuple(int(v) for v in o_img[0, 0]) == (40, 150, 220)

    s_img = lib.load_image(by_name["tint_semi"].key)
    assert s_img.shape == (16, 16, 3) and s_img.dtype == np.uint8
    r, g, b = (int(v) for v in s_img[0, 0])
    assert r == 255 and 120 <= g <= 135 and 120 <= b <= 135

    t_img = lib.load_image(by_name["height_16bit"].key)
    assert t_img.shape == (20, 24, 3) and t_img.dtype == np.uint8
    assert all(124 <= int(v) <= 132 for v in t_img[0, 0])


def test_refresh_folders_remove_material_clear_all_and_self_guard(tmp_path):
    src = tmp_path / "UserTex"
    lib_root = tmp_path / "lib"

    _save_rgb(src / "stone_a.png", (100, 100, 100))
    lib = UserMaterialLibrary(lib_root)
    r1 = lib.import_from_folder(src)
    assert r1.added == 1

    # Add a new texture to the user's original folder -> refresh_folders picks it up
    stone_b = _save_rgb(src / "sub" / "stone_b.png", (60, 160, 120))
    r2 = lib.refresh_folders()
    assert r2.added == 1
    assert r2.skipped == 1
    assert [it.name for it in r2.items] == ["stone_b"]
    assert len(lib.list_materials()) == 2
    assert np.array_equal(lib.load_image(r2.items[0].key), stone_b)

    # remove_material deletes both manifest entry and copied file cleanly
    key_a = r1.items[0].key
    copied_a = lib.item_path(key_a)
    assert copied_a.is_file()
    assert lib.remove_material(key_a) is True
    assert not copied_a.exists()
    assert lib.get(key_a) is None
    assert lib.remove_material(key_a) is False

    # Reloaded library reflects removal
    reloaded = UserMaterialLibrary(lib_root)
    assert [it.name for it in reloaded.list_materials()] == ["stone_b"]

    # clear_all removes remaining copied files & empties manifest
    removed_n = reloaded.clear_all()
    assert removed_n == 1
    assert reloaded.list_materials() == []
    assert list(lib_root.glob("*.png")) == []

    # Self-import guard: importing parent containing lib_root skips lib_root
    nested_lib_root = src / "internal_lib"
    _save_rgb(nested_lib_root / "already_inside.png", (250, 10, 250))
    guarded = UserMaterialLibrary(nested_lib_root)
    res_guard = guarded.import_from_folder(src, recursive=True)
    assert all("already_inside" != it.name for it in res_guard.items)


# ===========================================================================
# 2. MainWindow UI wiring & Paint Bucket integration
# ===========================================================================
def test_main_window_folder_import_paint_building_and_model_and_startup_persistence(qapp, tmp_path):
    tex_dir = tmp_path / "MyFacadeTextures"
    # Patterned (non-flat) terracotta texture so 3D model painting stores part.image pixels directly
    terracotta = _solid_rgb((205, 85, 50), size=32)
    terracotta[:16, :16] = (175, 65, 35)
    terracotta[16:, 16:] = (230, 115, 70)
    tex_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(terracotta, mode="RGB").save(tex_dir / "terracotta.png")
    # Intentionally collide with a built-in preset name ("Brick") to verify zero name collision
    custom_brick = _save_rgb(tex_dir / "sub" / "Brick.png", (35, 195, 175))

    win = _make_window(qapp)
    assert hasattr(win, "mat_folder_btn")
    assert win.mat_folder_btn.text() == "Folder…"
    assert "folder" in win.mat_folder_btn.toolTip().lower()

    base_count = win.mat_list.count()

    # Clicking Folder… via _pick_user_material_folder remembers last folder in QSettings
    with mock.patch.object(
        QtWidgets.QFileDialog,
        "getExistingDirectory",
        return_value=str(tex_dir),
    ):
        summary = win._pick_user_material_folder()

    assert summary is not None and summary.added == 2
    assert store.settings().value("materials/last_folder") == str(tex_dir)
    assert win.mat_list.count() == base_count + 2
    assert win.click_mode == "paint"
    assert "Copied 2 textures from MyFacadeTextures into Materials" in win.statusBar().currentMessage()

    # Locate the two user folder items in win.mat_list
    user_items = [
        win.mat_list.item(i)
        for i in range(win.mat_list.count())
        if win.mat_list.item(i).data(USER_MATERIAL_ROLE)
    ]
    assert len(user_items) == 2
    assert all(not it.icon().isNull() for it in user_items)
    assert all(str(tex_dir.resolve()) in it.toolTip() for it in user_items)

    # First imported item is already active
    active = win._current_material()
    assert active is not None
    assert np.array_equal(active[1], custom_brick) or np.array_equal(active[1], terracotta)

    # Click the "Brick" user folder item -> MUST activate our custom teal Brick.png, NOT built-in red Brick!
    brick_lw = next(it for it in user_items if it.text() == "Brick")
    terra_lw = next(it for it in user_items if it.text() == "terracotta")
    win.mat_list.itemClicked.emit(brick_lw)
    mat_now = win._current_material()
    assert mat_now is not None and mat_now[0] == "Brick"
    assert np.array_equal(mat_now[1], custom_brick)
    assert win.click_mode == "paint"
    if hasattr(win, "mat_name"):
        assert win.mat_name.text() == "Brick"

    # Paint a building's South wall face with the copied texture -> exact pixel match!
    prj = win.project
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win.render_model()

    south_hit = {
        "bid": b.id,
        "mid": None,
        "pos": np.array([5.0, 0.0, 2.0]),
        "normal": np.array([0.0, -1.0, 0.0]),
        "roof": False,
    }
    iren = win.plotter.iren.interactor
    with (
        mock.patch.object(win, "_model_hit", return_value=south_hit),
        mock.patch.object(iren, "GetAltKey", return_value=0),
        mock.patch.object(iren, "GetControlKey", return_value=0),
        mock.patch.object(iren, "GetShiftKey", return_value=0),
    ):
        assert win._paint_click(100, 100)

    applied = prj.face_texture_at(b.id, south_hit["pos"], south_hit["normal"])
    assert applied is not None
    assert applied.name == "Brick"
    assert np.array_equal(applied.image[..., :3], custom_brick)

    # Switch to terracotta item and click "Apply to selected model"
    win.mat_list.itemClicked.emit(terra_lw)
    verts = np.array(
        [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0],
         [0, 0, 3], [4, 0, 3], [4, 4, 3], [0, 4, 3]],
        dtype=float,
    )
    faces = np.array(
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
         [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
         [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
        dtype=np.int64,
    )
    mdl = ModelObject(
        id=prj._next_model_id(),
        name="TestBox",
        parts=[MeshPart(vertices=verts, faces=faces, color=(180, 180, 180))],
        matrix=np.eye(4, dtype=float),
    )
    prj.models.append(mdl)
    win.selected_models = {mdl.id}
    assert win.apply_current_material_to_selected_models()
    assert mdl.parts[0].image is not None
    assert np.array_equal(mdl.parts[0].image[..., :3], terracotta)

    # Opening a new MainWindow in the same POSTTERRA_HOME auto-loads previously copied materials!
    win2 = _make_window(qapp)
    loaded_names = [
        win2.mat_list.item(i).text()
        for i in range(win2.mat_list.count())
        if win2.mat_list.item(i).data(USER_MATERIAL_ROLE)
    ]
    assert set(loaded_names) == {"Brick", "terracotta"}


def test_user_material_context_menu_refresh_open_and_remove(qapp, tmp_path):
    tex_dir = tmp_path / "CtxTextures"
    _save_rgb(tex_dir / "plaster.png", (230, 225, 210))

    win = _make_window(qapp)
    res = win.import_user_material_folder(tex_dir)
    assert res is not None and res.added == 1
    key = res.items[0].key

    menu = win._build_user_material_context_menu(key)
    assert menu is not None
    labels = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert labels == ["Size…", "Refresh from folder", "Open materials folder", "Remove from Materials"]

    # Add a brand-new texture to the source folder, then trigger "Refresh from folder"
    new_px = _save_rgb(tex_dir / "marble.png", (240, 240, 245))
    refresh_act = next(a for a in menu.actions() if a.text() == "Refresh from folder")
    refresh_act.trigger()

    user_items = [
        win.mat_list.item(i)
        for i in range(win.mat_list.count())
        if win.mat_list.item(i).data(USER_MATERIAL_ROLE)
    ]
    assert {it.text() for it in user_items} == {"plaster", "marble"}
    assert np.array_equal(win._current_material()[1], new_px)

    # Trigger "Open materials folder" (mock QDesktopServices.openUrl so nothing spawns)
    open_act = next(a for a in menu.actions() if a.text() == "Open materials folder")
    opened_urls = []
    with mock.patch.object(QtGui.QDesktopServices, "openUrl", side_effect=lambda u: opened_urls.append(u) or True):
        open_act.trigger()
    assert len(opened_urls) == 1
    assert opened_urls[0].toLocalFile().replace("\\", "/").endswith("/user_materials")

    # Trigger "Remove from Materials" for plaster
    remove_act = next(a for a in menu.actions() if a.text() == "Remove from Materials")
    remove_act.trigger()
    remaining = [
        win.mat_list.item(i).text()
        for i in range(win.mat_list.count())
        if win.mat_list.item(i).data(USER_MATERIAL_ROLE)
    ]
    assert remaining == ["marble"]
    assert win._user_material_library().get(key) is None
    menu.deleteLater()
