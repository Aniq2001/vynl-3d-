"""Automated QA tests for SketchUp-style Copy/Paste Projected Map Texture (map_texture_copy.py + ui/mappaint.py).

Verifies:
- ``sample_from_ground_model`` on axis-aligned and rotated GeoTIFF ground photos using a 4-quadrant
  colour-coded image (NW=Red, NE=Green, SW=Blue, SE=Yellow) for exact North/East orientation.
- ``apply_sample_to_building``: building in NE quadrant gets GREEN pixels on its roof (100% offline,
  matching rendered ``model_objects()`` UV lookup and overhanging ``b.roof``).
- ``apply_sample_to_model``: 3D model in SW quadrant gets BLUE pixels projected onto ``part.image``
  with valid ``[0, 1]`` world-aligned ``part.uv`` and ``model.color`` cleared.
- Offscreen ``MainWindow`` flows: locked ground-photo GeoTIFF group + building + 3D model,
  ``sample_material`` (Alt+Click), Eyedropper mode, Paint Bucket clicks on building & 3D model,
  ``copy_texture_from_selection()`` / ``paste_texture_to_selection()`` (Ctrl+Shift+C / Ctrl+Shift+V),
  Materials panel buttons (``CopyTexBtn``, ``PasteTexBtn``, ``MapRetexBtn``), ``MAPTEX`` CAD command,
  and full Undo support.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import map_texture_copy as mtc
from postterra_sketchmapper.photo_ground import ground_part
from postterra_sketchmapper.project import MeshPart, ModelObject, Project
from postterra_sketchmapper.roofs import RoofSpec

# Distinct RGB colours for the 4 map quadrants (row 0 = North, col 0 = West)
RED = (240, 20, 20)     # NW: x < 0, y > 0
GREEN = (20, 220, 30)   # NE: x > 0, y > 0
BLUE = (20, 40, 240)    # SW: x < 0, y < 0
YELLOW = (240, 220, 20) # SE: x > 0, y < 0


def _quadrant_image(size: int = 128) -> np.ndarray:
    """Create a synthetic (size, size, 3) RGB image with NW=Red, NE=Green, SW=Blue, SE=Yellow."""
    half = size // 2
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:half, :half] = RED     # North-West (top-left)
    img[:half, half:] = GREEN   # North-East (top-right)
    img[half:, :half] = BLUE    # South-West (bottom-left)
    img[half:, half:] = YELLOW  # South-East (bottom-right)
    return img


def _rot_z(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=float)
    M[0, 0], M[0, 1] = c, -s
    M[1, 0], M[1, 1] = s, c
    return M


def _add_geotiff_ground_model(
    prj: Project,
    tmp_path,
    *,
    name: str = "site_ortho.tif",
    corners: np.ndarray | None = None,
    img: np.ndarray | None = None,
    matrix: np.ndarray | None = None,
    lock_group: bool = False,
) -> ModelObject:
    """Add a synthetic GeoTIFF ground photo spanning [-20, 20] x [-20, 20] (UL, UR, LR, LL)."""
    if img is None:
        img = _quadrant_image(128)
    if corners is None:
        # UL (-20, +20), UR (+20, +20), LR (+20, -20), LL (-20, -20)
        corners = np.array([[-20.0, 20.0], [20.0, 20.0], [20.0, -20.0], [-20.0, -20.0]], dtype=float)
    tif_path = tmp_path / name
    Image.fromarray(img).save(tif_path)
    part = ground_part(img, corners)
    m = ModelObject(
        id=prj._next_model_id(),
        name=tif_path.stem,
        parts=[part],
        matrix=np.eye(4, dtype=float) if matrix is None else np.asarray(matrix, dtype=float),
        source=str(tif_path),
    )
    prj.models.append(m)
    if lock_group:
        g = prj.make_group([], [m.id], name="Locked GeoTIFF")
        prj.set_group_locked(g.id, True)
    return m


def _box_part(x0: float, y0: float, x1: float, y1: float, z0: float = 0.0, z1: float = 4.0,
              color=(180, 180, 180)) -> MeshPart:
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=float)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int64)
    return MeshPart(vertices=verts, faces=faces, color=color)


def _add_3d_model(
    prj: Project,
    name: str,
    parts: list[MeshPart],
    *,
    color: tuple[int, int, int] | None = (200, 140, 90),
    matrix: np.ndarray | None = None,
) -> ModelObject:
    m = ModelObject(
        id=prj._next_model_id(),
        name=name,
        parts=list(parts),
        matrix=np.eye(4, dtype=float) if matrix is None else np.asarray(matrix, dtype=float),
        color=color,
    )
    prj.models.append(m)
    return m


def _assert_close_rgb(rgb, expected, tol: float = 12.0, label: str = ""):
    got = np.asarray(rgb, dtype=float)[:3]
    want = np.asarray(expected, dtype=float)[:3]
    diff = float(np.max(np.abs(got - want)))
    assert diff <= tol, f"{label}: expected ~{expected}, got {tuple(round(x, 1) for x in got)} (max diff {diff:.1f})"


def _roof_uv_colours(prj: Project, bid: int) -> list[np.ndarray]:
    """Sample actual rendered RGB colours of every roof triangle of building *bid* using its UV coordinates."""
    out = []
    for obj in prj.model_objects():
        if not obj.name.startswith("roof") or obj.uv is None or obj.image is None:
            continue
        mine = np.asarray(obj.building_ids) == bid
        img = np.asarray(obj.image)
        h, w = img.shape[:2]
        for fi in np.nonzero(mine)[0]:
            tri = obj.faces[fi]
            u, v = obj.uv[tri].mean(axis=0)
            col = int((u % 1.0) * w) % w
            row = h - 1 - int((v % 1.0) * h) % h  # VTK: v=0 is bottom row
            out.append(img[row, col])
    return out


# =========================================================================== 1. Ground model sampling
def test_sample_from_axis_aligned_geotiff_ground_photo(tmp_path):
    prj = Project()
    gm = _add_geotiff_ground_model(prj, tmp_path, lock_group=True)

    assert mtc.is_ground_map_model(gm) is True
    found = mtc.find_ground_map_models(prj)
    assert [m.id for m in found] == [gm.id]  # locked ground group is STILL found!

    sample = mtc.sample_from_ground_model(gm)
    assert sample is not None
    assert sample.kind == "projected_map"
    assert sample.is_projected is True
    assert sample.bounds == pytest.approx((-20.0, -20.0, 20.0, 20.0), abs=1e-6)
    assert sample.world_to_uv is not None and sample.world_to_uv.shape == (3, 3)

    # Verify exact quadrant colours when cropping inside each quadrant
    quads = {
        "NW": ((-16.0, 4.0, -4.0, 16.0), RED),
        "NE": ((4.0, 4.0, 16.0, 16.0), GREEN),
        "SW": ((-16.0, -16.0, -4.0, -4.0), BLUE),
        "SE": ((4.0, -16.0, 16.0, -4.0), YELLOW),
    }
    for name, (bounds_xy, want_rgb) in quads.items():
        crop = mtc.project_crop_for_bounds(sample, bounds_xy)
        assert crop is not None and crop.ndim == 3 and crop.shape[2] == 3
        _assert_close_rgb(crop.mean(axis=(0, 1)), want_rgb, label=f"axis-aligned {name}")


def test_sample_from_rotated_geotiff_ground_photo_preserves_exact_world_alignment(tmp_path):
    """Rotate a 4-quadrant GeoTIFF 90° CCW in world space so its original NE (Green) lands in world NW,
    original NW (Red) lands in world SW, original SW (Blue) lands in world SE, and original SE (Yellow) lands in NE.
    Verify ``sample_from_ground_model`` + ``project_crop_for_bounds`` decodes every world quadrant accurately!"""
    prj = Project()
    gm_rot90 = _add_geotiff_ground_model(prj, tmp_path, name="rot90.tif", matrix=_rot_z(90.0))

    assert mtc.is_ground_map_model(gm_rot90) is True
    sample = mtc.sample_from_ground_model(gm_rot90)
    assert sample is not None and sample.is_projected

    # Under 90° CCW rotation: (x, y) -> (-y, x)
    # Local NW (-, +) RED    -> World SW (-, -)
    # Local NE (+, +) GREEN  -> World NW (-, +)
    # Local SW (-, -) BLUE   -> World SE (+, -)
    # Local SE (+, -) YELLOW -> World NE (+, +)
    world_expected = {
        "world_SW_is_RED": ((-15.0, -15.0, -5.0, -5.0), RED),
        "world_NW_is_GREEN": ((-15.0, 5.0, -5.0, 15.0), GREEN),
        "world_SE_is_BLUE": ((5.0, -15.0, 15.0, -5.0), BLUE),
        "world_NE_is_YELLOW": ((5.0, 5.0, 15.0, 15.0), YELLOW),
    }
    for label, (bounds_xy, want_rgb) in world_expected.items():
        crop = mtc.project_crop_for_bounds(sample, bounds_xy)
        assert crop is not None
        _assert_close_rgb(crop.mean(axis=(0, 1)), want_rgb, label=label)

    # Also test an oblique 35° rotated GeoTIFF: verify a point in rotated local NE still samples GREEN
    gm_rot35 = _add_geotiff_ground_model(prj, tmp_path, name="rot35.tif", matrix=_rot_z(35.0))
    s35 = mtc.sample_from_ground_model(gm_rot35)
    assert s35 is not None and s35.is_projected
    # Local NE point (10, 10) rotated by +35°
    rad = math.radians(35.0)
    wx = 10.0 * math.cos(rad) - 10.0 * math.sin(rad)
    wy = 10.0 * math.sin(rad) + 10.0 * math.cos(rad)
    crop_ne = mtc.project_crop_for_bounds(s35, (wx - 1.5, wy - 1.5, wx + 1.5, wy + 1.5))
    assert crop_ne is not None
    _assert_close_rgb(crop_ne.mean(axis=(0, 1)), GREEN, label="rot35 local NE -> GREEN")


def test_rgba_geotiff_nodata_alpha_composites_cleanly_without_black_halo(tmp_path):
    prj = Project()
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[:32, :, :3] = GREEN
    rgba[:32, :, 3] = 255
    rgba[32:, :, :3] = (0, 0, 0)
    rgba[32:, :, 3] = 0  # fully transparent nodata
    gm = _add_geotiff_ground_model(prj, tmp_path, name="alpha.png", img=rgba)

    sample = mtc.sample_from_ground_model(gm)
    assert sample is not None and sample.image.shape == (64, 64, 3)
    # South half (transparent) must be neutral NO_DATA grey, NOT black (0, 0, 0)
    crop_s = mtc.project_crop_for_bounds(sample, (-10.0, -15.0, 10.0, -5.0))
    assert crop_s is not None
    assert float(crop_s.mean()) > 100.0


# =========================================================================== 2. Apply to building (NE -> GREEN)
def test_apply_sample_to_building_in_ne_quadrant_gets_green_roof_offline(tmp_path):
    prj = Project()  # No location set & zero internet!
    assert not prj.location.is_set
    gm = _add_geotiff_ground_model(prj, tmp_path, lock_group=True)
    # Building standing strictly in NE quadrant: x in [4, 14], y in [4, 12]
    b_ne = prj.add_building(box(4.0, 4.0, 14.0, 12.0), height=6.0, base_z=0.0)
    prj.set_roof(b_ne.id, RoofSpec("gable", pitch=25.0, overhang=0.4))
    prj.build_3d()

    sample = mtc.sample_from_ground_model(gm)
    assert sample is not None
    steps = len(prj._undo)
    assert mtc.apply_sample_to_building(prj, b_ne.id, sample, surface="roof") is True
    assert len(prj._undo) == steps + 1

    # Check stored SurfaceTexture image
    tex = prj.building_textures[b_ne.id]["roof"]
    assert tex is not None
    _assert_close_rgb(np.asarray(tex.image).mean(axis=(0, 1)), GREEN, label="NE roof SurfaceTexture")
    assert "walls" not in prj.building_textures[b_ne.id]

    # Check actual rendered roof triangle UVs in model_objects()!
    cols = _roof_uv_colours(prj, b_ne.id)
    assert cols, "Expected textured roof triangles for building"
    for c in cols:
        _assert_close_rgb(c, GREEN, label="NE rendered roof UV colour")

    # Verify undo restores untextured roof
    prj.undo()
    assert "roof" not in prj.building_textures.get(b_ne.id, {})


# =========================================================================== 3. Apply to 3D model (SW -> BLUE)
def test_apply_sample_to_3d_model_in_sw_quadrant_gets_blue_uv_and_clears_color(tmp_path):
    prj = Project()
    gm = _add_geotiff_ground_model(prj, tmp_path, lock_group=True)
    # 3D model standing strictly in SW quadrant: x in [-14, -6], y in [-14, -6], with flat override model.color
    m_sw = _add_3d_model(
        prj,
        "SW Pavilion",
        [_box_part(-14.0, -14.0, -6.0, -6.0, 0.0, 5.0, color=(200, 180, 160))],
        color=(210, 120, 60),
    )
    assert m_sw.color == (210, 120, 60)

    sample = mtc.sample_from_ground_model(gm)
    assert sample is not None
    steps = len(prj._undo)
    assert mtc.apply_sample_to_model(prj, m_sw.id, sample) is True
    assert len(prj._undo) == steps + 1

    part = m_sw.parts[0]
    assert part.image is not None and part.image.ndim == 3 and part.image.shape[2] == 3
    assert part.uv is not None and part.uv.shape == (len(part.vertices), 2)
    assert float(part.uv.min()) >= -1e-6 and float(part.uv.max()) <= 1.0 + 1e-6
    assert m_sw.color is None  # flat override colour cleared so projected image renders!
    _assert_close_rgb(part.image.mean(axis=(0, 1)), BLUE, label="SW model projected image")

    # Check UV alignment of the top: west-most vertices have u ~ 0, east-most u ~ 1, south v ~ 0, north v ~ 1
    # (its walls take the whole photo: test_texture_on_walls.py)
    wverts = m_sw.world_parts()[0][1]
    top = part.faces[np.all(wverts[part.faces][..., 2] > 4.9, axis=1)].ravel()
    assert len(top) == 6
    assert np.allclose(part.uv[top, 0], (wverts[top, 0] - (-14.0)) / 8.0, atol=1e-6)
    assert np.allclose(part.uv[top, 1], (wverts[top, 1] - (-14.0)) / 8.0, atol=1e-6)

    # Undo restores model.color and removes projected image
    prj.undo()
    m_after = prj.model(m_sw.id)
    assert m_after.color == (210, 120, 60)
    assert m_after.parts[0].image is None


def test_apply_sample_single_part_preserves_other_part_and_retexture_selection(tmp_path):
    prj = Project()
    gm = _add_geotiff_ground_model(prj, tmp_path)
    b_nw = prj.add_building(box(-14.0, 4.0, -6.0, 12.0), height=5.0)
    m_two = _add_3d_model(
        prj,
        "TwoPart",
        [
            _box_part(5.0, -14.0, 9.0, -10.0, 0.0, 3.0, color=(100, 100, 100)),   # part 0 in SE (YELLOW)
            _box_part(10.0, -14.0, 14.0, -10.0, 0.0, 3.0, color=(150, 150, 150)), # part 1 in SE
        ],
        color=(180, 90, 90),
    )

    sample = mtc.sample_from_ground_model(gm)
    assert mtc.apply_sample_to_model(prj, m_two.id, sample, part_index=0, all_parts=False) is True
    assert m_two.color is None
    assert m_two.parts[0].image is not None
    _assert_close_rgb(m_two.parts[0].image.mean(axis=(0, 1)), YELLOW, label="SE part 0")
    assert m_two.parts[1].image is None
    assert m_two.parts[1].color == (180, 90, 90)  # preserved former model.color on untouched part!

    # 1-click retexture_selection_from_map hits both building (NW -> RED) and model (SE -> YELLOW) in 1 undo step
    steps = len(prj._undo)
    res = mtc.retexture_selection_from_map(prj, bids=[b_nw.id], mids=[m_two.id, gm.id])
    assert res["buildings"] == 1 and res["models"] == 1  # ground map itself is skipped!
    assert len(prj._undo) == steps + 1
    _assert_close_rgb(np.asarray(prj.building_textures[b_nw.id]["roof"].image).mean(axis=(0, 1)), RED, label="NW roof")
    assert m_two.parts[1].image is not None
    _assert_close_rgb(m_two.parts[1].image.mean(axis=(0, 1)), YELLOW, label="SE part 1")


# =========================================================================== 4. Offscreen MainWindow QA
def test_mainwindow_locked_geotiff_sample_paint_shortcuts_and_maptex_cmd(qapp, tmp_path):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        # Place locked GeoTIFF ground photo + building in NE (Green) + 3D model in SW (Blue)
        gm = _add_geotiff_ground_model(win.project, tmp_path, name="aerial_quad.tif", lock_group=True)
        b_ne = win.project.add_building(box(4.0, 4.0, 14.0, 12.0), height=6.0, base_z=0.0)
        m_sw = _add_3d_model(
            win.project,
            "SW House",
            [_box_part(-14.0, -14.0, -6.0, -6.0, 0.0, 4.0)],
            color=(170, 170, 170),
        )
        win.project.build_3d()
        win._after_model_change()

        # Verify Materials panel buttons & shortcuts exist
        assert win.findChild(QtWidgets.QPushButton, "CopyTexBtn") is not None
        assert win.findChild(QtWidgets.QPushButton, "PasteTexBtn") is not None
        assert win.findChild(QtWidgets.QPushButton, "MapRetexBtn") is not None
        assert hasattr(win, "copy_texture_act") and hasattr(win, "paste_texture_act")

        # 1. Sample locked ground-photo GeoTIFF via sample_material (Alt+Click)
        win.set_mode("paint")
        hit_map = {
            "bid": None,
            "mid": gm.id,
            "pos": np.array([0.0, 0.0, 0.005]),
            "normal": np.array([0.0, 0.0, 1.0]),
            "part": 0,
            "roof": False,
        }
        # a click on the map copies the map itself: each roof clicked takes the photo of its own place, glued to
        # it (map_piece.copy_whole, the owner's picture of 2026-12-18)
        assert win.sample_material(hit_map) is True
        assert win.map_piece_active() and not win.is_projected_map_paint_active()
        assert "photo of its own place" in win.statusBar().currentMessage()
        # the whole map projected from above is still there: select the map, Ctrl+Shift+C
        win._select_model(gm.id)
        assert win.copy_texture_from_selection() is True
        assert win._copied_texture is not None and win._copied_texture.is_projected
        assert win.is_projected_map_paint_active() is True

        # 2. Paint Bucket click on NE building -> gets GREEN roof (100% offline!)
        hit_bld = {
            "bid": b_ne.id,
            "mid": None,
            "pos": np.array([9.0, 8.0, 6.0]),
            "normal": np.array([0.0, 0.0, 1.0]),
            "roof": True,
        }
        assert win._paint_map_click(hit_bld) is True
        _assert_close_rgb(
            np.asarray(win.project.building_textures[b_ne.id]["roof"].image).mean(axis=(0, 1)),
            GREEN,
            label="MainWindow Paint Bucket NE building",
        )

        # 3. Paint Bucket click on SW 3D model -> gets BLUE projected texture & clears model.color!
        hit_mdl = {
            "bid": None,
            "mid": m_sw.id,
            "pos": np.array([-10.0, -10.0, 4.0]),
            "normal": np.array([0.0, 0.0, 1.0]),
            "part": 0,
            "roof": False,
        }
        assert win._paint_map_click(hit_mdl) is True
        assert m_sw.color is None
        assert m_sw.parts[0].image is not None and m_sw.parts[0].uv is not None
        _assert_close_rgb(
            m_sw.parts[0].image.mean(axis=(0, 1)),
            BLUE,
            label="MainWindow Paint Bucket SW 3D model",
        )

        # Undo twice -> restores both model and building
        win.undo()
        assert win.project.model(m_sw.id).parts[0].image is None
        win.undo()
        assert "roof" not in win.project.building_textures.get(b_ne.id, {})

        # 4. Eyedropper mode toggle -> turns on, can turn off cleanly
        assert win.set_sample_pick_mode(True) is True
        assert win._sample_pick_mode is True
        assert win.copy_tex_btn.isChecked() is True
        assert win.set_sample_pick_mode(False) is False

        # 5. copy_texture_from_selection() (Ctrl+Shift+C) & paste_texture_to_selection() (Ctrl+Shift+V)
        win._copied_texture = None
        win._paint_projected_active = False
        win._select_model(gm.id)
        assert win.copy_texture_from_selection() is True
        assert win._copied_texture is not None and win._copied_texture.is_projected

        # Select both building and 3D model -> paste_texture_to_selection()
        win._select_building(b_ne.id)
        win.selected_models = {m_sw.id}
        assert win.paste_texture_to_selection() is True
        _assert_close_rgb(
            np.asarray(win.project.building_textures[b_ne.id]["roof"].image).mean(axis=(0, 1)),
            GREEN,
            label="Ctrl+Shift+V NE building",
        )
        m_sw_now = win.project.model(m_sw.id)
        assert m_sw_now.color is None and m_sw_now.parts[0].image is not None
        _assert_close_rgb(
            m_sw_now.parts[0].image.mean(axis=(0, 1)),
            BLUE,
            label="Ctrl+Shift+V SW 3D model",
        )

        # Undo 1 step -> clears both building and model from paste_texture_to_selection
        win.undo()
        assert "roof" not in win.project.building_textures.get(b_ne.id, {})
        assert win.project.model(m_sw.id).parts[0].image is None

        # 6. MAPTEX CAD command (1-click auto-find GeoTIFF & project onto selection)
        win._select_building(b_ne.id)
        win.selected_models = {m_sw.id}
        assert win.run_command("MAPTEX") is True
        _assert_close_rgb(
            np.asarray(win.project.building_textures[b_ne.id]["roof"].image).mean(axis=(0, 1)),
            GREEN,
            label="MAPTEX NE building",
        )
        m_sw_after_cmd = win.project.model(m_sw.id)
        assert m_sw_after_cmd.color is None and m_sw_after_cmd.parts[0].image is not None
        _assert_close_rgb(
            m_sw_after_cmd.parts[0].image.mean(axis=(0, 1)),
            BLUE,
            label="MAPTEX SW 3D model",
        )
    finally:
        win._may_close = lambda: True
        win.close()
        qapp.processEvents()
